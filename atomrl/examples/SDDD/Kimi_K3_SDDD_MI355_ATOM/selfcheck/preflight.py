#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Preflight checks for the ATOM teacher path and the draft's environment. No GPU needed.

Loading Kimi K3 takes minutes, so a wiring mistake that only shows when the
engine starts costs a long round trip, and some mistakes never show at all:
they truncate the teacher's hidden states and the draft trains on them. This
checks, in seconds, that the ATOM interfaces the teacher worker builds on are
the ones it expects, and that the shipped configs keep every teacher prefill in
one scheduler step. It also checks that nothing in the environment switches
``torch.compile`` off, which would leave the draft on its slow attention path.

    python3 selfcheck/preflight.py

Exits non-zero if anything failed, after printing every check.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import pathlib
import sys

from omegaconf import OmegaConf

FAILURES: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    """Print one check and record its label when it failed."""
    if condition:
        print(f"  OK    {label}")
    else:
        print(f"  FAIL  {label}" + (f" -- {detail}" if detail else ""))
        FAILURES.append(label)


def _section(doc: dict, *keys: str) -> dict:
    for key in keys:
        doc = doc.get(key) or {}
    return doc


def check_config(cfg_path: pathlib.Path, known_fields: set[str]) -> None:
    """Check one training config against what hidden-state capture requires.

    ``known_fields`` are the field names of ``atom.config.Config``.
    """
    from atomrl.engine.inference.atom_teacher_engine import (
        _reject_unknown_engine_settings,
        _require_single_step_prefill,
    )

    name = pathlib.Path(cfg_path).name
    # Unresolved on purpose: the model and dataset paths come from environment
    # variables that need not be set to check the engine settings.
    doc = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=False)
    atom_cfg = _section(doc, "algorithm", "teacher", "atom")
    distill = _section(doc, "algorithm", "spec_distill")
    window = _section(doc, "policy").get("max_total_sequence_length", 0)

    # ATOM drops keyword arguments that are not Config fields without a word,
    # so a mistyped key would do nothing.
    try:
        _reject_unknown_engine_settings(atom_cfg, known_fields)
        check(f"{name}: every teacher.atom key is an ATOM Config field", True)
    except ValueError as exc:
        check(
            f"{name}: every teacher.atom key is an ATOM Config field", False, str(exc)
        )

    # ATOM writes a request's hidden states once per scheduler step under one
    # key. Chunked prefill and prefix caching (both on unless set to false)
    # each leave only part of the sequence; the other settings refused here
    # leave the capture hooks with the wrong rows or none.
    try:
        _require_single_step_prefill(atom_cfg, window)
        check(f"{name}: a teacher prefill fits in a single scheduler step", True)
    except ValueError as exc:
        check(
            f"{name}: a teacher prefill fits in a single scheduler step",
            False,
            str(exc),
        )

    model_len = atom_cfg.get("max_model_len", 0)
    check(
        f"{name}: the teacher window covers the training window",
        model_len >= window > 0,
        f"teacher.atom.max_model_len={model_len}, "
        f"policy.max_total_sequence_length={window}",
    )
    budget = atom_cfg.get("max_num_batched_tokens", 0)
    check(
        f"{name}: max_num_batched_tokens covers the teacher window",
        budget >= model_len > 0,
        f"{budget} < {model_len}: ATOM could not schedule a full-length sequence",
    )
    check(
        f"{name}: the teacher KV cache is fp8, as in serving",
        atom_cfg.get("kv_cache_dtype") == "fp8",
        f"got {atom_cfg.get('kv_cache_dtype')!r}; the draft would learn from "
        "hidden states that serving does not produce",
    )

    aux_ids = distill.get("aux_hidden_state_layer_ids") or []
    check(
        f"{name}: one aux layer per draft target layer",
        len(aux_ids) == distill.get("num_target_layers"),
        f"{len(aux_ids)} aux layers, num_target_layers="
        f"{distill.get('num_target_layers')}",
    )

    eval_cfg = _section(doc, "eval")
    if eval_cfg.get("enabled"):
        group = _section(doc, "cluster").get("gpus_per_node", 1) * eval_cfg.get(
            "micro_batch_size", 1
        )
        rows = eval_cfg.get("num_samples", 0)
        check(
            f"{name}: eval rows divide evenly over the draft ranks",
            rows > 0 and rows % group == 0,
            f"eval.num_samples={rows} is not a multiple of gpus_per_node x "
            f"eval.micro_batch_size = {group}",
        )


def _class_methods(source_path: str, class_name: str) -> dict[str, str]:
    """The source of each method a class defines, by method name."""
    source = pathlib.Path(source_path).read_text(encoding="utf-8")
    return {
        node.name: ast.get_source_segment(source, node)
        for cls in ast.parse(source).body
        if isinstance(cls, ast.ClassDef) and cls.name == class_name
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
    }


def check_atom_interfaces() -> None:
    """Check the ATOM interfaces the teacher worker builds on."""
    from atomrl.engine.inference.atom_teacher_engine import (
        _TEACHER_WORKER_SCRIPT as worker,
    )
    from atomrl.engine.inference.atom_teacher_engine import AtomTeacherEngine
    from atomrl.transfer.eagle_mooncake_store import build_teacher_store

    from atom.model_engine.engine_utility import EngineUtilityHandler
    from atom.rollout.async_engine import AsyncLLMEngine

    params = list(inspect.signature(AsyncLLMEngine.configure_hidden_states).parameters)
    check(
        "AsyncLLMEngine.configure_hidden_states(self, aux_layer_ids, mooncake_config)",
        params == ["self", "aux_layer_ids", "mooncake_config"],
        f"got {params}",
    )
    check(
        "AsyncLLMEngine.generate_hidden_states exists",
        hasattr(AsyncLLMEngine, "generate_hidden_states"),
    )
    # The engine waits for a reply to this command; a command without a handler
    # is never answered, and the worker hangs until its start timeout.
    check(
        "the engine core handles the configure_hidden_states command",
        "configure_hidden_states" in EngineUtilityHandler._UTILITY_HANDLERS,
    )

    # Importing the runner module needs a GPU, so read its source instead.
    runner_spec = importlib.util.find_spec("atom.rollout.model_runner_ext")
    runner_methods = _class_methods(runner_spec.origin, "RLHFModelRunner")
    for method in ("configure_hidden_states", "run_model"):
        check(f"RLHFModelRunner.{method} is defined", method in runner_methods)
    # What the teacher's hidden states depend on the runner doing.
    build_store = runner_methods.get("_build_hidden_state_store", "")
    check(
        "ATOM's runner builds the store named by store_qualname",
        '.pop("store_qualname"' in build_store
        and "resolve_obj_by_qualname(" in build_store,
        "the teacher would not write through the store the trainer reads with",
    )
    check(
        "ATOM's runner reads a tapped layer through its aux_hidden_state",
        "layer.aux_hidden_state(output)"
        in runner_methods.get("_capture_layer_hidden_state", ""),
        "a Kimi K3 tap would miss the FFN outputs the layer defers",
    )
    check(
        "only tensor-parallel rank 0 writes hidden states",
        "self.rank != 0" in runner_methods.get("_store_hidden_states", ""),
        "every rank would write the same keys",
    )
    # This is why chunked prefill has to stay off: the store writes whatever
    # was scheduled this step and cannot tell a partial prefill from a whole
    # one.
    runner_source = pathlib.Path(runner_spec.origin).read_text(encoding="utf-8")
    check(
        "ATOM's hidden-state store does not look at is_final_chunk",
        "is_final_chunk" not in runner_source,
        "ATOM now knows about partial prefills; the single-step requirement "
        "in the configs can be revisited and this check retired",
    )

    try:
        compile(worker, "<atom teacher worker>", "exec")
        check("the teacher worker script compiles", True)
    except SyntaxError as exc:
        check("the teacher worker script compiles", False, str(exc))
    check(
        "the worker calls configure_hidden_states(aux_layer_ids, mooncake_config)",
        "engine.configure_hidden_states(aux_layer_ids, mooncake_config)" in worker,
    )
    check(
        "the worker names AtomRL's store for ATOM's runner to build",
        f'"store_qualname": "{build_teacher_store.__module__}.'
        f'{build_teacher_store.__qualname__}"' in worker,
    )
    check(
        "the worker sizes the host buffer for the configured aux layers",
        "num_aux_layers=len(aux_layer_ids)" in worker,
        "the helper assumes 3 layers, too few for a 5-layer draft",
    )
    for command in ("extract_hidden", "shutdown"):
        check(
            f'the worker handles the "{command}" command',
            f'cmd == "{command}"' in worker,
        )
    check(
        "AtomTeacherEngine.extract_hidden_state_manifest exists",
        hasattr(AtomTeacherEngine, "extract_hidden_state_manifest"),
    )


def check_environment() -> None:
    """Check what the draft trainer needs from the process environment.

    Run inside the training image, this sees what the base image sets.
    """
    from atomrl.models.dspark import compilation_switched_off_by

    switch = compilation_switched_off_by()
    check(
        "torch.compile is not switched off",
        switch is None,
        f"{switch}=1: the draft would train on dense masked attention, far "
        "slower and with far more memory per step",
    )


def main() -> int:
    from dataclasses import fields

    from atom.config import Config as AtomConfig

    print("Environment")
    check_environment()

    print("\nATOM interfaces")
    check_atom_interfaces()

    known = {field.name for field in fields(AtomConfig)}
    config_dir = pathlib.Path(__file__).resolve().parent.parent / "configs"
    for cfg_path in sorted(config_dir.glob("*.yaml")):
        print(f"\n{cfg_path.name}")
        check_config(cfg_path, known)

    print()
    if FAILURES:
        print(f"PREFLIGHT FAILED: {len(FAILURES)} problem(s):")
        for label in FAILURES:
            print(f"  - {label}")
        return 1
    print("PREFLIGHT PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
