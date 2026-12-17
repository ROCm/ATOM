# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ZhangDanyang-AMD
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Verify one pinned host framework against the installed AtomRL adapter."""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.metadata
import importlib.util
import inspect
import os
import subprocess
import sys
from pathlib import Path

# This directory holds example folders named after the hosts; as the script
# directory on sys.path they would shadow the installed packages.
_HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _HERE]


def verify_verl() -> None:
    importlib.import_module("verl")
    from atomrl.plugin.verl.register import register
    from verl.workers.rollout.base import _ROLLOUT_REGISTRY

    assert importlib.metadata.version("verl") == "0.10.0"
    register()
    assert ("atom", "async") in _ROLLOUT_REGISTRY
    from verl.workers.rollout.replica import get_rollout_replica_class

    assert get_rollout_replica_class("atom").__name__ == "ATOMRolloutReplica"
    entry_points = importlib.metadata.entry_points(group="verl.plugins")
    assert any(
        entry_point.value == "atomrl.plugin.verl.register:register"
        for entry_point in entry_points
    )


def verify_cli_framework(framework: str) -> None:
    importlib.import_module(framework)
    importlib.import_module(f"{framework}.rollout.base_types")
    reward_module = importlib.import_module(f"{framework}.rollout.rm_hub")
    importlib.import_module(f"{framework}.utils.types")
    if framework == "vime":
        # train.py's argument parser imports vllm-router and vLLM's serve
        # arguments at startup.
        importlib.import_module("vime.utils.arguments")
        from vllm.entrypoints.common.cli_args import FrontendArgs, make_arg_parser

        assert callable(FrontendArgs.add_cli_args) and callable(make_arg_parser)
    else:
        # train.py parses and validates SGLang's server arguments even with
        # no SGLang engine running.
        importlib.import_module(f"{framework}.utils.arguments")
        sglang_args = importlib.import_module(
            f"{framework}.backends.sglang_utils.arguments"
        )
        parser = sglang_args.add_sglang_arguments(argparse.ArgumentParser())
        dests = {action.dest for action in parser._actions}
        if framework == "miles":
            assert "sglang_attn_dp_size" in dests, "sglang too old for miles"
    hooks = importlib.import_module(f"atomrl.plugin.{framework}.hooks")
    lifecycle = importlib.import_module(f"atomrl.plugin.{framework}.lifecycle")

    assert list(inspect.signature(hooks.custom_megatron_init).parameters) == ["args"]
    assert list(inspect.signature(hooks.generate_rollout).parameters) == [
        "args",
        "rollout_id",
        "data_source",
        "evaluation",
    ]
    assert callable(hooks.custom_update_weight_post_write)
    assert callable(reward_module.batched_async_rm)
    assert callable(lifecycle.setup_atom_manager)
    assert callable(lifecycle.teardown_atom_manager)
    verify_weight_sync_targets(framework)
    verify_host_import_hook()


def verify_host_import_hook() -> None:
    """A fresh interpreter, as a Ray worker starts, has the actor patch armed."""
    probe = (
        "import sys; from atomrl.plugin._host_import_hook import HostActorFinder; "
        "assert any(isinstance(f, HostActorFinder) for f in sys.meta_path)"
    )
    env = dict(os.environ, ATOMRL_PLUGIN_ROLLOUT="atom")
    subprocess.run([sys.executable, "-c", probe], check=True, env=env)


def _parse_host_module(framework: str, relative: str) -> ast.Module:
    locations = list(importlib.util.find_spec(framework).submodule_search_locations)
    host_root = os.environ.get(f"{framework.upper()}_ROOT")
    if host_root:
        locations.append(str(Path(host_root) / framework))
    for location in locations:
        path = Path(location) / relative
        if path.is_file():
            return ast.parse(path.read_text(encoding="utf-8"))
    raise AssertionError(f"{framework}/{relative} not found in {locations}")


def _top_level_names(module: ast.Module) -> set[str]:
    names = set()
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name for alias in node.names)
    return names


def _method_parameters(module: ast.Module, class_name: str) -> dict[str, list[str]]:
    for node in module.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                item.name: [arg.arg for arg in item.args.args]
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
    raise AssertionError(f"{class_name} not found")


def verify_weight_sync_targets(framework: str) -> None:
    """The host internals ``atomrl.plugin._weight_sync`` patches still exist.

    The actor module is parsed rather than imported: importing it pulls in
    SGLang kernels that query a GPU, which image builds do not have.
    """
    actor = _parse_host_module(framework, "backends/megatron_utils/actor.py")
    for helper in ("reload_process_groups", "destroy_process_groups"):
        assert helper in _top_level_names(actor), helper
    methods = _method_parameters(actor, "MegatronTrainRayActor")
    if framework == "miles":
        from miles.ray.train_actor import WeightUpdateOutput

        assert "export_hf" in methods
        assert methods["update_weights"] == [
            "self",
            "info",
            "debug_weight_update_id",
            "rollout_id",
            "export_dir",
        ]
        WeightUpdateOutput(weight_version=None, failed_cell_ids=())
    else:
        assert methods["update_weights"] == ["self"]
        updater = _parse_host_module(
            framework,
            "backends/megatron_utils/update_weight/update_weight_from_disk.py",
        )
        assert "UpdateWeightFromDisk" in _top_level_names(updater)
    filters = importlib.import_module(
        f"{framework}.rollout.filter_hub.dynamic_sampling_filters"
    )
    assert callable(filters.check_reward_nonzero_std)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("framework", choices=("verl", "vime", "miles", "slime"))
    framework = parser.parse_args().framework
    if framework == "verl":
        verify_verl()
    else:
        verify_cli_framework(framework)
    print(f"{framework} plugin verification passed")


if __name__ == "__main__":
    main()
