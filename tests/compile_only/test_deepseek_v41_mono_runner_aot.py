# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 runners' preloaded keys (``runner_aot.preload_keys``) in their
build process (``aot_preload._build_main``), which imports
``runner_aot.BUILDERS`` and unpickles the keys: a key that does not build
there makes the runner trace its step where it is created, at every start.
Checked in processes of their own (here every builder is imported already)
over the fixture config's target and DSpark draft plans, at the GPU plan
tests' deployments and every width each runs: ``BUILDERS`` alone register a
builder for every key type, and every key crosses and names its arguments.
Needs FlyDSL (the builders' imports); the host tests are in
tests/test_mono_aot_keys.py."""

import pickle
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from atom.config import get_hf_config
from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
from atom.models.deepseek_v41.mono import build_plan as bp
from atom.models.deepseek_v41.mono import runner_aot

FIXTURE = Path(__file__).parents[1] / "models" / "deepseek_v41" / "fixtures"

# the modules named (argv) imported alone: the key types they register
REGISTERED = """
import importlib, sys
from atom.mono.runtime import kernels
for name in sys.argv[1:]:
    importlib.import_module(name)
for kind in kernels._BINDINGS:
    print(f"{kind.__module__}.{kind.__qualname__}")
"""

# the build process up to its first build, on each key: the key unpickled,
# the builders' modules imported, its arguments named (``AotKernels.abi``)
BUILD_PROCESS = """
import pickle, sys
job = pickle.load(sys.stdin.buffer)
for key in job["keys"]:
    try:
        job["spec"].abi(key)
    except Exception as e:
        print(f"{type(key).__qualname__}: {e!r}")
"""

# tests/gpu/models/deepseek_v41/test_mono_build_plan.py's deployments; the
# CI's (FP4 index, DSpark taps and drafted tokens) at TP8 and TP4
FP4 = {
    "kv_fp8": True,
    "index_fp4": True,
    "index_layout": FP4_MFMA,
    "max_model_len": 1 << 20,
}
TARGETS = [
    {"tp": 8, **FP4},
    {"tp": 4, **FP4},
    {"tp": 2, "check": True, "timeline": True, "max_model_len": 65536},
    {"tp": 4, "custom_gather": False, "debug": True, "max_model_len": 65536},
    {"tp": 1, "dp": 8, "ep_on": True, "mega": True, **FP4},
    {"tp": 1, "dp": 2, "kv_fp8": True, "max_model_len": 65536},
]
DRAFTS = [
    {"tp": 8, "kv_fp8": True},
    {"tp": 4, "kv_fp8": True},
    {"tp": 1, "dp": 8, "ep_on": True, "mega": True, "kv_fp8": True},
    {"tp": 2, "debug": True},
]


def _kind(key) -> str:
    return f"{type(key).__module__}.{type(key).__qualname__}"


def _run(script: str, *args: str, data: bytes = b"") -> list[str]:
    """``script`` run in a process of its own: the lines it prints."""
    done = subprocess.run(
        [sys.executable, "-c", script, *args],
        input=data,
        capture_output=True,
        timeout=900,
        check=False,
    )
    assert done.returncode == 0, done.stderr.decode()[-4000:]
    return done.stdout.decode().splitlines()


def _widths(plan) -> list[int]:
    return runner_aot.plan_widths(plan, range(1, plan.max_rows + 1))


@pytest.fixture(scope="module")
def plans() -> list:
    """The target and DSpark draft plans at every deployment, with the
    lossless race off and on: on, the TP8 draft holds its head's race builds
    too (``StepPlan.draft_race_keys``, another ABI)."""
    config = get_hf_config(str(FIXTURE))
    taps = {
        "aux_ids": tuple(config.dspark_target_layer_ids),
        "num_speculative_tokens": config.dspark_block_size,
    }
    plans = []
    for lossless in ("0", "1"):
        with pytest.MonkeyPatch.context() as env:
            env.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", lossless)
            plans += [
                bp.of_target_config(config, bp.Deploy(**d, **taps)) for d in TARGETS[:2]
            ]
            plans += [bp.of_target_config(config, bp.Deploy(**d)) for d in TARGETS[2:]]
            plans += [bp.of_draft_config(config, bp.Deploy(**d)) for d in DRAFTS]
    assert any(plan.draft_race_keys for plan in plans)
    return plans


@pytest.fixture(scope="module")
def keys(plans) -> list:
    """The preloaders' keys at every deployment and width, each once."""
    held = {}
    for plan in plans:
        for key in runner_aot.preload_keys(plan, _widths(plan)):
            held.setdefault(key, None)
    return list(held)


def test_a_bound_runners_keys_are_preloaded(plans):
    """The keys a runner's ``StepKernels`` asks for once bound
    (``_bind_after_handshake``: its scratch placed, then the peer embedding
    bound where TP > 1 without DP attention, or not) are among its
    preloader's at every width: none is left to build at its first step."""
    for plan in plans:
        widths = _widths(plan)
        held = set(runner_aot.preload_keys(plan, widths))
        placed = plan.with_scratch_placed()
        bound = (True, False) if plan.tp > 1 and plan.dp == 1 else (False,)
        for peer in bound:
            runner = replace(placed, embed_peer=peer)
            for w in widths:
                missing = {k for k in runner.kernels(w) if k is not None} - held
                assert not missing, (plan.tp, plan.dp, peer, w, missing)


def test_the_builders_register_every_key_type(keys):
    kinds = {_kind(key) for key in keys}
    names = {k.rsplit(".", 1)[1] for k in kinds}
    # the draft's head among them; not the LM head's, which preloads and gates
    # its own (``MonoLmHead.prepare``)
    assert "DraftHeadBuild" in names
    assert not names & {"PicksBuild", "RatioHeadBuild"}
    assert kinds - set(_run(REGISTERED, *runner_aot.BUILDERS)) == set()


def test_every_key_crosses_to_the_build_process(keys):
    # last, a frozen key no module registers a builder for (a deployment):
    # the process tells it
    job = {"spec": runner_aot.KERNELS, "keys": [*keys, bp.Deploy(tp=1)]}
    failed = _run(BUILD_PROCESS, data=pickle.dumps(job))
    assert failed[:-1] == []
    assert failed[-1:] and failed[-1].startswith("Deploy: TypeError")
