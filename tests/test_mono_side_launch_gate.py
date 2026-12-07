# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The launches beside a mono model's layers go through the build gate with
the step's others: the shared mono LM head as a drafted model's verify head
takes ATOM's picks on a width whose build the gate refuses, and a V4.1 step
whose launch beside the layers the gate refused (a spill or a broken rule)
takes the original path whole."""

import os
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
from conftest import require_gpu_stack

require_gpu_stack("aiter")

from atom.config import get_hf_config
from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
from atom.models.deepseek_v41.mono import build_plan as bp
from atom.models.deepseek_v41.mono import runner as runner_module
from atom.models.deepseek_v41.mono.kernels import compress as cp
from atom.models.deepseek_v41.mono.kernels import draft_ctx as dc
from atom.models.deepseek_v41.mono.kernels import draft_head as dh
from atom.models.deepseek_v41.mono.kernels import engram as eg
from atom.models.deepseek_v41.mono.runner import V41MonoDecodeRunner
from atom.mono.lm_head import head as head_module
from atom.mono.lm_head import kernel as lk
from atom.mono.lm_head.head import MonoArgmaxVerifyHead
from atom.mono.runtime import kernels
from atom.mono.runtime import step_kernels as step_kernels_module
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.step_kernels import StepKernels, StepLaunchers

FLASH = "/mnt/DeepSeek-V4.1-Flash"


class _Launcher:
    def __call__(self, *args):  # the compile-only call: nothing to compile
        pass


@dataclass(frozen=True)
class _HeadKey:
    rows: int


_HEAD_LAUNCHER = _Launcher()


@kernels.builds(_HeadKey, KernelAbi(("x",)))
def _build_head(key: _HeadKey):
    return _HEAD_LAUNCHER


class _Head:
    def __init__(self):
        self.launched = []

    def key(self, rows):
        return _HeadKey(rows)

    def launch(self, launcher, hidden):
        self.launched.append(launcher)
        return "mono"


class _Fallback:
    def sample_token_ids(self, hidden):
        return "triton"


class FakeCompiledCode(dict):
    """``code_objects.CompiledCode`` by key type: the gate's verdict a key
    type (None, or why it may not run), every kernel named ``kernel``."""

    def gate_refusal(self, key) -> str | None:
        return self.get(type(key))

    def kernel_names(self, launcher) -> list[str]:
        return ["kernel"]


@pytest.fixture
def gate(monkeypatch):
    """The compiled code every ``StepKernels`` reads (``FakeCompiledCode``,
    the mono LM head's too); every launcher a stand-in, nothing compiled."""
    compiled_code = FakeCompiledCode()
    kernels.launcher.cache_clear()
    monkeypatch.setattr(head_module, "COMPILED_CODE", compiled_code)
    monkeypatch.setattr(step_kernels_module, "compile_kernels", lambda built: None)
    monkeypatch.setattr(
        head_module,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(is_prefill=False)),
    )
    return compiled_code


def test_a_verify_head_width_the_gate_refuses_takes_the_fallback(gate, caplog):
    head = _Head()
    gate[_HeadKey] = "head needs 52 B of scratch a lane"
    verify = MonoArgmaxVerifyHead(head, _Fallback(), None)
    hidden = SimpleNamespace(shape=(96, 7168))
    with caplog.at_level("WARNING", logger="atom"):
        assert verify.sample_token_ids(hidden) == "triton"
    assert not verify.draws_top_p(96)
    assert head.launched == [] and "needs 52 B of scratch" in caplog.text


def test_a_verify_head_width_the_gate_passes_takes_the_launch(gate):
    head = _Head()
    verify = MonoArgmaxVerifyHead(head, _Fallback(), None)
    hidden = SimpleNamespace(shape=(8, 7168), contiguous=lambda: "rows")
    assert verify.draws_top_p(8)
    assert verify.sample_token_ids(hidden) == "mono"
    assert head.launched == [_HEAD_LAUNCHER]


def test_a_replayed_steps_taps_land_on_its_own_build(monkeypatch):
    """The draft's context write runs after the target step, which a replayed
    graph ran without ``forward``: a sharded step's taps land through the
    gather of that step's own row count's build, whatever width ran last."""
    launched = []
    monkeypatch.setattr(
        runner_module, "_run_compiled", lambda launcher, *a: launched.append(launcher)
    )
    land = runner_module.cg.State.NONE
    runner = object.__new__(V41MonoDecodeRunner)
    runner.kernels = {
        rows: StepLaunchers({("gather", rows): f"gather_s{rows}"}) for rows in (6, 12)
    }
    runner.draft_ctx = None
    runner.plan = SimpleNamespace(
        pushes_taps=lambda rows: True,
        draft_ctx_key=lambda rows: None,
        col_gathers=lambda rows: {land: ("gather", rows)},
    )
    runner.aux = SimpleNamespace(buffers=[])
    runner.peers = SimpleNamespace(
        kernel_args=lambda: {"sym": 0, "peers": 0, "rank": 0}
    )
    positions = SimpleNamespace(numel=lambda: 6)
    assert not runner.write_context([], positions, None, None)
    assert launched == ["gather_s6"]


@pytest.fixture
def flash_config():
    if not os.path.exists(os.path.join(FLASH, "config.json")):
        pytest.skip(f"{FLASH}/config.json not readable")
    return get_hf_config(FLASH)


def _served_plans(config):
    """TP8 DSpark's target plan with every launch beside the layers the
    config serves, and its DSpark draft's with the draft head at every
    request count it serves."""
    deploy = bp.Deploy(
        tp=8, kv_fp8=True, index_fp4=True, index_layout=FP4_MFMA,
        max_model_len=1 << 20, aux_ids=tuple(config.dspark_target_layer_ids),
        num_speculative_tokens=config.dspark_block_size,
    )  # fmt: skip
    target = bp.of_target_config(config, deploy).with_scratch_placed()
    assert target.lm_head_keys and target.engram_eps and target.draft_ctx_eps
    draft = bp.of_draft_config(config, replace(deploy, embed_peer=True))
    assert draft.draft_head_keys
    return target, draft.with_scratch_placed()


@pytest.mark.parametrize(
    "refused", [lk.LmHeadBuild, eg.EngramBuild, dc.DraftCtxBuild, cp.CompressBuild]
)
def test_a_refused_launch_beside_the_layers_refuses_its_step(
    gate, monkeypatch, flash_config, refused
):
    """Its key is one of the step's (``StepPlan.kernels``), so a refusal on
    it refuses the whole step: nothing rebuilt or left out."""
    monkeypatch.setattr(kernels, "launcher", lambda key: _Launcher())
    target, _ = _served_plans(flash_config)
    rows = next(
        s for s in range(1, target.max_rows + 1)
        if any(isinstance(k, refused) for k in target.kernels(s))
    )  # fmt: skip
    gate[refused] = "needs 36 B of scratch a lane"
    steps = StepKernels(target.kernels, None, "test", gate)
    assert not steps.prepare(rows) and not steps.prepare(rows)


def test_a_refused_draft_head_refuses_its_step(gate, monkeypatch, flash_config):
    monkeypatch.setattr(kernels, "launcher", lambda key: _Launcher())
    _, draft = _served_plans(flash_config)
    rows = draft.block_rows
    assert any(isinstance(k, dh.DraftHeadBuild) for k in draft.kernels(rows))
    gate[dh.DraftHeadBuild] = "needs 36 B of scratch a lane"
    assert not StepKernels(draft.kernels, None, "test", gate).prepare(rows)
