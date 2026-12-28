# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The launches beside a mono model's layers go through the build gate: the
shared mono LM head gates its own builds at its bind (``MonoLmHead.prepare``),
so as a drafted model's verify head it takes ATOM's picks on a width whose
build the gate refuses, and is no V4.1 step's build; a V4.1 step whose other
launch beside the layers the gate refused (a spill or a broken rule) takes
the original path whole."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from models.deepseek_v41 import ci_deploy
from mono_head_peers import open_cpu_peers

from atom.config import get_hf_config
from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
from atom.model_ops.spec_sampling.verify.ratio_verify import RatioVerifySpec
from atom.model_ops.verify_ids import IdVerifiers
from atom.models.deepseek_v41.mono import build_plan as bp
from atom.models.deepseek_v41.mono.kernels import compress as cp
from atom.models.deepseek_v41.mono.kernels import draft_ctx as dc
from atom.models.deepseek_v41.mono.kernels import draft_head as dh
from atom.models.deepseek_v41.mono.kernels import engram as eg
from atom.mono.lm_head import head as head_module
from atom.mono.lm_head import kernel as lk
from atom.mono.lm_head.head import MonoArgmaxVerifyHead
from atom.mono.lm_head.ratio_launch import RatioHeadBuild
from atom.mono.lm_head.ratio_plan import ratio_verify_builds
from atom.mono.runtime import kernels
from atom.mono.runtime import step_kernels as step_kernels_module
from atom.mono.runtime.step_kernels import StepKernels

# DeepSeek-V4.1-Flash's config.json, committed with the V4.1 test fixtures.
FLASH_CONFIG_DIR = Path(__file__).parents[1] / "models" / "deepseek_v41" / "fixtures"


class _Launcher:
    def __call__(self, *args):  # the compile-only call: nothing to compile
        pass


class _Fallback:
    def sample_token_ids(self, hidden):
        return "triton"


class _NothingPreloaded:
    """``aot.preloader``'s stand-in holding no key: the head's every width
    built at its bind and held to the gate there (``StepKernels``)."""

    def __init__(self, keys):
        self.keys = list(keys)

    def start(self):
        return self

    def launchers(self, keys):
        return None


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


@pytest.fixture
def prepared_head(gate, monkeypatch, flash_config):
    """V4.1-Flash's TP8 head of DSpark's requests for a lossless drafter (its
    shard on the CPU, one element broadcast: nothing reads it), prepared
    (``MonoLmHead.prepare``) from a preloader holding nothing -> the head;
    its widths -- those it has builds at."""
    monkeypatch.setattr(kernels, "launcher", lambda key: _Launcher())
    monkeypatch.setattr(head_module.aot, "preloader", _NothingPreloaded)
    tp, num_tokens_per_req = 8, flash_config.dspark_block_size + 1
    vocab_shard_size = flash_config.vocab_size // tp
    weight = torch.zeros((), dtype=torch.bfloat16).expand(
        vocab_shard_size, flash_config.hidden_size
    )
    temps, top_ps = torch.ones(16), torch.ones(16)
    verifiers = IdVerifiers(
        num_tokens_per_req, "cpu", None, lambda: temps, lambda: top_ps
    )
    ratio_builds = ratio_verify_builds(
        RatioVerifySpec(False, True), num_tokens_per_req, flash_config.vocab_size, tp
    )

    def prepare():
        head = head_module.MonoLmHead(
            weight, None, tp, 48, verifiers, None, ratio_builds
        )

        open_cpu_peers(head_module, head)
        head.prepare(None)
        widths = list(head.plan.picks)
        assert widths and all(n in head.plan.ratio for n in widths)
        return head, widths

    return prepare


@pytest.mark.parametrize(
    "reject_picks, reject_ratio", [(True, True), (True, False), (False, True)]
)
def test_a_verify_head_width_the_gate_refuses_takes_the_fallback(
    gate, prepared_head, caplog, monkeypatch, reject_picks, reject_ratio
):
    """Each mode falls back independently when its build is refused."""
    if reject_picks:
        gate[lk.PicksBuild] = "picks needs 52 B of scratch a lane"
    if reject_ratio:
        gate[RatioHeadBuild] = "ratio needs 52 B of scratch a lane"
    with caplog.at_level("WARNING", logger="atom"):
        head, widths = prepared_head()
    assert "needs 52 B of scratch" in caplog.text
    verify = MonoArgmaxVerifyHead(head, _Fallback())
    monkeypatch.setattr(head, "launch", lambda hidden: "mono")
    for num_tokens in widths:
        assert verify.samples_top_p(num_tokens) is not reject_picks
        assert head.verifies_ratio(num_tokens) is not reject_ratio
        hidden = torch.empty(num_tokens, head.hidden, dtype=torch.bfloat16)
        assert verify.sample_token_ids(hidden) == ("triton" if reject_picks else "mono")


def test_a_verify_head_width_the_gate_passes_takes_the_launch(
    prepared_head, monkeypatch
):
    """Held at the bind: the launch of the width's held build."""
    head, widths = prepared_head()
    launched = []
    monkeypatch.setattr(
        head_module, "_run_compiled", lambda launcher, *a: launched.append(launcher)
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(head, "verify", lambda num_tokens: "mono")
    verify = MonoArgmaxVerifyHead(head, _Fallback())
    num_tokens = widths[0]
    assert all(verify.samples_top_p(n) and head.verifies_ratio(n) for n in widths)
    hidden = torch.zeros(num_tokens, head.hidden, dtype=torch.bfloat16)
    assert verify.sample_token_ids(hidden) == "mono"
    assert launched == [head.picks_kernels[num_tokens][head.plan.picks[num_tokens]]]


@pytest.fixture
def flash_config():
    return get_hf_config(str(FLASH_CONFIG_DIR))


def _served_plans(config):
    """TP8 DSpark's target plan with every launch beside the layers the
    config serves, and its DSpark draft's with the draft head at every
    request count it serves."""
    deploy = ci_deploy.deploy(
        SimpleNamespace(bp=bp, fp4_mfma=FP4_MFMA, config=config), {"tp": 8}
    )
    target = bp.of_target_config(config, deploy).with_scratch_placed()
    assert target.lm_head_keys and target.engram_eps and target.draft_ctx_eps
    draft = bp.of_draft_config(config, replace(deploy, embed_peer=True))
    assert draft.draft_head_keys
    return target, draft.with_scratch_placed()


def test_a_refused_lm_head_leaves_its_step_to_run(gate, monkeypatch, flash_config):
    """The LM head gates its own builds (``MonoLmHead.prepare``): none is a
    step's, so a width its gate refuses takes the original head alone."""
    monkeypatch.setattr(kernels, "launcher", lambda key: _Launcher())
    target, _ = _served_plans(flash_config)
    rows = target.lm_head_keys[0].num_tokens
    gate[lk.PicksBuild] = "needs 36 B of scratch a lane"
    assert StepKernels(target.kernels, None, "test", gate).prepare(rows)


@pytest.mark.parametrize(
    "refused", [eg.EngramBuild, dc.DraftCtxBuild, cp.CompressBuild]
)
def test_a_refused_launch_beside_the_layers_refuses_its_step(
    gate, monkeypatch, flash_config, refused
):
    """Its key is one of the step's (``StepPlan.kernels``), so a refusal on
    it refuses the whole step: nothing rebuilt or left out."""
    monkeypatch.setattr(kernels, "launcher", lambda key: _Launcher())
    target, _ = _served_plans(flash_config)

    def has_refused_key(num_rows):
        return any(isinstance(key, refused) for key in target.kernels(num_rows))

    rows = next(filter(has_refused_key, range(1, target.max_rows + 1)))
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
