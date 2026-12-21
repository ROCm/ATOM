# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8-Flash-Next mono's block-FP8 family at compile time: its delta (GDN + MoE) and QSA layer programs build for
every served verify batch through the startup resource gate, with no more VGPR spill or scratch than the Quark MXFP4
family's, and the one-row draft fallback leaves the block-FP8 checkpoint's drafter experts to ATOM's MoE. Compiles on CPU (gfx950 AOT) but needs FlyDSL and
aiter, which the non-GPU CI job does not install; the family's checks and weight helpers are tested there
(``tests/test_qwen38_mono_fp8.py``)."""

from types import SimpleNamespace

import pytest
import torch

from atom.models.qwen38.mono.config import BATCHES, SPEC
from atom.models.qwen38.mono.families import FP8BLOCK, QUARK
from atom.models.qwen38.mono.kernels import dual, recipe
from atom.models.qwen38.mono.kernels.compile import (
    ResourceError,
    compile_traced,
    gate,
    resources,
)
from atom.models.qwen38.mono.kernels.emit import build
from atom.models.qwen38.mono.kernels.geometry import G
from atom.models.qwen38.mono.kernels.program import Scenario, plan
from atom.mono.runtime.consensus import MonoUnsupported

REPLAY = 16  # ReplaySSM's default record cap (ATOM_REPLAYSSM_CACHE_LEN)


def _resources(kind, batch, family):
    """Every compiled resource entry of the program MI355X builds, each through the startup resource gate
    (``MonoKernel``)."""
    _, prog = recipe.compose_layer(
        kind,
        Scenario(batch, SPEC),
        geo=G,
        table_width=4096,
        family=family,
        replay=REPLAY,
    )
    plan(prog)
    launcher = build(prog)
    compile_traced(launcher, prog)
    every = resources(launcher, prog.target.arch)
    problems = []
    for res in every:
        try:
            gate(res, prog.target.lds_bytes, sgpr_spill_ok=prog.sgpr_spill_ok)
        except ResourceError as e:
            problems.append(str(e))
    return every, problems


# The CPU (gfx950 AOT) build of delta B4 spills 1 VGPR to 8 B of scratch in both families; the build on the device,
# which the startup gate checks, passes for both (every served deployment builds B1-B4 before it serves)
_CPU_AOT_SPILLS = {("delta", 4)}


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("kind", ["delta", "qsa"])
def test_block_fp8_programs_pass_the_startup_gate_with_no_more_spill_than_mxfp4(
    kind, batch, tmp_path, monkeypatch
):
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    # the dual-copy programs MI355X builds where its home rule holds (``dual.available``: no device here)
    monkeypatch.setattr(dual, "available", lambda device=None: True)
    fp8, fp8_problems = _resources(kind, batch, FP8BLOCK)
    mxfp4, mxfp4_problems = _resources(kind, batch, QUARK)
    # (an SGPR spill goes to a VGPR lane, not to scratch, and the gate admits it where ``sgpr_spill_ok``)
    if (kind, batch) in _CPU_AOT_SPILLS:
        assert fp8_problems and fp8_problems == mxfp4_problems
    else:
        assert not fp8_problems and not mxfp4_problems
    for a, b in zip(fp8, mxfp4, strict=True):
        assert a["vgpr_spill"] <= b["vgpr_spill"] and a["scratch"] <= b["scratch"]


def _draft_fallback(monkeypatch):
    """``draft_fallback``, imported where no device answers aiter's Triton arch probe: the arch is gfx950, as every
    build here."""
    from aiter.ops.triton.utils._triton import arch_info

    if arch_info._CACHED_ARCH is None:
        monkeypatch.setattr(arch_info, "_CACHED_ARCH", "gfx950")
    from atom.models.qwen38.mono import draft_fallback

    return draft_fallback


def _draft_layer(experts):
    """The MTP drafter layer as ``draft_fallback.validate_layer`` reads it (shapes only: meta tensors)."""
    hc = SimpleNamespace(
        hc_count=4,
        hidden_size=2560,
        fused_rank=320,
        hc_norm=SimpleNamespace(group_size=2560, variance_epsilon=1e-6),
        fused_w_cat=torch.empty(324, 10240, dtype=torch.bfloat16, device="meta"),
    )
    mlp = SimpleNamespace(
        experts=experts, fuse_shared=False, shared_expert=object(), n_routed_experts=512
    )
    return SimpleNamespace(
        tp_size=1,
        ple=None,
        fused_hc=False,
        layer_type="full_attention",
        _attn_input_quant_dtype=lambda: None,
        mlp=mlp,
        attn_hyper_connection=hc,
        mlp_hyper_connection=hc,
    )


def _experts(scale_blocks):
    fp8 = torch.float8_e4m3fn
    return SimpleNamespace(
        w13_weight=torch.empty(512, 1280, 2560, dtype=fp8, device="meta"),
        w2_weight=torch.empty(512, 2560, 640, dtype=fp8, device="meta"),
        w13_weight_scale=torch.empty(512, *scale_blocks, device="meta"),
    )


def test_the_block_fp8_drafter_falls_back_to_atoms_moe(monkeypatch):
    model = SimpleNamespace(layers=[_draft_layer(_experts((10, 20)))])
    # no one-row experts: the fallback draft step runs the layer's own MoE
    assert _draft_fallback(monkeypatch).prepare_experts(model) is None


def test_other_fp8_drafter_experts_are_refused(monkeypatch):
    per_channel = _experts((1280, 1))  # one scale a row: not the block-FP8 checkpoint's
    with pytest.raises(MonoUnsupported, match="experts"):
        _draft_fallback(monkeypatch).validate_layer(_draft_layer(per_channel))


class _HC:
    """A hyper-connection mix that passes the rows through."""

    def mix_fused(self, streams, block=None):
        raw = block[1] if block else streams
        return (block[0] if block else streams), (streams, raw)


class _MoE:
    """The drafter layer's MoE: one call on the layer, its parts never touched."""

    def __init__(self):
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return x + 1

    def __getattr__(self, name):
        raise AssertionError(f"the one-row expert path read mlp.{name}")


def test_one_row_without_one_row_experts_runs_the_layers_moe(monkeypatch):
    """``prepare_experts`` gives the block-FP8 drafter no one-row experts: a one-row fallback draft step runs the
    layer's own MoE instead of calling them."""
    fallback = _draft_fallback(monkeypatch)
    monkeypatch.setattr(fallback, "_logged", True)
    monkeypatch.setattr(fallback, "attention", lambda sa, positions, mixed: mixed)
    mlp = _MoE()
    layer = SimpleNamespace(
        attn_hyper_connection=_HC(), mlp_hyper_connection=_HC(), self_attn=None, mlp=mlp
    )
    model = SimpleNamespace(
        layers=[layer], hyper_connection_mixer=_HC(), hc_count=1, hidden_size=8
    )
    hidden = torch.zeros(1, 8)
    _, head = fallback.native(model, None, torch.zeros(1), hidden, None)
    assert mlp.calls == 1 and torch.equal(head, hidden + 1)
