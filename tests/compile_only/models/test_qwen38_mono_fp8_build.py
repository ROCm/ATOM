# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8-Flash-Next mono's block-FP8 family at compile time: its delta (GDN + MoE) and QSA layer programs build for
every served verify batch through the startup resource gate, with no more VGPR spill or scratch than the Quark MXFP4
family's; the Quark delta program with ATOM's own MXFP4 experts read in place (aiter's ``GateMode.SEPARATED``) builds
with no more than Mono's own copy, and ``Kernels`` composes every program for its expert layout; ``TargetRunner`` wires each
family's weights (the block-FP8 one binds ATOM's experts in place and packs every
layer at construction); and the one-row draft fallback leaves the block-FP8 checkpoint's drafter experts to ATOM's
MoE. Compiles on CPU (gfx950 AOT) but needs FlyDSL and
aiter, which the non-GPU CI job does not install; the family's checks and weight helpers are tested there
(``tests/test_qwen38_mono_fp8.py``)."""

from types import SimpleNamespace

import pytest
import torch
from aiter.ops.flydsl.moe_common import GateMode

from atom.model_ops.qwen4_exp.qsa_cache_rules import qsa_raw_rows_per_page
from atom.models.qwen38.mono.config import BATCHES, KV_BLOCK, SPEC
from atom.models.qwen38.mono.families import FP8BLOCK, QUARK
from atom.models.qwen38.mono.kernels import dual, recipe
from atom.models.qwen38.mono.kernels.blocks import moe_line
from atom.models.qwen38.mono.kernels.blocks.moe import FP8BLK, MXFP4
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


def _resources(kind, batch, family, gate_mode=None):
    """Every compiled resource entry of the program MI355X builds, each through the startup resource gate
    (``MonoKernel``), and the program's blocks. ``gate_mode``: the target experts' gate / up layout
    (``recipe.experts_gate_mode``; None: the family's default)."""
    blocks, prog = recipe.compose_layer(
        kind,
        Scenario(batch, SPEC),
        geo=G,
        table_width=4096,
        family=family,
        replay=REPLAY,
        gate_mode=gate_mode,
        raw_rows_per_page=qsa_raw_rows_per_page(KV_BLOCK, G.index_compress, SPEC - 1),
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
    return every, problems, blocks


# The CPU (gfx950 AOT) build of delta B4 spills 1 VGPR to 8 B of scratch in both families and with either Quark
# expert layout; the build on the device, which the startup gate checks, passes for all (every served deployment
# builds B1-B4 before it serves)
_CPU_AOT_SPILLS = {("delta", 4)}


@pytest.mark.parametrize("layer_kind", ["qsa", "mtp"])
def test_the_indexer_addresses_the_raw_rows_per_page_the_layer_is_built_with(
    layer_kind,
):
    """The target's and the drafter's ``Indexer`` take the raw-row count from ``compose_layer`` (``Kernels.raw_rows_per_page``,
    the count ``QSAPools`` checks the bound caches against), not from their own constants. 32 is a count the
    default ``ATOM_QSA_RAW_WINDOW`` (16) cannot give: a power of two that tiles the 64-token page and holds a step's
    ``compress_ratio + num_spec`` rows.
    """
    from atom.models.qwen38.mono.kernels.blocks.indexer import Indexer

    blocks, _ = recipe.compose_layer(
        layer_kind,
        Scenario(BATCHES[0], SPEC),
        geo=G,
        table_width=4096,
        raw_rows_per_page=32,
    )
    assert qsa_raw_rows_per_page(KV_BLOCK, G.index_compress, SPEC - 1) != 32
    assert [b.raw_rows_per_page for b in blocks if isinstance(b, Indexer)] == [32]


def test_the_indexer_has_no_default_raw_rows_per_page():
    """A new ``Indexer`` caller names its raw-row count: no default silently builds whole-page addressing over a
    windowed cache."""
    from atom.models.qwen38.mono.kernels.blocks.indexer import Indexer

    with pytest.raises(TypeError, match="raw_rows_per_page"):
        Indexer(G.indexer, kv_block=KV_BLOCK)
    assert (
        Indexer(
            G.indexer, kv_block=KV_BLOCK, raw_rows_per_page=KV_BLOCK
        ).raw_rows_per_page
        == 0
    )
    assert (
        Indexer(G.indexer, kv_block=KV_BLOCK, raw_rows_per_page=16).raw_rows_per_page
        == 16
    )


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("kind", ["delta", "qsa"])
def test_block_fp8_programs_pass_the_startup_gate_with_no_more_spill_than_mxfp4(
    kind, batch, tmp_path, monkeypatch
):
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    # the dual-copy programs MI355X builds where its home rule holds (``dual.available``: no device here)
    monkeypatch.setattr(dual, "available", lambda device=None: True)
    fp8, fp8_problems, _ = _resources(kind, batch, FP8BLOCK)
    mxfp4, mxfp4_problems, _ = _resources(kind, batch, QUARK)
    # (an SGPR spill goes to a VGPR lane, not to scratch, and the gate admits it where ``sgpr_spill_ok``)
    if (kind, batch) in _CPU_AOT_SPILLS:
        assert fp8_problems and fp8_problems == mxfp4_problems
    else:
        assert not fp8_problems and not mxfp4_problems
    for a, b in zip(fp8, mxfp4, strict=True):
        assert a["vgpr_spill"] <= b["vgpr_spill"] and a["scratch"] <= b["scratch"]


def _lines(blocks):
    return [b for b in blocks if isinstance(b, moe_line.LineMoE)]


@pytest.mark.parametrize("batch", BATCHES)
def test_atoms_own_experts_build_with_no_more_spill_than_the_copy(
    batch, tmp_path, monkeypatch
):
    """The Quark delta program (GDN + MoE) with ATOM's own MXFP4 experts read in place (``GateMode.SEPARATED``,
    ``weights.native_experts``: intermediate unpadded, gate rows then up rows) passes the startup gate with no more
    VGPR spill or scratch than with Mono's own ``GateMode.INTERLEAVE`` copy, and binds the experts in ATOM's layout.
    The addressing the kernel reads them through (``aiter_moe.expert_address``) is tested on CPU in
    tests/test_qwen38_mono.py.
    """
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(dual, "available", lambda device=None: True)
    nat, nat_problems, blocks = _resources("delta", batch, QUARK, GateMode.SEPARATED)
    own, own_problems, _ = _resources("delta", batch, QUARK, GateMode.INTERLEAVE)
    if ("delta", batch) in _CPU_AOT_SPILLS:
        assert nat_problems == own_problems
    else:
        assert not nat_problems and not own_problems
    for a, b in zip(nat, own, strict=True):
        assert a["vgpr_spill"] <= b["vgpr_spill"] and a["scratch"] <= b["scratch"]
    # the in-place build binds ATOM's layout: GateMode.SEPARATED, intermediate and down K unpadded
    lines = _lines(blocks)
    assert lines
    for line in lines:
        assert line.w13.gate_mode == GateMode.SEPARATED
        assert line.w13.fmt == MXFP4 and line.w13.n_stored == 2 * G.moe.inter
        assert line.w2.gate_mode is None and line.w2.k_stored == G.moe.inter


@pytest.mark.parametrize("kind", ["delta", "qsa"])
@pytest.mark.parametrize("gate_mode", [GateMode.INTERLEAVE, GateMode.SEPARATED])
def test_kernels_compose_every_program_for_their_expert_layout(
    gate_mode, kind, tmp_path, monkeypatch
):
    # the real ``Kernels.kernel``, the one the runner's programs come from (the runner wiring tests stand in for
    # ``Kernels``): its gate / up layout must reach ``compose_layer``, else the in-place experts are bound to programs
    # planned for Mono's padded, interleaved copy
    from atom.models.qwen38.mono import runner

    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(dual, "available", lambda device=None: True)
    composed = []

    class LayerKernel:  # (no launch: the composed blocks only)
        def __init__(self, program, blocks):
            composed.append(blocks)
            self.kernel = SimpleNamespace(buffers=lambda device: None)

    monkeypatch.setattr(runner, "LayerKernel", LayerKernel)
    # (no device here: nothing captures)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    kernels = runner.Kernels(
        "Qwen mono",
        (kind,),
        G,
        device="cpu",
        replay=REPLAY,
        family=QUARK,
        gate_mode=gate_mode,
    )
    kernels.kernel(kind, BATCHES[0], SPEC, 4096)
    (blocks,) = composed
    lines = _lines(blocks)
    assert lines
    for line in lines:
        assert line.w13.fmt == MXFP4 and line.w13.gate_mode == gate_mode
        if gate_mode == GateMode.SEPARATED:
            assert line.w13.n_stored == 2 * G.moe.inter
            assert line.w2.k_stored == G.moe.inter
        else:
            assert line.w13.n_stored > 2 * G.moe.inter
            assert line.w2.k_stored > G.moe.inter


class _Wiring:
    """``TargetRunner.__init__`` run for real with stand-ins for what it calls (``load_layer``, the experts' binders,
    ``Kernels``, ``Layer``): the calls it makes, in order."""

    WIDTH = 4096  # block-table entries: max_model_len 262144 on 64-token pages

    def __init__(self, monkeypatch, family, fused_shared=False, native=()):
        """``native``: the layers whose experts ``native_experts`` finds in ATOM's MXFP4 layout."""
        from atom.models.qwen38.mono import runner

        self.events, self.loads, self.layouts = [], [], []
        wiring = self

        class Kernels:
            def __init__(
                self,
                name,
                kinds,
                geo,
                replay=0,
                family=QUARK,
                wfmt=None,
                gate_mode=None,
            ):
                self.family, self.io, self.served = family, set(), set()
                self.wfmt = recipe.experts_fmt(family, wfmt)
                self.gate_mode = recipe.experts_gate_mode(family, gate_mode)

            def build(self, batch, spec, width):
                wiring.events.append(("build", batch, spec, width))
                # the expert format and gate / up layout this shape's programs are composed for
                # (``compose_layer(wfmt=, gate_mode=)``)
                wiring.layouts.append((self.wfmt, self.gate_mode))
                self.served.add((batch, spec, width))

            def kernel(self, kind, batch, spec, width):
                return SimpleNamespace(blocks=(kind, batch, spec, width)), None

        class Layer:
            def __init__(self, q, kernels, experts=None):
                self.index, self.kind, self.experts, self.next = (
                    q.index,
                    q.kind,
                    experts,
                    None,
                )

            def bind(self, blocks):
                wiring.events.append(("bind", self.index, blocks))

        def load_layer(index, checkpoint, geo, kind, **kw):
            self.loads.append(kw)
            return SimpleNamespace(index=index, kind=kind)

        def in_place(index, checkpoint, geo, moe, args):
            self.events.append(("fp8_experts_in_place", index, moe))
            return {"w13": index}

        def own(index, checkpoint, geo, args):
            self.events.append(("own_experts", index))
            return {"w13": index}

        def native_experts(layer, index, geo, args):
            self.events.append(("native_experts", index))
            if index in native:
                return {"w13": index}, ""
            return None, f"layer {index} not in layout"

        monkeypatch.setattr(runner, "Kernels", Kernels)
        monkeypatch.setattr(runner, "Layer", Layer)
        monkeypatch.setattr(runner, "load_layer", load_layer)
        monkeypatch.setattr(runner, "fp8_experts_in_place", in_place)
        monkeypatch.setattr(runner, "own_experts", own)
        monkeypatch.setattr(runner, "native_experts", native_experts)
        monkeypatch.setattr(runner, "VerifyPrep", lambda *a, **kw: None)
        monkeypatch.setattr(runner, "qsa_module", lambda layer: layer.self_attn)
        monkeypatch.setattr(dual, "available", lambda device=None: True)
        zeros = torch.zeros  # (no device here: the registered io buffers on the CPU)
        monkeypatch.setattr(
            torch, "zeros", lambda *a, device=None, **kw: zeros(*a, **kw)
        )
        kinds = ["delta", "delta", "delta", "qsa"]
        self.layers = [
            SimpleNamespace(
                mlp=SimpleNamespace(
                    experts=f"FusedMoE {i}",
                    shared_expert=None if fused_shared else object(),
                ),
                linear_attn=(
                    SimpleNamespace(attn=SimpleNamespace(layer_num=i))
                    if kind == "delta"
                    else None
                ),
                self_attn=object() if kind == "qsa" else None,
            )
            for i, kind in enumerate(kinds)
        ]
        inner = SimpleNamespace(
            layers=self.layers, hc_count=4, config=SimpleNamespace(hidden_size=8)
        )
        geo = SimpleNamespace(
            layers=len(kinds), ple_layers=(2,), layer_kind=lambda i: kinds[i]
        )
        config = SimpleNamespace(max_model_len=262144, kv_cache_block_size=64)
        self.runner = runner.TargetRunner(
            SimpleNamespace(model=inner), config, geo, "ckpt", family=family
        )


def test_the_block_fp8_runner_binds_atoms_experts_and_packs_every_layer_at_construction(
    monkeypatch,
):
    w = _Wiring(monkeypatch, FP8BLOCK)
    n = len(w.layers)
    # GDN b / a kept BF16 (not PTPC: ATOM keeps them at source precision), the shared expert a slot of the experts
    assert w.loads == [{"experts": False, "ba_ptpc": False, "shared_expert": False}] * n
    assert [e for e in w.events if e[0] == "fp8_experts_in_place"] == [
        ("fp8_experts_in_place", i, f"FusedMoE {i}") for i in range(n)
    ]
    assert not [e for e in w.events if e[0] == "own_experts"]
    # every served shape built, then every layer bound (packed) before the constructor returns: before ATOM sizes
    # the KV pool
    builds = [("build", b, SPEC, w.WIDTH) for b in BATCHES]
    binds = [
        ("bind", i, (layer.kind, 1, SPEC, w.WIDTH))
        for i, layer in enumerate(w.runner.layers)
    ]
    assert [e for e in w.events if e[0] in ("build", "bind")] == builds + binds


def test_the_quark_runner_keeps_mains_wiring(monkeypatch):
    w = _Wiring(monkeypatch, QUARK)
    n = len(w.layers)
    assert w.loads == [{"experts": False, "ba_ptpc": True, "shared_expert": True}] * n
    assert [e for e in w.events if e[0] == "own_experts"] == [
        ("own_experts", i) for i in range(n)
    ]
    assert not [e for e in w.events if e[0] in ("fp8_experts_in_place", "bind")]
    # layer 0 out of ATOM's layout: every program plans Mono's own padded copy
    assert [e for e in w.events if e[0] == "native_experts"] == [("native_experts", 0)]
    assert w.runner.kernels.gate_mode == GateMode.INTERLEAVE
    assert w.layouts == [(MXFP4, GateMode.INTERLEAVE)] * len(BATCHES)


def test_the_quark_runner_reads_atoms_experts_in_place_with_matching_programs(
    monkeypatch,
):
    w = _Wiring(monkeypatch, QUARK, native=range(4))
    n = len(w.layers)
    assert [e for e in w.events if e[0] == "native_experts"] == [
        ("native_experts", i) for i in range(n)
    ]
    assert not [e for e in w.events if e[0] in ("own_experts", "fp8_experts_in_place")]
    assert [layer.experts for layer in w.runner.layers] == [
        {"w13": i} for i in range(n)
    ]
    # the kernels carry ATOM's GateMode.SEPARATED, unpadded layout, and every served shape is composed for it
    # (``LineMoE``)
    assert w.runner.kernels.gate_mode == GateMode.SEPARATED
    assert w.layouts == [(MXFP4, GateMode.SEPARATED)] * len(BATCHES)


def test_a_later_layer_out_of_atoms_layout_turns_mono_off(monkeypatch):
    # layer 0 read in place, layer 2 not: one layout per program, so Mono refuses the deployment
    with pytest.raises(MonoUnsupported, match="layer 2 not in layout"):
        _Wiring(monkeypatch, QUARK, native=(0, 1, 3))


def test_the_block_fp8_runner_never_plans_atoms_mxfp4_layout(monkeypatch):
    w = _Wiring(monkeypatch, FP8BLOCK, native=range(4))
    assert not [e for e in w.events if e[0] == "native_experts"]
    assert w.layouts == [(FP8BLK, GateMode.SEPARATED)] * len(BATCHES)


@pytest.mark.parametrize("family", [QUARK, FP8BLOCK])
def test_kernels_built_outside_the_runner_plan_the_familys_default_experts(family):
    # (``Kernels`` holds the format and layout it is built with: nothing set by an earlier runner reaches it)
    from atom.models.qwen38.mono import runner

    kernels = runner.Kernels("Qwen mono", ("delta",), G, family=family)
    assert kernels.wfmt == (FP8BLK if family == FP8BLOCK else MXFP4)
    assert kernels.gate_mode == (
        GateMode.SEPARATED if family == FP8BLOCK else GateMode.INTERLEAVE
    )
    with pytest.raises(ValueError, match="expert format"):
        runner.Kernels("Qwen mono", ("delta",), G, family=FP8BLOCK, wfmt=MXFP4)
    with pytest.raises(ValueError, match="expert gate mode"):
        runner.Kernels(
            "Qwen mono", ("delta",), G, family=FP8BLOCK, gate_mode=GateMode.INTERLEAVE
        )


def test_a_fused_shared_expert_is_refused_on_the_block_fp8_checkpoint(monkeypatch):
    with pytest.raises(MonoUnsupported, match="fused"):
        _Wiring(monkeypatch, FP8BLOCK, fused_shared=True)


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
