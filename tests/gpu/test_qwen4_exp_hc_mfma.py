# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The two-launch FlyDSL MFMA hyper-connection mix (`hc_mfma`, gfx950): its
results against the five-launch path, and which mixes take it."""

import contextlib
import importlib.util
import inspect
import types

import pytest
import torch

HIDDEN, HC, LOWRANK = 2560, 4, 320
BF16 = torch.bfloat16


pytestmark = pytest.mark.arch("gfx950")  # hc_mfma is gfx950 only


@pytest.fixture(autouse=True)
def _fresh_mfma_target():
    """`_mfma_target` reads the switch and the arch once a process; the tests
    change both."""
    from atom.model_ops.qwen4_exp import hyperconnection

    hyperconnection._mfma_target.cache_clear()
    yield
    hyperconnection._mfma_target.cache_clear()


def _hc(
    monkeypatch,
    prefix="model.layers.0.attn_hyper_connection",
    inject=True,
    hidden=HIDDEN,
    lowrank=LOWRANK,
    dtype=BF16,
    hc=HC,
    load=True,
    eps=1e-6,
    drafter=False,
):
    from atom.model_ops import linear
    from atom.model_ops.qwen4_exp import hyperconnection

    group = types.SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(linear, "get_tp_group", lambda: group)
    torch.manual_seed(0)
    hc = hyperconnection.Qwen4ExpHyperConnection(
        hidden,
        hc,
        lowrank,
        has_block_inject=inject,
        eps=eps,
        prefix=prefix,
        drafter=drafter,
    ).to(device="cuda", dtype=dtype)
    with torch.no_grad():
        hc.hc_norm.weight.normal_(0, 0.1)
        for p in hc.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.02)
    if load:
        hc.process_weights_after_loading()
    return hc


def _inputs(m, combine):
    streams = torch.randn(m, HC * HIDDEN, dtype=BF16, device="cuda")
    pending = None
    if combine:
        pending = (
            torch.randn(m, HIDDEN, dtype=BF16, device="cuda"),
            torch.randn(m, HC, dtype=BF16, device="cuda"),
        )
    return streams, pending


def _in_hipgraph(monkeypatch, on=True):
    """The cudagraph capture loop's forward context, the one window where the
    MFMA mix runs."""
    from atom.utils.forward_context import get_forward_context

    monkeypatch.setattr(get_forward_context(), "in_hipgraph", on)


@contextlib.contextmanager
def _five_launch(hc):
    """The same module routed as one without `_mfma`: the reference."""
    bound = hc.small_rows_max
    hc.small_rows_max = hc.rows_max
    try:
        yield
    finally:
        hc.small_rows_max = bound


def _spy(monkeypatch, in_hipgraph=True):
    from atom.model_ops.qwen4_exp.ops import hc_mfma

    _in_hipgraph(monkeypatch, in_hipgraph)
    calls = []
    real = hc_mfma.mix_fused
    monkeypatch.setattr(
        hc_mfma, "mix_fused", lambda *a, **kw: calls.append(a) or real(*a, **kw)
    )
    return calls


@pytest.mark.parametrize("inject", [True, False])
@pytest.mark.parametrize("combine", [False, True])
@pytest.mark.parametrize("m", [3, 4, 16, 17, 33, 36])
def test_mfma_mix_matches_five_launch_path(monkeypatch, inject, combine, m):
    hc = _hc(monkeypatch, inject=inject)
    assert hc._mfma is not None
    calls = _spy(monkeypatch)
    streams, pending = _inputs(m, combine)
    mixed, (h, raw) = hc.mix_fused(streams, pending)
    mixed_q, quantized, (h_q, raw_q) = hc.mix_fused_quant(
        streams, pending, torch.float8_e4m3fn
    )
    assert len(calls) == 2
    with _five_launch(hc):
        ref_mixed, (ref_h, ref_raw) = hc.mix_fused(streams, pending)
    assert len(calls) == 2
    assert mixed.shape == ref_mixed.shape and h.shape == ref_h.shape
    # The combine is the same elementwise op; the down operand rounds
    # bf16(x * (1 + w)) instead of bf16(x * rstd * (1 + w)).
    torch.testing.assert_close(h, ref_h, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(mixed, ref_mixed, atol=2e-2, rtol=2e-2)
    if inject:
        # K = 10240 dot products of the differently rounded operand: single
        # logits move by a few bf16 ulps of the logit scale.
        torch.testing.assert_close(raw, ref_raw, atol=6e-2, rtol=2e-2)
    else:
        assert raw is None and ref_raw is None
    # No fused FP8 quant on this path, and the same bits as `mix_fused`.
    assert quantized is None
    torch.testing.assert_close(mixed_q, mixed, atol=0, rtol=0)
    torch.testing.assert_close(h_q, h, atol=0, rtol=0)
    if inject:
        torch.testing.assert_close(raw_q, raw, atol=0, rtol=0)
    if not combine:
        assert h.data_ptr() == streams.data_ptr()


def test_mfma_mix_chains_its_own_pending(monkeypatch):
    """A layer's (block, raw) feeds the next mix, as in the decoder."""
    a, b = _hc(monkeypatch), _hc(monkeypatch, prefix="model.layers.0.mlp_h")
    streams, _ = _inputs(8, False)
    block = torch.randn(8, HIDDEN, dtype=BF16, device="cuda")
    calls = _spy(monkeypatch)
    _, (h, raw) = a.mix_fused(streams, None)
    assert raw.is_contiguous()
    mixed, (h2, _) = b.mix_fused(h, (block, raw))
    assert len(calls) == 2
    with _five_launch(b):
        ref_mixed, (ref_h2, _) = b.mix_fused(h, (block, raw))
    torch.testing.assert_close(h2, ref_h2, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(mixed, ref_mixed, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("m", [1, 2, 37, 136])
def test_rows_outside_the_range_keep_the_five_launch_path(monkeypatch, m):
    hc = _hc(monkeypatch)
    calls = _spy(monkeypatch)
    hc.mix_fused(*_inputs(m, True))
    assert not calls


def test_mtp_drafter_and_switch_keep_the_five_launch_path(monkeypatch):
    """The drafter role is a constructor option, not the module's name."""
    drafter = _hc(monkeypatch, prefix="mtp.hyper_connection_mixer", drafter=True)
    assert drafter._mfma is None
    assert drafter.small_rows_max == drafter.rows_max
    assert _hc(monkeypatch, prefix="mtp.layers.0.attn_hyper_connection")._mfma
    from atom.model_ops.qwen4_exp import hyperconnection

    monkeypatch.setenv("ATOM_QWEN4_EXP_HC_MFMA", "0")
    hyperconnection._mfma_target.cache_clear()  # a process reads it once
    assert _hc(monkeypatch)._mfma is None


def test_the_mtp_drafter_builds_its_hyper_connections_as_the_drafters(monkeypatch):
    """`Qwen4ExpMultiTokenPredictor` passes `drafter=True` to its layer's
    two hyper-connections (through `Qwen4ExpDecoderLayer`) and its mixer."""
    from torch import nn

    from atom.models import qwen4_exp_mtp as mtp

    built = []

    def record(name):
        def make(*args, **kwargs):
            built.append((name, kwargs.get("drafter")))
            return nn.Identity()

        return make

    monkeypatch.setattr(mtp, "Qwen4ExpDecoderLayer", record("layer"))
    monkeypatch.setattr(mtp, "Qwen4ExpHyperConnection", record("mixer"))
    for name in ("VocabParallelEmbedding", "ReplicatedLinear"):
        monkeypatch.setattr(mtp, name, lambda *a, **kw: nn.Identity())
    monkeypatch.setattr(mtp, "_moe_needs_quantized_weights", lambda: True)
    monkeypatch.setattr(mtp, "_Qwen4ExpQuantizationConfig", lambda qc: qc)
    hf = types.SimpleNamespace(
        mtp={},
        num_hidden_layers=40,
        hc_count=HC,
        hidden_size=HIDDEN,
        hc_lowrank=LOWRANK,
        rms_norm_eps=1e-6,
        vocab_size=16,
        ple_layer_ids=[],
    )
    mtp.Qwen4ExpMultiTokenPredictor(
        types.SimpleNamespace(hf_config=hf, model="", quant_config=None)
    )
    assert built == [("layer", True), ("mixer", True)]

    from atom.models import qwen4_exp

    layer_hcs = []
    monkeypatch.setattr(
        qwen4_exp,
        "Qwen4ExpHyperConnection",
        lambda **kw: layer_hcs.append(kw["drafter"]) or nn.Identity(),
    )
    monkeypatch.setattr(qwen4_exp, "get_tensor_model_parallel_world_size", lambda: 1)
    # stops right after the hyper-connections, at the layer type
    with pytest.raises(ValueError, match="Invalid layer_type"):
        qwen4_exp.Qwen4ExpDecoderLayer(
            types.SimpleNamespace(hf_config=hf), "no_such_layer", drafter=True
        )
    assert layer_hcs == [True, True]


def test_other_geometry_dtype_or_arch_builds_no_mfma(monkeypatch):
    """The kernels are compiled for 4 x 2560 BF16 streams, rank 320, gfx950."""
    from atom.model_ops.qwen4_exp import hyperconnection

    assert _hc(monkeypatch, hidden=2048, lowrank=256)._mfma is None
    assert _hc(monkeypatch, hidden=2048)._mfma is None
    assert _hc(monkeypatch, hc=2)._mfma is None
    assert _hc(monkeypatch, lowrank=256)._mfma is None
    assert _hc(monkeypatch, dtype=torch.float16)._mfma is None
    monkeypatch.setattr(hyperconnection, "get_gfx_runtime", lambda: "gfx942")
    hyperconnection._mfma_target.cache_clear()
    assert _hc(monkeypatch)._mfma is None


def test_the_route_is_bound_at_load(monkeypatch):
    """Only a hyper-connection with `_mfma` routes 3..36 tokens off the norm +
    GEMMs, and only those mixes read the forward context: one without `_mfma`
    and every mix of 1, 2 or 37+ tokens does what `main` does."""
    from atom.model_ops.qwen4_exp import hyperconnection
    from atom.model_ops.qwen4_exp.ops import hc_mfma

    assert hyperconnection.HC_MFMA_ROWS_MAX == hc_mfma.MAX_ROWS
    unloaded = _hc(monkeypatch, load=False)
    assert unloaded._mfma is None and unloaded.small_rows_max == unloaded.rows_max
    unloaded.after_weight_update()  # a sync before loading finds nothing to do
    target = _hc(monkeypatch)
    assert (target.rows_max, target.small_rows_max) == (2, 36)
    drafter = _hc(monkeypatch, drafter=True)
    assert drafter.small_rows_max == drafter.rows_max == 2

    reads = []
    real = hyperconnection.get_forward_context
    monkeypatch.setattr(
        hyperconnection,
        "get_forward_context",
        lambda: reads.append(1) or real(),
    )
    _in_hipgraph(monkeypatch, False)
    for hc, m, expected in [
        (target, 2, 0),
        (target, 37, 0),
        (target, 3, 1),
        (target, 36, 1),
        (drafter, 8, 0),
    ]:
        reads.clear()
        hc.mix_fused(*_inputs(m, True))
        assert len(reads) == expected, (hc.drafter, m)


def test_the_kernels_are_built_in_the_launched_configuration_only():
    """`down` / `up` take only the token count, the pending flag, the outputs
    and eps; the scratch fits the largest launch, `MAX_ROWS` tokens."""
    from atom.model_ops.qwen4_exp.ops import hc_mfma

    assert list(inspect.signature(hc_mfma.build_down.__wrapped__).parameters) == [
        "rows",
        "pending",
        "outputs",
        "eps",
    ]
    assert list(inspect.signature(hc_mfma.build_up.__wrapped__).parameters) == [
        "rows",
        "eps",
    ]
    with pytest.raises(AssertionError):
        hc_mfma.build_down(hc_mfma.MAX_ROWS + 1, True, 324, 1e-6)
    with pytest.raises(AssertionError):
        hc_mfma.build_up(hc_mfma.MAX_ROWS + 1, 1e-6)
    scratch = hc_mfma._Scratch(torch.device("cuda"))
    chunks = hc_mfma.WIDTH // hc_mfma.DOWN_CHUNK
    tiles = hc_mfma.down_tiles(324, hc_mfma.DOWN_O_TILE)
    tiles_t = hc_mfma.MAX_TILES
    assert (chunks, tiles, tiles_t) == (20, 11, 3)
    assert scratch.part.numel() == chunks * tiles * 2 * tiles_t * 64 * 4
    assert scratch.sq.numel() == tiles * chunks * tiles_t * 16
    assert scratch.count.numel() == tiles


def test_the_kernels_use_the_shared_flydsl_helpers():
    """No copy of `atom.mono.device.ops`: the kernels import its helpers."""
    from atom.model_ops.qwen4_exp.ops import hc_mfma
    from atom.mono.device import ops

    for name in ("CM_DEV", "hw_exp2", "hw_rcp", "hw_rsq", "kernel_symbol"):
        assert getattr(hc_mfma, name) is getattr(ops, name)
    for name in ("launcher", "mfma_bf16", "rsrc", "xred"):
        assert getattr(hc_mfma, name) is getattr(ops, name)
    assert importlib.util.find_spec("atom.model_ops.qwen4_exp.ops.hc_mfma_ops") is None


def test_compiled_launches_compile_each_key_once(monkeypatch):
    """The compile-once handles `hc_mfma` and `sp_sdma` share."""
    import flydsl.compiler as flyc

    from atom.model_ops.qwen4_exp.flydsl_handles import CompiledLaunches

    log = []

    def compile_(launch, *args):
        log.append(("compile", launch, args))
        return lambda *a: log.append(("handle", launch, a))

    monkeypatch.setattr(flyc, "compile", compile_)
    launches = CompiledLaunches()
    launches(("a", 0), "a", 1, 2)
    launches(("a", 0), "a", 3, 4)
    launches(("a", 1), "a", 5, 6)
    assert log == [
        ("compile", "a", (1, 2)),
        ("handle", "a", (3, 4)),
        ("compile", "a", (5, 6)),
    ]


def test_weight_cache_ships_the_mfma_weights(monkeypatch):
    """With ATOM_PRELOAD a client takes `_mfma` from the daemon's export."""
    from atom.model_loader.weight_cache import export

    hc = _hc(monkeypatch, load=False)
    before = export.snapshot(hc)
    hc.process_weights_after_loading()
    assert hc._mfma is not None
    exp = export.build_export(hc, before, export.snapshot(hc))
    assert exp["unshippable"] == []


def test_a_token_count_compiles_once(monkeypatch):
    """Later calls go through the compiled handles: no new trace or compile
    (a traced FlyDSL launcher call costs ~25 ms of host time)."""
    import flydsl.compiler as flyc

    hc = _hc(monkeypatch)
    _in_hipgraph(monkeypatch)
    streams, pending = _inputs(5, True)
    first, _ = hc.mix_fused(streams, pending)
    compiled = []
    real = flyc.compile
    monkeypatch.setattr(
        flyc, "compile", lambda *a, **kw: compiled.append(a) or real(*a, **kw)
    )
    again, _ = hc.mix_fused(streams, pending)
    assert compiled == []
    torch.testing.assert_close(again, first, atol=0, rtol=0)


def test_mfma_mix_reads_the_module_weights_at_each_call(monkeypatch):
    """A rollout sleep rebinds the parameters to new storage: the mix reads
    the module's weights then, as the five-launch path does."""
    hc = _hc(monkeypatch)
    calls = _spy(monkeypatch)
    streams, pending = _inputs(8, True)
    hc.mix_fused(streams, pending)  # the first mix, before the rebind
    with torch.no_grad():
        up = hc.input_mix_weight_up.weight
        up.data = torch.randn_like(up) * 0.05
    mixed, _ = hc.mix_fused(streams, pending)
    assert len(calls) == 2
    with _five_launch(hc):
        ref, _ = hc.mix_fused(streams, pending)
    torch.testing.assert_close(mixed, ref, atol=2e-2, rtol=2e-2)


def test_weight_update_refreshes_the_f32_norm_copy(monkeypatch):
    """A rollout sync (`after_weight_update`) or a weight cache daemon's load
    (`post_load`) writes the parameters in place; the captured MFMA mixes read
    the f32 norm copy by pointer, so the hook must refresh it in place, outside
    the inference mode the capture loop made it under."""
    from atom.model_loader.weight_cache.export import (
        post_load_refusal,
        run_post_load_hooks,
    )

    hc = _hc(monkeypatch)
    assert hc._mfma.hc_norm.weight is None  # made by the first MFMA mix
    hc.after_weight_update()  # nothing to refresh yet
    run_post_load_hooks(hc)
    _in_hipgraph(monkeypatch)
    with torch.inference_mode():  # as `ModelRunner.capture_cudagraph`
        hc.mix_fused(*_inputs(4, True))
    copy = hc._mfma.hc_norm.weight
    assert copy.is_inference()
    ptr = copy.data_ptr()
    for refresh in (hc.after_weight_update, lambda: run_post_load_hooks(hc)):
        with torch.no_grad():
            hc.hc_norm.weight.normal_(0, 0.1)
        refresh()
        assert hc._mfma.hc_norm.weight.data_ptr() == ptr
        torch.testing.assert_close(copy, hc.hc_norm.weight.float(), rtol=0, atol=0)
    assert post_load_refusal(hc) is None  # a daemon load may go on
    # A sync also reaches every hyper-connection that built no MFMA weights.
    drafter = _hc(monkeypatch, prefix="mtp.hyper_connection_mixer", drafter=True)
    assert drafter._mfma is None
    drafter.after_weight_update()


def test_an_epsilon_with_a_decimal_point_names_its_kernels(monkeypatch):
    """eps 1e-4 renders as `0.0001`: `kernel_symbol` makes it one word
    `launcher` can name, and the mix runs."""
    from atom.mono.plan.build_key import kernel_symbol

    assert kernel_symbol("k", e=1e-4) == "_ZN4atom9k_e0_0001E"
    hc = _hc(monkeypatch, eps=1e-4)
    calls = _spy(monkeypatch)
    streams, pending = _inputs(4, True)
    mixed, _ = hc.mix_fused(streams, pending)
    assert len(calls) == 1
    with _five_launch(hc):
        ref, _ = hc.mix_fused(streams, pending)
    torch.testing.assert_close(mixed, ref, atol=2e-2, rtol=2e-2)


def _column_slice(t, pad):
    wide = torch.zeros(t.shape[0], pad + t.shape[1], dtype=t.dtype, device=t.device)
    wide[:, pad:] = t
    return wide[:, pad:]


def test_strided_pending_or_row_range_inputs_keep_the_five_launch_path(monkeypatch):
    """Operands the MFMA kernels do not read as dense rows take the
    five-launch path, with the contiguous operands' results."""
    m = 8
    hc = _hc(monkeypatch)
    calls = _spy(monkeypatch)
    streams, (block, raw) = _inputs(m, True)
    cases = [
        # The five-launch path's inject logits are a column slice of its GEMM.
        (block, _column_slice(raw, LOWRANK)),
        # A row-strided block output (the pending combine's other operand).
        (_column_slice(block, HIDDEN), raw),
    ]
    got = [hc.mix_fused(streams, pending) for pending in cases]
    hc.mix_fused_rows(
        streams,
        (block, raw),
        slice(0, m),
        mixed_out=torch.empty(m, HIDDEN, dtype=BF16, device="cuda"),
        h_out=torch.empty(m, HC * HIDDEN, dtype=BF16, device="cuda"),
        raw_out=None,
    )
    assert not calls
    with _five_launch(hc):
        ref_mixed, (ref_h, ref_raw) = hc.mix_fused(streams, (block, raw))
    for mixed, (h_new, raw_new) in got:
        # The streams are elementwise; the mix and the logits go through the
        # GEMMs, which differ by an ulp between two calls on the same input.
        torch.testing.assert_close(h_new, ref_h, atol=0, rtol=0)
        torch.testing.assert_close(mixed, ref_mixed, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(raw_new, ref_raw, atol=6e-2, rtol=2e-2)


def test_a_strided_up_weight_keeps_the_five_launch_path(monkeypatch):
    """`hc_mfma` reads the up weight as dense [HC * HIDDEN, RANK] rows."""
    hc = _hc(monkeypatch)
    calls = _spy(monkeypatch)
    up = hc.input_mix_weight_up.weight
    padded = torch.zeros(up.shape[0], up.shape[1] + 64, dtype=BF16, device="cuda")
    padded[:, : up.shape[1]] = up.data
    up.data = padded[:, : up.shape[1]]
    assert not up.is_contiguous()
    hc.mix_fused(*_inputs(8, True))
    assert not calls


def test_eager_forwards_keep_the_five_launch_path(monkeypatch):
    """Outside the capture loop (an eager prefill extend of a few tokens)."""
    hc = _hc(monkeypatch)
    calls = _spy(monkeypatch, in_hipgraph=False)
    hc.mix_fused(*_inputs(8, True))
    hc.mix_fused_quant(*_inputs(8, True), torch.float8_e4m3fn)
    assert not calls


@pytest.mark.parametrize("m", [4, 36])
def test_mfma_mix_replays_in_a_cuda_graph(monkeypatch, m):
    """Recorded inside a capture, then replayed on new inputs: the same bits
    as an eager mix of those inputs."""
    hc = _hc(monkeypatch)
    calls = _spy(monkeypatch)
    streams, pending = _inputs(m, True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mixed, (h, raw) = hc.mix_fused(streams, pending)
    assert len(calls) == 1
    for seed in (1, 2):
        torch.manual_seed(seed)
        new_streams, (new_block, new_raw) = _inputs(m, True)
        streams.copy_(new_streams)
        pending[0].copy_(new_block)
        pending[1].copy_(new_raw)
        graph.replay()
        ref_mixed, (ref_h, ref_raw) = hc.mix_fused(streams, pending)
        torch.testing.assert_close(mixed, ref_mixed, atol=0, rtol=0)
        torch.testing.assert_close(h, ref_h, atol=0, rtol=0)
        torch.testing.assert_close(raw, ref_raw, atol=0, rtol=0)
