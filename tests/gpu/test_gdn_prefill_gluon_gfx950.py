# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx950 Gluon GDN chunk prefill (`gdn_prefill_gluon_gfx950`) against the
Triton chunk kernel (`chunk_gated_delta_rule`): outputs, final states and the
interior chunk-boundary snapshots, over the walk plans (unsplit, uniform time
groups, per-sequence time groups)."""

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.arch("gfx950")

# Qwen3.8-Flash-Next at TP1: 16 key heads, 48 value heads, K = V = 128.
HQ, HV, D = 16, 48, 128
BF16 = torch.bfloat16


def _inputs(lengths, seed=0, with_state=True, heads=(HQ, HV)):
    hq, hv = heads
    g = torch.Generator(device="cuda").manual_seed(seed)
    t = sum(lengths)
    q = torch.randn(1, t, hq, D, generator=g, device="cuda").to(BF16)
    k = torch.randn(1, t, hq, D, generator=g, device="cuda").to(BF16)
    v = torch.randn(1, t, hv, D, generator=g, device="cuda").to(BF16)
    gate = -torch.nn.functional.softplus(
        torch.randn(1, t, hv, generator=g, device="cuda") - 2
    )
    beta = torch.sigmoid(torch.randn(1, t, hv, generator=g, device="cuda")).to(BF16)
    cu = torch.tensor([0, *lengths], device="cuda").cumsum(0).to(torch.int32)
    state = torch.randn(len(lengths), hv, D, D, generator=g, device="cuda") * 0.1
    if not with_state:
        state.zero_()
    return q, k, v, gate, beta, state, cu


def _chunks(lengths):
    return [-(-n // 64) for n in lengths]


def _triton(q, k, v, gate, beta, state, cu, snapshots=None):
    from atom.model_ops.fla_ops import chunk_gated_delta_rule

    return chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=gate,
        beta=beta,
        initial_state=state.clone(),
        output_final_state=True,
        cu_seqlens=cu,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        keep_intermediate_states=snapshots is not None,
        state_snapshots=snapshots,
    )


def _close(got, want, what):
    err = (got.float() - want.float()).abs()
    scale = want.float().abs().mean().clamp_min(1e-6)
    assert err.mean() / scale < 1e-2, f"{what}: mean rel err {err.mean() / scale}"
    assert err.max() / want.float().abs().max() < 5e-2, f"{what}: max err {err.max()}"


# Unsplit; few long sequences (uniform time groups); a mixed-length batch
# (per-sequence groups when the host chunk counts are given); short tails.
LENGTHS = [
    [64],
    [1, 100, 3000],
    [16384],
    [3000, 8192, 700],
    [4096, 4096],
    [37] * 40,
]


@pytest.mark.parametrize("plan", [True, False])
@pytest.mark.parametrize("lengths", LENGTHS, ids=str)
def test_matches_triton_chunk_kernel(lengths, plan):
    from atom.model_ops.fla_ops.gdn_prefill_gluon_gfx950 import (
        chunk_gated_delta_rule_gfx950,
        supports,
    )

    q, k, v, gate, beta, state, cu = _inputs(lengths, seed=len(lengths))
    assert supports(q, k, v)
    want_o, want_state = _triton(q, k, v, gate, beta, state, cu)
    o = torch.full_like(v, float("nan"))
    got_o, got_state = chunk_gated_delta_rule_gfx950(
        q,
        k,
        v,
        gate,
        beta,
        state,
        cu,
        seq_chunks=_chunks(lengths) if plan else None,
        o=o,
    )
    assert got_o.data_ptr() == o.data_ptr()
    assert got_state.shape == want_state.shape and got_state.dtype == torch.float32
    _close(got_o, want_o, "output")
    _close(got_state, want_state, "final state")


@pytest.mark.parametrize("heads", [(8, 24), (4, 12)], ids=["tp2", "tp4"])
@pytest.mark.parametrize(
    "lengths", [[1, 100, 3000], [3000, 8192, 700], [16384], [37] * 40], ids=str
)
def test_tp_head_counts_match_triton(lengths, heads):
    """Qwen3.8-Flash-Next's per-rank heads at TP2 and TP4, every walk plan."""
    from atom.model_ops.fla_ops.gdn_prefill_gluon_gfx950 import (
        chunk_gated_delta_rule_gfx950,
    )

    q, k, v, gate, beta, state, cu = _inputs(lengths, seed=3, heads=heads)
    want_o, want_state = _triton(q, k, v, gate, beta, state, cu)
    got_o, got_state = chunk_gated_delta_rule_gfx950(
        q, k, v, gate, beta, state, cu, seq_chunks=_chunks(lengths)
    )
    _close(got_o, want_o, "output")
    _close(got_state, want_state, "final state")


def test_split_walk_scratch_covers_only_the_split_sequences():
    """One 8192-token prompt beside 63 of 128 tokens (per-sequence groups):
    the group buffers take rows for the long prompt's groups 1.. only, so the
    call's peak is its fixed workspace plus ~23 MiB, not groups x 64
    sequences x 48 heads of 160 KiB (~1.9 GiB)."""
    from atom.model_ops.fla_ops.gdn_prefill_gluon_gfx950 import (
        chunk_gated_delta_rule_gfx950,
    )

    lengths = [8192] + [128] * 63
    q, k, v, gate, beta, state, cu = _inputs(lengths, seed=5)
    want_o, want_state = _triton(q, k, v, gate, beta, state, cu)
    o = torch.empty_like(v)
    chunk_gated_delta_rule_gfx950(
        q, k, v, gate, beta, state, cu, seq_chunks=_chunks(lengths), o=o
    )  # compile outside the measurement
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    got_o, got_state = chunk_gated_delta_rule_gfx950(
        q, k, v, gate, beta, state, cu, seq_chunks=_chunks(lengths), o=o
    )
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    t = sum(lengths)
    # qn, kn, w, u, aqk (BF16), gcum, the final state and the chunk indices.
    fixed = 2 * t * D * (2 * HQ + 2 * HV + 64 * HV // D) + 4 * t * HV
    fixed += 4 * len(lengths) * HV * D * D + 8 * t
    print(f"peak {peak / 2**20:.1f} MiB, fixed {fixed / 2**20:.1f} MiB")
    assert peak < fixed + 48 * 2**20, (peak, fixed)
    _close(got_o, want_o, "output")
    _close(got_state, want_state, "final state")


def test_zero_initial_state_and_fresh_output():
    from atom.model_ops.fla_ops.gdn_prefill_gluon_gfx950 import (
        chunk_gated_delta_rule_gfx950,
    )

    q, k, v, gate, beta, state, cu = _inputs([500, 1300], seed=7, with_state=False)
    want_o, want_state = _triton(q, k, v, gate, beta, state, cu)
    got_o, got_state = chunk_gated_delta_rule_gfx950(q, k, v, gate, beta, state, cu)
    _close(got_o, want_o, "output")
    _close(got_state, want_state, "final state")


@pytest.mark.parametrize("lengths", [[3000, 8192, 700], [16384], [200, 4100]], ids=str)
def test_interior_snapshots_match_triton(lengths):
    from atom.model_ops.fla_ops.gdn_prefill_gluon_gfx950 import (
        chunk_gated_delta_rule_gfx950,
    )
    from atom.model_ops.fla_ops.index import prepare_chunk_offsets

    q, k, v, gate, beta, state, cu = _inputs(lengths, seed=11)
    offsets = prepare_chunk_offsets(cu, 64)
    bound = sum(_chunks(lengths)) + len(lengths) + 1
    snap_idx = torch.full((bound,), -1, dtype=torch.int32, device="cuda")
    # A few interior chunk boundaries of every sequence.
    picks = []
    for seq, n in enumerate(_chunks(lengths)):
        for j in sorted({1, n // 2, n - 1}):
            if 0 < j < n:
                picks.append(int(offsets[seq]) + j)
    snap_idx[torch.tensor(picks, device="cuda")] = torch.arange(
        len(picks), dtype=torch.int32, device="cuda"
    )
    want_snap = torch.zeros(len(picks), HV, D, D, device="cuda")
    _triton(q, k, v, gate, beta, state, cu, snapshots=(snap_idx, want_snap))
    got_vk = torch.full((len(picks), HV, D, D), float("nan"), device="cuda")
    chunk_gated_delta_rule_gfx950(
        q,
        k,
        v,
        gate,
        beta,
        state,
        cu,
        seq_chunks=_chunks(lengths),
        snapshots=(snap_idx, offsets, got_vk),
    )
    _close(got_vk.transpose(-1, -2), want_snap, "snapshots")


def test_supports_rejects_other_shapes():
    from atom.model_ops.fla_ops.gdn_prefill_gluon_gfx950 import supports

    q, k, v, *_ = _inputs([128])
    assert supports(q, k, v)
    assert not supports(q.float(), k.float(), v.float())
    assert not supports(q[..., :64], k[..., :64], v)
    assert not supports(q, k, v[:, :, :40])  # 40 value heads over 16 key heads
    assert not supports(q[0], k[0], v[0])
    # Only the per-rank head counts it is tested for (TP1, TP2, TP4).
    assert supports(q[:, :, :8], k[:, :, :8], v[:, :, :24])
    assert supports(q[:, :, :4], k[:, :, :4], v[:, :, :12])
    assert not supports(q[:, :, :2], k[:, :, :2], v[:, :, :6])
    assert not supports(q[:, :, :8], k[:, :, :8], v[:, :, :16])


def test_backend_selection(monkeypatch):
    """Qwen4Exp's builder binds the Gluon prefill backend on gfx950 by default;
    the switch or a `triton` prefill backend leave it unbound."""
    from atom.model_ops.fla_ops import gdn_flydsl as fly
    from atom.model_ops.fla_ops import gdn_prefill_gluon_gfx950
    from atom.model_ops.qwen4_exp.gdn_prefill_backend import (
        GluonGDNPrefill,
        select_gdn_prefill_backend,
    )

    monkeypatch.delenv("ATOM_GDN_PREFILL_GLUON", raising=False)
    monkeypatch.setattr(fly, "backend", lambda stage: "auto")
    backend = select_gdn_prefill_backend()
    assert isinstance(backend, GluonGDNPrefill)
    assert backend.kernels is gdn_prefill_gluon_gfx950
    assert backend.plan(np.array([1, 64, 65, 3000])) == [1, 1, 2, 47]
    monkeypatch.setattr(fly, "backend", lambda stage: "triton")
    assert select_gdn_prefill_backend() is None
    monkeypatch.setattr(fly, "backend", lambda stage: "auto")
    monkeypatch.setenv("ATOM_GDN_PREFILL_GLUON", "0")
    assert select_gdn_prefill_backend() is None


def test_backend_declines(monkeypatch):
    """Where the backend returns None (Triton then runs) without launching."""
    import types
    from unittest.mock import Mock

    from atom.model_ops.fla_ops.gdn_prefill_gluon_gfx950 import supports
    from atom.model_ops.qwen4_exp.gdn_prefill_backend import GluonGDNPrefill

    q, k, v, gate, beta, state, cu = _inputs([128])
    kernels = types.SimpleNamespace(
        supports=supports,
        chunk_gated_delta_rule_gfx950=Mock(return_value=("o", "final")),
    )
    backend = GluonGDNPrefill(kernels)
    ix = torch.zeros(1, dtype=torch.long, device="cuda")

    def run(ckpt=None, plan=(2,), keep=False, qkv=(q, k, v)):
        md = types.SimpleNamespace(
            prefill_backend_plan=None if plan is None else list(plan),
            keep_intermediate_states=keep,
            ssm_checkpoints=ckpt,
            non_spec_state_indices_in_i64=ix,
            no_initial_state=torch.zeros(1, dtype=torch.bool, device="cuda"),
            ssm_chunk_offsets=None,
            num_actual_tokens=128,
        )
        return backend(*qkv, gate, beta, state, cu, md, None, None)

    assert run() is not None
    assert run(plan=None) is None  # no plan from the builder this step
    assert run(keep=True) is None  # every chunk-boundary state is published
    assert run(ckpt={"interior_host": [False]}) is not None  # end targets only
    assert run(ckpt={"interior_host": [True]}) is None  # reads the narrowed h
    assert run(ckpt={"interior_host": [True], "snap_idx": None}) is not None
    assert run(qkv=(q.float(), k.float(), v.float())) is None
    launch = kernels.chunk_gated_delta_rule_gfx950
    assert launch.call_count == 3
    assert launch.call_args.kwargs["seq_chunks"] == [2]


# GatedDeltaNet.forward on a Qwen4Exp-style prefill step: two sequences, the
# first resuming from slot 2 into slot 4, the second cold (masked initial
# state) in slot 1; checkpoint slots follow. The convolution is a stand-in
# returning fixed q / k / v, so the two arms differ only in the prefill kernel.
_LENGTHS = (3000, 700)
_READS, _WRITES, _LIVE = (2, 1), (4, 1), (True, False)
# (row, offset, is_end): interior targets on the 64-token grid, then the ends.
_INTERIOR = ((0, 640, 0), (0, 1920, 0), (1, 320, 0))
_ENDS = ((0, 3000, 1), (1, 700, 1))
_CONV_LEN = 3


def _forward(monkeypatch, heads, mode, gluon_arm):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from atom.model_ops import attention_gdn as gdn
    from atom.model_ops.fla_ops import gdn_prefill_gluon_gfx950
    from atom.model_ops.fla_ops.index import prepare_chunk_offsets
    from atom.model_ops.gdn_midstep_snapshots import interior_state_snapshots
    from atom.model_ops.qwen4_exp.gdn_prefill_backend import GluonGDNPrefill

    hq, hv = heads
    t = sum(_LENGTHS)
    conv_dim = 2 * hq * D + hv * D
    gen = torch.Generator(device="cuda").manual_seed(21)

    def rnd(*shape, dtype=BF16):
        return torch.randn(*shape, generator=gen, device="cuda").to(dtype)

    q, k, v = rnd(t, hq * D), rnd(t, hq * D), rnd(t, hv * D)
    a, b = rnd(t, hv), rnd(t, hv)
    mixed_qkv = rnd(t, conv_dim)
    targets = {"none": (), "end": _ENDS, "interior": _INTERIOR + _ENDS}[mode]
    slots = 6 + len(targets)
    pool = rnd(slots, hv, D, D, dtype=torch.float32) * 0.1
    original = pool.clone()
    conv_state = torch.zeros(slots, conv_dim, _CONV_LEN, dtype=BF16, device="cuda")

    layer = gdn.GatedDeltaNet.__new__(gdn.GatedDeltaNet)
    torch.nn.Module.__init__(layer)
    for name, value in {
        "layer_num": 0,
        "tp_size": 1,
        "num_k_heads": hq,
        "num_v_heads": hv,
        "head_k_dim": D,
        "head_v_dim": D,
        "key_dim": hq * D,
        "value_dim": hv * D,
        "A_log": torch.log(torch.linspace(1, 16, hv, device="cuda")),
        "dt_bias": torch.zeros(hv, device="cuda", dtype=BF16),
        "allow_aiter_flydsl": False,
        "activation": "silu",
        "conv1d": SimpleNamespace(
            weight=torch.zeros(conv_dim, 1, 4, device="cuda"), bias=None
        ),
        "gdn_flydsl_policy": None,
        "gdn_prefill_backend": None,
    }.items():
        setattr(layer, name, value)

    def ix(vals, dtype=torch.int32):
        return torch.tensor(vals, dtype=dtype, device="cuda")

    cu = ix([0, _LENGTHS[0], t])
    live = ix(_LIVE, torch.bool)
    ckpt = None
    if targets:
        rows = ix([r for r, _o, _e in targets])
        offs = ix([o for _r, o, _e in targets])
        ckpt = {
            "rows": rows,
            "slots": ix(list(range(6, slots))),
            "offs": offs,
            "is_end": ix([e for _r, _o, e in targets]),
            "runtime": ix([_WRITES[r] for r, _o, _e in targets]),
            "interior_host": [not e for _r, _o, e in targets],
        }
    chunk_offsets = prepare_chunk_offsets(cu, 64)
    if mode == "interior":
        ckpt["snap_idx"], ckpt["h_rows"], ckpt["num_snaps"] = interior_state_snapshots(
            ckpt["rows"],
            ckpt["offs"],
            ckpt["interior_host"],
            chunk_offsets,
            t // 64 + len(_LENGTHS) + 1,
            64,
        )
    metadata = SimpleNamespace(
        replayssm=False,
        has_initial_state=live,
        no_initial_state=~live,
        spec_query_start_loc=None,
        non_spec_query_start_loc=cu,
        spec_sequence_masks=None,
        spec_token_indx=None,
        non_spec_token_indx=None,
        spec_state_indices_tensor=None,
        spec_state_indices_in_tensor=None,
        non_spec_state_indices_tensor=ix(_WRITES),
        non_spec_state_indices_in_tensor=ix(_READS),
        non_spec_state_indices_i64=ix(_WRITES, torch.long),
        non_spec_state_indices_in_i64=ix(_READS, torch.long),
        num_actual_tokens=t,
        num_accepted_tokens=None,
        num_prefills=len(_LENGTHS),
        num_decodes=0,
        ssm_checkpoints=ckpt,
        ssm_chunk_offsets=chunk_offsets,
        ssm_conv_state_len=_CONV_LEN,
        keep_intermediate_states=False,
        prefill_backend_plan=None,
    )
    cache = SimpleNamespace(k_cache=conv_state, v_cache=pool)
    context = SimpleNamespace(
        attn_metadata=SimpleNamespace(gdn_metadata=metadata),
        kv_cache_data={"layer_0": cache},
    )
    monkeypatch.setattr(gdn, "get_forward_context", lambda: context)
    monkeypatch.setattr(gdn, "causal_conv1d_fn", lambda *_a, **_k: (q, k, v))
    triton_spy = Mock(wraps=gdn.chunk_gated_delta_rule)
    monkeypatch.setattr(gdn, "chunk_gated_delta_rule", triton_spy)
    gluon = gdn_prefill_gluon_gfx950
    gluon_spy = Mock(wraps=gluon.chunk_gated_delta_rule_gfx950)
    monkeypatch.setattr(gluon, "chunk_gated_delta_rule_gfx950", gluon_spy)
    hook = None
    if gluon_arm:
        # What Qwen4Exp's builder binds to the layer and plans per step.
        backend = GluonGDNPrefill(gluon)
        metadata.prefill_backend_plan = backend.plan(np.array(_LENGTHS))
        assert metadata.prefill_backend_plan == _chunks(_LENGTHS)
        hook = layer.gdn_prefill_backend = Mock(wraps=backend)
    out = torch.zeros(t + 2, hv, D, dtype=BF16, device="cuda")
    result = layer(mixed_qkv, b, a, out, "layer_0")
    if gluon_arm:
        # The layer reaches the kernel only through its prefill backend hook.
        assert hook.call_count == 1
        assert hook.call_args.args[7] is metadata
    assert gluon_spy.call_count == int(gluon_arm)
    assert triton_spy.call_count == int(not gluon_arm)
    if gluon_arm:
        kwargs = gluon_spy.call_args.kwargs
        initial = gluon_spy.call_args.args[5]
        # The cold row starts from zeros, the live one from its read slot.
        assert not initial[1].any()
        assert torch.equal(initial[0], original[_READS[0]])
        snapshots = kwargs["snapshots"]
        if mode == "interior":
            snap_idx, starts, h_vk = snapshots
            assert snap_idx is ckpt["snap_idx"] and starts is chunk_offsets
            assert h_vk.shape == (len(_INTERIOR), hv, D, D)
        else:
            assert snapshots is None
    assert not result[t:].any()
    return result[:t], pool, conv_state, original


@pytest.mark.parametrize("mode", ["none", "end", "interior"])
@pytest.mark.parametrize("heads", [(16, 48), (8, 24)], ids=["tp1", "tp2"])
def test_layer_forward_matches_the_triton_prefill(monkeypatch, heads, mode):
    """The Gluon branch of `GatedDeltaNet.forward`: masked initial states, the
    pool scatter, and the checkpoints. Interior targets read the K-last
    snapshots through their transpose (a missing transpose fails here: K == V,
    so only the values tell), end targets the runtime slot (`h` is then a
    placeholder)."""
    with monkeypatch.context() as patch:
        want, want_pool, want_conv, original = _forward(patch, heads, mode, False)
    got, got_pool, got_conv, _ = _forward(monkeypatch, heads, mode, True)
    _close(got, want, "layer output")
    for slot in (*_WRITES, *range(6, got_pool.shape[0])):
        _close(got_pool[slot], want_pool[slot], f"pool slot {slot}")
    for slot in (0, 2, 3, 5):
        assert torch.equal(got_pool[slot], original[slot]), slot
    assert torch.equal(got_conv, want_conv)
