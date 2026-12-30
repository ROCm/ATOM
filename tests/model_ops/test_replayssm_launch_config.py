# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Selector policy boundaries; these CPU cases do not measure GPU performance."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture
def replay(monkeypatch):
    with atom_under_stubs() as load:
        module = load("atom.model_ops.fla_ops.replayssm")
        monkeypatch.setattr(
            module.triton, "next_power_of_2", lambda n: 1 << (n - 1).bit_length()
        )
        yield module


def _config(replay, monkeypatch, gfx, N, HV, V=128, T=4, is_kda=False):
    monkeypatch.setattr(replay, "get_gfx_runtime", lambda: gfx)
    return replay._serial_launch_config(N, HV, V, T, is_kda)


def _bv(*args, **kwargs):
    return _config(*args, **kwargs)[0]


@pytest.mark.parametrize(("N", "bv"), [(1, 16), (4, 16), (8, 64), (16, 32), (128, 32)])
def test_gfx1250_ladder_on_the_measured_qwen38_shape(replay, monkeypatch, N, bv):
    assert _bv(replay, monkeypatch, "gfx1250", N, HV=48) == bv


@pytest.mark.parametrize(
    "shape",
    [
        {"HV": 32},
        {"HV": 48, "V": 64},
        {"HV": 48, "T": 2},
        {"HV": 48, "is_kda": True},
    ],
)
def test_gfx1250_unmeasured_shapes_keep_the_large_batch_config(
    replay, monkeypatch, shape
):
    assert _bv(replay, monkeypatch, "gfx1250", 1, **shape) == min(
        shape.get("V", 128), 64
    )


@pytest.mark.parametrize(
    ("gfx", "heads", "bv"),
    [
        ("gfx942", 383, 16),
        ("gfx942", 384, 16),
        ("gfx942", 385, 64),
        ("gfx942", 768, 64),
        ("gfx950", 767, 16),
        ("gfx950", 768, 16),
        ("gfx950", 769, 64),
    ],
)
def test_small_verify_threshold_is_inclusive(replay, monkeypatch, gfx, heads, bv):
    assert _config(replay, monkeypatch, gfx, 1, HV=heads) == (bv, 1, 3)


@pytest.mark.parametrize(
    ("N", "HV", "bv"),
    [
        (1, 48, 16),
        (1, 24, 16),
        (1, 12, 16),
        (1, 6, 16),
        (2, 12, 16),
        (4, 6, 16),
        (16, 24, 16),
        (32, 12, 16),
        (64, 6, 16),
        (17, 24, 64),
        (32, 24, 64),
    ],
)
def test_gfx942_threshold_uses_total_sequence_heads(replay, monkeypatch, N, HV, bv):
    assert _bv(replay, monkeypatch, "gfx942", N, HV) == bv


@pytest.mark.parametrize("gfx", ["gfx942", "gfx950"])
@pytest.mark.parametrize("T", [2, 3, 4])
def test_multi_token_verify_uses_small_batch_rule(replay, monkeypatch, gfx, T):
    assert _bv(replay, monkeypatch, gfx, 2, HV=24, T=T) == 16


@pytest.mark.parametrize("gfx", ["gfx942", "gfx950"])
@pytest.mark.parametrize("shape", [{"T": 1}, {"is_kda": True}])
def test_t1_and_kda_keep_existing_tiles(replay, monkeypatch, gfx, shape):
    assert _config(replay, monkeypatch, gfx, 1, HV=24, **shape) == (64, 1, 3)


@pytest.mark.parametrize(("V", "bv"), [(8, 8), (16, 16), (17, 16), (128, 16)])
def test_gfx942_tile_is_capped_by_value_width(replay, monkeypatch, V, bv):
    assert _bv(replay, monkeypatch, "gfx942", 1, HV=24, V=V) == bv


def test_gfx942_rule_uses_runtime_architecture(replay, monkeypatch):
    assert _bv(replay, monkeypatch, "gfx942", 2, HV=24) == 16
    assert _bv(replay, monkeypatch, "gfx90a", 2, HV=24) == 64


@pytest.mark.parametrize(
    ("runtime_gfx", "bv"), [("gfx942", 64), ("gfx950", 16), ("gfx90a", 64)]
)
def test_small_verify_rule_uses_runtime_architecture(
    replay, monkeypatch, runtime_gfx, bv
):
    assert _config(replay, monkeypatch, runtime_gfx, 1, HV=512) == (bv, 1, 3)


@pytest.mark.parametrize("gfx", ["gfx950", "gfx1250", "gfx1200", "gfx90a"])
def test_gfx942_bound_does_not_change_other_architectures(replay, monkeypatch, gfx):
    assert _bv(replay, monkeypatch, gfx, 1, HV=24) == (16 if gfx == "gfx950" else 64)


# --- route "mm": resolved once per record pool, then one check per call ----------

# The gfx950 measured shape (see `_mm_verify_fits` for both targets): GDN,
# MTP 3, 48 v-heads per rank, fp32 or BF16 checkpoint, BF16 records, the
# default 16-record ring. Qwen3.8-Flash-Next TP1 (fp32 state, or BF16 by
# --hf-overrides) and the Qwen3.5-architecture 27B models TP1 (Qwen3.5 / 3.6 /
# 3.8-27B: BF16 state, the model dtype) have it.
_MM_SHAPE = {
    "max_query_len": 4,
    "num_v_heads": 48,
    "head_k_dim": 128,
    "head_v_dim": 128,
    "ckpt_dtype": torch.float32,
    "record_dtype": torch.bfloat16,
    "cache_len": 16,
    "is_kda": False,
}


def _route(replay, monkeypatch, gfx="gfx950", route="auto", *, mi308x=False, **change):
    monkeypatch.setattr(replay, "get_gfx_runtime", lambda: gfx)
    monkeypatch.setattr(replay, "is_mi308x", lambda: mi308x)
    return replay.resolve_replayssm_route(route, **{**_MM_SHAPE, **change})


@pytest.mark.parametrize("ckpt_dtype", [torch.float32, torch.bfloat16])
def test_auto_takes_mm_on_the_measured_gfx950_shape(replay, monkeypatch, ckpt_dtype):
    assert _route(replay, monkeypatch, ckpt_dtype=ckpt_dtype) == "mm"
    assert _route(replay, monkeypatch, route="mm", ckpt_dtype=ckpt_dtype) == "mm"


def test_auto_mm_off_keeps_auto_but_honours_an_explicit_mm(replay, monkeypatch):
    # gfx950 SGLang has no serving run yet: auto_mm=("mi308x",) or () keeps auto.
    assert _route(replay, monkeypatch, auto_mm=()) == "auto"
    assert _route(replay, monkeypatch, auto_mm=("mi308x",)) == "auto"
    assert _route(replay, monkeypatch, route="mm", auto_mm=()) == "mm"


@pytest.mark.parametrize("gfx", ["gfx942", "gfx1250", "gfx90a"])
def test_auto_stays_auto_on_other_architectures(replay, monkeypatch, gfx):
    assert _route(replay, monkeypatch, gfx) == "auto"


@pytest.mark.parametrize(
    "change",
    [
        {"is_kda": True},
        {"max_query_len": 1},
        {"max_query_len": 2},
        {"max_query_len": 3},
        {"max_query_len": 5},
        {"num_v_heads": 24},
        {"num_v_heads": 64},
        {"num_v_heads": 96},
        {"head_k_dim": 64},
        {"head_v_dim": 64},
        {"ckpt_dtype": torch.float16},
        {"record_dtype": torch.float16},
        {"record_dtype": torch.float32},
        {"cache_len": 8},
        {"cache_len": 32},
    ],
    ids=lambda c: "-".join(f"{k}={v}" for k, v in c.items()),
)
@pytest.mark.parametrize("gfx", ["gfx942", "gfx950", "gfx1250"])
def test_each_mm_clause_keeps_auto(replay, monkeypatch, gfx, change):
    assert _route(replay, monkeypatch, gfx, **change) == "auto"
    with pytest.raises(ValueError, match="route='mm' needs"):
        _route(replay, monkeypatch, gfx, route="mm", **change)


@pytest.mark.parametrize("route", ["serial", "ut"])
def test_explicit_routes_pass_through(replay, monkeypatch, route):
    assert _route(replay, monkeypatch, route=route) == route


def test_unknown_route_is_rejected(replay, monkeypatch):
    with pytest.raises(ValueError, match="unknown replayssm route"):
        _route(replay, monkeypatch, route="fast")


@pytest.mark.parametrize(
    ("builder_cls", "gfx", "hf", "tp", "cache_len", "expected"),
    [
        # Qwen3.8: the real Qwen4Exp builder, whose fp32 checkpoint comes from
        # the checkpoint's mamba_ssm_dtype.
        ("qwen4_exp", "gfx950", {"mamba_ssm_dtype": "float32"}, 1, 16, "mm"),
        ("qwen4_exp", "gfx950", {}, 1, 16, "mm"),  # float32 is the default
        # a BF16 state (--hf-overrides '{"mamba_ssm_dtype": "bfloat16"}')
        ("qwen4_exp", "gfx950", {"mamba_ssm_dtype": "bfloat16"}, 1, 16, "mm"),
        ("qwen4_exp", "gfx942", {"mamba_ssm_dtype": "float32"}, 1, 16, "auto"),
        ("qwen4_exp", "gfx950", {"mamba_ssm_dtype": "float32"}, 2, 16, "auto"),
        ("qwen4_exp", "gfx950", {"mamba_ssm_dtype": "float32"}, 1, 32, "auto"),
        # The base GDN builder keeps the state at the model dtype (BF16): at the
        # measured shape (48 v-heads per rank here, Qwen3.5-27B TP1) that takes
        # "mm" as well, off it (TP2: 24) it stays "auto"; KDA never does.
        ("gdn", "gfx950", {"model_type": "qwen3_next"}, 1, 16, "mm"),
        ("gdn", "gfx950", {"model_type": "qwen3_next"}, 2, 16, "auto"),
        ("gdn", "gfx950", {"model_type": "kimi_linear"}, 1, 16, "auto"),
    ],
)
def test_native_record_pool_resolves_the_route(
    monkeypatch, builder_cls, gfx, hf, tp, cache_len, expected
):
    """The native builder fixes the route when it allocates the record pool,
    from its own state dtypes, the per-rank head count and the ring length."""
    monkeypatch.delenv("ATOM_REPLAYSSM_ROUTE", raising=False)
    monkeypatch.delenv("ATOM_GDN_SSM_DTYPE", raising=False)
    with atom_under_stubs() as load:
        gdn = load("atom.model_ops.attentions.gdn_attn")
        replay = load("atom.model_ops.fla_ops.replayssm")
        if builder_cls == "qwen4_exp":
            qwen = load("atom.model_ops.attentions.qwen4_exp_attn")
            cls = qwen.Qwen4ExpMetadataBuilder
            hf = {"ple_layer_ids": [], **hf}
        else:
            cls = gdn.GDNAttentionMetadataBuilder
        monkeypatch.setattr(replay, "get_gfx_runtime", lambda: gfx)
        monkeypatch.setattr(replay, "is_mi308x", lambda: gfx == "gfx942")
        monkeypatch.setattr(gdn, "get_tp_group", lambda: SimpleNamespace(world_size=tp))
        monkeypatch.setattr(gdn, "replayssm_flush_wait", lambda: "wait")
        zeros = torch.zeros
        monkeypatch.setattr(
            torch, "zeros", lambda *a, device=None, **kw: zeros(*a, **kw)
        )
        builder = object.__new__(cls)
        builder.replayssm_route = "auto"
        builder.replayssm_max_query_len = 4
        builder.model_runner = SimpleNamespace(
            config=SimpleNamespace(
                torch_dtype=torch.bfloat16,
                hf_config=SimpleNamespace(
                    linear_num_value_heads=48,
                    linear_key_head_dim=128,
                    linear_value_head_dim=128,
                    **hf,
                ),
            )
        )
        hv = 48 // tp
        builder._state_shape_for_runner = lambda: ((3, 8), (hv, 128, 128))
        builder.num_state_layers = lambda: 1
        builder._replayssm_buffer_shapes = lambda: (
            (hv, cache_len, 128),
            (hv, cache_len, 128),
            (hv, cache_len),
        )
        builder._assert_checkpoint_geometry_still_holds = lambda: None
        builder.allocate_per_req_cache({gdn.STATE_SLOT_CLASS: 2})
        assert builder.replayssm_route == expected


@pytest.fixture
def launches(replay, monkeypatch):
    """Record which forward kernel `replayssm_gated_delta_rule` launches."""
    calls = []
    for name in ("_replayssm_mm3_fwd_kernel", "_replayssm_fwd_kernel"):

        class Spy:
            def __getitem__(self, grid, name=name):
                return lambda *args, **kwargs: calls.append(name)

        monkeypatch.setattr(replay, name, Spy())
    monkeypatch.setattr(replay, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(replay.triton, "cdiv", lambda a, b: -(-a // b))
    return calls


def _call(replay, route, n):
    t = 4 * n

    def rows(*shape):
        return torch.zeros(1, t, *shape)

    replay.replayssm_gated_delta_rule(
        q=rows(16, 128),
        k=rows(16, 128),
        v=rows(48, 128),
        g=rows(48),
        beta=rows(48),
        ckpt=torch.zeros(n, 48, 128, 128),
        buf_k=torch.zeros(n, 48, 16, 128, dtype=torch.bfloat16),
        buf_u=torch.zeros(n, 48, 16, 128, dtype=torch.bfloat16),
        buf_g=torch.zeros(n, 48, 16),
        write_pos=torch.zeros(n, dtype=torch.int32),
        slot_idx=torch.arange(n, dtype=torch.int32),
        cu_seqlens=torch.arange(0, t + 1, 4, dtype=torch.int32),
        max_query_len=4,
        route=route,
        flush_arrivals=torch.zeros(n, 48, dtype=torch.int32),
        flush_wait="",
    )


@pytest.mark.parametrize(
    ("route", "n", "kernel"),
    [
        ("mm", 3, "_replayssm_mm3_fwd_kernel"),
        ("mm", 34, "_replayssm_mm3_fwd_kernel"),
        # MM_MIN_SEQS: 1-2 sequences are no faster on mm
        ("mm", 2, "_replayssm_fwd_kernel"),
        ("mm", 1, "_replayssm_fwd_kernel"),
        # the call decides nothing: an unresolved "auto" on the mm shape is serial
        ("auto", 34, "_replayssm_fwd_kernel"),
        ("serial", 34, "_replayssm_fwd_kernel"),
    ],
)
def test_call_launches_mm_only_for_a_resolved_route(replay, launches, route, n, kernel):
    _call(replay, route, n)
    assert launches == [kernel]


@pytest.mark.parametrize("hv", [8, 16, 32])
@pytest.mark.parametrize("ckpt_dtype", [torch.float32, torch.bfloat16])
def test_mi308x_cache32_resolves_mm_for_sglang_only(
    replay, monkeypatch, hv, ckpt_dtype
):
    shape = {"num_v_heads": hv, "cache_len": 32, "ckpt_dtype": ckpt_dtype}
    # Native default (auto_mm=("gfx950",)) stays auto; SGLang opts into ("mi308x",).
    assert _route(replay, monkeypatch, "gfx942", mi308x=True, **shape) == "auto"
    assert (
        _route(
            replay,
            monkeypatch,
            "gfx942",
            mi308x=True,
            auto_mm=("mi308x",),
            **shape,
        )
        == "mm"
    )
    assert (
        _route(replay, monkeypatch, "gfx942", route="mm", mi308x=True, **shape) == "mm"
    )
    assert (
        _route(replay, monkeypatch, "gfx942", route="serial", mi308x=True, **shape)
        == "serial"
    )


@pytest.mark.parametrize(
    "change",
    [
        {"num_v_heads": 48},
        {"num_v_heads": 64},
        {"cache_len": 16},
        {"cache_len": 64},
        {"max_query_len": 3},
        {"head_k_dim": 64, "head_v_dim": 64},
        {"is_kda": True},
        {"ckpt_dtype": torch.float16},
        {"record_dtype": torch.float32},
    ],
)
def test_mi308x_off_shape_rejects_mm(replay, monkeypatch, change):
    base = {"num_v_heads": 32, "cache_len": 32, **change}
    assert (
        _route(
            replay,
            monkeypatch,
            "gfx942",
            mi308x=True,
            auto_mm=("mi308x",),
            **base,
        )
        == "auto"
    )
    with pytest.raises(ValueError, match="route='mm' needs"):
        _route(replay, monkeypatch, "gfx942", route="mm", mi308x=True, **base)


@pytest.mark.parametrize(
    ("hv", "n", "expect_mm"),
    [
        (8, 5, False),
        (8, 6, True),
        (16, 2, False),
        (16, 3, True),
        (32, 2, False),
        (32, 3, True),
    ],
)
def test_mm_call_time_crossover_and_argument_forwarding(
    replay, monkeypatch, hv, n, expect_mm
):
    monkeypatch.setattr(replay, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(replay, "is_mi308x", lambda: True)
    monkeypatch.setattr(replay.triton, "cdiv", lambda a, b: (a + b - 1) // b)
    monkeypatch.setattr(
        replay.triton, "next_power_of_2", lambda x: 1 << max(x - 1, 0).bit_length()
    )
    resolved = replay.resolve_replayssm_route(
        "auto",
        max_query_len=4,
        num_v_heads=hv,
        head_k_dim=128,
        head_v_dim=128,
        ckpt_dtype=torch.float32,
        record_dtype=torch.bfloat16,
        cache_len=32,
        auto_mm=("mi308x",),
    )
    assert resolved == "mm"

    mm_calls, serial_calls = [], []

    def spy(bucket):
        class _Spy:
            def __getitem__(self, grid):
                return lambda *args, **kwargs: bucket.append((grid, args, kwargs))

        return _Spy()

    monkeypatch.setattr(replay, "_replayssm_mm3_fwd_kernel", spy(mm_calls))
    monkeypatch.setattr(replay, "_replayssm_fwd_kernel", spy(serial_calls))

    h = hv // 2
    t_tot = 4 * n
    q = torch.zeros(1, t_tot, h, 128, dtype=torch.bfloat16)
    k = torch.zeros(1, t_tot, h, 128, dtype=torch.bfloat16)
    v = torch.zeros(1, t_tot, hv, 128, dtype=torch.bfloat16)
    g = torch.zeros(1, t_tot, hv, dtype=torch.float32)
    beta = torch.zeros(1, t_tot, hv, dtype=torch.bfloat16)
    ckpt = torch.zeros(n, hv, 128, 128, dtype=torch.float32)
    buf_k = torch.zeros(n, hv, 32, 128, dtype=torch.bfloat16)
    buf_u = torch.zeros(n, hv, 32, 128, dtype=torch.bfloat16)
    buf_g = torch.zeros(n, hv, 32, dtype=torch.float32)
    write_pos = torch.zeros(n, dtype=torch.int32)
    slot_idx = torch.arange(n, dtype=torch.int32)
    cu_seqlens = torch.arange(0, t_tot + 1, 4, dtype=torch.int32)
    out_buf = torch.empty(t_tot, hv, 128, dtype=torch.bfloat16)

    out = replay.replayssm_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        ckpt=ckpt,
        buf_k=buf_k,
        buf_u=buf_u,
        buf_g=buf_g,
        write_pos=write_pos,
        slot_idx=slot_idx,
        cu_seqlens=cu_seqlens,
        max_query_len=4,
        scale=0.125,
        use_qk_l2norm_in_kernel=True,
        route=resolved,
        o=out_buf,
        flush_arrivals=torch.zeros(n, hv, dtype=torch.int32),
        flush_wait="",
    )

    if not expect_mm:
        assert mm_calls == [] and len(serial_calls) == 1
        return
    assert serial_calls == [] and len(mm_calls) == 1
    grid, args, kw = mm_calls[0]
    assert grid == (n * hv,)
    expected_tensors = (
        q,
        k,
        v,
        g,
        beta,
        out,
        ckpt,
        buf_k,
        buf_u,
        buf_g,
        write_pos,
        slot_idx,
        cu_seqlens,
    )
    for got, exp in zip(args[:13], expected_tensors, strict=True):
        assert got is exp
    assert out.data_ptr() == out_buf.data_ptr()
    assert args[13] == pytest.approx(0.125)
    assert args[14:18] == (n, t_tot, 4, 32)
    assert kw["H"] == h and kw["HV"] == hv and kw["K"] == 128 and kw["V"] == 128
    assert kw["BH"] == 32 and kw["NT"] == 4
    assert kw["USE_QK_L2NORM_IN_KERNEL"] is True
    assert kw["stride_bufk_pos"] == buf_k.stride(2)
    assert kw["stride_bufk_hv"] == buf_k.stride(1)
    assert kw["stride_bufu_pos"] == buf_u.stride(2)
    assert kw["stride_bufg_pos"] == buf_g.stride(2)
