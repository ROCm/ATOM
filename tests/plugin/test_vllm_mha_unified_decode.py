# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for vLLM MHA bridge unified_attention decode fallback (RDNA4 / non-gluon)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

try:  # `importorskip` only catches ImportError, and vLLM's platform probe
    import vllm  # noqa: F401  # raises RuntimeError on a host with no GPU.
except (ImportError, RuntimeError) as exc:
    pytest.skip(f"vLLM is not importable here: {exc}", allow_module_level=True)

import aiter
from aiter.jit.utils import chip_info

from atom.model_ops import base_attention as ba
from atom.plugin.vllm.attention import layer_mha


@pytest.fixture
def _mock_arch(monkeypatch):
    """Pin runtime arch for both gluon and real FlyDSL gate checks without a GPU."""

    def _set(arch: str, *, flydsl_enabled: bool = False):
        has_gluon = arch in ("gfx942", "gfx950")
        monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: arch)
        monkeypatch.setattr(
            layer_mha, "pa_decode_gluon_supports_arch", lambda: has_gluon
        )
        monkeypatch.setattr(ba, "pa_decode_gluon_supports_arch", lambda: has_gluon)
        monkeypatch.setattr(layer_mha.envs, "ATOM_PA_FLYDSL", flydsl_enabled)
        monkeypatch.setattr(ba.envs, "ATOM_PA_FLYDSL", flydsl_enabled)
        monkeypatch.setattr(layer_mha.envs, "ATOM_USE_UNIFIED_ATTN", False)
        monkeypatch.setattr(ba.torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            ba.torch.cuda,
            "get_device_properties",
            lambda _d=None: SimpleNamespace(
                shared_memory_per_block=327680,
                multi_processor_count=256 if arch == "gfx1250" else 32,
            ),
        )
        ba._flydsl_arch_supported.cache_clear()
        ba._flydsl_plan_max_batch.cache_clear()

    yield _set
    ba._flydsl_arch_supported.cache_clear()
    ba._flydsl_plan_max_batch.cache_clear()


def _make_layer(
    *,
    num_heads: int = 16,
    num_kv_heads: int = 4,
    head_dim: int = 256,
    kv_cache_dtype: str = "bf16",
    sliding_window: int = -1,
    sinks: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    use_triton_attn: bool = False,
    model_type: str = "qwen3_5",
) -> layer_mha.AttentionForVllmMHA:
    layer = object.__new__(layer_mha.AttentionForVllmMHA)
    layer.layer_num = 0
    layer.num_heads = num_heads
    layer.num_kv_heads = num_kv_heads
    layer.head_dim = head_dim
    layer.head_size = head_dim
    layer.scale = head_dim**-0.5
    layer.kv_cache_dtype = kv_cache_dtype
    layer.kv_scale = torch.tensor(1.0, dtype=torch.float32)
    layer.sliding_window = sliding_window
    layer.sinks = sinks
    layer.alibi_slopes = alibi_slopes
    layer.use_triton_attn = use_triton_attn
    layer.model_type = model_type
    return layer


def _make_metadata(
    num_decodes: int = 4,
    max_query_len: int = 1,
    max_seq_len: int = 1024,
    total_reqs: int = 6,
) -> SimpleNamespace:
    return SimpleNamespace(
        seq_lens=torch.full((total_reqs,), max_seq_len, dtype=torch.int32),
        block_table=torch.zeros((total_reqs, 16), dtype=torch.int32),
        decode_metadata=SimpleNamespace(
            max_query_len=max_query_len,
            max_seq_len=max_seq_len,
            query_start_loc=torch.arange(
                0, (num_decodes + 1) * max_query_len, max_query_len, dtype=torch.int32
            ),
        ),
    )


def _make_shuffled_kv(
    *,
    kv_cache_dtype: str,
    num_pages: int = 8,
    num_kv_heads: int = 4,
    block_size: int = 16,
    head_dim: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    if kv_cache_dtype.startswith("fp8"):
        dtype = aiter.dtypes.fp8
        x = 16
    else:
        dtype = torch.bfloat16
        x = 8
    k_cache = torch.empty(
        (num_pages, num_kv_heads, head_dim // x, block_size, x), dtype=dtype
    )
    v_cache = torch.empty(
        (num_pages, num_kv_heads, block_size // x, head_dim, x), dtype=dtype
    )
    return k_cache, v_cache


def test_dispatch_routes_non_gluon_arch_to_unified(_mock_arch):
    _mock_arch("gfx1201")
    layer = _make_layer()

    assert layer._dispatch_decode_backend(num_decodes=16, max_qlen=1) == (
        layer.paged_attention_unified
    )
    assert layer._dispatch_decode_backend(num_decodes=4, max_qlen=4) == (
        layer.paged_attention_unified
    )


def test_dispatch_routes_over_gluon_limit_to_unified(_mock_arch, monkeypatch):
    _mock_arch("gfx950")
    monkeypatch.setattr(
        layer_mha, "gluon_decode_over_limit", lambda max_qlen, nh, nkv: True
    )
    layer = _make_layer()

    assert layer._dispatch_decode_backend(num_decodes=4, max_qlen=8) == (
        layer.paged_attention_unified
    )


def test_dispatch_ignores_atom_use_unified_attn_on_cdna(_mock_arch, monkeypatch):
    """ATOM_USE_UNIFIED_ATTN=1 must NOT reroute vLLM bridge decode on CDNA.

    The bridge's FP8 KV cache always uses per-token scales, which
    unified_attention refuses; leaking ATOM_USE_UNIFIED_ATTN=1 from SGLang CI
    or recipes must leave CDNA gluon/ASM routing untouched.
    """
    _mock_arch("gfx950")
    monkeypatch.setattr(layer_mha.envs, "ATOM_USE_UNIFIED_ATTN", True)
    monkeypatch.setattr(
        layer_mha, "gluon_decode_over_limit", lambda max_qlen, nh, nkv: False
    )

    triton_layer = _make_layer(kv_cache_dtype="fp8", use_triton_attn=True)
    assert triton_layer._dispatch_decode_backend(num_decodes=4, max_qlen=1) == (
        triton_layer.paged_attention_triton
    )

    asm_layer = _make_layer(use_triton_attn=False, model_type="qwen3_5")
    assert asm_layer._dispatch_decode_backend(num_decodes=4, max_qlen=1) == (
        asm_layer.paged_attention_asm
    )


def test_flydsl_decode_seqs_rejects_invalid_kwargs_even_when_disabled(_mock_arch):
    """Explicit signature prevents ATOM_PA_FLYDSL=0 short-circuit from hiding typos."""
    _mock_arch("gfx1201", flydsl_enabled=False)
    q = torch.empty((1, 16, 256), dtype=torch.bfloat16)
    k_cache, v_cache = _make_shuffled_kv(kv_cache_dtype="bf16", block_size=16)
    with pytest.raises(TypeError, match="k_scale"):
        ba.flydsl_decode_seqs(
            output=q,
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            context_lens=torch.ones((1,), dtype=torch.int32),
            block_tables=torch.zeros((1, 16), dtype=torch.int32),
            max_seqlen_q=1,
            max_context_partition_num=1,
            context_partition_size=256,
            compute_type=torch.bfloat16,
            q_scale=None,
            k_scale=None,
            alibi_slopes=None,
            sinks=None,
            sliding_window=-1,
            ps=True,
        )


def test_dispatch_preserves_gluon_and_asm_on_supported_arch(_mock_arch, monkeypatch):
    _mock_arch("gfx950")
    monkeypatch.setattr(
        layer_mha, "gluon_decode_over_limit", lambda max_qlen, nh, nkv: False
    )

    triton_layer = _make_layer(use_triton_attn=True)
    assert triton_layer._dispatch_decode_backend(num_decodes=4, max_qlen=1) == (
        triton_layer.paged_attention_triton
    )

    asm_layer = _make_layer(use_triton_attn=False, model_type="qwen3_5")
    assert asm_layer._dispatch_decode_backend(num_decodes=4, max_qlen=1) == (
        asm_layer.paged_attention_asm
    )


@pytest.mark.parametrize(
    ("kv_cache_dtype", "sliding_window", "expected_window"),
    [
        ("bf16", -1, (-1, -1)),
        ("fp8", 128, (127, 0)),
    ],
)
@pytest.mark.parametrize("flydsl_enabled", [False, True])
def test_paged_attention_unified_wires_shuffled_kv_and_slices_on_gfx1201(
    _mock_arch,
    monkeypatch,
    kv_cache_dtype,
    sliding_window,
    expected_window,
    flydsl_enabled,
):
    """Drives the real flydsl_decode_seqs on gfx1201 even with ATOM_PA_FLYDSL=1."""
    _mock_arch("gfx1201", flydsl_enabled=flydsl_enabled)

    captured = {}

    def fake_unified_attention(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(layer_mha, "unified_attention", fake_unified_attention)

    sinks = torch.zeros(16)
    layer = _make_layer(
        kv_cache_dtype=kv_cache_dtype,
        sliding_window=sliding_window,
        sinks=sinks,
    )
    num_decodes = 4
    q = torch.empty((num_decodes, 16, 256), dtype=torch.bfloat16)
    k_cache, v_cache = _make_shuffled_kv(kv_cache_dtype=kv_cache_dtype, block_size=64)
    out = torch.empty_like(q)
    meta = _make_metadata(num_decodes=num_decodes, total_reqs=6)
    k_scale = (
        torch.tensor(0.5, dtype=torch.float32) if kv_cache_dtype == "fp8" else None
    )
    v_scale = (
        torch.tensor(0.25, dtype=torch.float32) if kv_cache_dtype == "fp8" else None
    )

    ret = layer.paged_attention_unified(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        k_scale=k_scale,
        v_scale=v_scale,
        num_decodes=num_decodes,
        out=out,
        attn_metadata=meta,
    )

    assert ret is out
    assert captured["q"] is q
    assert captured["k"] is k_cache
    assert captured["v"] is v_cache
    assert captured["out"] is out
    assert captured["cu_seqlens_q"] is meta.decode_metadata.query_start_loc
    assert captured["seqused_k"].shape == (num_decodes,)
    assert captured["block_table"].shape == (num_decodes, 16)
    assert captured["max_seqlen_q"] == 1
    assert captured["max_seqlen_k"] == 1024
    assert captured["window_size"] == expected_window
    assert captured["sinks"] is sinks
    assert captured["shuffled_kv_cache"] is True
    assert captured["k_descale"] is k_scale
    assert captured["v_descale"] is v_scale


@pytest.mark.parametrize(
    ("arch", "flydsl_enabled", "expect_hint"),
    [
        ("gfx1201", False, False),
        ("gfx1201", True, False),
        ("gfx1250", False, True),
    ],
)
def test_paged_attention_unified_rejects_per_token_fp8_scales(
    _mock_arch, arch, flydsl_enabled, expect_hint
):
    """Per-token FP8 refusal only hints ATOM_PA_FLYDSL=1 on FlyDSL-capable GPUs."""
    _mock_arch(arch, flydsl_enabled=flydsl_enabled)

    layer = _make_layer(kv_cache_dtype="fp8")
    q = torch.empty((4, 16, 256), dtype=torch.bfloat16)
    k_cache, v_cache = _make_shuffled_kv(kv_cache_dtype="fp8", block_size=64)
    out = torch.empty_like(q)
    meta = _make_metadata(num_decodes=4)
    per_token_scale = torch.ones((8, 4, 64), dtype=torch.float32)

    with pytest.raises(NotImplementedError, match="per-token") as exc_info:
        layer.paged_attention_unified(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            k_scale=per_token_scale,
            v_scale=per_token_scale,
            num_decodes=4,
            out=out,
            attn_metadata=meta,
        )

    msg = str(exc_info.value)
    if expect_hint:
        assert "ATOM_PA_FLYDSL=1" in msg
    else:
        assert "neither gluon nor FlyDSL" in msg
        assert "ATOM_PA_FLYDSL=1" not in msg


@pytest.mark.parametrize("kv_cache_dtype", ["bf16", "fp8"])
@pytest.mark.parametrize("unified_env", [False, True])
def test_gfx1250_flydsl_path_runs_through_real_flydsl_decode_seqs(
    _mock_arch, monkeypatch, kv_cache_dtype, unified_env
):
    """End-to-end bridge dispatch on gfx1250 with ATOM_PA_FLYDSL=1 using real flydsl_decode_seqs.

    Also verifies a leaked ATOM_USE_UNIFIED_ATTN=1 does not kick gfx1250 off FlyDSL.
    """
    _mock_arch("gfx1250", flydsl_enabled=True)
    monkeypatch.setattr(layer_mha.envs, "ATOM_USE_UNIFIED_ATTN", unified_env)

    pa_calls = []

    def fake_run_pa_decode(**kwargs):
        pa_calls.append(kwargs)
        return kwargs["output"]

    def fail_unified(**kwargs):
        raise AssertionError("gfx1250 FlyDSL-eligible decode should not hit unified")

    monkeypatch.setattr(layer_mha, "run_pa_decode", fake_run_pa_decode)
    monkeypatch.setattr(layer_mha, "unified_attention", fail_unified)

    layer = _make_layer(kv_cache_dtype=kv_cache_dtype)
    num_decodes = 4
    q = torch.empty((num_decodes, 16, 256), dtype=torch.bfloat16)
    k_cache, v_cache = _make_shuffled_kv(kv_cache_dtype=kv_cache_dtype, block_size=16)
    out = torch.empty_like(q)
    meta = _make_metadata(num_decodes=num_decodes, total_reqs=6)
    k_scale = (
        torch.ones((8, 4, 16), dtype=torch.float32) if kv_cache_dtype == "fp8" else None
    )
    v_scale = (
        torch.ones((8, 4, 16), dtype=torch.float32) if kv_cache_dtype == "fp8" else None
    )

    backend = layer._dispatch_decode_backend(num_decodes=num_decodes, max_qlen=1)
    assert backend == layer.paged_attention_unified

    ret = backend(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        k_scale=k_scale,
        v_scale=v_scale,
        num_decodes=num_decodes,
        out=out,
        attn_metadata=meta,
    )

    assert ret is out
    assert len(pa_calls) == 1
    assert pa_calls[0]["q"] is q
    assert pa_calls[0]["k_cache"] is k_cache
    assert pa_calls[0]["v_cache"] is v_cache
    assert pa_calls[0]["context_lens"].shape == (num_decodes,)
    assert pa_calls[0]["block_tables"].shape == (num_decodes, 16)
    if kv_cache_dtype == "fp8":
        assert pa_calls[0]["k_scale"].shape == (8, 4, 16, 1)
        assert pa_calls[0]["v_scale"].shape == (8, 4, 16, 1)
    else:
        assert pa_calls[0]["k_scale"] is None
        assert pa_calls[0]["v_scale"] is None


def test_triton_shuffle_pa_supports_decode_four_arch_and_guards(monkeypatch):
    k_cpu = torch.empty((2, 4, 32, 16, 8), dtype=torch.bfloat16)
    v_cpu = torch.empty((2, 4, 2, 256, 8), dtype=torch.bfloat16)
    monkeypatch.setattr(ba, "pa_decode_gluon_supports_arch", lambda: False)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx1201")
    assert ba.triton_shuffle_pa_supports_decode(k_cpu, v_cpu) is False

    class _FakeCuda5D:
        is_cuda = True

        def __init__(self, shape, dtype=torch.bfloat16):
            self.shape = shape
            self.dtype = dtype

        def dim(self):
            return len(self.shape)

    k_gpu = _FakeCuda5D((2, 4, 32, 16, 8))
    v_gpu = _FakeCuda5D((2, 4, 2, 256, 8))
    for arch, gluon, expect in [
        ("gfx942", True, False),
        ("gfx950", True, False),
        ("gfx1250", False, False),
        ("gfx1201", False, True),
        ("gfx1100", False, False),
    ]:
        monkeypatch.setattr(ba, "pa_decode_gluon_supports_arch", lambda g=gluon: g)
        monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda a=arch: a)
        assert ba.triton_shuffle_pa_supports_decode(k_gpu, v_gpu) is expect

    monkeypatch.setattr(ba, "pa_decode_gluon_supports_arch", lambda: False)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx1201")
    # Non-power-of-two head_dim (D=192)
    assert (
        ba.triton_shuffle_pa_supports_decode(
            _FakeCuda5D((2, 4, 24, 16, 8)), _FakeCuda5D((2, 4, 2, 192, 8))
        )
        is False
    )
    # block_size < 16 (BS=8) must fall back rather than raise inside kernel
    assert (
        ba.triton_shuffle_pa_supports_decode(
            _FakeCuda5D((2, 4, 32, 8, 8)), _FakeCuda5D((2, 4, 1, 256, 8))
        )
        is False
    )
    # block_size not divisible by x_size (BS=16, x=32)
    assert (
        ba.triton_shuffle_pa_supports_decode(
            _FakeCuda5D((2, 4, 8, 16, 32)), _FakeCuda5D((2, 4, 1, 256, 32))
        )
        is False
    )
    # Mismatched num_blocks or num_kv_heads
    assert (
        ba.triton_shuffle_pa_supports_decode(
            _FakeCuda5D((2, 4, 32, 16, 8)), _FakeCuda5D((3, 4, 2, 256, 8))
        )
        is False
    )
    assert (
        ba.triton_shuffle_pa_supports_decode(
            _FakeCuda5D((2, 4, 32, 16, 8)), _FakeCuda5D((2, 2, 2, 256, 8))
        )
        is False
    )
    # Mismatched dtype, q_scale, or alibi_slopes
    assert (
        ba.triton_shuffle_pa_supports_decode(
            k_gpu, _FakeCuda5D((2, 4, 2, 256, 8), dtype=torch.float16)
        )
        is False
    )
    assert (
        ba.triton_shuffle_pa_supports_decode(k_gpu, v_gpu, q_scale=torch.ones(1))
        is False
    )
    assert (
        ba.triton_shuffle_pa_supports_decode(k_gpu, v_gpu, alibi_slopes=torch.ones(4))
        is False
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required")
@pytest.mark.parametrize("kv_dtype", ["auto", "fp8"])
def test_vllm_plugin_gfx1201_routes_to_triton_pa_and_matches_ref(monkeypatch, kv_dtype):
    """Verify gfx1201 plugin routing matches unified_attention (BF16) and FP32 SDPA (FP8)."""
    from aiter.ops.triton.unified_attention import unified_attention

    monkeypatch.setattr(ba, "pa_decode_gluon_supports_arch", lambda: False)
    monkeypatch.setattr(layer_mha, "pa_decode_gluon_supports_arch", lambda: False)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx1201")

    inst = object.__new__(layer_mha.AttentionForVllmMHA)
    inst.layer_num = 0
    inst.sliding_window = -1
    inst.kv_cache_dtype = kv_dtype
    inst.alibi_slopes = None
    inst.sinks = None
    inst.scale = 256**-0.5
    inst.kv_scale = torch.tensor(1.0, device="cuda", dtype=torch.float32)

    torch.manual_seed(7)
    B, H, Hkv, D, BS, NB = 2, 16, 4, 256, 16, 8
    q = torch.randn((B, H, D), device="cuda", dtype=torch.bfloat16) * 0.5
    out = torch.empty_like(q)
    seq_lens = torch.full((B,), 32, device="cuda", dtype=torch.int32)
    bt = torch.arange(B * 2, device="cuda", dtype=torch.int32).view(B, 2)
    qsl = torch.arange(B + 1, device="cuda", dtype=torch.int32)
    dmeta = SimpleNamespace(max_query_len=1, max_seq_len=32, query_start_loc=qsl)
    ameta = SimpleNamespace(seq_lens=seq_lens, block_table=bt, decode_metadata=dmeta)

    if kv_dtype == "fp8":
        kc = (
            torch.randn((NB, Hkv, D // 16, BS, 16), device="cuda", dtype=torch.bfloat16)
            * 0.5
        ).to(aiter.dtypes.fp8)
        vc = (
            torch.randn((NB, Hkv, BS // 16, D, 16), device="cuda", dtype=torch.bfloat16)
            * 0.5
        ).to(aiter.dtypes.fp8)
        ks = torch.full((NB, Hkv, BS), 0.1, device="cuda", dtype=torch.float32)
        vs = torch.full((NB, Hkv, BS), 0.1, device="cuda", dtype=torch.float32)
    else:
        kc = (
            torch.randn((NB, Hkv, D // 8, BS, 8), device="cuda", dtype=torch.bfloat16)
            * 0.5
        )
        vc = (
            torch.randn((NB, Hkv, BS // 8, D, 8), device="cuda", dtype=torch.bfloat16)
            * 0.5
        )
        ks = vs = None

    called = []
    orig_triton = layer_mha.AttentionForVllmMHA.paged_attention_triton

    def _spy(self, *args, **kwargs):
        called.append(True)
        return orig_triton(self, *args, **kwargs)

    monkeypatch.setattr(layer_mha.AttentionForVllmMHA, "paged_attention_triton", _spy)
    res = layer_mha.AttentionForVllmMHA.paged_attention_unified(
        inst, q, kc, vc, ks, vs, B, out, ameta, ps=True
    )
    assert called == [True]

    if kv_dtype == "auto":
        ref_ua = torch.empty_like(q)
        unified_attention(
            q=q,
            k=kc,
            v=vc,
            out=ref_ua,
            cu_seqlens_q=qsl,
            seqused_k=seq_lens,
            max_seqlen_q=1,
            max_seqlen_k=32,
            softmax_scale=inst.scale,
            causal=True,
            alibi_slopes=None,
            window_size=(-1, -1),
            block_table=bt,
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            sinks=None,
            shuffled_kv_cache=True,
        )
        torch.testing.assert_close(res, ref_ua, atol=2e-2, rtol=1e-2)
    else:
        # Independent FP32 SDPA reference with per-token FP8 dequantization
        k_u = kc.permute(0, 1, 3, 2, 4).reshape(NB, Hkv, BS, D).float() * ks.unsqueeze(
            -1
        )
        v_u = vc.permute(0, 1, 2, 4, 3).reshape(NB, Hkv, BS, D).float() * vs.unsqueeze(
            -1
        )
        gqa = H // Hkv
        ref = torch.empty_like(q, dtype=torch.float32)
        for b in range(B):
            blks = bt[b].long()
            kb = k_u[blks].transpose(0, 1).reshape(Hkv, -1, D)
            vb = v_u[blks].transpose(0, 1).reshape(Hkv, -1, D)
            for h in range(H):
                kh = kb[h // gqa]
                vh = vb[h // gqa]
                scores = (q[b, h].float() @ kh.T) * inst.scale
                probs = torch.softmax(scores, dim=-1)
                ref[b, h] = probs @ vh
        torch.testing.assert_close(res, ref.to(q.dtype), atol=3e-2, rtol=2e-2)
