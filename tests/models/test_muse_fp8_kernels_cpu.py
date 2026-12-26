# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The Muse FP8 attention stack's Triton kernels that only index, scale and round, run
on the CPU interpreter (`triton_cpu_emulator`) and checked against references written
out independently of the kernel source: a table of the E4M3FN values, element-by-
element cache addressing, float64 math.

The kernels run as the source is written, so a wrong stride, scale, mask or rounding
constant fails here; what the interpreter cannot show is hardware behaviour (the
gfx950 conversion instructions, fp32 summation order, codegen) and the attention
kernels themselves (gluon / aggregate based), which need a GPU.
"""

import pytest
import torch
import triton_cpu_emulator as emu
from muse_cpu_stack import (
    e4m3_decode,
    e4m3_round,
    empty_kv_caches,
    expected_kv_cache,
    muse_stack,
)


@pytest.fixture(scope="module")
def stack():
    with muse_stack() as modules:
        yield modules


@pytest.fixture
def fixed(stack, monkeypatch):
    module = stack["muse_fixed_fp8"]
    emu.emulate(
        monkeypatch,
        module,
        "_encode_rows",
        "_encode_rows_packed",
        "_scatter_bytes",
        "_muse_verify_qkv_store",
    )
    return module


@pytest.fixture
def k1_store(stack, fixed, monkeypatch):
    module = stack["muse_k1_store"]
    emu.emulate(monkeypatch, module, "_prologue_store_kernel")
    return module


# ---- the reference rounding itself -------------------------------------------------


def test_reference_rounding_agrees_with_torchs_cast_where_both_are_defined():
    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    x = bits.view(torch.bfloat16)
    finite = x.float().abs() <= 448.0  # torch saturates / differs beyond it
    got = e4m3_round(x[finite])
    want = x[finite].to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(got, want)


def test_reference_rounding_edges():
    values = torch.tensor(
        [0.0, -0.0, 2.0**-10, 3 * 2.0**-10, 448.0, 460.0, 464.0, 464.5, 1e9, -500.0]
    )
    codes = e4m3_round(values).tolist()
    assert codes == [0x00, 0x80, 0x00, 0x02, 0x7E, 0x7E, 0x7E, 0x7F, 0x7F, 0xFF]
    decoded = e4m3_decode(torch.tensor([0x00, 0x01, 0x08, 0x38, 0x7E, 0x7F, 0xB8]))
    assert decoded[:5].tolist() == [0.0, 2.0**-9, 2.0**-6, 1.0, 448.0]
    assert torch.isnan(decoded[5]) and decoded[6] == -1.0


# ---- bf16 -> E4M3FN bytes ----------------------------------------------------------


def test_bf16_to_e4m3fn_bytes_matches_the_table_for_every_bf16_value(fixed):
    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    x = bits.view(torch.bfloat16)
    got = fixed._bf16_to_e4m3fn_bytes(emu._wrap(x)).to(torch.uint8)
    want = e4m3_round(x)
    assert torch.equal(got, want), [
        (hex(int(b) & 0xFFFF), hex(int(g)), hex(int(w)))
        for b, g, w in zip(
            bits[got != want][:5], got[got != want][:5], want[got != want][:5]
        )
    ]


# ---- per-row E4M3 encoding ---------------------------------------------------------


def _rows(rows, width, seed):
    generator = torch.Generator().manual_seed(seed)
    x = (
        torch.randn(rows, width, generator=generator)
        * torch.logspace(-3, 3, rows)[:, None]
    )
    return x.to(torch.bfloat16)


def _encode_reference(x):
    """Per row: scale = max|x| / 448 (at least 1e-12), codes = E4M3(x / scale)."""
    amax = x.float().abs().amax(dim=1, keepdim=True)
    scale = torch.clamp(amax / 448.0, min=1e-12)
    codes = e4m3_round(torch.clamp(x.float() / scale, -448.0, 448.0))
    return codes, scale


@pytest.mark.parametrize("rows,width", [(1, 16), (5, 96), (3, 144), (4, 128)])
def test_encode_rows_scales_each_row_to_448_and_rounds(fixed, rows, width):
    x = _rows(rows, width, seed=rows * 1000 + width)
    x[0, :] = 0  # an all-zero row keeps the 1e-12 floor scale
    if rows > 2:
        x[2, :] = x[2, :] * 0 + 3e-14  # a row far below the floor
    codes, scales = fixed.encode_rows(x)
    want_codes, want_scales = _encode_reference(x)
    assert codes.dtype == torch.float8_e4m3fn and codes.shape == (rows, width)
    assert scales.dtype == torch.float32 and scales.shape == (rows, 1)
    assert torch.equal(scales, want_scales)
    assert torch.equal(codes.view(torch.uint8), want_codes)
    # what the codes mean: dequantised values are the input to within E4M3 precision
    decoded = e4m3_decode(codes.view(torch.uint8)) * scales.double()
    quotient = (x.float() / scales).abs().double().clamp(max=448.0)
    tolerance = scales.double() * (quotient / 16 + 2.0**-10) * 1.0001
    assert bool(((decoded - x.double()).abs() <= tolerance).all())
    # the largest element of a row above the floor scale is the 448 code
    for row in range(rows):
        if float(want_scales[row]) > 1e-12:
            assert float(decoded[row].abs().max()) == pytest.approx(
                float(x[row].float().abs().max()), rel=1e-6
            )


def test_encode_rows_accepts_a_strided_input_and_rejects_other_dtypes(fixed):
    wide = _rows(4, 64, seed=3)
    view = wide[:, 8:56]  # non-contiguous rows of width 48
    codes, scales = fixed.encode_rows(view)
    want_codes, want_scales = _encode_reference(view.contiguous())
    assert torch.equal(codes.view(torch.uint8), want_codes)
    assert torch.equal(scales, want_scales)
    with pytest.raises(AssertionError):
        fixed.encode_rows(view.float())
    with pytest.raises(AssertionError):
        fixed.encode_rows(view.reshape(2, 2, 48))


@pytest.mark.parametrize("rows,width", [(3, 48), (6, 160), (1, 16)])
def test_encode_rows_packed_row_is_codes_then_scale_then_pad(fixed, rows, width):
    x = _rows(rows, width, seed=7 * rows + width)
    packed = fixed.encode_rows_packed(x)
    assert packed.dtype == torch.uint8 and packed.shape == (rows, width + 16)
    want_codes, want_scales = _encode_reference(x)
    assert torch.equal(packed[:, :width], want_codes)
    scale_bytes = packed[:, width : width + 4].contiguous()
    assert torch.equal(scale_bytes.view(torch.float32), want_scales)
    # the same codes / scales the unpacked encoder returns
    codes, scales = fixed.encode_rows(x)
    assert torch.equal(packed[:, :width], codes.view(torch.uint8))
    assert torch.equal(scale_bytes.view(torch.float32), scales)


def test_fp8_rows_unpacks_a_gathered_packed_buffer(fixed, stack):
    rows, width = 5, 64
    x = _rows(rows, width, seed=11)
    packed = fixed.encode_rows_packed(x)
    gathered = torch.cat([packed, torch.full((3, width + 16), 0xEE, dtype=torch.uint8)])
    unpacked = fixed.Fp8Rows(gathered, rows, width)  # more rows gathered than used
    want_codes, want_scales = _encode_reference(x)
    assert unpacked.shape == (rows, width) and unpacked.width == width
    assert unpacked.dtype == torch.bfloat16
    assert unpacked.codes.dtype == torch.float8_e4m3fn
    assert torch.equal(unpacked.codes.view(torch.uint8), want_codes)
    assert unpacked.scales.shape == (rows, 1)
    assert torch.equal(unpacked.scales, want_scales)


def test_encode_rows_packed_needs_a_width_that_is_a_multiple_of_16(fixed):
    with pytest.raises(AssertionError):
        fixed.encode_rows_packed(_rows(2, 40, seed=1))


def test_qkvg_rows_gemm_applies_both_scales(fixed):
    """``Fp8Rows`` x the E4M3 weight with per-row and per-output-channel scales is the
    matrix product of the dequantised operands."""
    rows, width, out_features = 6, 64, 32
    x = _rows(rows, width, seed=21)
    weight = (
        torch.randn(out_features, width, generator=torch.Generator().manual_seed(5))
        * 0.1
    ).to(torch.bfloat16)
    packed = fixed.encode_rows_packed(x)
    activations = fixed.Fp8Rows(packed, rows, width)
    weight_codes, weight_scales = fixed.encode_rows(weight)
    got = fixed.qkvg_rows_gemm(activations, weight_codes, weight_scales)
    dequantised_x = (
        e4m3_decode(activations.codes.view(torch.uint8)) * activations.scales.double()
    )
    dequantised_w = e4m3_decode(weight_codes.view(torch.uint8)) * weight_scales.double()
    want = dequantised_x @ dequantised_w.t()
    assert got.dtype == torch.bfloat16 and got.shape == (rows, out_features)
    torch.testing.assert_close(
        got.double(), want, rtol=2.0**-7, atol=1e-3 * float(want.abs().max())
    )


# ---- writing K / V into the paged cache --------------------------------------------


@pytest.mark.parametrize(
    "heads,dim,page,slots",
    [
        (2, 64, 32, [0, 5, 31, 32, 95, -1, 64]),
        (3, 48, 16, [47, 0, 33, 16, 17, -1]),  # heads * dim not a power of two
        (1, 32, 16, [3]),
    ],
)
def test_store_muse_fp8_writes_each_byte_at_its_shuffled_address(
    fixed, heads, dim, page, slots
):
    count = len(slots)
    blocks = max(max(slots) // page + 1, 1) + 1
    generator = torch.Generator().manual_seed(heads * dim + page)
    k = (torch.randn(count, heads, dim, generator=generator) * 3).to(torch.bfloat16)
    v = (torch.randn(count, heads, dim, generator=generator) * 3).to(torch.bfloat16)
    slot_tensor = torch.tensor(slots, dtype=torch.int64)
    k_cache, v_cache, k_shape, v_shape = empty_kv_caches(blocks, heads, dim, page)
    fixed.store_muse_fp8(k, v, k_cache, v_cache, slot_tensor)
    # the bytes are torch's own E4M3 cast of the value
    k_bytes = k.to(torch.float8_e4m3fn).view(torch.uint8)
    v_bytes = v.to(torch.float8_e4m3fn).view(torch.uint8)
    want_k, want_v = expected_kv_cache(k_bytes, v_bytes, slot_tensor, k_shape, v_shape)
    assert torch.equal(k_cache.view(torch.uint8), want_k)
    assert torch.equal(v_cache.view(torch.uint8), want_v)


def test_store_muse_fp8_takes_strided_k_v_and_int32_slots(fixed):
    heads, dim, page, count = 2, 32, 16, 4
    fused = (
        torch.randn(count, 3 * heads * dim, generator=torch.Generator().manual_seed(2))
        * 2
    ).to(torch.bfloat16)
    k = fused[:, : heads * dim].reshape(count, heads, dim)
    v = fused[:, heads * dim : 2 * heads * dim].reshape(count, heads, dim)
    assert not k.is_contiguous()
    slots = torch.tensor([20, 1, 2, 3], dtype=torch.int32)
    k_cache, v_cache, k_shape, v_shape = empty_kv_caches(2, heads, dim, page)
    fixed.store_muse_fp8(k, v, k_cache, v_cache, slots)
    want_k, want_v = expected_kv_cache(
        k.to(torch.float8_e4m3fn).view(torch.uint8),
        v.to(torch.float8_e4m3fn).view(torch.uint8),
        slots,
        k_shape,
        v_shape,
    )
    assert torch.equal(k_cache.view(torch.uint8), want_k)
    assert torch.equal(v_cache.view(torch.uint8), want_v)


def test_store_muse_fp8_with_no_tokens_writes_nothing_and_checks_nothing(fixed):
    k_cache, v_cache, _k_shape, _v_shape = empty_kv_caches(1, 2, 32, 16)
    empty = torch.empty(0, 2, 32, dtype=torch.bfloat16)
    fixed.store_muse_fp8(
        empty, empty, k_cache, v_cache, torch.empty(0, dtype=torch.int64)
    )
    assert bool((k_cache.view(torch.uint8) == 0x55).all())
    assert bool((v_cache.view(torch.uint8) == 0x55).all())


def test_store_muse_fp8_rejects_a_cache_laid_out_for_other_dimensions(fixed):
    heads, dim, page = 2, 32, 16
    k = v = torch.zeros(1, heads, dim, dtype=torch.bfloat16)
    k_cache, v_cache, _, _ = empty_kv_caches(2, heads, dim, page)
    slots = torch.tensor([0])
    with pytest.raises(AssertionError):  # V cache of another head count
        fixed.store_muse_fp8(k, v, k_cache, v_cache[:, :1], slots)
    with pytest.raises(AssertionError):  # not an E4M3 cache
        fixed.store_muse_fp8(k, v, k_cache.view(torch.uint8), v_cache, slots)
    with pytest.raises(AssertionError):  # fewer slots than tokens
        fixed.store_muse_fp8(
            k.repeat(2, 1, 1), v.repeat(2, 1, 1), k_cache, v_cache, slots
        )


# ---- the verify step's q8 + K / V store --------------------------------------------

VERIFY_Q_HEADS, VERIFY_KV_HEADS, VERIFY_DIM = 32, 4, 64


def _verify_inputs(rows, seed):
    """q, k, v bf16 views of a fused projection (the layout the model hands over)."""
    generator = torch.Generator().manual_seed(seed)
    width = (VERIFY_Q_HEADS + 2 * VERIFY_KV_HEADS) * VERIFY_DIM
    fused = torch.randn(rows, width + 128, generator=generator) * 2
    fused[0, 5] = 1000.0  # beyond the E4M3 range: the NaN code
    fused[0, 6] = 464.0  # the midpoint: rounds down to 448
    fused = fused.to(torch.bfloat16)
    q = fused[:, : VERIFY_Q_HEADS * VERIFY_DIM].reshape(
        rows, VERIFY_Q_HEADS, VERIFY_DIM
    )
    k_start = VERIFY_Q_HEADS * VERIFY_DIM
    v_start = k_start + VERIFY_KV_HEADS * VERIFY_DIM
    k = fused[:, k_start:v_start].reshape(rows, VERIFY_KV_HEADS, VERIFY_DIM)
    v = fused[:, v_start : v_start + VERIFY_KV_HEADS * VERIFY_DIM].reshape(
        rows, VERIFY_KV_HEADS, VERIFY_DIM
    )
    return q, k, v


@pytest.mark.parametrize(
    "rows,page,slots", [(8, 32, [0, 1, 2, 3, 4, 5, 6, 7]), (3, 16, [40, -1, 17])]
)
def test_encode_verify_qkv_returns_q8_and_scatters_k_v(fixed, rows, page, slots):
    q, k, v = _verify_inputs(rows, seed=rows + page)
    blocks = max(slots) // page + 2
    k_cache, v_cache, k_shape, v_shape = empty_kv_caches(
        blocks, VERIFY_KV_HEADS, VERIFY_DIM, page
    )
    slot_tensor = torch.tensor(slots, dtype=torch.int64)
    q8 = fixed.encode_verify_qkv(q, k, v, k_cache, v_cache, slot_tensor)
    assert q8.dtype == torch.float8_e4m3fn and q8.shape == (
        rows,
        VERIFY_Q_HEADS,
        VERIFY_DIM,
    )
    assert torch.equal(q8.view(torch.uint8), e4m3_round(q))
    want_k, want_v = expected_kv_cache(
        e4m3_round(k), e4m3_round(v), slot_tensor, k_shape, v_shape
    )
    assert torch.equal(k_cache.view(torch.uint8), want_k)
    assert torch.equal(v_cache.view(torch.uint8), want_v)


def test_encode_verify_qkv_checks_the_head_layout_it_is_written_for(fixed):
    q, k, v = _verify_inputs(2, seed=1)
    k_cache, v_cache, _, _ = empty_kv_caches(2, VERIFY_KV_HEADS, VERIFY_DIM, 16)
    slots = torch.tensor([0, 1])
    with pytest.raises(AssertionError):  # 16 q heads, not Muse's 32
        fixed.encode_verify_qkv(q[:, :16], k, v, k_cache, v_cache, slots)
    with pytest.raises(AssertionError):  # K and V caches swapped
        fixed.encode_verify_qkv(q, k, v, v_cache, k_cache, slots)
    with pytest.raises(AssertionError):  # a strided slot vector
        fixed.encode_verify_qkv(q, k, v, k_cache, v_cache, torch.arange(8)[::4])


# ---- the fused prologue + store ----------------------------------------------------

PROLOGUE_HEADS = 40  # 32 q | 4 k | 4 v heads of 64 in the fused projection


def _prologue_reference(qkv, positions, cos, sin, qk_scale, eps):
    """q8 / k / v bytes: per-head weightless RMSNorm of the q and k heads (the q heads
    times ``qk_scale``), rounded to bf16, neox RoPE (cos / sin ``[position, 32]``
    on dim ``j`` and ``j + 32``) rounded to bf16, v untouched, all to E4M3."""
    rows = qkv.shape[0]
    heads = qkv[:, : PROLOGUE_HEADS * 64].reshape(rows, PROLOGUE_HEADS, 64)
    h64 = heads.double()
    inverse = torch.rsqrt((h64 * h64).sum(-1, keepdim=True) / 64.0 + eps).float()
    factor = torch.ones(PROLOGUE_HEADS)
    factor[:32] = qk_scale
    normed = (
        (heads.float() * inverse * factor.view(1, -1, 1)).to(torch.bfloat16).float()
    )
    if cos is not None:
        c = cos[positions.long()].float().unsqueeze(1)
        s = sin[positions.long()].float().unsqueeze(1)
        low, high = normed[..., :32], normed[..., 32:]
        rotated = torch.cat([low * c - high * s, high * c + low * s], dim=-1)
        normed = rotated.to(torch.bfloat16).float()
    result = torch.where(
        (torch.arange(PROLOGUE_HEADS) >= 36).view(1, -1, 1), heads.float(), normed
    ).to(torch.bfloat16)
    codes = e4m3_round(result)
    return codes[:, :32], codes[:, 32:36], codes[:, 36:]


@pytest.mark.parametrize("rope", [True, False])
@pytest.mark.parametrize("rows,page", [(1, 16), (5, 32)])
def test_prologue_store_matches_norm_scale_rope_round_and_scatter(
    k1_store, rows, page, rope
):
    generator = torch.Generator().manual_seed(100 * rows + page + rope)
    row_stride = PROLOGUE_HEADS * 64 + 192  # the projection is wider than q|k|v
    qkv = (torch.randn(rows, row_stride, generator=generator) * 2).to(torch.bfloat16)
    max_pos = 50
    cos = torch.cos(torch.rand(max_pos, 32, generator=generator) * 6).to(torch.bfloat16)
    sin = torch.sin(torch.rand(max_pos, 32, generator=generator) * 6).to(torch.bfloat16)
    positions = torch.randint(
        0, max_pos, (rows,), generator=generator, dtype=torch.int64
    )
    slots = torch.tensor(
        [(i * 7 + 3) % (3 * page) for i in range(rows)], dtype=torch.int64
    )
    if rows > 2:
        slots[1] = -1  # skipped by the cache write, q still produced
    qk_scale, eps = 0.18, 1e-6
    k_cache, v_cache, k_shape, v_shape = empty_kv_caches(4, 4, 64, page)
    q8 = k1_store.prologue_store(
        qkv,
        positions,
        cos if rope else None,
        sin if rope else None,
        qk_scale,
        eps,
        k_cache,
        v_cache,
        slots,
    )
    want_q, want_k, want_v = _prologue_reference(
        qkv, positions, cos if rope else None, sin if rope else None, qk_scale, eps
    )
    assert q8.dtype == torch.float8_e4m3fn and q8.shape == (rows, 32, 64)
    assert torch.equal(q8.view(torch.uint8), want_q)
    want_k_cache, want_v_cache = expected_kv_cache(
        want_k, want_v, slots, k_shape, v_shape
    )
    assert torch.equal(k_cache.view(torch.uint8), want_k_cache)
    assert torch.equal(v_cache.view(torch.uint8), want_v_cache)


def test_prologue_store_checks_its_inputs(k1_store):
    qkv = torch.zeros(2, PROLOGUE_HEADS * 64, dtype=torch.bfloat16)
    k_cache, v_cache, _, _ = empty_kv_caches(2, 4, 64, 16)
    slots = torch.tensor([0, 1])
    positions = torch.zeros(2, dtype=torch.int64)
    args = (positions, None, None, 0.1, 1e-6, k_cache, v_cache, slots)
    with pytest.raises(AssertionError):  # narrower than q|k|v
        k1_store.prologue_store(qkv[:, :2000], *args)
    with pytest.raises(AssertionError):  # not bf16
        k1_store.prologue_store(qkv.float(), *args)
    with pytest.raises(AssertionError):  # K / V caches swapped
        k1_store.prologue_store(
            qkv, positions, None, None, 0.1, 1e-6, v_cache, k_cache, slots
        )
