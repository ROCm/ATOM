# SPDX-License-Identifier: Apache-2.0
"""Byte-level oracle for ATOM's FP8 indexer key plane, on a GPU.

Layers 3 and 4 of ``tests/models/glm52/kernels/test_glm5_tp4_index_fp8.py``
(which holds the CPU layers 1 and 2 and says what each layer proves), against
the oracle in ``tests/glm52_index_fp8_oracle.py``:

3. ``test_aiter_writer_matches_oracle`` runs the real production writer
   (``aiter.indexer_k_quant_and_cache``) and diffs it against the oracle,
   which is what pins the oracle to production rather than to itself.
4. ``test_flydsl_writer_matches_oracle_bytes`` runs the kernel's own FP8 write
   expressions as a standalone one-wave-per-token kernel.  That is the only
   layer that can see whether ``cvt_pk_fp8_f32`` emits OCP E4M3 on this arch
   and whether the even-lane dword assembly orders its four bytes correctly.
   ``test_flydsl_writer_matches_aiter_at_ue8m0_boundary`` holds the same
   kernel against the real op where the two scale forms could disagree.
"""

import pytest
import torch
from glm52_index_fp8_oracle import (
    FP8_MAX,
    PAGE,
    kernel_plane,
    oracle_plane,
    sample,
)

from atom.models.glm52.mono.kernels.tp4_layout import (
    INDEX_ALIGNED_DIM,
    INDEX_DIM,
    index_fp8_data_dword,
    index_fp8_scale_dword,
)

pytestmark = pytest.mark.arch("gfx950")  # GLM-5.2's mono kernel is gfx950's alone


def _build_index_writer(tokens: int, page: int = PAGE):
    """A one-wave-per-token FlyDSL kernel holding tp4_kernel's FP8 write verbatim.

    The CPU layers cannot see whether the kernel's *expressions* lower to
    those bytes: whether ``cvt_pk_fp8_f32`` emits OCP E4M3 on this arch, whether
    the exponent arithmetic survives, whether the even-lane dword assembly puts
    the four bytes in the right order.  Running the whole MonoKernel would
    answer that, but it needs four GPUs and a layer's worth of weights.  This
    runs the same twenty lines on their own.

    The quantize block below is a copy of the ``const_expr(index_fp8)`` branch in
    ``tp4_kernel.py``'s cache stage, and a copy is a thing that can drift -- keep
    them together.
    """

    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import math as fmath
    from flydsl.expr import range_constexpr, rocdl
    from flydsl.expr.typing import Int64, T

    from atom.models.glm52.mono.kernels.tp4_layout import fp8_pe_upper_pair_lane
    from atom.mono.device.ops import bpermute_i32
    from atom.mono.device.ops import rsrc as _rsrc
    from atom.mono.device.ops import xred as _xred

    @flyc.kernel(known_block_size=[64, 1, 1])
    def write_index_rows(k_in: Int64, slot_in: Int64, plane: Int64):
        lane = fx.thread_idx.x
        token = fx.block_idx.x
        r_k, r_plane = _rsrc(k_in), _rsrc(plane)
        slot = fx.Int32(bo.buffer_load(_rsrc(slot_in), token, vec_width=1, dtype=T.i32))
        i0 = lane * 2
        v0 = fx.Float32(fx.BFloat16(bo.buffer_load(r_k, token * INDEX_DIM + i0, vec_width=1, dtype=T.bf16)))
        v1 = fx.Float32(fx.BFloat16(bo.buffer_load(r_k, token * INDEX_DIM + i0 + 1, vec_width=1, dtype=T.bf16)))

        amax = fx.max(fmath.absf(v0), fmath.absf(v1))
        for sh in range_constexpr(6):
            amax = _xred(amax, 32 >> sh, fx.max)
        amax = fx.max(amax, fx.Float32(1.0e-4))
        bits = amax.bitcast(fx.Int32)
        exponent = ((bits >> 23) & fx.Int32(0xFF)) - 8
        exponent = exponent + ((bits & fx.Int32(0x7FFFFF)) > fx.Int32(0x600000)).select(fx.Int32(1), fx.Int32(0))
        exponent = fx.max(fx.min(exponent, fx.Int32(254)), fx.Int32(1))
        qs = (exponent << 23).bitcast(fx.Float32)
        inv = ((fx.Int32(254) - exponent) << 23).bitcast(fx.Float32)
        q0 = fx.min(fx.max(v0 * inv, -FP8_MAX), FP8_MAX)
        q1 = fx.min(fx.max(v1 * inv, -FP8_MAX), FP8_MAX)
        pg, row = slot // page, slot % page
        pair = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, q0, q1, fx.Int32(0), False)) & fx.Int32(0xFFFF)
        upper_pair = bpermute_i32(fp8_pe_upper_pair_lane(lane) * 4, pair)
        if lane % 2 == 0:
            bo.buffer_store(pair | (upper_pair << 16), r_plane, index_fp8_data_dword(pg, row, i0, page))
        if lane == 0:
            bo.buffer_store(qs, r_plane, index_fp8_scale_dword(pg, row, page))

    @flyc.jit
    def launch(k_in: Int64, slot_in: Int64, plane: Int64, stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        write_index_rows(k_in, slot_in, plane).launch(grid=(tokens,), block=(64,), stream=stream)

    return launch


def test_flydsl_writer_matches_oracle_bytes():
    """The kernel's own expressions, on the GPU, against the oracle's bytes."""

    tokens = 128
    k, slots, blocks = sample(tokens, seed=21)
    device = torch.device("cuda")
    plane = torch.zeros(
        (blocks, PAGE, INDEX_ALIGNED_DIM), dtype=torch.uint8, device=device
    )
    # Keep both alive: the launcher takes raw pointers, so a temporary would be
    # freed and reused before the kernel ran.
    keys = k.to(device).contiguous()
    slot_tensor = torch.tensor(slots, dtype=torch.int32, device=device)
    _build_index_writer(tokens)(
        keys.data_ptr(), slot_tensor.data_ptr(), plane.data_ptr()
    )
    torch.cuda.synchronize()
    produced = plane.cpu()
    oracle = oracle_plane(k, slots, blocks)
    mismatched = int((produced != oracle).sum())
    assert (
        mismatched == 0
    ), f"{mismatched} of {produced.numel()} bytes differ from the oracle"


def _bf16_ue8m0_boundary_triplet(m: int) -> tuple[float, float, float]:
    """(below, at, above) bf16-exact amax values bracketing ``1.75 * 2**m``.

    ``1.75 * 2**m`` is the one place ``exp2(ceil(log2(amax / 448)))`` can
    disagree with the exponent-field form: the quotient lands exactly on a
    power of two, and ``ceil`` is a cliff there. bf16 has 7 explicit mantissa
    bits, so its ulp at this exponent is ``2**(m - 7)``, and both the boundary
    value and its neighbors are exact bf16 values -- no float64-to-bf16
    rounding can move them off the point being tested.
    """

    base = 1.75 * (2.0**m)
    ulp = (2.0**-7) * (2.0**m)
    return (base - ulp, base, base + ulp)


def test_flydsl_writer_matches_aiter_at_ue8m0_boundary():
    """The open question: does the kernel's exponent-field scale agree with
    aiter's actual ``exp2f(ceilf(log2f(amax / 448)))`` float32 computation,
    bit for bit, at ``amax = 1.75 * 2**m`` -- the only point where they could
    disagree -- and at the bf16 values one ulp either side of it.

    aiter computes this with real float32 division and ``log2f`` / ``ceilf``
    / ``exp2f`` (``cache_kernels.cu:1367-1372``, the kernel behind
    ``aiter.indexer_k_quant_and_cache``), not a reciprocal multiply, so the
    1-ulp reciprocal slip this task hypothesized does not apply to the
    division step itself. But ``log2f``/``exp2f`` are still transcendental
    approximations, and nothing elsewhere runs the real op at this exact
    boundary -- random data, as the CPU file's
    ``test_scale_matches_the_float_formula`` notes, essentially never lands
    there. This compares the kernel's own FlyDSL write expressions (not the
    Python oracle) directly against the real op's output bytes, on rows
    engineered to sit on the cliff.
    """

    import aiter
    from aiter.ops.cache import indexer_k_quant_and_cache

    assert torch.finfo(aiter.dtypes.fp8).max == FP8_MAX, "this box is not OCP fp8"

    rows: list[float] = []
    for m in range(-10, 11):
        rows.extend(_bf16_ue8m0_boundary_triplet(m))
    tokens = len(rows)
    blocks = (tokens + PAGE - 1) // PAGE
    slots = list(range(tokens))

    k = torch.zeros((tokens, INDEX_DIM), dtype=torch.bfloat16)
    for i, amax in enumerate(rows):
        k[i, 0] = torch.tensor(amax, dtype=torch.bfloat16)

    device = torch.device("cuda")
    keys = k.to(device).contiguous()
    slot_i64 = torch.tensor(slots, dtype=torch.int64, device=device)
    slot_i32 = torch.tensor(slots, dtype=torch.int32, device=device)

    aiter_plane = torch.zeros(
        (blocks, PAGE, INDEX_ALIGNED_DIM), dtype=aiter.dtypes.fp8, device=device
    )
    indexer_k_quant_and_cache(
        keys, aiter_plane, slot_i64, INDEX_DIM, "ue8m0", preshuffle=True
    )
    aiter_bytes = aiter_plane.view(torch.uint8).cpu()

    kernel_plane_bytes = torch.zeros(
        (blocks, PAGE, INDEX_ALIGNED_DIM), dtype=torch.uint8, device=device
    )
    _build_index_writer(tokens)(
        keys.data_ptr(), slot_i32.data_ptr(), kernel_plane_bytes.data_ptr()
    )
    torch.cuda.synchronize()
    kernel_bytes = kernel_plane_bytes.cpu()

    mismatched = int((aiter_bytes != kernel_bytes).sum())
    assert mismatched == 0, (
        f"{mismatched} of {aiter_bytes.numel()} bytes differ between aiter's real "
        "writer and the kernel's own expressions at the ue8m0 boundary (amax = "
        "1.75 * 2**m, and the bf16 values one ulp either side of it)"
    )


def test_aiter_writer_matches_oracle():
    """Pin the transcription to the production writer itself."""

    import aiter
    from aiter.ops.cache import indexer_k_quant_and_cache

    assert torch.finfo(aiter.dtypes.fp8).max == FP8_MAX, "this box is not OCP fp8"
    k, slots, blocks = sample(256, seed=13)
    device = torch.device("cuda")
    plane = torch.zeros(
        (blocks, PAGE, INDEX_ALIGNED_DIM), dtype=aiter.dtypes.fp8, device=device
    )
    indexer_k_quant_and_cache(
        k.to(device),
        plane,
        torch.tensor(slots, dtype=torch.int64, device=device),
        INDEX_DIM,
        "ue8m0",
        preshuffle=True,
    )
    produced = plane.view(torch.uint8).cpu()
    oracle = oracle_plane(k, slots, blocks)
    mismatched = int((produced != oracle).sum())
    assert (
        mismatched == 0
    ), f"{mismatched} of {produced.numel()} bytes differ from aiter"
    assert torch.equal(produced, kernel_plane(k, slots, blocks))
