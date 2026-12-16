# SPDX-License-Identifier: Apache-2.0
"""Byte-level oracle for ATOM's FP8 indexer key plane.

The GLM-5.2 TP4 MonoKernel's fused indexer writes and reads the same index
cache ATOM's production indexer uses.  Getting the preshuffle, the scale
direction or a segment offset wrong produces a plane that loads without error
and scores worse -- there is no exception to catch -- so the only cheap way to
know is to diff bytes against the writer that owns the format.

Four layers, cheapest first; the two CPU layers are here, the oracle itself in
``tests/glm52_index_fp8_oracle.py``:

1. ``oracle_plane`` is a transcription of aiter's pure-torch reference
   (``aiter/op_tests/test_indexer_k_quant_and_cache.py``: ``_split_k_scale``,
   ``_write_block_preshuffle``, ``_compute_ref_scale``, ``run_torch``).  It
   needs neither a GPU nor aiter.
2. ``kernel_plane`` writes the same input through
   ``tp4_layout.index_fp8_data_dword`` / ``index_fp8_scale_dword`` -- the
   address arithmetic ``tp4_kernel.py`` itself calls -- and through
   ``ue8m0_scale``, the integer-exponent form of the scale the kernel
   computes.  Layer 1 and layer 2 must agree byte for byte.
3. ``test_aiter_writer_matches_oracle`` runs the real production writer
   (``aiter.indexer_k_quant_and_cache``) on a GPU and diffs it against layer 1,
   which is what pins layer 1 to production rather than to itself.
4. ``test_flydsl_writer_matches_oracle_bytes`` runs the kernel's own FP8 write
   expressions as a standalone one-wave-per-token kernel.  That is the only
   layer that can see whether ``cvt_pk_fp8_f32`` emits OCP E4M3 on this arch
   and whether the even-lane dword assembly orders its four bytes correctly.

Layers 3 and 4 run on a GPU, in
``tests/gpu/models/glm52/kernels/test_glm5_tp4_index_fp8.py``.

What this file does NOT prove: the read path.  Dequantization is exercised only
by compiling it; nothing here scores anything.  And layer 4 is a *copy* of the
kernel's twenty-line write block, not a call into it, so the two can drift.
"""

import math

import torch
from glm52_index_fp8_oracle import FP8_MAX, PAGE, kernel_plane, oracle_plane, sample, ue8m0_scale

from atom.models.glm52.mono.kernels.tp4_layout import (
    INDEX_ALIGNED_DIM,
    INDEX_DIM,
    index_fp8_scale_dword,
)


def test_aligned_dim_is_144():
    assert INDEX_ALIGNED_DIM == 144


def test_scale_matches_the_float_formula():
    """The integer-exponent scale equals exp2(ceil(log2(amax / 448)))."""

    generator = torch.Generator().manual_seed(7)
    amax = torch.cat(
        [
            torch.rand(20000, generator=generator) * 40.0 + 1e-3,
            # Values whose quotient lands exactly on a power of two: amax =
            # 1.75 * 2**m is the boundary the float form can fall off.
            torch.tensor([1.75 * 2.0**m for m in range(-10, 11)]),
            torch.tensor([448.0 * 2.0**m for m in range(-10, 11)]),
        ]
    )
    reference = torch.tensor([2.0 ** math.ceil(math.log2(float(v) / FP8_MAX)) for v in amax], dtype=torch.float32)
    assert torch.equal(ue8m0_scale(amax), reference)


def test_kernel_layout_matches_oracle_bytes():
    """The kernel's address arithmetic and scale reproduce aiter's plane."""

    k, slots, blocks = sample(256)
    oracle = oracle_plane(k, slots, blocks)
    mine = kernel_plane(k, slots, blocks)
    mismatched = int((oracle != mine).sum())
    assert mismatched == 0, f"{mismatched} of {oracle.numel()} bytes differ"


def test_kernel_layout_matches_oracle_on_shuffled_pages():
    """Physical pages need not be in logical order."""

    k, _, blocks = sample(256, seed=3)
    generator = torch.Generator().manual_seed(11)
    pages = torch.randperm(blocks, generator=generator).tolist()
    slots = [pages[i // PAGE] * PAGE + i % PAGE for i in range(k.shape[0])]
    assert torch.equal(oracle_plane(k, slots, blocks), kernel_plane(k, slots, blocks))


def test_negative_slots_write_nothing():
    k, slots, blocks = sample(64, seed=5)
    slots = [-1 if i % 3 == 0 else s for i, s in enumerate(slots)]
    mine = kernel_plane(k, slots, blocks)
    assert torch.equal(oracle_plane(k, slots, blocks), mine)
    for i, slot in enumerate(slots):
        if slot < 0:
            row = mine.view(-1, PAGE, INDEX_ALIGNED_DIM)[i // PAGE]
            assert int(row.view(-1)[index_fp8_scale_dword(0, i % PAGE, PAGE) * 4 : ][:4].sum()) == 0


def test_padding_is_never_written():
    """The last 12 bytes of each 144-byte row stay zero."""

    k, slots, blocks = sample(128, seed=9)
    plane = kernel_plane(k, slots, blocks).view(blocks, PAGE * INDEX_ALIGNED_DIM)
    assert int(plane[:, PAGE * (INDEX_DIM + 4) :].sum()) == 0


def test_harness_rejects_a_row_major_plane():
    """Trap 2 of the format spec: skipping the MFMA 16x16 preshuffle."""

    k, slots, blocks = sample(64, seed=1)
    assert not torch.equal(oracle_plane(k, slots, blocks), kernel_plane(k, slots, blocks, preshuffle=False))


def test_harness_rejects_a_multiplied_scale():
    """Trap 3/6: the writer multiplies by 1/scale, not by the scale."""

    k, slots, blocks = sample(64, seed=2)
    assert not torch.equal(oracle_plane(k, slots, blocks), kernel_plane(k, slots, blocks, reciprocal=False))
