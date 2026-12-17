# SPDX-License-Identifier: MIT AND Apache-2.0 AND BSD-3-Clause
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Modified by Advanced Micro Devices, Inc.
#
# The Megatron-Bridge reference below is copied, renamed and trimmed, from
# https://github.com/PeterYang12/Megatron-Bridge/blob/658c695c560b5cfcb6ccfedc35bf9d3f6f747ffe/src/megatron/bridge/models/conversion/quantization_utils.py
# which carries the following notice:
#
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# The Megatron-LM fork reference below is copied, renamed and trimmed, from
# https://github.com/PeterYang12/Megatron-LM/blob/5968896c17df62e9ee4b0abd30f83a2a17ef162c/megatron/core/fp8_fake_quant.py
# which carries the following notice:
#
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""DSV4 FP8 rollout format: weight quantization and attention fake quant (CPU).

The references below are copies of the code the rollout side runs and must not be edited
to make a test pass:

* Megatron-Bridge ``658c695`` ``quantization_utils.scale_from_amax`` /
  ``_quantize_fp8_2d_blocks`` (the FP8 weight export of verl's DSV4 recipe);
* verl's Megatron-LM fork ``5968896`` ``megatron/core/fp8_fake_quant.py``;
* the aiter ``b0c5c0289`` kernels ATOM ``88298b9`` quantizes with, transcribed to PyTorch
  with their bit tricks kept (the quantization step only, on a BF16 input).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).parents[4]


def _load(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pow2 = _load("_dsv4_blockwise2d_pow2", "atomrl/lumen/ops/quantize/blockwise2d_pow2.py")
fq = _load("_dsv4_fp8_fake_quant", "atomrl/lumen/ops/dsv4/fp8_fake_quant.py")


# --- Megatron-Bridge reference ------------------------------------------------


def _bridge_scale_from_amax(amax, max_quantized_value, scale_dtype, *, pow2=False):
    scale = torch.where(amax > 0, amax / max_quantized_value, torch.ones_like(amax))
    if pow2:
        scale = scale.clamp(min=2.0**-127, max=2.0**127)
        return torch.exp2(torch.ceil(torch.log2(scale)))
    return scale


def _bridge_quantize_fp8_2d_blocks(weight, source_scale, *, block_size=128, pow2=False):
    rows, cols = weight.shape
    scale_rows, scale_cols = source_scale.shape
    weight_f32 = weight.to(torch.float32)
    pad_rows = scale_rows * block_size - rows
    pad_cols = scale_cols * block_size - cols
    if pad_rows or pad_cols:
        weight_f32 = F.pad(weight_f32, (0, pad_cols, 0, pad_rows))
    blocks = weight_f32.view(scale_rows, block_size, scale_cols, block_size).transpose(
        1, 2
    )
    scale_f32 = _bridge_scale_from_amax(
        blocks.abs().amax(dim=(-1, -2)), 448.0, source_scale.dtype, pow2=pow2
    )
    q_blocks = (blocks / scale_f32[:, :, None, None]).to(torch.float8_e4m3fn)
    q_weight = q_blocks.transpose(1, 2).reshape(
        scale_rows * block_size, scale_cols * block_size
    )[:rows, :cols]
    return q_weight.contiguous(), scale_f32.to(dtype=source_scale.dtype)


# --- verl Megatron-LM fork reference ------------------------------------------


def _verl_straight_through(x, rounded):
    return x + (rounded.to(x.dtype) - x).detach()


# --- ATOM references (aiter b0c5c0289) ----------------------------------------

_INV_448 = torch.tensor(
    1.0 / 448.0, dtype=torch.float32
)  # fl(1/448), as `1.0f / 448.0f`


def _atom_round_up_e8m0(amax):
    """``fp_f32_to_e8m0_scale<RoundUp>`` / ``emit_mx_e8m0_scale(RoundUp)``: the biased
    exponent of amax * fl(1/448), plus one when its mantissa is non-zero."""
    bits = (amax.float() * _INV_448).view(torch.int32)
    exp = (bits >> 23) & 0xFF
    return torch.where((bits & 0x7FFFFF) != 0, exp + 1, exp).clamp(max=0xFF)


def _atom_round_up_scale(amax):
    return torch.exp2((_atom_round_up_e8m0(amax) - 127).float())


def _atom_cast(scaled, scale):
    """``cvt_pk_fp8_f32``: round to nearest even, then dequantize with ``scale``."""
    return scaled.to(torch.float8_e4m3fn).float() * scale


def _atom_groups(x, group):
    """``fused_qk_norm_rope_group_quant`` (KV and query NoPE, group 64) and
    ``inverse_rope_group_quant`` (``wo_a`` input, group 128): amax floored at 1e-10,
    round-up power-of-two scale, ``x * rcp(scale)``."""
    v = x.float().reshape(*x.shape[:-1], -1, group)
    scale = _atom_round_up_scale(v.abs().amax(-1, keepdim=True).clamp(min=1e-10))
    return _atom_cast(v * (1.0 / scale), scale).reshape(x.shape)


def _atom_indexer_query(x):
    """``dsv4_rotate_quant.cu`` FP8 query: ``scale = max(1e-10, amax) * fl(1/448)``,
    ``scaled_cast(x, 1.0f / scale)`` (multiply, clamp to +-448, cast)."""
    v = x.float()
    scale = v.abs().amax(-1, keepdim=True).clamp(min=1e-10) * _INV_448
    return _atom_cast((v * (1.0 / scale)).clamp(-448.0, 448.0), scale)


def _flush_small_negatives(scaled):
    return torch.where((scaled < 0) & (scaled > -(2.0**-8)), 0.0, scaled)


def _atom_indexer_key(x):
    """``fused_compress_attn.py`` ``fp8_per_row`` with ``use_ue8m0``: amax floored at 1e-4,
    ``(bits(amax * fl(1/448)) + 0x7FFFFF) & 0xFF800000``, ``rcp``, clamp, flush (-2^-8, 0).
    """
    v = x.float()
    raw = (v.abs().amax(-1, keepdim=True).clamp(min=1e-4) * _INV_448).view(torch.int32)
    scale = (
        (raw + 0x7FFFFF) & torch.tensor(0xFF800000 - 2**32, dtype=torch.int32)
    ).view(torch.float32)
    return _atom_cast(
        _flush_small_negatives((v * (1.0 / scale)).clamp(-448.0, 448.0)), scale
    )


def _atom_compressed_kv(x, rope_dim=64, group=64):
    """``fused_compress_attn_common.py`` ``group_fp8``, NoPE channels: amax with no floor,
    round-up e8m0 byte, ``inv_scale = (254 - e8m0) << 23``, flush (-2^-8, 0), cast."""
    nope = x.shape[-1] - rope_dim
    v = x[..., :nope].float().reshape(*x.shape[:-1], -1, group)
    e8m0 = _atom_round_up_e8m0(v.abs().amax(-1, keepdim=True))
    inv_scale = ((254 - e8m0) << 23).view(torch.float32)
    scale = torch.exp2((e8m0 - 127).float())
    return _atom_cast(_flush_small_negatives(v * inv_scale), scale).reshape(
        *x.shape[:-1], nope
    )


# --- helpers -------------------------------------------------------------------


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()])


def _assert_bitwise(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(_bits(a), _bits(b))


def _weight(rows, cols, seed, dtype=torch.bfloat16):
    """Tiles with magnitudes spread over many binades, plus a zero tile and an exact-pow2 tile."""
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(rows, cols, generator=gen)
    tile_exp = torch.randint(
        -30, 12, (-(-rows // 128), -(-cols // 128)), generator=gen
    ).float()
    w = (
        w
        * torch.exp2(tile_exp)
        .repeat_interleave(128, 0)[:rows]
        .repeat_interleave(128, 1)[:, :cols]
    )
    w[:128, :128] = 0
    if rows > 128:
        w[128:256, :128] = torch.rand(min(128, rows - 128), 128, generator=gen) - 0.5
        w[130, 3] = 448.0 * 2.0**-8
    return w.to(dtype)


def _dequant(q, scale, dtype):
    """``q * scale`` per 128x128 tile."""
    rows, cols = q.shape
    full = (
        scale.float()
        .repeat_interleave(128, 0)[:rows]
        .repeat_interleave(128, 1)[:, :cols]
    )
    return (q.float() * full).to(dtype)


# --- linear weights (6.1.1) ----------------------------------------------------


@pytest.mark.parametrize("shape", [(256, 384), (1024, 4096), (300, 200), (2048, 129)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_weight_quant_matches_bridge_export(shape, dtype):
    for seed in range(3):
        w = _weight(*shape, seed=seed, dtype=dtype)
        source_scale = torch.ones(
            (-(-shape[0] // 128), -(-shape[1] // 128)), dtype=torch.float32
        )
        q_ref, s_ref = _bridge_quantize_fp8_2d_blocks(w, source_scale, pow2=True)
        q, s = pow2.quant_fp8_blockwise2d_weight_pow2(w)
        _assert_bitwise(q, q_ref)
        _assert_bitwise(s, s_ref)


def test_weight_scale_is_exact_at_power_of_two_amax():
    # amax / 448 == 2^-8 exactly: multiplying by fl(1/448) instead would round up a binade.
    w = torch.zeros(128, 128)
    w[0, 0] = 448.0 * 2.0**-8
    w[1, 1] = -0.5
    q, s = pow2.quant_fp8_blockwise2d_weight_pow2(w)
    assert s.item() == 2.0**-8
    assert q.float()[0, 0].item() == 448.0


def test_weight_scale_edge_tiles():
    w = torch.zeros(256, 256)
    w[128:, :128] = 1e-38  # amax / 448 below 2^-127: clamped
    w[:128, 128:] = 3e38
    q, s = pow2.quant_fp8_blockwise2d_weight_pow2(w)
    assert s[0, 0].item() == 1.0  # all-zero tile
    assert torch.all(q[:128, :128].float() == 0)
    assert s[1, 0].item() == 2.0**-127
    assert s[0, 1].item() == 2.0**120
    assert torch.all(torch.log2(s).frac() == 0)


def test_requantizing_a_checkpoint_weight_is_bit_identical():
    """FP8 checkpoint -> BF16 master -> FP8 export reproduces the checkpoint."""
    gen = torch.Generator().manual_seed(7)
    rows, cols = 512, 768
    q_ckpt = (torch.rand(rows, cols, generator=gen) * 2 - 1) * 448
    q_ckpt[::128, ::128] = 448.0  # tight scales: every tile reaches the FP8 max
    q_ckpt = q_ckpt.to(torch.float8_e4m3fn)
    s_ckpt = torch.exp2(
        torch.randint(-20, 0, (rows // 128, cols // 128), generator=gen).float()
    )
    master = _dequant(q_ckpt, s_ckpt, torch.bfloat16)
    assert torch.equal(master.float(), _dequant(q_ckpt, s_ckpt, torch.float32))
    q, s = pow2.quant_fp8_blockwise2d_weight_pow2(master)
    _assert_bitwise(q, q_ckpt)
    _assert_bitwise(s, s_ckpt)


@pytest.fixture
def weight_quantizer(monkeypatch):
    """Load the real weight quantizer and cache without their GPU package imports."""
    monkeypatch.setitem(sys.modules, "atomrl.lumen.ops.quantize.blockwise2d_pow2", pow2)
    generation = _load("_generation", "atomrl/lumen/ops/gemm/weight_generation.py")
    monkeypatch.setitem(
        sys.modules, "atomrl.lumen.ops.gemm.weight_generation", generation
    )
    cache = _load("_cache", "atomrl/lumen/ops/quantize/blockwise2d_cache.py")
    monkeypatch.setitem(
        sys.modules, "atomrl.lumen.ops.quantize.blockwise2d_cache", cache
    )
    yield cache
    if cache._weights._hook is not None:
        cache._weights._hook.remove()


@pytest.mark.parametrize("shape", [(1024, 512), (8192, 4096 // 8), (300, 200)])
def test_wo_a_fake_quant_equals_dequantized_export(shape, weight_quantizer):
    w = _weight(*shape, seed=3)
    q, s = pow2.quant_fp8_blockwise2d_weight_pow2(w)
    exported = _dequant(q, s, torch.bfloat16)
    fake_quant = fq.fake_quant_weight_blockwise(w)
    # Equal as values: the straight-through sum turns -0 into +0.
    assert torch.equal(fake_quant, exported)


def test_wo_a_cache_reuses_values_but_rebuilds_the_gradient_path(
    weight_quantizer, monkeypatch
):
    cache = weight_quantizer
    w = torch.nn.Parameter(_weight(300, 200, seed=3))
    opt = torch.optim.SGD([w], lr=0.25)
    reference = fq.fake_quant_weight_blockwise(w)
    assert not hasattr(w, cache._weights.attr)

    quantize = Mock(wraps=pow2.quant_fp8_blockwise2d_weight_pow2)
    monkeypatch.setattr(pow2, "quant_fp8_blockwise2d_weight_pow2", quantize)
    cache.set_enabled(True)
    with torch.no_grad():
        first = fq.fake_quant_weight_blockwise(w)
    _assert_bitwise(first, reference)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out = fq.fake_quant_weight_blockwise(w)
        _assert_bitwise(out, first)
        out.sum().backward()
        assert torch.equal(w.grad, torch.ones_like(w))
    assert quantize.call_count == 1

    opt.step()
    assert not hasattr(w, cache._weights.attr)
    updated = fq.fake_quant_weight_blockwise(w)
    assert quantize.call_count == 2
    _, rounded = getattr(w, cache._weights.attr)
    assert rounded.dtype == torch.bfloat16 and not rounded.requires_grad
    assert not torch.equal(updated, first)
    cache.set_enabled(False)
    assert not hasattr(w, cache._weights.attr)
    _assert_bitwise(updated, fq.fake_quant_weight_blockwise(w))


def test_wo_a_cache_replaces_moved_storage_without_retracking(weight_quantizer):
    cache = weight_quantizer
    cache.set_enabled(True)
    w = torch.nn.Parameter(_weight(128, 256, seed=1))
    before = fq.fake_quant_weight_blockwise(w)
    w.data = w.data * 2
    after = fq.fake_quant_weight_blockwise(w)
    assert torch.equal(after, before * 2)
    cache._weights.bump()
    assert not hasattr(w, cache._weights.attr)


# --- attention fake quant (6.1.3) ----------------------------------------------


def test_fake_quant_values_are_on_the_fp8_grid():
    gen = torch.Generator().manual_seed(5)
    x = torch.randn(4, 128, generator=gen).bfloat16()
    out = fq.fake_quant_per_vector(x).float()
    scale = torch.exp2(
        torch.ceil(torch.log2(x.float().abs().amax(-1, keepdim=True) / 448.0))
    )
    q = out / scale
    assert torch.equal(q, q.to(torch.float8_e4m3fn).float())


# --- ATOM rollout --------------------------------------------------------------


def _groups_over_binades(shape, seed, group=64, lo=-12, hi=12):
    """BF16 values whose ``group``-wide blocks have magnitudes over many binades."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=gen)
    exp = torch.randint(
        lo, hi, (*shape[:-1], shape[-1] // group), generator=gen
    ).float()
    return (x * torch.exp2(exp).repeat_interleave(group, -1)).bfloat16()


def _spanning_block(n, amax):
    """``n`` values from ``amax`` down over 16 binades, signs alternating.

    With a power-of-two scale the rounding only depends on the scale once values go
    subnormal, so unlike a constant block this one shows which amax floor the scale used.
    """
    k = torch.arange(n, dtype=torch.float32)
    return amax * torch.exp2(-16 * k / n) * (1 - 2 * (k % 2))


def test_round_up_e8m0_is_the_ceil_power_of_two_for_every_bf16_amax():
    """ATOM's bit trick on amax * fl(1/448) equals 2^ceil(log2(amax / 448)) whenever amax is a
    positive BF16 value, which is all the training side has."""
    amax = torch.arange(1, 0x7F80, dtype=torch.int16).view(torch.bfloat16).float()
    _assert_bitwise(_atom_round_up_scale(amax), fq._scale_from_amax(amax))


@pytest.mark.parametrize("seed", range(3))
def test_atom_query_and_kv_nope_match_atom(seed):
    x = _groups_over_binades((5, 16, 512), seed, lo=-10)
    x[0, 0, :64] = 0
    x[1, 0, :64] = _spanning_block(64, 1e-6)  # amax between 1e-10 and 1e-4
    x[2, 0, 64:128] = _spanning_block(64, 1e-12)  # amax below 1e-10
    head = x[..., :448]
    out = fq.fake_quant_kv_latent(x, 64, 64)
    _assert_bitwise(
        out[..., :448], _verl_straight_through(head, _atom_groups(head, 64))
    )
    _assert_bitwise(out[..., 448:], x[..., 448:])
    for floor in (None, 1e-4):
        assert not torch.equal(
            out, fq.fake_quant_kv_latent(x, 64, 64, amax_floor=floor)
        )


@pytest.mark.parametrize("seed", range(3))
def test_atom_wo_a_input_matches_atom(seed):
    x = _groups_over_binades((3, 7, 1, 4096), seed, group=128, lo=-40)
    x[0, 0, 0, :128] = 0
    x[1, 0, 0, :128] = _spanning_block(128, 1e-12)  # amax below 1e-10
    _assert_bitwise(
        fq.fake_quant_groups(x, 128), _verl_straight_through(x, _atom_groups(x, 128))
    )


@pytest.mark.parametrize("seed", range(3))
def test_atom_indexer_query_matches_atom(seed):
    x = _groups_over_binades((9, 64, 128), seed, group=128, lo=-30)
    x[0, 0] = 0
    x[1, 0] = _spanning_block(128, 1e-12)  # amax below 1e-10
    out = fq.fake_quant_per_vector(x, pow2_scale=False)
    _assert_bitwise(out, _verl_straight_through(x, _atom_indexer_query(x)))
    assert not torch.equal(out, fq.fake_quant_per_vector(x))


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_indexer_query_rope_before_hadamard(dsv4, pg_collection, monkeypatch, fp8):
    """Exercise the training forward at the RoPE/quantization rounding boundary."""
    from .dsv4_attention_cpu import attention_config

    config = attention_config("sparse", 0.0)
    config.lumen_dsv4_linear_fp8 = fp8
    indexer = dsv4.attention.V4Indexer(config, pg_collection)
    module = sys.modules[type(indexer).__module__]
    rotate = Mock(wraps=module.rotate_activation)
    monkeypatch.setattr(module, "rotate_activation", rotate)
    monkeypatch.setattr(indexer.linear_wq_b, "forward", lambda x: (x, None))

    q = torch.zeros(8, 2, 2, 128, dtype=torch.bfloat16)
    q[..., 0] = 1
    q[:, :, 0, 64] = 255 / 256
    q[:, :, 1, 64:66] = torch.tensor([1.0, -0.5])
    q.requires_grad_()
    indexer(q.new_zeros(8, 2, config.hidden_size), q.flatten(2))
    actual = rotate.call_args.args[0]

    # The first pair has unit frequency. Only ATOM's FP8 query uses BF16
    # cos/sin caches and carries the FP32 rotation straight into E4M3.
    angle = torch.arange(8, dtype=torch.float32).view(-1, 1, 1)
    cos, sin = angle.cos(), angle.sin()
    if fp8:
        cos, sin = cos.bfloat16().float(), sin.bfloat16().float()
    x, y = q.detach()[..., 64:66].float().unbind(-1)
    ref = q.detach().float()
    ref[..., 64] = x * cos - y * sin
    ref[..., 65] = x * sin + y * cos
    if fp8:
        # At position 7 an intermediate BF16 write gives 320 instead of 352.
        assert _atom_indexer_query(ref.bfloat16())[7, 0, 0, 64] == 320 * _INV_448
        ref = _atom_indexer_query(ref)
        assert ref[7, 0, 0, 64] == 352 * _INV_448
    torch.testing.assert_close(actual, ref.bfloat16(), atol=0, rtol=0)

    # The quantizer's STE passes the gradient through the rotation.
    actual[..., [0, 64, 65]].sum().backward()
    grad = torch.zeros_like(q)
    grad[..., 0] = 1
    grad[..., 64] = cos + sin
    grad[..., 65] = cos - sin
    torch.testing.assert_close(q.grad, grad, atol=0, rtol=0)


def _with_flushed_negatives(x, group):
    """Make the second value of each row a value whose scaled form lands in (-2^-8, -2^-10),
    which rounds to a negative FP8 subnormal unless flushed."""
    blocks = x.float().unflatten(-1, (-1, group))
    scale = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(-1) / 448.0)))
    blocks[..., 0, 1] = -0.003 * scale[..., 0]
    return blocks.flatten(-2).to(x.dtype)


@pytest.mark.parametrize("seed", range(3))
def test_atom_indexer_key_matches_atom(seed):
    x = _with_flushed_negatives(
        _groups_over_binades((9, 1, 128), seed, group=128, lo=-8), 128
    )
    key_floor = fq.INDEXER_KEY_AMAX_FLOOR
    out = fq.fake_quant_per_vector(x, amax_floor=key_floor, flush_negative=True)
    assert torch.all(out[..., 1] == 0) and torch.all(
        fq.fake_quant_per_vector(x, amax_floor=key_floor)[..., 1] < 0
    )
    x[1, 0] = _spanning_block(128, 1e-6)  # amax between 1e-10 and 1e-4
    x[2, 0] = _spanning_block(128, 1e-12)  # amax below 1e-10
    out = fq.fake_quant_per_vector(x, amax_floor=key_floor, flush_negative=True)
    _assert_bitwise(out, _verl_straight_through(x, _atom_indexer_key(x)))
    assert not torch.equal(
        out, fq.fake_quant_per_vector(x, amax_floor=1e-10, flush_negative=True)
    )


@pytest.mark.parametrize("seed", range(3))
def test_atom_compressed_kv_matches_atom(seed):
    x = _with_flushed_negatives(_groups_over_binades((4, 33, 512), seed, lo=-8), 64)
    out = fq.fake_quant_kv_latent(x, 64, 64, amax_floor=None, flush_negative=True)
    assert torch.all(out[..., 1] == 0) and torch.all(
        fq.fake_quant_kv_latent(x, 64, 64, amax_floor=None)[..., 1] < 0
    )
    x[0, 0, :64] = 0
    x[1, 0, :64] = _spanning_block(64, 1e-6)  # amax between 1e-10 and 1e-4
    x[2, 0, 64:128] = _spanning_block(64, 1e-12)  # amax below 1e-10
    out = fq.fake_quant_kv_latent(x, 64, 64, amax_floor=None, flush_negative=True)
    _assert_bitwise(
        out[..., :448], _verl_straight_through(x[..., :448], _atom_compressed_kv(x))
    )
    _assert_bitwise(out[..., 448:], x[..., 448:])
    for floor in (1e-10, 1e-4):
        assert not torch.equal(
            out,
            fq.fake_quant_kv_latent(x, 64, 64, amax_floor=floor, flush_negative=True),
        )


def test_fake_quant_groups_rejects_misaligned_width():
    with pytest.raises(ValueError):
        fq.fake_quant_groups(torch.zeros(2, 100), 128)


@pytest.mark.parametrize(
    "fn",
    [
        lambda t: fq.fake_quant_kv_latent(t, 64, 64),
        lambda t: fq.fake_quant_kv_latent(
            t, 64, 64, amax_floor=None, flush_negative=True
        ),
        fq.fake_quant_per_vector,
        lambda t: fq.fake_quant_per_vector(t, pow2_scale=False),
        lambda t: fq.fake_quant_groups(t, 128),
    ],
)
def test_fake_quant_is_straight_through(fn):
    gen = torch.Generator().manual_seed(2)
    x = torch.randn(3, 512, generator=gen).bfloat16().requires_grad_(True)
    g = torch.randn(3, 512, generator=gen).bfloat16()
    fn(x).backward(g)
    _assert_bitwise(x.grad, g)


def test_fake_quant_weight_is_straight_through(weight_quantizer):
    w = _weight(256, 256, seed=1).requires_grad_(True)
    g = torch.randn(256, 256).bfloat16()
    fq.fake_quant_weight_blockwise(w).backward(g)
    _assert_bitwise(w.grad, g)


def test_kv_latent_rejects_misaligned_nope():
    with pytest.raises(ValueError):
        fq.fake_quant_kv_latent(torch.zeros(2, 100), 64, 64)
