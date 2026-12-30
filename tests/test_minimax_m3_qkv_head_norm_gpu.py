# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3's QKV GEMM with the q / k / index norm and the inserts in its epilogue (gfx1250,
ATOM_MINIMAX_M3_QKV_HEAD_NORM) against the plain GEMM and the insert kernel: the same bytes of q, index q, the K / V
pool and the index pool, and of the attention behind them, of every row and of the rows a last layer computes. Needs an
aiter, or an extension, with that GEMM.
"""

from types import SimpleNamespace

import pytest
import test_minimax_m3_last_layer_ring_rows_gpu as ring_gpu
import test_minimax_m3_last_layer_rows_gpu as layer_gpu
import torch

from atom.extensions import load_extensions
from atom.model_ops import attention_mha as mha
from atom.model_ops import ext_kernels
from atom.model_ops.minimax_m3 import index_topk, last_rows, sparse_attn_nvfp4
from atom.models.minimax_m3.mono.gfx1250 import qkv_head_norm as front
from atom.models.minimax_m3.mono.gfx1250.qk_norm_insert import qk_norm_insert

load_extensions()  # ATOM_EXTENSIONS names the extension, if one provides the GEMM
gemm = ext_kernels.aiter("ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250")

pytestmark = pytest.mark.arch("gfx1250")

D, PAGE, EPS, K, ROT = 128, 128, 1e-6, 6144, 64
NQ, NKV, NIQ = 64, 4, 4  # one rank's heads at TP 1
N = (NQ + 2 * NKV + NIQ + 1) * D
PLAIN = "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t256x256x128_mw2_nw2_nb2_sk1_cm4_cn4_eab_sf"


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    """The switch, beside the kernels a MiniMax-M3.1 prefill server runs with."""
    asked_once = (
        sparse_attn_nvfp4._prefill_reuse_impl,
        index_topk._fly_block_topk,
        mha._fly_qk_norm_insert,
        mha.qkv_gemm_with_insert,
        front._aiter,
    )
    for name, value in layer_gpu.SERVED.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("ATOM_MINIMAX_M3_LAST_LAYER_RING_ROWS", "1")
    monkeypatch.setenv("ATOM_MINIMAX_M3_QKV_HEAD_NORM", "1")
    for choice in asked_once:
        choice.cache_clear()
    assert front.armed(), "this aiter has no QKV GEMM with the insert"
    yield
    for choice in asked_once:
        choice.cache_clear()


class Linear(SimpleNamespace):
    """A native MXFP8 QKV projection; ``ran`` counts its own launches, the plain GEMM's."""

    def __call__(self, codes, x_scale):
        self.ran += 1
        out = torch.empty(len(codes), N, dtype=torch.bfloat16, device="cuda")
        gemm.run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(
            codes, self.weight, x_scale, self.weight_scale, out, PLAIN
        )
        return out


@pytest.fixture(scope="module")
def layer():
    g = torch.Generator("cuda").manual_seed(7)

    def draw(low, high, *shape):
        return torch.randint(
            low, high, shape, device="cuda", generator=g, dtype=torch.uint8
        )

    def norm():
        return (torch.randn(D, device="cuda", generator=g) * 0.3).bfloat16()

    weight = (draw(0, 0x78, N, K) | (draw(0, 2, N, K) << 7)).view(torch.float8_e4m3fn)
    weight.is_shuffled = True
    freq = 5e6 ** (-torch.arange(0, ROT, 2, device="cuda", dtype=torch.float64) / ROT)
    angle = torch.arange(20000, device="cuda", dtype=torch.float64)[:, None] * freq
    return SimpleNamespace(
        draw=draw,
        linear=Linear(
            ran=0,
            weight=weight,
            weight_scale=draw(113, 117, N, K // 32).view(torch.float8_e8m0fnu),
            native_a8_group_rows=1,
            bias=None,
        ),
        norms=[norm() for _ in range(4)],
        cos_sin=torch.cat([angle.cos(), angle.sin()], 1).bfloat16(),
    )


def activation(layer, m, odd):
    codes = layer.draw(0, 0x78, m, K) | (layer.draw(0, 2, m, K) << 7)
    scales = layer.draw(119, 123, m, K // 32)
    if odd:
        codes[3::11] = 0  # all-zero heads
        for i, code in enumerate((0, 1, 60, 200, 230, 254, 255)):
            scales[i::23] = code  # subnormal, overflowing and NaN projections
    return codes.view(torch.float8_e4m3fn), scales.view(torch.float8_e8m0fnu)


def write(layer, codes, scales, positions, slots, iq_dtype, fused):
    m = codes.shape[0]
    pages = m // PAGE + 2
    main, plane, index = (pages, NKV, PAGE, 64), (pages, NKV, PAGE, 8), (pages, PAGE)
    pool = [
        torch.full(shape, 0xEE, dtype=torch.uint8, device="cuda")
        for shape in (main, main, plane, plane, (*index, 64), (*index, 8))
    ]
    q = torch.empty(m, NQ * D, dtype=torch.bfloat16, device="cuda")
    iq = torch.empty(m, NIQ * D, dtype=iq_dtype, device="cuda")
    if fused:
        launch = front.qkv_head_norm(
            codes,
            scales,
            layer.linear,
            layer.cos_sin,
            positions,
            num_heads=NQ,
            step=SimpleNamespace(),
            layer=0,
        )
        qkv, extra = launch.qkv, {"gemm": launch}
    else:
        qkv, extra = layer.linear(codes, scales), {}
    assert qk_norm_insert(
        qkv,
        *layer.norms,
        layer.cos_sin,
        positions,
        slots,
        slots.roll(3),
        *pool,
        q,
        iq,
        EPS,
        num_heads=NQ,
        num_kv_heads=NKV,
        num_index_heads=NIQ,
        **extra,
    )
    return [q, iq, *pool]


@pytest.mark.parametrize("iq_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("odd", [False, True])
@pytest.mark.parametrize("m", [2048, 2500, 4096, 16384])
def test_the_bytes_of_two_launches(layer, m, odd, iq_dtype):
    codes, scales = activation(layer, m, odd)
    positions = torch.randint(0, 20000, (m,), device="cuda")
    slots = torch.randperm(m, device="cuda")
    slots[5::13] = -1  # pad rows
    want, got = (
        write(layer, codes, scales, positions, slots, iq_dtype, fused)
        for fused in (False, True)
    )
    for a, b in zip(want, got, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_short_steps_keep_two_launches(layer):
    codes, scales = activation(layer, 1024, False)
    positions = torch.arange(1024, device="cuda")
    step = SimpleNamespace()
    args = codes, scales, layer.linear, layer.cos_sin, positions
    assert front.qkv_head_norm(*args, num_heads=NQ, step=step, layer=0) is None


def test_layers_of_a_step_share_the_rope_rows(layer):
    positions = torch.arange(3000, device="cuda")
    step = SimpleNamespace()

    def rows(at):
        return front._step_rope_rows(step, at, layer.cos_sin, positions)

    first = rows(3)
    assert torch.equal(first[:3000], layer.cos_sin[positions])
    assert rows(4) is first
    assert rows(9) is first
    positions += 5
    again = rows(3)  # another pass over the layers, with the same metadata
    assert again is not first
    assert torch.equal(again[:3000], layer.cos_sin[positions])
    assert rows(4) is again


@pytest.mark.parametrize("attended", ["every row", "logit rows", "ring rows"])
@torch.inference_mode()
def test_the_attention_behind_it(monkeypatch, layer, attended):
    """A prefill through the layer's own ops, its projection handed over: the caches of every row, the blocks chosen
    and o_proj's input are those behind two launches, also where a last layer attends only the rows somebody reads.
    """
    requests, max_len = ring_gpu.REQUESTS, 1 << 16
    batch, rows = len(requests), sum(new for _, new in requests)
    *rigs, table, _ = layer_gpu.rigs(monkeypatch, requests, batch, max_len)
    codes, scales = activation(layer, rows, False)
    sized = layer_gpu.split(
        torch.empty(rows, N, dtype=torch.bfloat16, device="cuda")
    )  # q, k and v only say how many rows there are
    results = []
    for rig, launches in zip(rigs, (1, 2), strict=True):
        if launches == 2:
            monkeypatch.setattr(mha, "qkv_gemm_with_insert", lambda: None)
        rig.impl.fused_qkv_linear = (layer.linear,)
        ctx, positions = layer_gpu.make_step(
            monkeypatch, rig.cache, requests, table, batch
        )
        before = layer.linear.ran
        if attended == "every row":
            out = (
                torch.empty(rows, NQ * D, dtype=torch.float8_e4m3fn, device="cuda"),
                torch.empty(rows, NQ * 4, dtype=torch.float8_e8m0fnu, device="cuda"),
            )
            rig.impl.forward_impl(
                *sized,
                position=positions,
                q_scale=scales,
                qkv=codes,
                quantized_output=out[0],
                output_scale=out[1],
            )
        else:
            if attended == "logit rows":
                kept = last_rows.logit_rows(ctx, max_len, NKV)
            else:
                ctx.attn_metadata.read_rows = ring_gpu.read_rows(requests, 0)
                kept = last_rows.read_rows(ctx, NKV)
            out = rig.impl.forward_rows(
                *sized, positions, codes, scales, kept, mxfp8_out=True
            )
            out = [t[: kept.count] for t in out]  # behind them pads
        assert layer.linear.ran - before == launches - 1
        blocks, _ = rig.selected.pop()
        real = blocks.shape[1] if attended == "every row" else kept.count
        results.append((*out, blocks[:, :real], *rig.pools))
    for one, two in zip(*results, strict=True):
        assert torch.equal(
            one.contiguous().view(torch.uint8), two.contiguous().view(torch.uint8)
        )
