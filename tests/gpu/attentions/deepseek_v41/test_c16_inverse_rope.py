# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""C16 attention integration with the paged cache, live CSR and ring updates."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

pytestmark = pytest.mark.arch("gfx1250")


@pytest.mark.parametrize("decode", [True, False])
@pytest.mark.parametrize("ratio", [0, 2])
@torch.inference_mode()
def test_h16_cache_and_graphs(monkeypatch, decode, ratio):
    from aiter.jit.utils.chip_info import get_gfx_runtime

    assert get_gfx_runtime() == "gfx1250"
    monkeypatch.setenv("AITER_DSV41_PROFILE", "tp4_c16")
    from aiter.ops import mla_sparse_prefill_v41_asm as native

    from atom.models.deepseek_v41.attention import Attention
    from atom.models.deepseek_v41.flash_tp4 import FlashTp4Attention
    from atom.utils import forward_context
    from atom.utils.region_graph import token_graph
    from tests.gpu.attentions.deepseek_v41.test_a8w4_attention import make_case

    monkeypatch.setenv("ATOM_DSV41_A8W4_ATTN", "auto")
    case = make_case(16, decode, ratio)
    cache, step = case.cache, case.step
    step.positions = step.positions.long()
    ring = cache.ring_view(0)
    saved = [t.clone() for t in ring]
    ctx = forward_context.ForwardContext(
        main_stream=torch.cuda.current_stream(),
        attn_metadata=SimpleNamespace(cache=cache, step=step, queries=None),
    )
    monkeypatch.setattr(forward_context, "_forward_context", ctx)

    class Layer(FlashTp4Attention):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.heads, self.head_dim, self.groups = 16, 512, 2
            self._a8w4_on = True
            self._fused_a8w4 = False
            self.fused_attn = False
            self.wo_a = SimpleNamespace(runs_bf16=False)
            self._flat_wo_b = False
            self.softmax_scale = 512**-0.5
            self.attn_sink, self.spec = case.sink, case.spec
            self.index_stream = self.compress_stream = None

        def _fork_compress(self, *args):
            return False

        def _fork_select(self, *args, **kwargs):
            pass

        def project_qkv(self, q, kv):
            return q, kv

        def qk_norm(self, q, kv):
            return q, None, kv

        def wq_b(self, q, **kwargs):
            return q.clone().flatten(-2)

        def _project_quantized_out(self, x_fp8, x_scale, leading_shape, dtype):
            return torch.cat([x.view(torch.uint8).flatten() for x in (x_fp8, x_scale)])

    layer = Layer()

    @token_graph
    class Segment:
        def __call__(self, q, kv):
            return layer(q, kv, cache, step, case.rope)

    segment = Segment()

    def reset():
        for dst, src in zip(ring, saved):
            dst.copy_(src)
        step.begin_forward()
        step.selected[0] = case.selected

    def run():
        return segment(case.query, case.kv)

    name = "asm_mla_sparse_prefill_v41_h16_fused_inv_rope_fwd"
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(stream),
        patch.object(
            native, name, new=Mock(spec=[], wraps=getattr(native, name))
        ) as calls,
    ):
        ctx.main_stream = stream
        reset()
        with patch.object(layer, "_attend_h16", lambda *a: None):
            expected = Attention.forward(
                layer, case.query, case.kv, cache, step, case.rope
            ).clone()
        expected_ring = [t.clone() for t in ring]
        assert not calls.called
        reset()
        assert torch.equal(run(), expected)
        assert calls.call_count == 1
        reset()
        ctx.in_hipgraph = True
        if decode:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = run()
            assert calls.call_count == 2
        else:
            ctx.tr_graph = "record"
            run()
            ctx.tr_graph = "replay"
        ctx.in_hipgraph = False
        for _ in range(3):
            reset()
            if decode:
                graph.replay()
            else:
                before = calls.call_count
                output = run()
                assert calls.call_count == before + 1
            assert torch.equal(output, expected)
            for dst, src in zip(ring, expected_ring):
                assert torch.equal(dst.view(torch.uint8), src.view(torch.uint8))
    torch.cuda.current_stream().wait_stream(stream)


@torch.inference_mode()
def test_mutating_csr_token_replay(monkeypatch):
    from aiter.jit.utils.chip_info import get_gfx_runtime

    assert get_gfx_runtime() == "gfx1250"
    monkeypatch.setenv("AITER_DSV41_PROFILE", "tp4_c16")
    from aiter import QuantType
    from aiter.ops import mla_sparse_prefill_v41_asm as native

    from atom.model_ops.blockscale import quantize_fp8
    from atom.model_ops.linear import RowParallelLinear
    from atom.models.deepseek_v41.attention import Attention
    from atom.models.deepseek_v41.flash_tp4 import FlashTp4Attention
    from atom.utils import forward_context
    from atom.utils.region_graph import token_graph
    from tests.gpu.attentions.deepseek_v41.test_a8w4_attention import make_case

    monkeypatch.setenv("ATOM_DSV41_A8W4_ATTN", "auto")
    case = make_case(16, False, 2)
    pool, window = case.cache.main_view(0), case.cache.ring_view(0)
    q8 = quantize_fp8(case.query)

    def snapshot(step):
        def csr(size, offset):
            lengths = (0, 1, 7, 3, 8, 2, 5, 4)
            ptr = [0]
            for row in range(4):
                ptr.append(ptr[-1] + lengths[(step + offset + row) % 8])
            ids = torch.arange(32, device="cuda", dtype=torch.int32)
            return (ids + 13 * step) % size, torch.tensor(
                ptr, device="cuda", dtype=torch.int32
            )

        return (
            *csr(pool[0].size(0), 0),
            *csr(window[0].size(0), 3),
            torch.arange(4, device="cuda") + 11 * step,
        )

    # Preallocate distinct reference buffers for every step. The graph always
    # consumes the same five addresses, independently of the eager reference.
    states = [snapshot(i) for i in range(9)]
    live = states[0]
    addresses = tuple(t.data_ptr() for t in live)
    cache = SimpleNamespace(
        packed=True,
        kv_fp8=False,
        main_view=lambda owner: pool,
        attention_indices=lambda spec, step, **kw: step.csr,
        rope_positions=lambda step: step.positions,
        query_fp8=lambda *args, **kw: q8,
        rope_quant_window=lambda *args, **kw: (window, None),
        write_window=lambda *args: None,
    )

    def metadata(buffers):
        return SimpleNamespace(
            decode=False, requests=(1,), positions=buffers[4], csr=buffers[:4]
        )

    ctx = forward_context.ForwardContext(
        main_stream=torch.cuda.current_stream(),
        attn_metadata=SimpleNamespace(cache=cache, step=metadata(live), queries=None),
    )
    monkeypatch.setattr(forward_context, "_forward_context", ctx)

    def weight(*shape):
        scales = torch.randint(
            118,
            123,
            (*shape[:-2], shape[-2] // 32, shape[-1] // 32),
            device="cuda",
            dtype=torch.uint8,
        )
        return SimpleNamespace(
            weight=torch.randn(shape, device="cuda").to(torch.float8_e4m3fn),
            weight_scale=scales.view(torch.float8_e8m0fnu),
        )

    class Layer(FlashTp4Attention):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.heads, self.head_dim, self.groups, self.o_rank = 16, 512, 2, 1024
            self.softmax_scale = 512**-0.5
            self.attn_sink, self.spec = case.sink, case.spec
            self.index_stream = self.compress_stream = None
            self._flat_wo_b = False
            self._fuse_woa_quant = True
            self._a8w4_on = True
            self._fused_a8w4 = False
            self.fused_attn = False
            self.wo_a = weight(2, 1024, 4096)
            self.wo_a.runs_bf16 = False
            self.wb = weight(5120, 2048)
            self.wb.runs_bf16 = False
            self.wb.quant_type = QuantType.per_1x32
            self.wb.weight.is_shuffled = True
            self.wb.native_a8_group_rows = 32
            self.wb.params_dtype = torch.float8_e4m3fn
            self.wb.bias = None
            self.wb.is_output_padded = False
            self.wb.tp_dim = self.wb.tp_size = 1
            self.wb.reduce_results = True

        def wo_b(self, y, x_scale=None):
            return RowParallelLinear.forward(self.wb, y, x_scale=x_scale)

        def _project_quantized_out(self, x_fp8, x_scale, leading_shape, dtype):
            wo_b = super()._project_quantized_out(x_fp8, x_scale, leading_shape, dtype)
            return x_fp8, x_scale, wo_b

        def _fork_compress(self, *args):
            return False

        def _fork_select(self, *args, **kwargs):
            pass

        def project_qkv(self, q, kv):
            return q, kv

        def qk_norm(self, q, kv):
            return q, None, kv

        def wq_b(self, q, **kwargs):
            return q.clone().flatten(-2)

    layer = Layer()

    @token_graph
    class Segment:
        recorded = 0

        def __call__(self, q, kv):
            self.recorded += 1
            return layer(q, kv, cache, ctx.attn_metadata.step, case.rope)

    segment = Segment()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    name = "asm_mla_sparse_prefill_v41_h16_fused_inv_rope_fwd"
    with (
        torch.cuda.stream(stream),
        patch.object(
            native, name, new=Mock(spec=[], wraps=getattr(native, name))
        ) as launches,
    ):
        ctx.main_stream = stream
        segment(case.query, case.kv)
        ctx.tr_graph, ctx.in_hipgraph = "record", True
        segment(case.query, case.kv)
        ctx.tr_graph, ctx.in_hipgraph = "replay", False
        previous = None
        for i, fresh in enumerate(states[1:], 1):
            for dst, src in zip(live, fresh, strict=True):
                assert not torch.equal(dst, src), i
            for dst, src in zip(live, fresh, strict=True):
                dst.copy_(src)
            ctx.attn_metadata.step = metadata(live)
            before = launches.call_count
            actual = segment(case.query, case.kv)
            # Only the eager region must re-enter Python on a token replay.
            assert segment.recorded == 2 and launches.call_count == before + 1
            args = launches.call_args.args
            assert tuple(args[j].data_ptr() for j in (4, 5, 8, 9, 13)) == addresses
            # This checks only graph replay vs. eager; both use fused H16.
            # test_h16_cache_and_graphs compares against the unfused reference.
            expected = Attention.forward(
                layer, case.query, case.kv, cache, metadata(fresh), case.rope
            )
            for label, got, ref in zip(
                ("x_fp8", "x_scale", "wo_b"), actual, expected, strict=True
            ):
                assert got.dtype == ref.dtype and got.shape == ref.shape
                assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8)), (
                    i,
                    label,
                )
            assert expected[2].isfinite().all() and expected[2].count_nonzero().item()
            if previous is not None:
                assert not torch.equal(previous, expected[2]), i
            previous = expected[2].clone()
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("decode", [True, False])
def test_h16_rejects_split_k(monkeypatch, decode):
    from aiter.jit.utils.chip_info import get_gfx_runtime

    assert get_gfx_runtime() == "gfx1250"
    monkeypatch.setenv("AITER_DSV41_PROFILE", "tp4_c16")
    from tests.gpu.attentions.deepseek_v41.test_a8w4_attention import (
        make_case,
        run_case,
    )

    with pytest.raises(ValueError, match="H16 asm supports S1 only"):
        run_case(make_case(16, decode, 2), 4)
