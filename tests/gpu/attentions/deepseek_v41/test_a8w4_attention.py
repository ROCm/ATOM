# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Direct A8W4 attention through ATOM's quantized producers and CSR builder."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_ops.attentions.deepseek_v41.a8w4_attention import (
    supports_a8w4_attention,
    supports_fused_a8w4_attention,
)
from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
from atom.model_ops.attentions.deepseek_v41.fp8_attention import (
    dequantize_rows,
    sparse_attn_v41_paged_2src,
)
from atom.model_ops.attentions.deepseek_v41.metadata import BatchStep, RequestSpan
from atom.model_ops.attentions.pool_layout.v41_pool_geometry import (
    MAIN_FP4,
    V41PoolGeometry,
)
from atom.model_ops.blockscale import quantize_fp4, quantize_fp8
from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding

# Every method the fused A8W4 path reaches, for the stand-in owners that run it.
FUSED_ATTENTION_METHODS = (
    "_a8w4_fusions",
    "_attend_fused_a8w4",
    "_fused_output_buffers",
    "_fused_window",
    "_prepare_fused_attention",
    "_prepare_fused_attention_body",
    "_prepare_fused_attention_live",
)


def mxfp8(planes):
    data, scale = planes
    values = data.view(torch.float8_e4m3fn).float()
    return values * torch.exp2(scale.view(torch.uint8).float() - 127).repeat_interleave(
        32, -1
    )


def nvfp4(planes):
    data, scale = planes
    codes = torch.stack((data & 15, data >> 4), -1).flatten(-2).long()
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=data.device)
    values = levels[codes & 7] * torch.where(codes & 8 != 0, -1.0, 1.0)
    return values * scale.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)


def make_qk_norm(q_dim):
    from atom.model_ops.layernorm import DualRMSNormMXFP8, RMSNorm
    from atom.models.deepseek_v41.layers import native_quant_config

    q_norm = RMSNorm(
        q_dim, 1e-6, fused_quant=True, quant_config=native_quant_config()
    ).cuda()
    kv_norm = RMSNorm(512, 1e-6).cuda()
    with torch.no_grad():
        q_norm.weight.uniform_(0.5, 1.5)
        kv_norm.weight.uniform_(0.5, 1.5)
    return DualRMSNormMXFP8(q_norm, kv_norm, "layers.0.qk_norm")


def make_case(
    heads, decode, ratio=2, *, cache_dtype="fp4", legacy_only=True, tokens_per_request=2
):
    rows = 2 * tokens_per_request
    query = torch.empty(1, rows, heads, 512, device="cuda", dtype=torch.bfloat16)
    if legacy_only and cache_dtype == "fp4":
        assert supports_a8w4_attention(query, 512**-0.5), "no AITER A8W4 backend"
    torch.manual_seed(7407 + heads + ratio)
    geo = V41PoolGeometry(
        1,
        ((0, 2),),
        32,
        8,
        512,
        128,
        kv_dtype=cache_dtype,
        speculative_tokens=max(3, tokens_per_request - 1),
        layer_ratios=(0, 2),
        index_topk=4,
    )
    cache = PagedAttentionCache(geo, 7, 4, "cuda", max_tokens=max(4, rows))
    data, scale = cache.main_view(0)
    raw = torch.randn(data.shape[0], 512, device="cuda", dtype=torch.bfloat16)
    packed, scales = (
        quantize_fp4(raw, **MAIN_FP4) if cache_dtype == "fp4" else quantize_fp8(raw)
    )
    data.copy_(packed.view(torch.uint8))
    scale.copy_(scales.view(torch.uint8))
    data, scale = cache.ring_view(0)
    raw = torch.randn(data.shape, device="cuda", dtype=torch.bfloat16)
    values, scales = quantize_fp8(raw)
    data.copy_(values.view(torch.uint8))
    scale.copy_(scales.view(torch.uint8))
    tensor = lambda values: torch.tensor(values, dtype=torch.int32, device="cuda")
    step = BatchStep(
        (
            RequestSpan(0, 10, 0, tokens_per_request, 2),
            RequestSpan(1, 31, tokens_per_request, tokens_per_request, 0),
        ),
        tensor(
            [*range(10, 10 + tokens_per_request), *range(31, 31 + tokens_per_request)]
        ),
        tensor([0, tokens_per_request, rows]),
        tensor([2, 0]),
        tensor([0] * tokens_per_request + [1] * tokens_per_request),
        tensor([[2, 1, 0], [4, 3, 5]]),
        scheduled_tokens=rows,
        max_q_len=tokens_per_request,
        is_prefill=not decode,
        tentative=decode and tokens_per_request > 1,
        swa_replay_start=tensor([0, 0]),
        swa_cached_until=tensor([0, 0]),
    )
    cache._reserve_prefill_window(step)
    spec = SimpleNamespace(
        layer_id=0,
        kv_owner=0 if ratio else None,
        ratio=ratio,
        topk_owner=0,
        index_group_start=0,
        index_group_size=1,
    )
    return SimpleNamespace(
        cache=cache,
        step=step,
        spec=spec,
        query=torch.randn_like(query),
        kv=torch.randn(1, rows, 512, device="cuda", dtype=torch.bfloat16),
        selected=tensor([[0, 1, 2, 3]] * rows),
        rope=RotaryEmbedding(64, 128, base=10000).cuda(),
        sink=torch.linspace(-1, 1, heads, device="cuda"),
    )


def run_case(case, splits=None):
    cache, step = case.cache, case.step
    step.begin_forward()
    step.selected[0] = case.selected
    q8 = cache.query_fp8(case.query, a8w4=True)
    source, pending = cache.rope_quant_window(
        0, case.query, case.kv, case.rope, step, q8, a8w4=True
    )
    pi, pp, wi, wp = cache.attention_indices(case.spec, step, a8w4=True)
    if step.decode:
        cache.write_window(0, pending, step)
        source = cache.ring_view(0)
    query = tuple(value.flatten(0, 1) for value in q8)
    main = cache.main_view(case.spec.kv_owner)
    result = torch.empty_like(case.query.flatten(0, 1))
    sparse_attn_v41_paged_2src(
        query,
        main,
        pi,
        pp,
        source,
        wi,
        wp,
        case.sink,
        512**-0.5,
        out=result,
        num_kv_splits=splits,
        pool_scale_dtype=torch.float8_e4m3fn,
    )
    if not step.decode:
        cache.write_window(0, pending, step)
    return result, (query, main, source, (pi, pp, wi, wp))


def reference(case, inputs):
    # This oracle checks attention arithmetic over the supplied CSR rows.
    # Independent causal row membership is checked by test_contiguous_cache.py::
    # test_csr_resolves_to_causal_main_and_window_rows.
    query, main, source, (pi, pp, wi, wp) = inputs
    q, csa, swa = (
        mxfp8(query),
        nvfp4(main) if case.cache.packed else mxfp8(main),
        mxfp8(source),
    )
    pp, wp = pp.tolist(), wp.tolist()
    out = torch.zeros_like(q)
    for row in range(q.shape[0]):
        keys = torch.cat(
            (
                csa[pi[pp[row] : pp[row + 1]].long()],
                swa[wi[wp[row] : wp[row + 1]].long()],
            )
        )
        if keys.shape[0]:
            logits = q[row] @ keys.T * (512**-0.5)
            weights = torch.cat((logits, case.sink[:, None]), -1).softmax(-1)[:, :-1]
            out[row] = weights @ keys
    return out.to(torch.bfloat16)


@pytest.mark.parametrize("heads", [2, 16, 32, 64])
@pytest.mark.parametrize(
    "decode,ratio,splits",
    [
        (False, 2, None),
        (True, 2, None),
        (False, 2, 1),
        (True, 2, 4),
        (False, 0, 4),
        (True, 0, 1),
    ],
)
@pytest.mark.arch("gfx950")  # AITER's A8W4 backend
def test_a8w4_matches_dequantized_attention(heads, decode, ratio, splits):
    case = make_case(heads, decode, ratio)
    output, inputs = run_case(case, splits)
    expected = reference(case, inputs)
    torch.testing.assert_close(output, expected, rtol=0.03, atol=0.02)


@torch.inference_mode()
@pytest.mark.parametrize(
    "decode,tokens_per_request",
    [(False, 2), (True, 1), (True, 6)],
    ids=["prefill", "decode", "verify"],
)
@pytest.mark.parametrize("norm_rope", [False, True], ids=["split-kv", "fused-kv"])
@pytest.mark.arch("gfx1250")
def test_fused_a8w4_attention_matches_dequantized_attention(
    single_rank, decode, tokens_per_request, norm_rope
):
    from atom.models.deepseek_v41.attention import Attention

    case = make_case(
        64, decode, legacy_only=False, tokens_per_request=tokens_per_request
    )
    shape = (case.query.shape[:-2].numel(), 64, 512)
    assert supports_fused_a8w4_attention(
        case.query.device, shape, 512**-0.5, case.rope
    ), "no AITER fused A8W4 backend"
    oracle = make_case(
        64, decode, legacy_only=False, tokens_per_request=tokens_per_request
    )
    q_lora = torch.randn(
        *case.query.shape[:-2], 1280, dtype=torch.bfloat16, device=case.query.device
    )
    qk_norm = make_qk_norm(q_lora.shape[-1])

    owner = SimpleNamespace(
        spec=case.spec,
        attn_sink=case.sink,
        softmax_scale=512**-0.5,
        heads=64,
        groups=8,
        head_dim=512,
        wo_a=SimpleNamespace(runs_bf16=False),
        index_stream=None,
        compress_stream=None,
        _fork_compress=lambda *args: False,
        project_qkv=lambda q, kv: (q_lora, kv),
        _use_fused_attention=lambda *args: False,
        _fused_a8w4=True,
        _norm_rope_a8w4=norm_rope,
        qk_norm=qk_norm,
        _fork_select=lambda *args, **kwargs: None,
        wq_b=lambda *args, **kwargs: case.query.flatten(-2),
        _project_quantized_out=lambda values, scales, *_: dequantize_rows(
            values, scales
        )
        .flatten(1)
        .unflatten(-1, (64, 512)),
    )
    for name in ("_attend", *FUSED_ATTENTION_METHODS):
        setattr(owner, name, getattr(Attention, name).__get__(owner))
    assert owner._a8w4_fusions(q_lora, case.cache, case.rope, None) == (True, norm_rope)

    def forward():
        case.step.begin_forward()
        case.step.selected[0] = case.selected
        return Attention.forward(
            owner, q_lora, case.kv, case.cache, case.step, case.rope
        )

    def check(actual):
        cache, step = oracle.cache, oracle.step
        step.begin_forward()
        step.selected[0] = oracle.selected
        q8 = cache.query_fp8(case.query, a8w4=True)
        cache.rotate_query(case.query.clone(), oracle.rope, step.positions, q8)
        _, _, kv_normed = qk_norm(q_lora, case.kv)
        source, _ = cache.rope_quant_window(
            0, None, kv_normed, oracle.rope, step, a8w4=True
        )
        if decode:
            source = cache.ring_view(0)
        expected = reference(
            oracle,
            (
                tuple(part.flatten(0, 1) for part in q8),
                cache.main_view(oracle.spec.kv_owner),
                source,
                cache.attention_indices(oracle.spec, step, a8w4=True),
            ),
        )
        oracle.rope(expected.unsqueeze(0), step.positions, inverse=True)
        torch.testing.assert_close(actual, expected.float(), rtol=0.13, atol=0.0625)

    raw_query = case.query.clone()
    check(forward())
    torch.testing.assert_close(case.query, raw_query, rtol=0, atol=0)
    if decode:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = forward()
        case.query.normal_()
        case.kv.normal_()
        graph.replay()
        check(output)
        if tokens_per_request > 1:
            earlier = output[::tokens_per_request].clone()
            case.kv[:, 1::tokens_per_request].neg_()
            graph.replay()
            check(output)
            torch.testing.assert_close(
                output[::tokens_per_request], earlier, rtol=0, atol=0
            )


@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("cache_dtype", ["fp4", "fp8"])
@torch.inference_mode()
@pytest.mark.arch("gfx950")
def test_gfx950_preserves_requested_cache_and_attention(
    heads, decode, cache_dtype, monkeypatch
):
    from atom.config import Config
    from atom.models.deepseek_v41 import attention as model_attention
    from atom.models.deepseek_v41.attention import Attention
    from atom.utils import forward_context

    monkeypatch.setenv("ATOM_DSV41_A8W4_ATTN", "auto")
    cfg = SimpleNamespace(
        kv_cache_dtype=cache_dtype,
        hf_config=SimpleNamespace(
            model_type="deepseek_v41_text", num_attention_heads=heads
        ),
        tensor_parallel_size=4,
        enable_dp_attention=True,
    )
    Config._check_kv_cache_dtype(cfg)
    assert cfg.kv_cache_dtype == cache_dtype
    case = make_case(heads, decode, cache_dtype=cfg.kv_cache_dtype)
    cache, step = case.cache, case.step
    packed = cache_dtype == "fp4"
    assert cache.packed == packed
    assert cache.kv_fp8 == (not packed)
    owner = SimpleNamespace(
        spec=case.spec,
        attn_sink=case.sink,
        softmax_scale=512**-0.5,
        _a8w4_on=True,
    )
    owner._use_a8w4_attention = lambda query, cache: Attention._use_a8w4_attention(
        owner, query, cache
    )
    monkeypatch.setattr(
        forward_context,
        "_forward_context",
        SimpleNamespace(
            in_hipgraph=False,
            main_stream=torch.cuda.current_stream(),
            attn_metadata=SimpleNamespace(cache=cache, step=step, queries=None),
        ),
    )
    calls = []
    name = "sparse_attn_v41_paged_2src"
    attention = getattr(model_attention, name)

    def attend(*args, **kwargs):
        assert kwargs.get("pool_scale_dtype", torch.float8_e8m0fnu) == (
            torch.float8_e4m3fn if packed else torch.float8_e8m0fnu
        )
        calls.append(True)
        return attention(*args, **kwargs)

    monkeypatch.setattr(model_attention, name, attend)
    for name in ("packed_prefill", "packed_decode"):
        monkeypatch.setattr(
            model_attention,
            name,
            lambda *a, **kw: pytest.fail("attention does not match requested KV dtype"),
        )

    def run():
        step.begin_forward()
        step.selected[0] = case.selected
        prepared = Attention._attention_inputs(
            owner,
            case.query,
            case.kv,
            cache,
            step,
            case.rope,
            None,
            a8w4=owner._use_a8w4_attention(case.query, cache),
        )
        assert prepared[0] is packed
        assert prepared[1] is not None
        output = Attention._attend(owner, case.query, cache, step, None, prepared)
        source = cache.ring_view(0) if decode else prepared[2]
        inputs = (
            tuple(part.flatten(0, 1) for part in prepared[1]),
            cache.main_view(0),
            source,
            cache.attention_indices(case.spec, step, a8w4=packed),
        )
        return output, inputs

    output, inputs = run()
    torch.testing.assert_close(output, reference(case, inputs), rtol=0.03, atol=0.02)
    assert calls
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, inputs = run()
    for active in (2, 1, 2):
        case.query.normal_()
        case.kv.normal_()
        case.step.batch_ids.copy_(
            torch.tensor([0, 0, 1, 1] if active == 2 else [0, 0, -1, -1], device="cuda")
        )
        case.step.cu_seqlens_q[-1] = active * 2
        case.step.slots[-1] = 0 if active == 2 else -1
        graph.replay()
        torch.testing.assert_close(
            output, reference(case, inputs), rtol=0.03, atol=0.02
        )


@pytest.mark.parametrize(
    "cache_dtype,backend,norm_a8w4,fused",
    [
        pytest.param("bf16", "bf16", False, False, marks=pytest.mark.arch("gfx950")),
        pytest.param("fp4", "bf16", False, False, marks=pytest.mark.arch("gfx950")),
        # `fused`: the quantized rows also replay the fused window producer.
        *(
            pytest.param(dtype, backend, norm, fused, id=f"{name}-{tag}", marks=arch)
            for dtype, backend, norm, name, arch in (
                ("fp8", "fp8", False, "fp8", pytest.mark.arch("gfx950")),
                ("fp4", "opus", False, "opus", pytest.mark.arch("gfx950")),
                ("fp4", "asm", False, "gfx1250-split-kv", pytest.mark.arch("gfx1250")),
                ("fp4", "asm", True, "gfx1250-fused-kv", pytest.mark.arch("gfx1250")),
            )
            for fused, tag in ((False, "deferred"), (True, "fused"))
        ),
    ],
)
@pytest.mark.parametrize("capture_empty", [False, True])
@torch.inference_mode()
@pytest.mark.parametrize("side_stream", [False, True])
@pytest.mark.parametrize("mla_capture", [False, True], ids=["mla-eager", "mla-graph"])
def test_native_token_graph_replays_different_request_counts(
    cache_dtype,
    backend,
    norm_a8w4,
    capture_empty,
    side_stream,
    fused,
    mla_capture,
    monkeypatch,
    single_rank,
):
    """`mla_capture` records the MLA too, as a TP recording does: it reads the
    graph's fixed CSR lists, over request metadata padded to one layout, and
    must match the eager MLA of the same step."""
    from types import MethodType

    from atom.models.deepseek_v41.attention import Attention, _live_step
    from atom.utils import forward_context
    from atom.utils.region_graph import TokenGraph, eager_region

    fused_a8w4 = backend == "asm"
    a8w4 = backend in ("opus", "asm")
    if mla_capture and (capture_empty or not (fused and backend in ("fp8", "opus"))):
        pytest.skip("the MLA is captured only with the fused window producer")
    torch.manual_seed(2989)
    width, ring = 256, 128
    heads = 64 if fused_a8w4 else 16
    rope = RotaryEmbedding(64, 512, base=10000).cuda()
    if fused_a8w4:
        assert supports_fused_a8w4_attention(
            rope.cos_cache.device, (width, heads, 512), 512**-0.5, rope
        ), "no AITER fused A8W4 backend"
    geo = V41PoolGeometry(
        1,
        ((0, 2),),
        256,
        ring,
        512,
        128,
        kv_dtype=cache_dtype,
        layer_ratios=(0,),
        index_topk=4,
    )
    cache = PagedAttentionCache(geo, 4, 3, "cuda", max_tokens=width)
    if cache_dtype == "bf16":
        cache.pool.normal_()
        history = (cache.pool.clone(),)
    else:
        data, scales = cache.ring_view(0)
        values, steps = quantize_fp8(
            torch.randn(data.shape, device="cuda", dtype=torch.bfloat16)
        )
        data.copy_(values.view(torch.uint8))
        scales.copy_(steps.view(torch.uint8))
        history = tuple(p.clone() for p in cache.ring_view(0))
    positions = torch.empty(width, dtype=torch.int32, device="cuda")
    batch_ids = torch.empty_like(positions)
    cu = torch.empty(3, dtype=torch.int32, device="cuda")
    slots = torch.empty(2, dtype=torch.int32, device="cuda")
    tables = torch.zeros(2, 4, dtype=torch.int32, device="cuda")
    floor = torch.zeros(2, dtype=torch.int32, device="cuda")
    ctx = SimpleNamespace(in_hipgraph=False, main_stream=torch.cuda.current_stream())
    monkeypatch.setattr(forward_context, "_forward_context", ctx)

    def ring_planes():
        return (cache.pool,) if cache_dtype == "bf16" else cache.ring_view(0)

    # `fused`: replays run the fused window producer; the eager forward each is
    # checked against stays deferred, and both commit the same ring bytes.
    def prepare(requests, fuse=fused):
        length = width // requests
        positions.copy_(
            torch.arange(ring, ring + length, device="cuda").repeat(requests)
        )
        batch_ids.copy_(torch.arange(requests, device="cuda").repeat_interleave(length))
        cu.copy_(torch.tensor([0, length, width], device="cuda"))
        slots.copy_(torch.tensor([2, 0 if requests == 2 else -1], device="cuda"))
        # A captured MLA fixes the staging layout: the builder pads every step
        # of a bucket to the same request rows.
        rows = 2 if mla_capture else requests
        step = BatchStep(
            tuple(
                RequestSpan(b, ring, b * length, length, 2 if b == 0 else 0)
                for b in range(requests)
            ),
            positions,
            cu[: rows + 1],
            slots[:rows],
            batch_ids,
            tables[:rows],
            scheduled_tokens=width,
            max_q_len=length,
            is_prefill=True,
            swa_replay_start=floor[:rows],
            swa_cached_until=floor[:rows],
            prefill_window_fusion=fuse,
        )
        step.prefill_mla_graph = mla_capture
        cache._reserve_prefill_window(step)
        step.begin_forward()
        ctx.attn_metadata = SimpleNamespace(cache=cache, step=step, queries=None)
        for dst, saved in zip(ring_planes(), history):
            dst.copy_(saved)
        return step

    def project_mxfp8_q(q, *, x_scale):
        head = dequantize_rows(q[..., :512], x_scale[..., :16]).to(torch.bfloat16)
        return head.repeat(1, 1, heads)

    owner = SimpleNamespace(
        heads=heads,
        groups=heads // 8,
        head_dim=512,
        wo_a=SimpleNamespace(runs_bf16=False),
        spec=SimpleNamespace(
            layer_id=0,
            kv_owner=None,
            ratio=0,
            topk_owner=0,
            index_group_start=0,
            index_group_size=1,
        ),
        attn_sink=torch.zeros(heads, device="cuda"),
        softmax_scale=512**-0.5,
        index_stream=None,
        compress_stream=None,
        _use_fused_attention=lambda *a: False,
        _a8w4_fusions=lambda *a: (False, False),
        _a8w4_on=a8w4,
        _fused_a8w4=fused_a8w4,
        _norm_rope_a8w4=norm_a8w4,
        _fork_compress=lambda *a, **k: False,
        project_qkv=lambda q, kv: (q, kv),
        qk_norm=make_qk_norm(1280) if fused_a8w4 else lambda q, kv: (q, None, kv),
        _fork_select=lambda *a, **k: None,
        wq_b=project_mxfp8_q if fused_a8w4 else lambda q, **kw: q.clone().flatten(-2),
        _project_out=lambda output, *args: output.clone(),
        _project_quantized_out=lambda values, scales, *_: dequantize_rows(
            values, scales
        ),
        _zero_mxfp8=Attention._zero_mxfp8,
    )
    if side_stream:
        owner.index_stream = torch.cuda.Stream()
        marker = torch.zeros(1, device="cuda")

        @eager_region(stream=lambda self: self.index_stream, live=_live_step)
        def select(self, hidden, qr, qr_scale, cache, step, rope, *, compressed):
            marker.add_(1)

        owner._fork_select = MethodType(select, owner)
    owner._use_a8w4_attention = MethodType(Attention._use_a8w4_attention, owner)
    for name in (
        "_prepare_attention",
        "_prepare_attention_live",
        "_attention_inputs",
        "_attend",
    ):
        setattr(owner, name, MethodType(getattr(Attention, name), owner))

    if fused_a8w4:
        for name in FUSED_ATTENTION_METHODS:
            setattr(owner, name, MethodType(getattr(Attention, name), owner))
    if mla_capture:
        # What a TP recording binds: the preparation captured in the graph, and
        # the MLA reading its graph-owned Q and fixed CSR lists.
        for name in ("_prefill_indices_live", "_stage_attention_inputs"):
            setattr(owner, name, MethodType(getattr(Attention, name), owner))
        owner._prepare_attention = owner._prepare_bounded_attention = MethodType(
            Attention._prepare_bounded_attention, owner
        )
        owner._attend = owner._attend_captured = MethodType(
            Attention._attend_captured, owner
        )

    preparation_calls = []
    prepare_name = "norm_rope_quant_window" if norm_a8w4 else "rope_quant_window"
    prepare_window = getattr(cache, prepare_name)

    def track_preparation(*args, **kwargs):
        preparation_calls.append(torch.cuda.is_current_stream_capturing())
        result = prepare_window(*args, **kwargs)
        if cache_dtype == "fp8" or (cache_dtype == "fp4" and a8w4):
            source = result[2 if norm_a8w4 else 0]
            reserved = ctx.attn_metadata.step.prefill_window_staging
            assert source[0].untyped_storage().data_ptr() == reserved.data_ptr()
            assert source[1].untyped_storage().data_ptr() == reserved.data_ptr()
        return result

    monkeypatch.setattr(cache, prepare_name, track_preparation)

    def forward(q, kv):
        return Attention.forward(owner, q, kv, cache, ctx.attn_metadata.step, rope)

    query_shape = (1, width, 1280) if fused_a8w4 else (1, width, heads, 512)
    query = torch.randn(query_shape, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(1, width, 512, device="cuda", dtype=torch.bfloat16)
    if fused_a8w4:
        assert owner._a8w4_fusions(query, cache, rope, None) == (True, norm_a8w4)
    for requests in (2, 1):
        prepare(requests)
        forward(query, kv)
    prepare(2)
    if capture_empty:
        ctx.attn_metadata.step.requests = ()
    preparation_calls.clear()
    graph = TokenGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            ctx.main_stream = stream
            ctx.in_hipgraph = True
            graph.record(forward, (query, kv))
            ctx.in_hipgraph = False
        torch.cuda.current_stream().wait_stream(stream)
        ctx.main_stream = torch.cuda.current_stream()
        live_preparation = cache_dtype == "fp8" or (cache_dtype == "fp4" and a8w4)
        expected_capture = (
            [True]
            if mla_capture
            else ([] if capture_empty and live_preparation else [not live_preparation])
        )
        assert preparation_calls == expected_capture
        for requests in (2, 1, 2):
            fresh_q, fresh_kv = torch.randn_like(query), torch.randn_like(kv)
            prepare(requests)
            preparation_calls.clear()
            got = graph.replay((fresh_q, fresh_kv)).clone()
            assert preparation_calls == (
                [] if mla_capture else ([False] if live_preparation else [])
            )
            if fused_a8w4:
                assert got.shape == (width, owner.groups, 8 * owner.head_dim)
            committed = tuple(plane.clone() for plane in ring_planes())
            prepare(requests, fuse=False)
            expected = forward(fresh_q, fresh_kv)
            for actual, plane in zip(committed, ring_planes()):
                assert torch.equal(actual, plane)
            torch.testing.assert_close(
                got,
                expected,
                rtol=0.03,
                atol=0.02,
                msg=lambda message, requests=requests: f"{requests} requests: {message}",
            )
        assert len(graph.keys()) == 1
    finally:
        ctx.in_hipgraph = False
        torch.cuda.synchronize()
        graph.release_graphs()


@pytest.mark.parametrize(
    "cache_dtype,a8w4,capture_attention,ratio,group_size,live_fusion",
    [
        ("bf16", False, False, 0, 1, False),
        ("fp8", False, False, 0, 1, False),
        ("fp4", False, False, 0, 1, False),
        ("fp4", True, False, 0, 1, False),
        ("fp8", False, True, 0, 1, False),
        ("fp4", True, True, 0, 1, False),
        ("fp8", False, True, 2, 2, False),
        ("fp4", True, True, 2, 2, False),
        ("fp8", False, False, 0, 1, True),
        ("fp4", True, False, 0, 1, True),
        ("fp8", False, False, 2, 2, True),
        ("fp4", True, False, 2, 2, True),
        ("fp8", False, True, 0, 1, True),
        ("fp4", True, True, 0, 1, True),
        ("fp8", False, True, 2, 2, True),
        ("fp4", True, True, 2, 2, True),
    ],
)
@pytest.mark.parametrize("capture_batch", ["ordinary", "resumed", "empty"])
@torch.inference_mode()
@pytest.mark.parametrize("side_stream", [False, True])
@pytest.mark.arch("gfx950")
def test_native_token_graph_replays_fused_window_prefill(
    cache_dtype,
    capture_batch,
    side_stream,
    a8w4,
    capture_attention,
    ratio,
    group_size,
    live_fusion,
    monkeypatch,
):
    from types import MethodType

    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.models.deepseek_v41.attention import Attention, _live_step
    from atom.utils import forward_context
    from atom.utils.region_graph import TokenGraph, eager_region

    monkeypatch.setenv("ATOM_DSV41_A8W4_ATTN", "auto" if a8w4 else "off")
    torch.manual_seed(2989)
    width, ring, heads = 256, 128, 64 if live_fusion else 16
    geo = V41PoolGeometry(
        group_size,
        ((0, 2),),
        256,
        ring,
        512,
        128,
        kv_dtype=cache_dtype,
        layer_ratios=(ratio,),
        index_topk=4,
    )
    # A serving cache is built for the fused producer whenever the step may use
    # one, captured attention included.
    cache = PagedAttentionCache(geo, 4, 5, "cuda", max_tokens=width)

    def ring_planes():
        return (
            (cache.pool,)
            if cache_dtype == "bf16"
            else tuple(p for layer in range(group_size) for p in cache.ring_view(layer))
        )

    if cache_dtype == "bf16":
        cache.pool.normal_()
    else:
        for layer in range(group_size):
            data, scales = cache.ring_view(layer)
            values, steps = quantize_fp8(
                torch.randn(data.shape, device="cuda", dtype=torch.bfloat16)
            )
            data.copy_(values.view(torch.uint8))
            scales.copy_(steps.view(torch.uint8))
    history = tuple(p.clone() for p in ring_planes())
    if ratio:
        data, scales = cache.main_view(0)
        raw = torch.randn(data.shape[0], 512, device="cuda", dtype=torch.bfloat16)
        packed, steps = quantize_fp4(raw, **MAIN_FP4) if a8w4 else quantize_fp8(raw)
        data.copy_(packed.view(torch.uint8))
        scales.copy_(steps.view(torch.uint8))
    rope = RotaryEmbedding(64, 512, base=10000).cuda()
    positions = torch.empty(width, dtype=torch.int32, device="cuda")
    batch_ids = torch.empty_like(positions)
    cu = torch.empty(5, dtype=torch.int32, device="cuda")
    slots = torch.empty(4, dtype=torch.int32, device="cuda")
    tables = torch.zeros(4, 4, dtype=torch.int32, device="cuda")
    ctx = SimpleNamespace(in_hipgraph=False, main_stream=torch.cuda.current_stream())
    monkeypatch.setattr(forward_context, "_forward_context", ctx)
    replay_builder = DeepseekV41MetadataBuilder.__new__(DeepseekV41MetadataBuilder)
    replay_builder.model_runner = SimpleNamespace(
        forward_vars=replay_builder._prefill_replay_buffers(4, "cuda")
    )
    boundary_pointers = None

    def prepare(
        requests,
        *,
        graph_layout=capture_attention,
        padded=False,
        reverse=False,
        cached_until=0,
        live_tokens=width,
        fuse=live_fusion,
        is_prefill=True,
        start_pos=ring,
    ):
        nonlocal boundary_pointers
        graph_layout = graph_layout and is_prefill
        length = (live_tokens - (2 if padded else 0)) // requests if requests else 0
        live = length * requests
        order = (0, 3, 1, 4) if reverse else (4, 1, 3, 0)
        positions.zero_()
        batch_ids.fill_(-1)
        if requests:
            positions[:live].copy_(
                torch.arange(start_pos, start_pos + length, device="cuda").repeat(
                    requests
                )
            )
            batch_ids[:live].copy_(
                torch.arange(requests, device="cuda").repeat_interleave(length)
            )
        cu.copy_(
            torch.tensor([min(b, requests) * length for b in range(5)], device="cuda")
        )
        slots.copy_(
            torch.tensor(list(order[:requests]) + [-1] * (4 - requests), device="cuda")
        )
        # A native prefill can round three live requests up to four rows
        # even when attention runs eagerly inside the TokenGraph.
        batches = 4 if graph_layout or (is_prefill and requests == 3) else requests
        cached = np.broadcast_to(np.asarray(cached_until, dtype=np.int32), (requests,))
        step = BatchStep(
            tuple(
                RequestSpan(b, start_pos, b * length, length, order[b])
                for b in range(requests)
            ),
            positions,
            cu[: batches + 1],
            slots[:batches],
            batch_ids,
            tables[:batches],
            scheduled_tokens=live,
            max_q_len=length,
            is_prefill=is_prefill,
            tentative=not is_prefill and length > 1,
            prefill_window_fusion=(fuse or bool(graph_layout)) and is_prefill,
            request_floors=np.where(cached > 0, start_pos // 2, 0).astype(np.int32),
            request_cached_until=cached,
        )
        # Production graph publication precedes the fused producer. The same
        # pointers must survive ordinary/resumed/empty batch transitions.
        if graph_layout:
            step.swa_replay_start, step.swa_cached_until = (
                replay_builder._stage_prefill_replay_layout(
                    step.request_floors, step.request_cached_until, batches
                )
            )
            pointers = tuple(
                p.data_ptr() for p in (step.swa_replay_start, step.swa_cached_until)
            )
            if boundary_pointers is None:
                boundary_pointers = pointers
            assert pointers == boundary_pointers
            assert step.swa_cached_until.numel() == batches
            assert step.swa_cached_until[requests:].count_nonzero() == 0
        else:
            cache.publish_replay_layout(step, batches)
        cache._reserve_prefill_window(step)
        step.begin_forward()
        ctx.attn_metadata = SimpleNamespace(cache=cache, step=step, queries=None)
        for dst, saved in zip(ring_planes(), history):
            dst.copy_(saved)
        return step

    def select_rows(step):
        if ratio and step.requests:
            # Fresh storage on every forward, like a live scorer. The captured
            # MLA must read the newly built CSR, not capture's scorer tensor.
            # The CSR scan reserves min(visible, topk) entries per live row.
            # Match the scorer's causal count even when a replay starts at 0.
            visible = (step.positions[:, None] + 1) // ratio
            columns = torch.arange(4, device="cuda", dtype=torch.int32)[None, :]
            first = torch.minimum(step.slots[0] * 4, (visible - 4).clamp_min(0))
            valid = (columns < visible) & (step.batch_ids[:, None] >= 0)
            step.selected[0] = torch.where(valid, first + columns, -1).contiguous()

    selection_calls = []
    owner = SimpleNamespace(
        heads=heads,
        head_dim=512,
        spec=SimpleNamespace(
            layer_id=0,
            kv_owner=0 if ratio else None,
            ratio=ratio,
            topk_owner=0,
            index_group_start=0,
            index_group_size=group_size,
        ),
        attn_sink=torch.zeros(heads, device="cuda"),
        softmax_scale=512**-0.5,
        index_stream=None,
        compress_stream=None,
        _use_fused_attention=lambda *a: False,
        # The raw-Q ASM and its norm fusion are gfx1250 paths; this test
        # covers gfx950's producer-side window fusion and captured preparation.
        _a8w4_fusions=lambda *a: (False, False),
        _a8w4_on=a8w4,
        _fused_a8w4=False,
        _norm_rope_a8w4=False,
        _fork_compress=lambda *a, **k: False,
        project_qkv=lambda q, kv: (q, kv),
        qk_norm=lambda q, kv: (q, None, kv),
        _fork_select=lambda *a, **k: None,
        wq_b=lambda q, **kw: q.clone().flatten(-2),
        _project_out=lambda output, *args: output.clone(),
    )
    if ratio or side_stream:
        owner.index_stream = torch.cuda.Stream() if side_stream else None
        marker = torch.zeros(1, device="cuda") if side_stream else None

        # Real Attention._select remains eager on the main stream too. An
        # inline scorer only fills capture's step.selected, leaving replay's
        # new BatchStep empty before _prefill_indices_live reads it.
        @eager_region(stream=lambda self: self.index_stream, live=_live_step)
        def select(self, hidden, qr, qr_scale, cache, step, rope, *, compressed):
            selection_calls.append(step)
            if marker is not None:
                marker.add_(1)
            select_rows(step)

        owner._fork_select = MethodType(select, owner)
    owner._use_a8w4_attention = MethodType(Attention._use_a8w4_attention, owner)
    for name in (
        "_prepare_attention",
        "_prepare_attention_live",
        "_stage_attention_inputs",
        "_attention_inputs",
        "_attend",
    ):
        setattr(owner, name, MethodType(getattr(Attention, name), owner))

    if capture_attention:
        owner._prepare_attention = MethodType(
            Attention._prepare_bounded_attention, owner
        )

    owners = [owner]
    for layer_id in range(1, group_size):
        layer = SimpleNamespace(**vars(owner))
        layer.spec = SimpleNamespace(**{**vars(owner.spec), "layer_id": layer_id})
        # Each captured callback must retain its own layer owner. The later
        # layers share the first layer's selection/CSR, but have separate rings.
        for name, value in vars(owner).items():
            if isinstance(value, MethodType):
                setattr(layer, name, MethodType(value.__func__, layer))
        layer._fork_select = lambda *a, **k: None
        layer.index_stream = None
        owners.append(layer)

    preparation_calls = []
    prepare_window = cache.rope_quant_window

    def track_preparation(*args, **kwargs):
        preparation_calls.append(torch.cuda.is_current_stream_capturing())
        result = prepare_window(*args, **kwargs)
        if not ctx.attn_metadata.step.decode and (
            cache_dtype == "fp8" or (cache_dtype == "fp4" and a8w4)
        ):
            source = result[0]
            reserved = ctx.attn_metadata.step.prefill_window_staging
            assert source[0].untyped_storage().data_ptr() == reserved.data_ptr()
            assert source[1].untyped_storage().data_ptr() == reserved.data_ptr()
        return result

    monkeypatch.setattr(cache, "rope_quant_window", track_preparation)
    from atom.model_ops.attentions.deepseek_v41 import cache as cache_module

    fused_calls = []
    fused_prepare = cache_module.rope_quant_window

    def track_fused(*args, **kwargs):
        if kwargs.get("prefill_history") is not None:
            fused_calls.append(torch.cuda.is_current_stream_capturing())
        return fused_prepare(*args, **kwargs)

    monkeypatch.setattr(cache_module, "rope_quant_window", track_fused)
    commit_calls = []
    commit_window = cache.write_window

    def track_commit(layer, window_kv, step):
        if live_fusion and step.prefill_window_fusion:
            assert window_kv is None, "Fused producer must not write SWA twice"
        commit_calls.append(step)
        return commit_window(layer, window_kv, step)

    monkeypatch.setattr(cache, "write_window", track_commit)
    index_calls = []
    index_group = cache._index_group

    def track_indices(spec, step, *args, **kwargs):
        index_calls.append((spec.layer_id, step))
        return index_group(spec, step, *args, **kwargs)

    monkeypatch.setattr(cache, "_index_group", track_indices)
    attention_calls = []
    from atom.models.deepseek_v41 import attention as attention_module

    attend = attention_module.sparse_attn_v41_paged_2src

    def track_attention(*args, **kwargs):
        attention_calls.append(torch.cuda.is_current_stream_capturing())
        return attend(*args, **kwargs)

    monkeypatch.setattr(attention_module, "sparse_attn_v41_paged_2src", track_attention)

    def forward(q, kv):
        for layer in owners:
            q = Attention.forward(layer, q, kv, cache, ctx.attn_metadata.step, rope)
        return q

    query = torch.randn(1, width, heads, 512, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(1, width, 512, device="cuda", dtype=torch.bfloat16)
    for requests in (4, 1):
        prepare(requests)
        forward(query, kv)
    prepare(
        0 if capture_batch == "empty" else 4,
        cached_until=ring + 17 if capture_batch == "resumed" else 0,
    )
    preparation_calls.clear()
    attention_calls.clear()
    fused_calls.clear()
    graph = TokenGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            ctx.main_stream = stream
            ctx.in_hipgraph = True
            graph.record(forward, (query, kv))
            ctx.in_hipgraph = False
        torch.cuda.current_stream().wait_stream(stream)
        ctx.main_stream = torch.cuda.current_stream()
        live_preparation = (
            cache_dtype == "fp8" or (cache_dtype == "fp4" and a8w4)
        ) and not capture_attention
        expected_capture = (
            []
            if capture_batch == "empty" and live_preparation
            else [not live_preparation]
        )
        assert preparation_calls == expected_capture * group_size
        if capture_attention:
            # The preparation records; the MLA runs live between its segments.
            assert attention_calls == (
                [False] * group_size if capture_batch != "empty" else []
            )
            assert fused_calls == [True] * group_size
        else:
            assert fused_calls == (
                [False] * group_size if live_fusion and capture_batch != "empty" else []
            )
        # Capture can write only 64 tokens/request; this same bucket must
        # later commit all 128 ring rows of a single 256-token request.
        replay_cases = (
            (4, False, False, 0, width),
            (1, False, True, 0, width),
            (0, False, False, 0, width),
            (4, True, True, 0, width),
            (2, True, False, ring + 17, width),
            (3, True, True, (ring + 17, 0, ring + 33), width),
            (2, True, False, 0, width),
            (1, False, True, ring + width, width),
            (1, False, False, 0, 16),
            (1, False, True, 0, width),
        )
        replay_steps = [(*case, True, ring) for case in replay_cases]
        # Five cache slots, four graph rows, two resumed requests, zero floors:
        # this failed in the old live callback before attention could launch.
        replay_steps += [
            (2, True, False, (16, 0), width, True, 0),
            (0, False, False, 0, width, True, 0),
            (1, False, True, 16, width, True, 0),
        ]
        replay_steps += [
            (*case, ring)
            for case in (
                # A DPA prefill graph also serves a decoding peer, an idle peer,
                # then prefill again. The live callback must follow the new step.
                # Captured preparation is built only where decode ranks yield to
                # a group prefill (`decode_yields_to_group_prefill`), so it is
                # shared with idle padding but never with a decoding peer.
                [
                    *(
                        []
                        if capture_attention
                        else [
                            (4, False, True, 0, 4, False),
                            (1, False, False, 0, 1, False),
                        ]
                    ),
                    (0, False, False, 0, 4, capture_attention),
                    (4, False, False, 0, 4, True),
                    (1, False, False, 0, width, True),
                ]
                if live_fusion
                else []
            )
        ]
        for (
            requests,
            padded,
            reverse,
            cached_until,
            live_tokens,
            is_prefill,
            start_pos,
        ) in replay_steps:
            fresh_q, fresh_kv = torch.randn_like(query), torch.randn_like(kv)
            step = prepare(
                requests,
                padded=padded,
                reverse=reverse,
                cached_until=cached_until,
                live_tokens=live_tokens,
                is_prefill=is_prefill,
                start_pos=start_pos,
            )
            live = step.scheduled_tokens
            preparation_calls.clear()
            attention_calls.clear()
            selection_calls.clear()
            commit_calls.clear()
            index_calls.clear()
            fused_calls.clear()
            got = graph.replay((fresh_q, fresh_kv)).clone()
            # Validate after replay has been enqueued: a host-side assertion in
            # the side-stream scorer could hide a missing graph dependency.
            if capture_attention and not requests:
                # The recorded preparation ran over padding rows only: the MLA
                # stays eager and returns its input, and no ring byte moves.
                torch.testing.assert_close(got, fresh_q, rtol=0, atol=0)
            if ratio and requests:
                visible = ((step.positions + 1) // ratio).clamp_max(4)
                torch.testing.assert_close(
                    (step.selected[0] >= 0).sum(-1),
                    torch.where(step.batch_ids >= 0, visible, 0).to(torch.int64),
                    rtol=0,
                    atol=0,
                )
            if live_fusion:
                assert fused_calls == (
                    [False] * group_size
                    if requests and is_prefill and not capture_attention
                    else []
                )
                assert attention_calls == ([False] * group_size if requests else [])
            assert len(commit_calls) == group_size * int(bool(requests))
            assert all(s is step for s in commit_calls)
            assert len(index_calls) == int(bool(requests))
            assert all(layer_id == 0 and s is step for layer_id, s in index_calls)
            if ratio or side_stream:
                assert len(selection_calls) == 1 and selection_calls[0] is step
            assert (
                preparation_calls
                == ([False] if requests and live_preparation else []) * group_size
            )
            planes = ring_planes()
            committed = tuple(p.clone() for p in planes)
            if not requests or np.all(step.request_cached_until >= ring + width):
                for actual, saved in zip(committed, history):
                    torch.testing.assert_close(actual, saved, rtol=0, atol=0)
            prepare(
                requests,
                graph_layout=False,
                fuse=False,
                padded=padded,
                reverse=reverse,
                cached_until=cached_until,
                live_tokens=live_tokens,
                is_prefill=is_prefill,
                start_pos=start_pos,
            )
            expected = forward(fresh_q, fresh_kv)
            assert torch.isfinite(got).all()
            case_context = (
                f"{requests=}, {padded=}, {reverse=}, {cached_until=}, "
                f"{live_tokens=}, {is_prefill=}, {start_pos=}"
            )
            torch.testing.assert_close(
                got[:, :live],
                expected[:, :live],
                rtol=0.03,
                atol=0.02,
                msg=lambda message, case=case_context: f"{case}: {message}",
            )
            for actual, plane in zip(committed, planes):
                torch.testing.assert_close(actual, plane, rtol=0, atol=0)
        assert len(graph.keys()) == 1
    finally:
        ctx.in_hipgraph = False
        torch.cuda.synchronize()
        graph.release_graphs()
