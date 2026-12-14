# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_decode_query_window_graph_replay():
    """Reuse a captured graph across ring wrap, a new slot, and an idle row."""
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (
        getattr(props, "gcnArchName", "").split(":")[0] != "gfx942"
        or props.multi_processor_count != 80
    ):
        pytest.skip("requires the 80-CU gfx942 preshuffled GEMM")
    pytest.importorskip("flydsl")
    shim = pytest.importorskip("aiter.ops.flydsl.kernels.tensor_shim")
    if not hasattr(shim, "current_stream_arg"):
        pytest.skip("requires the stream helper from ROCm/aiter#7219")

    from types import SimpleNamespace

    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle
    from aiter.ops.shuffle import shuffle_weight

    from atom.model_ops.attentions.pool_layout.v4_pool_geometry import WindowParams
    from atom.model_ops.deepseek_v41.decode_query_window import decode_query_window
    from atom.model_ops.deepseek_v41.rope_window import rope_quant_window
    from atom.model_ops.layernorm import DualRMSNormPerToken

    rng = torch.Generator(device="cuda").manual_seed(942)

    def rand(shape):
        return torch.randn(shape, device="cuda", generator=rng)

    weight = shuffle_weight((rand((8192, 1280)) * 16).to(torch.float8_e4m3fnuz))
    packed = rand((1, 1792)).bfloat16()
    q, kv = packed.split([1280, 512], dim=-1)
    q_weight = rand((1280,)).bfloat16()
    kv_weight = rand((512,)).bfloat16()
    norm = DualRMSNormPerToken(
        SimpleNamespace(weight=q_weight, eps=1e-20),
        SimpleNamespace(weight=kv_weight, eps=1e-20),
        quant_dtype=torch.float8_e4m3fnuz,
    )
    w_scale = rand((8192, 1)).abs() + 0.01
    angle = rand((512, 32))
    cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()
    position = torch.zeros(1, device="cuda", dtype=torch.int64)
    step = SimpleNamespace(
        batch_ids=torch.zeros(1, device="cuda", dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        slots=torch.zeros(1, device="cuda", dtype=torch.int32),
    )
    window = WindowParams(
        ring_start=19, slot_rows=192, ring_slots=128, ring_stride=128, run_rows=128
    )
    pool = torch.full((384, 512), 9, device="cuda", dtype=torch.bfloat16)
    reference_pool = torch.empty_like(pool)

    def fused():
        return decode_query_window(
            q=q,
            weight=weight,
            q_norm_weight=q_weight,
            kv_norm_weight=kv_weight,
            weight_scale=w_scale,
            cos=cos,
            sin=sin,
            positions=position,
            kv=kv,
            pool=pool,
            batches=step.batch_ids,
            cu=step.cu_seqlens_q,
            slots=step.slots,
            ring_start=window.ring_start,
            slot_rows=window.slot_rows,
        )

    fused()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual, latent, scale = fused()
    for pos, slot, batch in [
        (0, 0, 0),
        (127, 1, 0),
        (128, 1, 0),
        (139, 0, -1),
        (200, 1, 0),
        (511, 0, 0),
    ]:
        position.fill_(pos)
        step.slots.fill_(slot)
        step.batch_ids.fill_(batch)
        pool.fill_(9)
        reference_pool.fill_(9)
        if pos == 200:
            packed.zero_()
        else:
            packed.copy_(rand(packed.shape))
        qr, q_scale, kv_normed = norm(q, kv)
        ref = gemm_a8w8_bpreshuffle(
            qr, weight, q_scale, w_scale, dtype=torch.bfloat16
        ).view(1, 16, 512)
        rope_quant_window(
            ref,
            kv_normed,
            cos,
            sin,
            position,
            rope_dim=64,
            ring=(reference_pool, step, window),
        )
        graph.replay()
        row = f"position={pos}, slot={slot}, batch={batch}"
        assert torch.equal(
            latent.view(torch.uint8), qr.view(torch.uint8)
        ), f"FP8 Indexer latent differs at {row}"
        torch.testing.assert_close(
            scale, q_scale, rtol=0, atol=0, msg=f"Indexer scale differs at {row}"
        )
        torch.testing.assert_close(
            actual, ref, rtol=0, atol=0, msg=f"Projected query differs at {row}"
        )
        torch.testing.assert_close(
            pool, reference_pool, rtol=0, atol=0, msg=f"KV ring differs at {row}"
        )
