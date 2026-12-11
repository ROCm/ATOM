# SPDX-License-Identifier: MIT
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_decode_query_window_graph_replay():
    """Reuse a captured graph across ring wrap, a new slot, and an idle row."""
    from types import SimpleNamespace
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle
    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.ops.shuffle import shuffle_weight
    from atom.model_ops.deepseek_v41.decode_query_window import decode_query_window
    from atom.model_ops.deepseek_v41.rope_window import rope_quant_window
    from atom.model_ops.attentions.pool_layout.v4_pool_geometry import WindowParams

    if get_gfx_runtime() != "gfx942":
        pytest.skip("gfx942 FNUZ preshuffle required")

    rng = torch.Generator(device="cuda").manual_seed(942)

    def rand(shape):
        return torch.randn(shape, device="cuda", generator=rng)

    weight = shuffle_weight((rand((8192, 1280)) * 16).to(torch.float8_e4m3fnuz))
    q = (rand((1, 1280)) * 16).to(torch.float8_e4m3fnuz)
    q_scale = torch.full((1, 1), 0.02, device="cuda")
    w_scale = rand((8192, 1)).abs() + 0.01
    angle = rand((512, 32))
    cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()
    kv = rand((1, 512)).bfloat16()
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
            q,
            weight,
            q_scale,
            w_scale,
            cos,
            sin,
            position,
            kv,
            pool,
            step.batch_ids,
            step.cu_seqlens_q,
            step.slots,
            window.ring_start,
            window.slot_rows,
        )

    fused()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = fused()
    for pos, slot, batch in [(0, 0, 0), (127, 1, 0), (128, 1, 0), (139, 0, -1)]:
        position.fill_(pos)
        step.slots.fill_(slot)
        step.batch_ids.fill_(batch)
        pool.fill_(9)
        reference_pool.fill_(9)
        ref = gemm_a8w8_bpreshuffle(
            q, weight, q_scale, w_scale, dtype=torch.bfloat16
        ).view(1, 16, 512)
        rope_quant_window(
            ref,
            kv,
            cos,
            sin,
            position,
            rope_dim=64,
            ring=(reference_pool, step, window),
        )
        graph.replay()
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        torch.testing.assert_close(pool, reference_pool, rtol=0, atol=0)
