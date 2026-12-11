import pytest
import torch
from conftest import require_gpu_stack

require_gpu_stack("aiter", reason="V4.1 fused A8W4 normalization and RoPE need AITER")

from atom.model_ops.deepseek_v41.rope_window import (
    norm_rope_quant_window,
    rope_quant_window,
)
from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding
from tests.attentions.deepseek_v41.test_a8w4_attention import (
    make_case,
    make_qk_norm,
    mxfp8,
)


def _ring(cache):
    return tuple(part.clone() for part in cache.ring_view(0))


@torch.inference_mode()
@pytest.mark.parametrize(
    "decode,tokens_per_request",
    [(False, 2), (False, 8), (True, 1), (True, 6)],
    ids=["prefill", "prefill8", "decode", "verify"],
)
def test_norm_rope_quant_window_matches_split_path(
    single_rank, decode, tokens_per_request
):
    torch.manual_seed(0)
    old = make_case(
        64, decode, legacy_only=False, tokens_per_request=tokens_per_request
    )
    new = make_case(
        64, decode, legacy_only=False, tokens_per_request=tokens_per_request
    )
    assert old.cache.packed and old.cache.window_fp8
    rows = old.kv.shape[1]
    q = torch.randn(rows, 1280, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16) * 3
    qk_norm = make_qk_norm(q.shape[-1])

    old.step.begin_forward()
    qr, qr_scale, kv_normed = qk_norm(q, kv)
    source, window = old.cache.rope_quant_window(
        0, None, kv_normed.view(1, rows, 512), old.rope, old.step, a8w4=True
    )

    new.step.begin_forward()
    qr2, qr_scale2, source2, window2 = new.cache.norm_rope_quant_window(
        0, qk_norm, q.view(1, rows, -1), kv.view(1, rows, 512), new.rope, new.step
    )

    torch.testing.assert_close(
        mxfp8((qr2.reshape(rows, -1), qr_scale2.reshape(rows, -1))),
        mxfp8((qr.reshape(rows, -1), qr_scale.reshape(rows, -1))),
        rtol=0.07,
        atol=0.07,
    )
    if decode:
        assert source is source2 is None and window is window2 is None
        for a, b in zip(_ring(old.cache), _ring(new.cache)):
            assert torch.equal(a, b) or (a != b).float().mean() < 1e-3
        return
    for old_pair, new_pair in ((window, window2), (source, source2)):
        old_pair = tuple(t.reshape(-1, t.shape[-1]) for t in old_pair)
        new_pair = tuple(t.reshape(-1, t.shape[-1]) for t in new_pair)
        for a, b in zip(old_pair, new_pair):
            assert a.shape == b.shape and a.dtype == b.dtype and b.is_contiguous()
        torch.testing.assert_close(
            mxfp8(new_pair), mxfp8(old_pair), rtol=0.07, atol=0.07
        )


@torch.inference_mode()
@pytest.mark.parametrize("rows", [4095, 4096, 8191, 8192])
def test_gfx1250_norm_rope_quant_window_launch_transitions(single_rank, rows):
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx1250":
        pytest.skip("This regression exercises the gfx1250 launch transitions")
    torch.manual_seed(0)
    q = torch.randn(rows, 1280, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16)
    qk_norm = make_qk_norm(q.shape[-1])
    rope = RotaryEmbedding(64, rows, base=10000).cuda()
    positions = torch.arange(rows, dtype=torch.int32, device="cuda")
    rope_args = (rope.cos_cache, rope.sin_cache, positions)
    values = torch.empty_like(kv, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, 16), device="cuda", dtype=torch.float8_e8m0fnu)
    expected_values, expected_scales = torch.empty_like(values), torch.empty_like(
        scales
    )
    qr, qr_scale, kv_normed = qk_norm(q, kv)
    rope_quant_window(
        kv[:, None, :][:, :0],
        kv_normed,
        *rope_args,
        rope_dim=64,
        values=expected_values,
        scales=expected_scales,
    )
    actual_q = norm_rope_quant_window(
        q,
        kv,
        qk_norm.q_norm,
        qk_norm.k_norm,
        *rope_args,
        rope_dim=64,
        values=values,
        scales=scales,
    )
    torch.testing.assert_close(
        mxfp8(actual_q), mxfp8((qr, qr_scale)), rtol=0.07, atol=0.07
    )
    torch.testing.assert_close(
        mxfp8((values, scales)),
        mxfp8((expected_values, expected_scales)),
        rtol=0.07,
        atol=0.07,
    )
