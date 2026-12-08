import pytest
import torch
from conftest import require_gpu_stack

require_gpu_stack("aiter", reason="V4.1 fused A8W4 normalization and RoPE need AITER")

from atom.model_ops.layernorm import DualRMSNormMXFP8, RMSNorm
from atom.models.deepseek_v41.layers import native_quant_config
from tests.attentions.deepseek_v41.test_a8w4_attention import make_case, mxfp8


def _norm(q_dim):
    q_norm = RMSNorm(
        q_dim, 1e-6, fused_quant=True, quant_config=native_quant_config()
    ).cuda()
    kv_norm = RMSNorm(512, 1e-6).cuda()
    with torch.no_grad():
        q_norm.weight.uniform_(0.5, 1.5)
        kv_norm.weight.uniform_(0.5, 1.5)
    return DualRMSNormMXFP8(q_norm, kv_norm, "layers.0.qk_norm")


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
    q = torch.randn(rows, 1024, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16) * 3
    qk_norm = _norm(1024)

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
