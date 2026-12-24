from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.fused_moe.config import (
    disagg_decode_step_tokens,
    moe_kernel_token_capacity,
)


@pytest.mark.parametrize(
    "mbt, enable_dpa, dp_size, use_all2all, dp_logical_ratio, expected",
    [
        # DPA + TP MoE: all-gather, topK must cover dp * mbt (GLM-5.2 CI: 16384*4).
        (16384, True, 4, False, 1, 65536),
        # DPA + EP all2all: topK stays on local tokens, keep per-rank mbt.
        (16384, True, 4, True, 1, 16384),
        # No DPA: no gather, capacity stays mbt even if dp_size > 1.
        (16384, False, 4, False, 1, 16384),
        # Simulated DP: gathered width also multiplies dp_logical_ratio.
        (1024, True, 2, False, 2, 4096),
    ],
)
def test_moe_kernel_token_capacity(
    mbt, enable_dpa, dp_size, use_all2all, dp_logical_ratio, expected
):
    cfg = SimpleNamespace(max_num_batched_tokens=mbt, enable_dp_attention=enable_dpa)
    assert (
        moe_kernel_token_capacity(
            cfg,
            dp_size=dp_size,
            use_all2all=use_all2all,
            dp_logical_ratio=dp_logical_ratio,
        )
        == expected
    )


def _decode_cfg(**over):
    """A RapidServe decode process's config: 128 seqs, mtp_k=6, prefill's
    16384-token chunk budget still on the shared Config object."""
    base = {
        "max_num_batched_tokens": 16384,
        "enable_dp_attention": True,
        "disagg_is_decode": True,
        "disagg_decode_max_num_seqs": None,
        "max_num_seqs": 128,
        "speculative_config": SimpleNamespace(num_speculative_tokens=6),
    }
    base.update(over)
    return SimpleNamespace(**base)


def test_decode_step_tokens_is_seqs_times_verify_width():
    assert disagg_decode_step_tokens(_decode_cfg()) == 128 * 7


def test_decode_step_tokens_prefers_decodes_own_max_num_seqs():
    # `max_num_seqs` on a rapidserve Config can be the PREFILL override; the
    # decode half carries its own.
    cfg = _decode_cfg(disagg_decode_max_num_seqs=64, max_num_seqs=8)
    assert disagg_decode_step_tokens(cfg) == 64 * 7


def test_decode_step_tokens_without_spec_is_one_row_per_seq():
    assert disagg_decode_step_tokens(_decode_cfg(speculative_config=None)) == 128


def test_decode_step_tokens_is_none_off_the_decode_half():
    # Prefill process and plain (non-rapidserve) serving both keep the budget.
    assert disagg_decode_step_tokens(_decode_cfg(disagg_is_decode=False)) is None
    assert (
        disagg_decode_step_tokens(SimpleNamespace(max_num_batched_tokens=16384)) is None
    )


def test_decode_capacity_drops_to_the_decode_width():
    # The whole point: an all2all decode rank reserves 896 rows, not 16384.
    assert moe_kernel_token_capacity(_decode_cfg(), dp_size=8, use_all2all=True) == 896


def test_decode_capacity_still_covers_the_dpa_gather():
    # TP MoE gathers across DP ranks, so the cap applies BEFORE the multiply
    # and the gathered width must still be covered.
    assert (
        moe_kernel_token_capacity(_decode_cfg(), dp_size=8, use_all2all=False)
        == 896 * 8
    )


def test_prefill_capacity_is_unchanged_by_the_decode_cap():
    cfg = _decode_cfg(disagg_is_decode=False)
    assert moe_kernel_token_capacity(cfg, dp_size=8, use_all2all=True) == 16384


def test_cap_never_raises_a_narrower_prefill_budget():
    # `min`, not a replacement.
    cfg = _decode_cfg(max_num_batched_tokens=256)
    assert moe_kernel_token_capacity(cfg, dp_size=8, use_all2all=True) == 256


@pytest.mark.skipif(not torch.cuda.is_available(), reason="topK metadata is CUDA")
def test_dpa_capacity_fits_gathered_topk_metadata():
    import atom.model_ops.topK as topK_mod

    cfg = SimpleNamespace(max_num_batched_tokens=16384, enable_dp_attention=True)
    cap = moe_kernel_token_capacity(cfg, dp_size=4, use_all2all=False)
    topK_mod.init_aiter_topK_meta_data.cache_clear()
    topK_mod.init_aiter_topK_meta_data(
        n_routed_experts=160,
        n_shared_experts=1,
        top_k=8,
        tp_rank=0,
        tp_size=1,
        max_num_tokens=cap,
        is_EP=False,
    )
    weights, ids = topK_mod.aiter_topK_meta_data
    assert weights.shape[0] >= 65536
    assert ids.shape[0] >= 65536
