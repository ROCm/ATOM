# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The deployments V4.1 mono serves, and why any other is refused."""

from atom.models.deepseek_v41.mono.kernels.dims import Dims
from atom.mono.dsa_indexer.paged.fused import plan as ip
from atom.mono.runtime.deployment import common_refusals, first_refusal
from atom.utils import envs

# the TP sizes the kernels are built for (``kernels.dims``); at TP8 on gfx950 the
# shared expert's share is padded in place, 288 -> 320 (``Dims.sh_inter``,
# ``linear.fp8_group32_k_pad_align``, until ROCm/aiter#7967)
SUPPORTED_TP = (2, 4, 8)
# DP attention ranks (attention TP 1, the MoE expert parallel over them,
# ``kernels.dims``): the builds measured
SUPPORTED_DPA = (2, 8)
# the rows a step at most, the kernels' widest build (``kernels.attn_pre``): past
# it TP2's shared expert outgrows one unit a CTA (72 tasks x 4 token tiles > 256
# CTAs) and K1 / K2 spill VGPRs. Every row carries its own metadata, so a
# target step is routed by its rows alone, however many requests they are and
# however many rows each holds
MAX_ROWS = 48
# the MoE's rows at most (``kernels.moe``): DP attention runs every rank's
# step through one MoE, up to MAX_ROWS a rank over two ranks
MAX_MOE_ROWS = 96
# the DSpark draft's blocks a pass at most
MAX_REQUESTS = 8
# the fewest rows a TP size's whole-layer step runs the indexer apart (its own
# launch) rather than in the layer kernels: a narrow step loses more to the
# extra launch than the layer kernels save without the indexer. TP8 apart vs
# main: bs1 +8%, bs4 +3%, bs8 -1%; TP4: bs1 +6%, bs4 +2%, bs8 +0.9% (every
# whole-layer width fused: past MAX_ROWS). ``ATOM_V41_INDEXER_APART_MIN``
# overrides it; DP attention runs it apart at every width
INDEXER_APART_MIN_ROWS = {2: MAX_ROWS + 1, 4: MAX_ROWS + 1, 8: 48}
# under DP attention (DP ranks -> a rank's rows), the whole-layer widths that
# score in the layer kernels; every other width runs the indexer apart. Apart
# vs main's fused (8K/160K/300K): DP8 6 rows -1.1/-0.9/-1.3%, 12 rows
# +0.8/+0.5/+0.4%; DP2 6 rows +1.9/+2.1/+1.5%, 24-48 rows -0.1..-1.4%, 12 rows
# fused spills (36 B scratch) where apart runs. ``ATOM_V41_INDEXER_DP_FUSED``
# (comma-separated rows, empty for none) overrides it
INDEXER_FUSED_DP_ROWS = {2: (6,), 8: (12,)}
# a token's keys at most: the window and the selection (128 + 512), every key's
# value slice in a merge task's LDS at once (``kernels.attention``)
ATTENTION_KEYS_MAX = 640
# (top-k, candidate blocks, rows a block, index heads, index head dim)
INDEXER_SHAPE = (ip.TOPK, ip.TOPK_BLOCKS, ip.BLOCK_ROWS, ip.HEADS, ip.DIM)


def indexer_enabled(index_fp4, tp_size, *, dp_ranks=0):
    """TP2/4 defaults on; TP8 and DP attention over 2/4/8 ranks require explicit
    opt-in."""
    return (
        index_fp4
        and envs.ATOM_DSV41_MONO_INDEXER
        and (tp_size != 8 or envs.is_set("ATOM_DSV41_MONO_INDEXER"))
        and (
            not dp_ranks
            or dp_ranks in (2, 4, 8)
            and envs.is_set("ATOM_DSV41_MONO_INDEXER")
        )
    )


def config_refusal(atom_config, *, supported_dpa=SUPPORTED_DPA) -> str | None:
    """Why this deployment cannot use V4.1 mono, or None."""
    spec = atom_config.speculative_config
    method = None if spec is None else spec.method
    dspark = method == "dspark"
    hf = atom_config.hf_config
    keys = hf.sliding_window + hf.index_topk
    checks = [(envs.ATOM_MONO_ENABLE, "switched off")]
    checks += common_refusals(atom_config, Dims, SUPPORTED_TP, supported_dpa) + [
        # the kernels read the native 32x32 FP8 dense weights
        (not hf.fp4ptpc, "an FP4PTPC checkpoint's per-channel FP8 linears"),
        (
            atom_config.kv_cache_dtype in ("bf16", "fp8"),
            f"kv cache {atom_config.kv_cache_dtype}",
        ),
        (
            atom_config.index_cache_dtype in ("fp8", "fp4"),
            f"index cache {atom_config.index_cache_dtype}",
        ),
        # layer 0's seam reads the embedding unexpanded (``embed_in``), which
        # an Engram layer would have to see as the hc streams first
        (0 not in hf.engram_layer_ids, "an Engram layer 0"),
        (
            keys <= ATTENTION_KEYS_MAX,
            f"{keys} attention keys a token > {ATTENTION_KEYS_MAX}",
        ),
        # the indexer kernels' constants (``index_plan``)
        (
            (
                hf.index_topk,
                hf.candidate_topk_blocks,
                hf.candidate_block_size,
                hf.index_n_heads,
                hf.index_head_dim,
            )
            == INDEXER_SHAPE,
            "indexer shape",
        ),
        # the candidate producer ranks its blocks over every column, so its
        # ratio's FULL rows never split over the ranks (``index_plan.splits``)
        (
            hf.candidate_source_layer_id < 0
            or not ip.splits(
                atom_config.tensor_parallel_size,
                hf.compress_ratios[hf.candidate_source_layer_id],
            ),
            "a candidate producer at a ratio whose rows split",
        ),
        # no drafter, or DSpark, whose aux taps K1 writes: another drafter's
        # hooks on the target layers would never fire under mono
        (dspark or spec is None, f"speculative method {method}"),
        # a request's verify (its anchor and drafted tokens) fits one step
        (
            not dspark or spec.num_speculative_tokens + 1 <= MAX_ROWS,
            f"a verify of more than {MAX_ROWS} rows",
        ),
        # a side-stream compressor would run beside the persistent kernels and
        # contend for their CUs
        (envs.ATOM_DSV41_SIDE_STREAMS == 0, "ATOM_DSV41_SIDE_STREAMS"),
        # the MoE kernel reads a rank's experts by logical id, not EPLB's slots
        (not atom_config.eplb_enable, "EPLB"),
    ]
    return first_refusal(checks)
