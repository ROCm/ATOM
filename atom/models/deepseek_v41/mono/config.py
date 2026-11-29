# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The deployments V4.1 mono serves, and why any other is refused."""

from atom.models.deepseek_v41.mono import index_plan as ip
from atom.models.deepseek_v41.mono.kernels.dims import Dims
from atom.mono.runtime.deployment import common_refusals, first_refusal
from atom.utils import envs

# the TP sizes the kernels are built for (``kernels.dims``); at TP8 on gfx950 the
# shared expert's share is padded in place, 288 -> 320 (``Dims.sh_inter``,
# ``linear.fp8_group32_k_pad_align``, until ROCm/aiter#7967)
SUPPORTED_TP = (2, 4, 8)
# DP attention ranks (attention TP 1, the MoE expert parallel over them,
# ``kernels.dims``): the builds measured
SUPPORTED_DPA = (2, 8)
# the rows a step at most, the kernels' widest build (``kernels.attn_pre``), by
# deployment (``max_rows``). 48 at TP2 and TP4, under DP attention and with
# expert parallel: past it TP2's shared expert outgrows one unit a CTA (72 tasks
# x 4 token tiles > 256 CTAs) and K1 / K2 spill VGPRs; TP4 is not built past it.
# 60 at TP8 (``TP8_MAX_ROWS``): its share of the shared expert is 20 tasks, 4
# token tiles of them 80 CTAs, and every 54- and 60-row build compiles without
# scratch. Every row carries its own metadata, so a target step is routed by
# its rows alone, however many requests they are and however many rows each
# holds
MAX_ROWS = 48
TP8_MAX_ROWS = 60
# the MoE's rows at most (``kernels.moe``): DP attention runs every rank's
# step through one MoE, up to MAX_ROWS a rank over two ranks
MAX_MOE_ROWS = 96
# the DSpark draft's blocks a pass at most (``max_requests``): 8, at TP8 10
# (their 50 rows within TP8_MAX_ROWS)
MAX_REQUESTS = 8
TP8_MAX_REQUESTS = 10
# a token's keys at most: the window and the selection (128 + 512), every key's
# value slice in a merge task's LDS at once (``kernels.attention``)
ATTENTION_KEYS_MAX = 640
# (top-k, candidate blocks, rows a block, index heads, index head dim)
INDEXER_SHAPE = (ip.TOPK, ip.TOPK_BLOCKS, ip.BLOCK_ROWS, ip.HEADS, ip.DIM)


def _tp8(tp: int, dp_attention: bool, expert_parallel: bool) -> bool:
    """TP8 attention with the MoE TP over the same ranks: the deployment the
    TP8 caps are built and measured for."""
    return tp == 8 and not dp_attention and not expert_parallel


def max_rows(tp: int, dp_attention: bool = False, expert_parallel: bool = False) -> int:
    """A step's rows at most at TP ``tp`` (a rank's under DP attention)."""
    return TP8_MAX_ROWS if _tp8(tp, dp_attention, expert_parallel) else MAX_ROWS


def max_requests(
    tp: int, dp_attention: bool = False, expert_parallel: bool = False
) -> int:
    """The DSpark draft's blocks a pass at most at TP ``tp``."""
    return TP8_MAX_REQUESTS if _tp8(tp, dp_attention, expert_parallel) else MAX_REQUESTS


def deployment_caps(atom_config) -> tuple[int, int]:
    """(``max_rows``, ``max_requests``) at ``atom_config``'s TP size, DP attention
    and expert parallel; a stand-in config without those fields takes MAX_ROWS
    and MAX_REQUESTS."""
    deployment = (
        getattr(atom_config, "tensor_parallel_size", 0),
        getattr(atom_config, "enable_dp_attention", False),
        getattr(atom_config, "enable_expert_parallel", False),
    )
    return max_rows(*deployment), max_requests(*deployment)


def config_refusal(atom_config) -> str | None:
    """Why this deployment cannot use V4.1 mono, or None."""
    spec = atom_config.speculative_config
    method = None if spec is None else spec.method
    dspark = method == "dspark"
    hf = atom_config.hf_config
    keys = hf.sliding_window + hf.index_topk
    # a step's rows at most at this deployment's TP size
    rows = deployment_caps(atom_config)[0]
    checks = [(envs.ATOM_MONO_ENABLE, "switched off")]
    checks += common_refusals(atom_config, Dims, SUPPORTED_TP, SUPPORTED_DPA) + [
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
            not dspark or spec.num_speculative_tokens + 1 <= rows,
            f"a verify of more than {rows} rows",
        ),
        # a side-stream compressor would run beside the persistent kernels and
        # contend for their CUs
        (envs.ATOM_DSV41_SIDE_STREAMS == 0, "ATOM_DSV41_SIDE_STREAMS"),
        # the MoE kernel reads a rank's experts by logical id, not EPLB's slots
        (not atom_config.eplb_enable, "EPLB"),
    ]
    return first_refusal(checks)
