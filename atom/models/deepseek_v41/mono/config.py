# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The deployments V4.1 mono serves, and why any other is refused."""

from atom.models.deepseek_v41.mono.kernels.dims import Dims
from atom.mono.dsa_indexer import plan as ip
from atom.mono.runtime.deployment import (
    _takes_weight_updates,
    common_refusals,
    first_refusal,
    fixed_grid_refusals,
)
from atom.utils import envs

# the TP sizes the kernels are built for (``kernels.dims``); at TP8 on gfx950 the
# loader stores the shared expert's 288-wide share as 320 (``Dims.sh_stored``,
# ``linear.fp8_group32_k_pad_align``), the kernels compute the 288
SUPPORTED_TP = (2, 4, 8)
# DP attention ranks (attention TP 1, the MoE expert parallel over them,
# ``kernels.dims``): the widths built
SUPPORTED_DPA = (2, 8)
# the rows a step at most, the kernels' widest build (``kernels.attn_pre``): past
# it TP2's shared expert outgrows one unit a CTA (72 tasks x 4 token tiles > 256
# CTAs) and K1 / K2 spill VGPRs. Every row carries its own metadata, so a
# target step is routed by its rows alone, however many requests they are and
# however many rows each holds
MAX_ROWS = 48
# the MoE's rows a build takes at most (``kernels.moe``): DP attention runs
# every rank's step through one MoE, expert parallel to MAX_ROWS a rank over
# eight ranks (its down by unit, contributions in device memory)
MAX_MOE_BUILD_ROWS = 384
# ... and a served step's: the widest step served; wider steps use MegaMoE
MAX_MOE_ROWS = 288
# ... the MoE TP over DP attention's ranks: past it its route table and down
# outgrow a CU's LDS
MAX_MOE_TP_ROWS = 96
# ... the DSpark draft's over DP attention's ranks: the widest draft step built
MAX_DRAFT_MOE_ROWS = 96
# the units' wo_a L2 warm-up (``attn_post.woa_warms``) on the CTAs without a
# unit while at most this many tasks a CTA (``woa_warm_share``), by whether the
# build runs the indexer: past it the warm-up outlasts the units and delays
# wo_a. Set from the layer kernel, which DP attention runs at every width
WOA_WARM_MAX_SHARE: dict[bool, int] = {False: 2, True: 3}


def max_moe_rows(expert_parallel: bool) -> int:
    """The MoE's rows at most over DP attention's ranks: expert parallel or
    its TP."""
    return MAX_MOE_ROWS if expert_parallel else MAX_MOE_TP_ROWS


def experts_mega(moe_rows: int, mega_moe: bool) -> bool:
    """Whether a step's MoE of ``moe_rows`` rows (every DP attention rank's) is
    the original path's MegaMoE (``moe_backend`` mega,
    ``LayerPostBuild.experts_mega``): past the mono MoE's widest step."""
    return mega_moe and moe_rows > MAX_MOE_ROWS


def max_step_rows(dp_ranks: int, expert_parallel: bool, mega_moe: bool) -> int:
    """A rank's rows at most in a mono step over ``dp_ranks`` DP attention
    ranks (0 or 1: none): the mono MoE's widest step over them, unless MegaMoE
    takes the MoE past it (``experts_mega``)."""
    if dp_ranks <= 1 or (expert_parallel and mega_moe):
        return MAX_ROWS
    return min(MAX_ROWS, max_moe_rows(expert_parallel) // dp_ranks)


# the DSpark draft's blocks a pass at most
MAX_REQUESTS = 8
# a token's keys at most: the window and the selection (128 + 512), every key's
# value slice in a merge task's LDS at once (``kernels.attention``)
ATTENTION_KEYS_MAX = 640
# (top-k, candidate blocks, rows a block, index heads, index head dim)
INDEXER_SHAPE = (ip.TOPK, ip.TOPK_BLOCKS, ip.BLOCK_ROWS, ip.HEADS, ip.DIM)


# DP attention ranks the standalone indexer serves (rank-local, world 1): the
# layers' widths (``SUPPORTED_DPA``) and DP4, whose steps run the native layers
STANDALONE_DPA = (2, 4, 8)


def indexer_enabled(index_fp4, *, dp_ranks=0):
    """On by default for the FP4 index cache, without DP attention or over
    ``STANDALONE_DPA`` ranks; ``ATOM_DSV41_MONO_INDEXER=0`` turns it off. The
    TP sizes are ``config_refusal``'s (``SUPPORTED_TP``)."""
    return (
        index_fp4
        and envs.ATOM_DSV41_MONO_INDEXER
        and (not dp_ranks or dp_ranks in STANDALONE_DPA)
    )


def config_refusal(atom_config, *, supported_dpa=SUPPORTED_DPA) -> str | None:
    """Why this deployment cannot use V4.1 mono decode at all, or None: the
    premises its two paths share, ATOM's kernels (``atom_refusal``) and the
    high-interactivity monokernels (``hi_gate``, which checks its own);
    ``supported_dpa``: the DP attention widths admitted (the standalone
    indexer's native-layer route takes more than the layers do)."""
    spec = atom_config.speculative_config
    method = None if spec is None else spec.method
    hf = atom_config.hf_config
    checks = [(envs.ATOM_MONO_ENABLE, "switched off")]
    # the shared refusals but the one of a runner that takes rollout weight
    # updates: the mono path registers what it derives from the weights and
    # audits its weight pointers at bind (``weight_refresh``), so such a runner
    # is refused there, by a path whose audit fails, not here
    checks += (
        common_refusals(
            atom_config, Dims, SUPPORTED_TP, supported_dpa, refuse_weight_updates=False
        )
        + fixed_grid_refusals(atom_config)
        + [
            # the kernels read the native 32x32 FP8 dense weights
            (not hf.fp4ptpc, "an FP4PTPC checkpoint's per-channel FP8 linears"),
            (not envs.ATOM_NATIVE_GROUP32_BF16, "ATOM_NATIVE_GROUP32_BF16"),
            # and the native FP4 routed experts
            (
                getattr(hf, "expert_dtype", "fp4") == "fp4",
                f"{getattr(hf, 'expert_dtype', None)} routed experts",
            ),
            # the mono MoE routes in its kernel and records no routed experts
            (
                not getattr(atom_config, "enable_return_routed_experts", False),
                "routed experts are returned",
            ),
            # the kernels compute the adapted projections from the base weights
            # alone, never reading an adapter
            (getattr(atom_config, "lora_config", None) is None, "LoRA adapters"),
            (
                atom_config.kv_cache_dtype in ("bf16", "fp8"),
                f"kv cache {atom_config.kv_cache_dtype}",
            ),
            (
                atom_config.index_cache_dtype in ("fp8", "fp4"),
                f"index cache {atom_config.index_cache_dtype}",
            ),
            # no drafter, or DSpark, whose aux taps the kernels write: another
            # drafter's hooks on the target layers would never fire under mono
            (method == "dspark" or spec is None, f"speculative method {method}"),
            # a side-stream compressor would run beside the persistent kernels and
            # contend for their CUs
            (envs.ATOM_DSV41_SIDE_STREAMS == 0, "ATOM_DSV41_SIDE_STREAMS"),
            # EPLB on decode load counts every decode step's routed experts; the
            # mono MoE (either path) routes in its kernel and records none, so the
            # steps it serves would commit empty load and the learned placement
            # would never see them
            (
                not (atom_config.eplb_enable and envs.ATOM_EPLB_DECODE_STATS),
                (
                    "EPLB decode statistics (ATOM_EPLB_DECODE_STATS: the mono MoE "
                    "records no expert load)"
                ),
            ),
            # EPLB on the draft's MoE layers moves the draft's experts between
            # slots; the mono draft MoE routes to them in load order
            (
                not (
                    atom_config.eplb_enable
                    and atom_config.eplb_config.include_draft_layers
                ),
                "EPLB on the draft's MoE layers (eplb include_draft_layers)",
            ),
            # a runner that takes weight updates also sleeps: unless the weights
            # and the KV pool stay resident (with graphs), a sleep reallocates
            # both under the addresses the mono launches hold
            (
                not _takes_weight_updates(atom_config)
                or (
                    getattr(atom_config, "sleep_keeps_memory_resident", False)
                    and not getattr(atom_config, "enforce_eager", True)
                ),
                (
                    "rollout weight updates without sleep_keeps_memory_resident "
                    "and CUDA graphs (enforce_eager off): a sleep would move the "
                    "weights and the KV pool mono binds"
                ),
            ),
        ]
    )
    return first_refusal(checks)


def atom_refusal(atom_config) -> str | None:
    """Why ATOM's mono kernels cannot serve this deployment, or None: their
    own constraints, read from the configuration (what the loaded layers
    decide the runner refuses as it binds)."""
    spec = atom_config.speculative_config
    dspark = spec is not None and spec.method == "dspark"
    hf = atom_config.hf_config
    keys = hf.sliding_window + hf.index_topk
    checks = [
        # layer 0's seam reads the embedding unexpanded (``embed_in``), which
        # an Engram layer would have to see as the hc streams first
        (0 not in hf.engram_layer_ids, "an Engram layer 0"),
        (
            keys <= ATTENTION_KEYS_MAX,
            f"{keys} attention keys a token > {ATTENTION_KEYS_MAX}",
        ),
        # the indexer kernels' constants (``atom/mono/dsa_indexer/plan.py``)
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
        # ratio's FULL rows never split over the ranks (``dsa_indexer.plan.splits``)
        (
            hf.candidate_source_layer_id < 0
            or not ip.splits(
                atom_config.tensor_parallel_size,
                hf.compress_ratios[hf.candidate_source_layer_id],
            ),
            "a candidate producer at a ratio whose rows split",
        ),
        # a request's verify (its anchor and drafted tokens) fits one step
        (
            not dspark or spec.num_speculative_tokens + 1 <= MAX_ROWS,
            f"a verify of more than {MAX_ROWS} rows",
        ),
        # EPLB's placement reaches the MoE kernel as its router's gate rows in
        # slot order (``eplb_gate``): a permutation, so no expert in two slots
        (
            not atom_config.eplb_enable
            or atom_config.eplb_config.num_redundant_experts == 0,
            "EPLB with redundant experts",
        ),
        # MegaMoE's routed experts are its own copies (``build_mega_weights``,
        # its parameters released), which a rollout sync does not rewrite: the
        # mono MoE would read them stale (``weights.routed_expert_copies``)
        (
            atom_config.moe_backend != "mega" or not _takes_weight_updates(atom_config),
            "MegaMoE's routed expert copies under rollout weight updates",
        ),
    ]
    return first_refusal(checks)
