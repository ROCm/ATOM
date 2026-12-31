# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

from functools import lru_cache

import torch
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.config import get_current_atom_config
from atom.model_ops.fused_moe.expert_layout import SharedExpertMode
from atom.model_ops.fused_moe.gathered_shared_ids import copy_shared_expert_ids_
from atom.model_ops.triton_topk_softmax import triton_topk_softmax
from atom.model_ops.utils import _has_module
from atom.quant_spec import (
    fuses_mxfp8_shared_into_mxfp4,
    fuses_ptpc_shared_into_online_ptpc,
)
from atom.utils import envs
from atom.utils.custom_register import direct_register_custom_op
from atom.utils.forward_context import get_forward_context


def is_rocm_aiter_fusion_shared_expert_enabled_for_quant_config(
    quant_config,
    shared_expert_prefix: str | None = None,
    routed_expert_prefix: str | None = None,
) -> bool:
    config = get_current_atom_config()
    if quant_config is None:
        quant_config = config.quant_config

    dp_size = config.parallel_config.data_parallel_size
    # Shared-expert fusion is incompatible with the flattened DP x TP MoE-EP
    # layout (set by the vLLM plugin under DP+EP); disable it there.
    if dp_size > 1 and config.moe_ep_flatten_tp_across_dp:
        return False
    # Only the selected MoRI transport needs this switch. EP runs on it
    # whenever it exchanges tokens across DP ranks, with or without DP
    # attention (``FusedMoEParallelConfig.use_mori_kernels``). The TP fusion is
    # a different mechanism, and an explicitly selected RCCL/none backend must
    # not be inferred from the mere presence of the ``mori`` Python package.
    # On a layer EPLB places, the shared expert is an ordinary routed expert.
    # Otherwise it is a LOCAL_REPLICA, fused when the env asks and the
    # selected dispatch takes its rows; under EPLB, FusedMoE checks a layer
    # EPLB does not place against the dispatch.
    requested_all2all = getattr(config, "moe_all2all_backend", "auto")
    mori_selected = (
        requested_all2all in {"auto", "mori"}
        and not envs.ATOM_DISABLE_MORI_EP
        and _has_module("mori")
    )
    if (
        dp_size > 1
        and mori_selected
        and config.enable_expert_parallel
        and not config.eplb_enable
        and not (
            envs.ATOM_FUSE_SHARED_EXPERT
            and _dispatch_accepts_local_replica_shared_expert()
        )
    ):
        return False

    if quant_config is not None and shared_expert_prefix is not None:
        shared_spec = quant_config.get_layer_quant_config(
            shared_expert_prefix,
            check_children=True,
        )
        routed_spec = (
            quant_config.get_layer_quant_config(
                routed_expert_prefix,
                check_children=True,
            )
            if routed_expert_prefix is not None
            else quant_config.global_quant_config
        )
        return (
            (
                shared_spec.quant_dtype == routed_spec.quant_dtype
                and shared_spec.quant_type == routed_spec.quant_type
                and shared_spec.is_dynamic == routed_spec.is_dynamic
            )
            or fuses_mxfp8_shared_into_mxfp4(shared_spec, routed_spec)
            or (
                routed_expert_prefix is not None
                # The FP8 online method has no all2all shared-expert dispatch.
                and not (dp_size > 1 and config.enable_expert_parallel)
                and fuses_ptpc_shared_into_online_ptpc(
                    quant_config, routed_expert_prefix, shared_spec, routed_spec
                )
            )
        )

    # Resolve actual dtypes for shared experts vs routed experts.
    # Find a representative shared expert entry from the exclude list to
    # get its resolved dtype, then compare against the global quant spec
    # (which represents the dtype of non-excluded routed experts).
    # We cannot use a fixed probe prefix because the exclude list format
    # changes after remap_layer_name (native vs plugin mode, packed_modules
    # remap). Instead, pick the first exclude entry that mentions
    # "shared_expert" and resolve its dtype via get_layer_quant_config.
    exclude_layers = quant_config.exclude_layers or []
    for entry in exclude_layers:
        if "shared_experts" in entry or "shared_expert" in entry:
            shared_spec = quant_config.get_layer_quant_config(entry)
            # Compare shared expert dtype against the global (routed) dtype.
            # If they differ, shared experts cannot be fused into the MoE
            # kernel (e.g. shared experts are BF16 while routed are FP4).
            if shared_spec.quant_dtype != quant_config.quant_dtype:
                return False
            break

    return True


def _dispatch_accepts_local_replica_shared_expert() -> bool:
    """Whether the selected EP dispatch (MoRI's: the gate asks only there)
    takes LOCAL_REPLICA shared-expert rows. The transport answers, imported on
    that path only."""
    from atom.model_ops.fused_moe.mori_prepare_finalize import (
        accepts_local_replica_shared_expert,
    )

    return accepts_local_replica_shared_expert()


@torch_compile_guard()
def is_rocm_aiter_fusion_shared_expert_enabled(
    shared_expert_prefix: str | None = None,
    routed_expert_prefix: str | None = None,
) -> bool:
    config = get_current_atom_config()
    return is_rocm_aiter_fusion_shared_expert_enabled_for_quant_config(
        config.quant_config,
        shared_expert_prefix=shared_expert_prefix,
        routed_expert_prefix=routed_expert_prefix,
    )


def is_rocm_aiter_fuse_routed_scaling_factor():
    return True


# The prefilled top-k buffers of fused shared experts, one per routing layout
# (`topk_meta_layout`): every MoE layer of a layout reuses its layout's. One
# process can build two layouts, a target and its speculative draft with fewer
# routed experts and a smaller top-k. With a single buffer the draft's replaced
# the target's, and the target then routed into the draft's columns and
# shared-expert ids.
_topk_meta_by_layout: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
# The buffer built last, for a reader that knows no layout. A test may set it
# in place of `init_aiter_topK_meta_data`; it then serves every layout.
aiter_topK_meta_data = None


def topk_meta_layout(
    n_routed_experts: int, n_shared_experts: int, top_k: int
) -> tuple[int, int, int]:
    """The key of a routing layout's prefilled buffer: the shared columns
    follow `top_k` and hold the ids from `n_routed_experts` on."""
    return (n_routed_experts, n_shared_experts, top_k)


def init_aiter_topK_meta_data(
    n_routed_experts: int,
    n_shared_experts: int,
    top_k: int,
    tp_rank: int,
    tp_size: int,
    shared_experts_score: float = 1.0,
    max_num_tokens: int = 32768,
    is_EP: bool = False,
):
    """Build (once per set of arguments) the prefilled buffer of a layout and
    make it that layout's; a layout built before keeps its own."""
    global aiter_topK_meta_data
    data = _build_topk_meta_data(
        n_routed_experts,
        n_shared_experts,
        top_k,
        tp_rank,
        tp_size,
        shared_experts_score,
        max_num_tokens,
        is_EP,
    )
    _topk_meta_by_layout[
        topk_meta_layout(n_routed_experts, n_shared_experts, top_k)
    ] = data
    aiter_topK_meta_data = data


def _init_aiter_topK_meta_data_uncached(
    n_routed_experts: int,
    n_shared_experts: int,
    top_k: int,
    tp_rank: int,
    tp_size: int,
    shared_experts_score: float = 1.0,
    max_num_tokens: int = 32768,
    is_EP: bool = False,
):
    """Uncached variant of `init_aiter_topK_meta_data`: rebuilds the layout's
    buffers bypassing `_build_topk_meta_data`'s LRU cache."""
    global aiter_topK_meta_data
    data = _build_topk_meta_data.__wrapped__(
        n_routed_experts,
        n_shared_experts,
        top_k,
        tp_rank,
        tp_size,
        shared_experts_score,
        max_num_tokens,
        is_EP,
    )
    _topk_meta_by_layout[
        topk_meta_layout(n_routed_experts, n_shared_experts, top_k)
    ] = data
    aiter_topK_meta_data = data


def _clear_topk_meta_data() -> None:
    _build_topk_meta_data.cache_clear()
    _topk_meta_by_layout.clear()


init_aiter_topK_meta_data.cache_clear = _clear_topk_meta_data
init_aiter_topK_meta_data.__wrapped__ = _init_aiter_topK_meta_data_uncached


@lru_cache
def _build_topk_meta_data(
    n_routed_experts: int,
    n_shared_experts: int,
    top_k: int,
    tp_rank: int,
    tp_size: int,
    shared_experts_score: float,
    max_num_tokens: int,
    is_EP: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    fake_expertid = n_routed_experts + n_shared_experts

    # all layers of this layout reuse the same buffer
    total_topk_ids = torch.empty(
        (max_num_tokens, top_k + n_shared_experts + is_EP),
        dtype=torch.int32,
        device="cuda",
    )
    _, s_topk_ids = torch.split(
        total_topk_ids, [top_k, n_shared_experts + is_EP], dim=1
    )
    shared_expert_ids = [n_routed_experts + i for i in range(n_shared_experts + is_EP)]
    if is_EP:
        s_topk_ids_list = [
            [fake_expertid] * (n_shared_experts + is_EP)
        ] * max_num_tokens
        for i in range(tp_rank, max_num_tokens, tp_size):
            s_topk_ids_list[i] = shared_expert_ids
    else:
        s_topk_ids_list = [range(n_routed_experts, fake_expertid)] * max_num_tokens
    s_topk_ids[:] = torch.tensor(s_topk_ids_list, dtype=torch.int32, device="cuda")

    total_topk_weights = torch.empty(
        (max_num_tokens, top_k + n_shared_experts + is_EP),
        dtype=torch.float32,
        device="cuda",
    )
    _, s_topk_weights = torch.split(
        total_topk_weights, [top_k, n_shared_experts + is_EP], dim=1
    )
    s_topk_weights.fill_(shared_experts_score)
    return total_topk_weights, total_topk_ids


def topk_meta_data(
    layout: tuple[int, int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The prefilled buffer of `layout` (`topk_meta_layout`). Where several
    layouts are built, one that is not is an error rather than another
    layout's buffer. With no layout given, or at most one built (as before
    layouts had a buffer each; a test may set the buffer itself),
    `aiter_topK_meta_data`."""
    if layout is not None and len(_topk_meta_by_layout) > 1:
        data = _topk_meta_by_layout.get(layout)
        assert data is not None, (
            f"AITER topK meta data is not initialized for the routing layout "
            f"{layout} (routed experts, fused shared experts, top-k)."
        )
        return data
    assert aiter_topK_meta_data is not None, (
        "AITER topK meta data is not initialized. "
        "Please ensure that init_aiter_topK_meta_data is called before this function."
    )
    return aiter_topK_meta_data


def topk_meta_rows(
    num_rows: int, layout: tuple[int, int, int] | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """This pass's `num_rows` rows of `layout`'s prefilled buffer
    (`topk_meta_data`; routed columns first, the shared ones after). A TBO
    micro-batch takes the rows at its own offset in the whole forward, so two
    micro-batches in flight never write the same rows."""
    total_topk_weights, total_topk_ids = topk_meta_data(layout)
    context = get_forward_context().context
    start = context.ubatch_token_offset if context is not None else 0
    assert total_topk_weights.shape[0] >= start + num_rows, (
        f"AITER topK meta data support {total_topk_weights.shape[0]} tokens which "
        f"is determined by max_num_batched_tokens, but got rows "
        f"[{start}, {start + num_rows}) now."
    )
    rows = slice(start, start + num_rows)
    return total_topk_weights[rows], total_topk_ids[rows]


def reassign_gathered_shared_ids(layer, topk_ids: torch.Tensor) -> None:
    """On routed rows a gather moved between ranks, where the layer's routing
    widened in the prefilled shared columns (LEGACY_AITER): give them this
    rank's prefilled ids, in place. The prefill says by row position which
    rows' shared expert this rank runs (under EP every ep_size-th row, from its
    own rank), so the ids must follow a row's position in the gathered batch
    -- as when routing ran after the gather -- not the one it had on the rank
    that routed it. The weights stay: a scored shared column's are the row's
    own. The shared columns are never written after the prefill, so any
    micro-batch may read rows from 0."""
    if layer.expert_layout.mode is not SharedExpertMode.LEGACY_AITER:
        return
    _, total_topk_ids = topk_meta_data(
        topk_meta_layout(
            layer.expert_layout.num_routed,
            layer.num_fused_shared_experts,
            layer.top_k,
        )
    )
    rows = topk_ids.shape[0]
    assert total_topk_ids.shape[0] >= rows, (
        f"AITER topK meta data support {total_topk_ids.shape[0]} tokens, "
        f"but {rows} rows were gathered."
    )
    top_k = layer.top_k
    # The routed columns mark padded and DP-dummy rows with -1. Copy shared
    # IDs only onto valid rows so reassignment does not reactivate padding.
    copy_shared_expert_ids_(topk_ids, total_topk_ids[:rows, top_k:], top_k)


# Rows per CU up to which `triton_topk_softmax` is faster than AITER's
# `topk_softmax`, measured on gfx950.
TRITON_TOPK_SOFTMAX_MAX_ROWS_PER_CU = {"gfx950": 20}
# gfx942, 80 CUs, M <= 64; BF16/FP16/FP32 measured at E32/K4/S0,
# E128/K8/S1, E512/K10/S1 and E512/K32/S8. Larger target-specific
# cutoffs do not establish a general rows-per-CU scaling rule.
TRITON_TOPK_SOFTMAX_MAX_ROWS = {"gfx942": {80: 64}}


@lru_cache
def triton_topk_softmax_rows(
    num_experts: int,
    topk: int,
    renormalize: bool,
    num_fused_shared_experts: int = 0,
    fused_shared_experts_scoring_func: str | None = None,
) -> int | None:
    """The most rows a `rocm_aiter_topk_softmax` launch of this routing runs
    `triton_topk_softmax` for; None: always AITER. The shapes are those of
    AITER's fused `topkGatingSoftmax` from top-4 up (at top-1 / top-2 Triton is
    slower near the cutoff) and from 32 experts, the fewest measured for speed.
    On gfx942, renormalized routing uses a measured absolute row table keyed
    by the effective CU count: up to 64 rows at 80 CUs. Other CU counts retain
    AITER until measured; geometry-specific higher cutoffs are not generalized.
    Under RapidServe's CU masks it counts the smallest stream's CUs.
    `get_cu_num()` ignores an `HSA_CU_MASK` set outside ATOM; set `CU_NUM`
    then."""
    scoring_func = fused_shared_experts_scoring_func
    num_shared = 0 if scoring_func is None else num_fused_shared_experts
    if not (
        scoring_func in (None, "sigmoid")
        and 32 <= num_experts <= 512
        and num_experts & (num_experts - 1) == 0
        and 4 <= topk <= 32
        and num_shared in (0, 1, 2, 4, 8)
    ):
        return None
    arch = get_gfx_runtime()
    per_cu = TRITON_TOPK_SOFTMAX_MAX_ROWS_PER_CU.get(arch)
    absolute = TRITON_TOPK_SOFTMAX_MAX_ROWS.get(arch)
    if per_cu is None and (absolute is None or not renormalize):
        return None
    cus = get_cu_num()
    config = get_current_atom_config()
    if config.enable_rapidserve and config.disagg_constrained:
        # model_runner imports this module. To move to atom/config.py:
        # https://github.com/ROCm/ATOM/issues/2863
        from atom.model_engine.model_runner import RapidServeModelRunner

        # A prefill stream gets fraction f of the CUs, its decode stream the rest.
        fractions = RapidServeModelRunner._CU_POOL_FRACTIONS
        cus = round(cus * min(min(f, 1 - f) for f in fractions))
    if per_cu is not None:
        return per_cu * cus
    return absolute.get(cus)


def rocm_aiter_topk_softmax_impl(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_fused_shared_experts: int = 0,
    num_routing_experts: int = 0,
    fused_shared_experts_scoring_func: str | None = None,
    num_valid_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from aiter import topk_softmax

    token = gating_output.shape[0]
    device = gating_output.device
    if num_fused_shared_experts > 0:
        # Scored shared experts have gating columns after the routed ones.
        scored = 0 if fused_shared_experts_scoring_func is None else 1
        layout = topk_meta_layout(
            gating_output.shape[1] - scored * num_fused_shared_experts,
            num_fused_shared_experts,
            topk,
        )
        total_topk_weights, total_topk_ids = topk_meta_rows(token, layout)
        topk_weights = total_topk_weights
        topk_ids = total_topk_ids[:, :topk]
    else:
        topk_ids = torch.empty((token, topk), dtype=torch.int32, device=device)
        topk_weights = torch.empty((token, topk), dtype=torch.float32, device=device)
    token_expert_indicies = torch.empty(
        gating_output.shape[0], topk, dtype=torch.int32, device=gating_output.device
    )
    num_scored_shared = (
        0 if fused_shared_experts_scoring_func is None else num_fused_shared_experts
    )
    # Auto-gate: runs Triton for small batches on supported HW.
    # Must call triton_topk_softmax_rows with the original scoring_func
    # (before None→"" conversion) so that None matches properly.
    triton_max_rows = triton_topk_softmax_rows(
        gating_output.shape[1] - num_scored_shared,
        topk,
        renormalize,
        num_scored_shared,
        fused_shared_experts_scoring_func,
    )
    if fused_shared_experts_scoring_func is None:
        fused_shared_experts_scoring_func = ""
        fused_shared_experts_for_kernel = 0
    else:
        fused_shared_experts_for_kernel = num_fused_shared_experts
    if triton_max_rows is not None and token <= triton_max_rows:
        triton_topk_softmax(
            topk_weights,
            topk_ids,
            gating_output,
            fused_shared_experts_for_kernel,
            num_valid_rows,
            renormalize=renormalize,
        )
    else:
        topk_softmax(
            topk_weights,
            topk_ids,
            token_expert_indicies,
            gating_output,
            renormalize,
            fused_shared_experts_for_kernel,
            fused_shared_experts_scoring_func,
            num_valid_rows,
        )
    if num_fused_shared_experts > 0:
        return total_topk_weights, total_topk_ids
    return topk_weights, topk_ids


def rocm_aiter_biased_grouped_topk_impl(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    need_renorm: bool,
    topk: int,
    routed_scaling_factor: float = 1.0,  # mul to topk_weights
    num_fused_shared_experts: int = 0,
    num_valid_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:

    from aiter import biased_grouped_topk

    token = gating_output.shape[0]
    device = gating_output.device
    if num_fused_shared_experts > 0:
        total_topk_weights, total_topk_ids = topk_meta_rows(
            token,
            topk_meta_layout(gating_output.shape[1], num_fused_shared_experts, topk),
        )
        topk_weights = total_topk_weights[:, :topk]
        topk_ids = total_topk_ids[:, :topk]
    else:
        topk_ids = torch.empty((token, topk), dtype=torch.int32, device=device)
        topk_weights = torch.empty((token, topk), dtype=torch.float32, device=device)
    biased_grouped_topk(
        gating_output,
        correction_bias,
        topk_weights,
        topk_ids,
        num_expert_group,
        topk_group,
        need_renorm,
        routed_scaling_factor,
        num_valid_rows,
    )
    if num_fused_shared_experts > 0:
        return total_topk_weights, total_topk_ids
    return topk_weights, topk_ids


def rocm_aiter_biased_grouped_topk_fake(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    need_renorm: bool,
    topk: int,
    routed_scaling_factor: float = 1.0,  # mul to topk_weights
    num_fused_shared_experts: int = 0,
    num_valid_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    token = gating_output.shape[0]
    device = gating_output.device
    if num_fused_shared_experts > 0:
        total_topk_weights, total_topk_ids = topk_meta_data(
            topk_meta_layout(gating_output.shape[1], num_fused_shared_experts, topk)
        )
        total_topk_ids = torch.empty(
            total_topk_ids.shape,
            dtype=torch.int32,
            device=device,
        )
        total_topk_weights = torch.empty(
            total_topk_weights.shape,
            dtype=torch.float32,
            device=device,
        )
        assert total_topk_weights.shape[0] >= token, (
            f"AITER topK meta data support {total_topk_weights.shape[0]} tokens which "
            f"is determined by max_num_batched_tokens, but got {token} tokens now."
        )
        total_topk_weights = total_topk_weights[:token]
        total_topk_ids = total_topk_ids[:token]
        topk_weights, _ = torch.split(
            total_topk_weights, [topk, total_topk_weights.shape[1] - topk], dim=1
        )
        topk_ids, _ = torch.split(
            total_topk_ids, [topk, total_topk_ids.shape[1] - topk], dim=1
        )
    else:
        topk_ids = torch.empty((token, topk), dtype=torch.int32, device=device)
        topk_weights = torch.empty((token, topk), dtype=torch.float32, device=device)
    if num_fused_shared_experts > 0:
        return total_topk_weights, total_topk_ids
    return topk_weights, topk_ids


def rocm_aiter_grouped_topk_impl(
    gating_output: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    need_renorm: bool,
    topk: int,
    scoring_func: str = "softmax",
    routed_scaling_factor: float = 1.0,  # mul to topk_weights
    num_fused_shared_experts: int = 0,
    num_valid_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:

    from aiter import grouped_topk

    token = gating_output.shape[0]
    device = gating_output.device
    if num_fused_shared_experts > 0:
        total_topk_weights, total_topk_ids = topk_meta_rows(
            token,
            topk_meta_layout(gating_output.shape[1], num_fused_shared_experts, topk),
        )
        topk_weights = total_topk_weights[:, :topk]
        topk_ids = total_topk_ids[:, :topk]
    else:
        topk_ids = torch.empty((token, topk), dtype=torch.int32, device=device)
        topk_weights = torch.empty((token, topk), dtype=torch.float32, device=device)
    grouped_topk(
        gating_output,
        topk_weights,
        topk_ids,
        num_expert_group,
        topk_group,
        need_renorm,
        scoring_func == "softmax",
        routed_scaling_factor,
        num_valid_rows,
    )
    if num_fused_shared_experts > 0:
        return total_topk_weights, total_topk_ids
    return topk_weights, topk_ids


def rocm_aiter_grouped_topk_fake(
    gating_output: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    need_renorm: bool,
    topk: int,
    scoring_func: str = "softmax",
    routed_scaling_factor: float = 1.0,  # mul to topk_weights
    num_fused_shared_experts: int = 0,
    num_valid_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    token = gating_output.shape[0]
    device = gating_output.device
    if num_fused_shared_experts > 0:
        total_topk_weights, total_topk_ids = topk_meta_data(
            topk_meta_layout(gating_output.shape[1], num_fused_shared_experts, topk)
        )
        total_topk_ids = torch.empty(
            total_topk_ids.shape,
            dtype=torch.int32,
            device=device,
        )
        total_topk_weights = torch.empty(
            total_topk_weights.shape,
            dtype=torch.float32,
            device=device,
        )
        assert total_topk_weights.shape[0] >= token, (
            f"AITER topK meta data support {total_topk_weights.shape[0]} tokens which "
            f"is determined by max_num_batched_tokens, but got {token} tokens now."
        )
        total_topk_weights = total_topk_weights[:token]
        total_topk_ids = total_topk_ids[:token]
        topk_weights, _ = torch.split(
            total_topk_weights, [topk, total_topk_weights.shape[1] - topk], dim=1
        )
        topk_ids, _ = torch.split(
            total_topk_ids, [topk, total_topk_ids.shape[1] - topk], dim=1
        )
    else:
        topk_ids = torch.empty((token, topk), dtype=torch.int32, device=device)
        topk_weights = torch.empty((token, topk), dtype=torch.float32, device=device)
    if num_fused_shared_experts > 0:
        return total_topk_weights, total_topk_ids
    return topk_weights, topk_ids


def rocm_aiter_topk_softmax(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_fused_shared_experts: int = 0,
    num_routing_experts: int = 0,
    fused_shared_experts_scoring_func: str | None = None,
    num_valid_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    return rocm_aiter_topk_softmax_impl(
        gating_output,
        topk,
        renormalize,
        num_fused_shared_experts,
        num_routing_experts,
        fused_shared_experts_scoring_func,
        num_valid_rows,
    )


direct_register_custom_op(
    op_name="rocm_aiter_biased_grouped_topk_impl",
    op_func=rocm_aiter_biased_grouped_topk_impl,
    mutates_args=[],
    fake_impl=rocm_aiter_biased_grouped_topk_fake,
)

direct_register_custom_op(
    op_name="rocm_aiter_grouped_topk_impl",
    op_func=rocm_aiter_grouped_topk_impl,
    mutates_args=[],
    fake_impl=rocm_aiter_grouped_topk_fake,
)


def rocm_aiter_grouped_topk(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_expert_group: int = 0,
    topk_group: int = 0,
    scoring_func: str = "softmax",
    e_score_correction_bias: torch.Tensor | None = None,
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: float = 1.0,
    num_valid_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if e_score_correction_bias is not None:
        return torch.ops.aiter.rocm_aiter_biased_grouped_topk_impl(
            gating_output,
            e_score_correction_bias,
            num_expert_group,
            topk_group,
            renormalize,
            topk,
            routed_scaling_factor,
            num_fused_shared_experts,
            num_valid_rows,
        )
    else:
        assert scoring_func == "softmax" or scoring_func == "sigmoid"
        return torch.ops.aiter.rocm_aiter_grouped_topk_impl(
            gating_output,
            num_expert_group,
            topk_group,
            renormalize,
            topk,
            scoring_func,
            routed_scaling_factor,
            num_fused_shared_experts,
            num_valid_rows,
        )


def mm_topk(
    ids: torch.Tensor | None,
    gating_output: torch.Tensor,
    bias: torch.Tensor,
    bias_alt: torch.Tensor,
    hash_table: torch.Tensor | None,
    vocab_size: int,
    renormalize: bool,
    scaling: float,
    out_ids: torch.Tensor,
    out_weights: torch.Tensor,
    *,
    image_mask: torch.Tensor | None = None,
    num_valid_rows: torch.Tensor | None = None,
) -> None:
    """Fused two-bias routing from #2149, with an optional explicit image mask.

    V4 uses above-vocabulary IDs and may supply a text hash table. An explicit
    mask replaces sentinel detection; without hashing, IDs/vocabulary are unused.
    Output views may have a wider row stride for fused shared-expert columns.
    Rows at or past `num_valid_rows` route to -1.
    """
    from atom.model_ops.triton_mm_topk import mm_topk_triton

    mm_topk_triton(
        ids,
        gating_output,
        bias,
        bias_alt,
        hash_table,
        vocab_size,
        renormalize,
        scaling,
        out_ids,
        out_weights,
        image_mask=image_mask,
        num_valid_rows=num_valid_rows,
    )
