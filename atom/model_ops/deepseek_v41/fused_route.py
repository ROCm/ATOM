# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""V4.1 router logits to dispatch-space routes in one launch.

After the gate GEMM, a V4.1 MoE layer routes in up to three launches:

  1. aiter `topk_gating` (sqrtsoftplus scores, selection-only bias, top-k,
     renormalize, `routed_scaling_factor`, pad rows routed to -1),
  2. `eplb_map_and_record_fused` on the layers EPLB places (logical ->
     physical, expert-load record),
  3. `remap_topk_to_dispatch` (routed ids widened past the per-rank shared
     slots, this rank's shared column appended), only where the shared
     expert is pinned on every rank (`SharedExpertMode.LOCAL_REPLICA`). With
     no shared expert in the routed call (the 48-routed-experts-a-rank
     layout, the shared expert run on its own) the ids stay physical.

`_fused_route_kernel` runs them all, one program a row, and writes the
`[rows, top_k + num_shared]` weights and ids the experts read. Each step is a
row helper the separate kernels run too (`triton_mm_topk._route_scores` and
`_v4_topk`, `eplb._eplb_map_ids`, `shared_expert_dispatch._to_dispatch_ids`);
ids, weights and load counts are bit for bit those of the three launches
(tests/gpu/model_ops/test_fused_route.py).

V4.1 only: 384 experts, in the tie order of aiter's wave64 kernel.
`FusedRoute.for_layer` builds one where the layer's routing is the one the
kernel implements, with the bias and scaling factor its owner routes by;
`__call__` returns None for a step it does not take (more than `MAX_ROWS` rows,
the owner's routing not plain, other logits), which then routes the usual way.
The routes are placed: `FusedMoE._route` takes them only where no gather moves
the rows before the experts.
"""

from collections.abc import Callable

import torch

try:
    import triton
    import triton.language as tl

    from atom.model_ops.eplb import _eplb_map_ids
    from atom.model_ops.fused_moe.shared_expert_dispatch import _to_dispatch_ids
    from atom.model_ops.triton_mm_topk import _route_scores, _v4_topk

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only builds
    _HAS_TRITON = False

# Decode widths: one program a row. Past 128 rows the per-row expert-load
# atomics (hot experts queue on them) cost more than the separate launches,
# whose record histograms a block first; a wider step keeps those.
MAX_ROWS = 128
# Widest row (top_k + shared) the kernel takes.
_MAX_WIDTH = 8
# The expert count whose aiter tie order (topk_gating_kernel_opt: six experts
# a lane, sort_network_desc<6>) the kernel reproduces, as triton_mm_topk's
# V4_TIES does.
_EXPERTS = 384


def _next_power_of_2(n: int) -> int:
    """`triton.next_power_of_2`, without Triton."""
    return 1 << (n - 1).bit_length()


if _HAS_TRITON:

    @triton.jit
    def _fused_route_kernel(
        logits_ptr,  # [rows, N] router logits
        bias_ptr,  # [N] fp32 selection-only bias
        num_valid_ptr,  # [1] the pass's real row count (HAS_NUM_VALID only)
        out_w_ptr,  # [rows, TOP_K + NUM_SHARED] fp32
        out_ids_ptr,  # [rows, TOP_K + NUM_SHARED] int32, dispatch space
        rows,
        routed_scale,
        num_routed_physical,
        routed_per_rank,
        shared_base,
        shared_weight,
        dispatch_ptr,  # [num_logical] (MAP only), see eplb._eplb_map_ids
        l2p_ptr,  # [num_logical * R] (MAP only)
        cnt_ptr,  # [num_logical] (MAP only)
        load_ptr,  # [num_physical] int32 (RECORD only)
        num_logical,
        id_delta,
        num_physical,
        R,
        dp_size,
        dp_rank,
        record_on_ptr,  # [1] int32: record only while != 0 (RECORD_GATED only)
        N: tl.constexpr,
        NP: tl.constexpr,  # next_pow2(N) (512 for the 384 experts)
        TOP_K: tl.constexpr,
        NUM_SHARED: tl.constexpr,
        OUT_P: tl.constexpr,  # next_pow2(TOP_K + NUM_SHARED)
        HAS_NUM_VALID: tl.constexpr,
        MAP: tl.constexpr,
        RECORD: tl.constexpr,
        RECORD_GATED: tl.constexpr,
    ):
        row = tl.program_id(0)
        e = tl.arange(0, NP)
        emask = e < N
        cols = tl.arange(0, OUT_P)
        width = TOP_K + NUM_SHARED
        if HAS_NUM_VALID:
            num_valid = tl.load(num_valid_ptr)
        else:
            num_valid = rows
        pad = row >= num_valid

        # 1. topk_gating, as aiter computes it (`_route_scores`, `_v4_topk`).
        x = tl.load(logits_ptr + row * N + e, mask=emask, other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + e, mask=emask, other=0.0).to(tl.float32)
        val, orig = _route_scores(x, bias, emask)
        ids, ws, ssum = _v4_topk(val, orig, emask, e, cols, TOP_K)
        ws = ws * tl.div_rn(routed_scale, tl.maximum(ssum, 1e-20))

        # 2. EPLB, as eplb._eplb_route_kernel. A pad row routes to -1
        # throughout, which the map keeps and the record skips.
        is_routed = cols < TOP_K
        lid = tl.where(pad | ~is_routed, -1, ids).to(tl.int64)
        phys = lid
        if MAP:
            phys = _eplb_map_ids(
                lid,
                row,
                is_routed,
                dispatch_ptr,
                l2p_ptr,
                cnt_ptr,
                num_logical,
                id_delta,
                R,
                dp_size,
                dp_rank,
            )
        if RECORD:
            record_on = 1
            if RECORD_GATED:
                # Off once EPLB is frozen (`ExpertLoadMonitor.set_recording`).
                record_on = tl.load(record_on_ptr)
            # A plain count: nothing in this launch reads it back, so no
            # ordering (the default acq_rel would fence the stores below).
            rec = is_routed & (phys >= 0) & (phys < num_physical) & (record_on != 0)
            tl.atomic_add(
                load_ptr + tl.where(rec, phys, 0),
                tl.full((OUT_P,), 1, tl.int32),
                mask=rec,
                sem="relaxed",
            )

        # 3. remap_topk_to_dispatch: routed physical ids past each rank's
        # shared slots, this rank's shared columns after them. No shared
        # expert in the call: the physical ids as they are.
        if NUM_SHARED > 0:
            disp = _to_dispatch_ids(
                phys, num_routed_physical, routed_per_rank, NUM_SHARED
            )
            out_id = tl.where(is_routed, disp, shared_base + (cols - TOP_K))
            out_w = tl.where(is_routed, ws, shared_weight)
        else:
            out_id = phys
            out_w = ws
        out_id = tl.where(pad, -1, out_id)
        out_w = tl.where(pad, 0.0, out_w)
        smask = cols < width
        tl.store(out_ids_ptr + row * width + cols, out_id.to(tl.int32), mask=smask)
        tl.store(out_w_ptr + row * width + cols, out_w, mask=smask)


def _is_gfx9() -> bool:
    from aiter.jit.utils.chip_info import get_gfx

    return get_gfx().startswith("gfx9")


def unsupported_reason(layer) -> str | None:
    """Why `layer`'s routing is not the one `_fused_route_kernel` implements,
    or None. Static: the layer's configuration only."""
    from atom.model_ops.moe import Mxfp4MoEMethod

    layout = layer.expert_layout
    checks = (
        ("triton", lambda: _HAS_TRITON),
        # Steps 2-3 are `Mxfp4MoEMethod.place_experts`. The method's FlyDSL
        # HERD routing never takes these layers: HERD is gfx1250-only (this
        # kernel is gfx9-only, below) and refuses a `custom_routing_function`,
        # which V4.1 routes by.
        ("mxfp4 method", lambda: isinstance(layer.quant_method, Mxfp4MoEMethod)),
        # Steps 2-3 are `place_experts` where the shared expert is pinned on
        # every rank (LOCAL_REPLICA, dispatch remap) or not in the routed
        # call at all (no remap).
        (
            "local replica or no shared",
            lambda: not layout.shared_is_routed
            and (layout.uses_dispatch_remap or layer.num_fused_shared_experts == 0),
        ),
        ("no redundant experts", lambda: layout.num_redundant == 0),
        ("sqrtsoftplus", lambda: layer.scoring_func == "sqrtsoftplus"),
        ("renormalize", lambda: bool(layer.renormalize)),
        ("no grouped top-k", lambda: not layer.use_grouped_topk),
        ("no balance logits", lambda: layer.balance_router_logits is None),
        ("no router weight on input", lambda: not layer.apply_router_weight_on_input),
        (
            "width",
            lambda: layer.top_k + layer.num_fused_shared_experts <= _MAX_WIDTH,
        ),
        ("experts", lambda: layout.num_routed == _EXPERTS),
        # aiter's tie order above is its wave64 kernel's.
        ("gfx9", _is_gfx9),
    )
    for name, ok in checks:
        if not ok():
            return name
    return None


class FusedRoute:
    """`layer`'s routes for a step in one launch, routed as its owner routes
    them: by `bias` (the owner's selection bias) and `routed_scaling_factor`.
    `applies`: whether the owner's routing is the plain one this step (e.g.
    no image rows)."""

    def __init__(
        self,
        layer,
        bias: torch.Tensor,
        routed_scaling_factor: float,
        applies: Callable[[], bool] | None = None,
    ):
        self.layer = layer
        self.bias = bias
        self.routed_scale = float(routed_scaling_factor)
        self.applies = applies
        # The layer's routing shape is static: read it once, not every step.
        layout = layer.expert_layout
        self.num_experts = int(layout.num_routed)
        self.top_k = int(layer.top_k)
        self.num_shared = int(layer.num_fused_shared_experts)
        self.width = self.top_k + self.num_shared
        self.experts_p2 = _next_power_of_2(self.num_experts)
        self.width_p2 = _next_power_of_2(self.width)
        self.num_routed_physical = int(layout.num_routed_physical)
        if self.num_shared:
            self.routed_per_rank = int(layout.routed_physical_per_rank)
            self.shared_base = int(layer.shared_dispatch_base)
            self.shared_weight = float(layer.shared_expert_weight)
        else:
            self.routed_per_rank, self.shared_base, self.shared_weight = 1, 0, 0.0

    @classmethod
    def for_layer(
        cls,
        layer,
        bias: torch.Tensor | None,
        routed_scaling_factor: float,
        applies: Callable[[], bool] | None = None,
    ) -> "FusedRoute | None":
        """One where `layer`'s routing is the kernel's and its owner routes by
        a bias, else None."""
        if bias is None or unsupported_reason(layer) is not None:
            return None
        return cls(layer, bias, routed_scaling_factor, applies)

    def runs(self, router_logits: torch.Tensor) -> bool:
        return (
            router_logits.dim() == 2
            and 1 <= router_logits.shape[0] <= MAX_ROWS
            and router_logits.shape[1] == self.num_experts
            and router_logits.dtype in (torch.bfloat16, torch.float32)
            and self.bias.dtype == torch.float32
            and router_logits.is_cuda
            and (self.applies is None or self.applies())
        )

    def __call__(
        self, router_logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """`(weights, ids)` in dispatch space, or None where `runs` refuses."""
        if not self.runs(router_logits):
            return None
        from atom.model_ops.eplb import _replica_spread, eplb_route_tables
        from atom.utils.forward_context import pass_scheduled_tokens_gpu

        logits = router_logits.contiguous()
        rows = logits.shape[0]
        device = logits.device
        out_w = torch.empty((rows, self.width), dtype=torch.float32, device=device)
        out_ids = torch.empty((rows, self.width), dtype=torch.int32, device=device)
        num_valid = pass_scheduled_tokens_gpu(rows)
        tables = eplb_route_tables(self.layer, device)
        dp_size, dp_rank = _replica_spread(False)
        _fused_route_kernel[(rows,)](
            logits,
            self.bias,
            num_valid if num_valid is not None else logits,
            out_w,
            out_ids,
            rows,
            self.routed_scale,
            self.num_routed_physical,
            self.routed_per_rank,
            self.shared_base,
            self.shared_weight,
            tables.dispatch if tables else None,
            tables.l2p if tables else None,
            tables.cnt if tables else None,
            tables.load if tables else None,
            tables.num_logical if tables else 0,
            tables.id_delta if tables else 0,
            tables.num_physical if tables else 0,
            tables.num_replicas if tables else 1,
            int(dp_size),
            int(dp_rank),
            tables.record_on if tables else None,
            N=self.num_experts,
            NP=self.experts_p2,
            TOP_K=self.top_k,
            NUM_SHARED=self.num_shared,
            OUT_P=self.width_p2,
            HAS_NUM_VALID=num_valid is not None,
            MAP=tables is not None,
            RECORD=tables is not None and tables.load is not None,
            num_warps=1,
        )
        return out_w, out_ids
