# SPDX-License-Identifier: Apache-2.0
"""aiter MegaMoEV2 fused EP-MoE integration for ATOM.

``moe_backend="mega"`` replaces the whole EP experts step (dispatch + GEMM1 +
quant + GEMM2 + combine) with aiter's upstream ``MegaMoEV2`` single op
(``aiter.ops.flydsl.kernels.mega_moe``, ROCm/aiter#4439). This retargets the
former out-of-tree FlyDSL ``kernels.mega_moe.MegaMoE`` binding: the kernel now
lives inside aiter, so there is no ``ATOM_FLYDSL_KERNELS_PATH`` and no
``FUSED_MEGA_*`` env var to set.

``MegaFusedExperts`` and the Mega method run one implementation, picked by
``atom.model_ops.moe.mega_impl_for``: MegaMoEV2 (``MegaV2`` here) or, on gfx950
two-node EP16, ``MegaInternode`` (AITER ``MegaMoEInternode``,
``megamoe_internode_experts``). Both keep their operators in this module's
instance cache (``cached_mega_instance``); the rest of this docstring is about
MegaMoEV2.

MegaMoEV2 auto-selects its execution config from the runtime token count and
``max_tok_per_rank`` (MTPR): MTPR<=255 -> low-latency fixed-slot path,
MTPR>=256 -> compact path (``FIXED_SLOT_MAX_MTPR``). MTPR must be a positive
power of two. The configured ``max_num_tokens`` remains the fallback capacity.
For native ATOM EP8 with 48 experts per rank (plus EPLB redundant slots where
AITER fuses that layout), DP-unified forwards with at most 128
padded token rows can use a second, 128-token instance. Target verification
and draft passes use their own token counts, including MTP and graph padding.
MTPR also selects the p2p wire format, so the choice must use group-agreed
metadata, never a rank's local request count. Set ATOM_MEGA_DECODE_FAST_PATH=0
to retain the configured capacity for all forwards.

``MegaMoEV2`` is built with ``routed=True`` and gets the DP-group max rows of
each step (``_max_tokens_hint``), from which AITER (ROCm/aiter#7788 and later)
picks the staged, small-input or large-input route on the layouts its fused
kernels support. The large-input route holds one protocol slot per layer id
up to the largest one of the Mega MoE layers built, target and draft
(``_mega_layer_slots``), selected by the layer's ``layer_id``. When the main
instance's small-input route covers the decode capacity, the decode instance is
not built: the main instance already routes those steps to the same kernel.

Weight prep uses aiter's own shuffles (``aiter.ops.shuffle``):
  w1/w1_scale: ``shuffle_weight_a16w4(., 16, gate_up=True)`` /
               ``shuffle_scale_a16w4(., E, gate_up=True)``  (g1u1 interleave)
  w2/w2_scale: ``shuffle_weight_a16w4(., 16, gate_up=False)`` /
               ``shuffle_scale_a16w4(., E, gate_up=False)``
Shuffled tensors stay expert-major + contiguous, so EPLB can migrate their
expert-major views in place.

A target layer whose shared expert runs apart (DeepSeek-V4.1's MXFP8 one, not
fused into the routed experts) can hand it to the routed call
(``attach_mega_shared_expert``): with ``shared_in`` (ROCm/aiter#8878) AITER
computes it inside the small-input kernel, or (large-input route) runs its
dense FP8 chain first and lets the combine add the routed result to it, and
otherwise runs it dense on the caller's stream; the call returns
``routed + shared``. A caller that already has the MXFP8 pair of the layer's
input (V4.1's FFN seam writes it with the norm) passes it through
``moe_forward_shared_mxfp8``, and the shared expert reads it instead of
quantizing the rows.

Memory: MegaMoEV2 instances are shared across all MoE layers (process-level
cache keyed by shape/quant/mtpr); the capacities are built in the same order
on all ranks before capture. Per-layer weights are swapped in before forward
(``_s1_w1`` / ``_s1_w1_scale`` / ``w2`` / ``w2_scale`` are runtime pointer args,
not baked into the kernel).
"""

from __future__ import annotations

import functools
import logging
import os
from typing import NamedTuple

import torch

from atom.plugin import is_plugin_mode
from atom.utils import envs

logger = logging.getLogger("atom")

_MEGA_CACHE: dict = {}
_MEGA_ROUTE_ROWS: dict[tuple[torch.device, int], torch.Tensor] = {}
_MEGA_BUILD_DBG = False
_MEGA_DECODE_MTPRS = (128, 256, 512, 1024)
_MEGA_DECODE_MTPR = envs.ATOM_MEGA_DECODE_MTPR
if _MEGA_DECODE_MTPR not in _MEGA_DECODE_MTPRS:
    raise ValueError(
        f"ATOM_MEGA_DECODE_MTPR must be one of {_MEGA_DECODE_MTPRS}, "
        f"got {_MEGA_DECODE_MTPR}"
    )
_MEGA_CAPACITY_LOGGED: set[tuple[bool, int, int]] = set()
# Layer ids of the MoE layers built with the Mega method (register_mega_layer),
# and the prefixes of those built without one.
_MEGA_LAYER_IDS: set[int] = set()
_MEGA_LAYERS_WITHOUT_ID: list[str] = []


def _os_env(k):
    return os.environ.get(k, "<unset>")


def _select_decode_mtpr_rows(rows: int, mtpr: int) -> int:
    """The MTPR a unified decode step of ``rows`` rows this rank selects:
    the rule behind both `_select_decode_mtpr`'s live context read and
    `MegaFusedExperts.decode_m_tile`'s hypothetical row count."""
    if 0 < rows <= _MEGA_DECODE_MTPR:
        return _MEGA_DECODE_MTPR
    return mtpr


def _select_decode_mtpr(
    mtpr: int, context, *, tbo_active: bool, pcp_merge: bool = False
) -> int:
    """Select from already allocated capacities using the pass's shared shape.

    A decode rank can have a prefilling peer. Only ``running_tokens_are_unified``
    proves that every DP rank agreed on this shape. Do not gate on is_prefill or
    on whether the rank has requests: a draft pass also runs on idle peers,
    whose own batch differs. TBO contexts keep the existing capacity. ``running_bs`` counts
    requests and underestimates MTP verification rows. Under ``pcp_merge`` the
    rows are padded as the route hint pads them (``_max_tokens_hint``).
    """
    if context is None or not context.running_tokens_are_unified or tbo_active:
        return mtpr
    rows = _pcp_merged_rows(int(context.running_tokens), pcp_merge)
    return _select_decode_mtpr_rows(rows, mtpr)


def _pcp_merged_rows(rows: int, pcp_merge: bool) -> int:
    """The rows every PCP rank's experts may run: under PCP merge a split pass
    gathers the PCP shards of the step's rows padded to a PCP multiple."""
    if not pcp_merge or rows <= 0:
        return rows
    from atom.distributed.pcp_utils import pcp_pad_len

    return pcp_pad_len(rows)


def register_mega_layer(layer) -> None:
    """Record the layer id of a MoE layer built with the Mega method.

    The large-input route gives each layer id its own protocol slot. Target
    layers are numbered ``[0, num_hidden_layers)``; the V4 MTP and DSpark draft
    layers follow them (``num_hidden_layers + i``), as many as the draft model
    builds (DSpark: the checkpoint's stages, not ``num_nextn_predict_layers``).
    The draft model is built before the first forward builds an instance, which
    refuses a layer without an id once it holds the large-input route
    (``_check_layer_slots``).
    """
    if layer.layer_id is None:
        _MEGA_LAYERS_WITHOUT_ID.append(layer.prefix)
    else:
        _MEGA_LAYER_IDS.add(int(layer.layer_id))


def _mega_layer_slots() -> int:
    """Large-input protocol slots of a shared operator: one per layer id up to
    the largest one built (``register_mega_layer``)."""
    return max(_MEGA_LAYER_IDS, default=0) + 1


def _check_layer_slots(mega) -> None:
    """Every layer of an instance holding the large-input route selects its
    protocol slot by its layer_id. The other routes select none, so a layout
    that never builds the large-input route (the DeepSeek-V3/R1 MTP block keeps
    layer_id None) runs without one."""
    if mega.large_m_available and _MEGA_LAYERS_WITHOUT_ID:
        raise ValueError(
            "MegaMoE's large-input route selects each MoE layer's protocol slot "
            f"by its layer_id, and {_MEGA_LAYERS_WITHOUT_ID[0]!r} has none: its "
            "model must pass FusedMoE(layer_id=...)"
        )


def mega_swiglu_limit(layer) -> float:
    """The SwiGLU clamp a Mega instance for ``layer`` is built with; a model
    without one sets none on its experts."""
    return float(getattr(layer, "swiglu_limit", 0.0))


def mega_act(layer) -> str:
    """The GEMM1 activation a Mega instance for ``layer`` is built with and AITER
    is asked about: ``"swigluoai"`` for SwiGLU-OAI experts, else ``"silu"``."""
    from aiter import ActivationType

    if getattr(layer, "activation", None) == ActivationType.Swiglu:
        return "swigluoai"
    return "silu"


def mega_combine_wire(layer) -> str:
    """The combine wire a Mega instance for ``layer`` is built with: ``"bf16"``
    where the model sets it on its experts, else ``"auto"`` (each route's own)."""
    return getattr(layer, "mega_combine_wire", "auto")


def mega_builds_fused_route(
    *,
    world_size: int,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    quant: str,
    swiglu_limit: float,
    act: str = "silu",
) -> bool:
    """Whether AITER's fused (small- and large-input) MegaMoEV2 kernels serve
    this layout and activation, by AITER's own query (``fused_layout_supported``).

    With ``routed=True`` an instance on such a layout builds the small-input
    route on 256-CU parts and the large-input route at the capacities AITER
    lists for it; an instance on any other layout holds the staged route only.
    The answer reads the layout and the arch, so it is the same on every rank
    and for every capacity ``run_mega_moe`` builds, the decode one included.
    """
    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
        fused_layout_supported,
    )

    return fused_layout_supported(
        arch=get_gfx_runtime(),
        world_size=world_size,
        model_dim=model_dim,
        inter_dim=inter_dim,
        experts=experts,
        topk=topk,
        quant=quant,
        swiglu_limit=float(swiglu_limit),
        act=act,
    )


def _shared_expert_layout_mismatch(shared_expert) -> str | None:
    """Why ``shared_expert``'s weights are not what AITER's ``shared_in`` reads,
    or None if they are, for what AITER cannot see itself: ``gate_up_proj`` and
    ``w2`` alike must be native 32x32-block FP8 linears (no BF16 fallback, no
    bias) with their E8M0 scale, the weight held in the (16, 16) preshuffle
    (``weight_is_stored_preshuffled``, the load's own decision; off under
    ATOM_GROUP32_WEIGHT_PRESHUFFLE=0). A row-major weight has the shape, size and
    alignment of a shuffled one, so AITER would read it through the wrong
    permutation.

    Sizes, dtype width, contiguity and alignment are
    ``SharedExpertInput.weights_fit``'s: AITER checks them on the loaded tensors
    of every call (``shared_in_prepare`` / ``shared_in_ready``) and runs
    ``dense()`` for weights that do not fit. They are not repeated here, at
    construction, before the weights are loaded."""
    from atom.model_ops.linear import weight_is_stored_preshuffled

    for name in ("gate_up_proj", "w2"):
        proj = getattr(shared_expert, name, None)
        if proj is None:
            return f"no {name}"
        if getattr(proj, "native_a8_group_rows", None) != 32:
            return f"{name} is not a native 32x32-block FP8 linear"
        if getattr(proj, "runs_bf16", False):
            return f"{name} runs in BF16"
        if getattr(proj, "weight_scale", None) is None:
            return f"{name} has no weight_scale"
        if getattr(proj, "bias", None) is not None:
            return f"{name} has a bias"
        if not weight_is_stored_preshuffled(
            proj.quant_type,
            proj.params_dtype,
            needs_preshuffled_weight=getattr(proj, "needs_preshuffled_weight", False),
            native_group_rows=32,
        ):
            return f"{name}'s weight is row-major, not preshuffled"
    return None


@functools.cache
def _warn_shared_expert_layout(reason: str) -> None:
    logger.warning(
        "MegaMoE: the shared expert stays a dense pass beside the routed call "
        "(shared_in needs preshuffled 32x32-block FP8 weights): %s",
        reason,
    )


def _aiter_takes_shared_in() -> bool:
    """Whether this AITER's MegaMoE takes ``shared_in`` (ROCm/aiter#8878)."""
    try:
        from aiter.ops.flydsl.kernels.mega_moe.weights import (  # noqa: F401
            SharedExpertInput,
        )
    except ImportError:
        return False
    return True


@functools.cache
def _warn_no_shared_in() -> None:
    logger.warning(
        "MegaMoE: this AITER has no shared_in (SharedExpertInput); the shared "
        "expert stays a dense pass beside the routed call"
    )


def attach_mega_shared_expert(
    layer,
    shared_expert,
    *,
    is_draft_layer: bool,
    tp_size: int,
    use_dual_stream: bool,
) -> bool:
    """Have ``run_mega_moe`` add ``shared_expert`` (its ``gate_up_proj`` / ``w2``
    hold FP8 weights with 32x32-block scales) into ``layer``'s routed output,
    by setting ``layer._shared_in_expert``. Every condition is decided here,
    once, at construction.

    Only for a target layer (a DSpark / MTP draft layer keeps its shared
    expert) at TP 1 whose shared expert runs on the routed stream, and only
    where every routed call of the layer reaches ``run_mega_moe`` on this
    rank's own rows with nothing reduced after it: the Mega method on an
    implementation that takes the shared expert (``mega_impl.takes_shared_in``:
    MegaMoEV2, not MegaMoEInternode), no comm-fused or
    sequence-parallel MegaMoE, no reduction after the combine
    (``FusedMoE.combine_output_is_reduced``); only with an AITER that takes
    ``shared_in``; and only for weights in the layout AITER reads (a warning,
    once per reason, where they are not).
    Returns whether it did; the caller's forward runs the shared expert itself
    otherwise.
    """
    from atom.distributed.ulysses_sp import sp_is_enabled
    from atom.model_ops.moe import MegaMxfp4MoEMethod

    if (
        shared_expert is None
        or is_draft_layer
        or tp_size != 1
        or use_dual_stream
        or not isinstance(layer.quant_method, MegaMxfp4MoEMethod)
        or not layer.quant_method.mega_impl.takes_shared_in
        or layer._comm_fused_moe is not None
        or sp_is_enabled()
        or layer.combine_output_is_reduced()
    ):
        return False
    if not _aiter_takes_shared_in():
        _warn_no_shared_in()
        return False
    reason = _shared_expert_layout_mismatch(shared_expert)
    if reason is not None:
        _warn_shared_expert_layout(reason)
        return False
    # Bypasses nn.Module.__setattr__: registering it as a submodule would
    # rename the shared expert's parameters, and the instance attribute must
    # shadow FusedMoE's class default.
    object.__setattr__(layer, "_shared_in_expert", shared_expert)
    return True


def _shared_expert_input(shared_expert, x: torch.Tensor, x_mxfp8=None):
    """AITER's ``shared_in`` for this call: x's group-32 MXFP8 pair and the
    shared expert's FP8 weights with their 32x32-block scales, and its dense
    run over the same rows for a call AITER does not fuse.

    ``x_mxfp8``: the ``(fp8, e8m0)`` pair of ``x`` the caller already has
    (bit for bit ``quantize_fp8(x)``, `moe_forward_shared_mxfp8`); the fused
    call and the dense run both read it, and x is not quantized."""
    from aiter.ops.flydsl.kernels.mega_moe.weights import SharedExpertInput

    from atom.model_ops.blockscale import quantize_fp8

    gate_up, down = shared_expert.gate_up_proj, shared_expert.w2
    if x_mxfp8 is not None and x_mxfp8[0].shape[0] != x.shape[0]:
        x_mxfp8 = None  # not these rows: quantize x as without one
    if x_mxfp8 is None:
        x_fp8, x_scale = quantize_fp8(x)
        pair = {}
    else:
        x_fp8, x_scale = x_mxfp8
        pair = {"x_fp8": x_fp8, "x_scale": x_scale}
    return SharedExpertInput(
        x_fp8=x_fp8,
        x_scale=x_scale,
        gate_up=gate_up.weight,
        gate_up_scale=gate_up.weight_scale,
        down=down.weight,
        down_scale=down.weight_scale,
        dense=lambda: shared_expert(x, **pair),
    )


def _moe_forward_shared_mxfp8(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    from atom.config import get_current_atom_config
    from atom.utils.tbo.ubatching import tbo_current_ubatch_id

    layer = get_current_atom_config().compilation_config.static_forward_context[
        layer_name
    ]
    # Bytes across the op boundary: Inductor cannot functionalize a mutating
    # op that carries an E8M0 tensor (as in linear's per_1x128_e8m0_quant).
    # Keyed by ubatch: prefill TBO runs two ubatch threads through this layer.
    pairs = layer.__dict__.get("_mega_shared_x_mxfp8")
    if pairs is None:
        pairs = {}
        object.__setattr__(layer, "_mega_shared_x_mxfp8", pairs)
    ubatch = tbo_current_ubatch_id()
    pairs[ubatch] = (
        x_fp8.view(torch.float8_e4m3fn),
        x_scale.view(torch.float8_e8m0fnu),
    )
    try:
        return layer.forward_impl(hidden_states, router_logits)
    finally:
        pairs.pop(ubatch, None)


def _mega_shared_x_mxfp8(layer):
    """The MXFP8 pair of x that `moe_forward_shared_mxfp8` handed this
    ubatch's routed call of ``layer``, or None."""
    pairs = layer.__dict__.get("_mega_shared_x_mxfp8")
    if not pairs:
        return None
    from atom.utils.tbo.ubatching import tbo_current_ubatch_id

    return pairs.get(tbo_current_ubatch_id())


def _moe_forward_shared_mxfp8_fake(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


def moe_forward_shared_mxfp8(
    experts,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
) -> torch.Tensor:
    """``experts(hidden_states, router_logits)`` (FusedMoE's ``moe_forward``
    op) on a layer with an attached shared expert, which reads ``x_fp8`` /
    ``x_scale`` (``hidden_states``' MXFP8 pair, bit for bit
    ``quantize_fp8(hidden_states)``) instead of quantizing the rows itself."""
    return _moe_forward_shared_mxfp8_op(
        hidden_states,
        experts._routing_logits(hidden_states, router_logits),
        x_fp8.view(torch.uint8),
        x_scale.view(torch.uint8),
        experts.layer_name,
    )


def _register_moe_forward_shared_mxfp8():
    from atom.utils.custom_register import direct_register_custom_op

    return direct_register_custom_op(
        op_name="moe_forward_shared_mxfp8",
        op_func=_moe_forward_shared_mxfp8,
        mutates_args=["hidden_states"],
        fake_impl=_moe_forward_shared_mxfp8_fake,
        tags=(torch.Tag.needs_fixed_stride_order,),
    )


_moe_forward_shared_mxfp8_op = _register_moe_forward_shared_mxfp8()


@functools.cache
def _redundant_layout_fused(
    world: int,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    quant: str,
    swiglu_limit: float,
) -> bool:
    """``mega_builds_fused_route`` for one layout, asked once: every MoE
    layer's `mega_route` asks the same layout."""
    return mega_builds_fused_route(
        world_size=world,
        model_dim=model_dim,
        inter_dim=inter_dim,
        experts=experts,
        topk=topk,
        quant=quant,
        swiglu_limit=swiglu_limit,
    )


def _redundant_decode_layout(
    layer,
    *,
    world: int,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    quant: str,
    swiglu_limit: float,
) -> bool:
    """Whether the decode capacity may serve an EPLB layout with redundant
    slots: native EP8 with 48 routed experts a rank widened by R slots
    (384 + R physical experts), where AITER fuses it (an AITER that does not
    answers False, which keeps the capacity off). Asked only for R > 0 and
    read from the layout alone, so every rank decides the same."""
    return (
        experts - layer.num_redundant_experts == world * 48
        and _redundant_layout_fused(
            world,
            model_dim,
            inter_dim,
            experts,
            topk,
            quant,
            float(swiglu_limit),
        )
    )


class MegaRoute(NamedTuple):
    """A MegaMoE layer's static launch terms, fixed at its first forward
    (`mega_route`); ``run_mega_moe`` and `MegaFusedExperts.decode_m_tile`
    both read them."""

    rank: int
    mtpr: int
    # get_or_build_mega_moe's arguments but mtpr and the weights.
    key_args: dict
    # Whether a decode step may take the decode-capacity instance (a TBO
    # worker still does not).
    use_decode_capacity: bool


def mega_route(
    layer,
    *,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    mtpr: int,
    swiglu_limit: float,
    act: str = "silu",
    combine_wire: str = "auto",
    quant: str = "a8w4",
) -> MegaRoute:
    """Build ``layer``'s configured-capacity instance and fix its route."""
    from aiter.dist.parallel_state import get_ep_group

    if not hasattr(layer, "_mega_w1"):
        raise RuntimeError("MegaMoE weights were not prepared")
    # Do NOT "simplify" this to get_ep_group().rank_in_group / .world_size.
    # Reading device_communicator.all2all_manager is load-bearing: that property
    # lazily constructs the all2all manager, and building MoriAll2AllManager is
    # what initializes the mori symmetric shmem heap.
    am = get_ep_group().device_communicator.all2all_manager
    rank, world = int(am.rank), int(am.world_size)
    key_args = {
        "rank": rank,
        "world_size": world,
        "model_dim": model_dim,
        "inter_dim": inter_dim,
        "experts": experts,
        "topk": topk,
        "quant": quant,
        "swiglu_limit": float(swiglu_limit),
        "act": act,
        "combine_wire": combine_wire,
    }
    # Allocate in a fixed order even when the first pass is prefill/profiling.
    # Mega construction has symmetric allocations and barriers; lazily building
    # only the locally selected capacity could leave peers in different calls.
    mega = get_or_build_mega_moe(
        mtpr=mtpr,
        **key_args,
        w1=layer._mega_w1,
        w1_scale=layer._mega_w1_scale,
        w2=layer._mega_w2,
        w2_scale=layer._mega_w2_scale,
    )
    use_decode_capacity = (
        envs.ATOM_MEGA_DECODE_FAST_PATH
        # Plugin bridges do not all publish native ForwardMode's group-agreed
        # token rows. Some still report request counts for prefill.
        and not is_plugin_mode()
        and mtpr > _MEGA_DECODE_MTPR
        # The small-input route of the configured capacity serves these steps
        # with the kernel the decode capacity's own small-input route would.
        # It is built from the layout alone, so every rank decides the same.
        # Checked before the layout clause: where it is False
        # (`small_m_mtpr >= ATOM_MEGA_DECODE_MTPR`, e.g. MI355X at the default
        # capacity), a redundant EPLB layout asks AITER nothing.
        and mega.small_m_mtpr < _MEGA_DECODE_MTPR
        and world == 8
        and (
            experts == world * 48
            or (
                layer.num_redundant_experts > 0
                and _redundant_decode_layout(
                    layer,
                    world=world,
                    model_dim=model_dim,
                    inter_dim=inter_dim,
                    experts=experts,
                    topk=topk,
                    quant=quant,
                    swiglu_limit=swiglu_limit,
                )
            )
        )
    )
    return MegaRoute(rank, mtpr, key_args, use_decode_capacity)


def _max_tokens_hint(fc, *, pcp_merge: bool) -> int | None:
    """This step's max rows over the DP group, identical on every EP rank.

    None (the staged route) when no such count is known: plugin bridges, TBO
    ubatches and missing metadata. The route depends on the rows alone, so a
    graph capture takes the route its eager run takes (small-input up to its
    capacity, large-input above it) and the eager warmup before a capture
    compiles the kernels and allocates the workspaces the capture launches.

    ``pcp_merge``: every PCP rank runs the experts over the same rows, which a
    split pass gathers from the PCP shards of the step's rows padded to a PCP
    multiple. The padded count bounds both such a pass and one that holds the
    step's rows already, so every rank hints it whatever its own pass.
    """
    context = fc.context
    if context is None or is_plugin_mode():
        return None
    from atom.utils.tbo.ubatching import tbo_active

    if tbo_active():  # a ubatch's counts need not be the group's
        return None
    if context.running_tokens_are_unified:
        rows = int(context.running_tokens)  # padded, as a captured graph's bucket
    elif context.running_tokens_across_dp:
        rows = max(int(r) for r in context.running_tokens_across_dp)
    else:
        return None
    if rows <= 0:
        return None
    return _pcp_merged_rows(rows, pcp_merge)


def build_mega_weights(layer) -> None:
    """From ATOM's RAW (pre-atom-shuffle) mxfp4 w13/w2 + e8m0 scales, build the
    MegaMoEV2-layout weights and stash on the layer. Must run BEFORE atom's own
    shuffle_weight in process_weights_after_loading (uses raw layout)."""
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    # MegaMoEV2 (a8w4 and a4w4 alike) uses the g1u1 gate-up INTERLEAVE layout
    # for w1/w1_scale (gate_up=True); w2 has no gate/up split (gate_up=False).
    # This matches the aiter reference
    # op_tests/multigpu_tests/test_mega_moe_v2.py weight prep.
    w13 = layer.w13_weight.data  # [E, 2*inter, hidden//2] fp4-packed uint8
    E = int(w13.shape[0])
    expected_local = layer.local_num_experts
    if E != expected_local:
        raise RuntimeError(
            "MegaMoE local weight width disagrees with the dispatch layout: "
            f"weights={E}, dispatch={expected_local}. The shared expert must "
            "occupy the fixed tail slot in every Mega weight tensor."
        )
    layer._mega_w1 = shuffle_weight_a16w4(w13, 16, True).contiguous()

    s1 = layer.w13_weight_scale.data  # [E, 2*inter, hidden//32] e8m0
    s1f = s1.reshape(E * s1.shape[1], s1.shape[2])  # 2D (E*2*inter, hidden//32)
    layer._mega_w1_scale = shuffle_scale_a16w4(s1f, E, True).contiguous()

    w2 = layer.w2_weight.data  # [E, hidden, inter//2] fp4-packed uint8
    layer._mega_w2 = shuffle_weight_a16w4(w2, 16, False).contiguous()

    s2 = layer.w2_weight_scale.data  # [E, hidden, inter//32] e8m0
    s2f = s2.reshape(E * s2.shape[1], s2.shape[2])  # 2D (E*hidden, inter//32)
    layer._mega_w2_scale = shuffle_scale_a16w4(s2f, E, False).contiguous()

    global _MEGA_BUILD_DBG
    if not _MEGA_BUILD_DBG:
        _MEGA_BUILD_DBG = True
        logger.info(
            f"[MEGA-BUILD] w13={tuple(w13.shape)}{w13.dtype} "
            f"w13_scale={tuple(s1.shape)}{s1.dtype} "
            f"w2={tuple(w2.shape)}{w2.dtype} w2_scale={tuple(s2.shape)}{s2.dtype} | "
            f"_mega_w1={tuple(layer._mega_w1.shape)} "
            f"_mega_w1_scale={tuple(layer._mega_w1_scale.shape)} "
            f"_mega_w2={tuple(layer._mega_w2.shape)} "
            f"_mega_w2_scale={tuple(layer._mega_w2_scale.shape)} | "
            f"E={E} GU_ITLV={_os_env('ATOM_MOE_GU_ITLV')}"
        )


def _mega_cache_key(
    *,
    rank,
    world_size,
    model_dim,
    inter_dim,
    experts,
    topk,
    quant,
    mtpr,
    swiglu_limit,
    act="silu",
    combine_wire="auto",
):
    # act, swiglu_limit and combine_wire belong in the key: aiter bakes the
    # activation and its clamp into the GEMM1 kernel at trace time (gemm_util.py
    # `if self._swiglu_limit <= 0`) and the wire into the routes it builds, so
    # two layers that differ in any cannot share one instance. Without them in
    # the key they would silently reuse whichever was built first -- wrong
    # numerics, no error.
    return (
        rank,
        world_size,
        model_dim,
        inter_dim,
        experts,
        topk,
        quant,
        mtpr,
        swiglu_limit,
        act,
        combine_wire,
    )


def cached_mega_instance(key, build, *, capacity: int):
    """The MegaMoE operator cached under ``key``, built by ``build()`` on its
    first use: never during graph capture (its symmetric workspace must be
    allocated on every rank first), and outside inference mode (its buffers and
    outputs must not be inference tensors). Every implementation the Mega method
    runs keeps its operators here."""
    m = _MEGA_CACHE.get(key)
    if m is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"MegaMoE capacity {capacity} was not warmed before graph capture; "
                "its symmetric workspace must be allocated on every rank first"
            )
        with torch.inference_mode(False), torch.no_grad():
            m = build()
        _MEGA_CACHE[key] = m
    return m


def pop_mega_instances(tag: str) -> list:
    """Remove from the instance cache, and return oldest first, the operators
    of the implementation whose keys start with ``tag``."""
    keys = [key for key in _MEGA_CACHE if key[0] == tag]
    return [_MEGA_CACHE.pop(key) for key in keys]


def log_mega_capacity(is_draft: bool, num_tokens: int, capacity: int) -> None:
    """Log the capacity a step of ``num_tokens`` group-agreed tokens selects,
    once per (phase, num_tokens, capacity); rank 0 calls it."""
    key = (is_draft, num_tokens, capacity)
    if key in _MEGA_CAPACITY_LOGGED:
        return
    _MEGA_CAPACITY_LOGGED.add(key)
    logger.info(
        "[MEGA-CAPACITY] phase=%s tokens=%d capacity=%d",
        "draft" if is_draft else "target",
        num_tokens,
        capacity,
    )


def get_or_build_mega_moe(
    *,
    rank,
    world_size,
    model_dim,
    inter_dim,
    experts,
    topk,
    quant,
    mtpr,
    swiglu_limit,
    act="silu",
    combine_wire="auto",
    w1,
    w1_scale,
    w2,
    w2_scale,
):
    key = _mega_cache_key(
        rank=rank,
        world_size=world_size,
        model_dim=model_dim,
        inter_dim=inter_dim,
        experts=experts,
        topk=topk,
        quant=quant,
        mtpr=mtpr,
        swiglu_limit=swiglu_limit,
        act=act,
        combine_wire=combine_wire,
    )

    def build():
        from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2

        # MegaMoEV2 auto-selects fixed-slot vs compact and its GEMM tiles from
        # (tokens, mtpr); no gemm2_tile / enable_fused / tune-table args anymore.
        # The per-layer slots cost memory only on a capacity that builds the
        # large-input route.
        m = MegaMoEV2(
            rank=rank,
            world_size=world_size,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
            quant=quant,
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            max_tok_per_rank=mtpr,
            swiglu_limit=swiglu_limit,
            act=act,
            routed=True,
            large_m_state_slots=_mega_layer_slots(),
            # Passed only when set: an aiter before combine_wire has "auto" only.
            **({} if combine_wire == "auto" else {"combine_wire": combine_wire}),
        )
        _check_layer_slots(m)
        if rank == 0:
            logger.info(
                "[MEGA-CAPACITY] built capacity=%d, ep=%d, experts/rank=%d, "
                "quant=%s, act=%s, combine_wire=%s",
                mtpr,
                world_size,
                experts // world_size,
                quant,
                act,
                combine_wire,
            )
        return m

    m = cached_mega_instance(key, build, capacity=mtpr)

    # Bind this layer's weights on EVERY call, not only on build: the cache key
    # has no weight component, so ONE instance is shared by all MoE layers (they
    # are shape-identical) and a cache hit would otherwise keep running whichever
    # layer happened to build it. The kernels read these as runtime pointer args
    # -- _s1_w1 / _s1_w1_scale are uint8 views read in _run_fused_stage1, w2 /
    # w2_scale are read via data_ptr in _run_fused_stage2.
    # CUDAGraph-safe: capture bakes each layer's own pointer into that layer's
    # launch, and EPLB rebalance mutates the weights in place, so the pointers
    # stay valid across replays. Do not switch these to freshly allocated
    # tensors without revisiting capture.
    m._s1_w1 = w1.view(torch.uint8)
    m._s1_w1_scale = w1_scale.view(torch.uint8)
    m.w2 = w2
    m.w2_scale = w2_scale
    return m


def run_mega_moe(
    layer,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    route: MegaRoute,
) -> torch.Tensor:
    """Replace EP experts with MegaMoEV2. x: [tokens, model_dim] bf16 (this rank's
    local tokens, pre-dispatch). topk_ids: global (physical) expert ids. Returns
    [tokens, model_dim] bf16. ``route``: the layer's `mega_route`."""
    rank, mtpr = route.rank, route.mtpr

    run_tokens = int(x.shape[0])
    if run_tokens > mtpr:
        raise ValueError(
            f"[mega] run_tokens={run_tokens} exceeds mtpr={mtpr} "
            f"(max_num_tokens); widening mtpr here would diverge the p2p wire "
            f"format across ranks"
        )

    build_args = {
        **route.key_args,
        "w1": layer._mega_w1,
        "w1_scale": layer._mega_w1_scale,
        "w2": layer._mega_w2,
        "w2_scale": layer._mega_w2_scale,
    }
    mega = get_or_build_mega_moe(mtpr=mtpr, **build_args)
    pcp_merge = layer.moe_parallel_config.pcp_merge
    use_decode_capacity = route.use_decode_capacity
    if use_decode_capacity:
        from atom.utils.tbo.ubatching import tbo_active

        # Do not introduce symmetric workspace allocation from a TBO worker.
        # The first ordinary forward's warmup will allocate the small instance.
        use_decode_capacity = not tbo_active()
    from atom.utils.forward_context import get_forward_context

    if use_decode_capacity:
        decode_mega = get_or_build_mega_moe(mtpr=_MEGA_DECODE_MTPR, **build_args)
        context = get_forward_context().context
        selected_mtpr = _select_decode_mtpr(
            mtpr, context, tbo_active=False, pcp_merge=pcp_merge
        )
        if selected_mtpr != mtpr:
            # The local tensor is a bound check, not an independent protocol
            # selector. All peers must choose using the same context metadata.
            if run_tokens > selected_mtpr:
                raise ValueError(
                    f"[mega] run_tokens={run_tokens} exceeds the DP-agreed "
                    f"decode capacity={selected_mtpr}; "
                    f"context.running_tokens={context.running_tokens}"
                )
            mega = decode_mega
        if (
            rank == 0
            and context is not None
            and context.running_tokens_are_unified
            and context.running_tokens > 0
        ):
            log_mega_capacity(context.is_draft, context.running_tokens, selected_mtpr)

    max_tokens = _max_tokens_hint(get_forward_context(), pcp_merge=pcp_merge)
    if mega.large_m_available:
        # The weights are bound above; select this layer's protocol slot.
        mega.select_layer_state(layer.layer_id)

    x = x.contiguous()
    wts = topk_weights.to(torch.float32).contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    shared_expert = layer._shared_in_expert
    with torch.inference_mode(False), torch.no_grad():
        # swiglu_limit is NOT a forward arg -- it is baked into the instance at
        # construction (see the cache key above). Routing sends a pad row's
        # slots to -1, which combine must skip rather than sum stale data from.
        if shared_expert is None:
            out = mega.forward(
                x, wts, ids, mask_invalid_slots=True, max_tokens=max_tokens
            )
        else:
            # attach_mega_shared_expert: the output holds the shared expert too.
            out = mega.forward(
                x,
                wts,
                ids,
                mask_invalid_slots=True,
                max_tokens=max_tokens,
                shared_in=_shared_expert_input(
                    shared_expert, x, _mega_shared_x_mxfp8(layer)
                ),
            )
    return out


class MegaV2:
    """AITER MegaMoEV2 as the implementation behind the Mega method and
    ``MegaFusedExperts`` on every Mega EP launch but gfx950 two-node EP16, which
    runs ``MegaInternode``."""

    # Its kernels add the layer's shared expert (`attach_mega_shared_expert`).
    takes_shared_in = True

    def validate(self, moe) -> None:
        """Any sharding the Mega method takes."""

    def init_method(self, method) -> None:
        """Nothing beyond the Mega method's own setup."""

    def on_create_weights(self, layer) -> None:
        # The large-input route gives each layer id its own protocol slot.
        register_mega_layer(layer)

    def prepare_weights(self, layer) -> None:
        build_mega_weights(layer)

    def routed_expert_copies(self, layer) -> dict:
        """Mega's own copies (``build_mega_weights``): the parameters are
        released. On gfx950 these are the bytes the FlyDSL path's shuffle
        writes too (aiter's ``shuffle_weight`` / ``shuffle_scale``, gate / up
        interleaved, 16x16 tiles); on gfx1250 they are not."""
        return {
            "w13_weight": layer._mega_w1,
            "w13_weight_scale": layer._mega_w1_scale,
            "w2_weight": layer._mega_w2,
            "w2_weight_scale": layer._mega_w2_scale,
        }

    def shared_stream_allowed(self, moe, layer, *, model_dim, inter_dim, quant):
        """MegaMoEV2's fused small- and large-input kernels keep every CTA
        resident and wait on the peer ranks; a shared-expert kernel holding CUs
        on one rank next to them deadlocks the group (EP4 V4.1-Flash hung in
        decode-graph warm-up and serving). Its staged route does not wait so,
        and a layout AITER does not fuse takes only that one. The layout is the
        one ``MegaFusedExperts`` builds its instances for."""
        return not mega_builds_fused_route(
            world_size=moe.ep_size,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=moe.num_experts,
            topk=moe.experts_per_token,
            quant=quant,
            swiglu_limit=mega_swiglu_limit(layer),
            act=mega_act(layer),
        )

    def run(
        self,
        fused_experts,
        hidden_states,
        topk_weights,
        topk_ids,
        *,
        num_experts,
        activation,
    ):
        """Refuse what MegaMoEV2 does not run, fix the layer's route at its
        first call, and run it."""
        from aiter import ActivationType

        acts = {ActivationType.Silu: "silu", ActivationType.Swiglu: "swigluoai"}
        if activation is not None and activation not in acts:
            raise NotImplementedError(
                f"mega runs SiLU or SwiGLU-OAI gating; got activation={activation}"
            )
        layer = fused_experts._layer
        local_weight_experts = int(layer._mega_w1.shape[0])
        if local_weight_experts != layer.local_num_experts:
            raise RuntimeError(
                "MegaMoE weight/dispatch layout changed after preparation: "
                f"weights={local_weight_experts}, "
                f"expected={layer.local_num_experts}"
            )
        route = fused_experts._route
        if route is None:
            route = fused_experts._route = mega_route(
                layer,
                model_dim=fused_experts._model_dim,
                inter_dim=fused_experts._inter_dim,
                experts=num_experts,
                # Infer top-k from the routing tensors, same as the standard
                # kernels.
                topk=int(topk_ids.shape[1]),
                # run_mega_moe selects the small instance using this pass's
                # padded token count; request count alone is insufficient
                # under MTP.
                mtpr=fused_experts._mtpr,
                swiglu_limit=mega_swiglu_limit(layer),
                act=mega_act(layer),
                combine_wire=mega_combine_wire(layer),
                quant=fused_experts._quant,
            )
        return run_mega_moe(layer, hidden_states, topk_weights, topk_ids, route=route)

    def m_tile(self, route, rows_per_rank: int) -> int | None:
        """The Stage1 tile (``MegaMoEV2.m_tile``) of the instance a unified
        decode step of ``rows_per_rank`` rows this rank selects (the route's
        decode-capacity switch, ``_select_decode_mtpr_rows``); None while the
        instance is not built: the query reads, never builds."""
        mtpr = route.mtpr
        if route.use_decode_capacity:
            mtpr = _select_decode_mtpr_rows(rows_per_rank, mtpr)
        mega = _MEGA_CACHE.get(_mega_cache_key(mtpr=mtpr, **route.key_args))
        return None if mega is None else mega.m_tile(rows_per_rank, rows_per_rank)


MEGA_V2 = MegaV2()


class MegaFusedExperts:
    """MegaMoE as a whole-pipeline ``fused_experts`` backend, over the
    implementation ``impl`` the Mega method selected (``mega_impl_for``): AITER
    MegaMoEInternode on gfx950 two-node EP16 (``is_internode_mega``), else
    MegaMoEV2.

    Mega owns dispatch + GEMM1 + activation + GEMM2 + combine, so it replaces
    the entire modular kernel rather than plugging into its prepare/finalize
    seam. It is installed on ``quant_method.fused_experts`` and is therefore
    reached through the same ``if self.fused_experts: return self.fused_experts(...)``
    dispatch at the tail of ``Mxfp4MoEMethod.apply`` that the MORI path uses --
    Mega adds no dispatch layer and overrides no method on the quant method.

    The layer is bound at construction (``init_prepare_finalize`` already
    receives it) because Mega reads its weights from ``layer._mega_*``, which
    the modular-kernel call signature does not carry.

    Deliberately NOT an ``nn.Module``: it is reached purely by duck typing
    (``if self.fused_experts: return self.fused_experts(...)``, no isinstance
    checks anywhere), and holding ``layer`` on an ``nn.Module`` would register
    it as a submodule -- layer -> quant_method -> fused_experts -> layer is a
    cycle that breaks module traversal and duplicates the layer in state_dict.
    """

    def __init__(
        self,
        layer: torch.nn.Module,
        *,
        model_dim: int,
        inter_dim: int,
        mtpr: int,
        quant: str = "a8w4",
        impl=MEGA_V2,
    ) -> None:
        # MegaMoE's GEMMs take no bias (`build_mega_weights` /
        # `build_internode_weights` read no w13_bias / w2_bias), so a biased
        # layer would run with its biases dropped. Refused here, at load,
        # before any operator is built.
        if getattr(layer, "has_bias", False) or any(
            getattr(layer, name, None) is not None for name in ("w13_bias", "w2_bias")
        ):
            raise NotImplementedError(
                "mega does not support MoE experts with biases "
                f"({getattr(layer, 'prefix', '') or type(layer).__name__}); "
                "pick another --moe-backend"
            )
        self._layer = layer
        self._model_dim = model_dim
        self._inter_dim = inter_dim
        self._mtpr = mtpr
        self._quant = quant
        self._impl = impl
        # The implementation's route (MegaRoute / InternodeRoute), built at the
        # first call.
        self._route = None

    def __call__(
        self,
        *,
        hidden_states: torch.Tensor,
        w1: torch.Tensor | None = None,
        w2: torch.Tensor | None = None,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        global_num_experts: int = -1,
        activation=None,
        apply_router_weight_on_input: bool = False,
        expert_map: torch.Tensor | None = None,
        x_scale: torch.Tensor | None = None,
        **_ignored,
    ) -> torch.Tensor:
        # The method declares no routed-rows wire: MegaMoE quantizes bf16 rows.
        if x_scale is not None:
            raise NotImplementedError("MegaMoE takes bf16 rows, not pre-quantized ones")
        if apply_router_weight_on_input:
            raise NotImplementedError(
                "mega does not support apply_router_weight_on_input=True"
            )
        # w1/w2 are the emptied AITER staging buffers -- mega reads layer._mega_*.
        # expert_map is intentionally unused: Mega consumes backend dispatch ids,
        # while expert_map belongs to EPLB's routed physical space.
        del w1, w2, expert_map
        return self._impl.run(
            self,
            hidden_states,
            topk_weights,
            topk_ids,
            num_experts=global_num_experts,
            activation=activation,
        )

    def decode_m_tile(self, rows_per_rank: int, *, dp_size: int) -> int | None:
        """The M-tile of the operator a unified decode step of ``rows_per_rank``
        rows this rank selects, by the implementation's own query
        (``MegaV2.m_tile``), asked at ``rows_per_rank`` for both its max and
        run rows. ``dp_size`` is unused: the call size here is this rank's own
        rows.

        It does not model what a forward may launch otherwise: the DP
        group's padded max rows, a TBO worker's configured capacity, or a
        pcp-merged row count. None for a non-positive row count, before the
        layer's first forward, while the instance is not built (the query
        reads, never builds), or on MegaMoEInternode, which answers no M-tile
        query.
        """
        del dp_size
        route = self._route
        if route is None or rows_per_rank <= 0:
            return None
        return self._impl.m_tile(route, rows_per_rank)
