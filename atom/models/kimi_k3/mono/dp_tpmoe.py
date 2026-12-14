# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3's routed experts on the decode instance D as a TP-sliced MoE under
its DP attention (``ATOM_KIMI_MONO_DP_PARTS`` part ``tpmoe``, opt-in).

D runs DP attention and expert-parallel MoE (MegaMoE): a rank holds 1/R of the
experts whole and exchanges tokens with dispatch / combine. At c32's narrow
steps that MoE is about half of D's step at twice its HBM floor
(LLM-Booster #954). Here the same R ranks hold TP8 slices instead -- every
expert's intermediate cut in 8 (384 of 3072 columns) -- in one group of 8 at
R = 8, or in two groups of 448 experts at R = 16 (EP2 x TP8):

* each rank packs its own rows (MXFP4 latent, routes, weights) and gathers
  every rank's rows (``dp_moe_exchange_gfx1250.build_row_gather``);
* the fused MXFP4 MoE (``moe_tdm_gfx1250.build_moe``) runs this rank's slice of
  its group's experts over every gathered token;
* ``build_scatter_bulk`` pushes each token's partial to the token's rank as
  dense 16 B words (one flag a source, not one a line: 18.5 vs 25.1 us at 16
  ranks x 28 rows), which sums the ranks' copies in rank order: the routed
  rows, as MegaMoE's output (before the routed norm and the latent
  up-projection).

A rank reads the bytes it reads under EP, with no busiest-rank imbalance, and
the exchanges are fixed-shape. Attention, the KV layout and the P -> D transfer
do not change.

Weights: ``reslice_experts`` runs from the MoE block's
``process_weights_after_loading``, which the loader runs before its experts'
(parents first), so the raw planes MegaMoE later releases are still there.
Each rank cuts its own experts' raw planes into the 8 slices -- exactly a TP8
rank's raw planes -- and an all-to-all inside the group of 8 gives each rank
its slice of every expert of the group, preshuffled for the FlyDSL fused MoE
as ATOM's TP8 path does. That is a second copy of the routed experts (1/R of
them, ~90 GB a rank at R = 16); MegaMoE keeps serving the steps the section
does not (wider, or not agreed across DP).

A step is served when every rank runs the same rows (``running_tokens`` agreed
across DP, as for a captured decode graph) and they are at most
``MAX_RANK_ROWS``; the decision is DP-agreed, so no rank enters the exchanges
alone.

Validated at R = 8 (12-13, two trays, LL scatter): GSM8K 0-shot as MegaMoE's
(0.976 both). The bulk scatter is checked exact at R = 16 by
``tools/kimi_k3_dp_moe_exchange_check.py --bulk``; its end-to-end run at
R = 16 is pending (#954).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import torch

from atom.models.kimi_k3.mono.config import EXPERTS, HIDDEN, LATENT, MOE_INTER, TOPK
from atom.utils import envs

logger = logging.getLogger("atom")

TP_SLICE_RANKS = 8
SLICE = MOE_INTER // TP_SLICE_RANKS
# The widest step a rank's section serves: 5 requests of 7 verify rows (c64's
# DSpark k=6; DP pads every rank to the group's widest).
MAX_RANK_ROWS = 35
MX_BLOCK = 32
# The fused MoE's M tiles a task at most (``build_moe``'s ``max_pick_tiles``).
MAX_PICK_TILES = 3


def moe_down_direct(tokens: int) -> int:
    """``build_moe``'s ``down_direct`` for a step of ``tokens`` gathered tokens:
    16 (every single-M-tile down tile stores straight out) up to
    ``ATOM_KIMI_MONO_DP_MOE_DIRECT_TOKENS``, else 0."""
    return 16 if tokens <= envs.ATOM_KIMI_MONO_DP_MOE_DIRECT_TOKENS else 0


# One expert's slice planes, in bytes: gate | up FP4, their E8M0, down FP4,
# its E8M0 (the fused MoE's w13, w13s, w2, w2s).
PLANE_BYTES = (
    2 * SLICE * LATENT // 2,
    2 * SLICE * LATENT // MX_BLOCK,
    LATENT * SLICE // 2,
    LATENT * SLICE // MX_BLOCK,
)
SLICE_BYTES = sum(PLANE_BYTES)


class TpMoeUnsupported(Exception):
    """Why a deployment keeps MegaMoE for every step."""


def _need(ok: bool, why: str) -> None:
    if not ok:
        raise TpMoeUnsupported(why)


def layer_stride() -> int | None:
    """The MoE layers the section serves, from ``ATOM_KIMI_MONO_DP_PARTS``:
    part ``tpmoe`` every layer (1), ``tpmoe:N`` every N-th (the others keep
    MegaMoE: an A/B on 8 ranks, where a slice copy of every layer's experts
    does not fit beside MegaMoE's); None when off."""
    if not envs.ATOM_KIMI_MONO_DP:
        return None
    for part in envs.ATOM_KIMI_MONO_DP_PARTS:
        if part == "tpmoe":
            return 1
        if part.startswith("tpmoe:"):
            stride = int(part.split(":", 1)[1])
            if stride < 1:
                raise ValueError(f"ATOM_KIMI_MONO_DP_PARTS part {part}: N >= 1")
            return stride
    return None


def enabled() -> bool:
    return layer_stride() is not None


def _layer_index(prefix: str) -> int | None:
    """A block's layer index from its prefix (``model.layers.<i>.block_sparse_moe``)."""
    parts = prefix.split(".")
    for i, part in enumerate(parts[:-1]):
        if part == "layers" and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


@dataclass(frozen=True)
class TpMoeLayout:
    """A rank's place: ``ranks`` EP ranks (= DP ranks), groups of 8, each a
    contiguous run of experts; this rank serves slice ``rank % 8`` of group
    ``rank // 8``'s experts."""

    ranks: int
    rank: int

    def __post_init__(self):
        if self.ranks % TP_SLICE_RANKS or not 0 <= self.rank < self.ranks:
            raise TpMoeUnsupported(f"{self.ranks} ranks: a multiple of 8 is needed")
        if EXPERTS % self.groups:
            raise TpMoeUnsupported(f"{EXPERTS} experts do not split in {self.groups}")

    @property
    def groups(self) -> int:
        return self.ranks // TP_SLICE_RANKS

    @property
    def group(self) -> int:
        return self.rank // TP_SLICE_RANKS

    @property
    def slice(self) -> int:
        return self.rank % TP_SLICE_RANKS

    @property
    def group_experts(self) -> int:
        return EXPERTS // self.groups

    @property
    def first(self) -> int:
        """The group's first expert."""
        return self.group * self.group_experts

    @property
    def expert_range(self) -> tuple[int, int]:
        """``build_moe``'s / ``build_scatter_reduce``'s ``group``."""
        return self.first, self.group_experts

    def members(self, group: int) -> list[int]:
        """Group ``group``'s ranks (indices in the EP group)."""
        return list(range(group * TP_SLICE_RANKS, (group + 1) * TP_SLICE_RANKS))


def deployment_refusal(atom_config, experts) -> str | None:
    """Why this deployment's MoE cannot be TP-sliced, or None."""
    from atom.models.kimi_k3.mono.k2_dp import deployment_refusal as k2_refusal

    why = k2_refusal(atom_config)  # gfx1250, 256 CUs, TP 1, no PP
    if why is not None:
        return why
    if not getattr(experts, "use_ep", False):
        return "the MoE is not expert parallel"
    ranks = int(getattr(experts, "ep_size", 1))
    if ranks not in (8, 16):
        return f"EP {ranks} (8 or 16 ranks are served)"
    method = experts.quant_method
    if not getattr(method, "is_gfx1250", False) or not getattr(
        method, "is_guinterleave", False
    ):
        return "the experts are not gfx1250 MXFP4 with interleaved gate / up"
    if getattr(method, "fp8_activations", False):
        return "FP8 expert activations (the fused MoE reads an MXFP4 latent)"
    layout = experts.expert_layout
    if getattr(layout, "num_routed_physical", EXPERTS) != EXPERTS:
        return "redundant (EPLB) experts"
    if experts.top_k != TOPK or experts.global_num_experts != EXPERTS:
        return f"top-{experts.top_k} of {experts.global_num_experts} experts"
    if getattr(method, "intermediate_pad", 0) or getattr(method, "hidden_pad", 0):
        return "padded expert planes"
    try:
        import mori.allocator  # noqa: F401
    except ImportError as error:
        return f"no MORI allocator for torch.symm_mem: {error}"
    return None


def slice_planes(w13, s13, w2, s2, part: int) -> torch.Tensor:
    """Every local expert's TP slice ``part`` of its raw planes, as one byte
    row an expert (``[experts, SLICE_BYTES]`` uint8): gate rows ``SLICE *
    part ..`` and up rows ``MOE_INTER + SLICE * part ..`` (w13, s13 rows), and
    down's input columns ``SLICE * part ..`` (w2's bytes, s2's E8M0 columns) --
    a TP8 rank's raw planes. ``w13`` ``[E, 2 * MOE_INTER, LATENT / 2]``,
    ``s13`` ``[E, 2 * MOE_INTER, LATENT / 32]``, ``w2`` ``[E, LATENT,
    MOE_INTER / 2]``, ``s2`` ``[E, LATENT, MOE_INTER / 32]``, all uint8."""
    gate = slice(SLICE * part, SLICE * (part + 1))
    up = slice(MOE_INTER + SLICE * part, MOE_INTER + SLICE * (part + 1))
    down = slice(SLICE // 2 * part, SLICE // 2 * (part + 1))
    down_scale = slice(SLICE // MX_BLOCK * part, SLICE // MX_BLOCK * (part + 1))
    experts = w13.shape[0]
    return torch.cat(
        [
            torch.cat([w13[:, gate], w13[:, up]], 1).reshape(experts, -1),
            torch.cat([s13[:, gate], s13[:, up]], 1).reshape(experts, -1),
            w2[:, :, down].reshape(experts, -1),
            s2[:, :, down_scale].reshape(experts, -1),
        ],
        1,
    )


def unslice_planes(rows: torch.Tensor):
    """``slice_planes``'s byte rows (``[experts, SLICE_BYTES]``) back to the
    four planes, ``[experts, 2 * SLICE, LATENT / 2]`` .. ``[experts, LATENT,
    SLICE / 32]``."""
    experts = rows.shape[0]
    shapes = (
        (experts, 2 * SLICE, LATENT // 2),
        (experts, 2 * SLICE, LATENT // MX_BLOCK),
        (experts, LATENT, SLICE // 2),
        (experts, LATENT, SLICE // MX_BLOCK),
    )
    out, at = [], 0
    for shape, nbytes in zip(shapes, PLANE_BYTES):
        out.append(rows[:, at : at + nbytes].reshape(shape))
        at += nbytes
    return out


_GROUPS: dict[tuple[int, ...], object] = {}


def _group_process_groups(ep_ranks: list[int], layout: TpMoeLayout):
    """This rank's slice group's process group. Every rank creates every
    group, in the same order (``new_group`` is collective)."""
    import torch.distributed as dist

    key = tuple(ep_ranks)
    if key not in _GROUPS:
        groups = []
        for g in range(layout.groups):
            members = [ep_ranks[i] for i in layout.members(g)]
            groups.append(dist.new_group(ranks=members))
        _GROUPS[key] = groups
    return _GROUPS[key][layout.group]


@dataclass
class TpMoePlanes:
    """A layer's preshuffled slice planes of its group's experts."""

    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor

    def bases(self, first: int) -> list[int]:
        """The planes' addresses ``first`` experts back: global expert ids
        address a group's planes (``build_moe``'s ``group``)."""
        planes = (self.w13, self.w13_scale, self.w2, self.w2_scale)
        return [p.data_ptr() - first * n for p, n in zip(planes, PLANE_BYTES)]


def reslice_experts(experts, layout: TpMoeLayout, group_pg) -> TpMoePlanes:
    """This rank's slice planes of its group's experts from the ranks' raw
    planes: each rank cuts its own experts in 8 (``slice_planes``), an
    all-to-all inside the group of 8 gives every rank its slice of each
    expert (from source ``s``: experts ``s * E_local ..`` of the group, in
    order), and the planes are preshuffled as the FlyDSL fused MoE reads them
    at TP8 (``moe_shuffle_weight`` / ``moe_shuffle_scale``, gate / up
    interleaved)."""
    import torch.distributed as dist
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

    w13 = experts.w13_weight.data
    s13 = experts.w13_weight_scale.data
    w2 = experts.w2_weight.data
    s2 = experts.w2_weight_scale.data
    raw = [t.view(torch.uint8) for t in (w13, s13, w2, s2)]
    local = raw[0].shape[0]
    _need(
        local * layout.ranks == EXPERTS,
        f"{local} local experts at {layout.ranks} ranks",
    )
    _need(
        raw[0].shape[1:] == (2 * MOE_INTER, LATENT // 2)
        and raw[2].shape[1:] == (LATENT, MOE_INTER // 2),
        f"raw planes {tuple(raw[0].shape)} / {tuple(raw[2].shape)}",
    )
    send = torch.cat([slice_planes(*raw, part) for part in range(TP_SLICE_RANKS)])
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=group_pg)
    del send
    planes = unslice_planes(received)
    gate_up, gate_up_scale, down, down_scale = (p.contiguous() for p in planes)
    del received, planes
    count = layout.group_experts
    w13_tp = moe_shuffle_weight(
        gate_up.view(w13.dtype),
        experts_cnt=count,
        is_guinterleave=True,
        gate_up=True,
    )
    w2_tp = moe_shuffle_weight(
        down.view(w2.dtype),
        experts_cnt=count,
        is_guinterleave=True,
        gate_up=False,
    )
    s13_tp = moe_shuffle_scale(
        gate_up_scale.view(s13.dtype).reshape(-1, gate_up_scale.shape[-1]),
        count,
        is_guinterleave=True,
        gate_up=True,
    )
    s2_tp = moe_shuffle_scale(
        down_scale.view(s2.dtype).reshape(-1, down_scale.shape[-1]),
        count,
        is_guinterleave=True,
        gate_up=False,
    )
    out = TpMoePlanes(
        w13_tp.contiguous(), s13_tp.contiguous(), w2_tp.contiguous(), s2_tp.contiguous()
    )
    for plane, nbytes in zip(
        (out.w13, out.w13_scale, out.w2, out.w2_scale), PLANE_BYTES
    ):
        _need(
            plane.numel() * plane.element_size() == count * nbytes,
            f"a shuffled plane is {plane.numel() * plane.element_size()} B,"
            f" expected {count * nbytes}",
        )
    return out


def reslice_block(block) -> TpMoePlanes | None:
    """The MoE block's slice planes when the part is on and the deployment
    serves it, else None. Called by every rank in the same layer order (the
    all-to-all is collective), before MegaMoE releases the raw planes."""
    stride = layer_stride()
    if stride is None:
        return None
    index = _layer_index(block.prefix)
    if stride > 1 and (index is None or index % stride):
        return None  # every rank skips the same layers: they keep MegaMoE
    from aiter.dist.parallel_state import get_ep_group

    from atom.config import get_current_atom_config

    experts = block.experts
    why = deployment_refusal(get_current_atom_config(), experts)
    if why is not None:
        if not getattr(reslice_block, "_logged", False):
            logger.info("Kimi-K3 DP TP-sliced MoE off: %s", why)
            reslice_block._logged = True
        return None
    if getattr(experts, "_mega_w1", None) is not None:
        # the raw planes are gone (an earlier post-processing built MegaMoE's)
        logger.warning("Kimi-K3 DP TP-sliced MoE off: MegaMoE released the raw planes")
        return None
    ep = get_ep_group()
    try:
        layout = TpMoeLayout(int(ep.world_size), int(ep.rank_in_group))
        group_pg = _group_process_groups(list(ep.ranks), layout)
        # Its checks run before the all-to-all, on shapes every rank shares:
        # a refusal leaves every rank on MegaMoE together.
        return reslice_experts(experts, layout, group_pg)
    except TpMoeUnsupported as error:
        logger.warning("Kimi-K3 DP TP-sliced MoE off for %s: %s", block.prefix, error)
        return None


@dataclass
class _Width:
    """One step width's kernels and scratch: ``rows`` a rank."""

    rows: int
    pack: object
    gather: object
    moe: object
    scatter: object
    gather_routed: object = None
    tail: object = None
    buffers: dict = field(default_factory=dict)


class TpMoeSection:
    """The instance's exchange banks (torch.symm_mem, MORI), launch counters
    and a width's kernels and scratch, shared by every layer: one step's
    layers run one after another."""

    def __init__(
        self,
        layout: TpMoeLayout,
        device: torch.device,
        group_pg,
        capture_rows: frozenset[int] = frozenset(),
    ):
        import mori.allocator  # noqa: F401
        import torch.distributed._symmetric_memory as symm_mem

        from atom.models.kimi_k3.mono.kernels.stages import (
            dp_moe_exchange_gfx1250 as ex,
        )
        from atom.models.kimi_k3.mono.kernels.stages import moe_tdm_gfx1250 as moe

        self.layout = layout
        self.device = device
        # the widths the decode graphs capture (a rank's rows at each capture
        # size): built at the eager warm-up forward ahead of each capture
        self.capture_rows = capture_rows
        self.ex, self.moe = ex, moe
        ranks = layout.ranks
        gather_bytes = ex.gather_bank_bytes(ranks, MAX_RANK_ROWS)
        scatter_bytes = ex.scatter_bulk_bank_bytes(ranks, MAX_RANK_ROWS)
        # the fused tail's banks (``k2_dp_gfx1250.build_scatter_norm_up``):
        # its own, as its chunks a destination differ from the scatter's
        nbytes = gather_bytes + 2 * scatter_bytes
        symm_mem.set_backend("MORI")
        self.banks = symm_mem.empty(nbytes, dtype=torch.uint8, device=device)
        self.banks.zero_()
        torch.cuda.synchronize(device)
        ptrs = list(symm_mem.rendezvous(self.banks, group_pg).buffer_ptrs)
        _need(len(ptrs) == ranks and all(ptrs), "symm_mem mapped no peer")
        self.gather_peers = torch.tensor(ptrs, dtype=torch.int64, device=device)
        self.scatter_peers = self.gather_peers + gather_bytes
        self.tail_peers = self.scatter_peers + scatter_bytes
        i32 = {"dtype": torch.int32, "device": device}
        self.gather_epochs = torch.zeros(ex.MAX_CTAS, **i32)
        self.scatter_epochs = torch.zeros(ex.MAX_CTAS, **i32)
        # the bulk scatter's per-destination push counters (monotonic)
        self.scatter_counters = torch.zeros(ranks, **i32)
        # the fused tail's: push counters, CTA epochs, row flags and epochs
        self.tail_counters = torch.zeros(ranks, **i32)
        self.tail_epochs = torch.zeros(ex.MAX_CTAS, **i32)
        self.tail_flags = torch.zeros(ex.MAX_CTAS, **i32)
        self.tail_row_epochs = torch.zeros(ex.MAX_CTAS, **i32)
        self.tail_eps: float | None = None
        tokens = ranks * MAX_RANK_ROWS
        self.moe_flags = torch.zeros(
            max(tokens * TOPK, EXPERTS) * moe.FLAG_WORDS, **i32
        )
        self.moe_state = torch.zeros(moe.MOE_STATE_WORDS, **i32)
        self.widths: dict[int, _Width] = {}
        self._row_counts: dict[int, torch.Tensor] = {}

    def serves(self, rows: int) -> bool:
        """Whether a step of ``rows`` rows a rank, agreed across DP, runs
        here: only the widths the decode graphs capture (``capture_rows``,
        the same on every rank). Each is built and first launched at the
        eager warm-up forward ahead of its capture -- never inside a capture,
        where a first launch records the wrong graph -- and an eager step at
        any other width stays on MegaMoE rather than compiling one
        mid-serving (a GSM8K run's mixed steps hit dozens, ~40 s each)."""
        if not 1 <= rows <= MAX_RANK_ROWS or rows not in self.capture_rows:
            return False
        from atom.utils.forward_context import get_forward_context

        context = get_forward_context().context
        return (
            context is not None
            and bool(getattr(context, "running_tokens_are_unified", False))
            and int(context.running_tokens) == rows
            and not getattr(context.forward_mode, "tbo_collective_active", False)
        )

    def _all_rows(self, rows: int) -> torch.Tensor:
        """A device i32 of ``rows``: every row real (no pass count given)."""
        held = self._row_counts.get(rows)
        if held is None:
            held = torch.full((1,), rows, dtype=torch.int32, device=self.device)
            self._row_counts[rows] = held
        return held

    def _width(self, rows: int) -> _Width:
        width = self.widths.get(rows)
        if width is None:
            ex, layout = self.ex, self.layout
            ranks, group = layout.ranks, layout.expert_range
            tokens = ranks * rows
            width = _Width(
                rows,
                ex.build_row_pack(rows),
                ex.build_row_gather(ranks, rows, bank_rows=MAX_RANK_ROWS),
                # a task's M tiles capped: past 48 tokens a hot expert's picks
                # split into several union entries instead
                self.moe.build_moe(
                    tokens,
                    group=group,
                    max_pick_tiles=MAX_PICK_TILES,
                    down_direct=moe_down_direct(tokens),
                ),
                ex.build_scatter_bulk(ranks, rows, group, bank_rows=MAX_RANK_ROWS),
            )
            # D's routing, the pack and the gather in one launch (``forward``'s
            # ``logits``): no top-k or pack launch ahead of the exchange
            width.gather_routed = ex.build_row_gather_routed(
                ranks, rows, bank_rows=MAX_RANK_ROWS
            )
            i32 = {"dtype": torch.int32, "device": self.device}
            bf16 = {"dtype": torch.bfloat16, "device": self.device}
            width.buffers = {
                "packed": torch.zeros(rows, ex.ROW_WORDS, **i32),
                "latent": torch.empty(tokens, ex.LATENT_WORDS, **i32),
                "scales": torch.empty(tokens, ex.SCALE_WORDS, **i32),
                "ids": torch.empty(tokens, TOPK, **i32),
                "weights": torch.empty(tokens, TOPK, **i32),
                "inter": torch.empty(tokens * TOPK, self.moe.INTER_ROW_WORDS, **i32),
                "grouped": torch.empty(tokens * TOPK, LATENT, **bf16),
                "routed": torch.empty(rows, LATENT, **bf16),
            }
            self.widths[rows] = width
            if layout.rank == 0:
                logger.info(
                    "Kimi-K3 DP TP-sliced MoE: built the %d-row width (%d tokens)",
                    rows,
                    tokens,
                )
        return width

    def forward(
        self,
        planes: TpMoePlanes,
        latent: torch.Tensor,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        logits: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        tail=None,
    ) -> torch.Tensor:
        """The routed rows (``[rows, LATENT]`` bf16) of this rank's tokens:
        ``latent`` ``[rows, LATENT]`` bf16, their logical routes (a pad row's
        -1) and weights (f32). With ``logits`` (bf16 ``[rows, EXPERTS]``),
        ``bias`` (the router's FP32 correction bias) and ``valid`` (one i32 on
        the device: the step's real rows) in place of the routes, the routing
        is the gather's (``build_row_gather_routed``: D's production
        ``biased_grouped_topk`` bit for bit) and no pack launches. ``tail``
        (``(norm_weight, up_weight, eps)``: the routed norm's bf16 gain and
        eps, the latent up-projection's plain bf16 ``[HIDDEN, LATENT]``): the
        scatter, the routed norm and the up-projection in one launch
        (``build_scatter_norm_up``), returning ``[rows, HIDDEN]``."""
        rows = latent.shape[0]
        width = self._width(rows)
        b = width.buffers
        stream = torch.cuda.current_stream()
        latent = latent.contiguous()
        rank = self.layout.rank
        if logits is not None:
            if valid is None:
                valid = self._all_rows(rows)
            width.gather_routed.launcher(
                latent.data_ptr(), logits.contiguous().data_ptr(), bias.data_ptr(),
                valid.data_ptr(), b["latent"].data_ptr(), b["scales"].data_ptr(),
                b["ids"].data_ptr(), b["weights"].data_ptr(),
                self.gather_peers.data_ptr(), self.gather_epochs.data_ptr(), rank,
                stream=stream,
            )  # fmt: skip
        else:
            ids = topk_ids.to(torch.int32).contiguous()
            weights = topk_weights.to(torch.float32).contiguous()
            width.pack.launcher(
                latent.data_ptr(), ids.data_ptr(), weights.data_ptr(),
                b["packed"].data_ptr(), stream=stream,
            )  # fmt: skip
            width.gather.launcher(
                b["packed"].data_ptr(), b["latent"].data_ptr(),
                b["scales"].data_ptr(), b["ids"].data_ptr(), b["weights"].data_ptr(),
                self.gather_peers.data_ptr(), self.gather_epochs.data_ptr(), rank,
                stream=stream,
            )  # fmt: skip
        w13, w13s, w2, w2s = planes.bases(self.layout.first)
        width.moe.launcher(
            b["ids"].data_ptr(), b["latent"].data_ptr(), b["scales"].data_ptr(),
            w13, w13s, w2, w2s, b["inter"].data_ptr(), b["grouped"].data_ptr(),
            self.moe_flags.data_ptr(), self.moe_state.data_ptr(), stream=stream,
        )  # fmt: skip
        if tail is not None:
            norm_weight, up_weight, eps = tail
            kernel = self._tail(width, eps)
            kernel.launcher(
                b["grouped"].data_ptr(), b["ids"].data_ptr(), b["weights"].data_ptr(),
                self.tail_peers.data_ptr(), self.tail_counters.data_ptr(),
                self.tail_epochs.data_ptr(), norm_weight.data_ptr(),
                up_weight.data_ptr(), b["normed"].data_ptr(), b["up"].data_ptr(),
                self.tail_flags.data_ptr(), self.tail_row_epochs.data_ptr(), rank,
                stream=stream,
            )  # fmt: skip
            return b["up"]
        width.scatter.launcher(
            b["grouped"].data_ptr(), b["ids"].data_ptr(), b["weights"].data_ptr(),
            b["routed"].data_ptr(), self.scatter_peers.data_ptr(),
            self.scatter_counters.data_ptr(), self.scatter_epochs.data_ptr(),
            rank, stream=stream,
        )  # fmt: skip
        return b["routed"]

    def _tail(self, width, eps: float):
        """The width's fused tail, built at its first call (every layer's
        routed norm has the one eps)."""
        if width.tail is None:
            from atom.models.kimi_k3.mono.kernels.stages import k2_dp_gfx1250 as k2dp

            if self.tail_eps is not None and self.tail_eps != eps:
                raise ValueError(f"routed norm eps {eps} after {self.tail_eps}")
            self.tail_eps = eps
            rows = width.rows
            group_rows = next(g for g in k2dp.GROUP_ROWS_CHOICES if g >= rows)
            width.tail = k2dp.build_scatter_norm_up(
                self.layout.ranks, rows, self.layout.expert_range, MAX_RANK_ROWS,
                group_rows, eps,
            )  # fmt: skip
            bf16 = {"dtype": torch.bfloat16, "device": self.device}
            width.buffers["normed"] = torch.empty(rows, LATENT, **bf16)
            width.buffers["up"] = torch.empty(rows, HIDDEN, **bf16)
        return width.tail


_SECTION: list[TpMoeSection] = []


def install_dp_tpmoe(model, atom_config) -> int:
    """Arm every MoE block that holds slice planes (``reslice_block`` ran at
    load) with the instance's section; the number armed. Every rank arms the
    same blocks: the planes exist on all ranks or none."""
    from aiter.dist.parallel_state import get_ep_group

    from atom.models.kimi_k3.mono.k2_dp import _moe_layers

    blocks = [
        moe for _, moe in _moe_layers(model) if getattr(moe, "dp_tpmoe_planes", None)
    ]
    if not blocks:
        return 0
    ep = get_ep_group()
    layout = TpMoeLayout(int(ep.world_size), int(ep.rank_in_group))
    if not _SECTION:
        spec = atom_config.speculative_config
        verify_rows = 1 + (int(spec.num_speculative_tokens or 0) if spec else 0)
        sizes = atom_config.compilation_config.cudagraph_capture_sizes or []
        capture_rows = frozenset(int(bs) * verify_rows for bs in sizes)
        _SECTION.append(
            TpMoeSection(
                layout,
                blocks[0].experts.w13_weight.device,
                ep.device_group,
                capture_rows,
            )
        )
    section = _SECTION[0]
    registry = atom_config.compilation_config.static_forward_context
    for moe in blocks:
        registered = registry.setdefault(moe.prefix, moe)
        _need(registered is moe, f"{moe.prefix} names another module")
        moe.dp_tpmoe = section
    logger.info(
        "Kimi-K3 DP TP-sliced MoE armed on %d MoE layers: %d ranks, group %d"
        " (experts %d..%d), slice %d, up to %d rows a rank",
        len(blocks),
        layout.ranks,
        layout.group,
        layout.first,
        layout.first + layout.group_experts - 1,
        layout.slice,
        MAX_RANK_ROWS,
    )
    return len(blocks)
