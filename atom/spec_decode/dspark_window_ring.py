# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A sliding-window DSpark draft's window ring, kept in a Kimi KDA state slot.

Which drafts read a sliding window, and how long their ring is, is
`draft_window.windowed_draft` / `DraftWindow.ring_tokens`, the same answer the
MiniMax-M3.1 draft's ring (`draft_window_state`) gets. Where it lives differs:
a target without per-request state lets the draft own the state
(`DSparkConfig.draft_window_state`); a Kimi-K3.1 target already owns it (the
KDA recurrent state), and the runner holds one state owner. The window must
also travel inside the KDA checkpoint image: a resume restores the KDA state
at its position, which no prefill can rewind to rebuild the window from. So
for a Kimi target the ring is a plane of the KDA state entry (this module),
and `draft_window_refusal` refuses `draft_window_state` there.

The released Kimi-K3.1 draft (`K3DSparkGQASWAModel`) attends at most the last
``W = sliding_window`` keys of a row, so its KV need not ride the target's
paged pool, whose per-block cost charges the draft for every token of every
context. Each request keeps the draft's K/V in a ring of ``R`` positions
instead, stored in the request's KDA state slot beside the recurrent state:

* position ``p`` of the request in slot ``s`` sits at ring slot
  ``s * R + p % R``, which is also its row in the flat K/V view the block read
  pages through (``R`` is a whole number of ``page_tokens`` pages);
* a tag plane holds, per ring slot, the position whose context K/V was last
  written there, or -1. A context write sets it and a block row clears it. A
  rejected verify row is tagged too; it lies inside the next block, whose
  rows overwrite it before any read;
* the ring is a PAGE checkpoint plane like the KDA state, so a prefix hit --
  from HBM or restored by LMCache -- brings back the window with the state,
  and relocation and a Mooncake P/D transfer move it with the slot.

What has to hold for a read to be exact, and why it does:

* After each target forward ending at ``e`` the ring holds ``[e - R, e)``:
  the forward writes the last ``R`` of its own positions, and earlier
  forwards wrote the rest. ``R >= W + page_tokens + 2 * mtp_k``
  (`DraftWindow.read_tokens`, lookahead ``2 * mtp_k``) keeps every key a
  block row reads (``(P - W, P]``, ``P <= anchor + T``) from being
  overwritten by the verify rows (up to ``anchor + mtp_k``) and block rows
  written before it, with a page of slack for the page-aligned table, and
  keeps the same true for a decode-time image, which copies the live ring as
  the last verify window left it.
* A checkpoint image at ``P`` gets the window ``[P - R, P)`` exactly: the
  runtime ring is copied into the image's slot BEFORE the forward's writes
  (it holds ``[s - R, s)`` for a forward starting at ``s``), and the rows
  ``[max(s, P - R), P)`` are then written into the image's slot too.

The tags make the read safe beyond those invariants: a row starts no
earlier than the first page whose whole run up to the anchor is tagged
(its own page excepted, `dspark_fused_prep.ring_block_meta`).

Pure numpy/torch, so the arithmetic is testable without the GPU stack.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from atom.spec_decode.draft_window import DraftWindow

# The targets whose state slot hosts the ring: the KDA state's.
RING_HOST_MODEL_TYPES = ("kimi_linear",)


@dataclass(frozen=True)
class DSparkWindowRing:
    """One deployment's ring, per rank: `draft_window` its geometry, with one
    ring entry a read page (``block_size == read_page``), and its storage."""

    layers: int
    kv_heads: int  # per rank
    head_dim: int
    draft_window: DraftWindow
    kv_dtype: torch.dtype

    @property
    def window(self) -> int:
        return self.draft_window.window

    @property
    def ring_tokens(self) -> int:
        return self.draft_window.ring_tokens

    @property
    def page_tokens(self) -> int:
        return self.draft_window.block_size

    @property
    def pages(self) -> int:
        return self.ring_tokens // self.page_tokens

    @property
    def kv_plane_bytes(self) -> int:
        """One of K or V of one layer, one slot."""
        return self.ring_tokens * self.kv_heads * self.head_dim * self.kv_dtype.itemsize

    @property
    def tag_plane_bytes(self) -> int:
        return self.ring_tokens * torch.int32.itemsize

    @property
    def slot_bytes(self) -> int:
        return 2 * self.layers * self.kv_plane_bytes + self.tag_plane_bytes

    def plane_shapes(self) -> list[tuple[int, int]]:
        """`(per_layer_bytes, num_layers)` of the K/V plane, then the tag plane."""
        return [(self.kv_plane_bytes, 2 * self.layers), (self.tag_plane_bytes, 1)]

    def layout(self) -> str:
        return (
            f":dspark-ring=layers:{2 * self.layers},tokens:{self.ring_tokens},"
            f"kv-heads:{self.kv_heads},head-dim:{self.head_dim},"
            f"dtype:{self.kv_dtype},window:{self.window},tag:{torch.int32}"
        )

    def kv_page_view(self, kv: torch.Tensor, layer: int):
        """Layer ``layer``'s K and V as ``[slots * pages, page, HKV, D]``."""
        n = kv.shape[1] * self.pages
        shape = (n, self.page_tokens, self.kv_heads, self.head_dim)
        return kv[2 * layer].view(shape), kv[2 * layer + 1].view(shape)


def dspark_window_ring(config) -> DSparkWindowRing | None:
    """The ring this deployment runs: a sliding-window draft
    (`draft_window.windowed_draft`) beside a target whose state slot hosts it
    (`RING_HOST_MODEL_TYPES`). None otherwise, and None where the draft owns
    its window as per-request state (`draft_window.draft_window`), which a
    Kimi target refuses at startup (`draft_window_refusal`)."""
    spec = getattr(config, "speculative_config", None)
    hf = getattr(spec, "draft_model_hf_config", None)
    target = getattr(config, "hf_config", None)
    if hf is None or target is None:
        return None
    from atom.utils import get_hf_text_config

    if get_hf_text_config(target).model_type not in RING_HOST_MODEL_TYPES:
        return None
    from atom.spec_decode.draft_window import draft_window, windowed_draft

    window = windowed_draft(config)
    if window is None or draft_window(config) is not None:
        return None
    from atom.config import kv_cache_torch_dtype

    tp = int(getattr(config, "tensor_parallel_size", 1) or 1)
    total_kv = int(hf.num_key_value_heads)
    head_dim = getattr(hf, "head_dim", None) or (
        hf.hidden_size // hf.num_attention_heads
    )
    return DSparkWindowRing(
        layers=int(hf.num_hidden_layers),
        # QKVParallelLinear's per-rank count: replicated below one head a rank.
        kv_heads=max(1, total_kv // tp),
        head_dim=int(head_dim),
        # One ring entry is one read page, so the ring is whole pages and its
        # length counts the read page's slack (`DraftWindow.read_tokens`).
        draft_window=replace(window, block_size=window.read_page),
        kv_dtype=kv_cache_torch_dtype(spec.draft_kv_dtype),
    )


# ---- host side: which rows a forward writes, and where -------------------


def ring_ctx_slots(
    positions: np.ndarray,  # [n] the forward's positions, request-major
    seqlens_q: np.ndarray,  # [reqs] tokens each request scheduled
    row_slots: np.ndarray,  # [reqs] each request's state slot, -1 for none
    window: DraftWindow,  # the ring's geometry (`DSparkWindowRing.draft_window`)
    out: np.ndarray,  # [n] int64 ring slot, -1 where not written
) -> np.ndarray | None:
    """Ring slots for the rows `DraftWindow.context_rows` keeps (each request's
    last ``ring_tokens`` positions of this forward), at ``s * R + p % R``; -1
    for the rest. Returns the written token indices, or None when every token
    is written (every decode, and a prefill no longer than R)."""
    n = int(positions.shape[0])
    if n == 0:
        return None
    seqlens_q = np.asarray(seqlens_q, dtype=np.int64)
    req = np.repeat(np.arange(seqlens_q.shape[0]), seqlens_q)
    ends = np.cumsum(seqlens_q)
    seq_ends = np.zeros(seqlens_q.shape[0], dtype=np.int64)
    seq_ends[seqlens_q > 0] = positions[ends[seqlens_q > 0] - 1] + 1
    keep = window.context_rows(positions, req, seq_ends, row_slots)
    R = window.ring_tokens
    slots = np.asarray(row_slots, dtype=np.int64)[req]
    np.copyto(out[:n], np.where(keep, slots * R + positions % R, -1))
    if keep.all():
        return None
    return np.flatnonzero(keep)


def ring_checkpoint_rows(
    targets,  # [(row, dst_slot, offset, is_end, runtime_slot)]
    cu_seqlens: np.ndarray,  # [reqs + 1] token offsets of the forward's rows
    starts: np.ndarray,  # [reqs] first position of each row's forward
    ring_tokens: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """The extra writes that make a midstep image's window exact.

    Returns the forward's token indices and ring slots of ``[max(s, P - R), P)``
    in each target's image slot, and the ``(runtime, image)`` slot pairs whose
    ring is copied before any write (``P = start + offset``)."""
    toks, slots, pairs = [], [], []
    for row, dst, off, _is_end, runtime in targets:
        if dst == runtime:
            continue
        start = int(starts[row])
        p = start + int(off)
        first = max(start, p - ring_tokens)
        pos = np.arange(first, p, dtype=np.int64)
        toks.append(int(cu_seqlens[row]) + pos - start)
        slots.append(int(dst) * ring_tokens + pos % ring_tokens)
        pairs.append((int(runtime), int(dst)))
    if not toks:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, pairs
    return np.concatenate(toks), np.concatenate(slots), pairs


class WindowRingPlanner:
    """The ring's host side, owned by the Kimi builder (``ring_planner``):
    its tensors, each step's write plan, midstep images' windows, slot copies,
    and its planes in the order a checkpoint and the offload tier stream them.
    Pure numpy/torch, so the CPU lane tests it."""

    def __init__(self, ring: DSparkWindowRing):
        self.ring = ring
        self._plan = None

    def allocate(self, num_slots: int, device) -> dict:
        """The ring's tensors for ``num_slots`` state slots, as runner
        attributes: layer l's K is plane 2l and its V plane 2l+1, each a
        slot-major run of `pages` pages the block read pages through; the tag
        store has one element past the plane, where a scatter with no slot
        lands."""
        ring, R = self.ring, self.ring.ring_tokens
        store = torch.full((num_slots * R + 1,), -1, dtype=torch.int32, device=device)
        return {
            "dspark_ring_kv": torch.zeros(
                (2 * ring.layers, num_slots, R, ring.kv_heads, ring.head_dim),
                dtype=ring.kv_dtype,
                device=device,
            ),
            "dspark_ring_tag_store": store,
            "dspark_ring_tag": store[: num_slots * R].view(1, num_slots, R),
        }

    @staticmethod
    def planes(kv: torch.Tensor, tag: torch.Tensor) -> list[torch.Tensor]:
        """The ring's checkpoint planes, in `plane_shapes` order."""
        return [kv, tag]

    def entry_views(self, kv, tag, slot: int) -> list[torch.Tensor]:
        """Slot ``slot``'s bytes, plane by plane and layer by layer: the order
        `planes` stream them, which the offload tier's load scatters back."""
        return [
            plane[layer, slot : slot + 1]
            for plane in self.planes(kv, tag)
            for layer in range(plane.shape[0])
        ]

    @staticmethod
    def copy_slots(kv, tag, pairs) -> None:
        """Copy the ring of each ``(src, dst)`` slot pair, tags included."""
        dsts, srcs = [], []
        for src, dst in pairs:
            if src == dst:
                continue
            dsts += [kv[:, dst], tag[:, dst]]
            srcs += [kv[:, src], tag[:, src]]
        if dsts:
            torch._foreach_copy_(dsts, srcs)

    def stage(
        self, batch, positions, seqlens_q, ctx_slots, row_slots, rows, width
    ) -> None:
        """A forward's writes: each scheduled token's ring slot (or -1) into
        ``ctx_slots``, -1 out to ``rows``; each batch row's state slot into
        ``row_slots``, -1 out to ``width``; and the plan `take` hands the
        draft's context write. A stale pad would write or read another
        request's ring."""
        reqs = len(seqlens_q)
        slots = DraftWindow.request_slots(batch, reqs)
        n = int(np.asarray(seqlens_q).sum())
        written = ring_ctx_slots(
            positions[:n], seqlens_q, slots, self.ring.draft_window, ctx_slots
        )
        ctx_slots[n:rows] = -1
        row_slots[:reqs] = slots
        row_slots[reqs:width] = -1
        cu = np.concatenate(([0], np.cumsum(seqlens_q, dtype=np.int64)))
        # Each row's first position, which a midstep offset counts from.
        starts = positions[np.minimum(cu[:-1], max(n - 1, 0))].astype(np.int64)
        self._plan = {
            "rows": written,
            "ckpt_toks": None,
            "ckpt_slots": None,
            "ckpt_pairs": [],
            "starts": starts,
            "cu": cu,
        }

    def plan_checkpoints(self, found) -> None:
        """Add a midstep image's window to this step's plan."""
        if self._plan is None:
            # The image would keep its scratch slot's last tenant's window.
            raise RuntimeError(
                "DSpark window ring: a midstep image with no staged write plan"
            )
        plan = self._plan
        plan["ckpt_toks"], plan["ckpt_slots"], plan["ckpt_pairs"] = (
            ring_checkpoint_rows(
                found, plan["cu"], plan["starts"], self.ring.ring_tokens
            )
        )

    def take(self) -> dict:
        """This step's plan, once: ``rows`` the forward's token indices written
        into the live rings (None for all), ``ckpt_pairs`` the ``(runtime,
        image)`` slots copied before any write, ``ckpt_toks`` / ``ckpt_slots``
        the image windows' rows and ring slots. No ReplaySSM fork reaches
        here: under PAGE checkpoints admission never forks a slot
        (`BlockManager`), so a request's ring only moves by relocation."""
        if self._plan is None:
            raise RuntimeError(
                "DSpark window ring: no staged write plan for this forward"
            )
        plan, self._plan = self._plan, None
        return plan


# ---- device side: the block read's page geometry ----------------------------


def window_table_cols(window: int, page_tokens: int) -> int:
    """Pages a row's table needs: ``window`` keys starting anywhere inside a
    page of ``page_tokens`` span ``cdiv(window - 1, E) + 1`` pages."""
    return (window - 1 + page_tokens - 1) // page_tokens + 1
