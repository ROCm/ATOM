# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""aiter's A8W4 MoE expert layout (gfx950) in its two gate / up layouts (aiter's ``GateMode``): Mono's own padded copy
of the experts (``GateMode.INTERLEAVE``) and ATOM's own MXFP4 experts as Mono reads them in place
(``GateMode.SEPARATED``); ``expert_address`` addresses both.

``GateMode.INTERLEAVE`` is the layout ATOM's ``Mxfp4MoEMethod`` (``atom/model_ops/moe.py``) holds only with
``is_guinterleave`` (MXFP8 activations, ``ATOM_MOE_GU_ITLV`` or gfx1250); on gfx950 with neither, ATOM keeps the
intermediate unpadded and gate / up as two halves (``GateMode.SEPARATED``: ``separated_row_group``). Mono's own copy
creates, per layer, zero-filled tensors with the intermediate ``I`` padded to ``P`` (a multiple of 256) and every
expert ``e`` (a fused shared expert is the last slot):

- ``w13`` [E, 2 P, H / 2]: gate rows at ``0 .. I``, up rows at ``P .. P + I``;
- ``w13_scale`` [E, 2 P, H / 32] (E8M0, zeros in the padding);
- ``w2`` [E, H, P / 2]: K (the intermediate) padded with zero codes;
- ``w2_scale`` [E, H, P / 32];

then lays them out as aiter's ``moe_shuffle_weight`` / ``moe_shuffle_scale`` do (gfx950, ``is_guinterleave=True``):
gate / up interleaved per 16-row block, then the (16, 16) shuffle of ``atom.mono.weights.packing``'s
``pack_a16w4_weight`` / ``pack_a16w4_scale``. After that, for an expert's [N, K] weight (``N = 2 P``
for ``w13``, ``H`` for ``w2``) in **16-row blocks** ``b`` and **128-K steps** ``s``
(``S = K / 128`` steps; ``w13``'s blocks interleave gate and up: block ``2 j`` is gate rows
``16 j ..``, block ``2 j + 1`` up rows ``16 j ..``):

- weights: unit ``(b, s)`` is 1 KiB at byte ``(b * S + s) * 1024``; lane ``l``'s 16 bytes at
  ``16 l`` hold row ``l % 16`` of the block, K ``32 (l // 16) .. + 31`` (two codes a byte, the
  even element low). That is ``gemv.pack_weight``'s unit, so the MFMA reads it unchanged;
- scales: the code of (block ``b``, step ``s``, lane ``l``) is byte ``2 (s % 2) + b % 2`` of
  dword ``((b // 2) * S / 2 + s // 2) * 64 + l``: a dword per lane holds two blocks x two
  steps. The tensor is 2D ``[E * N, K / 32]`` uint8 (row-major in memory, as above).

That is aiter's ``shuffle_scale`` byte of (row, K group), ``atom.mono.device.mx.scale_index``; ``expert_address``
computes it per (row group, K step) for lane 0, as ``LineMoE`` issues it.

Expert ``e``'s weights start at byte ``e * N * K / 2`` and its scales at ``e * N * K / 32``.
This module builds that layout from row-major MXFP4 (``atom_experts``) and checks it (the
``aiter.a8w4.moe`` / ``aiter.e8m0.moe`` layouts of ``weights.source``).
"""

import torch

from atom.models.qwen38.mono.kernels.weights.layer import MXLinear
from atom.mono.plan.shard import padded
from atom.mono.weights.packing import pack_a16w4_scale, pack_a16w4_weight

PAD_ALIGN = 256  # Atom pads the intermediate (and hidden) to a multiple of 256
FP4X2 = getattr(torch, "float4_e2m1fn_x2", torch.uint8)


SCALE_K_ALIGN = (
    256  # aiter's ``shuffle_scale`` pads the scale codes' K / 32 to a multiple of 8
)


def _separated(gate_mode) -> bool:
    """Whether ``gate_mode`` (aiter's ``GateMode``; None: the down projection, no gate / up) is ``SEPARATED``: gate
    rows, then up rows."""
    if gate_mode is None:
        return False
    from aiter.ops.flydsl.moe_common import GateMode

    return GateMode(gate_mode) == GateMode.SEPARATED


def scale_k_stored(k_stored: int) -> int:
    """The scale codes' stored K of a slot whose weights store K ``k_stored``: rounded up to ``SCALE_K_ALIGN``
    (aiter's ``shuffle_scale``; not ``PAD_ALIGN``, ATOM's intermediate padding). The one rule for the codes' slot
    stride (``scale_slot_bytes``) and their K-step pairs (``expert_address``)."""
    return padded(k_stored, SCALE_K_ALIGN)


def scale_slot_bytes(n_stored: int, k_stored: int) -> int:
    """One expert slot's E8M0 scale codes in bytes (one a row and 32 K of ``scale_k_stored``)."""
    return n_stored * scale_k_stored(k_stored) // 32


def separated_row_group(rg, rows_per_half: int):
    """The stored row group of logical row group ``rg`` (gate / up interleaved: ``2 j + half``) in
    ``GateMode.SEPARATED`` halves of ``rows_per_half`` rows each: ``half x rows_per_half / 16 + j``. Ints, tensors or
    traced values.
    """
    return (rg % 2) * (rows_per_half // 16) + rg // 2


def expert_address(rg, st, n_stored: int, k_stored: int, gate_mode):
    """Where one expert slot holds the weight unit and the scale code of its row group ``rg`` (gate_up: gate / up
    interleaved, ``2 j + half``) and K step ``st``, in aiter's A8W4 layout: -> (``unit``, ``dword``, ``byte``).

    - ``unit``: the 16 x 128 weight unit's index in the slot (1 KiB units; block-FP8's 2 KiB units alike);
    - ``dword``: lane 0's scale dword in the slot's codes (lane ``l``: ``dword + l``); a slot holds
      ``scale_k_stored(k_stored) / 256`` K-step pairs per row-group pair;
    - ``byte``: the code's byte in that dword.

    ``gate_mode`` (aiter's ``GateMode``, or None for the down projection): ``SEPARATED``, gate_up stored as two halves
    of ``n_stored / 2`` rows (ATOM's own tensors), row group ``rg`` at ``separated_row_group``; then the dword's other
    row group is a row group of the same half, not the paired gate / up one (``shares_scale_dword``).
    ``n_stored`` / ``k_stored``: the slot's stored rows and K. Ints, tensors or traced values (``LineMoE``'s issue
    helpers, ``moe._w_issue`` / ``_s_issue`` / ``_code``, call it).
    """
    prg = separated_row_group(rg, n_stored // 2) if _separated(gate_mode) else rg
    unit = prg * (k_stored // 128) + st
    dword = ((prg // 2) * (scale_k_stored(k_stored) // 256) + st // 2) * 64
    byte = 2 * (st % 2) + prg % 2
    return unit, dword, byte


def shares_scale_dword(gate_mode) -> bool:
    """Whether row groups ``2 j`` and ``2 j + 1`` (a gate / up pair) read one scale dword (``expert_address``): in
    ``GateMode.INTERLEAVE`` (and the down projection, ``None``); not in ``GateMode.SEPARATED`` halves, where they lie
    ``n_stored / 32`` row groups apart.
    """
    return not _separated(gate_mode)


# ------------------------------------------------------------------ shuffles (aiter's, gfx950)


def _interleaved_rows(x: torch.Tensor) -> torch.Tensor:
    """[E, N, C] with gate rows ``0 .. N / 2`` and up rows ``N / 2 .. N`` -> its 16-row blocks gate / up interleaved
    (``2 j``: gate rows ``16 j ..``; ``2 j + 1``: up rows ``16 j ..``), aiter's gfx950 ``is_guinterleave`` row order.
    """
    e, n, c = x.shape
    return x.reshape(e, 2, n // 32, 16, c).transpose(1, 2).reshape(e, n, c)


def shuffle_weight(w: torch.Tensor, gate_up: bool) -> torch.Tensor:
    """aiter ``shuffle_weight(layout=(16, 16), is_guinterleave=True)`` of [E, N, K / 2] bytes: with ``gate_up``
    (``GateMode.INTERLEAVE``) the 16-row blocks interleaved, then ``packing.pack_a16w4_weight``'s (16, 16) shuffle.
    Without ``gate_up`` it is the ``GateMode.SEPARATED`` (plain ``shuffle_weight``) layout too.
    """
    e, n, kb = w.shape
    w = w.view(torch.uint8)
    if gate_up:
        w = _interleaved_rows(w)
    return pack_a16w4_weight(w).reshape(e, n, kb)


def shuffle_scale(s: torch.Tensor, experts: int, gate_up: bool) -> torch.Tensor:
    """aiter ``shuffle_scale(is_guinterleave=True)`` of [E * N, K / 32] codes (K / 32 % 8 == 0): with ``gate_up``
    (``GateMode.INTERLEAVE``) the 16-row blocks interleaved, then ``packing.pack_a16w4_scale``'s shuffle. Without
    ``gate_up`` it is the ``GateMode.SEPARATED`` (plain ``shuffle_scale``) layout too.
    """
    rows, kg = s.shape
    s = s.view(torch.uint8)
    if kg % 8:
        raise ValueError(
            f"shuffle_scale: K / 32 = {kg} must be a multiple of 8 (pad K to 256)"
        )
    if rows % experts or rows // experts % 32:
        raise ValueError(
            f"shuffle_scale: {rows} rows must be {experts} experts of a multiple of 32 rows each"
        )
    if gate_up:
        s = _interleaved_rows(s.reshape(experts, rows // experts, kg))
    # (``pack_a16w4_scale`` pads the rows to 256: the layout is row-tile major, so the first ``rows`` are these)
    return pack_a16w4_scale(s.reshape(rows, kg))[: rows * kg].reshape(rows, kg)


# ------------------------------------------------------------------ Atom's tensors from row-major MXFP4


def atom_experts(
    gate: MXLinear,
    up: MXLinear,
    down: MXLinear,
    experts: int,
    shared: tuple[MXLinear, MXLinear, MXLinear] | None,
) -> dict[str, torch.Tensor]:
    """The four tensors Atom holds for one layer's experts (fused shared expert last), from
    row-major MXFP4 stacked per expert: ``gate`` / ``up`` [E * I, H / 2] (codes [E * I, H / 32]),
    ``down`` [E * H, I / 2]; ``shared`` (gate, up, down) of one expert, or None.
    -> ``w13``, ``w13_scale``, ``w2``, ``w2_scale`` (weights in ``float4_e2m1fn_x2`` where torch
    has it, carrying ``is_shuffled = True``, as Atom's)."""
    inter = gate.packed.shape[0] // experts
    hidden = gate.packed.shape[1] * 2
    mats = [(gate.packed.view(experts, inter, -1), gate.codes.view(experts, inter, -1))]
    mats += [(up.packed.view(experts, inter, -1), up.codes.view(experts, inter, -1))]
    mats += [
        (down.packed.view(experts, hidden, -1), down.codes.view(experts, hidden, -1))
    ]
    if shared is not None:
        mats = [
            (torch.cat((p, s.packed[None])), torch.cat((c, s.codes[None])))
            for (p, c), s in zip(mats, shared, strict=True)
        ]
    slots, p_, dev = mats[0][0].shape[0], padded(inter, PAD_ALIGN), gate.packed.device
    w13 = torch.zeros(slots, 2 * p_, hidden // 2, dtype=torch.uint8, device=dev)
    s13 = torch.zeros(slots, 2 * p_, hidden // 32, dtype=torch.uint8, device=dev)
    for half, (p, c) in enumerate(mats[:2]):
        w13[:, half * p_ : half * p_ + inter] = p
        s13[:, half * p_ : half * p_ + inter] = c
    w2 = torch.zeros(slots, hidden, p_ // 2, dtype=torch.uint8, device=dev)
    s2 = torch.zeros(slots, hidden, p_ // 32, dtype=torch.uint8, device=dev)
    w2[:, :, : inter // 2] = mats[2][0]
    s2[:, :, : inter // 32] = mats[2][1]
    out = {
        "w13": shuffle_weight(w13, True).view(FP4X2),
        "w13_scale": shuffle_scale(s13.reshape(-1, hidden // 32), slots, True),
        "w2": shuffle_weight(w2, False).view(FP4X2),
        "w2_scale": shuffle_scale(s2.reshape(-1, p_ // 32), slots, False),
    }
    out["w13"].is_shuffled = True
    out["w2"].is_shuffled = True
    return out


# ------------------------------------------------------------------ the bind-time checks (layouts in source.py)


def unit_mask(w: torch.Tensor, expert: int) -> torch.Tensor:
    """[N / 16, K / 128] bool: which 16 x 128 units of ``expert`` (in the shuffled layout) hold a
    nonzero byte."""
    _, n, kb = w.shape
    return (w[expert].view(torch.uint8).reshape(n // 16, kb // 64, 1024) != 0).any(-1)


def scale_mask(s: torch.Tensor, experts: int, expert: int) -> torch.Tensor:
    """[N / 16, K / 128] bool: which units of ``expert`` have a nonzero E8M0 code (any lane) in
    the shuffled scale layout."""
    rows, kg = s.shape
    n = rows // experts
    # pair, k1, l, kp, np
    x = (
        s[expert * n : (expert + 1) * n]
        .view(torch.uint8)
        .reshape(n // 32, kg // 8, 64, 2, 2)
    )
    nz = (x != 0).any(2)  # [pair, k1, kp, np]
    return nz.permute(0, 3, 1, 2).reshape(n // 16, kg // 4)


def used_units(
    gate_up: bool, n: int, k: int, n_stored: int, k_stored: int, device="cpu"
) -> torch.Tensor:
    """The units a used [n, k] weight occupies in its padded [n_stored, k_stored] slot (on ``device``,
    explicitly: Atom loads under ``torch.set_default_device("cuda")``)."""
    m = torch.zeros(n_stored // 16, k_stored // 128, dtype=torch.bool, device=device)
    # gate_up: the interleaved used blocks come first
    m[: -(-n // 16), : -(-k // 128)] = True
    return m
