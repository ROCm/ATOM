# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4's per-request state slots under a plugin bridge.

Each bridge hands out the slots and binds the attention modules to its own
pool; what clearing a slot means is the same for both and is here.
"""

import torch


def reset_state_slots(attns, slots) -> None:
    """Clear state slots ``slots`` in every bound attention module of ``attns``.

    A window plane is indexed by row, not by slot: a slot's window is the
    ``ring_slots`` rows `WindowParams.index` gives, the same rows of the NoPE
    and the RoPE plane. Compressor state has the slot as its first axis.
    """
    if not slots:
        return
    slots = sorted(int(s) for s in slots)
    # Every layer of one compress ratio has the same window, so its rows are
    # listed and uploaded once.
    window_rows = {}
    slot_idx = None
    for attn in attns:
        window = attn.swa_window
        if window is None:  # not bound to a pool yet
            continue
        plane = attn.swa_plane
        if slot_idx is None:
            slot_idx = torch.tensor(slots, dtype=torch.long, device=plane.device)
        if window not in window_rows:
            window_rows[window] = torch.tensor(
                [
                    window.index(s, pos)
                    for s in slots
                    for pos in range(window.ring_slots)
                ],
                dtype=torch.long,
                device=plane.device,
            )
        rows = window_rows[window]
        plane[rows] = 0
        if attn.swa_plane_rope is not None:
            attn.swa_plane_rope[rows] = 0
        for compressor in (
            getattr(attn, "compressor", None),
            getattr(getattr(attn, "indexer", None), "compressor", None),
        ):
            if compressor is None:
                continue
            if isinstance(getattr(compressor, "kv_state", None), torch.Tensor):
                compressor.kv_state[slot_idx] = 0
            if isinstance(getattr(compressor, "score_state", None), torch.Tensor):
                compressor.score_state[slot_idx] = float("-inf")
