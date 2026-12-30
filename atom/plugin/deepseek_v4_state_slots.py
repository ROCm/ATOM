# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4's per-request state slots under a plugin bridge.

Each bridge hands out the slots and binds the attention modules to its own
pool; what clearing a slot means is the same for both and is here.
"""

import numpy as np
import torch


def reset_state_slots(attns, slots) -> None:
    """Clear state slots ``slots`` in every bound attention module of ``attns``.

    A window plane is indexed by row, not by slot: a slot's window is the
    ``ring_slots`` rows `WindowParams.index` gives, the same rows of the NoPE
    and the RoPE plane. Compressor state has the slot as its first axis.
    """
    slots = np.array(sorted(slots), dtype=np.int64)
    # Every layer of one compress ratio has the same window, so its rows are
    # listed and uploaded once.
    row_idx_by_window = {}
    slot_idx = None
    for attn in attns:
        window = attn.swa_window
        if window is None:  # not bound to a pool yet
            continue
        plane = attn.swa_plane
        if slot_idx is None:
            slot_idx = torch.from_numpy(slots).to(plane.device)
        if window not in row_idx_by_window:
            row_idx = window.index(slots[:, None], np.arange(window.ring_slots))
            row_idx_by_window[window] = torch.from_numpy(row_idx.ravel()).to(
                plane.device
            )
        row_idx = row_idx_by_window[window]
        plane[row_idx] = 0
        if attn.swa_plane_rope is not None:
            attn.swa_plane_rope[row_idx] = 0
        compressors = [] if attn.compressor is None else [attn.compressor]
        if attn.indexer is not None:
            compressors.append(attn.indexer.compressor)
        for compressor in compressors:
            compressor.kv_state[slot_idx] = 0
            compressor.score_state[slot_idx] = float("-inf")
