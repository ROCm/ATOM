# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Keep PyTorch's allocator cache during a checkpoint load (``ATOMRL_WS_KEEP_CACHE_ON_LOAD=1``).

vLLM's online-quantization reload calls ``empty_cache`` inside the first linear layer's
``process_weights_after_loading``. By then the allocator holds the blocks the layerwise reload
freed, and returning them to the driver took 3.2-3.6 s per sync at TP4 without EP (cProfile,
Crusoe job 376153: all of it in ``torch._C._accelerator_emptyCache``). Those blocks are the ones
the next sync allocates again, so while a load runs the call is skipped and the cache stays.
The cost is that the allocator keeps that memory reserved between syncs.
"""

from __future__ import annotations

import os

import torch


def enabled() -> bool:
    return os.environ.get("ATOMRL_WS_KEEP_CACHE_ON_LOAD", "0") == "1"


class Installed:
    def __init__(self) -> None:
        self.skipped = 0
        self._undo: list = []

    def _patch(self, owner, name: str) -> None:
        orig = getattr(owner, name, None)
        if orig is None:
            return

        def skip(*a, **k):
            if not self.skipped:
                import traceback

                where = " <- ".join(
                    f"{f.name}@{os.path.basename(f.filename)}:{f.lineno}"
                    for f in traceback.extract_stack()[-6:-1][::-1]
                )
                print(f"ATOMRL_WS_CACHE_GUARD skipped {name}: {where}", flush=True)
            self.skipped += 1

        setattr(owner, name, skip)
        self._undo.append((owner, name, orig))

    def undo(self) -> int:
        for owner, name, orig in reversed(self._undo):
            setattr(owner, name, orig)
        self._undo.clear()
        return self.skipped


def install() -> Installed:
    """Replace every route to the allocator's ``empty_cache`` until ``undo()``."""
    g = Installed()
    g._patch(torch.cuda, "empty_cache")
    g._patch(torch.cuda.memory, "empty_cache")
    acc = getattr(torch, "accelerator", None)
    if acc is not None:
        g._patch(acc, "empty_cache")
        g._patch(getattr(acc, "memory", None) or acc, "empty_cache")
    g._patch(torch._C, "_accelerator_emptyCache")
    g._patch(torch._C, "_cuda_emptyCache")
    return g
