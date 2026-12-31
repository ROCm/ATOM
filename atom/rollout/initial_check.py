# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-shot verification inside the engine's real weight-update fence."""

import hashlib
import uuid

import torch


def _digest(tensor):
    # Bound host memory even for large embeddings. Include interpretation too.
    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    digest = hashlib.sha256()
    for piece in raw.split(8 << 20):
        digest.update(piece.cpu().numpy())
    return tuple(tensor.shape), tensor.dtype, digest.digest()


class InitialCheck:
    def __init__(self, params):
        if not params:
            raise ValueError("empty reloadable parameter manifest")
        self.worker = uuid.uuid4().hex
        self.expected = {name: _digest(p) for name, p in params.items()}
        self.state = "armed"

    @torch.no_grad()
    def reset(self, params, fence):
        if self.state != "armed":
            raise RuntimeError("initial check already started")
        self.state = "checking"
        if self.expected.keys() != params.keys():
            raise RuntimeError("parameter set changed before initial update")
        # Fill with the complement of each original byte, including zero weights.
        # Prepare one parameter at a time, preserving captured graph addresses.
        for param in params.values():
            fence(param)
            copy = param.contiguous().clone()
            copy.reshape(-1).view(torch.uint8).bitwise_not_()
            param.copy_(copy)

    def verify(self, params):
        if self.state != "checking":
            raise RuntimeError("initial check did not reset any weights")
        mismatch = self.expected.keys() ^ params.keys()
        mismatch.update(
            name
            for name, p in params.items()
            if name in self.expected and _digest(p) != self.expected[name]
        )
        if mismatch:
            self.state = "failed"
            raise RuntimeError(f"initial weight mismatch: {sorted(mismatch)[:20]}")
        self.expected.clear()
        self.state = "passed"
