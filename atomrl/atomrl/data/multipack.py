# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Whole-epoch plans for the Speculators multipack sampler.

The packing algorithm is adapted from vllm-project/speculators (05f9ba2),
itself adapted from https://github.com/imoneoi/multipack_sampler.

MIT License

Copyright (c) 2023 One

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from dataclasses import dataclass
from heapq import heapreplace

import numpy as np


def _pack(lengths: np.ndarray, width: int, replicas: int, rotation: int):
    heap = [(0, slot) for slot in range(replicas)]
    bins: list[list[int]] = [[] for _ in range(replicas)]
    for index in np.argsort(lengths)[::-1]:
        load, slot = heap[0]
        load += int(lengths[index])
        if load > width:
            return None
        bins[(slot + rotation) % replicas].append(int(index))
        heapreplace(heap, (load, slot))
    return bins


@dataclass(frozen=True)
class PackedEpoch:
    rows: np.ndarray
    step_offsets: np.ndarray
    rank_offsets: np.ndarray

    def __len__(self) -> int:
        return len(self.step_offsets) - 1

    def step_rows(self, step: int) -> np.ndarray:
        return self.rows[self.step_offsets[step] : self.step_offsets[step + 1]]

    def rank_bounds(self, step: int, rank: int) -> tuple[int, int]:
        bounds = self.rank_offsets[step]
        return int(bounds[rank]), int(bounds[rank + 1])


def plan_epoch(
    lengths: np.ndarray, max_len: int, replicas: int, seed: int, epoch: int
) -> PackedEpoch:
    """Shuffle by epoch, then pack the longest feasible shuffled prefix per step."""
    lengths = np.asarray(lengths, dtype=np.int64)
    if max_len < 1 or replicas < 1:
        raise ValueError("pack width and replica count must be positive")
    if lengths.ndim != 1 or np.any((lengths < 1) | (lengths > max_len)):
        raise ValueError("every sample must fit a pack and contain at least one token")
    order = np.random.default_rng(seed + epoch).permutation(len(lengths))
    shuffled = lengths[order]
    cumsum = np.cumsum(shuffled)
    ind = lengths_so_far = 0
    rows: list[np.ndarray] = []
    step_offsets = [0]
    rank_offsets = []
    while len(shuffled) - ind >= replicas:
        left = replicas
        right = 1 + int(
            np.searchsorted(cumsum[ind:], lengths_so_far + max_len * replicas, "right")
        )
        rotation = len(rank_offsets)
        best = _pack(shuffled[ind : ind + left], max_len, replicas, rotation)
        while right - left > 1:
            mid = (left + right) // 2
            bins = _pack(shuffled[ind : ind + mid], max_len, replicas, rotation)
            if bins is None:
                right = mid
            else:
                left, best = mid, bins
        offsets = [0]
        for positions in best:
            rows.append(order[ind + np.asarray(positions, dtype=np.int64)])
            offsets.append(offsets[-1] + len(positions))
        rank_offsets.append(offsets)
        step_offsets.append(step_offsets[-1] + left)
        ind += left
        lengths_so_far = int(cumsum[ind - 1])
    return PackedEpoch(
        rows=np.concatenate(rows) if rows else np.empty(0, dtype=np.int64),
        step_offsets=np.asarray(step_offsets, dtype=np.int64),
        rank_offsets=np.asarray(rank_offsets, dtype=np.int64).reshape(-1, replicas + 1),
    )


def training_lengths(dataset, *, held_out: int, sequence_limit: int) -> np.ndarray:
    """Lengths the prefill caller will send, excluding the held-out tail."""
    count = len(dataset) - held_out
    if count <= 0 or held_out < 0 or sequence_limit < 1:
        raise ValueError("packed dataset must have a nonempty training split")
    return np.fromiter(
        (min(len(dataset[i]["input_ids"]), sequence_limit) for i in range(count)),
        dtype=np.int64,
        count=count,
    )


def plan_training(
    lengths: np.ndarray, max_len: int, replicas: int, seed: int, epochs: int
) -> tuple[list[PackedEpoch], int]:
    if epochs < 1:
        raise ValueError("packed training requires at least one epoch")
    plans = [
        plan_epoch(lengths, max_len, replicas, seed, epoch) for epoch in range(epochs)
    ]
    steps = min(map(len, plans))
    if not steps:
        raise ValueError("packed training needs enough rows for a pack on every rank")
    return plans, steps


def plan_dataset(dataset, config, replicas: int) -> tuple[list[PackedEpoch], int, int]:
    """Return epoch plans, steps per epoch, and the configured run length."""
    spec = config.algorithm.spec_distill
    held_out = config.eval.num_samples if config.eval.enabled else 0
    sequence_limit = config.policy.max_total_sequence_length - 1
    lengths = training_lengths(
        dataset, held_out=held_out, sequence_limit=sequence_limit
    )
    plans, per_epoch = plan_training(
        lengths, spec.pack_length, replicas, config.seed, spec.pack_epochs
    )
    if config.eval.enabled:
        held_lengths = np.fromiter(
            (
                min(len(dataset[i]["input_ids"]), sequence_limit)
                for i in range(len(lengths), len(dataset))
            ),
            dtype=np.int64,
            count=held_out,
        )
        if not len(
            plan_epoch(held_lengths, spec.pack_length, replicas, config.seed, 0)
        ):
            raise ValueError("packed eval needs enough rows for a pack on every rank")
    total = spec.pack_epochs * per_epoch
    if spec.pack_step_limit is not None:
        total = min(total, spec.pack_step_limit)
    return plans, per_epoch, total
