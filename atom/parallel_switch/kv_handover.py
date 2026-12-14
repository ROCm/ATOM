# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Hand a shared KV pool over without waiting for the transfers in flight.

The owner and the guest of a parallel switch share one KV pool per GPU
(``--parallel-switch-share-kv``) in two layouts: each server's block ``b`` of a
region is somewhere else in the pool's bytes. A server that leaves may still
have transfers on its blocks (a decode pulling a prefill, a Store save, an
evacuated pull, a receive landing). Instead of waiting for them, its clear
publishes the pool bytes those blocks (and state slots) occupy, per GPU, and
the coming server takes out of its free lists every block and slot whose
bytes overlap them ("locked"). As the transfers end the leaving server
rewrites the file without their bytes, and the coming one gives the blocks
back to its free lists.

Files in the switch directory, per role and switch rank (GPU):

- ``kvregions_<role><rank>.json``: the server's pool regions, as byte offsets
  in the pool (``PoolRegion``), written by its runner once the pool is laid out;
- ``kvheld_<role><rank>.json``: ``{"version", "intervals": [[start, end,
  holder], ...], "bytes"}``, the pool bytes the server still uses, written by
  its scheduler (``KVHandover.publish``).

What the leaving server publishes is every block its pool has not free (and
not locked for the other server): a block is free only once what used it
ended, the existing reclaim logic (release reports, quarantine, holds)
deciding when a cancelled transfer has ended. So a timed-out interval goes
only when its blocks do.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

import numpy as np

logger = logging.getLogger("atom")

BLOCK, SLOT = "block", "slot"


def regions_name(role: str, rank: int) -> str:
    return f"kvregions_{role}{rank}.json"


def held_name(role: str, rank: int) -> str:
    return f"kvheld_{role}{rank}.json"


def _write_json(directory: str, name: str, obj) -> None:
    path = os.path.join(directory, name)
    tmp = os.path.join(directory, f".{name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    os.replace(tmp, path)  # readers never see a partial file


@dataclass(frozen=True)
class PoolRegion:
    """``count`` units of ``unit`` B from pool byte ``offset`` (unit ``i`` at
    ``offset + i * unit``, or from the end when ``reverse``); ``kind`` says
    which ids index it: scheduler blocks or state slots."""

    offset: int
    total: int
    unit: int
    kind: str
    reverse: bool = False

    @property
    def count(self) -> int:
        return self.total // self.unit if self.unit else 0

    def unit_offset(self, ids: np.ndarray) -> np.ndarray:
        if self.reverse:
            return self.offset + self.total - (ids + 1) * self.unit
        return self.offset + ids * self.unit


def regions_of(transfer_tensors, pool_base: int, pool_bytes: int) -> list[PoolRegion]:
    """The block-indexed PAGE regions and slot-indexed regions of a runner's
    ``KVTransferTensors`` that lie in its pool ``[pool_base, +pool_bytes)``,
    as pool offsets. What lies outside is the process's own memory, which
    the other server never touches."""
    out = []
    if transfer_tensors is None:
        return out
    groups = [(BLOCK, [p.region for p in transfer_tensors.pages])]
    groups.append(
        (
            SLOT,
            list(transfer_tensors.slot_regions)
            + list(transfer_tensors.swa_block_regions),
        )
    )
    for kind, regions in groups:
        for r in regions:
            off = int(r.base_addr) - int(pool_base)
            if r.unit_bytes <= 0 or off < 0 or off + r.total_bytes > pool_bytes:
                continue
            out.append(
                PoolRegion(
                    off,
                    int(r.total_bytes),
                    int(r.unit_bytes),
                    kind,
                    bool(r.reverse_indexed),
                )
            )
    return out


def write_regions(
    directory: str, role: str, rank: int, regions: list[PoolRegion], pool_bytes: int
) -> None:
    _write_json(
        directory,
        regions_name(role, rank),
        {"pool_bytes": int(pool_bytes), "regions": [asdict(r) for r in regions]},
    )


def read_regions(directory: str, role: str, rank: int) -> list[PoolRegion] | None:
    try:
        with open(os.path.join(directory, regions_name(role, rank))) as f:
            got = json.load(f)
    except FileNotFoundError:
        return None
    return [PoolRegion(**r) for r in got["regions"]]


def _runs(ids: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
    """Sorted distinct ``ids`` as runs of consecutive ids: (firsts, lengths)."""
    a = np.unique(np.fromiter((int(i) for i in ids), dtype=np.int64))
    if a.size == 0:
        return a, a
    cut = np.flatnonzero(np.diff(a) != 1) + 1
    firsts = a[np.concatenate(([0], cut))]
    ends = a[np.concatenate((cut - 1, [a.size - 1]))]
    return firsts, ends - firsts + 1


def held_intervals(
    regions: list[PoolRegion],
    blocks: Mapping[str, Iterable[int]],
    slots: Mapping[str, Iterable[int]] | None = None,
) -> list[tuple[int, int, str]]:
    """The pool bytes ``blocks`` and ``slots`` (each by holder) occupy, as
    ``(start, end, holder)``: one interval per region and run of consecutive
    ids (a run is contiguous within a region), sorted by start."""
    out: list[tuple[int, int, str]] = []
    for kind, by_holder in ((BLOCK, blocks), (SLOT, slots or {})):
        for holder, ids in by_holder.items():
            firsts, lengths = _runs(ids)
            if firsts.size == 0:
                continue
            for r in regions:
                if r.kind != kind:
                    continue
                keep = firsts < r.count
                f, n = firsts[keep], np.minimum(lengths[keep], r.count - firsts[keep])
                if r.reverse:
                    # ids f..f+n-1 sit from the end: the run's lowest byte is
                    # its last id's
                    starts = r.unit_offset(f + n - 1)
                else:
                    starts = r.unit_offset(f)
                ends = starts + n * r.unit
                out += [(int(s), int(e), holder) for s, e in zip(starts, ends)]
    out.sort()
    return out


def merged(intervals: Iterable[tuple[int, int, str]]) -> tuple[np.ndarray, np.ndarray]:
    """The union of ``intervals``: sorted, disjoint (starts, ends)."""
    iv = sorted((int(s), int(e)) for s, e, *_ in intervals if e > s)
    starts, ends = [], []
    for s, e in iv:
        if ends and s <= ends[-1]:
            ends[-1] = max(ends[-1], e)
        else:
            starts.append(s)
            ends.append(e)
    return np.asarray(starts, dtype=np.int64), np.asarray(ends, dtype=np.int64)


def units_overlapping(
    regions: list[PoolRegion],
    kind: str,
    starts: np.ndarray,
    ends: np.ndarray,
    count: int,
) -> np.ndarray:
    """A mask of the ``count`` ids of ``kind`` any of whose bytes, in any
    region of that kind, overlap the disjoint sorted ``[starts, ends)``."""
    diff = np.zeros(count + 1, dtype=np.int64)
    if starts.size == 0 or count <= 0:
        return np.zeros(count, dtype=bool)
    for r in regions:
        if r.kind != kind:
            continue
        lo, hi = r.offset, r.offset + r.total
        a = np.searchsorted(ends, lo, side="right")
        b = np.searchsorted(starts, hi, side="left")
        if a >= b:
            continue
        s = np.maximum(starts[a:b], lo) - lo
        e = np.minimum(ends[a:b], hi) - lo
        first = s // r.unit
        last = (e - 1) // r.unit  # inclusive
        if r.reverse:
            n = r.count
            first, last = n - 1 - last, n - 1 - first
        first = np.clip(first, 0, count)
        last = np.clip(last + 1, 0, count)
        keep = first < last
        np.add.at(diff, first[keep], 1)
        np.add.at(diff, last[keep], -1)
    return np.cumsum(diff[:-1]) > 0


def write_held(
    directory: str,
    role: str,
    rank: int,
    version: int,
    intervals: list[tuple[int, int, str]],
) -> int:
    total = int(sum(e - s for s, e in zip(*merged(intervals))))
    _write_json(
        directory,
        held_name(role, rank),
        {
            "version": int(version),
            "written_at": time.time(),
            "bytes": total,
            "intervals": [[int(s), int(e), h] for s, e, h in intervals],
        },
    )
    return total


class HeldFile:
    """One ``kvheld`` file, re-read only when it changed (a stat a poll)."""

    def __init__(self, path: str):
        self.path = path
        self._key: tuple | None = None
        self.version = -1
        self.starts = self.ends = np.zeros(0, dtype=np.int64)

    def changed(self) -> bool:
        """Re-read if the file changed; whether it did."""
        try:
            st = os.stat(self.path)
            key = (st.st_mtime_ns, st.st_size, st.st_ino)
        except FileNotFoundError:
            key = None
        if key == self._key:
            return False
        self._key = key
        if key is None:
            self.version, self.starts, self.ends = -1, *merged(())
            return True
        try:
            with open(self.path) as f:
                got = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            self._key = None  # replaced while read: again next poll
            return False
        self.version = int(got.get("version", 0))
        self.starts, self.ends = merged(tuple(i) for i in got["intervals"])
        return True

    @property
    def nbytes(self) -> int:
        return int((self.ends - self.starts).sum())


def held_by_path(directory: str, role: str, rank: int) -> tuple[np.ndarray, np.ndarray]:
    f = HeldFile(os.path.join(directory, held_name(role, rank)))
    f.changed()
    return f.starts, f.ends


def zero_outside(pool, starts: np.ndarray, ends: np.ndarray) -> int:
    """Zero the bytes of ``pool`` (uint8, flat) outside the disjoint sorted
    ``[starts, ends)``; how many bytes were zeroed."""
    n = pool.numel()
    pos = zeroed = 0
    for s, e in zip(starts.tolist(), ends.tolist()):
        s, e = max(0, min(s, n)), max(0, min(e, n))
        if s > pos:
            pool[pos:s].zero_()
            zeroed += s - pos
        pos = max(pos, e)
    if pos < n:
        pool[pos:n].zero_()
        zeroed += n - pos
    return zeroed


class KVHandover:
    """A scheduler's side of the handover: what it publishes of its own pool
    (``publish``) and what it locks of the other server's (``lock`` / ``poll``).

    Both directions run on every clear: the leaving server publishes what its
    transfers still use (and finds nothing of the other's to lock), the coming
    one publishes nothing and locks what the leaving one published.
    """

    def __init__(
        self, directory: str, role: str, other: str, ranks: int | Iterable[int]
    ):
        """``ranks``: the switch ranks (GPUs) this server's pool is on, or
        how many from 0; a DP engine's is its own GPU's alone."""
        self.directory = directory
        self.role, self.other = role, other
        self.ranks = list(range(ranks) if isinstance(ranks, int) else ranks)
        self.world = len(self.ranks)
        self._regions: dict[int, list[PoolRegion]] = {}
        self.version = 0
        self._published: tuple | None = None
        self.published_bytes = 0  # over every GPU
        self.has_published_units = False
        self._held = {
            r: HeldFile(os.path.join(directory, held_name(other, r)))
            for r in self.ranks
        }
        self.locked_blocks: set[int] = set()
        self.locked_slots: set[int] = set()
        self.locked_at: float | None = None
        self.num_blocks = 0

    # ------------------------------------------------------------- regions
    def regions(self, rank: int) -> list[PoolRegion] | None:
        if rank not in self._regions:
            got = read_regions(self.directory, self.role, rank)
            if got is None:
                return None
            self._regions[rank] = got
        return self._regions[rank]

    # ------------------------------------------------------------- publish
    def publish(self, blocks: Mapping[str, Iterable[int]], slots=None) -> int:
        """Write, per rank, the pool bytes ``blocks`` / ``slots`` (by holder)
        occupy, if they changed; the bytes published, summed over the GPUs."""
        blocks = {h: sorted(set(ids)) for h, ids in blocks.items() if ids}
        slots = {h: sorted(set(ids)) for h, ids in (slots or {}).items() if ids}
        key = (
            tuple(sorted((h, tuple(v)) for h, v in blocks.items())),
            tuple(sorted((h, tuple(v)) for h, v in slots.items())),
        )
        if key == self._published:
            return self.published_bytes
        self.version += 1
        total = 0
        by_holder: dict[str, int] = {}
        for rank in self.ranks:
            regions = self.regions(rank)
            if regions is None:
                logger.warning(
                    f"parallel switch: no {regions_name(self.role, rank)}: "
                    "publishing nothing for that GPU"
                )
                regions = []
            iv = held_intervals(regions, blocks, slots)
            total += write_held(self.directory, self.role, rank, self.version, iv)
            for s, e, h in iv:
                by_holder[h] = by_holder.get(h, 0) + e - s
        first = self._published is None
        self._published = key
        self.published_bytes = total
        self.has_published_units = bool(blocks or slots)
        nb = sum(len(v) for v in blocks.values())
        ns = sum(len(v) for v in slots.values())
        if first or nb or ns or total:
            top = sorted(by_holder.items(), key=lambda x: -x[1])[:8]
            logger.info(
                f"parallel switch: {self.role} published v{self.version}: "
                f"{nb} blocks, {ns} slots in use, {total / 2**20:.1f} MiB over "
                f"{self.world} GPUs; by holder (MiB): "
                + ", ".join(f"{h}={b / 2**20:.1f}" for h, b in top)
            )
        else:
            logger.info(
                f"parallel switch: {self.role} published v{self.version}: "
                "nothing in use"
            )
        return total

    # ------------------------------------------------------------- lock
    def wanted(self, num_blocks: int, num_slots: int) -> tuple[set[int], set[int]]:
        """Own blocks and slots overlapping the other server's held bytes."""
        blocks = np.zeros(num_blocks, dtype=bool)
        slots = np.zeros(num_slots, dtype=bool)
        for rank, held in self._held.items():
            held.changed()
            if held.starts.size == 0:
                continue
            regions = self.regions(rank)
            if regions is None:
                raise RuntimeError(
                    f"parallel switch: no {regions_name(self.role, rank)}; "
                    f"cannot map {self.other}'s held KV onto this pool"
                )
            blocks |= units_overlapping(
                regions, BLOCK, held.starts, held.ends, num_blocks
            )
            slots |= units_overlapping(regions, SLOT, held.starts, held.ends, num_slots)
        return set(np.flatnonzero(blocks).tolist()), set(np.flatnonzero(slots).tolist())

    def changed(self) -> bool:
        # every file re-read, not only up to the first that changed
        changed = [h.changed() for h in self._held.values()]
        return any(changed)
