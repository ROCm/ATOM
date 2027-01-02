# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Per-publication snapshot ownership and wire metadata."""

from dataclasses import dataclass, field

from atom.weight_sync.codec import decode, encode

FORMAT = "atom.bf16.v1"


@dataclass
class Snapshot:
    version: int
    buckets: list = field(default_factory=list)

    def consume(self, index, entries):
        # A publication owns the previous snapshot. Release it bucket by bucket.
        # On failure neither side retries deltas against this consumed base.
        if index < len(self.buckets):
            layout, data = self.buckets[index]
            self.buckets[index] = (None, None)
            if layout == entries:
                return data
        return None


class Publication:
    """A candidate snapshot is reusable only after an external commit."""

    def __init__(self, version, base=None, *, direct=False):
        self.direct = direct
        self.base = base
        self.pending = Snapshot(version)

    def pack(self, entries, data, profile):
        index = len(self.pending.buckets)
        previous = self.base.consume(index, entries) if self.base else None
        eligible = all(e["dtype"] == "bfloat16" for e in entries)
        if not eligible:
            mode, wire = "raw", data
        else:
            mode, wire = encode(data, previous, profile)
        self.pending.buckets.append((entries, data.detach() if eligible else None))
        return {
            "format": FORMAT,
            **({"direct": True} if self.direct and eligible else {}),
            "bucket": index,
            "mode": mode,
            "base": (
                self.base.version
                if previous is not None and mode not in ("full", "raw")
                else None
            ),
            "entries": entries,
        }, wire

    def take_base(self, frame):
        index = len(self.pending.buckets)
        if frame["format"] != FORMAT or frame["bucket"] != index:
            raise ValueError("unexpected delta format or bucket sequence")
        entries = frame["entries"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("missing delta entries")
        mode = frame["mode"]
        if mode != "raw" and any(e["dtype"] != "bfloat16" for e in entries):
            raise ValueError("non-BF16 delta")
        previous = self.base.consume(index, entries) if self.base else None
        if mode not in ("raw", "full") and (
            not self.base or frame["base"] != self.base.version
        ):
            raise ValueError("delta version mismatch, full resync required")
        return entries, previous

    def unpack(self, frame, wire):
        entries, previous = self.take_base(frame)
        mode = frame["mode"]
        data = wire if mode == "raw" else decode(mode, wire, previous)
        self.pending.buckets.append((entries, None if mode == "raw" else data.clone()))
        return entries, data
