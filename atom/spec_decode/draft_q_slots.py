# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which rows of the persistent draft-q store belong to which request.

Lossless speculative sampling verifies each draft token against the q it was
sampled from, a step after the propose that sampled it. The scheduler reorders the
batch in between and may run prefill-only steps that propose for other
requests, so q cannot live at a batch slot: each request owns a block of
``rows_per_slot`` rows in the store for as long as it keeps drafting.

Pure host bookkeeping, deliberately free of torch and aiter, so the policy is
testable without a device.
"""


class DraftQSlots:
    """req_id -> persistent q slot, least-recently-drafted first.

    Release is by expiry. A worker is handed batches, never departures, so a
    finished, aborted or preempted request keeps its slot until the free list
    runs out and it is the stalest entry. Expiry is safe whoever the victim is:
    the victim drops out of the map, its next verify gets the -1 sentinel, and
    the accept kernel rejects its first draft and samples that token from the
    target alone. The output distribution is unchanged; the cost is one step of
    speculation for one request.

    The victim is usually a dead request, but nothing guarantees it. A request
    waiting through a long prefill-first burst is not refreshed while more than
    ``num_slots - live`` new ids claim slots, which a stream of prefill-only
    (``max_tokens=1``) requests can do.
    """

    def __init__(self, num_slots: int, rows_per_slot: int):
        if num_slots <= 0 or rows_per_slot <= 0:
            raise ValueError(
                f"need positive slots and rows, got {num_slots} x {rows_per_slot}"
            )
        self.num_slots = num_slots
        self.rows_per_slot = rows_per_slot
        # A plain dict is insertion-ordered; `claim_bases` re-inserts, so the
        # first key is always the least recently drafted request.
        self._slot_of: dict = {}
        self._free = list(range(num_slots - 1, -1, -1))

    def __len__(self) -> int:
        return len(self._slot_of)

    def __contains__(self, req_id) -> bool:
        return req_id in self._slot_of

    def verify_bases(self, req_ids, out) -> None:
        """Write each request's first q row into ``out``, or -1 if it has none.

        Must run before `claim_bases` for the same batch, which may hand the
        slot of a request outside the batch to a new one. Both run on the host
        before the forward; the verify's read is ordered before the propose
        that rewrites a slot because both run on the one compute stream.
        """
        q_rows = self.rows_per_slot
        found = map(self._slot_of.get, req_ids)
        out[: len(req_ids)] = [-1 if slot is None else slot * q_rows for slot in found]

    def claim_bases(self, req_ids, out, skip=None) -> None:
        """Give every request a slot to draft into and write its first row.

        ``skip`` (optional, one bool per request) marks requests whose q is
        never read; they claim nothing and get -1.

        A request that already owns a slot keeps it and becomes the most
        recently drafted. The claiming members' entries are taken out of the
        map before anything is claimed, so a new request cannot expire one of
        them, and the slots handed out are distinct. A skipped member is not
        taken out and may be expired: harmless, since a greedy member owns no
        slot and a mid-chunk member's slot holds no q a verify reads (its
        final chunk claims again before its first verify). There is always
        enough to claim from, since the free list plus the entries left in the
        map hold ``num_slots`` minus the claiming members' own slots, and
        ``num_slots`` is at least the batch size.
        """
        q_rows = self.rows_per_slot
        slots = self._slot_of
        if skip is not None:
            keep = [i for i, s in enumerate(skip) if not s]
            out[: len(req_ids)] = [-1] * len(req_ids)
            req_ids = [req_ids[i] for i in keep]
        owned = [slots.pop(req_id, None) for req_id in req_ids]
        claimed = [self._claim() if slot is None else slot for slot in owned]
        # Re-inserted last, in batch order: the freshest entries.
        slots.update(zip(req_ids, claimed))
        if skip is None:
            out[: len(req_ids)] = [slot * q_rows for slot in claimed]
        else:
            for i, slot in zip(keep, claimed):
                out[i] = slot * q_rows

    def expire(self, slots) -> None:
        """Expire ``slots`` now, as `_claim` expires the stalest entry: each
        slot's owner drops out of the map (its next verify gets the -1
        sentinel) and the slot goes back on the free list. A slot no request
        owns is left as it is."""
        slots = set(slots)
        if not slots:
            return
        owners = [req_id for req_id, slot in self._slot_of.items() if slot in slots]
        self._free.extend(self._slot_of.pop(req_id) for req_id in owners)

    def _claim(self) -> int:
        if self._free:
            return self._free.pop()
        return self._slot_of.pop(next(iter(self._slot_of)))
