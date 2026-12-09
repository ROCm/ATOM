# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Caller-driven MoriIO landing sends over a shared, bounded staging pool."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping

import torch

from atom.kv_transfer.disaggregation.mooncake.landing import LandingCredits
from atom.kv_transfer.disaggregation.moriio.landing_transport import RegisteredStaging
from atom.kv_transfer.disaggregation.moriio.token_relayout import gather_landing_slot
from atom.kv_transfer.disaggregation.transfer_plan import TransferPlan


def _index(value, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"Invalid landing {name}")
    return value


class LandingSender:
    """One worker's shared staging slots; the connector calls status methods.

    The caller registers a bounded GPU allocation, completes the peer handshake,
    and routes receiver credits to this same ``credits`` object and peer key.
    Calls are serialized on the existing connector service thread. No worker
    thread, request RELEASE, or receiver-completion protocol lives here.
    """

    def __init__(
        self,
        staging: RegisteredStaging,
        slot_bytes: int,
        credits: LandingCredits,
        *,
        stream=None,
        clock: Callable[[], float] = time.time,
    ):
        slot_bytes = _index(slot_bytes, "local slot_bytes", 1)
        if slot_bytes % 4 or not staging.tensor.numel():
            raise ValueError("Staging slots must contain aligned, nonempty byte runs")
        if staging.tensor.numel() % slot_bytes:
            raise ValueError("Staging allocation must contain whole slots")
        self.staging = staging
        self.slot_bytes = slot_bytes
        self.credits = credits
        self.clock = clock
        self.stream = stream
        if staging.tensor.is_cuda and stream is None:
            self.stream = torch.cuda.Stream(device=staging.tensor.device)
        self._free = list(range(staging.tensor.numel() // slot_bytes))
        self._sessions = {}
        self._live = set()
        # A post exception has no completion handle; native Failed may report
        # only the first failed WR while other WRs still read source memory.
        # Neither proves the local slot reusable. Retain it until teardown.
        self._retired = set()

    def submit(
        self,
        *,
        peer: str,
        offer: Mapping,
        decode_req_id: str,
        write_nonce: int,
        pp_rank: int,
        plan: TransferPlan,
        source_regions: Mapping[int, torch.Tensor],
        source_indices: torch.Tensor,
        send_ready: Callable[[dict], None],
        deadline: float | None = None,
    ) -> LandingSend:
        """Create a send; ``deadline`` uses the caller's wall clock.

        The offer adds ``descriptor`` (packed MR bytes) and ``pool_slots`` to
        LandingReceiver's epoch/slot_bytes/slots advertisement. Its geometry
        must describe that MR. Source tensors/indices must be ready on the
        submitting CUDA stream; its event is waited on by the gather stream.
        """
        epoch = _index(offer["epoch"], "epoch")
        remote_bytes = _index(offer["slot_bytes"], "slot_bytes", 1)
        pool_slots = _index(offer["pool_slots"], "pool_slots", 1)
        descriptor = offer["descriptor"]
        slots = tuple(_index(slot, "slot") for slot in offer["slots"])
        if (
            not isinstance(descriptor, bytes)
            or not descriptor
            or remote_bytes % 4
            or remote_bytes > self.slot_bytes
            or len(set(slots)) != len(slots)
            or any(slot >= pool_slots for slot in slots)
        ):
            raise ValueError("Invalid landing descriptor or pool geometry")
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("Landing deadline must be finite")
        batches = plan.pack(remote_bytes)
        cached = self._sessions.get(peer)
        if cached is None or cached[:2] != (epoch, descriptor):
            session = self.staging.landing_session(descriptor)
            self._sessions[peer] = (epoch, descriptor, session)
        else:
            session = cached[2]
        self.credits.sync(peer, {"epoch": epoch, "slots": slots})
        transfer = LandingSend(
            self,
            peer,
            epoch,
            slots,
            remote_bytes,
            session,
            decode_req_id,
            write_nonce,
            pp_rank,
            plan,
            batches,
            source_regions,
            source_indices,
            send_ready,
            deadline,
        )
        self._live.add(transfer)
        return transfer

    def _gather(self, transfer, items, output):
        used, event, error = 0, None, None
        if self.staging.tensor.is_cuda:
            with torch.cuda.stream(self.stream):
                self.stream.wait_event(transfer._source_ready)
                try:
                    used = gather_landing_slot(
                        transfer.plan,
                        items,
                        transfer.source_regions,
                        transfer.source_indices,
                        output,
                    )
                except Exception as exc:  # noqa: BLE001
                    # Report arbitrary driver errors after the gather event drains.
                    error = exc
                # Even a partially submitted gather must finish before reuse.
                event = torch.cuda.Event()
                event.record(self.stream)
        else:
            try:
                used = gather_landing_slot(
                    transfer.plan,
                    items,
                    transfer.source_regions,
                    transfer.source_indices,
                    output,
                )
            except Exception as exc:  # noqa: BLE001
                # Preserve the failure for the caller's native-style status.
                error = exc
        return used, event, error


class LandingSend:
    """Native-style status for all slots of one transfer, progressed by polling.

    ``landed_slots`` includes every attempted READY, even when send_ready raises
    after delivery. ``started_writes`` means a native post was attempted. The
    connector includes both fields in its existing WRITE_DONE aggregation.
    Success here means producer sends ended, not that D's scatter completed.
    """

    def __init__(
        self,
        sender,
        peer,
        epoch,
        slots,
        slot_bytes,
        session,
        decode_req_id,
        write_nonce,
        pp_rank,
        plan,
        batches,
        source_regions,
        source_indices,
        send_ready,
        deadline,
    ):
        self.sender = sender
        self.peer, self.epoch = peer, epoch
        self.slots, self.slot_bytes = slots, slot_bytes
        self.session = session
        self.decode_req_id, self.write_nonce = decode_req_id, write_nonce
        self.pp_rank = pp_rank
        self.plan = plan
        self.source_regions, self.source_indices = source_regions, source_indices
        self.send_ready, self.deadline = send_ready, deadline
        self.landed_slots: list[int] = []
        self.started_writes = False
        self._batches, self._batch = batches, 0
        self._local = self._remote = self._native = self._event = None
        self._used, self._gather_error = 0, None
        self._terminal = None
        self._message, self._code = "", "pending"
        self._source_ready = None
        if sender.staging.tensor.is_cuda:
            self._source_ready = torch.cuda.Event()
            self._source_ready.record(
                torch.cuda.current_stream(sender.staging.tensor.device)
            )

    def _finish(self, success: bool, message: str = "", code: str = "success"):
        self._terminal, self._message, self._code = success, message, code
        self.sender._live.discard(self)

    def _free_local(self):
        self.sender._free.append(self._local)
        self._local = self._remote = self._native = self._event = None

    def _cancel_unposted(self, message: str, code: str):
        if self._local is not None:
            self.sender.credits.release(self.peer, self.epoch, [self._remote])
            self._free_local()
        self._finish(False, message, code)

    def _expired(self):
        return self.deadline is not None and self.sender.clock() >= self.deadline

    def _binding_current(self):
        cached = self.sender._sessions.get(self.peer)
        return (
            cached is not None and cached[0] == self.epoch and cached[2] is self.session
        )

    def _progress(self):
        if self._terminal is not None:
            return
        if self._native is not None:
            succeeded = self._native.Succeeded()
            if not succeeded and not self._native.Failed():
                return  # A deadline cannot terminate an outstanding native write.
            if not succeeded:
                message, code = self._native.Message(), self._native.Code()
                self.sender.credits.quarantine(self.peer, self.epoch, self._remote)
                self.sender._retired.add(self)
                self._finish(False, str(message), str(code))
                return
            data = {
                "request_id": self.decode_req_id,
                "write_nonce": self.write_nonce,
                "pp_rank": self.pp_rank,
                "slot": self._remote,
                "seq": len(self.landed_slots),
                "items": self.plan.ready_items(self._batches[self._batch], 0),
            }
            self.landed_slots.append(self._remote)
            try:
                self.send_ready(data)
            except Exception as exc:  # noqa: BLE001
                # Delivery may have happened: only D may return this credit.
                self._free_local()
                self._finish(False, str(exc), "ready-send")
                return
            self._free_local()
            self._batch += 1
            if self._batch == len(self._batches):
                self._finish(True)
            return
        if self._local is None:
            if self._batch == len(self._batches):
                self._finish(True)
                return
            if not self._binding_current():
                self._cancel_unposted("Landing peer generation changed", "peer-changed")
                return
            if self._expired():
                self._cancel_unposted("Landing deadline expired", "deadline")
                return
            if not self.sender._free:
                return
            local = self.sender._free.pop()
            remote = self.sender.credits.acquire(self.peer, self.epoch, 0)
            if remote is None:
                self.sender._free.append(local)
                return
            self._local, self._remote = local, remote
            if remote not in self.slots:
                self._cancel_unposted(
                    "Credit is outside the offered partition", "credit"
                )
                return
            offset = local * self.sender.slot_bytes
            output = self.sender.staging.tensor.view(-1)[
                offset : offset + self.slot_bytes
            ]
            try:
                self._used, self._event, self._gather_error = self.sender._gather(
                    self, self._batches[self._batch], output
                )
            except Exception as exc:  # noqa: BLE001
                # No gather-completion event: do not reuse this local allocation.
                self.sender.credits.release(self.peer, self.epoch, [remote])
                self.sender._retired.add(self)
                self._finish(False, str(exc), "gather-unknown")
                return
        if self._event is not None and not self._event.query():
            return
        if self._gather_error is not None:
            self._cancel_unposted(str(self._gather_error), "gather")
            return
        if not self._binding_current():
            self._cancel_unposted("Landing peer generation changed", "peer-changed")
            return
        if self._expired():
            self._cancel_unposted("Landing deadline expired", "deadline")
            return
        self.started_writes = True
        try:
            self._native = self.sender.staging.post(
                self.session,
                source_offset=self._local * self.sender.slot_bytes,
                target_slot=self._remote,
                slot_bytes=self.slot_bytes,
                used_bytes=self._used,
            )
        except Exception as exc:  # noqa: BLE001
            # Posting may have happened without returning a status. Neither the
            # local slot nor the remote credit is safe to recycle on a timer.
            self.sender._retired.add(self)
            self._finish(False, str(exc), "post-unknown")

    def Succeeded(self) -> bool:
        self._progress()
        return self._terminal is True

    def Failed(self) -> bool:
        self._progress()
        return self._terminal is False

    def Message(self) -> str:
        return self._message

    def Code(self) -> str:
        return self._code
