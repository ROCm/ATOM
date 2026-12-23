# SPDX-License-Identifier: MIT
"""Optional host timestamps for a serial save and its actual native puts.

Call sites use the existing OFFLOAD_PROFILE gate. Clocks are Linux
CLOCK_MONOTONIC nanoseconds, and native thread IDs match gettid().
"""

from __future__ import annotations

import itertools
import logging
import os
from threading import get_native_id
from time import monotonic_ns

logger = logging.getLogger("atom")
_SAVE_IDS = itertools.count(1)
_PUT_IDS = itertools.count(1)
UNRECORDED = "unrecorded"


def _emit(marker, fields) -> None:
    try:
        logger.info(
            "%s %s", marker, " ".join(f"{key}={value}" for key, value in fields.items())
        )
    except Exception:  # noqa: BLE001, S110 - profiling must not change a transfer
        pass


class SaveProfile:
    """One dispatched save's context, passed with its executor invocation."""

    def __init__(self, worker, req) -> None:
        self.save_id = next(_SAVE_IDS)
        self.generation = getattr(
            getattr(req, "save_operation", None), "generation", UNRECORDED
        )
        self.common = {
            "schema": 1,
            "save_id": self.save_id,
            "req": req.req_id,
            "save_generation": self.generation,
            "rank": worker._rank,
            "dp_rank": worker._profile_dp_rank(),
            "pid": os.getpid(),
            "path": "save_thread",
            "clock": "CLOCK_MONOTONIC",
        }
        self.submit_ns = None
        self.submit_tid = None
        self.entry_ns = None
        self.service_ns = None
        self.status = "raised"

    def mark_submit(self) -> None:
        self.submit_tid = get_native_id()
        self.submit_ns = monotonic_ns()

    def submitted(self) -> None:
        # Emitted after executor submission and job tracking. The worker may
        # already have emitted entry, so readers join by ID and timestamp.
        self._event("submit", self.submit_ns, self.submit_tid)

    def enter(self, stamp: int) -> None:
        self.entry_ns = stamp
        # Defer formatting until after the service-start timestamp. This
        # keeps logging out of the measured entry preparation interval.

    def service_started(self) -> None:
        self.service_ns = monotonic_ns()
        self._event("entry", self.entry_ns)
        self._event("service", self.service_ns)

    def finish(self) -> None:
        stamp = monotonic_ns()
        if self.service_ns is None:
            self._event("entry", self.entry_ns)
        self._event("end", stamp, status=self.status)

    def _event(self, phase, stamp, tid=None, **extra) -> None:
        _emit(
            "[OFFLOAD-SAVE-TIMING]",
            {
                **self.common,
                "phase": phase,
                "mono_ns": stamp if stamp is not None else UNRECORDED,
                "native_tid": get_native_id() if tid is None else tid,
                "submit_mono_ns": (
                    self.submit_ns if self.submit_ns is not None else UNRECORDED
                ),
                "entry_mono_ns": (
                    self.entry_ns if self.entry_ns is not None else UNRECORDED
                ),
                "service_start_mono_ns": (
                    self.service_ns if self.service_ns is not None else UNRECORDED
                ),
                **extra,
            },
        )

    def native_put(self, run, key_count, attempted_bytes):
        return NativePutProfile(self, run, key_count, attempted_bytes)


class NativePutProfile:
    """One actual batch_put_from invocation, including raised calls."""

    def __init__(self, save, run, key_count, attempted_bytes) -> None:
        self.common = {
            **save.common,
            "put_id": next(_PUT_IDS),
            "run_start": run.start,
            "run_stop": run.stop,
            "key_count": key_count,
            "attempted_bytes": attempted_bytes,
        }
        self.start_ns = self.end_ns = self.tid = None
        self.native_status = self.result_status = UNRECORDED
        self.return_count = self.failed_keys = UNRECORDED
        self.first_bad_code = "none"
        self.error_type = "none"

    def start(self) -> None:
        self.tid = get_native_id()
        self.start_ns = monotonic_ns()

    def stop(self, returned: bool) -> None:
        self.end_ns = monotonic_ns()
        self.native_status = "returned" if returned else "raised"

    def codes(self, codes) -> None:
        self.return_count = len(codes)
        failed = [code for code in codes if code != 0]
        self.failed_keys = len(failed)
        self.first_bad_code = failed[0] if failed else "none"
        self.result_status = "failed_codes" if failed else "ok"

    def failed(self, exc, *, returned: bool) -> None:
        self.result_status = "invalid_result" if returned else "raised"
        self.error_type = type(exc).__name__

    def publish(self) -> None:
        if self.start_ns is None or self.end_ns is None:
            return
        _emit(
            "[OFFLOAD-NATIVE-PUT-PROF]",
            {
                **self.common,
                "native_tid": self.tid,
                "mono_start_ns": self.start_ns,
                "mono_end_ns": self.end_ns,
                "native_status": self.native_status,
                "result_status": self.result_status,
                "return_count": self.return_count,
                "failed_keys": self.failed_keys,
                "first_bad_code": self.first_bad_code,
                "error_type": self.error_type,
            },
        )
