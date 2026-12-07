# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import gzip
import json
import logging
import os
import shutil
import socket
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

from torch import profiler

logger = logging.getLogger("atom")
_ACTIVE = False
_NO_SPAN = nullcontext()
_CLOCK_START = "ATOM::profiler/clock_anchor"
_CLOCK_END = "ATOM::profiler/clock_anchor_end"


def span(name: str, suffix: str = ""):
    if _ACTIVE:
        return profiler.record_function(name + suffix)
    return _NO_SPAN


def _clock_sample(name: str) -> dict[str, int | str]:
    samples = []
    for index in range(5):
        event_name = name if index == 0 else f"{name}/{index}"
        marker = profiler.record_function(event_name)
        before = time.perf_counter_ns()
        with marker:
            after = time.perf_counter_ns()
        samples.append(
            {
                "event_name": event_name,
                "monotonic_ns": (before + after) // 2,
                "realtime_ns": time.time_ns(),
                "uncertainty_ns": (after - before + 1) // 2,
            }
        )
    return min(samples, key=lambda sample: sample["uncertainty_ns"])


class ProfilerSession:
    def __init__(
        self,
        out_dir,
        file_prefix,
        activities,
        *,
        role,
        dp_rank,
        tp_rank=None,
        pp_rank=None,
        expected_runners=None,
        record_shapes=False,
        with_stack=False,
        profile_memory=False,
    ):
        self.out_dir = Path(out_dir)
        self.file_prefix = file_prefix
        self.activities = activities
        self.options = {
            "record_shapes": record_shapes,
            "with_stack": with_stack,
            "profile_memory": profile_memory,
        }
        self.identity = {
            "role": role,
            "dp_rank": dp_rank,
            "tp_rank": tp_rank,
            "pp_rank": pp_rank,
            "expected_runners": expected_runners,
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
        }
        self.label = f"Rank {tp_rank}" if role == "runner" else "EngineCore"
        self.capture_id = None
        self._profiler = None
        self._clock = None
        self._trace_path = None

    def start(self, capture_id=None):
        global _ACTIVE
        if self._profiler is not None:
            return
        if _ACTIVE:
            raise RuntimeError("A profiler session is already active in this process")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._clock = self._trace_path = None
        active_profiler = profiler.profile(
            activities=self.activities,
            on_trace_ready=self._export,
            **self.options,
        )
        active_profiler.__enter__()
        self._profiler = active_profiler
        self.capture_id = capture_id
        _ACTIVE = True
        try:
            with profiler.record_function("ATOM::profiler/clock_warmup"):
                pass
            self._clock = {
                **self.identity,
                "capture_id": capture_id,
                **_clock_sample(_CLOCK_START),
            }
        except Exception:
            self.stop()
            raise

    def stop(self) -> Path | None:
        global _ACTIVE
        if self._profiler is None:
            return None
        try:
            if self._clock is not None:
                self._clock["end"] = _clock_sample(_CLOCK_END)
        except Exception:
            logger.exception(
                "Failed to record final profiler clock anchor in %s", self.out_dir
            )
            self._clock = None
        finally:
            _ACTIVE = False
            try:
                self._profiler.__exit__(None, None, None)
            except Exception:
                logger.exception("Profiler stop failed for %s", self.out_dir)
            finally:
                self._profiler = None
                self.capture_id = None
        return self._trace_path

    def _export(self, prof):
        now = datetime.now()
        timestamp = f"{now:%Y%m%d_%H%M%S}_{now.microsecond // 1000:03d}"
        path = self.out_dir / f"{self.file_prefix}_ts_{timestamp}.pt.trace.json.gz"
        raw_path = path.with_suffix("")
        gzip_tmp = path.with_suffix(".gz.tmp")
        start = time.monotonic()
        try:
            prof.export_chrome_trace(str(raw_path))
            with (
                raw_path.open("rb") as src,
                gzip.open(gzip_tmp, "wb", compresslevel=3) as dst,
            ):
                shutil.copyfileobj(src, dst, length=64 * 1024 * 1024)
            gzip_tmp.replace(path)
            self._trace_path = path
            logger.info(
                "%s: trace exported to %s (%.1f MB, %.1fs)",
                self.label,
                path,
                path.stat().st_size / 1e6,
                time.monotonic() - start,
            )
        except Exception:
            logger.exception("Failed to export profiler trace to %s", path)
        finally:
            raw_path.unlink(missing_ok=True)
            gzip_tmp.unlink(missing_ok=True)

        if self._trace_path is not None and self._clock is not None:
            clock_path = path.with_suffix(".gz.clock.json")
            clock_tmp = clock_path.with_suffix(".json.tmp")
            try:
                clock_tmp.write_text(json.dumps(self._clock), encoding="utf-8")
                clock_tmp.replace(clock_path)
            except OSError:
                logger.exception(
                    "Failed to export profiler clock data to %s", clock_path
                )
            finally:
                clock_tmp.unlink(missing_ok=True)
