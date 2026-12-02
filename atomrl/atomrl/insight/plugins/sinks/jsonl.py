# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The default durable sink: one JSONL file per event source.

The file starts with a header line naming the run, attempt and source; every
other line is one event without those three fields. Each batch is written
with one call, so a crash leaves at most one truncated final line, which the
reader skips and counts.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Any

from atomrl.insight.api.context import RunContext
from atomrl.insight.api.events import InsightEvent
from atomrl.insight.api.plugins import PLUGIN_API_VERSION
from atomrl.insight.core.config import validate_options
from atomrl.insight.core.schema import event_line, header_line

DEFAULTS: dict[str, Any] = {"flush_interval_s": 2.0, "fsync": False}


def events_file_name(source_id: str) -> str:
    """The events file for a source, such as ``events.controller.jsonl``."""
    return f"events.{source_id}.jsonl"


class JsonlSink:
    """Writes events to ``<attempt>/events.<source>.jsonl``.

    Options:
        flush_interval_s: How often the delivery thread flushes the file.
        fsync: Also ``fsync`` at each flush, for storage that loses unsynced
            writes when a node fails.
    """

    plugin_api_version = PLUGIN_API_VERSION

    def __init__(self, options: Mapping[str, Any]) -> None:
        self._options = validate_options("sink jsonl", options, DEFAULTS)
        self._file: IO[str] | None = None
        self.path: Path | None = None

    def open(self, context: RunContext) -> None:
        """Create the file and write its header."""
        self.path = Path(context.attempt_dir) / events_file_name(context.source_id)
        # Held open across write_batch calls; close() releases it.
        self._file = open(self.path, "a", encoding="utf-8")  # noqa: SIM115
        self._file.write(
            header_line(context.run_id, context.attempt_id, context.source_id) + "\n"
        )
        self._file.flush()

    def write_batch(self, events: Sequence[InsightEvent]) -> None:
        """Append whole lines, one write per batch."""
        if self._file is None:
            raise RuntimeError("the sink isn't open")
        self._file.write("".join(event_line(event) + "\n" for event in events))

    def flush(self) -> None:
        """Flush to the operating system, and to storage with ``fsync``."""
        if self._file is None:
            return
        self._file.flush()
        if self._options["fsync"]:
            os.fsync(self._file.fileno())

    def close(self) -> None:
        """Flush and close the file."""
        if self._file is None:
            return
        try:
            self.flush()
        finally:
            self._file.close()
            self._file = None
