# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Read RPD SQLite bundles exclusively from a private, verified copy."""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from atomrl.insight.api.artifacts import TraceArtifact
from atomrl.insight.api.dataset import Annotation, KernelInterval


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class RtlReader:
    """Recover committed WAL rows without checkpointing the original trace."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        unknown = set(options) - {"attempt_dir", "artifacts", "sources"}
        if unknown:
            raise ValueError(f"unknown RTL reader options: {sorted(unknown)}")
        self.root = Path(options["attempt_dir"]).resolve()
        self.artifacts = options.get("artifacts", ())
        self.sources = options.get("sources", {})
        self.diagnostics: list[dict[str, Any]] = []

    def _path(self, name: str) -> Path:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("artifact path must be relative to its attempt")
        resolved = (self.root / path).resolve()
        if not resolved.is_relative_to(self.root):
            raise ValueError("artifact escapes attempt directory")
        return resolved

    def read(self, artifact: TraceArtifact) -> Iterator[KernelInterval | Annotation]:
        """Yield kernels and annotations; quarantine invalid artifact bundles."""
        if not artifact.gathered:
            self.diagnostics.append(
                {"artifact": artifact.path, "reason": "not_gathered"}
            )
            return
        if not artifact.path.endswith(".db"):
            return
        try:
            bundle = [artifact.to_dict()] + [
                a
                for a in self.artifacts
                if a.get("metadata", {}).get("sidecar_of") == artifact.path
            ]
            expected = {str(a["path"]) for a in bundle}
            for suffix in ("-wal", "-journal"):
                candidate = self._path(artifact.path + suffix)
                if (
                    candidate.exists()
                    and candidate.stat().st_size
                    and artifact.path + suffix not in expected
                ):
                    raise ValueError(
                        "unlisted sidecar; bundle is not a stable snapshot"
                    )
            with tempfile.TemporaryDirectory(prefix="atomrl-insight-rtl-") as temporary:
                target = Path(temporary)
                for item in bundle:
                    source = self._path(item["path"])
                    if item.get("metadata", {}).get("sidecar_of") and item[
                        "path"
                    ] not in (
                        artifact.path + "-wal",
                        artifact.path + "-journal",
                        artifact.path + "-shm",
                    ):
                        raise ValueError("invalid SQLite sidecar name")
                    copy = target / source.name
                    shutil.copyfile(source, copy)
                    if (
                        item.get("size_bytes") is not None
                        and copy.stat().st_size != item["size_bytes"]
                    ):
                        raise ValueError("artifact size mismatch")
                    if item.get("sha256") and _digest(copy) != item["sha256"]:
                        raise ValueError("artifact checksum mismatch")
                    if not item.get("sha256"):
                        self.diagnostics.append(
                            {"artifact": item["path"], "reason": "checksum_unavailable"}
                        )
                database = target / Path(artifact.path).name
                connection = sqlite3.connect(str(database))
                try:
                    # Materialize the whole artifact first: a corrupt page found
                    # late must not leave earlier rows in the dataset.
                    records = list(self._records(connection, artifact))
                finally:
                    connection.close()
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.diagnostics.append(
                {
                    "artifact": artifact.path,
                    "reason": "trace_unavailable",
                    "detail": str(exc),
                }
            )
            return
        if artifact.metadata.get("finalized") is False:
            self.diagnostics.append(
                {"artifact": artifact.path, "reason": "trace_unfinalized"}
            )
        yield from records

    def _records(
        self, connection: sqlite3.Connection, artifact: TraceArtifact
    ) -> Iterator[KernelInterval | Annotation]:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if not {"rocpd_op", "rocpd_string"} <= tables:
            raise ValueError("unsupported RPD schema")
        source = artifact.metadata.get("source_id") or Path(artifact.path).stem
        candidates = [
            name
            for name, info in self.sources.items()
            if artifact.role
            and info.get("role") == artifact.role
            and info.get("rank") == artifact.rank
            and artifact.pid is not None
            and info.get("pid") == artifact.pid
            and (not artifact.host or info.get("host") == artifact.host)
        ]
        if len(candidates) == 1:
            source = candidates[0]
        columns = {row[1] for row in connection.execute("PRAGMA table_info(rocpd_op)")}
        if not {"gpuId", "start", "end", "description_id"} <= columns:
            raise ValueError("unsupported rocpd_op columns")
        # roctx ranges are UserMarker rows (gpuId -1); prefer the op type when
        # the schema records it, else fall back to the negative device.
        op_type = (
            "t.string"
            if "opType_id" in columns and "rocpd_string" in tables
            else "NULL"
        )
        join = (
            " LEFT JOIN rocpd_string t ON o.opType_id=t.id" if op_type != "NULL" else ""
        )
        query = f"SELECT o.gpuId,o.start,o.end,s.string,{op_type} FROM rocpd_op o LEFT JOIN rocpd_string s ON o.description_id=s.id{join} ORDER BY o.gpuId,o.start"
        invalid = 0
        for device, start, end, name, kind in connection.execute(query):
            if (
                type(device) is not int
                or type(start) is not int
                or type(end) is not int
                or end < start
            ):
                invalid += 1
                continue
            if kind == "UserMarker" if kind is not None else device < 0:
                # P1 pushes only rl.* names (api/stages.py via roctx.py).
                if name and name.startswith("rl."):
                    yield Annotation(name, source, start, end, "mono")
            elif device >= 0:
                yield KernelInterval(
                    name or "unknown", source, device, start, end, "mono"
                )
        if invalid:
            self.diagnostics.append(
                {
                    "artifact": artifact.path,
                    "reason": "invalid_trace_interval",
                    "rows": invalid,
                }
            )
        if "rocpd_api" in tables:
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(rocpd_api)")
            }
            if {"start", "end", "apiName_id", "args_id"} <= columns:
                query = "SELECT a.start,a.end,n.string,s.string FROM rocpd_api a LEFT JOIN rocpd_string n ON a.apiName_id=n.id LEFT JOIN rocpd_string s ON a.args_id=s.id ORDER BY a.start"
                for start, end, name, args in connection.execute(query):
                    label = (
                        args
                        if isinstance(args, str) and args.startswith("rl.")
                        else name
                    )
                    if (
                        isinstance(label, str)
                        and label.startswith("rl.")
                        and type(start) is int
                        and type(end) is int
                        and end >= start
                    ):
                        yield Annotation(label, source, start, end, "mono")
