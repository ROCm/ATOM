# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The run directory: ``run.json``, attempts, and each attempt's manifest."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import secrets
import socket
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from atomrl.insight.api.context import ATTEMPT_MARKER
from atomrl.insight.api.events import SCHEMA_VERSION
from atomrl.insight.api.plugins import PLUGIN_API_VERSION

RUN_FILE = "run.json"
MANIFEST_FILE = "manifest.json"
ATTEMPTS_DIR = "attempts"
REDACTED = "<redacted>"

# A second guard behind the allowlist: a key that names a credential is
# redacted wherever it appears. The name must end the key, so a setting that
# only mentions one, such as max_token_len_per_gpu, still reaches the hash.
_CREDENTIAL_KEY = re.compile(
    r"(^|[_.-])(token|secret|passw(or)?d|credentials?|api[_-]?key"
    r"|access[_-]?key|private[_-]?key|auth)$",
    re.IGNORECASE,
)
_UNSAFE_ID_CHARS = re.compile(r"[^A-Za-z0-9_.-]+")


def write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON to ``path`` through a temporary file and an atomic rename.

    A reader sees the old file or the new one, never a partial write, even if
    the process dies mid-write. There's no ``fsync``: these files needn't
    survive a power loss, and on a busy disk an ``fsync`` can stall for seconds.
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    """Read a JSON file."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def generate_run_id(prefix: str, when: datetime | None = None) -> str:
    """Return ``<prefix>-<UTC timestamp>-<4 hex digits>``, safe as a directory name."""
    when = when or datetime.now(timezone.utc)
    clean = _UNSAFE_ID_CHARS.sub("-", prefix).strip("-.") or "atomrl"
    return f"{clean}-{when.strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(2)}"


@dataclass(frozen=True)
class AttemptPaths:
    """Where an attempt's files go, and the token its marker file holds."""

    run_id: str
    run_dir: Path
    attempt_id: int
    attempt_dir: Path
    token: str


def open_attempt(output_dir: str | Path, run_id: str) -> AttemptPaths:
    """Create the run directory if needed and the next attempt's directory.

    An existing run continues as its next attempt, which is how a resumed run
    stays in one directory. The attempt directory is created exclusively, so
    two processes can't take the same attempt. It gets a random token in its
    ``ATTEMPT_MARKER`` file, which workers read to show they share it.
    """
    run_dir = Path(output_dir) / run_id
    attempts_dir = run_dir / ATTEMPTS_DIR
    attempts_dir.mkdir(parents=True, exist_ok=True)
    attempt_id = len([p for p in attempts_dir.iterdir() if p.name.isdigit()])
    while True:
        attempt_dir = attempts_dir / str(attempt_id)
        try:
            attempt_dir.mkdir()
            break
        except FileExistsError:
            attempt_id += 1
    token = secrets.token_hex(16)
    (attempt_dir / ATTEMPT_MARKER).write_text(token, encoding="utf-8")
    run_file = run_dir / RUN_FILE
    info = (
        read_json(run_file)
        if run_file.exists()
        else {
            "run_id": run_id,
            "created_wall_ns": time.time_ns(),
            "attempts": [],
        }
    )
    info["attempts"].append(
        {
            "attempt_id": attempt_id,
            "started_wall_ns": time.time_ns(),
            "state": "running",
        }
    )
    write_json_atomic(run_file, info)
    return AttemptPaths(run_id, run_dir, attempt_id, attempt_dir, token)


def close_attempt(paths: AttemptPaths, state: str) -> None:
    """Record an attempt's final state in ``run.json``."""
    run_file = paths.run_dir / RUN_FILE
    info = read_json(run_file)
    for attempt in info.get("attempts", []):
        if attempt.get("attempt_id") == paths.attempt_id:
            attempt["state"] = state
            attempt["ended_wall_ns"] = time.time_ns()
    write_json_atomic(run_file, info)


def redact(value: Any, key: str = "") -> Any:
    """Return ``value`` with every credential-like key's value redacted."""
    if key and _CREDENTIAL_KEY.search(key):
        return REDACTED
    if isinstance(value, Mapping):
        return {str(k): redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


def _lookup(config: Mapping[str, Any], dotted: str) -> Any:
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


def config_snapshot(
    config: Mapping[str, Any], allowlist: Sequence[str]
) -> dict[str, Any]:
    """The allowlisted fields of a configuration, redacted, by dotted path."""
    return {
        path: redact(_lookup(config, path), path.rsplit(".", 1)[-1])
        for path in allowlist
    }


def config_hash(config: Mapping[str, Any]) -> str:
    """A SHA-256 of the whole configuration, redacted, with sorted keys."""
    encoded = json.dumps(redact(config), sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """A file's SHA-256."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_paths(paths: Iterable[Path], root: Path) -> str:
    """One SHA-256 over several files' relative paths and contents, in sorted order.

    Paths are taken relative to ``root``, so the same content hashes the same
    wherever it's stored.
    """
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def dataset_hash(location: str) -> str | None:
    """A content hash of a local dataset, ``None`` if it has no local files."""
    files = local_dataset_files(location)
    if not files:
        return None
    path = Path(location)
    return sha256_paths(files, path if path.is_dir() else path.parent)


def package_versions(names: Iterable[str]) -> dict[str, str | None]:
    """Installed versions of packages, ``None`` for one that isn't installed."""
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def rocm_version(info_file: str = "/opt/rocm/.info/version") -> str | None:
    """The installed ROCm version, from its version file."""
    try:
        return Path(info_file).read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def local_dataset_files(location: str) -> list[Path]:
    """A dataset's local files: the file itself, or a directory's regular files.

    An empty location has none; ``Path("")`` would otherwise be the working
    directory.
    """
    if not location or not location.strip():
        return []
    path = Path(location)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.is_file())
    return []


def dataset_fingerprint(location: str, split: str = "") -> dict[str, Any]:
    """A dataset's identity: its name or path and split, and for local files their size and mtime.

    A path and a timestamp don't identify content; the content hash is added
    later, off the trainer thread.
    """
    files = local_dataset_files(location)
    info: dict[str, Any] = {"location": location, "split": split, "local": bool(files)}
    if files:
        info["files"] = len(files)
        info["size_bytes"] = sum(p.stat().st_size for p in files)
        info["mtime_ns"] = max(p.stat().st_mtime_ns for p in files)
    return info


def process_identity() -> dict[str, Any]:
    """This process's PID, host, boot id and start time.

    ``status`` uses the PID and start time on the same host to confirm that a
    process is gone, since a PID alone can be reused.
    """
    identity: dict[str, Any] = {"pid": os.getpid(), "host": socket.gethostname()}
    try:
        identity["boot_id"] = (
            Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        )
        stat = Path(f"/proc/{os.getpid()}/stat").read_text()
        # Field 22, after the parenthesized command name, is the start time in ticks.
        identity["start_ticks"] = int(stat.rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        pass
    return identity


class Manifest:
    """An attempt's manifest, rewritten atomically whenever it changes.

    Args:
        attempt_dir: The attempt directory.
        base: The initial content.
    """

    def __init__(self, attempt_dir: Path, base: Mapping[str, Any]) -> None:
        self._path = attempt_dir / MANIFEST_FILE
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "plugin_api_version": PLUGIN_API_VERSION,
            "sources": {},
            "artifacts": [],
            **dict(base),
        }

    @property
    def path(self) -> Path:
        """The manifest file."""
        return self._path

    def update(self, **sections: Any) -> None:
        """Set top-level sections."""
        with self._lock:
            self._data.update(sections)

    def set_in(self, section: str, key: str, value: Any) -> None:
        """Set ``data[section][key]``."""
        with self._lock:
            self._data.setdefault(section, {})[key] = value

    def add_source(self, source_id: str, info: Mapping[str, Any]) -> None:
        """Describe a source: its role, rank, host, PID and GPUs."""
        self.set_in("sources", source_id, dict(info))

    def add_artifact(self, artifact: Mapping[str, Any]) -> None:
        """List an artifact."""
        with self._lock:
            self._data.setdefault("artifacts", []).append(dict(artifact))

    def snapshot(self) -> dict[str, Any]:
        """A copy of the content."""
        with self._lock:
            return json.loads(json.dumps(self._data, default=str))

    def write(self) -> None:
        """Rewrite the file atomically."""
        write_json_atomic(self._path, self.snapshot())
