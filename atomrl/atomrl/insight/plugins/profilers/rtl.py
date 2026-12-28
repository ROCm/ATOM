# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The rocm-trace-lite (RTL) profiler plugin.

RTL attaches through ``HSA_TOOLS_LIB`` and ``LD_PRELOAD`` and writes one SQLite
file per process. A crash inside an injected library kills the process and no
Python handler can catch it, so this plugin is stricter than a collector:

- It refuses an environment that isn't in the validated table unless
  ``force`` is set; the table starts empty and the P1C spike fills it.
- ``full`` mode is refused below ROCm 7.13, with no override, because RTL's
  source says it crashes on 7.2 and earlier.
- A worker that spawns children, such as a rollout server, is skipped unless
  forced or a validated ``rollout`` entry covers it, because of RTL #79
  (signal injection crashing spawn children).
- A preflight process runs one kernel under RTL before any worker launches.
- RTL traces a process for its whole life, so a run longer than
  ``max_steps`` is refused unless forced, and the trace size is tracked.

RTL is never imported: the library is located with ``find_spec``.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from atomrl.insight.api.artifacts import TraceArtifact
from atomrl.insight.api.capabilities import ProfilerCapabilities
from atomrl.insight.api.context import RunContext
from atomrl.insight.api.launch import LaunchPatch, WorkerSpec
from atomrl.insight.api.markers import ANNOTATIONS_ENV
from atomrl.insight.api.plugins import PLUGIN_API_VERSION, PreflightResult
from atomrl.insight.core.artifact_store import directory_bytes, scan
from atomrl.insight.core.config import OptionError, validate_options
from atomrl.insight.core.manifest import package_versions, rocm_version

logger = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    "roles": ["actor"],
    "ranks": [0],
    "mode": "lite",
    "force": False,
    "max_steps": 50,
    "max_trace_gb": 20.0,
    "preflight_timeout_s": 180.0,
}
MODES = ("lite", "standard", "hip", "full")
FULL_MODE_MIN_ROCM = (7, 13)
GRACEFUL_EXIT_S = 30.0
ARTIFACT_DIR = "profilers/rtl"
# What a SQLite database its writer didn't close may still keep beside it.
SQLITE_SIDECARS = ("-wal", "-journal")
ANNOTATION_BACKEND = "atomrl.insight.plugins.annotations.roctx"
RTL_PACKAGE = "rocm_trace_lite"
RTL_DISTRIBUTION = "rocm-trace-lite"

PROBE_SCRIPT = (
    "import sys, torch\n"
    "if not torch.cuda.is_available():\n"
    "    sys.exit(3)\n"
    "x = torch.ones(4096, device='cuda')\n"
    "(x * 2).sum().item()\n"
    "torch.cuda.synchronize()\n"
)


@dataclass(frozen=True)
class ValidatedEnvironment:
    """A combination the spike showed to be safe.

    Attributes:
        worker_kind: ``training`` or ``rollout``.
        mode: The RTL mode.
        rocm_min: The lowest ROCm version, as ``(major, minor)``.
        rocm_max: The highest, or ``None`` for no upper bound.
        rtl_version: The RTL version tested, or ``None`` for any.
    """

    worker_kind: str
    mode: str
    rocm_min: tuple[int, int]
    rocm_max: tuple[int, int] | None = None
    rtl_version: str | None = None

    def covers(
        self, worker_kind: str, mode: str, rocm: tuple[int, int] | None, rtl: str | None
    ) -> bool:
        """Whether this entry covers a request."""
        if (worker_kind, mode) != (self.worker_kind, self.mode) or rocm is None:
            return False
        if rocm < self.rocm_min or (self.rocm_max is not None and rocm > self.rocm_max):
            return False
        return self.rtl_version is None or self.rtl_version == rtl


# Filled from the P1C spike. Until then every request needs force: true.
VALIDATED_ENVIRONMENTS: tuple[ValidatedEnvironment, ...] = ()


def capabilities_for(mode: str) -> ProfilerCapabilities:
    """RTL's capabilities in one mode.

    ``lite`` skips packets that already carry a completion signal, which
    includes RCCL kernels; only ``full`` captures graph replay.
    """
    return ProfilerCapabilities(
        requires_preload=True,
        supports_runtime_capture=False,
        supports_kernel_trace=True,
        supports_graph_trace=mode == "full",
        supports_hardware_counters=False,
        supports_collective_trace=mode != "lite",
        records_annotations=True,
    )


def parse_version(text: str | None) -> tuple[int, int] | None:
    """``"7.2.3"`` as ``(7, 2)``, or ``None``."""
    match = re.match(r"^\s*(\d+)\.(\d+)", text or "")
    return (int(match[1]), int(match[2])) if match else None


def locate_rtl() -> Path | None:
    """RTL's shared library, found without importing the package."""
    spec = importlib.util.find_spec(RTL_PACKAGE)
    if spec is None or not spec.submodule_search_locations:
        return None
    library = Path(next(iter(spec.submodule_search_locations))) / "lib" / "librtl.so"
    return library if library.is_file() else None


def _holds_data(path: Path) -> bool:
    try:
        return path.stat().st_size > 0
    except OSError:
        return False


def worker_kind(role: str) -> str:
    """``rollout`` for rollout servers, ``training`` for everything else."""
    return "rollout" if role == "rollout" else "training"


def count_kernels(databases: Sequence[Path]) -> int:
    """Kernels recorded in RTL databases, read with the standard library."""
    total = 0
    for database in databases:
        uri = f"{Path(database).resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            total += int(
                connection.execute("SELECT COUNT(*) FROM rocpd_op").fetchone()[0]
            )
    return total


class RtlProfiler:
    """Arranges RTL kernel traces for selected workers.

    Options:
        roles: Worker roles to trace; ``actor`` also selects fused ``actor+ref``.
        ranks: Ranks to trace; an empty list traces every rank of the roles.
        mode: ``lite``, ``standard``, ``hip`` or ``full``.
        force: Allow an environment that isn't validated, a run longer than
            ``max_steps``, rollout servers, or less free disk than
            ``max_trace_gb``. Never overrides the ``full``-mode ROCm floor.
        max_steps: The longest run traced without ``force``.
        max_trace_gb: The trace size warned about, and the free space required.
        preflight_timeout_s: How long the preflight process may take.
    """

    plugin_api_version = PLUGIN_API_VERSION
    artifact_dir = ARTIFACT_DIR

    def __init__(self, options: Mapping[str, Any]) -> None:
        self._options = validate_options("profiler rtl", options, DEFAULTS)
        if self._options["mode"] not in MODES:
            raise OptionError(f"profiler rtl: mode must be one of {MODES}")
        self._library: Path | None = None
        self._context: RunContext | None = None
        self._rtl_version: str | None = None
        self._rollout_validated = False
        self._warned_budget = False
        self._warned_rollout = False

    @property
    def _out_dir(self) -> Path:
        assert self._context is not None
        return Path(self._context.attempt_dir) / ARTIFACT_DIR

    def capabilities(self) -> ProfilerCapabilities:
        """The configured mode's capabilities."""
        return capabilities_for(self._options["mode"])

    def preflight(self, context: RunContext) -> PreflightResult:
        """Check that tracing is allowed and works here, before any worker launches."""
        self._context = context
        mode = self._options["mode"]
        force = bool(self._options["force"])
        details: dict[str, str] = {"mode": mode, "force": str(force)}
        library = locate_rtl()
        if library is None:
            return PreflightResult(False, "rocm-trace-lite isn't installed", details)
        self._rtl_version = package_versions([RTL_DISTRIBUTION])[RTL_DISTRIBUTION]
        rocm_text = rocm_version()
        rocm = parse_version(rocm_text)
        details.update(
            library=str(library),
            rtl_version=str(self._rtl_version),
            rocm=str(rocm_text),
        )
        if mode == "full" and (rocm is None or rocm < FULL_MODE_MIN_ROCM):
            return PreflightResult(
                False,
                f"full mode needs ROCm 7.13 or later and crashes on 7.2 and earlier; found {rocm_text}",
                details,
            )
        steps = context.options.get("num_training_steps")
        if steps is not None and int(steps) > self._options["max_steps"] and not force:
            return PreflightResult(
                False,
                f"the run has {steps} steps, more than max_steps={self._options['max_steps']}; "
                "RTL traces processes for their whole life",
                details,
            )
        kinds = sorted({worker_kind(role) for role in self._options["roles"]})
        unvalidated = [
            kind
            for kind in kinds
            if not any(
                e.covers(kind, mode, rocm, self._rtl_version)
                for e in VALIDATED_ENVIRONMENTS
            )
        ]
        if unvalidated and not force:
            return PreflightResult(
                False,
                f"no validated environment for {unvalidated} in {mode} mode on ROCm {rocm_text}; "
                "set force: true to try anyway",
                details,
            )
        details["forced"] = str(bool(unvalidated))
        self._rollout_validated = "rollout" in kinds and "rollout" not in unvalidated
        self._out_dir.mkdir(parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(self._out_dir).free / 1e9
        details["free_gb"] = f"{free_gb:.1f}"
        if free_gb < self._options["max_trace_gb"] and not force:
            return PreflightResult(
                False,
                f"{free_gb:.1f} GB free, less than max_trace_gb={self._options['max_trace_gb']}",
                details,
            )
        ok, reason = self._probe(library)
        if not ok:
            return PreflightResult(False, reason, details)
        self._library = library
        return PreflightResult(True, "", details)

    def _probe(self, library: Path) -> tuple[bool, str]:
        """Run one kernel in a fresh process under RTL and check its trace."""
        with tempfile.TemporaryDirectory(
            dir=self._out_dir, prefix=".preflight-"
        ) as tmp:
            env = dict(os.environ)
            env["HSA_TOOLS_LIB"] = str(library)
            preload = env.get("LD_PRELOAD")
            env["LD_PRELOAD"] = f"{library}:{preload}" if preload else str(library)
            env["RTL_OUTPUT"] = f"{tmp}/preflight_%p.db"
            env["RTL_MODE"] = self._options["mode"]
            try:
                result = subprocess.run(
                    [sys.executable, "-c", PROBE_SCRIPT],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self._options["preflight_timeout_s"],
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return False, "the preflight process timed out"
            if result.returncode == 3:
                return False, "the preflight process found no GPU"
            if result.returncode != 0:
                tail = (result.stderr or "").strip().splitlines()[-1:] or [""]
                return (
                    False,
                    f"the preflight process exited with {result.returncode}: {tail[0]}",
                )
            databases = sorted(Path(tmp).glob("preflight_*.db"))
            if not databases:
                return False, "the preflight trace wasn't written"
            try:
                kernels = count_kernels(databases)
            except sqlite3.Error as exc:
                return False, f"the preflight trace can't be read: {exc}"
            if kernels == 0:
                return False, "the preflight trace holds no kernel"
        return True, ""

    def _selected(self, spec: WorkerSpec) -> bool:
        roles = set(self._options["roles"])
        if not roles.intersection(spec.role.split("+")):
            return False
        ranks = self._options["ranks"]
        return not ranks or spec.rank in ranks

    def prepare_worker(self, spec: WorkerSpec) -> LaunchPatch | None:
        """The RTL settings for a selected worker, or ``None``."""
        if self._library is None or self._context is None or not self._selected(spec):
            return None
        if (
            spec.spawns_children
            and not self._options["force"]
            and not self._rollout_validated
        ):
            if not self._warned_rollout:
                logger.warning(
                    "Insight RTL: not tracing %s workers, which spawn children (RTL #79); "
                    "set force: true to try",
                    spec.role,
                )
                self._warned_rollout = True
            return None
        output = f"{self._out_dir}/{spec.role}-r{spec.rank}-{spec.launch_id}-%p.db"
        return LaunchPatch(
            env={
                "HSA_TOOLS_LIB": str(self._library),
                "RTL_OUTPUT": output,
                "RTL_MODE": self._options["mode"],
                ANNOTATIONS_ENV: ANNOTATION_BACKEND,
            },
            env_prepend={"LD_PRELOAD": str(self._library)},
            graceful_exit_s=GRACEFUL_EXIT_S,
        )

    def artifacts(self) -> Sequence[TraceArtifact]:
        """The trace databases in the attempt, with the mode and coverage.

        A database whose process didn't close it, such as one killed while
        exiting, keeps part of its data in a write-ahead log or journal beside
        it. That file is listed after the database, which is marked
        ``finalized: false``; the two must be copied together.
        """
        if self._context is None:
            return []
        attempt_dir = Path(self._context.attempt_dir)
        metadata = {
            "mode": self._options["mode"],
            "rtl_version": self._rtl_version,
            "capabilities": self.capabilities().to_dict(),
        }
        listed: list[TraceArtifact] = []
        unfinished = 0
        for database in scan(attempt_dir, ARTIFACT_DIR, "rtl", ".db", metadata):
            sidecars = [
                f"{database.path}{suffix}"
                for suffix in SQLITE_SIDECARS
                if _holds_data(attempt_dir / f"{database.path}{suffix}")
            ]
            listed.append(
                replace(
                    database, metadata={**database.metadata, "finalized": not sidecars}
                )
            )
            listed.extend(
                replace(
                    database,
                    path=path,
                    metadata={**database.metadata, "sidecar_of": database.path},
                )
                for path in sidecars
            )
            unfinished += bool(sidecars)
        if unfinished:
            logger.warning(
                "Insight RTL: %d trace databases weren't closed by their process; "
                "each is listed with the SQLite log beside it, and the two must be "
                "copied together",
                unfinished,
            )
        return listed

    def health(self) -> dict[str, Any]:
        """The trace size against the budget, for the health record."""
        if self._context is None:
            return {}
        size = directory_bytes(self._out_dir)
        over = size > self._options["max_trace_gb"] * 1e9
        if over and not self._warned_budget:
            logger.warning(
                "Insight RTL: traces reached %.1f GB, past max_trace_gb=%s; RTL can't be stopped",
                size / 1e9,
                self._options["max_trace_gb"],
            )
            self._warned_budget = True
        return {"trace_bytes": size, "over_budget": over}
