# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""In-place CUDA graph recapture state and orchestration.

Owns the per-runner, per-utility-handler, and per-engine recapture state so
shared engine classes (`ModelRunner`, `EngineUtilityHandler`, `LLMEngine`)
carry at most one recapture attribute set in `__init__` and no class-level
defaults shaped for test stand-ins.
"""

from __future__ import annotations

import contextlib
import logging
import time
import uuid
import weakref
from typing import Any

import numpy as np
import torch

from atom.distributed.group_agreement import group_agree, group_max_each
from atom.model_engine.collective_rpc import RpcPayload, RpcResult
from atom.utils import envs
from atom.utils.forward_context import reset_forward_context

logger = logging.getLogger("atom")

RECAPTURE_CMD = "recapture"
DEFAULT_CAPTURE_TIMEOUT_S = 120.0


_RECAPTURE_ERRORS = (
    RuntimeError,
    ValueError,
    OSError,
    LookupError,
    AttributeError,
    TypeError,
    AssertionError,
    ArithmeticError,
    MemoryError,
    BufferError,
)


class _AgreementBroken(RuntimeError):
    """Raised when the agreement collective itself fails (transport broken)."""


class CaptureVoter:
    """World CPU-group agreement during a recapture (no-op on boot when
    ``group is None``)."""

    def __init__(self, group=None) -> None:
        self.group = group
        self.failure: Exception | None = None
        self.verdict: RuntimeError | None = None
        self.agreement_broken: bool = False

    def _agree(self, ok: bool) -> bool:
        try:
            return group_agree(ok, self.group)
        except _RECAPTURE_ERRORS as exc:
            self.agreement_broken = True
            raise _AgreementBroken(f"agreement collective failed: {exc!r}") from exc

    def _max_each(self, values: tuple[int, ...]) -> tuple[int, ...]:
        try:
            return group_max_each(values, self.group)
        except _RECAPTURE_ERRORS as exc:
            self.agreement_broken = True
            raise _AgreementBroken(f"agreement collective failed: {exc!r}") from exc

    def vote(self) -> None:
        """Cast this rank's vote before a collective; raises on every rank
        when any rank failed."""
        if self.group is None:
            return
        if not self._agree(self.failure is None):
            self.verdict = RuntimeError(
                f"a peer rank failed during the capture: {self.failure!r}"
                if self.failure is not None
                else "a peer rank failed during the capture"
            )
            raise self.verdict

    @contextlib.contextmanager
    def failure_told(self):
        """Cast an exception leaving the block as this rank's 'no' at the vote
        its peers call next, once (not re-voting our own verdict or after a
        broken agreement collective)."""
        try:
            yield
        except _RECAPTURE_ERRORS as exc:
            if (
                self.group is not None
                and not self.agreement_broken
                and not isinstance(exc, _AgreementBroken)
                and exc is not self.verdict
                and exc is not self.failure
            ):
                self.failure = exc
                self._agree(False)
            raise


class RunnerRecapture:
    """Per-`ModelRunner` recapture state and capture/recovery logic."""

    def __init__(self) -> None:
        self.voter: CaptureVoter = CaptureVoter(None)
        self.ca_configured: bool = False
        self.owns_shared_kv_pool: bool = False
        self.graph_pool_bytes: int = 0
        self.pool_resident: bool = False
        self.graphs_failed: str | None = None

    def configure_custom_all_reduce(self) -> None:
        """Switch custom all-reduce communicators to copy-in once before the
        first capture when ``ATOM_ENABLE_RECAPTURE=1`` (ROCm/aiter#9134)."""
        if envs.ATOM_ENABLE_RECAPTURE and not self.ca_configured:
            from aiter.dist.parallel_state import set_custom_all_reduce_recapture

            set_custom_all_reduce_recapture()
            self.ca_configured = True

    def agree_skip_bucket(self, skip: bool) -> bool:
        """Agree across the recapture world (including TP) whether to skip a
        TR_HYBRID token bucket so TP ranks never diverge in capture votes."""
        if self.voter.group is None:
            return skip
        return bool(self.voter._max_each((int(skip),))[0])

    def check_can_recapture(self, runner) -> None:
        """Preflight device responsiveness, lifecycle residency, and VRAM
        headroom before dropping graphs."""
        if self.owns_shared_kv_pool and runner.kv_cache is None:
            raise RuntimeError("KV cache is not bound (e.g. engine is sleeping)")
        if runner.h2d_owner._state in ("active", "failed"):
            raise RuntimeError(
                f"H2D publication owner is in {runner.h2d_owner._state} state; "
                "restart required"
            )
        free = torch.cuda.mem_get_info()[0]
        needed = self.graph_pool_bytes * 5 // 4
        reclaimable = self.graph_pool_bytes if self.pool_resident else 0
        if free + reclaimable < needed:
            raise RuntimeError(
                f"{free / (1 << 30):.2f} GiB free, and the last graph pool took "
                f"{self.graph_pool_bytes / (1 << 30):.2f} GiB (about "
                f"{needed / (1 << 30):.2f} GiB needed)"
            )
        reason = runner.attn_metadata_builder.recapture_block_reason()
        if reason is not None:
            raise RuntimeError(reason)

    def reset_failed_capture(self, runner, error_text: str) -> None:
        """Degrade to eager, clear partial capture state, and re-apply the
        torch reserved-memory cap after a failed recapture."""
        from atom.model_ops.dcp_ops import reset_dcp_mailbox_launches
        from atom.rollout.memory_manager import release_cudagraphs

        self.graphs_failed = error_text
        runner.graphs_off = True
        if runner.sp_mega_moe is not None:
            runner.sp_mega_moe.after_warmup("a failed CUDA-graph capture")
        release_cudagraphs(runner)
        self.pool_resident = False
        reset_dcp_mailbox_launches()
        runner.req_graph = None
        runner.capture_sizes.sort()
        runner.capture_sizes_np = np.asarray([0], dtype=np.int32)
        reset_forward_context()
        runner.attn_metadata_builder.reset_cache_after_capture()
        torch.cuda.empty_cache()
        runner._cap_torch_allocator(runner.primed_cache_bytes)

    def recapture_graphs(self, runner, blocked: str | None = None) -> dict:
        """Drop and re-record CUDA graphs over resident weights and KV pool.

        World ranks vote on preflight (``"refused"`` drops nothing) and at every
        collective checkpoint in `capture_cudagraph`; any failure degrades all
        ranks to eager (``"failed"``) so a later call can retry unless cleanup
        leaves a terminal fault (e.g. a failed H2D publication owner or a failed
        agreement collective).
        """
        started = time.perf_counter()
        from aiter.dist.parallel_state import get_world_group

        from atom.rollout.memory_manager import release_cudagraphs

        marker = getattr(runner, "_graphs_released_for_sleep", False)
        world = get_world_group()
        voter = CaptureVoter(world.cpu_group if world.world_size > 1 else None)
        error_text: str | None = None
        dropped = False
        preflight_refused = False
        agreement_broken = False
        self.voter = voter
        try:
            try:
                eager, graphs = voter._max_each(
                    (int(runner.enforce_eager), int(not runner.enforce_eager))
                )
                try:
                    if blocked:
                        raise RuntimeError(blocked)
                    if graphs:
                        if eager:
                            raise RuntimeError(
                                "some ranks run eager and others have graphs"
                            )
                        self.check_can_recapture(runner)
                except (RuntimeError, ValueError, OSError) as exc:
                    voter.failure = exc
                if not voter._agree(voter.failure is None):
                    preflight_refused = True
                    raise voter.failure or RuntimeError("a peer rank cannot capture")
                if not graphs:
                    return {
                        "status": "ok",
                        "graphs": "eager",
                        "capture_s": 0.0,
                        "error": None,
                    }
                dropped = True
                with voter.failure_told():
                    torch.cuda.synchronize()
                    release_cudagraphs(runner)
                    self.pool_resident = False
                    torch.cuda.empty_cache()
                    self.graphs_failed = None
                    runner.graphs_off = runner.enforce_eager
                    voter.vote()
                    runner.capture_cudagraph(profile=False)
            except _RECAPTURE_ERRORS as exc:
                if dropped:
                    logger.exception(
                        f"[{runner.rank_name}] recapture of the CUDA graphs failed"
                    )
                error_text = repr(exc)
                agreement_broken = voter.agreement_broken or isinstance(
                    exc, _AgreementBroken
                )
            finally:
                # Release captured exception tracebacks and their local tensor
                # frames before reclaiming GPU memory and reapplying the cap.
                voter.failure = None
                voter.verdict = None
                self.voter = CaptureVoter(None)
            if dropped and error_text is not None:
                self.reset_failed_capture(runner, error_text)
        finally:
            runner._graphs_released_for_sleep = marker
        h2d_poisoned = runner.h2d_owner._state in ("active", "failed")
        if (
            h2d_poisoned
            or agreement_broken
            or (error_text is not None and not dropped and not preflight_refused)
        ):
            status = "wedged"
        elif error_text is None:
            status = "ok"
        elif dropped:
            status = "failed"
        else:
            status = "refused"
        return {
            "status": status,
            "graphs": (
                "captured" if status == "ok" else "failed" if dropped else "unchanged"
            ),
            "capture_s": time.perf_counter() - started,
            "error": error_text,
        }


class UtilityRecapture:
    """Per-`EngineUtilityHandler` recapture state and RPC coordinator."""

    def __init__(self) -> None:
        self.fault: tuple[str, str] | None = None

    def handle(self, handler, args: dict, remaining_timeout_fn) -> tuple[dict, bool]:
        capture_timeout = remaining_timeout_fn(args, DEFAULT_CAPTURE_TIMEOUT_S)
        if args.get("dp_sync") and handler.engine.dp_group is not None:
            capture_timeout = max(capture_timeout, 1.0)
        if handler.engine.dp_group is not None and not args.get("dp_sync"):
            reply = {
                "cmd": RECAPTURE_CMD,
                "result": {
                    "status": "refused",
                    "graphs": "unchanged",
                    "capture_s": 0.0,
                    "error": "DP recapture requires dp_sync=True",
                    "restart_required": False,
                },
            }
            return reply, False
        blocked = None
        if self.fault is not None and self.fault[0] != "failed":
            blocked = f"restart required: {self.fault[1]}"
        elif handler.scheduler.running:
            blocked = "engine is not drained (requests are still running)"
        else:
            try:
                handler.scheduler.release_held_kv()
            except (RuntimeError, ValueError, AssertionError, KeyError) as exc:
                blocked = str(exc) or repr(exc)
        payload = RpcPayload(
            request_id=f"{RECAPTURE_CMD}-{uuid.uuid4().hex}", args=(blocked,)
        )
        try:
            replies = handler.runner_mgr.utility_rpc(
                "recapture_graphs", payload, timeout=capture_timeout
            )
        except (OSError, RuntimeError, TimeoutError) as exc:
            replies = [
                RpcResult(payload.request_id, 0, error=repr(exc), unanswered=True)
            ]
        values = [r.value for r in replies if r.ok]
        statuses = (
            {v["status"] for v in values}
            | {"refused" for r in replies if r.refused_before_writing}
            | {
                "wedged"
                for r in replies
                if r.unanswered or not (r.ok or r.refused_before_writing)
            }
        )
        status = next(s for s in ("wedged", "refused", "failed", "ok") if s in statuses)
        error = (
            "; ".join(
                sorted({v["error"] for v in values if v["error"]})
                + [r.error for r in replies if not r.ok]
            )
            or None
        )
        if status == "refused":
            reply = {
                "cmd": RECAPTURE_CMD,
                "result": {
                    "status": "refused",
                    "graphs": "unchanged",
                    "capture_s": 0.0,
                    "error": error,
                    "restart_required": False,
                },
            }
            return reply, False
        graphs = values[0]["graphs"] if status == "ok" else "failed"
        if graphs != "eager":
            handler._forget_cached_prefixes()
        self.fault = None if status == "ok" else (status, error)
        logger.info(
            f"{handler.label}: recapture {status}" + (f": {error}" if error else "")
        )
        reply = {
            "cmd": RECAPTURE_CMD,
            "result": {
                "status": status,
                "graphs": graphs,
                "capture_s": max((v["capture_s"] for v in values), default=0.0),
                "error": error,
                "restart_required": status == "wedged",
            },
        }
        return reply, True


class EngineRecapture:
    """Per-`LLMEngine` recapture state (drain hold on wedge + fault view)."""

    def __init__(self) -> None:
        self.wedged_scope: contextlib.ExitStack | None = None

    @staticmethod
    def _engine_count(engine) -> int:
        sockets = engine.core_mgr.control_sockets
        return len(sockets) if sockets else engine.data_parallel_size

    def faults(self, engine) -> list[str]:
        if self.wedged_scope is not None:
            return ["wedged"] * self._engine_count(engine)
        return [
            s.get("graphs_fault", "")
            for s in engine.core_mgr.latest_metrics.copy().values()
        ]

    def run(
        self,
        engine,
        timeout: float = 300.0,
        capture_timeout: float = DEFAULT_CAPTURE_TIMEOUT_S,
    ) -> dict:
        if not envs.ATOM_ENABLE_RECAPTURE:
            raise RuntimeError(
                "ATOM_ENABLE_RECAPTURE is off; set ATOM_ENABLE_RECAPTURE=1 before "
                "startup to enable in-place CUDA graph recapture"
            )
        if engine.config.enable_dwdp:
            raise RuntimeError("recapture is not supported under DWDP")
        if "wedged" in self.faults(engine):
            raise RuntimeError(
                "restart required: an earlier recapture left an engine wedged"
            )
        started = time.perf_counter()
        with contextlib.ExitStack() as scope:
            scope.enter_context(engine.core_mgr.drained(timeout))
            drained = time.perf_counter()
            try:
                replies = engine.core_mgr.broadcast_utility_command_sync(
                    RECAPTURE_CMD,
                    timeout=capture_timeout,
                    dp_sync=True,
                )
                engines = [
                    {"engine": i, **reply["result"]} for i, reply in enumerate(replies)
                ]
            except TimeoutError as exc:
                engines = [
                    {
                        "engine": i,
                        "status": "wedged",
                        "graphs": "failed",
                        "capture_s": time.perf_counter() - drained,
                        "error": f"not all engines answered: {exc}",
                        "restart_required": True,
                    }
                    for i in range(self._engine_count(engine))
                ]
            if any(e["status"] == "wedged" or e["restart_required"] for e in engines):
                self.wedged_scope = scope.pop_all()
            elif any(e["status"] == "refused" for e in engines):
                reasons = "; ".join(
                    sorted(
                        {
                            e["error"]
                            for e in engines
                            if e["status"] == "refused" and e.get("error")
                        }
                    )
                )
                raise RuntimeError(reasons or "recapture refused")
        return {
            "recaptured": all(e["status"] == "ok" for e in engines),
            "restart_required": any(e["restart_required"] for e in engines),
            "phases": {
                "drain_s": drained - started,
                "capture_s": max(e["capture_s"] for e in engines),
                "total_s": time.perf_counter() - started,
            },
            "engines": engines,
        }


# Weakly-keyed registries populated by real __init__ calls so stand-in objects
# (SimpleNamespace or object.__new__ in unrelated unit tests) never need
# recapture fields or class-level defaults on shared classes.
_RUNNER_RECAPTURE: weakref.WeakKeyDictionary[Any, RunnerRecapture] = (
    weakref.WeakKeyDictionary()
)
_UTILITY_RECAPTURE: weakref.WeakKeyDictionary[Any, UtilityRecapture] = (
    weakref.WeakKeyDictionary()
)
_ENGINE_RECAPTURE: weakref.WeakKeyDictionary[Any, EngineRecapture] = (
    weakref.WeakKeyDictionary()
)


def attach_runner(runner) -> RunnerRecapture:
    state = RunnerRecapture()
    if type(runner).__weakrefoffset__:
        _RUNNER_RECAPTURE[runner] = state
    return state


def attach_utility(handler) -> UtilityRecapture:
    state = UtilityRecapture()
    if type(handler).__weakrefoffset__:
        _UTILITY_RECAPTURE[handler] = state
    return state


def attach_engine(engine) -> EngineRecapture:
    state = EngineRecapture()
    if type(engine).__weakrefoffset__:
        _ENGINE_RECAPTURE[engine] = state
    return state


def runner_state(runner) -> RunnerRecapture | None:
    if type(runner).__weakrefoffset__:
        return _RUNNER_RECAPTURE.get(runner)
    return None


def vote(runner) -> None:
    state = runner_state(runner)
    if state is not None:
        state.voter.vote()


def failure_told(runner):
    state = runner_state(runner)
    return state.voter.failure_told() if state is not None else contextlib.nullcontext()


def agree_skip_bucket(runner, skip: bool) -> bool:
    state = runner_state(runner)
    return state.agree_skip_bucket(skip) if state is not None else skip


def configure_custom_all_reduce(runner) -> None:
    state = runner_state(runner)
    if state is not None:
        state.configure_custom_all_reduce()


def record_graph_pool_bytes(runner, pool_bytes: int) -> None:
    state = runner_state(runner)
    if state is not None:
        state.graph_pool_bytes = pool_bytes
        state.pool_resident = True


def mark_shared_kv_pool(runner) -> None:
    state = runner_state(runner)
    if state is not None:
        state.owns_shared_kv_pool = True


def graphs_failed(runner) -> str | None:
    state = runner_state(runner)
    return None if state is None else state.graphs_failed


def utility_fault_name(handler) -> str:
    if type(handler).__weakrefoffset__:
        state = _UTILITY_RECAPTURE.get(handler)
        if state is not None and state.fault is not None:
            return state.fault[0]
    return ""


def engine_graph_faults(engine) -> list[str]:
    if type(engine).__weakrefoffset__:
        state = _ENGINE_RECAPTURE.get(engine)
        if state is not None:
            return state.faults(engine)
    return []


def metrics_graph_faults(engine) -> list[str]:
    if type(engine).__weakrefoffset__:
        state = _ENGINE_RECAPTURE.get(engine)
        if state is not None:
            return state.faults(engine)
    return [
        s.get("graphs_fault", "")
        for s in engine.core_mgr.latest_metrics.copy().values()
    ]
