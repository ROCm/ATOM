# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""In-place CUDA graph recapture state and world-agreement orchestration.

Owns the recapture state for `ModelRunner`, `EngineUtilityHandler`, and
`LLMEngine` so shared engine classes carry a single recapture attribute with no
class-level defaults and zero per-step overhead when `ATOM_ENABLE_RECAPTURE` is
off.
"""

from __future__ import annotations

import contextlib
import logging
import time
import uuid

import numpy as np
import torch

from atom.distributed.group_agreement import group_agree, group_max_each, group_min
from atom.model_engine.collective_rpc import RpcPayload, RpcResult
from atom.utils import envs
from atom.utils.forward_context import reset_forward_context

logger = logging.getLogger("atom")

RECAPTURE_CMD = "recapture"
DEFAULT_CAPTURE_TIMEOUT_S = 120.0


class _AgreementBroken(RuntimeError):
    """Raised when the agreement collective itself fails (transport broken)."""


class CaptureVoter:
    """World CPU-group agreement during a recapture (no-op on boot when
    ``group is None``)."""

    def __init__(self, group=None) -> None:
        self.group = group
        self.failure: BaseException | None = None
        self.verdict: RuntimeError | None = None
        self.agreement_broken: bool = False

    def _agree(self, ok: bool) -> bool:
        try:
            return group_agree(ok, self.group)
        except Exception as exc:
            self.agreement_broken = True
            raise _AgreementBroken(f"agreement collective failed: {exc!r}") from exc
        except BaseException:
            self.agreement_broken = True
            raise

    def _max_each(self, values: tuple[int, ...]) -> tuple[int, ...]:
        try:
            return group_max_each(values, self.group)
        except Exception as exc:
            self.agreement_broken = True
            raise _AgreementBroken(f"agreement collective failed: {exc!r}") from exc
        except BaseException:
            self.agreement_broken = True
            raise

    def _min(self, value: int, group, min_fn=group_min) -> int:
        try:
            return min_fn(value, group)
        except Exception as exc:
            self.agreement_broken = True
            raise _AgreementBroken(f"agreement collective failed: {exc!r}") from exc
        except BaseException:
            self.agreement_broken = True
            raise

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
        """Cast any exception leaving the block as this rank's 'no' at the vote
        its peers call next, once (not re-voting our own verdict or after a
        broken agreement collective)."""
        try:
            yield
        except BaseException as exc:
            if (
                self.group is not None
                and not self.agreement_broken
                and exc is not self.verdict
                and exc is not self.failure
            ):
                self.failure = exc
                if isinstance(exc, Exception):
                    self._agree(False)
                else:
                    # Process-control signal (e.g. KeyboardInterrupt): try to
                    # notify peers, but never let a broken collective replace
                    # the signal with _AgreementBroken.
                    try:
                        self._agree(False)
                    except Exception:
                        logger.exception(
                            "recapture agreement collective failed while reporting interrupt"
                        )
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

    def mark_capture_succeeded(self, runner, pool_bytes: int) -> None:
        """Record a completed CUDA-graph capture (boot, recapture, or rollout
        wake) so subsequent steps use the new graphs."""
        self.graph_pool_bytes = pool_bytes
        self.pool_resident = True
        self.graphs_failed = None
        runner.graphs_off = runner.enforce_eager

    def agree_skip_bucket(self, skip: bool) -> bool:
        """Agree across the recapture world (including TP) whether to skip a
        TR_HYBRID token bucket so TP ranks never diverge in capture votes."""
        if self.voter.group is None:
            return skip
        return bool(self.voter._max_each((int(skip),))[0])

    def min_free_bytes(self, free: int, group, min_fn=group_min) -> int:
        """Minimum free bytes across *group*; during recapture, mark the
        agreement group broken on failure so `failure_told()` does not issue a
        mismatched `group_agree` against peers advancing to `agree_skip_bucket`."""
        if self.voter.group is None:
            return min_fn(free, group)
        return self.voter._min(free, group, min_fn)

    def check_can_recapture(self, runner) -> None:
        """Preflight device responsiveness, lifecycle residency, and VRAM
        headroom before dropping graphs."""
        if not envs.ATOM_ENABLE_RECAPTURE:
            raise RuntimeError(
                "ATOM_ENABLE_RECAPTURE is off on worker; restart with "
                "ATOM_ENABLE_RECAPTURE=1 to enable recapture"
            )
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
        leaves a terminal fault (e.g. a poisoned H2D publication owner or a
        failed agreement collective).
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
                    if runner.h2d_owner._state in ("active", "failed"):
                        raise RuntimeError(
                            f"H2D publication owner is in {runner.h2d_owner._state} "
                            "state; restart required"
                        )
                    if graphs:
                        if eager:
                            raise RuntimeError(
                                "some ranks run eager and others have graphs"
                            )
                        self.check_can_recapture(runner)
                except Exception as exc:
                    logger.exception(
                        f"[{runner.rank_name}] recapture preflight refused"
                    )
                    voter.failure = exc
                except BaseException as exc:
                    voter.failure = exc
                    if voter.group is not None and not voter.agreement_broken:
                        try:
                            voter._agree(False)
                        except Exception:
                            logger.exception(
                                f"[{runner.rank_name}] preflight agreement failed while reporting interrupt"
                            )
                    raise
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
            except Exception as exc:
                logger.exception(
                    f"[{runner.rank_name}] recapture of the CUDA graphs failed"
                )
                error_text = repr(exc)
                agreement_broken = voter.agreement_broken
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

    def fault_name(self) -> str:
        return "" if self.fault is None else self.fault[0]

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
            except Exception as exc:
                logger.exception(f"{handler.label}: release_held_kv failed")
                blocked = str(exc) or repr(exc)
        payload = RpcPayload(
            request_id=f"{RECAPTURE_CMD}-{uuid.uuid4().hex}", args=(blocked,)
        )
        try:
            replies = handler.runner_mgr.utility_rpc(
                "recapture_graphs", payload, timeout=capture_timeout
            )
        except Exception as exc:
            logger.exception(f"{handler.label}: recapture utility_rpc failed")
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
        status = next(s for s in ("wedged", "failed", "refused", "ok") if s in statuses)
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
        graphs = (
            values[0]["graphs"]
            if status == "ok"
            else (
                "unchanged"
                if values and all(v["graphs"] == "unchanged" for v in values)
                else "failed"
            )
        )
        if graphs not in ("eager", "unchanged"):
            try:
                handler._forget_cached_prefixes()
            except Exception as exc:
                logger.exception(f"{handler.label}: _forget_cached_prefixes failed")
                status = "wedged"
                error = (
                    f"{error}; _forget_cached_prefixes: {exc!r}"
                    if error
                    else f"_forget_cached_prefixes: {exc!r}"
                )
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

    def is_wedged(self, engine) -> bool:
        """Fast-path `/health` check: zero work when recapture is off."""
        if not envs.ATOM_ENABLE_RECAPTURE:
            return False
        if self.wedged_scope is not None:
            return True
        return any(
            s.get("graphs_fault") == "wedged"
            for s in engine.core_mgr.latest_metrics.copy().values()
        )

    def faults(self, engine) -> list[str]:
        if not envs.ATOM_ENABLE_RECAPTURE:
            return []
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
            except (RuntimeError, ValueError):
                raise
            except Exception as exc:
                logger.exception("recapture broadcast_utility_command_sync failed")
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
            elif not any(e["status"] == "failed" for e in engines) and any(
                e["status"] == "refused" for e in engines
            ):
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
