# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import logging
import queue
import threading
import time
import uuid
from collections.abc import Iterable
from typing import ClassVar

import numpy as np

from atom.model_engine.capabilities import (
    RDMA_WEIGHT_RECEIVE_FEATURE,
    WEIGHT_RELOAD_FEATURE,
)
from atom.model_engine.collective_rpc import (
    COLLECTIVE_RPC_CMD,
    DESTROY_RDMA_WEIGHT_GROUP_CMD,
    DISCARD_WEIGHT_SYNC_CMD,
    FINISH_WEIGHT_SYNC_CMD,
    INIT_RDMA_WEIGHT_GROUP_CMD,
    RECEIVE_WEIGHTS_RDMA_CMD,
    RpcPayload,
    RpcResult,
    checked_timeout,
)
from atom.model_engine.pd_recapture import pd_idle
from atom.model_engine.sequence import BlockTable, SequenceStatus
from atom.model_loader.weight_cache.relay import node_load
from atom.utils import envs

logger = logging.getLogger("atom")


# Commands whose senders never wait, so their handlers answer nothing and a
# synchronous caller could only wait out its timeout on them.
FIRE_AND_FORGET_UTILITY_CMDS = frozenset(
    {"abort_request", "get_mtp_stats", "release_constraints"}
)
WEIGHT_UPDATE_UTILITY_CMDS = frozenset(
    {
        "update_weights",
        "update_weights_shm",
        "update_weights_ipc",
        RECEIVE_WEIGHTS_RDMA_CMD,
    }
)
# As vLLM's pause_generation(mode="keep") / resume_generation.
PAUSE_GENERATION_CMD = "pause_generation"
RESUME_GENERATION_CMD = "resume_generation"
# Record the CUDA graphs again, in place, in one command.
RECAPTURE_CMD = "recapture"
# How long a recapture's command may take before a rank that has not answered is called
# stuck (a collective whose peer failed never ends, nor a vote a stuck rank never
# reaches); `LLMEngine.recapture`'s ``capture_timeout`` overrides it.
DEFAULT_CAPTURE_TIMEOUT_S = 120.0
# What aiter's custom all-reduce raises when the ranks' captures registered unequal numbers
# of graph buffers (a failed capture leaves its partial set; it is registered by position,
# and nothing in process clears it): no later capture can succeed.
_CA_GRAPH_BUFFER_MISMATCH = "ranks recorded different numbers of CUDA graph buffers"
# A weight cache daemon's `stop`, `load` and `restore`, for the engine whose
# runners map its weights (weight_cache.session.serve_notices).
WEIGHTS_STOPPED_CMD = "weights_stopped"
WEIGHTS_IN_USE_CMD = "weights_in_use"
# A launch across nodes: its `load`, for the daemon of this engine's node
# (weight_cache.session._load_across, relay.node_load).
WEIGHTS_NODE_CMD = "weights_node"
# Commands refused while a drain is active (`scheduler.admission_closed` /
# `CoreManager._drain_lock`). `pause_generation(mode="drain")` is exempted so
# `CoreManager.drained()` can poll until every engine finishes.
DRAIN_EXCLUSIVE_UTILITY_CMDS = frozenset(
    {
        PAUSE_GENERATION_CMD,
        WEIGHTS_STOPPED_CMD,
        "release_memory",
        "resume_memory",
        "clear_kv_cache",
        *WEIGHT_UPDATE_UTILITY_CMDS,
    }
)


def memory_tags(args) -> tuple[str, ...]:
    """The resources a release_memory / resume_memory acts on; none named
    means both, as the runner reads it."""
    tags = args.get("tags") if isinstance(args, dict) else None
    return ("weights", "kv_cache") if tags is None else tuple(tags)


def kv_change(cmd: str, args) -> str | None:
    """What *cmd* does to the KV pool: ``"weights"`` if it commits new weights
    (the update's last step clears the KV cache), ``"kv"`` if it zeroes, frees
    or reallocates the pool, ``None`` if neither."""
    args = args if isinstance(args, dict) else {}
    if cmd in WEIGHT_UPDATE_UTILITY_CMDS:
        return "weights" if completes_weight_sync(cmd, args) else None
    if cmd == "clear_kv_cache":
        return "kv"
    # The daemon wrote other values into the weights the runners map.
    if cmd == WEIGHTS_IN_USE_CMD and args.get("changed"):
        return "weights"
    # A resume reallocates the pool too, so the block tables running sequences
    # hold no longer point at their KV.
    if cmd in ("release_memory", "resume_memory") and "kv_cache" in memory_tags(args):
        return "kv"
    return None


def physical_block_count(tables: Iterable[BlockTable], num_blocks: int) -> int:
    """Physical blocks across tables, a shared prefix counted once.

    A boolean mask over the pool, filled from each table's buffer. Building a
    Python set of every id costs tens to hundreds of milliseconds once finished
    requests hold a long context, and this runs on the engine thread.
    """
    seen = np.zeros(num_blocks, dtype=bool)
    for table in tables:
        seen[np.frombuffer(table, dtype=np.int32)] = True
    return int(seen.sum())


def completes_weight_sync(cmd: str, args: dict) -> bool:
    """Whether *cmd* is the update a sync ends on: direct, a weight stream, or
    a last bucket. A weight stream is a whole sync in one command, so it
    carries no ``is_last``."""
    return cmd == "update_weights" or (
        cmd in WEIGHT_UPDATE_UTILITY_CMDS and bool(args.get("is_last", True))
    )


# For a direct weight update whose sender gives no deadline of its own;
# broadcast_utility_command_sync always does.
_DIRECT_UPDATE_TIMEOUT_S = 300.0
# How long a KV change waits for transfers in flight, and a pause for the
# pipeline to empty, before refusing: long enough for a slow offload save to
# report, and short enough that a stuck one is refused while a weight sync's
# longer deadline still has time left.
_KV_QUIESCE_TIMEOUT_S = 30.0
_FAILED_SYNC_CLEANUP_TIMEOUT_S = 1.0
_CAPABILITY_TIMEOUT_S = 30.0
# How long the engine waits for its runners to finish a weight stream. They
# bound each of its broadcasts by their group's collective timeout: one that
# runs past it, as when the trainer is gone, fails the stream on every rank
# and leaves the engine fenced. A rank that dies is noticed at once. This only
# keeps the deadline finite.
WEIGHT_STREAM_TIMEOUT_S = 24 * 3600.0


def _remaining_timeout(args: dict, default: float) -> float:
    """Command budget, preferring the caller's absolute wall-clock deadline."""
    if args.get("deadline") is not None:
        deadline = checked_timeout(args["deadline"])
        return max(0.0, deadline - time.time())
    return checked_timeout(args.get("timeout", default))


def ask_what_runners_cannot_take(runner_mgr, label: str) -> dict[str, str]:
    """The weight syncs *runner_mgr*'s runners cannot take, by feature, with
    why. Raises if a runner cannot answer: no sync could drive that one."""
    payload = RpcPayload(request_id=f"get_worker_capabilities-{uuid.uuid4().hex}")
    replies = runner_mgr.utility_rpc(
        "get_worker_capabilities", payload, timeout=_CAPABILITY_TIMEOUT_S
    )
    failed = [reply for reply in replies if not reply.ok]
    if failed:
        raise RuntimeError(
            f"{label}: the runners could not say which weight syncs they take: "
            + "; ".join(f"TP rank {r.tp_rank}: {r.error}" for r in failed)
        )
    unavailable: dict[str, str] = {}
    for reply in replies:
        unavailable.update(reply.value.get("unavailable", {}))
    return unavailable


def _wrote_nothing(reply) -> bool:
    """Whether *reply*, a weight update's, says no rank wrote any of it."""
    return isinstance(reply, dict) and reply.get("refused_before_writing") is True


def _weights_discarded(reply) -> bool:
    """Whether a release of the weights may have discarded them: unless the
    reply says they were kept resident. It carries rank 0's answer, which is
    every rank's: the ranks keep or discard by the same config, and a rank
    that failed makes the reply an error."""
    result = reply.get("result") if isinstance(reply, dict) else None
    return not (isinstance(result, dict) and result.get("weights_discarded") is False)


class _ReplyQueue:
    """The EngineCore output queue, as the utility handlers see it.

    Stamps every ``UTILITY_RESPONSE`` with the request id of the command it
    answers, so CoreManager matches replies to callers by id rather than by
    position, where a late or unasked-for reply became the next caller's.
    """

    def __init__(self, output_queue):
        self._queue = output_queue
        self.request_id = None

    def put_nowait(self, item) -> None:
        if self.request_id is not None and item[0] == "UTILITY_RESPONSE":
            item = ("UTILITY_RESPONSE", {**item[1], "request_id": self.request_id})
        self._queue.put_nowait(item)


class EngineUtilityHandler:
    """Centralised handler for all utility commands dispatched by EngineCore.

    Covers weight management, memory lifecycle, profiling, MTP statistics,
    and TorchSpec hidden-state extraction.  Every command is registered in
    ``_UTILITY_HANDLERS`` and executed in the main busy-loop thread so that
    ``runner_mgr.call_func`` calls are serialized (`_together_on_every_rank`
    makes its one call from a thread of its own, while the loop thread only
    holds rounds).

    Parameters
    ----------
    runner_mgr : AsyncIOProcManager
        The model-runner process manager used to execute ``call_func``.
    output_queue : queue.Queue
        The EngineCore output queue for pushing ``UTILITY_RESPONSE`` messages
        back to ``CoreManager``.
    label : str, optional
        Label used in log messages (default ``"Engine Core"``).
    scheduler : Scheduler, optional
        The scheduler instance, needed by MTP statistics handlers.
    """

    # Utility command name  ->  handler method name
    _UTILITY_HANDLERS: ClassVar[dict[str, str]] = {
        "update_weights": "_handle_update_weights",
        "update_weights_shm": "_handle_update_weights_shm",
        "update_weights_ipc": "_handle_update_weights_ipc",
        RECEIVE_WEIGHTS_RDMA_CMD: "_handle_receive_weights_rdma",
        DISCARD_WEIGHT_SYNC_CMD: "_handle_discard_failed_weight_sync",
        FINISH_WEIGHT_SYNC_CMD: "_handle_finish_weight_sync",
        "get_weight_sync_status": "_handle_get_weight_sync_status",
        "release_memory": "_handle_release_memory",
        "resume_memory": "_handle_resume_memory",
        "clear_kv_cache": "_handle_clear_kv_cache",
        RECAPTURE_CMD: "_handle_recapture",
        "configure_hidden_states": "_handle_configure_hidden_states",
        "start_profile": "_handle_start_profile",
        "stop_profile": "_handle_stop_profile",
        "set_offload_lookups": "_handle_set_offload_lookups",
        "get_mtp_stats": "_handle_get_mtp_stats",
        "get_mtp_statistics": "_handle_get_mtp_statistics",
        "get_cache_statistics": "_handle_get_cache_statistics",
        "abort_request": "_handle_abort_request",
        "release_constraints": "_handle_release_constraints",
        COLLECTIVE_RPC_CMD: "_handle_collective_rpc",
        PAUSE_GENERATION_CMD: "_handle_pause_generation",
        RESUME_GENERATION_CMD: "_handle_resume_generation",
        WEIGHTS_STOPPED_CMD: "_handle_weights_stopped",
        WEIGHTS_IN_USE_CMD: "_handle_weights_in_use",
        WEIGHTS_NODE_CMD: "_handle_weights_node",
    }

    def __init__(
        self,
        runner_mgr,
        output_queue,
        label: str = "Engine Core",
        scheduler=None,
        unavailable: dict[str, str] | None = None,
    ):
        self.runner_mgr = runner_mgr
        self.output_queue = _ReplyQueue(output_queue)
        self.label = label
        self.scheduler = scheduler
        # Set by process_queue to the engine whose queue it drains.
        self.engine = None
        # What a recapture left this engine with, (status, why), None: its graphs are
        # as captured. "failed": it serves eagerly, the next recapture tries again.
        # "blocked": it serves eagerly and no capture can succeed in this process.
        # "wedged": a capture never ended on a rank or a peer and its collectives are
        # broken. The last two need a restart. Pushed with the metrics: /health, the
        # gauges and `LLMEngine.recapture` read it there (the runner's `graphs_failed`
        # is what makes the forward eager).
        self.graphs_fault: tuple[str, str] | None = None
        self._weight_sync_in_progress = False
        # Why the current sync can no longer complete. Its later updates and
        # its FINISH are refused while this is set.
        self._weight_sync_failure: str | None = None
        # The sync the last weight update belonged to; a new id starts a new one.
        self._sync_id: str | None = None
        # Request id of the complete update this engine applied, the only one
        # a FINISH may commit.
        self._awaiting_finish: str | None = None
        # What the runners cannot take, by feature, with why, as they said at
        # startup (ask_what_runners_cannot_take); empty if they were not
        # asked, and then they refuse before writing themselves.
        self._unavailable = dict(unavailable or {})
        # Whether the engine was fenced when the current sync began, and
        # whether any update of it may have written; a sync that fails having
        # written nothing leaves the fence as it was.
        self._fenced_before_sync = False
        self._sync_wrote = False
        # The (group, version) of the weight stream awaiting FINISH, and the
        # last version of each group FINISH committed, which the runners count
        # as used up; see RDMAWeightReceiverMixin.receive_weights_rdma.
        self._awaiting_finish_stream: tuple[str, int] | None = None
        self._committed_stream_versions: dict[str, int] = {}

    def process_queue(self, utility_queue, engine):
        """Drain *utility_queue*: a command an engine takes for its group is held
        (`hold_group_command`), every other one is dispatched (`dispatch_command`).

        ``engine._has_pending_utility`` is cleared before the drain, not after
        it: the input thread enqueues and then sets it, so a command landing
        between the last empty get and a later clear lost its flag and sat
        unseen until another arrived. For a FINISH that cost a whole sync.

        Memory residency stays on ``engine._is_rl_weights_offloaded``; weight
        synchronization safety uses ``engine._weight_sync_fenced``. The busy
        loop skips model execution while either is true.

        The fence goes up with a sync's first update and comes down at its
        FINISH. After a sync failed or was abandoned the weights are not whole
        (``engine._rl_weights_inconsistent``), and then the runners refuse to
        complete a sync that leaves any parameter as it was, so only one that
        rewrites them all takes the fence down.
        """
        if not engine._has_pending_utility:
            return
        engine._has_pending_utility = False
        # The engine whose queue this is; pause/resume and KV changes act on it.
        self.engine = engine

        while True:
            try:
                cmd, args = utility_queue.get_nowait()
            except queue.Empty:
                break
            if engine.hold_group_command(cmd, args):
                continue
            self.dispatch_command(cmd, args, engine)

    def dispatch_command(self, cmd: str, args, engine) -> None:
        """Apply all per-command guards, execute *cmd*, and update engine state.

        Used both for commands dequeued in `process_queue` and for held
        group-synchronized commands once every DP rank agrees to run them.
        """
        change = kv_change(cmd, args)
        refusal = (
            self._drain_refusal(cmd, args)
            or self._sync_refusal(cmd, args)
            or self._prepare_engine(engine, cmd, change, args)
        )
        if refusal is not None and not self._continues_weight_sync(cmd, args):
            # Nothing of it has been written: the engine stays as it was.
            self._refuse(cmd, args, refusal)
            return
        if cmd in WEIGHT_UPDATE_UTILITY_CMDS:
            starts_sync = not self._continues_weight_sync(cmd, args)
            fenced = engine._weight_sync_fenced
            # Local success is not global success: another DP engine
            # can still fail this bucket. Stay fenced until CoreManager
            # explicitly finishes a complete sync on every engine.
            self._awaiting_finish = None
            self._awaiting_finish_stream = None
            engine._weight_sync_fenced = True
            if args.get("sync_id") != self._sync_id:
                self._begin_weight_sync(args.get("sync_id"))
            if starts_sync:
                self._fenced_before_sync = fenced
                self._sync_wrote = False
            self._weight_sync_in_progress = True
        if refusal is None:
            reply = self._execute_utility_command(cmd, args)
            if change is not None and not _wrote_nothing(reply):
                self._forget_cached_prefixes()
        else:
            # Its sync wrote earlier buckets, so it fails as a sync.
            reply = self._refuse(cmd, args, refusal)
        # Track sleep/wake transitions
        if cmd == "release_memory":
            if "weights" in memory_tags(args):
                # Some ranks may already have released their weights
                # before a peer reports failure. Conservatively stop
                # serving until an all-rank resume succeeds.
                engine._is_rl_weights_offloaded = True
                if _weights_discarded(reply):
                    # Resumed, they are allocated, not written: only a
                    # sync that rewrites every parameter makes them
                    # whole, and nothing serves before it.
                    engine._rl_weights_inconsistent = True
                    engine._weight_sync_fenced = True
                if isinstance(reply, dict) and reply.get("error"):
                    logger.error(
                        f"{self.label}: partial weight release; engine "
                        f"stays idle until resume succeeds: {reply['error']}"
                    )
                else:
                    logger.info(f"{self.label}: engine entered sleep mode")
        elif cmd == "resume_memory":
            if "weights" in memory_tags(args) and not (
                isinstance(reply, dict) and reply.get("error")
            ):
                engine._is_rl_weights_offloaded = False
                if engine._weight_sync_fenced:
                    logger.warning(
                        f"{self.label}: weights resumed, but serving "
                        f"stays fenced until a complete sync succeeds"
                    )
                else:
                    logger.info(f"{self.label}: engine exited sleep mode")
        elif cmd in WEIGHT_UPDATE_UTILITY_CMDS:
            failed = isinstance(reply, dict) and bool(reply.get("error"))
            self._sync_wrote = self._sync_wrote or not _wrote_nothing(reply)
            if failed:
                self._weight_sync_in_progress = False
                self._weight_sync_failure = self._weight_sync_failure or str(
                    reply["error"]
                )
            if failed and not self._sync_wrote:
                # Every rank refused before writing: the engine holds
                # what it held, so DISCARD leaves it so too.
                engine._weight_sync_fenced = self._fenced_before_sync
                logger.error(
                    f"{self.label}: weight sync refused before it wrote, "
                    f"so the weights and the prefix cache are as they "
                    f"were; what it preempted recomputes on them: "
                    f"{reply['error']}"
                )
            elif failed:
                engine._rl_weights_inconsistent = True
                logger.error(
                    f"{self.label}: weight update failed; serving stays "
                    f"fenced until a complete sync succeeds: {reply['error']}"
                )
            elif completes_weight_sync(cmd, args):
                self._awaiting_finish = args.get("request_id")
                if cmd == RECEIVE_WEIGHTS_RDMA_CMD:
                    self._awaiting_finish_stream = (
                        args.get("group_name"),
                        int(args.get("version")),
                    )
        elif cmd == DISCARD_WEIGHT_SYNC_CMD and not engine._weight_sync_fenced:
            # No update of it ran here (the fence goes up with the
            # first), so this engine still holds the committed weights.
            logger.info(
                f"{self.label}: discarded weight sync wrote nothing "
                f"here; serving is unchanged"
            )
        elif cmd == DISCARD_WEIGHT_SYNC_CMD:
            self._weight_sync_in_progress = False
            self._awaiting_finish = None
            self._awaiting_finish_stream = None
            self._weight_sync_failure = self._weight_sync_failure or str(
                args.get("error") or args.get("failed_cmd") or "aborted"
            )
            engine._rl_weights_inconsistent = True
            engine._weight_sync_fenced = True
            logger.error(
                f"{self.label}: global weight sync aborted; serving stays "
                f"fenced until a complete sync succeeds"
            )
        elif cmd == FINISH_WEIGHT_SYNC_CMD:
            if isinstance(reply, dict) and reply.get("error"):
                logger.error(
                    f"{self.label}: weight sync not committed; serving "
                    f"stays fenced: {reply['error']}"
                )
            else:
                self._weight_sync_in_progress = False
                self._weight_sync_failure = None
                self._awaiting_finish = None
                if self._awaiting_finish_stream is not None:
                    group, version = self._awaiting_finish_stream
                    self._committed_stream_versions[group] = version
                    self._awaiting_finish_stream = None
                engine._rl_weights_inconsistent = False
                engine._weight_sync_fenced = False
                engine._is_rl_weights_offloaded = False
                logger.info(
                    f"{self.label}: globally complete weight sync "
                    f"committed; engine exited sleep mode"
                )

    def _continues_weight_sync(self, cmd: str, args) -> bool:
        """Whether *cmd* is a later bucket of the sync in progress."""
        return (
            cmd in WEIGHT_UPDATE_UTILITY_CMDS
            and self._weight_sync_in_progress
            and args.get("sync_id") == self._sync_id
        )

    def _drain_refusal(self, cmd: str, args: object) -> str | None:
        """Refuse conflicting control commands while a drain holds admission closed.

        Checked once at dispatch so sync and async senders share one gate.
        """
        if (
            self.scheduler is not None
            and self.scheduler.admission_closed
            and cmd in DRAIN_EXCLUSIVE_UTILITY_CMDS
            and not (
                cmd == PAUSE_GENERATION_CMD
                and isinstance(args, dict)
                and args.get("mode") == "drain"
            )
        ):
            return f"cannot run {cmd!r}: a drain is active"
        return None

    def _sync_refusal(self, cmd: str, args) -> str | None:
        """Why the runners cannot take the sync *cmd* would start, if they
        cannot.

        Decided before its first update, so a refusal writes nothing and
        fences nothing.
        """
        if cmd not in WEIGHT_UPDATE_UTILITY_CMDS or self._continues_weight_sync(
            cmd, args
        ):
            return None
        if cmd == RECEIVE_WEIGHTS_RDMA_CMD:
            return self._unavailable.get(RDMA_WEIGHT_RECEIVE_FEATURE)
        return self._unavailable.get(WEIGHT_RELOAD_FEATURE)

    def _prepare_engine(self, engine, cmd: str, change: str | None, args) -> str | None:
        """Ready *engine* for *cmd*; return why it cannot be, or None.

        A weight sync's first update waits for what is in flight. A KV change
        preempts what is running, so nothing decodes on a zeroed or recomputed
        pool. A refused command preempts nothing and runs nothing.
        """
        starts_sync = cmd in WEIGHT_UPDATE_UTILITY_CMDS and not (
            self._continues_weight_sync(cmd, args)
        )
        if change is None and not starts_sync:
            return None
        args = args if isinstance(args, dict) else {}
        deadline = time.monotonic() + min(
            _KV_QUIESCE_TIMEOUT_S, _remaining_timeout(args, _KV_QUIESCE_TIMEOUT_S)
        )
        try:
            if starts_sync:
                engine.prepare_weight_sync(deadline)
            if change is not None:
                engine.prepare_kv_change(weights=change == "weights", deadline=deadline)
        except RuntimeError as exc:
            return str(exc)
        return None

    def _refuse(self, cmd: str, args, reason: str) -> dict:
        """Answer *cmd* with *reason*, writing nothing of it.

        A weight stream is still taken in and discarded, so this lasts as
        long as the stream does; see ``_drain_refused_stream``.
        """
        if cmd == RECEIVE_WEIGHTS_RDMA_CMD:
            self._drain_refused_stream(args, reason)
        reply = {
            "cmd": cmd,
            "error": f"refused: {reason}",
            "refused_before_writing": True,
        }
        logger.error(f"{self.label}: {cmd} refused: {reason}")
        self.output_queue.request_id = (
            args.get("request_id") if isinstance(args, dict) else None
        )
        try:
            self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        finally:
            self.output_queue.request_id = None
        return reply

    def _drain_refused_stream(self, args, reason: str) -> None:
        """Take in and discard the weight stream *args* names: its trainer is
        already broadcasting it, and would wait in its first broadcast until
        its group timed out. The runners settle their pending version on every
        stream, so this one carries the committed version too."""
        group_name = args.get("group_name")
        payload = RpcPayload(
            request_id=f"{RECEIVE_WEIGHTS_RDMA_CMD}-refused-{uuid.uuid4().hex}",
            args=(group_name, args.get("version")),
            kwargs={
                "refusal": reason,
                "committed_version": self._committed_stream_versions.get(group_name),
            },
        )
        try:
            self.runner_mgr.utility_rpc(
                RECEIVE_WEIGHTS_RDMA_CMD, payload, timeout=WEIGHT_STREAM_TIMEOUT_S
            )
        except Exception:  # the refusal is what is answered
            logger.exception(
                f"{self.label}: a refused {RECEIVE_WEIGHTS_RDMA_CMD} was not drained"
            )

    def _forget_cached_prefixes(self) -> None:
        """Drop the prefix-cache index; live sequences keep their blocks.

        A prefill-only engine has no block manager; the decode engine owns it.
        """
        if self.scheduler is not None and self.scheduler.block_manager is not None:
            self.scheduler.block_manager.clear_cache()

    def _execute_utility_command(self, cmd: str, args: dict) -> dict | None:
        """Run *cmd*'s handler and return what it returned: the weight
        updates hand back the reply they sent."""
        import time as _time

        log = logger.info
        log(f"{self.label}: executing utility command: {cmd}")
        t0 = _time.monotonic()

        reply = None
        handler_name = self._UTILITY_HANDLERS.get(cmd)
        self.output_queue.request_id = (
            args.get("request_id") if isinstance(args, dict) else None
        )
        try:
            if handler_name:
                handler = getattr(self, handler_name)
                try:
                    reply = handler(args)
                except Exception as exc:
                    # Still fatal to the engine, as before; but a synchronous
                    # caller now hears why instead of waiting out its timeout.
                    if cmd not in FIRE_AND_FORGET_UTILITY_CMDS:
                        self.output_queue.put_nowait(
                            ("UTILITY_RESPONSE", self._error_reply(cmd, exc))
                        )
                    raise
            else:
                # Answer, do not just log: a synchronous caller would otherwise
                # wait out its timeout and learn only that, not the misspelling.
                logger.warning(f"{self.label}: Unknown utility command: {cmd}")
                self.output_queue.put_nowait(
                    (
                        "UTILITY_RESPONSE",
                        {"cmd": cmd, "error": f"unknown utility command {cmd!r}"},
                    )
                )
        finally:
            self.output_queue.request_id = None

        elapsed = _time.monotonic() - t0
        log(f"{self.label}: utility command '{cmd}' finished in {elapsed:.2f}s")
        return reply

    @staticmethod
    def _error_reply(cmd: str, exc: Exception) -> dict:
        return {"cmd": cmd, "error": f"{type(exc).__name__}: {exc}"}

    def _handle_collective_rpc(self, args: dict):
        """Invoke an arbitrary ModelRunner method on every TP rank.

        Runs in the EngineCore busy loop, so this DP rank stops scheduling for
        the call's duration. That is wanted for a weight swap, but it does mean
        a caller passing a long timeout is deliberately stalling generation.
        """
        method = args.get("method")
        request_id = args.get("request_id")
        # Checked here, before the broadcast: every TP worker resolves the name
        # with getattr, which raises TypeError on anything but a string, and the
        # manager's output thread routes replies with the id as a dict key.
        if (
            not isinstance(method, str)
            or not method
            or not isinstance(request_id, str)
            or not request_id
        ):
            self.output_queue.put_nowait(
                (
                    "UTILITY_RESPONSE",
                    {
                        "cmd": COLLECTIVE_RPC_CMD,
                        "request_id": request_id,
                        "error": "collective_rpc needs a method name and a request "
                        "id, both non-empty strings",
                    },
                )
            )
            return

        try:
            payload = RpcPayload(
                request_id=request_id,
                args=tuple(args.get("args", ())),
                kwargs=dict(args.get("kwargs") or {}),
                barrier=bool(args.get("barrier", False)),
            )
            if (
                method in (INIT_RDMA_WEIGHT_GROUP_CMD, DESTROY_RDMA_WEIGHT_GROUP_CMD)
                and "group_name" not in payload.kwargs
            ):
                # The engine reads the name to keep its record of the group.
                raise TypeError(f"{method} takes group_name as a keyword")
            replies = self.runner_mgr.collective_rpc(
                method, payload, timeout=_remaining_timeout(args, 300.0)
            )
        except Exception as exc:  # noqa: BLE001 - reported, never raised at the loop
            # Raising here would kill the EngineCore busy loop and take the
            # engine down with it; the caller gets the reason instead.
            self.output_queue.put_nowait(
                (
                    "UTILITY_RESPONSE",
                    {
                        "cmd": COLLECTIVE_RPC_CMD,
                        "request_id": request_id,
                        "method": method,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
            )
            return

        failures = [r for r in replies if not r.ok]
        # A group the runners join anew counts its versions from nothing, so
        # what the engine recorded for the old one commits nothing there. A
        # retried join keeps the group, and leaving one drops it whatever its
        # teardown raised.
        if method == DESTROY_RDMA_WEIGHT_GROUP_CMD or (
            method == INIT_RDMA_WEIGHT_GROUP_CMD
            and any(r.ok and r.value is True for r in replies)
        ):
            self._committed_stream_versions.pop(payload.kwargs["group_name"], None)
        logger.info(
            f"{self.label}: collective_rpc {method} ranks={len(replies)} "
            f"failed={len(failures)}"
        )
        self.output_queue.put_nowait(
            (
                "UTILITY_RESPONSE",
                {
                    "cmd": COLLECTIVE_RPC_CMD,
                    "request_id": request_id,
                    "method": method,
                    # Includes PCP: this is the number of worker processes
                    # behind this EngineCore, not logical tensor parallelism.
                    "worker_world_size": self.runner_mgr.proc_num,
                    # Kept for wire compatibility; prefer worker_world_size.
                    "tp_world_size": self.runner_mgr.proc_num,
                    "results": [
                        {
                            "tp_rank": r.tp_rank,
                            "value": r.value,
                            "error": r.error,
                        }
                        for r in replies
                    ],
                },
            )
        )

    def _begin_weight_sync(self, sync_id: str | None) -> None:
        """Start *sync_id* from a clean slate.

        Its id is all that marks a sync's first update. Without one, the rest
        of a failed sync's buckets passed for a new sync and committed.
        """
        abandoned = self._weight_sync_in_progress
        self._sync_id = sync_id
        self._weight_sync_failure = None
        if abandoned:
            # The previous sync stopped between buckets and was never aborted:
            # its packed shards and IPC mapping must not carry into this one,
            # and, if it wrote, the weights hold some of its writes and not
            # others. (A sync that failed is no longer in progress.)
            if self._sync_wrote:
                self.engine._rl_weights_inconsistent = True
            reply = self._discard_failed_update_on_every_rank(
                "abandoned weight sync", _FAILED_SYNC_CLEANUP_TIMEOUT_S
            )
            if reply.get("error"):
                self._weight_sync_failure = (
                    f"the abandoned sync's scratch was not cleared: {reply['error']}"
                )

    def _update_on_every_rank(
        self,
        cmd: str,
        method: str,
        args: dict,
        *call_args,
        barrier: bool = False,
        timeout: float | None = None,
        call_kwargs: dict | None = None,
    ) -> dict:
        """Run a direct weight update on every TP rank; the reply for all,
        marked ``refused_before_writing`` if no rank wrote any of it.

        ``call_func`` returns rank 0's result alone, so a rank that rejected a
        tensor still reported success and the caller went on with a partly
        updated model -- if that rank's raise had not ended its worker. Through
        the generic path every rank answers on its own channel, a failure is
        caught where it happens, and success means every rank succeeded.

        Every rank is sent the same tensors, so every rank should update the
        same number of parameters: one that updated fewer skipped what its
        peers wrote, and the shards no longer belong to one model.

        *barrier* holds each rank at the worker barrier until every rank has
        finished, so none moves on while another still reads the caller's
        shared buffer.
        """
        if self._weight_sync_failure is not None:
            error = (
                f"weight sync {self._sync_id!r} already failed, so this update "
                f"cannot complete it: {self._weight_sync_failure}"
            )
            if cmd == RECEIVE_WEIGHTS_RDMA_CMD:
                self._drain_refused_stream(args, error)
            return {"cmd": cmd, "error": error, "refused_before_writing": True}
        payload = RpcPayload(
            request_id=f"{cmd}-{uuid.uuid4().hex}",
            args=call_args,
            # The runners refuse to complete a partial sync where the weights
            # are not whole; see process_queue.
            kwargs={
                "require_full": self.engine._rl_weights_inconsistent,
                **(call_kwargs or {}),
            },
            barrier=barrier,
        )
        if timeout is None:
            timeout = _remaining_timeout(args, _DIRECT_UPDATE_TIMEOUT_S)
        try:
            replies = self.runner_mgr.utility_rpc(method, payload, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - answered, never raised at the loop
            self._discard_failed_update_on_every_rank(cmd, timeout)
            return self._error_reply(cmd, exc)
        failed = [r for r in replies if not r.ok]
        if failed:
            error = "; ".join(f"TP rank {r.tp_rank}: {r.error}" for r in failed)
        elif any(r.value != replies[0].value for r in replies[1:]):
            error = "TP ranks updated different numbers of parameters: " + ", ".join(
                f"rank {r.tp_rank} updated {r.value}" for r in replies
            )
        else:
            result = replies[0].value
            logger.info(
                f"{self.label}: {cmd} completed on every TP rank, updated={result}"
            )
            return {"cmd": cmd, "result": result}
        self._discard_failed_update_on_every_rank(cmd, timeout)
        logger.error(f"{self.label}: {cmd} failed: {error}")
        reply = {"cmd": cmd, "error": error}
        if all(not r.ok and r.refused_before_writing for r in replies):
            reply["refused_before_writing"] = True
        return reply

    def _discard_failed_update_on_every_rank(self, cmd: str, timeout: float) -> dict:
        """Keep no rank's scratch after this engine's update failed."""
        timeout = min(
            _FAILED_SYNC_CLEANUP_TIMEOUT_S,
            max(0.0, checked_timeout(timeout)),
        )
        payload = RpcPayload(request_id=f"{cmd}-discard-{uuid.uuid4().hex}")
        try:
            replies = self.runner_mgr.utility_rpc(
                DISCARD_WEIGHT_SYNC_CMD, payload, timeout=timeout
            )
            failed = [r for r in replies if not r.ok]
            if failed:
                error = (
                    f"{cmd} cleanup failed on {len(failed)}/{len(replies)} "
                    f"TP rank(s)"
                )
                logger.error(f"{self.label}: {error}")
                return {"cmd": DISCARD_WEIGHT_SYNC_CMD, "error": error}
        except Exception as exc:
            logger.exception(f"{self.label}: {cmd} cleanup could not be broadcast")
            return self._error_reply(DISCARD_WEIGHT_SYNC_CMD, exc)
        return {"cmd": DISCARD_WEIGHT_SYNC_CMD, "result": True}

    def _handle_discard_failed_weight_sync(self, args: dict) -> dict:
        """Clear abandoned update scratch on every TP rank of this engine."""
        reply = self._discard_failed_update_on_every_rank(
            args.get("failed_cmd", "weight update"),
            _FAILED_SYNC_CLEANUP_TIMEOUT_S,
        )
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_finish_weight_sync(self, args: dict) -> dict:
        """Commit the complete update this engine applied, once CoreManager
        has heard every DP engine apply it."""
        completed = args.get("completed_request_id")
        sync_id = args.get("sync_id")
        if sync_id is None or sync_id != self._sync_id:
            error = (
                f"weight sync {sync_id!r} is not the sync this engine is in "
                f"({self._sync_id!r})"
            )
        elif self._weight_sync_failure is not None:
            error = f"weight sync {sync_id!r} failed: {self._weight_sync_failure}"
        elif completed is None or completed != self._awaiting_finish:
            error = (
                f"no complete weight update {completed!r} succeeded on this "
                f"engine since its last sync ended"
            )
        else:
            error = None
        if error is None:
            reply = {"cmd": FINISH_WEIGHT_SYNC_CMD, "result": True}
        else:
            reply = {"cmd": FINISH_WEIGHT_SYNC_CMD, "error": error}
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_get_weight_sync_status(self, args: dict) -> dict:
        """Expose a stuck fence instead of making generation merely hang."""
        reply = {
            "cmd": "get_weight_sync_status",
            "result": {
                "fenced": self.engine._weight_sync_fenced,
                "in_progress": self._weight_sync_in_progress,
                "failure": self._weight_sync_failure,
                "whole": not self.engine._rl_weights_inconsistent,
            },
        }
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_update_weights(self, args: dict) -> dict:
        """Handle direct weight update command."""
        reply = self._update_on_every_rank(
            "update_weights",
            "update_weights",
            args,
            args.get("named_tensors", []),
            args.get("flush_cache", True),
        )
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_update_weights_shm(self, args: dict) -> dict:
        """Handle shared-memory weight update command.

        Only lightweight metadata (shm_name, bucket_meta) travels through the
        control path.  The actual tensor data resides in POSIX shared memory and
        is read directly by each ModelRunner process.

        After all ModelRunners finish, a UTILITY_RESPONSE is pushed onto the
        output_queue so that the caller (LLMEngine) can synchronise.

        After completion, a ``UTILITY_RESPONSE`` is pushed so the caller
        (LLMEngine) can synchronise.
        """
        reply = self._update_on_every_rank(
            "update_weights_shm",
            "update_weights_from_shm",
            args,
            args.get("shm_name", ""),
            args.get("bucket_meta", {}),
            args.get("is_last", True),
            barrier=True,
        )
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_update_weights_ipc(self, args: dict) -> dict:
        """Handle CUDA IPC weight update command.

        The caller (LLMEngine) sends a CUDA IPC handle pointing to a GPU
        buffer that already contains the weight data. Each ModelRunner
        sub-process uses ``rebuild_ipc_handle()`` to map the same GPU memory
        and reads weights directly — no CPU round-trip.

        When ``ipc_handles`` (per-GPU dict) is present, each ModelRunner
        opens only its own GPU's handle — always same-GPU IPC, safe on ROCm.
        """
        reply = self._update_on_every_rank(
            "update_weights_ipc",
            "update_weights_from_ipc",
            args,
            args.get("ipc_handle"),
            args.get("bucket_meta", {}),
            args.get("is_last", True),
            args.get("ipc_handles"),
            barrier=True,
        )
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_receive_weights_rdma(self, args: dict) -> dict:
        """Take one weight stream over the RDMA group the runners joined.

        Waits for the runners' own outcome, not the caller's deadline: a
        stream outlasting that is still received and decided by the runners,
        and giving up on it would report a failure for a version they then
        write.
        """
        reply = self._update_on_every_rank(
            RECEIVE_WEIGHTS_RDMA_CMD,
            RECEIVE_WEIGHTS_RDMA_CMD,
            args,
            args.get("group_name"),
            args.get("version"),
            timeout=WEIGHT_STREAM_TIMEOUT_S,
            call_kwargs={
                "committed_version": self._committed_stream_versions.get(
                    args.get("group_name")
                )
            },
        )
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _utility_on_every_rank(
        self, cmd: str, method: str, *call_args, timeout: float = 300.0
    ) -> dict:
        """Run an EngineCore-owned worker operation and hear every TP rank."""
        payload = RpcPayload(
            request_id=f"{cmd}-{uuid.uuid4().hex}",
            args=call_args,
        )
        try:
            replies = self.runner_mgr.utility_rpc(method, payload, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - returned as the utility error
            return self._error_reply(cmd, exc)
        failed = [reply for reply in replies if not reply.ok]
        if failed:
            return {
                "cmd": cmd,
                "error": "; ".join(
                    f"TP rank {reply.tp_rank}: {reply.error}" for reply in failed
                ),
            }
        return {"cmd": cmd, "result": replies[0].value}

    def _together_on_every_rank(self, cmd: str, method: str, timeout: float) -> dict:
        """`_utility_on_every_rank` for what the runners of every engine the
        command went to do together. Another engine may start it a round
        later, so this one's held rounds go on until its own are done."""
        replies: list = []
        work = threading.Thread(
            target=lambda: replies.append(
                self._utility_on_every_rank(cmd, method, timeout=timeout)
            ),
            daemon=True,
        )
        work.start()
        while work.is_alive():
            self.engine.hold_round()
        return replies[0]

    def _handle_release_memory(self, args: dict) -> dict:
        """Handle memory release command (sleep mode)."""
        tags = args.get("tags", ["weights", "kv_cache"])
        reply = self._utility_on_every_rank(
            "release_memory",
            "release_memory",
            tags,
            timeout=_remaining_timeout(args, 300.0),
        )
        logger.info(f"{self.label}: release_memory completed, tags={tags}")
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_resume_memory(self, args: dict) -> dict:
        """Handle memory resume command (wake up mode).

        Allowed while the weight sync is fenced: a released parameter gets its
        storage back only here, so refusing left a failed sync nothing to write
        its retry into. The fence, not residency, is what keeps serving off.
        """
        tags = args.get("tags", ["weights", "kv_cache"])
        reply = self._utility_on_every_rank(
            "resume_memory",
            "resume_memory",
            tags,
            timeout=_remaining_timeout(args, 300.0),
        )
        logger.info(f"{self.label}: resume_memory completed, tags={tags}")
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_recapture(self, args: dict) -> dict:
        """Record this engine's CUDA graphs again, in place, over the KV pool it holds.

        `LLMEngine.recapture` sends it once the requests are drained, and under DP to
        every engine in the same round of their busy loops (``dp_sync``): the model's
        collectives run inside the capture. The pool is not released or moved; the capture
        may zero it, so the prefix index is dropped.

        Every rank runs `ModelRunner.recapture_graphs`: the ranks of all engines agree
        (`group_agree` on the world's CPU group) whether the capture may start, at each step
        that runs collectives, and whether every rank succeeded, so a rank that fails does
        not strand its peers. This engine waits for its ranks under a watchdog
        (``capture_timeout``): a rank that does not answer is stuck, most likely in a
        collective whose peer failed, or in a vote that peer never reached.

        ``status``: ``"ok"``; ``"failed"``, the graphs are gone on every rank of every
        engine, which serve eagerly (``graphs_fault``), and the next recapture tries again;
        ``"wedged"``, a rank or a peer never answered: the collectives are broken and only
        a restart recovers it (``restart_required``). A rank that cannot capture, or an
        engine that needs a restart already, refuses before anything is dropped.
        """
        # The command's own budget, as for every other command: its sender waits a
        # little longer (`engine_budget`), so the answer below reaches it.
        capture_timeout = _remaining_timeout(args, DEFAULT_CAPTURE_TIMEOUT_S)
        if args.get("dp_sync"):
            # Every DP engine already committed to run this round in `_sync_dp_state`:
            # a 0 ms clock skew on one engine must not make `utility_rpc` skip
            # dispatching to its ranks while a peer engine dispatches and wedges.
            capture_timeout = max(capture_timeout, 1.0)
        if args.get("finalize"):
            reply = self._utility_on_every_rank(
                RECAPTURE_CMD,
                "finish_recapture",
                args["finalize"],
                timeout=capture_timeout,
            )
            self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
            return reply
        # What keeps this engine from capturing is told to its ranks, not answered here:
        # every rank of every engine takes part in the vote that refuses, or its peers wait.
        blocked = None
        if self.graphs_fault is not None and self.graphs_fault[0] != "failed":
            blocked = f"restart required: {self.graphs_fault[1]}"
        else:
            try:
                # The capture may rewrite the pool: nothing may be left that reads it.
                if args.get("pd") and not pd_idle(self.engine):
                    raise RuntimeError("PD handoff arrived after drain")
                self.scheduler.release_held_kv()
            except Exception as exc:  # noqa: BLE001 - told to the ranks, which refuse
                # Whatever it is: answering here instead would leave the ranks of the
                # other engines waiting for this engine's in their first vote.
                blocked = str(exc) or repr(exc)
        payload = RpcPayload(
            request_id=f"{RECAPTURE_CMD}-{uuid.uuid4().hex}",
            args=(blocked, args["pd"]) if args.get("pd") else (blocked,),
        )
        try:
            replies = self.runner_mgr.utility_rpc(
                "recapture_graphs", payload, timeout=capture_timeout
            )
        except Exception as exc:  # noqa: BLE001 - reported in the result
            replies = [
                RpcResult(payload.request_id, 0, error=repr(exc), unanswered=True)
            ]
        # A rank that gave no answer is stuck, or gone: wedged, whatever it was doing. One
        # that answered with an error failed; one the call was never sent to (no time
        # left for it) changed nothing.
        values = [r.value for r in replies if r.ok]
        statuses = (
            {v["status"] for v in values}
            | {"wedged" for r in replies if r.unanswered}
            | {"refused" for r in replies if r.refused_before_writing}
            | {
                "failed"
                for r in replies
                if not (r.ok or r.unanswered or r.refused_before_writing)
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
            return self._refuse(RECAPTURE_CMD, args, error)
        # The capture ran the model over the KV pool and an attention builder may have
        # zeroed it (`reset_cache_after_capture`): what the prefix index says is cached
        # is not there any more.
        self._forget_cached_prefixes()
        if status == "ok":
            self.graphs_fault = None
        elif (
            status == "failed"
            and error is not None
            and _CA_GRAPH_BUFFER_MISMATCH in error
            and not (values and all(v["ca_recoverable"] for v in values))
        ):
            self.graphs_fault = ("blocked", error)
        else:
            self.graphs_fault = (status, error)
        logger.info(
            f"{self.label}: recapture {status}" + (f": {error}" if error else "")
        )
        reply = {
            "cmd": RECAPTURE_CMD,
            "result": {
                "status": status,
                "graphs": values[0]["graphs"] if status == "ok" else "failed",
                "capture_s": max((v["capture_s"] for v in values), default=0.0),
                "error": error,
                "restart_required": status == "wedged"
                or (self.graphs_fault or ("",))[0] == "blocked",
            },
        }
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        self.push_metrics()  # /health and /metrics say so now, not at the next interval
        return reply

    def _handle_clear_kv_cache(self, args: dict) -> dict:
        """Handle KV cache clear command."""
        reply = self._utility_on_every_rank(
            "clear_kv_cache",
            "clear_kv_cache",
            timeout=_remaining_timeout(args, 300.0),
        )
        logger.info(f"{self.label}: KV cache cleared")
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_release_constraints(self, args: dict):
        self.runner_mgr.call_func("release_constraints", args["request_ids"])

    def _handle_pause_generation(self, args: dict) -> dict:
        """Schedule nothing until ``resume_generation``.

        What is running waits. A weight update in between preempts it (see
        ``EngineCore.prepare_kv_change``), and once resumed it recomputes its
        context on the new weights, keeping the tokens and logprobs it has.

        ``mode="drain"`` (``CoreManager.drained``): the scheduler stops starting
        requests (they wait, held, until ``resume_generation``), the running ones
        finish, and the reply says whether this engine has drained. Idempotent: the
        manager asks again by sending it again.
        """
        args = args if isinstance(args, dict) else {}
        try:
            mode = args.get("mode", "keep")
            if mode == "drain":
                engine = self.engine
                if engine._is_engine_held():
                    # not an error reply: the manager learns which engines took it; nothing changed
                    reply = {
                        "cmd": PAUSE_GENERATION_CMD,
                        "refused": "cannot drain: the engine is held (paused, weights "
                        "offloaded, a weight sync)",
                    }
                elif args.get("pd") and not pd_idle(engine):
                    # The router stopped ingress. Let admitted legs finish before
                    # closing this scheduler, including a waiting remote receive.
                    reply = {"cmd": PAUSE_GENERATION_CMD, "drained": False}
                else:
                    engine.scheduler.admission_closed = True
                    reply = {
                        "cmd": PAUSE_GENERATION_CMD,
                        "drained": engine.scheduler.is_finished()
                        and not engine.has_pending_kv_work(),
                    }
                self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
                return reply
            if mode != "keep":
                raise ValueError(f"unsupported pause mode {mode!r}; 'keep' or 'drain'")
            self.engine.pause_generation(
                deadline=time.monotonic()
                + _remaining_timeout(args, _KV_QUIESCE_TIMEOUT_S)
            )
            reply = {"cmd": PAUSE_GENERATION_CMD}
            logger.info(f"{self.label}: generation paused")
        except (ValueError, RuntimeError) as exc:
            reply = self._error_reply(PAUSE_GENERATION_CMD, exc)
            logger.error(f"{self.label}: pause_generation failed: {reply['error']}")
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_resume_generation(self, args: dict) -> dict:
        """Let scheduling go on after ``pause_generation``.

        ``mode="keep"`` (the default): clears ``pause_generation(mode="keep")``
        without touching a drain's ``admission_closed``.
        ``mode="drain"`` (``CoreManager.drained``): reopens admission without
        clearing a ``keep`` pause.
        """
        args = args if isinstance(args, dict) else {}
        try:
            mode = args.get("mode", "keep")
            if mode == "drain":
                self.engine.scheduler.admission_closed = False
            elif mode == "keep":
                self.engine.resume_generation()
            else:
                raise ValueError(f"unsupported resume mode {mode!r}; 'keep' or 'drain'")
            reply = {"cmd": RESUME_GENERATION_CMD}
            logger.info(f"{self.label}: generation resumed (mode={mode})")
        except (ValueError, RuntimeError) as exc:
            reply = self._error_reply(RESUME_GENERATION_CMD, exc)
            logger.error(f"{self.label}: resume_generation failed: {reply['error']}")
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_weights_stopped(self, args: dict) -> dict:
        """Schedule nothing until ``weights_in_use``, and answer once what
        the runners sent to their devices has run: nothing reads the weights
        then. ``rewrite``: asked once, when the engine starts to serve, whether
        its runners could go on once the weights hold other values
        (`other_weights_refusal`): one whose runners could not refuses.
        ``abort``: the reason every
        request the engine has then ends with (the answer's ``aborted``: how
        many ran, how many waited); those that come after wait, or with
        ``closed`` (the weights are gone for good) end the same way. An engine
        that takes neither (`weights_stop_refusal`) refuses before it pauses,
        one with a KV connector also while it has requests an ``abort`` would
        end (not ``closed``: no weights are left to serve those).
        ``undo``: the runners undo what they did to the weights since their
        load (the answer's ``result``: what)."""
        deadline = time.monotonic() + _remaining_timeout(args, _KV_QUIESCE_TIMEOUT_S)
        ends = bool(args.get("abort")) and not args.get("closed")
        quiet = min(deadline, time.monotonic() + _KV_QUIESCE_TIMEOUT_S)
        why = (
            self.engine.weights_stop_refusal(ends, quiet)
            if args.get("rewrite") or args.get("abort")
            else None
        )
        if why:
            reply = {"cmd": WEIGHTS_STOPPED_CMD, "error": why}
            self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
            return reply
        self.engine.pause_generation(deadline=deadline)
        reply = self._utility_on_every_rank(
            WEIGHTS_STOPPED_CMD,
            "await_forwards",
            timeout=_remaining_timeout(args, 300.0),
        )
        if args.get("rewrite") and "error" not in reply:
            # The daemon refuses a load for a server that says it could not go
            # on after it. The runners' reason is rank 0's, which is every
            # rank's.
            asked = self._utility_on_every_rank(
                WEIGHTS_STOPPED_CMD,
                "other_weights_refusal",
                timeout=_remaining_timeout(args, 300.0),
            )
            why = asked.get("error") or asked["result"]
            if why:
                reply = {"cmd": WEIGHTS_STOPPED_CMD, "error": why}
        if args.get("undo") and "error" not in reply:
            reply = self._together_on_every_rank(
                WEIGHTS_STOPPED_CMD,
                "undo_weight_changes",
                _remaining_timeout(args, 300.0),
            )
        if args.get("abort") and "error" not in reply:
            try:
                reply["aborted"] = self.engine.abort_requests(
                    args["abort"], deadline, bool(args.get("closed"))
                )
            except RuntimeError as exc:
                # What a KV connector holds cannot be preempted: none ended
                # (an engine held for a restore's undo whose daemon has gone).
                reply = self._error_reply(WEIGHTS_STOPPED_CMD, exc)
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_weights_in_use(self, args: dict) -> dict:
        """Go on after ``weights_stopped``. With ``changed`` the KV and the
        cached prefixes of the weights as they were are gone by now
        (``kv_change``): what waits computes on the weights as they are, and
        the runners start again from them (`ModelRunner.weights_changed`);
        not resumed if a rank could not."""
        reply = {"cmd": WEIGHTS_IN_USE_CMD}
        if args.get("changed"):
            reply = self._together_on_every_rank(
                WEIGHTS_IN_USE_CMD,
                "weights_changed",
                _remaining_timeout(args, 300.0),
            )
        if "error" not in reply:
            self.engine.resume_generation()
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_weights_node(self, args: dict) -> dict:
        """A `load` of a launch across nodes, as its coordinator asks it of
        every engine: the first engine of each other node has that node's
        daemon take its part (`relay.node_load`), and answers at once, while
        it serves. The answer's ``result``: what that daemon has said so far;
        None from an engine that asks none."""
        said = node_load(
            self.engine.scheduler.config,
            args["do"],
            args.get("model"),
            bool(args.get("ok")),
        )
        reply = {"cmd": WEIGHTS_NODE_CMD, "result": said}
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_abort_request(self, args: dict):
        """Cancel queued work promptly; running forwards finish via postprocess."""
        req_id = args.get("req_id") if isinstance(args, dict) else None
        if req_id is None or self.scheduler is None:
            return
        abort = getattr(self.scheduler, "abort_request", None)
        if callable(abort):
            found = abort(req_id)
        else:
            found = False
            for seq in list(self.scheduler.running) + list(self.scheduler.waiting):
                if seq.id == req_id:
                    seq.status = SequenceStatus.ABORTED
                    found = True
        logger.info(f"{self.label}: abort_request req_id={req_id} found={found}")

    def _handle_configure_hidden_states(self, args: dict):
        """Configure hidden states extraction on all model runners (TorchSpec)."""
        aux_layer_ids = args.get("aux_layer_ids", [])
        mooncake_config = args.get("mooncake_config", {})
        result = self.runner_mgr.call_func(
            "configure_hidden_states", aux_layer_ids, mooncake_config, wait_out=True
        )
        logger.info(
            f"{self.label}: configure_hidden_states completed, "
            f"aux_layers={aux_layer_ids}"
        )
        self.output_queue.put_nowait(
            ("UTILITY_RESPONSE", {"cmd": "configure_hidden_states", "result": result})
        )

    # ------------------------------------------------------------------
    # Profiler
    # ------------------------------------------------------------------

    def _handle_start_profile(self, args: dict):
        result = self.runner_mgr.call_func("start_profiler", wait_out=True)
        # Flip the scheduler flag so per-iteration detailed aggregates
        # (compute_detailed_aggregates) are emitted while profiling is active.
        if self.scheduler is not None:
            self.scheduler.profile_active = True
        logger.info(f"{self.label}: profiler started")
        self.output_queue.put_nowait(
            ("UTILITY_RESPONSE", {"cmd": "start_profile", "result": result})
        )

    def _handle_stop_profile(self, args: dict):
        logger.info(f"{self.label}: stopping profiler...")
        result = self.runner_mgr.call_func("stop_profiler", wait_out=True)
        if self.scheduler is not None:
            self.scheduler.profile_active = False
        logger.info(f"{self.label}: profiler stopped, result={result}")
        self.output_queue.put_nowait(
            ("UTILITY_RESPONSE", {"cmd": "stop_profile", "result": result})
        )

    def _handle_set_offload_lookups(self, args: dict) -> dict:
        """Turn the offload tier's lookups for new requests on or off."""
        enabled = args.get("enabled") if isinstance(args, dict) else None
        if not isinstance(enabled, bool):
            # Not coerced: a missing value or "false" would switch lookups on.
            reply = {
                "cmd": "set_offload_lookups",
                "error": f"enabled must be a bool, got {enabled!r}",
            }
            self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
            return reply
        setter = getattr(
            getattr(self.scheduler, "kv_connector", None), "set_offload_lookups", None
        )
        applied = bool(setter(enabled)) if callable(setter) else False
        result = {"enabled": enabled, "applied": applied}
        logger.info(f"{self.label}: offload lookups {result}")
        reply = {"cmd": "set_offload_lookups", "result": result}
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    # ------------------------------------------------------------------
    # MTP statistics
    # ------------------------------------------------------------------

    def _handle_get_mtp_stats(self, args: dict):
        """Print MTP statistics to log (fire-and-forget)."""
        stats = None if self.scheduler is None else self.scheduler.engine_stats
        if stats is not None and stats.spec_enabled:
            stats.log_spec()
        else:
            logger.info(
                "\n[MTP Stats] No MTP statistics available "
                "(MTP not enabled or no tokens processed)\n"
            )

    def _handle_get_mtp_statistics(self, args: dict):
        """Return structured MTP statistics via UTILITY_RESPONSE."""
        stats = None if self.scheduler is None else self.scheduler.engine_stats
        if stats is None or not stats.spec_enabled:
            result = {"enabled": False}
        else:
            result = stats.spec_statistics()
            result["enabled"] = True
        self.output_queue.put_nowait(
            ("UTILITY_RESPONSE", {"cmd": "get_mtp_statistics", "result": result})
        )

    # ------------------------------------------------------------------
    # Prefix cache statistics
    # ------------------------------------------------------------------

    def _handle_get_cache_statistics(self, args: dict):
        """Return structured prefix-cache statistics via UTILITY_RESPONSE.

        Same counters the periodic `[Cache Stats]` log line reports, on demand
        instead of every hundredth request — a client measuring reuse over a
        handful of requests cannot wait for that interval, and reading it out
        of a log is not something a client can do at all.
        """
        stats = None if self.scheduler is None else self.scheduler.engine_stats
        if stats is None or not stats.cache_enabled:
            result = {"enabled": False}
        else:
            result = stats.cache_statistics()
            result["enabled"] = True
            # The cache section counts the reuse a request wanted and did not
            # get; the funnel is where it was lost.
            result |= self.scheduler.block_manager.checkpoint_funnel()
        self.output_queue.put_nowait(
            ("UTILITY_RESPONSE", {"cmd": "get_cache_statistics", "result": result})
        )

    def push_metrics(self, *, scheduler_metrics: bool = True) -> None:
        """Publish this rank's metrics snapshot on the output socket.

        Pushed on the engine's own clock rather than answered on demand. The
        pull version was a synchronous round trip with a 5s deadline fired every
        5s from the API server; whenever the engine was busy -- a long prefill,
        a GEMM autotune, a large batch -- it could not answer in time, so under
        load it failed on essentially every attempt, buried the server log in
        tracebacks, and left late replies in the response queue for the *next*
        caller to mistake for its own. Pushing removes the deadline, and with it
        the last off-loop writer on the control socket.
        """
        # Poll ready device events even after the final forward. Workers write
        # native metrics directly; this RPC has no response payload.
        if envs.ATOM_ENABLE_METRICS_DEVICE_TIMER and self.runner_mgr is not None:
            self.runner_mgr.call_func("poll_forward_metrics")
        if scheduler_metrics:
            self.output_queue.put_nowait(("METRICS", self.collect_metrics()))

    def collect_metrics(self) -> dict:
        """One rank's scheduler, KV, MTP, and cache metrics."""
        if self.scheduler is None:
            result = {"enabled": False}
        else:
            running, waiting = self.scheduler.get_request_counts()
            # None on the P/D prefill side, which owns no blocks — the decode
            # process does. Its snapshot then carries no kv_blocks_* keys at
            # all rather than a fabricated empty pool; the aggregator sums with
            # `.get(key, 0)`, so the decode rank's real figures come through
            # unchanged.
            block_manager = getattr(self.scheduler, "block_manager", None)
            kv_pool = None if block_manager is None else block_manager.kv
            kv_connector = getattr(self.scheduler, "kv_connector", None)

            engine_stats = self.scheduler.engine_stats
            if not engine_stats.spec_enabled:
                mtp = {"enabled": False}
            else:
                mtp = {"enabled": True, **engine_stats.spec_statistics()}

            if not engine_stats.cache_enabled:
                cache = {"enabled": False}
            else:
                cache = {
                    "enabled": True,
                    **engine_stats.cache_statistics(),
                    **self.scheduler.block_manager.checkpoint_funnel(),
                }

            offload = (
                kv_connector.get_statistics()
                if kv_connector is not None and hasattr(kv_connector, "get_statistics")
                else {}
            )
            result = {
                "enabled": True,
                # "prefill" / "decode" / "" — lets the aggregator recognise a
                # P/D pair, where one request is held by both ranks at once.
                "role": getattr(self.scheduler, "_METRICS_ROLE", ""),
                "requests_running": running,
                "requests_waiting": waiting,
                "requests_parked_kv_load": int(
                    getattr(self.scheduler, "_num_parked_remote_kv", 0)
                ),
                "requests_partial_prefill": int(
                    getattr(self.scheduler, "_partial_prefill_count", 0)
                ),
                "requests_finished": int(
                    getattr(self.scheduler, "total_finished_requests", 0)
                ),
                "prompt_tokens": int(getattr(self.scheduler, "total_prompt_tokens", 0)),
                "generation_tokens": int(
                    getattr(self.scheduler, "total_generation_tokens", 0)
                ),
                "preemptions": int(getattr(self.scheduler, "total_preemptions", 0)),
                "mtp": mtp,
                "cache": cache,
                "offload": offload,
                "graphs_fault": self.graphs_fault[0] if self.graphs_fault else "",
            }
            if kv_pool is not None:
                reusable = kv_pool.num_reusable_free
                # Finished or aborted requests held whole until every connector
                # releases them: a P/D decode pull, a whole-request offload
                # save, or a load still writing into their blocks. Early-release
                # offload leases are excluded.
                deferred_free = self.scheduler.deferred_free_blocks.values()
                result |= {
                    "kv_blocks_used": kv_pool.num_used,
                    "kv_blocks_free": kv_pool.num_free,
                    "kv_blocks_total": kv_pool.num_usable_blocks,
                    "kv_blocks_indexed": kv_pool.num_indexed,
                    "kv_blocks_evictable": reusable,
                    "kv_blocks_vacant": kv_pool.num_free - reusable,
                    "requests_deferred_free": len(deferred_free),
                    "kv_blocks_deferred_free": physical_block_count(
                        (seq.block_table for seq in deferred_free),
                        kv_pool.num_blocks,
                    ),
                }

            metrics = getattr(self.scheduler, "metrics", None)
            if metrics is not None:
                parked = sum(
                    seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
                    for seq in self.scheduler.waiting
                )
                # Shared-cache disaggregation has a separate prefill queue,
                # whereas connector-based PD parks requests in `waiting`.
                external = parked + len(getattr(self.scheduler, "prefill_waiting", ()))
                result["scheduler_metrics"] = {
                    "running": running,
                    "waiting": max(0, waiting - external),
                    "waiting_kv": external,
                }
                admission = self.scheduler.pd_admission
                if admission is not None:
                    result["scheduler_metrics"]["pd_admission"] = {
                        "pending": admission.pending_states,
                        "pending_kv_bytes": admission.pending_bytes,
                        "deferred": dict(admission.deferred),
                    }

        return result
