# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import logging
import queue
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
    checked_timeout,
)
from atom.model_engine.sequence import BlockTable, SequenceStatus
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
# What `CoreManager.pause_generation(mode="wait")` polls: has the engine nothing left to wait for.
PAUSE_DRAINED_CMD = "pause_drained"
# Record the CUDA graphs again, in place, in one command.
RECAPTURE_CMD = "recapture"
# How long a rank may take to capture before the engine calls it stuck (a collective
# whose peer failed never ends); the request's ``capture_timeout`` overrides it.
DEFAULT_CAPTURE_TIMEOUT_S = 120.0
_PREFLIGHT_TIMEOUT_S = 30.0
# What a peer engine may take beyond the capture's watchdog before it votes.
_VOTE_MARGIN_S = 30.0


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
    # A resume reallocates the pool too, so the block tables running sequences
    # hold no longer point at their KV.
    if cmd in ("release_memory", "resume_memory") and "kv_cache" in memory_tags(args):
        return "kv"
    # A recapture runs the model again over the pool, and the attention builders may
    # zero it (`reset_cache_after_capture`): the prefix index is dropped too.
    if cmd == RECAPTURE_CMD:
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
    ``runner_mgr.call_func`` calls are serialized.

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
        PAUSE_DRAINED_CMD: "_handle_pause_drained",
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
        # Why this engine's runners serve without their graphs (None: they have them,
        # or were started eager): what they said after the last resume or recapture.
        self.graphs_failed: str | None = None
        # Why this engine is wedged (None: it is not): a capture that never ended on a
        # rank or a peer, so its collectives are broken and only a restart recovers it.
        self.wedged: str | None = None
        # Why a recapture can no longer succeed in this process although the engine serves
        # (eagerly): a runner's custom all-reduce graph buffers are unequal and nothing
        # clears them (`ModelRunner.recapture_graphs`). Further recaptures are refused.
        self.capture_blocked: str | None = None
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
        """Drain *utility_queue* and execute each command.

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
                if (
                    isinstance(args, dict)
                    and args.get("dp_sync")
                    and engine.defer_to_dp_round(cmd, args)
                ):
                    continue  # run later, by every DP engine in the same round
                change = kv_change(cmd, args)
                refusal = self._sync_refusal(cmd, args) or self._prepare_engine(
                    engine, cmd, change, args
                )
                if refusal is not None and not self._continues_weight_sync(cmd, args):
                    # Nothing of it has been written: the engine stays as it was.
                    self._refuse(cmd, args, refusal)
                    continue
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
            except queue.Empty:
                break

    def _continues_weight_sync(self, cmd: str, args) -> bool:
        """Whether *cmd* is a later bucket of the sync in progress."""
        return (
            cmd in WEIGHT_UPDATE_UTILITY_CMDS
            and self._weight_sync_in_progress
            and args.get("sync_id") == self._sync_id
        )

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

    def run_deferred(self, engine, cmd: str, args: dict) -> None:
        """Run a command `EngineCore.defer_to_dp_round` held back, in the round the
        DP group agreed on: through the same path as any command (its refusals,
        what it does to the engine's state), not deferred again."""
        pending = engine._has_pending_utility
        engine._has_pending_utility = True
        once = queue.Queue()
        once.put_nowait((cmd, {**args, "dp_sync": False}))
        self.process_queue(once, engine)
        # process_queue cleared the flag for its own queue: a command the input
        # thread queued meanwhile set it again, one queued before still waits.
        engine._has_pending_utility = pending or engine._has_pending_utility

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
        if "kv_cache" in tags and "error" not in reply:
            self.ask_graph_status()  # the resume records the graphs again
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def ask_graph_status(self) -> None:
        """Learn from the runners whether they serve with their graphs, for the metrics
        and the replies that say so. A runner that cannot be asked counts as degraded.
        """
        payload = RpcPayload(request_id=f"graph_status-{uuid.uuid4().hex}")
        try:
            replies = self.runner_mgr.utility_rpc("graph_status", payload, timeout=30.0)
            reasons = [
                (
                    str(reply.value)
                    if reply.ok
                    else f"TP rank {reply.tp_rank}: {reply.error}"
                )
                for reply in replies
                if not reply.ok or reply.value
            ]
        except Exception as exc:  # noqa: BLE001 - recorded as the reason
            reasons = [repr(exc)]
        self.graphs_failed = "; ".join(reasons) or None

    def _handle_recapture(self, args: dict) -> dict:
        """Record this engine's CUDA graphs again, in place, over the KV pool it holds.

        ``CoreManager`` sends it once the requests are drained, and under DP to every
        engine in the same round of their busy loops (``dp_sync``): the model's
        collectives run inside the capture. The pool is not released or moved; what
        runs after the capture may zero it, so the command is a KV change (running
        requests are preempted, the prefix index is dropped).

        A rank that fails in the middle of a capture leaves its peers waiting in a
        collective that nothing can release, so the command is built to fail *before*
        any collective and to notice quickly when it did not:

        1. **Preflight.** Every rank checks locally that it can capture
           (`ModelRunner.recapture_preflight`: the device answers, the buffers and the
           attention builder are there, the graph pool fits in what is free once the
           old one is returned), nothing yet dropped. The ranks' answers are joined
           here and the engines vote on a CPU group (`EngineCore.vote_across_dp`); if
           any is not ready, nobody drops or captures anything: ``status``
           ``"refused"``, the graphs untouched.
        2. **Capture under a watchdog** (``capture_timeout``, apart from the drain's).
           A rank that does not answer in time is stuck, most likely in a collective
           whose peer failed; the engine is ``wedged`` (`self.wedged`).
        3. **Verdict.** The engines vote again (2 ok, 1 failed, 0 wedged: MIN over the
           group). Any failed: every runner whose capture worked drops its graphs too
           and the whole group serves eagerly together (``graphs_failed``), the state a
           later recapture or wake retries from. Any wedged: every engine is wedged
           (the group's collectives are broken everywhere): nothing can be recovered in
           process (aborting the stuck ranks would break the distributed state), the
           process has to be restarted, and this engine refuses further recaptures and
           reports it in its metrics.

        The reply says how it went and is never raised as an error once a runner was
        asked: ``status`` ``"ok"``; ``"degraded"`` (graphs not back, this engine's or a
        peer's: serving eagerly); ``"failed"`` (a runner raised); ``"wedged"`` (restart
        required); ``"refused"`` (preflight, nothing changed). An engine that cannot
        (PP, P/D) refuses before anything is dropped.
        """
        engine = self.engine
        if self.wedged is not None:
            return self._refuse(
                RECAPTURE_CMD,
                args,
                f"this engine is wedged, restart required: {self.wedged}",
            )
        if self.capture_blocked is not None:
            return self._refuse(
                RECAPTURE_CMD,
                args,
                "recapture cannot succeed until the process is restarted: "
                f"{self.capture_blocked}",
            )
        if (refusal := engine._recapture_refusal()) is not None:
            return self._refuse(RECAPTURE_CMD, args, refusal)
        capture_timeout = checked_timeout(
            args.get("capture_timeout", DEFAULT_CAPTURE_TIMEOUT_S)
        )
        # What a peer may take to answer: the capture's watchdog and a margin.
        vote_timeout = capture_timeout + _VOTE_MARGIN_S
        started = time.monotonic()

        # 1. Preflight: nothing dropped, no collective yet.
        ready_reason = self._preflight()
        ready = engine.vote_across_dp(
            int(ready_reason is None), _PREFLIGHT_TIMEOUT_S * 2
        )
        if ready < 1:
            reason = ready_reason or "a peer engine is not ready to capture"
            logger.error(f"{self.label}: recapture refused before capturing: {reason}")
            reply = {
                "cmd": RECAPTURE_CMD,
                "result": {"status": "refused", "graphs": "unchanged", "error": reason},
            }
            self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
            return reply

        # 2. Capture, under the watchdog.
        payload = RpcPayload(request_id=f"{RECAPTURE_CMD}-{uuid.uuid4().hex}")
        replies, error, wedged = [], None, False
        try:
            replies = self.runner_mgr.utility_rpc(
                "recapture_graphs", payload, timeout=capture_timeout
            )
        except Exception as exc:  # noqa: BLE001 - reported in the result
            error = repr(exc)
        failed = [reply for reply in replies if not reply.ok]
        if failed:
            error = "; ".join(f"TP rank {r.tp_rank}: {r.error}" for r in failed)
            wedged = any(r.timed_out for r in failed)
        values = [reply.value for reply in replies] if error is None else []
        graph_errors = [v["graph_error"] for v in values if v["graph_error"]]
        local_ok = error is None and not graph_errors

        # 3. Verdict. Every engine takes part, whatever happened here: a peer waits.
        level = 0 if wedged else (2 if local_ok else 1)
        verdict = engine.vote_across_dp(level, vote_timeout)
        reason = error or "; ".join(graph_errors) or None
        if verdict == 0:
            reason = reason or "a peer engine is wedged"
            self.wedged = reason
            logger.error(
                f"{self.label}: recapture WEDGED, restart required (the capture did not "
                f"finish in {capture_timeout:.0f}s here or on a peer): {reason}"
            )
            result = {
                "status": "wedged",
                "graphs": "failed",
                "restart_required": True,
                "error": reason,
            }
        else:
            if verdict == 1:
                reason = reason or "a peer engine failed to record its graphs"
                # Ranks whose capture worked drop theirs: the group runs alike.
                self._degrade_runners(reason)
            if error is not None:
                result = {"status": "failed", "graphs": "failed", "error": error}
                logger.error(f"{self.label}: recapture failed: {error}")
            else:
                result = {
                    "status": "ok" if verdict == 2 else "degraded",
                    "graphs": (
                        "failed"
                        if verdict != 2
                        else (
                            "captured"
                            if all(v["graphs"] == "captured" for v in values)
                            else "eager"
                        )
                    ),
                    "capture_s": max(v["capture_s"] for v in values),
                    "error": reason if verdict != 2 else None,
                    # A runner cannot capture again in this process (its custom all-reduce's
                    # graph buffers are unequal): the engine serves eagerly, a restart is
                    # what brings the graphs back.
                    "restart_required": any(v["restart_required"] for v in values),
                }
                if result["restart_required"]:
                    self.capture_blocked = reason
                logger.info(
                    f"{self.label}: recapture {result['status']}, graphs "
                    f"{result['graphs']}, {time.monotonic() - started:.1f}s"
                )
        self.graphs_failed = None if verdict == 2 else reason
        reply = {"cmd": RECAPTURE_CMD, "result": result}
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        if self.wedged is not None:
            self.push_metrics()  # /health and /metrics say so now, not at the next interval
        return reply

    def _preflight(self) -> str | None:
        """Why a rank of this engine cannot capture (None: all can): asked of every rank
        before anything is dropped. A rank that does not answer is not ready."""
        payload = RpcPayload(request_id=f"recapture_preflight-{uuid.uuid4().hex}")
        try:
            replies = self.runner_mgr.utility_rpc(
                "recapture_preflight", payload, timeout=_PREFLIGHT_TIMEOUT_S
            )
        except Exception as exc:  # noqa: BLE001 - a reason
            return repr(exc)
        problems = [
            (
                f"TP rank {r.tp_rank}: {r.error}"
                if not r.ok
                else f"TP rank {r.tp_rank}: {r.value['reason']}"
            )
            for r in replies
            if not r.ok or not r.value["ok"]
        ]
        return "; ".join(problems) or None

    def _degrade_runners(self, reason: str) -> None:
        """Have every runner of this engine serve eagerly (`ModelRunner.degrade_graphs`:
        one that already has, keeps its own reason)."""
        payload = RpcPayload(
            request_id=f"degrade_graphs-{uuid.uuid4().hex}", args=(reason,)
        )
        try:
            replies = self.runner_mgr.utility_rpc(
                "degrade_graphs", payload, timeout=60.0
            )
            problems = [r.error for r in replies if not r.ok]
        except Exception as exc:  # noqa: BLE001 - logged: the reply already says it
            problems = [repr(exc)]
        if problems:
            logger.error(f"{self.label}: degrade_graphs failed: {problems}")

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
        """Hold the engine until ``resume_generation``.

        ``mode="keep"``: schedule nothing now. What is running waits. A weight update
        in between preempts it (see ``EngineCore.prepare_kv_change``), and once
        resumed it recomputes its context on the new weights, keeping the tokens
        and logprobs it has. ``mode="wait"``: the scheduler stops admitting requests
        that have not started and lets the rest finish (see ``PAUSE_DRAINED_CMD``).
        """
        args = args if isinstance(args, dict) else {}
        try:
            self.engine.pause_generation(
                time.monotonic() + _remaining_timeout(args, _KV_QUIESCE_TIMEOUT_S),
                mode=args.get("mode", "keep"),
                pause_id=args.get("pause_id"),
            )
            reply = {"cmd": PAUSE_GENERATION_CMD}
            logger.info(f"{self.label}: generation paused")
        except (ValueError, RuntimeError) as exc:
            reply = self._error_reply(PAUSE_GENERATION_CMD, exc)
            logger.error(f"{self.label}: pause_generation failed: {reply['error']}")
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_resume_generation(self, args: dict) -> dict:
        """Let scheduling go on after ``pause_generation`` (of the same pause id)."""
        args = args if isinstance(args, dict) else {}
        try:
            self.engine.resume_generation(args.get("pause_id"))
            reply = {"cmd": RESUME_GENERATION_CMD}
            logger.info(f"{self.label}: generation resumed")
        except RuntimeError as exc:
            reply = self._error_reply(RESUME_GENERATION_CMD, exc)
            logger.warning(f"{self.label}: resume_generation refused: {reply['error']}")
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return reply

    def _handle_pause_drained(self, args: dict) -> dict:
        reply = {"cmd": PAUSE_DRAINED_CMD, "drained": self.engine.is_drained()}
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
                "graphs_degraded": int(self.graphs_failed is not None),
                "wedged": int(self.wedged is not None),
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
