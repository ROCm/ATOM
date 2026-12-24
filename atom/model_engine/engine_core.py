# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

import logging
import pickle
import queue
import threading
import time
from collections import deque
from contextlib import ExitStack
from typing import NamedTuple

import torch
import zmq

from atom.config import Config
from atom.distributed.group_agreement import group_max_each
from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.disaggregation import KVOutputAggregator
from atom.kv_transfer.disaggregation.pd_producer import disaggregated_kv_role
from atom.kv_transfer.disaggregation.types import connector_metadata_has_work
from atom.kv_transfer.engine_step_hooks import kv_transfer_step_hooks
from atom.metrics.scheduler import SchedulerMetrics
from atom.model_engine.async_proc import AsyncIOProcManager
from atom.model_engine.dp_sync_gate import MAX_DP_SYNC_INTERVAL, DPSyncGate
from atom.model_engine.dynamic_chunking import (
    DYNAMIC_CHUNKING_POLL_STEPS,
    ChunkSizePredictor,
)
from atom.model_engine.engine_core_protocol import EngineCoreRequestType
from atom.model_engine.engine_utility import (
    EngineUtilityHandler,
    ask_what_runners_cannot_take,
)
from atom.model_engine.prefill_backlog import prefill_backlog
from atom.model_engine.prefix_hash import attach_shipped_chains
from atom.model_engine.scheduler import (
    DecodeScheduler,
    PrefillExecutor,
    Scheduler,
    _optimal_cu_fraction,
)
from atom.model_engine.sequence import (
    Sequence,
    SequenceStatus,
    get_exit_sequence,
)
from atom.model_engine.state_runtime import StateRuntime
from atom.observability import tracing
from atom.structured_output import is_structured
from atom.utils import (
    engine_process_name,
    envs,
    init_exit_handler,
    make_zmq_socket,
    set_process_title,
)
from atom.utils.distributed.utils import (
    stateless_destroy_torch_distributed_process_group,
)
from atom.utils.gc_utils import (
    freeze_gc_heap,
    maybe_attach_gc_debug_callback,
    tune_gc,
    unfreeze_gc_heap,
)

logger = logging.getLogger("atom")


class DecodeGroupState(NamedTuple):
    """What one cross-DP reduction tells every decode rank each tick.

    A NamedTuple rather than a 4-tuple: two flags and two counts read
    positionally at the call site is the kind of thing that gets mis-indexed
    silently, and every field here gates either a collective or the CU mask.
    """

    busy: bool  # ANY rank holds a prefill batch -> nobody dispatches
    will_forward: bool  # ANY rank has a decode batch -> everyone forwards
    max_decode_tokens: int  # largest rank's decode tokens, for the CU split
    max_prefill_pending: int  # largest rank's owed prefill, for the CU split
    # Per-rank prefill tokens in flight, [] unless the straggler decode cap is
    # on (ATOM_RS_PREFILL_STRAGGLER_DECODE_CAP). A ROW, not a reduction: the
    # cap picks WHICH rank is busiest, which no MAX or SUM can answer.
    inflight_prefill_tokens: tuple[int, ...] = ()


# How often an armed-but-unopened profiler gate says why it has not fired.
# A gate that never opens writes no trace, and without this that is
# indistinguishable from one that was never armed -- the env var not reaching
# the engine process looks exactly like a workload that never met the
# condition.
_RS_PROF_STALL_LOG_INTERVAL_S = 10.0

# How often a prefill engine reports its undrained prefill-batch backlog.
# Per receive thread, so a burst of 128 assignments logs once, not 128 times.
_PREFILL_BACKLOG_LOG_INTERVAL_S = 5.0


def _describe_prefill_queue(seqs: list) -> str:
    """Summarize one PrefillExecutor queue: partial split, statuses, a sample.

    Counting a queue says a prompt is stuck; saying WHICH queue holds a
    `is_partial_prefill` sequence says why. `_schedule` builds its candidates
    from `waiting` alone, so a partial that reached `running` can never be
    offered its remainder -- and the two look identical in a bare length.

    `progress` is `num_cached_tokens` against the prompt length, which
    distinguishes a prompt mid-chunk from one that never started.
    """
    if not seqs:
        return "[]"
    partial = sum(1 for s in seqs if getattr(s, "is_partial_prefill", False))
    statuses: dict[str, int] = {}
    for s in seqs:
        st = getattr(s, "status", None)
        statuses[getattr(st, "name", str(st))] = (
            statuses.get(getattr(st, "name", str(st)), 0) + 1
        )
    head = seqs[0]
    progress = (
        f" head=seq{getattr(head, 'id', '?')}"
        f" cached={getattr(head, 'num_cached_tokens', '?')}"
        f"/{getattr(head, 'num_prompt_tokens', '?')}"
        f" partial={getattr(head, 'is_partial_prefill', '?')}"
        f" blocks={len(getattr(head, 'block_table', ()) or ())}"
    )
    return f"[n={len(seqs)} partial={partial} status={statuses}{progress}]"


# Pace of the idle KV drain. The busy loops never block, so an unpaced drain
# would fire one worker RPC round per spin; 1ms matches the PP head's existing
# idle token-poll timeout and is far below any transfer latency.
KV_IDLE_DRAIN_INTERVAL_S = 0.001
# ATOM_DP_IDLE_WHEN_BLOCKED: how long a DP loop whose only work is blocked on a
# tier lookup or load sleeps before it votes again. A sleep rather than
# `yield_gil`: the lookup and load threads it waits on share this process's
# GIL, and a loop spinning on it slows them down.
BLOCKED_IDLE_SLEEP_S = 0.0005
# How long a busy loop that finds its engine held sleeps before it looks again.
HELD_POLL_S = 0.01
# Longest an idle busy loop waits for input before its periodic work runs again.
IDLE_WAIT_S = 0.01


def dp_idle_when_blocked(config: Config) -> bool:
    """Whether `ATOM_DP_IDLE_WHEN_BLOCKED` asks this DP engine to vote only
    work a pass could forward. An explicit value is used as is, on any role.
    Unset, it is on only on a P/D prefill instance (`kv_producer`), where an
    arrival at an idle P otherwise waits out a ~110 ms eager DP dummy behind
    its own Store lookup; an aggregated server and a decode instance keep the
    plain vote, as measured. The prefill delayer still turns it off
    (`DPEngineCoreProc._resolve_idle_when_blocked`)."""
    enabled = envs.ATOM_DP_IDLE_WHEN_BLOCKED
    if enabled is None:
        enabled = disaggregated_kv_role(config) == "kv_producer"
    return enabled


def yield_gil() -> None:
    """Give this process's other threads a chance at the GIL now.

    A busy loop holds the GIL for as long as it does not block: an idle pass
    blocks nowhere, and neither does the stretch between queuing a step's
    outputs and the loop's next blocking call. A thread that is ready to run
    meanwhile -- the output sender with a request's last chunk, the input
    reader with a new request -- then gets the GIL only when CPython forces a
    switch, after `sys.getswitchinterval()` (5 ms by default): the last chunk
    of every request sat that long in `output_queue` once the engine went
    idle. `time.sleep(0)` drops the GIL around a zero-length sleep and wakes
    its waiters, so such a thread can take it before the forced switch -- not
    a guaranteed handoff: the loop may retake it first. The loop pays
    microseconds.
    """
    time.sleep(0)


# Upper bound on the drain that runs after the loop exits. A peer that died
# mid-transfer leaves a completion that never arrives; exiting late beats
# never exiting.
KV_SHUTDOWN_DRAIN_TIMEOUT_S = 2.0


def flush_dp_reuse(scheduler, output_queue) -> None:
    """Queue the scheduler's `share_cache` reuse reports (`Scheduler.
    dp_reuse_reports`) for the CoreManager. Called before a step's outputs are
    queued: a request's report then reaches the router before its first or
    last output, which complete or release its placement."""
    reports = scheduler.dp_reuse_reports
    if reports:
        scheduler.dp_reuse_reports = []
        output_queue.put_nowait(("DP_REUSE", reports))


def publish_idle_state_work(scheduler) -> None:
    """Publish the state loads and stores `scheduler` holds while no batch runs."""
    scheduler._publish_state_loads()
    scheduler._publish_state_stores()


def flush_owed_output(core) -> bool:
    """A step with nothing to forward while output is still owed
    (`Scheduler.owes_output`: a request held for its in-flight tokens): take
    the last step's deferred output from the runner and land it, so the held
    requests finish (or, on a P/D producer, hand off) now. Local RPC, no
    collective; under DP the dummy that follows finds nothing owed. Whether
    it flushed."""
    if not core.scheduler.owes_output():
        return False
    fwd_out = core.runner_mgr.call_func("flush_deferred_output", wait_out=True)
    core._postprocess((), fwd_out, None)
    return True


class EngineCore:
    # This process's name, for the title and every GC log line. A class
    # attribute because it is per-process state and each engine is spawned into
    # its own interpreter; `_setup_engine_process` is the only writer.
    _process_name = "EngineCore"
    # Whether the engine reports its prefill backlog to the CoreManager
    # (`share_cache` routing); the data-parallel engine turns it on.
    _report_backlog = False
    # Objects called around every step: `before_schedule()` ahead of
    # `schedule()`, `on_forward_done(seconds)` after a real forward or a DP
    # dummy forward (`atom.kv_transfer.engine_step_hooks`). None by default.
    step_hooks: tuple = ()
    # Whether this engine's step runs `step_hooks`: an engine whose own step
    # loop does not (the P/D and PP cores) gets none, nor the KV progress
    # doorbell only a hook consumes.
    runs_step_hooks = True
    # The KV progress doorbell's channel this engine serves its workers
    # (`progress_doorbell.serve`), closed by `exit`; None: it serves none.
    kv_progress_doorbell: progress_doorbell.DoorbellChannel | None = None
    # The reason every request ends with as soon as it comes, once the weights
    # the engine maps are gone for good (`abort_requests`); None: none does.
    _ends_new: str | None = None

    # Diagnostic counters the input thread touches. Class-level defaults so the
    # thread works on an engine built past `__init__` -- tests drive
    # `process_input_sockets` on a bare `EngineCore.__new__(...)`, and a
    # counter that only existed as an instance attribute raised there. `+=`
    # rebinds onto the instance on first use, so per-engine state is unchanged.
    _adds_received = 0
    _dummy_seq = 0
    _dummy_inflight_since: float | None = None

    def __init__(self, config: Config, input_address: str, output_address: str):
        self.label = "Engine Core"
        # Per-iteration timing (ATOM_LOG_STEP_TIMING_EVERY), allocated
        # whatever the flag says so a mid-run toggle cannot AttributeError.
        self._step_times: list[float] = []
        self._step_ret_true = 0
        self._timing_role_cached: str | None = None
        # Requests taken from the input queue, and the last (ingested, prefill
        # left) pair reported to the CoreManager (`_report_prefill_backlog`).
        self._ingested_seqs = 0
        self._last_backlog_report: tuple[int, int] | None = None
        self._next_backlog_report = 0.0
        # Set by every input put and worker KV output: wakes a waiting busy loop.
        self._wake_event = threading.Event()
        self.input_queue = queue.Queue[Sequence]()
        # Sequences this process's input thread has decoded off the wire.
        self._adds_received = 0
        # Dummy forwards this engine has COMPLETED, and the monotonic time the
        # in-flight one started (None when none is running). See the DP busy
        # loop; the prefill monitor reports both.
        self._dummy_seq = 0
        self._dummy_inflight_since: float | None = None
        self.output_queue = queue.Queue[list[Sequence]]()
        self.stream_output_queue = (
            queue.Queue()
        )  # Queue for streaming intermediate outputs
        # Queue for utility commands (processed in busy_loop to avoid thread contention)
        self.utility_queue = queue.Queue()
        self._has_pending_utility = (
            False  # Flag to avoid checking empty queue every loop
        )
        self._is_rl_weights_offloaded = (
            False  # True when weights are offloaded for RL training
        )
        # Separate from memory residency: an update in progress, or one that
        # failed after an in-place write, must not serve.
        self._weight_sync_fenced = False
        self._rl_weights_inconsistent = False
        # pause_generation .. resume_generation, or a weight cache daemon's
        # weights_stopped .. weights_in_use: nothing new is scheduled.
        self._generation_paused = False
        self.input_address = input_address
        self.output_address = output_address
        # Control traffic arrives on its own socket so CoreManager can keep the
        # request socket single-writer; see CoreManager._send_request.
        self.control_address = config.parallel_config.control_address
        assert self.control_address, (
            "parallel_config.control_address is unset -- an EngineCore must be "
            "launched through CoreManager, which allocates the control channel"
        )
        self.output_thread = threading.Thread(
            target=self.process_output_sockets, args=(self.output_address,), daemon=True
        )
        self.output_thread.start()

        # Start input thread BEFORE _init_data_parallel so that CoreManager
        # can receive the input socket connection and proceed to start the
        # remaining DP ranks.  Without this, _init_data_parallel blocks on
        # rendezvous waiting for all DP ranks, but they haven't been spawned
        # yet because CoreManager is still waiting for *this* rank's socket.
        # The READY signal (sent at the end of __init__) gates actual request
        # processing, so starting the input thread early is safe.
        self.input_thread = threading.Thread(
            target=self.process_input_sockets,
            args=(self.input_address, self.control_address),
            daemon=True,
        )
        self.input_thread.start()

        self.mark_trace = getattr(config, "mark_trace", False)
        init_exit_handler(self)
        self._init_data_parallel(config)
        # Before the workers start: they read its address from their config.
        if self.runs_step_hooks:
            self.kv_progress_doorbell = progress_doorbell.serve(config)

        # Initialize model runner processes
        try:
            good = False
            # Number of worker processes for THIS EngineCore = one pipeline
            # stage's slice = tp x pcp. Pipeline parallelism spans *separate*
            # EngineCores (one per stage, spawned by CoreManager), not extra
            # workers inside a single EngineCore — so pp does NOT multiply here.
            # tp_world_size, not tensor_parallel_size: under simulated TP only
            # the first tp_world_size shards get a process.
            self.runner_mgr = AsyncIOProcManager(
                self._finalizer,
                config.tp_world_size * config.pcp_group_size,
                config.runner_qualname,
                config,
                local_proc_num=config.tp_size_local if config.is_multinode_tp else None,
                on_worker_failure=self._send_engine_dead,
                kv_progress_event=self._wake_event,
            )
            self._post_model_load_hook()
            block_info = self.runner_mgr.call_func("get_num_blocks", wait_out=True)
            num_blocks = block_info["num_kvcache_blocks"]
            self._take_block_info(config, block_info)
            ret = self.runner_mgr.call_func(
                "allocate_kv_cache", num_blocks, wait_out=True
            )
            assert ret, "Failed to allocate kv cache"

            config.num_kvcache_blocks = num_blocks
            # Config has already turned the feature off wherever it cannot act,
            # so every stage of a pipeline takes this branch or none does: the
            # sweep's dummy forwards cross stages and must run in lockstep.
            if config.enable_dynamic_chunking:
                # Startup profiling only measures the chunk cost that carries no
                # attention; the attention terms are calibrated from real
                # prefills while serving, so no chunk is rebalanced until then.
                profile = self.runner_mgr.call_func(
                    "profile_dynamic_chunking", wait_out=True
                )
                if not profile or "linear_coeff" not in profile:
                    config.enable_dynamic_chunking = False
                    reason = (profile or {}).get("error", "")
                    logger.warning(
                        "%s: disabling dynamic chunking because startup profiling "
                        "did not produce a chunk overhead baseline%s",
                        self.label,
                        f": {reason}" if reason else "",
                    )
                if (
                    config.enable_dynamic_chunking
                    and config.parallel_config.pipeline_parallel_rank != 0
                ):
                    # Downstream stages execute metadata from the PP head and
                    # never make chunking decisions themselves.
                    config.enable_dynamic_chunking = False
            if not config.enforce_eager and not config.disagg_is_decode:
                cap_cost, decode_sizes, pool_bytes = self.runner_mgr.call_func(
                    "capture_cudagraph", wait_out=True
                )
                logger.info(
                    f"{self.label}: cudagraph capture{decode_sizes} cost: {cap_cost:.2f} "
                    f"seconds, pool: {pool_bytes / (1 << 30):.2f}GB"
                )
            elif config.enforce_eager:
                # Eager mode has no graph capture to finish startup priming.
                self.runner_mgr.call_func("warmup_kv_cache", wait_out=True)
            # Fixed once the model is loaded, so asked once.
            unavailable = (
                ask_what_runners_cannot_take(self.runner_mgr, self.label)
                if config.weight_sync_runner
                else {}
            )
            good = True
        finally:
            logger.info(
                f"{self.label}: load model runner {'success' if good else 'failed'}"
            )
            if not good:
                self._finalizer()

        # Decode in disagg mode defers Scheduler creation until after kvcache IPC
        # import sets config.num_kvcache_blocks (BlockManager asserts num_blocks > 0).
        # Keep the attribute defined (None) so EngineUtilityHandler below and other
        # consumers can reference it before DecodeEngineCore creates the real one.
        self.scheduler = None
        if not config.disagg_is_decode:
            self.scheduler = Scheduler(
                config,
                state_runtime=self.state_runtime,
                prefill_token_graphs=self.runner_mgr.call_func(
                    "prefill_token_graphs", wait_out=True
                ),
            )
            if (
                config.parallel_config.data_parallel_size == 1
                and config.pipeline_parallel_size == 1
                and (
                    envs.ATOM_PREFILL_DECODE_INTERVAL > 0
                    or config.prefill_admit_policy == "adaptive"
                )
            ):
                self._init_prefill_delayer(config)

        self._dynamic_chunking_enabled = config.enable_dynamic_chunking
        self._dynamic_chunking_poll_countdown = DYNAMIC_CHUNKING_POLL_STEPS

        self.kv_transfer_enabled = bool(config.kv_transfer_config)
        self._next_idle_kv_drain = 0.0
        if self.kv_transfer_enabled and self.runs_step_hooks:
            self.step_hooks = kv_transfer_step_hooks(self, config)
            # Physical: one output per launched worker, else this waits forever.
            self.kv_aggregator = KVOutputAggregator(world_size=config.tp_world_size)

        self.utility_handler = EngineUtilityHandler(
            self.runner_mgr,
            self.output_queue,
            label=self.label,
            scheduler=self.scheduler,
            unavailable=unavailable,
        )
        self._weight_syncs_unavailable = unavailable

        # KV cache allocated, graphs captured, BlockPool built: everything this
        # process holds for its lifetime exists, and the next thing is traffic.
        tracing.initialize()
        self._freeze_after_startup()

        self._send_ready_signal()
        logger.info(f"{self.label}: EngineCore fully initialized and ready")

    def _init_prefill_delayer(self, config: Config, cpu_group=None):
        """Attach the delayer from an engine's own __init__.

        Inert under rapidserve, and that is not a "rapidserve has no delayer"
        rule — it is "no rapidserve engine gets one from HERE". Delaying a
        prefill means not admitting the sequence yet, and admission belongs to
        whoever owns the BlockManager; under rapidserve that is the DECODE
        process, not the prefill one this path would attach to. Decode attaches
        its own through `_maybe_attach_prefill_delayer` once its scheduler
        exists — see DecodeEngineCore's kvcache bootstrap.
        """
        if config.enable_rapidserve:
            return
        self._attach_prefill_delayer(config, cpu_group)

    def _attach_prefill_delayer(self, config: Config, cpu_group=None):
        """Build the delayer and hand it to this engine's scheduler.

        `self.scheduler` may legitimately be None — the disagg decode engine
        defers scheduler creation until after the kvcache IPC import — and
        `cpu_group` may be None (dp_size == 1), which the delayer documents as
        a single-rank mode where it coalesces locally and skips the cross-rank
        all_reduce (prefill_delayer.py:19-24, :293).
        """
        if not envs.ATOM_ENABLE_PREFILL_DELAYER or self.scheduler is None:
            return
        from atom.model_engine.prefill_delayer import PrefillDelayer

        self.scheduler.set_prefill_delayer(
            PrefillDelayer(
                dp_size=config.parallel_config.data_parallel_size,
                cpu_group=cpu_group,
                max_num_batched_tokens=config.max_num_batched_tokens,
                target_fill=envs.ATOM_PREFILL_DELAYER_TARGET_FILL,
                ttft_max_ticks=envs.ATOM_PREFILL_DELAYER_TTFT_MAX_TICKS,
                partial_max_ticks=envs.ATOM_PREFILL_DELAYER_PARTIAL_MAX_TICKS,
                stall_ticks=envs.ATOM_PREFILL_DELAYER_STALL_TICKS,
                kv_high_watermark=envs.ATOM_PREFILL_DELAYER_KV_HIGH_WATERMARK,
                token_usage_low_watermark=envs.ATOM_PREFILL_DELAYER_TOKEN_USAGE_LOW_WATERMARK,
                max_queue_ms=envs.ATOM_PREFILL_DELAYER_MAX_QUEUE_MS,
                prefill_decode_interval=envs.ATOM_PREFILL_DECODE_INTERVAL,
                prefill_ramp=envs.ATOM_PREFILL_INITIAL_RAMP,
                exchange_prefill_costs=self.scheduler.cost_balance,
                cost_gate=envs.ATOM_PREFILL_DELAYER_COST_GATE,
                admit_policy=config.prefill_admit_policy,
            )
        )

    def _freeze_after_startup(self):
        """Freeze this process and its ModelRunner workers.

        The workers are driven from here because only the caller knows warmup
        is over -- weights, compile and capture all land via RPCs it sends, and
        `--enforce-eager` skips the capture step entirely.
        """
        freeze_gc_heap(self._process_name)
        try:
            self.runner_mgr.call_func("freeze_gc_heap", wait_out=True)
        except Exception as e:  # noqa: BLE001 - never fail startup over this
            logger.warning(f"{self._process_name}: worker heap freeze skipped: {e}")

    @staticmethod
    def _setup_engine_process(name: str):
        """Identity, orphan reaping and GC policy, for every `run_engine`.

        The disaggregated overrides do not call the base one, and each omission
        is silent: an unreaped orphan pins VRAM, an untitled process is
        `python` in `ps`, an unattached callback leaves ATOM_GC_DEBUG inert.
        """
        from atom.utils import enable_orphan_reaping

        EngineCore._process_name = name
        set_process_title(name)
        enable_orphan_reaping()  # orphans pin VRAM + IPC handles; see its docs
        tune_gc()
        maybe_attach_gc_debug_callback(name)

    def _send_ready_signal(self):
        self.output_queue.put_nowait(("READY", self._ready_payload()))

    def _ready_payload(self) -> dict[str, object] | None:
        """Startup facts the frontend cannot read off its own Config.

        `num_kvcache_blocks` is measured in this subprocess, so the API server's
        Config still holds the placeholder. Publishing the derived prompt
        ceiling rather than the raw block count leaves the dcp arithmetic with
        its owner, `BlockManager`, and gives the frontend a single number to
        compare a prompt against.

        `weight_syncs_unavailable` maps each weight-sync feature this engine's
        runners cannot take to the reason. CoreManager merges every engine's
        and refuses such a sync before any engine runs it: under PP, one
        stage's runners alone may be the ones that cannot.
        """
        payload = {}
        if self.scheduler is not None:
            payload["max_pool_tokens"] = self.scheduler.block_manager.max_pool_tokens
        if self._weight_syncs_unavailable:
            payload["weight_syncs_unavailable"] = self._weight_syncs_unavailable
        return payload or None

    def _post_model_load_hook(self):
        """Called after ModelRunner is initialized (model loaded) but before
        get_num_blocks/allocate_kv_cache.  Override in subclasses to inject
        inter-process synchronization at this point in the init sequence."""

    def _init_data_parallel(self, config: Config):
        pass

    def exit(self):
        if not self.still_running:
            return
        self.still_running = False
        # Frozen weights and KV cache are unreachable *and* uncollectable, so
        # an engine destroyed in-process would read as a GPU memory leak.
        unfreeze_gc_heap()
        if self.kv_progress_doorbell is not None:
            self.kv_progress_doorbell.close()
        if not hasattr(self, "runner_mgr"):
            self._send_engine_dead()
            return
        self.runner_mgr.keep_monitoring = False
        try:
            self.runner_mgr.call_func("exit")
        except Exception:
            logger.debug(
                "runner exit call failed; shared memory may already be freed",
                exc_info=True,
            )
        # One deadline for all workers, so a long ATOM_SHUTDOWN_TIMEOUT_S is not
        # paid once per worker.
        timeout = envs.ATOM_SHUTDOWN_TIMEOUT_S
        deadline = time.monotonic() + timeout
        for proc in self.runner_mgr.procs:
            try:
                alive = proc.is_alive()
            except ValueError:
                continue  # process object already closed by CoreManager
            if alive:
                proc.join(timeout=max(deadline - time.monotonic(), 0))
                # The join above has a timeout; nothing after it did. A worker
                # that outlives it keeps its VRAM slice and its all-reduce IPC
                # handles, and `multiprocessing`'s atexit handler then joins the
                # same process again with NO timeout -- so an engine that is
                # already on its way out hangs there forever. Seen twice on the
                # k3-dev line: the MainThread parks in `_exit_function -> join`,
                # all TP workers stay alive, /metrics keeps answering 200, and
                # only a manual kill recovers the node. `enable_orphan_reaping`
                # cannot help, because PR_SET_PDEATHSIG fires when the parent
                # *dies* and this parent never does.
                try:
                    if proc.is_alive():
                        logger.warning(
                            "%s: worker pid=%s still alive after %gs "
                            "(ATOM_SHUTDOWN_TIMEOUT_S); terminating",
                            self.label,
                            getattr(proc, "pid", "?"),
                            timeout,
                        )
                        proc.terminate()
                        proc.join(timeout=5)
                    if proc.is_alive():
                        logger.error(
                            "%s: worker pid=%s ignored SIGTERM; killing",
                            self.label,
                            getattr(proc, "pid", "?"),
                        )
                        proc.kill()
                        proc.join(timeout=5)
                except (ValueError, OSError):
                    pass  # process object already closed / already reaped
        self._send_engine_dead()
        logger.debug(f"{self.label}: model runner exit")

    def _send_engine_dead(self):
        logger.debug(f"{self.label}: send SHUTDOWN request")
        self.output_queue.put_nowait([get_exit_sequence()])
        self.output_thread.join(timeout=0.5)

    @staticmethod
    def run_engine(config: Config, input_address: str, output_address: str):
        EngineCore._setup_engine_process(engine_process_name(config))

        engine: EngineCore = None
        try:
            if config.pipeline_parallel_size > 1:
                from atom.model_engine.pp_engine_core import PPEngineCoreProc

                engine = PPEngineCoreProc(config, input_address, output_address)
            elif config.parallel_config.data_parallel_size > 1:
                engine = DPEngineCoreProc(config, input_address, output_address)
            else:
                engine = EngineCore(config, input_address, output_address)
            engine.busy_loop()
        except Exception:
            logger.exception("run_engine failed")
            raise
        finally:
            if engine is not None:
                engine.exit()

    def _is_engine_held(self) -> bool:
        """Whether this tick runs no forward: the weights are offloaded, a
        weight sync is fenced, or generation is paused. A loop that finds it
        held sleeps for ``HELD_POLL_S`` before it looks again."""
        return (
            self._is_rl_weights_offloaded
            or self._weight_sync_fenced
            or self._generation_paused
        )

    def _report_held_kv_work(self) -> None:
        """Let transfers already in flight report back while no forward runs.

        Starts no new transfer, except that with ``ATOM_STORE_ASYNC_RENEW`` the
        metadata build may dispatch the GET of a load parked on its lease
        renewal. Runs nothing while the weights (and so the KV pool) may be
        released.
        """
        if not self._is_rl_weights_offloaded and self.has_pending_kv_work():
            self._advance_idle_kv_transfer(dispatch_new=False)

    def pause_generation(self, deadline: float) -> None:
        """Schedule nothing until ``resume_generation``; what runs stays put."""
        self._generation_paused = True

    def resume_generation(self) -> None:
        self._generation_paused = False

    def hold_round(self) -> None:
        """One round of a held engine's loop, for a utility command that
        waits meanwhile for what its runners do with other engines'."""
        time.sleep(HELD_POLL_S)

    def hold_group_command(self, cmd: str, args: object) -> bool:
        """Whether this engine takes *cmd* out of the queue itself, to run it together
        with its peers (or to answer that they gave it up). An engine without peers
        takes none: every command runs when it is dequeued.
        """
        return False

    def prepare_weight_sync(self, deadline: float) -> None:
        """Get ready for a weight sync's first update, or raise.

        A single stage has nothing to wait for: its workers run the update
        after any forward they were already sent.
        """

    def prepare_kv_change(self, *, weights: bool, deadline: float) -> None:
        """Get the KV pool ready to be zeroed, freed or recomputed, or raise.

        Waits until KV transfers in flight have reported back (with
        ``ATOM_STORE_ASYNC_RENEW`` a load parked on its lease renewal counts,
        and the metadata build may dispatch its GET meanwhile), then preempts
        what is running so it recomputes on what follows; an image decode leg
        whose media its prefill kept cannot recompute, and is finished
        instead (`Scheduler.preempt_running`). When the weights
        change, the KV connector must also drop what it keeps for later
        requests. Raises with the reason, changing nothing that was running.

        Output still owed to a held request is landed first (a held request
        is not preemptable; landed, it finishes): a request that lands its
        last token can hand off and start a KV send, which the wait below then
        covers like any other.
        """
        scheduler = self.scheduler
        if scheduler.can_recompute_prompts:
            flush_owed_output(self)
        if self.has_pending_kv_work():
            logger.info(
                f"{self.label}: waiting up to "
                f"{max(0.0, deadline - time.monotonic()):.0f}s for KV transfers "
                f"in flight before the KV pool changes"
            )
        while self.has_pending_kv_work():
            if time.monotonic() >= deadline:
                raise RuntimeError("KV transfers are still in flight")
            self._next_idle_kv_drain = 0.0
            self._advance_idle_kv_transfer(dispatch_new=False)
            time.sleep(0.01)
        # `has_requests`, not `not is_finished()`: the question here is whether
        # anything is in flight, and for `PrefillExecutor` the two deliberately
        # disagree. Its `is_finished()` reports the BATCH queue -- a sequence
        # decode has not yet sent a chunk for is something to wait on, not
        # something to run -- so a rank holding a half-prefilled prompt answers
        # "finished" and would have let the pool be wiped under it.
        if not scheduler.can_recompute_prompts and scheduler.has_requests():
            raise RuntimeError(
                f"{type(scheduler).__name__} cannot recompute the requests it "
                f"has in flight"
            )
        connector = getattr(scheduler, "kv_connector", None)
        if weights and connector is not None and not connector.drop_cached_kv():
            raise RuntimeError(
                f"{type(connector).__name__} cannot drop KV computed with the "
                f"old weights"
            )
        # One that cannot recompute is idle here, having been refused above;
        # a prefill scheduler has no preempt_running.
        if scheduler.can_recompute_prompts:
            scheduler.preempt_running()

    def weights_stop_refusal(self) -> str | None:
        """Why this engine takes no stop of its weights that ends its requests
        or has them rewritten (None: it does), asked before it pauses: a KV
        connector exchanges KV with a node the stop does not reach, or keeps
        it in an offload tier that cannot forget it (`drop_cached_kv`)."""
        connector = self.scheduler.kv_connector
        if connector is not None:
            return (
                f"its KV connector ({type(connector).__name__}) exchanges or "
                "keeps KV: a server with one takes no stop or load of its weights"
            )
        return None

    def abort_requests(
        self, reason: str, deadline: float, closed: bool = False
    ) -> tuple[int, int]:
        """End every request this engine has as ``reason``: (how many ran,
        how many waited); ``closed``: and each that comes later, as it comes.
        No engine that cannot preempt its requests comes here: one with a KV
        connector was refused before it paused (`weights_stop_refusal`), the
        others' launches go without the weight cache (`unsupported`)."""
        running = len(self.scheduler.running)
        self.prepare_kv_change(weights=False, deadline=deadline)
        ended = self._end_waiting(reason)
        if closed:
            self._ends_new = reason
        return running, ended - running

    def _end_waiting(self, reason: str) -> int:
        """End every request that waits as ``reason``; how many. Answered
        from here: a held engine runs no step to hand them out."""
        ended = self.scheduler.abort_waiting(reason)
        rejected = self.scheduler.take_rejected()
        if rejected:
            self._release_request_resources(rejected)
            self.output_queue.put_nowait(rejected)
        return ended

    def busy_loop(self):
        shutdown = False
        metrics_interval = envs.ATOM_METRICS_UPDATE_INTERVAL_S
        next_metrics_push = 0.0
        try:
            while True:
                self.utility_handler.process_queue(self.utility_queue, self)
                now = time.monotonic()
                if now >= next_metrics_push:
                    next_metrics_push = now + metrics_interval
                    self.utility_handler.push_metrics()
                self.scheduler.heartbeat_throughput(now)
                shutdown = shutdown or self.pull_and_process_input_queue()
                if shutdown:
                    break
                if self._is_engine_held():
                    # An RL rollout parks the weights for minutes. No forward
                    # can run meanwhile, so the window must not be charged.
                    self.scheduler.engine_stats.note_idle(now)
                    self._report_held_kv_work()
                    time.sleep(HELD_POLL_S)
                    continue
                if not self.scheduler.is_finished():
                    # Keyed on the forward, not on having requests:
                    # `is_finished()` stays False through a deferred offload
                    # save and while decode spins for PrefillDone, and no
                    # forward runs in either. `now` was read before the
                    # forward, so the forward's own time stays in the window.
                    if self._process_engine_step():
                        self.scheduler.engine_stats.note_busy(now)
                        self.scheduler.engine_stats.bump_step()
                    else:
                        self.scheduler.engine_stats.note_idle(now)
                        yield_gil()
                else:
                    self.scheduler.engine_stats.note_idle(now)
                    if self.has_pending_kv_work():
                        self._advance_idle_kv_transfer()
                    else:
                        self._wait_for_input()
                    yield_gil()
        finally:
            try:
                # Teardown runs even on exceptions so the sender thread/socket
                # don't leak. Isolate the final publish so a publisher hiccup
                # cannot skip shutdown_kv_events().
                self._drain_kv_work_at_exit()
                try:
                    self.scheduler.publish_kv_events()
                except Exception:
                    logger.exception("KV event publish during shutdown failed")
                self.scheduler.shutdown_kv_events()
                self.scheduler.close_kv_connector()
            finally:
                tracing.shutdown()

    def _process_engine_step(self):
        if not envs.ATOM_LOG_STEP_TIMING_EVERY:
            return self._run_then_publish_kv_events(self._process_engine_step_inner)
        return self._timed_engine_step()

    def _timing_role(self) -> str:
        """`<role><dp rank>` for the step-timing line, e.g. `decode3`.

        `self.label` is "Engine Core" on EVERY engine, so a rapidserve capture
        pooled all sixteen -- eight decode and eight prefill -- into one
        distribution and made it incomparable to the baseline's single engine
        per GPU. The role taxonomy already exists in `_batch_role`, the same
        one the `[sched]` lines carry, so the two logs line up by construction
        rather than by a second naming scheme.
        """
        role = getattr(self, "_timing_role_cached", None)
        if role is None:
            # `_sched_role`, the helper behind the `role=` field of the
            # `[sched]` lines. Imported inside the function because this
            # module and `scheduler` import each other at module scope.
            from atom.model_engine.scheduler import _sched_role

            # `_config`, not `config`: the base `EngineCore` stores it under
            # the private name and exposes no property, and the subclasses
            # that DO carry a `config` are not the ones running this loop.
            # `is not None`, NOT `or`: a Config that is merely FALSY -- any
            # object defining __bool__ or __len__ qualifies -- made the `or`
            # fall through to an attribute the base engine does not have, and
            # the baseline then logged every line as `role=engine` instead of
            # `role=single<rank>`. It degraded instead of raising, which is
            # right, but it silently cost the role split the capture was for.
            cfg = getattr(self, "_config", None)
            if cfg is None:
                cfg = getattr(self, "config", None)
            if cfg is None:
                return "engine"
            rank = getattr(
                getattr(cfg, "parallel_config", None), "data_parallel_rank", 0
            )
            role = self._timing_role_cached = f"{_sched_role(cfg)}{rank}"
        return role

    def _timed_engine_step(self):
        """One engine iteration, timed (ATOM_LOG_STEP_TIMING_EVERY).

        HERE rather than in `_process_engine_step_inner`, because rapidserve's
        decode engine overrides that one wholesale: timing it would measure
        two different functions and invite a comparison between them that is
        not like-for-like. This wrapper is common to every engine, so baseline
        and rapidserve report the same quantity -- the wall time of one
        iteration of `busy_loop`'s body.

        `ret` is what `busy_loop` reads as `executed`: False means this rank
        owes the group a dummy forward. It is counted rather than used to
        bucket the times, because its meaning differs slightly between the two
        paths and a bucket keyed on it would not compare either.
        """
        start = time.perf_counter()
        try:
            ret = self._run_then_publish_kv_events(self._process_engine_step_inner)
        finally:
            self._step_times.append((time.perf_counter() - start) * 1000.0)
        if ret:
            self._step_ret_true += 1
        if envs.ATOM_LOG_STEP_TIMING_EVERY == 1:
            # Every iteration, one compact line. Percentiles over a window of
            # one are just the sample, so the stats form below would print the
            # same number five times; this says it once and stays greppable.
            # Verbose BY DESIGN -- an idle engine polls thousands of times a
            # second, so this is for short captures, not a run you leave on.
            logger.info(
                "steptime role=%s %.3f ms work=%d",
                self._timing_role(),
                self._step_times[-1],
                int(ret),
            )
            self._step_times.clear()
            self._step_ret_true = 0
            return ret
        if len(self._step_times) >= envs.ATOM_LOG_STEP_TIMING_EVERY:
            times = sorted(self._step_times)
            n = len(times)
            logger.info(
                "steptime role=%s over %d iterations (ms): mean %.3f p50 %.3f "
                "p90 %.3f p99 %.3f max %.3f | %d returned work-complete",
                self._timing_role(),
                n,
                sum(times) / n,
                times[n // 2],
                times[min(n - 1, int(n * 0.90))],
                times[min(n - 1, int(n * 0.99))],
                times[-1],
                self._step_ret_true,
            )
            self._step_times.clear()
            self._step_ret_true = 0
        return ret

    def _run_then_publish_kv_events(self, step):
        try:
            return step()
        finally:
            # Swallow publisher errors so they cannot mask an exception from
            # the step itself.
            try:
                self.scheduler.publish_kv_events()
            except Exception:
                logger.exception("KV event publish after engine step failed")

    def _take_block_info(self, config, block_info) -> None:
        """What the runners' sizing (`get_num_blocks`) tells this process.
        Sizing happens in the runner subprocess, so nothing it wrote to its
        own `config` is visible here. Carry the per-class entry table across;
        BlockManager (built in Scheduler) and the sliding-window pool each
        look up the class they declared, so adding an architecture never
        touches this method."""
        config.pool_entries = block_info.get("pool_entries", {})
        config.pool_entry_bytes = block_info.get("pool_entry_bytes", {})
        config.pool_entries_per_req = block_info.get("pool_entries_per_req", {})
        config.state_transfer_slots = block_info.get("state_transfer_slots", 0)
        # Carried whole as well as in pieces: the dicts above are what
        # BlockManager reads, and the plan is what a runner on the far side of
        # an IPC boundary needs, because backends take their entry counts off
        # `model_runner.pool_plan`. Rapidserve ships it in the kvcache bundle.
        config.pool_plan = block_info.get("pool_plan")
        self.state_runtime = StateRuntime.from_wire(block_info["state_runtime"])
        self._release_attention_requests = bool(
            block_info.get("keeps_request_state", False)
        )

    def _release_request_resources(self, sequences):
        structured_ids = [seq.id for seq in sequences if is_structured(seq)]
        multimodal_ids = [
            seq.id for seq in sequences if getattr(seq, "cache_seed", -1) != -1
        ]
        attention_ids = (
            [seq.id for seq in sequences] if self._release_attention_requests else []
        )
        if structured_ids or multimodal_ids or attention_ids:
            # Ordered after the completed forward on every worker, including
            # final/aborted requests when there will be no subsequent batch.
            self.runner_mgr.call_func(
                "release_requests", structured_ids, multimodal_ids, attention_ids
            )

    def _process_engine_step_inner(self):
        # Clear before scheduling/polling, never between checking progress and
        # waiting. Arrivals during this step remain latched until the next step.
        if self.kv_transfer_enabled:
            self._wake_event.clear()
        for hook in self.step_hooks:
            hook.before_schedule()
        result = self.scheduler.schedule()

        # Surface admit-rejected seqs (those `_unschedulable_reason` flags in
        # the scheduler) through the same finished-seq path as normal seqs.
        # Without this, `llm.generate()` blocks forever waiting for an output
        # the rejected seq will never produce.
        rejected = self.scheduler.take_rejected()
        if rejected:
            self._release_request_resources(rejected)
            self.output_queue.put_nowait(rejected)

        if result is None:
            flush_owed_output(self)
            self._advance_idle_kv_transfer()
            return False
        scheduled_batch, seqs = result

        if scheduled_batch is None:
            logger.debug("%s: No sequences to schedule, skipping forward", self.label)
            flush_owed_output(self)
            self._advance_idle_kv_transfer()
            return False

        # Dispatch KV connector metadata to workers (triggers async KV load)
        if self.kv_transfer_enabled and connector_metadata_has_work(
            scheduled_batch.connector_meta_output
        ):
            self.runner_mgr.call_func(
                "process_kvconnector_output", scheduled_batch.connector_meta_output
            )

        # Run the model forward pass if there are actual sequences
        has_seqs = len(scheduled_batch.req_ids) > 0
        if has_seqs:
            self.scheduler.compute_detailed_aggregates(scheduled_batch, seqs)
            tracing.record_forward(scheduled_batch, seqs)
            self.scheduler.metrics.record_forward(scheduled_batch, seqs)
            fwd_start = time.monotonic()
            fwd_out = self.runner_mgr.call_func(
                "forward", scheduled_batch, wait_out=True
            )
            for hook in self.step_hooks:
                hook.on_forward_done(time.monotonic() - fwd_start)
            if (
                self.scheduler.prefill_delayer is not None
                and scheduled_batch.total_seqs_num_prefill > 0
            ):
                # Arm post-prefill decode protection only after the prefill
                # forward really completed. A delayer FIRE merely grants
                # admission and can still result in a decode/empty batch.
                self.scheduler.prefill_delayer.notify_prefill_executed(
                    scheduled_batch.total_tokens_num_prefill,
                    decoded=scheduled_batch.total_seqs_num_decode > 0,
                )

        # Aggregate KV transfer status from all workers (only when PD disaggregation is active)
        kv_progress = self._poll_kv_transfer_progress()

        if not has_seqs:
            logger.debug("%s: Empty scheduled batch, skipping postprocess", self.label)
            if flush_owed_output(self):
                return False
            if self.kv_transfer_enabled and not kv_progress:
                self._wait_for_kv_progress()
            return False

        self._postprocess(seqs.values(), fwd_out, scheduled_batch)
        return True

    def _wait_for_kv_progress(self) -> None:
        # Work queued before the event was cleared must also prevent sleeping.
        if not self.input_queue.empty() or not self.utility_queue.empty():
            return
        self._wake_event.wait(KV_IDLE_DRAIN_INTERVAL_S)

    def _wait_for_input(self) -> None:
        """Sleep until the input thread queues work, a worker's KV output arrives, or
        `IDLE_WAIT_S` passes: a spinning loop holds the GIL the input thread needs."""
        self._wake_event.clear()  # before the reads: a later put sets it again
        if self.input_queue.empty() and self.utility_queue.empty():
            self._wake_event.wait(IDLE_WAIT_S)

    def _postprocess(self, seqs, fwd_out, batch):
        if self._report_backlog:
            # Ahead of this step's outputs, which complete or release placements.
            flush_dp_reuse(self.scheduler, self.output_queue)
        # Pass stream_output_queue to postprocess for streaming callbacks
        finished_seqs = self.scheduler.postprocess(
            seqs,
            fwd_out,
            stream_output_queue=self.stream_output_queue,
            batch=batch,
        )

        # Send stream outputs to main process via output_queue
        try:
            while not self.stream_output_queue.empty():
                stream_outputs = self.stream_output_queue.get_nowait()
                # Send stream outputs as intermediate results
                self.output_queue.put_nowait(("STREAM", stream_outputs))
        except queue.Empty:
            pass

        if finished_seqs:
            self._release_request_resources(finished_seqs)
            self.output_queue.put_nowait(finished_seqs)
        # A chance for the sender before a switch interval (`yield_gil`).
        yield_gil()

    def has_pending_kv_work(self) -> bool:
        """True while KV transfer work outlives the scheduler queues.

        ``postprocess`` parks a finished request in ``deferred_free_blocks``
        and drops it from ``running`` in the same pass, so
        ``Scheduler.is_finished()`` reads "idle" while that request's RDMA
        send or offload save is still in flight. Every busy loop ORs this
        predicate in next to ``is_finished()``; without it the last request's
        completion signals are never polled, its deferred blocks are never
        freed, and its save is never reported.

        Every liveness condition lives here. The loops call this and nothing
        else, so a new kind of pending work only has to be added once.
        """
        if not self.kv_transfer_enabled:
            return False
        if getattr(self.scheduler, "deferred_free_blocks", None):
            return True
        # Unit-store twin of `deferred_free_blocks`: a state store handed to the
        # worker keeps its PAGE units pinned out of the KV pool until its report
        # settles them or the reclaim ages them out. Both exits run only from
        # `_poll_kv_transfer_progress`, so the loop must keep polling while a
        # pin is outstanding or the units leak until the abandon window. Guarded
        # for the scheduler doubles that implement only the connector surface.
        bm = getattr(self.scheduler, "block_manager", None)
        pending_pins = getattr(bm, "has_pending_state_store_pins", None)
        if pending_pins is not None and pending_pins():
            return True
        connector = getattr(self.scheduler, "kv_connector", None)
        if connector is None or not hasattr(connector, "has_pending_work"):
            return False
        return bool(connector.has_pending_work())

    def _advance_idle_kv_transfer(self, dispatch_new: bool = True) -> None:
        # No forward batch will run this tick, but offload load/save work may
        # still need to be dispatched or reported back to the scheduler.
        # `dispatch_new=False` on the shutdown drain: report in-flight work
        # back, but start no new transfers (see `_dispatch_idle_offload_work`);
        # with `ATOM_STORE_ASYNC_RENEW` the metadata build may still dispatch
        # the GET of a load parked on its lease renewal.
        now = time.monotonic()
        if now < self._next_idle_kv_drain:
            return
        self._next_idle_kv_drain = now + KV_IDLE_DRAIN_INTERVAL_S
        self._dispatch_idle_offload_work(dispatch_new=dispatch_new)
        self._poll_kv_transfer_progress()

    def _drain_kv_work_at_exit(self) -> None:
        """Give in-flight KV transfers a bounded window to report back.

        The loop exits as soon as its queues are empty, so a save dispatched
        by the final batch would otherwise be abandoned with its completion
        unrecorded and its blocks still deferred.

        Drains with `dispatch_new=False`: it must let already-dispatched
        transfers finish and report, but must not publish new state loads/stores.
        A fresh store dispatched here spills bytes nothing will read back, and --
        worse -- keeps `has_pending_kv_work()` True, so this very loop could
        manufacture its own work and never converge before the deadline. The
        one exception: with `ATOM_STORE_ASYNC_RENEW` the metadata build may
        dispatch the GET of a load already parked on its lease renewal.
        """
        if not self.kv_transfer_enabled:
            return
        deadline = time.monotonic() + KV_SHUTDOWN_DRAIN_TIMEOUT_S
        try:
            while self.has_pending_kv_work():
                if time.monotonic() >= deadline:
                    logger.warning(
                        "%s: KV transfer still pending after %.1fs, exiting anyway",
                        self.label,
                        KV_SHUTDOWN_DRAIN_TIMEOUT_S,
                    )
                    break
                self._advance_idle_kv_transfer(dispatch_new=False)
                time.sleep(KV_IDLE_DRAIN_INTERVAL_S)
        except Exception:
            logger.exception("KV transfer drain during shutdown failed")

    def _poll_kv_transfer_progress(self) -> bool:
        if not self.kv_transfer_enabled:
            return False
        kvoutput = self._collect_kv_transfer_progress()
        return kvoutput is not None and not kvoutput.is_empty()

    def _collect_kv_transfer_progress(self):
        """Apply the workers' completion answer if every rank has given it
        (and request the next); None while it is still out."""
        kvoutput = self.runner_mgr.call_func_with_aggregation("async_proc_aggregation")
        self.scheduler._update_from_kv_xfer_finished(kvoutput)
        # Reclaim any offload save whose completion report never came (LMCache
        # force-unpinned it upstream). Self-throttled, so calling it on every
        # poll is cheap; without it a stalled save hangs the engine forever.
        reconcile = getattr(self.scheduler, "_reconcile_stalled_deferred_saves", None)
        if callable(reconcile):
            reconcile()
        return kvoutput

    def _poll_dynamic_chunking_calibration(self) -> None:
        """Install a freshly calibrated chunk latency model, if one is ready.

        The workers time their own prefills, so this is one RPC round trip every
        `DYNAMIC_CHUNKING_POLL_STEPS` steps and nothing on the forward path.

        Called from the PP head's step loop rather than from here: dynamic
        chunking needs more than one stage, and every such deployment runs
        `PPEngineCoreProc`, whose head loop replaces `_process_engine_step`.
        Every other stage had the feature turned off during startup because it
        makes no chunking decisions.
        """
        if not self._dynamic_chunking_enabled:
            return
        self._dynamic_chunking_poll_countdown -= 1
        if self._dynamic_chunking_poll_countdown > 0:
            return
        self._dynamic_chunking_poll_countdown = DYNAMIC_CHUNKING_POLL_STEPS
        fit = self.runner_mgr.call_func("take_dynamic_chunking_fit", wait_out=True)
        coefficients = fit.get("coefficients") if fit else None
        if coefficients is None:
            if fit and fit.get("gave_up"):
                # The workers have stopped timing, so end the sweep too rather
                # than size every other request for a model that never lands.
                self._dynamic_chunking_enabled = False
                self.scheduler.abandon_chunk_latency_calibration()
            return
        # The workers stop timing prefills once they have answered with a fit, so
        # there is never a second one to collect - whether the scheduler takes
        # this model or rejects it as not worth acting on.
        self._dynamic_chunking_enabled = False
        try:
            predictor = ChunkSizePredictor.from_coefficients(coefficients)
        except (TypeError, ValueError):
            logger.exception(
                "%s: rejecting dynamic chunking coefficients %r",
                self.label,
                coefficients,
            )
            self.scheduler.abandon_chunk_latency_calibration()
            return
        self.scheduler.install_chunk_latency_model(predictor)

    def _dispatch_idle_offload_work(self, dispatch_new: bool = True) -> None:
        if not self.kv_transfer_enabled:
            return
        connector = getattr(self.scheduler, "kv_connector", None)
        if connector is None or not (
            connector.is_offload or getattr(connector, "is_producer", False)
        ):
            return
        # `dispatch_new=False` on the shutdown drain: publishing new state
        # loads/stores there hands the connector work whose bytes nothing will
        # read back, and -- worse -- each fresh store keeps `has_pending_kv_work`
        # True, so the drain loop that waits on it manufactures its own exit
        # condition and never converges. Still build/process the meta so
        # already-dispatched transfers finish and report (with
        # `ATOM_STORE_ASYNC_RENEW` that build may dispatch the GET of a load
        # parked on its lease renewal).
        if dispatch_new:
            publish_idle_state_work(self.scheduler)
        meta = connector.build_connector_meta()
        if not connector_metadata_has_work(meta):
            return
        self.runner_mgr.call_func("process_kvconnector_output", meta)

    def pull_and_process_input_queue(self):
        recv_reqs = []
        credit_updates = []
        while not self.input_queue.empty():
            seqs = self.input_queue.get_nowait()
            if (
                isinstance(seqs, tuple)
                and seqs[0] == EngineCoreRequestType.DP_PREFIX_CREDIT
            ):
                credit_updates.extend(seqs[1])
                continue
            for seq in seqs:
                if seq.status == SequenceStatus.EXIT_ENGINE:
                    logger.debug(f"{self.label}: input_queue get exit engine")
                    return True
                recv_reqs.append(seq)
        if len(recv_reqs) > 0:
            logger.debug(f"{self.label}: put {len(recv_reqs)} reqs to scheduler")
            self.scheduler.extend(recv_reqs)
            self._ingested_seqs += len(recv_reqs)
            if self._ends_new is not None:
                self._end_waiting(self._ends_new)
        self._apply_prefix_credit_updates(credit_updates)
        return False

    def _apply_prefix_credit_updates(self, credit_updates):
        """Apply credits and publish the same authoritative backlog snapshot."""
        if credit_updates:
            self.scheduler.correct_prefix_estimates(credit_updates)
            report = (self._ingested_seqs, prefill_backlog(self.scheduler))
            self.output_queue.put_nowait(("PREFILL_BACKLOG", (*report, credit_updates)))
            self._last_backlog_report = report

    # How often the backlog is recomputed: the walk runs on the engine thread
    # every DP rank waits for, and between two reports the CoreManager adds the
    # charges of the requests it sent since.
    BACKLOG_REPORT_INTERVAL_S = 0.01

    def _report_prefill_backlog(self, now: float) -> None:
        """Push (seqs ingested, prefill tokens still to compute) when it changed,
        at most every `BACKLOG_REPORT_INTERVAL_S`.

        For `share_cache` DP routing, which balances on what each rank really
        has left to prefill (`Scheduler.pending_prefill_tokens`). A running seq
        that has produced tokens is decoding and counts nothing; a preempted one
        waits to prefill again and counts what it must recompute.
        """
        if now < self._next_backlog_report:
            return
        self._next_backlog_report = now + self.BACKLOG_REPORT_INTERVAL_S
        backlog = prefill_backlog(self.scheduler)
        report = (self._ingested_seqs, backlog)
        if report != self._last_backlog_report:
            self._last_backlog_report = report
            self.output_queue.put_nowait(("PREFILL_BACKLOG", (*report, ())))

    def _offer_tier_lookups(self, reqs) -> None:
        """Let an offload connector start tier lookups for arrived requests.

        Runs on this IO thread, so a lookup is sent while the engine thread is
        still inside a forward instead of when it next schedules. Only a
        connector with a lookup thread defines `offer_lookups`.
        """
        connector = getattr(getattr(self, "scheduler", None), "kv_connector", None)
        offer = getattr(connector, "offer_lookups", None)
        if not callable(offer):
            return
        try:
            offer(reqs)
        except Exception:
            # The scheduler's own prefetch still sends these lookups.
            logger.warning(f"{self.label}: offering tier lookups failed", exc_info=True)

    def process_input_sockets(self, input_address: str, control_address: str):
        """Input IO thread, serving both the request and control sockets.

        Two sockets, one thread: requests arrive on ``input_address`` and
        control traffic (utility commands, abort, shutdown) on
        ``control_address``. The split exists on the sending side -- it lets
        CoreManager keep the request socket single-writer and therefore
        lock-free -- and both feed the same dispatch below.
        """
        with ExitStack() as stack, zmq.Context() as ctx:
            input_socket = stack.enter_context(
                make_zmq_socket(ctx, input_address, zmq.DEALER, bind=False)
            )
            control_socket = stack.enter_context(
                make_zmq_socket(ctx, control_address, zmq.DEALER, bind=False)
            )
            poller = zmq.Poller()
            # Send initial message on each socket - this is required
            # before the front-end ROUTER sockets can send messages
            # back to us.
            input_socket.send(b"")
            control_socket.send(b"")
            poller.register(input_socket, zmq.POLLIN)
            poller.register(control_socket, zmq.POLLIN)
            logger.debug(f"{self.label}: input and control sockets connected")
            alive = True

            while alive:
                for sock, _ in poller.poll():
                    # (RequestType, RequestData)
                    obj = sock.recv(copy=False)
                    received_at = time.perf_counter()
                    try:
                        # ADD may carry the seqs' shipped prompt chains third.
                        request_type, reqs, *chains = pickle.loads(obj)
                    except Exception:
                        # This thread is the only way requests reach the engine,
                        # so letting it die strands every later request: the
                        # busy loop keeps polling an empty input queue, the
                        # workers idle, and clients wait forever with no error
                        # on any log but this thread's own traceback. Drop the
                        # frame loudly and keep serving.
                        logger.exception(
                            f"{self.label}: dropping undecodable input frame "
                            f"({len(obj.bytes)} bytes)"
                        )
                        continue
                    if request_type == EngineCoreRequestType.ADD:
                        attach_shipped_chains(reqs, *chains)
                        tracing.enqueue_many(reqs, received_at=received_at)
                        for req in reqs:
                            SchedulerMetrics.enqueue(req, received_at=received_at)
                        # Counted where the frame is decoded, before the queue.
                        # Separates "the ADD never reached this process" from
                        # "it arrived and the busy loop never drained it" --
                        # the two look identical from the scheduler's side.
                        self._adds_received += len(reqs)
                        req_ids = [req.id for req in reqs]
                        logger.debug(
                            f"{self.label}: input get {request_type} {req_ids}"
                        )
                        self.input_queue.put_nowait(reqs)
                        self._wake_event.set()
                        self._offer_tier_lookups(reqs)
                    elif request_type == EngineCoreRequestType.DP_PREFIX_CREDIT:
                        self.input_queue.put_nowait((request_type, reqs))
                        self._wake_event.set()
                    elif request_type == EngineCoreRequestType.UTILITY:
                        cmd = reqs.get("cmd") if isinstance(reqs, dict) else None
                        logger.debug(f"{self.label}: input get UTILITY command: {cmd}")
                        self.utility_queue.put_nowait((cmd, reqs))
                        self._has_pending_utility = True
                        self._wake_event.set()
                    elif request_type == EngineCoreRequestType.SHUTDOWN:
                        logger.debug(f"{self.label}: input get {request_type}")
                        self.input_queue.put_nowait([get_exit_sequence()])
                        self._wake_event.set()
                        alive = False
                        reason = request_type
            logger.debug(f"{self.label}: input thread exit due to {reason}")

    def process_output_sockets(self, output_address: str):
        """Output socket IO thread."""
        with ExitStack() as stack, zmq.Context() as ctx:
            socket = stack.enter_context(
                make_zmq_socket(ctx, output_address, zmq.PUSH, linger=4000)
            )
            logger.debug(f"{self.label}: output socket connected")

            while True:
                item = self.output_queue.get()
                if isinstance(item, tuple) and item[0] == "STREAM":
                    # Send stream outputs
                    stream_outputs = item[1]
                    obj = pickle.dumps((EngineCoreRequestType.STREAM, stream_outputs))
                    socket.send(obj)
                    continue

                if isinstance(item, tuple) and item[0] == "READY":
                    # Send READY signal to indicate EngineCore is fully initialized
                    obj = pickle.dumps((EngineCoreRequestType.READY, item[1]))
                    socket.send(obj)
                    logger.debug(f"{self.label}: sent READY signal")
                    continue

                if isinstance(item, tuple) and item[0] == "METRICS":
                    obj = pickle.dumps((EngineCoreRequestType.METRICS, item[1]))
                    socket.send(obj)
                    continue

                if isinstance(item, tuple) and item[0] == "PREFILL_BACKLOG":
                    obj = pickle.dumps((EngineCoreRequestType.PREFILL_BACKLOG, item[1]))
                    socket.send(obj)
                    continue

                if isinstance(item, tuple) and item[0] == "DP_REUSE":
                    obj = pickle.dumps((EngineCoreRequestType.DP_REUSE, item[1]))
                    socket.send(obj)
                    continue

                if isinstance(item, tuple) and item[0] == "UTILITY_RESPONSE":
                    # Send utility command response back to CoreManager
                    response_data = item[1]
                    serialized_obj = pickle.dumps(
                        (EngineCoreRequestType.UTILITY_RESPONSE, response_data)
                    )
                    socket.send(serialized_obj)
                    continue

                # Regular finished sequences
                seqs = item
                valid_seqs = [
                    seq for seq in seqs if seq.status != SequenceStatus.EXIT_ENGINE
                ]
                num_valid = len(valid_seqs)
                if num_valid > 0:
                    obj = pickle.dumps((EngineCoreRequestType.ADD, valid_seqs))
                    socket.send(obj)
                    logger.info(f"{self.label}: output send {num_valid} reqs")
                if len(valid_seqs) != len(seqs):
                    socket.send(pickle.dumps((EngineCoreRequestType.SHUTDOWN, None)))
                    logger.debug(
                        f"{self.label}: output send {EngineCoreRequestType.SHUTDOWN}"
                    )
                    break


class DPEngineCoreProc(EngineCore):
    def __init__(self, config: Config, input_address: str, output_address: str):
        # self.dp_group = config.parallel_config.dp_group
        self.dp_rank = config.parallel_config.data_parallel_rank
        # self.dp_group = config.parallel_config.stateless_init_dp_group()
        super().__init__(config, input_address, output_address)
        self._shutting_down = False

        self._maybe_attach_prefill_delayer(config)
        # `share_cache` routing reads each rank's own prefill backlog.
        self._report_backlog = config.dp_load_balance == "share_cache"
        self._idle_when_blocked = self._resolve_idle_when_blocked(config)
        # Reduced by `_sync_dp_state`: some rank's vote hid unfinished work.
        self._dp_group_hidden_work = False
        # Reduced by `_sync_dp_state`: some rank of the group has a running decode.
        self.dp_group_decoding = False
        # The one `dp_sync` utility command this engine holds, as (id, cmd, args), until
        # every rank of the group holds it (`_sync_dp_state` says when). `_dp_expired_ids`:
        # recent commands the group found past their deadlines (a late copy of one is
        # answered with that, not held).
        self._dp_slot: tuple[int, str, dict] | None = None
        self._dp_expired_ids: deque[int] = deque(maxlen=64)

    def _maybe_attach_prefill_delayer(self, config: Config) -> None:
        """Attach the DP prefill delayer, when this engine has a scheduler.

        Override point, and the reason this is not just a call to
        `_init_prefill_delayer`: the two rapidserve engines answer it
        differently. Prefill declines outright (admission is decode's call);
        decode defers, because its scheduler does not exist until after the
        kvcache IPC import, and then re-enters this same method.

        `self.dp_group` may be None (dp_size == 1) and that is fine: the
        delayer documents a single-rank mode where it coalesces locally and
        skips the cross-rank all_reduce (prefill_delayer.py:19-24, :293).
        """
        self._attach_prefill_delayer(config, self.dp_group)

    def _resolve_idle_when_blocked(self, config: Config) -> bool:
        """`ATOM_DP_IDLE_WHEN_BLOCKED`: whether this rank reports work to its DP
        group only when a pass could produce a batch (`has_forward_work`).
        Defaults by P/D role (`dp_idle_when_blocked`). Off with a prefill
        delayer, whose cadence counts passes: it needs
        `ATOM_ENABLE_PREFILL_DELAYER=0`. The delayer is on by default with DP,
        so the role default alone stays quiet; only an explicit setting that
        the delayer overrides is warned about."""
        if not dp_idle_when_blocked(config):
            return False
        if self.scheduler is None:
            # Rapidserve decode: this runs inside super().__init__(), before the
            # kvcache IPC import builds the scheduler, and that scheduler is
            # then given a delayer outright. Answering from the absent one would
            # read as "no delayer" and turn this on against the rule below.
            return False
        if self.scheduler.prefill_delayer is not None:
            if envs.ATOM_DP_IDLE_WHEN_BLOCKED is not None:
                logger.warning(
                    "%s: ATOM_DP_IDLE_WHEN_BLOCKED ignored with the prefill "
                    "delayer on (set ATOM_ENABLE_PREFILL_DELAYER=0)",
                    self.label,
                )
            return False
        logger.info("%s: ATOM_DP_IDLE_WHEN_BLOCKED on", self.label)
        return True

    def _init_data_parallel(self, config: Config):
        dp_rank = config.parallel_config.data_parallel_rank
        dp_size = config.parallel_config.data_parallel_size
        local_dp_rank = config.parallel_config.data_parallel_rank_local

        if dp_size <= 1:
            # Symmetric rapidserve runs a single decode engine, which inherits
            # this class only so the DP=N case can reuse the lockstep. With one
            # rank there is no group to form and no peer to stay in step with.
            self.dp_rank = dp_rank or 0
            self.dp_group = None
            return

        # Read below the early return, not above it: a non-DP launch leaves the
        # DP-only fields unset, and nothing on the dp_size <= 1 path may depend
        # on them.
        local_dp_size = config.parallel_config.data_parallel_size_local

        assert dp_size > 1
        assert local_dp_rank is not None
        # Two independent bounds. The old chained form (local <= global) held
        # only by coincidence on one node: the second node of a 2x4 run has
        # local ranks 0..3 against global ranks 4..7.
        assert 0 <= dp_rank < dp_size, f"dp_rank={dp_rank} outside [0,{dp_size})"
        assert (
            0 <= local_dp_rank < local_dp_size
        ), f"local_dp_rank={local_dp_rank} outside [0,{local_dp_size})"

        self.dp_rank = dp_rank
        self.dp_group = config.parallel_config.stateless_init_dp_group()
        # NOTE: PrefillDelayer attachment lives in __init__ (after
        # super().__init__ creates self.scheduler) — not here. This
        # function runs during super().__init__, before self.scheduler
        # exists.

    def exit(self):
        super().exit()
        if dp_group := getattr(self, "dp_group", None):
            stateless_destroy_torch_distributed_process_group(dp_group)

    def hold_group_command(self, cmd: str, args: object) -> bool:
        if not (isinstance(args, dict) and args.get("dp_sync")):
            return False
        # Held until every rank of the DP group holds it, then run by all in
        # the same round (`_sync_dp_state`). One at a time (`CoreManager`), so
        # a slot suffices: a command it still holds has been given up by its
        # caller. The id is the same on every engine.
        dp_id = int(args["request_id"][:15], 16) or 1
        if dp_id in self._dp_expired_ids:
            # A late copy of a command the group gave up: not held, and answered as the
            # ranks that held it answered, so the caller hears from every engine that
            # nothing ran instead of waiting for this one.
            self._answer_dp_expired(cmd, args)
        else:
            self._dp_slot = (dp_id, cmd, args)
        return True

    def _answer_dp_expired(self, cmd: str, args: dict) -> None:
        # Straight to the output queue, with the command's own id: this may run inside
        # `hold_round`, while the handler of another command is answering.
        error = TimeoutError(
            "the DP engines did not all have the dp_sync command by its "
            "deadline; none of them ran it"
        )
        self.output_queue.put_nowait(
            (
                "UTILITY_RESPONSE",
                {
                    **EngineUtilityHandler._error_reply(cmd, error),
                    "request_id": args["request_id"],
                },
            )
        )

    def hold_round(self) -> None:
        # A peer reads its utility command only after the state sync it is
        # in, which waits for this rank's. Pass `ready=False` so this rank
        # votes `ready_id=0` and no peer in `busy_loop` starts a `dp_sync`
        # command while this rank cannot execute it.
        self._sync_dp_state(False, False, True, ready=False)
        super().hold_round()

    def busy_loop(self):
        shutdown = False
        # Set once the group agreed to shut down: ATOM_DP_IDLE_WHEN_BLOCKED's
        # narrower vote no longer applies (see the exit below), on every rank.
        draining = False
        metrics_interval = envs.ATOM_METRICS_UPDATE_INTERVAL_S
        next_metrics_push = 0.0
        try:
            interval = self._validate_dp_sync_interval(envs.ATOM_DP_SYNC_INTERVAL)
            # Interval 1 syncs every round, as on main: no gate.
            gate = DPSyncGate(interval) if interval > 1 else None
            while True:
                sync_now = gate is None or gate.should_sync()
                if sync_now:
                    # Utility commands can hold the engine (offload, weight
                    # sync, pause). Applying them only on rounds that sync lets
                    # every rank see a hold before its next forward.
                    self.utility_handler.process_queue(self.utility_queue, self)
                now = time.monotonic()
                if now >= next_metrics_push:
                    next_metrics_push = now + metrics_interval
                    self.utility_handler.push_metrics()
                self.scheduler.heartbeat_throughput(now)
                shutdown = shutdown or self.pull_and_process_input_queue()
                if self._report_backlog:
                    self._report_prefill_backlog(time.monotonic())
                local_held = (
                    self._is_rl_weights_offloaded
                    or self._weight_sync_fenced
                    or self._generation_paused
                )
                idle_when_blocked = self._idle_when_blocked and not draining
                # MAX-reduced: one held rank holds every rank of the group, so
                # their forwards stay paired.
                if sync_now:
                    # This rank's vote. By default any unfinished state,
                    # `deferred_free_blocks` included, so a group whose only
                    # work is waiting runs DP dummy forwards back to back. With
                    # ATOM_DP_IDLE_WHEN_BLOCKED only what a pass could forward
                    # (`has_forward_work`); the idle drain below advances the
                    # rest. Only on rounds that sync, so a skipped round sends
                    # no lookups and starts no defer windows.
                    if not idle_when_blocked:
                        local_unfinished = (
                            not self.scheduler.is_finished() and not local_held
                        )
                        local_hidden = False
                    elif local_held:
                        # Held first: a held rank runs no pass, so it must not
                        # send lookups or start their defer windows.
                        local_unfinished = local_hidden = False
                    else:
                        local_unfinished = self.scheduler.has_forward_work()
                        # Work this narrower vote hides (blocked requests,
                        # deferred frees), reduced with the vote; see the
                        # shutdown exit below.
                        local_hidden = (
                            not local_unfinished and not self.scheduler.is_finished()
                        )
                    (
                        global_has_unfinished,
                        global_shutdown,
                        global_held,
                        command_due,
                    ) = self._sync_dp_state(
                        local_unfinished, shutdown, local_held, local_hidden
                    )
                    if gate is not None:
                        gate.synced(global_has_unfinished, global_shutdown, global_held)
                    if command_due:
                        # Every rank holds this command: all run it now through
                        # the normal utility dispatch path, paired, held or not.
                        # Continue so the next round re-votes with any state
                        # change the command made.
                        _, cmd, args = self._dp_slot
                        self._dp_slot = None
                        self.utility_handler.dispatch_command(cmd, args, self)
                        continue
                else:
                    # The last sync found unfinished work in the group: stay
                    # paired, including a dummy on ranks with no local work.
                    global_has_unfinished, global_shutdown, global_held = (
                        True,
                        False,
                        False,
                    )

                if global_shutdown and not global_has_unfinished:
                    if self._dp_group_hidden_work:
                        # Some rank's blocked request or deferred free voted
                        # "no work": every rank votes as with the flag off from
                        # here, so they settle before the exit as they do off.
                        # A reduced value, so all ranks switch on this pass
                        # whatever their own setting.
                        draining = True
                        continue
                    logger.info(
                        f"{self.label}: All DP ranks agreed to shutdown, exiting busy_loop"
                    )
                    break

                if global_held:
                    # Already engine-wide, which is what `note_idle` wants.
                    self.scheduler.engine_stats.note_idle(now)
                    self._report_held_kv_work()
                    time.sleep(0.01)
                    continue

                if not global_has_unfinished:
                    # Global, not local: a locally idle rank reaching the pair
                    # below is running a dummy for its peers, which is work.
                    self.scheduler.engine_stats.note_idle(now)
                    if self.scheduler.prefill_delayer is not None:
                        self.scheduler.prefill_delayer.notify_idle()
                    # The PAGE checkpoint copies the last batch issued complete
                    # in the next `schedule()`, which an idle pass never runs:
                    # finish them here, before the drain publishes state work,
                    # so they turn READY (reusable, evictable, storable to the
                    # CPU tier) instead of staying COPYING with their pins
                    # (`BlockManager.complete_previous_checkpoint_batch`).
                    #
                    # Guarded because a rapidserve `PrefillExecutor` owns no
                    # BlockManager -- decode holds the pool, and the images this
                    # settles are reserved and scattered on that side -- so this
                    # rank has nothing to finish.
                    if self.scheduler.block_manager is not None:
                        self.scheduler.block_manager.complete_previous_checkpoint_batch()
                    blocked = idle_when_blocked and bool(self.scheduler.waiting)
                    if self.has_pending_kv_work() or blocked:
                        # Local RPCs only. Anything that reaches schedule()
                        # would run the delayer's cross-DP all_reduce off
                        # lockstep, so the idle drain must stay off that path.
                        # A request blocked on its tier load is waiting too:
                        # the poll is what settles it.
                        self._advance_idle_kv_transfer()
                    if blocked:
                        time.sleep(BLOCKED_IDLE_SLEEP_S)
                    continue

                self.scheduler.engine_stats.note_busy(now)
                executed = self._process_engine_step()
                if not executed:
                    # Timestamped rather than logged, because this runs on most
                    # idle iterations and bracketing it would flood the log. A
                    # hang here is invisible from anywhere else: the call is the
                    # last statement of the iteration, so a dummy forward that
                    # never returns stops the loop before it can come back
                    # around to `pull_and_process_input_queue`, and the symptom
                    # surfaces as requests sitting in the input queue with no
                    # error on any log. One rank is enough to drag the whole
                    # group in -- `_sync_dp_state` above makes every rank take
                    # this branch as soon as any one of them has work. A
                    # monitor reports the timestamp when it stops moving.
                    self._dummy_inflight_since = time.monotonic()
                    self._execute_dummy_batch()
                    self._dummy_inflight_since = None
                    self._dummy_seq += 1

                # After the pair, so the idle rank's dummy counts too: that is
                # what keeps every rank's step number equal. See `bump_step`.
                self.scheduler.engine_stats.bump_step()
                if gate is not None:
                    gate.busy_round_done()
        finally:
            try:
                # Isolate the final publish so a publisher hiccup cannot skip
                # shutdown_kv_events() (which closes the sender thread/socket).
                self._drain_kv_work_at_exit()
                try:
                    self.scheduler.publish_kv_events()
                except Exception:
                    logger.exception("KV event publish during DP shutdown failed")
                self.scheduler.shutdown_kv_events()
                self.scheduler.close_kv_connector()
            finally:
                tracing.shutdown()

    def _validate_dp_sync_interval(self, interval: int | None) -> int:
        """Reject different sync cadences before any rank enters the busy loop.

        One MAX reduction gives both bounds. Every rank sees the same mismatch
        and raises, rather than pairing a state collective with a peer's model
        collective on the first skipped round. A peer lost here shuts the loop
        down as `_sync_dp_state` does.
        """
        # Packed capped, so any int fits the int64 payload; past the cap is invalid.
        value = 0 if interval is None else min(interval, MAX_DP_SYNC_INTERVAL + 1)
        try:
            highest, neg_lowest, invalid = group_max_each(
                (value, -value, int(interval is None or value > MAX_DP_SYNC_INTERVAL)),
                self.dp_group,
            )
        except RuntimeError as e:
            logger.warning(f"{self.label}: DP sync interval agreement failed: {e}")
            self._shutting_down = True
            return 1
        if invalid:
            raise ValueError(
                f"ATOM_DP_SYNC_INTERVAL must be an integer up to {MAX_DP_SYNC_INTERVAL} "
                "on every DP rank; at least one rank has an invalid value"
            )
        if highest != -neg_lowest:
            raise ValueError(
                "ATOM_DP_SYNC_INTERVAL must match on every DP rank; "
                f"got values from {-neg_lowest} to {highest}"
            )
        return value

    def _execute_dummy_batch(self):
        fwd_start = time.monotonic()
        fwd_out = self.runner_mgr.call_func(
            "dummy_execution", self._dummy_cu_fraction(), wait_out=True
        )
        # The dummy is paired with the peers' forwards: its wall time is the
        # group's step, which is what a step hook measures against.
        for hook in self.step_hooks:
            hook.on_forward_done(time.monotonic() - fwd_start)
        if self.scheduler.running:
            # The tokens this rank's last real step sampled come back with this
            # forward (deferred output), and land like any step's.
            self._postprocess((), fwd_out, None)

    def _dummy_cu_fraction(self) -> float | None:
        """CU split the dummy must run on, to meet its peers where they are.

        None here, and for every engine that does not mask. RapidServe
        overrides: its dummy shares one MoE all-to-all with ranks running real,
        possibly masked, forwards, and a masked stream is not the same place to
        meet as an unmasked one.
        """
        return None

    def _sync_dp_state(
        self,
        local_has_unfinished: bool,
        local_shutdown: bool = False,
        local_held: bool = False,
        local_hidden: bool = False,
        *,
        ready: bool = True,
    ) -> tuple[bool, bool, bool, bool]:
        """MAX-reduce this rank's flags over the DP group. `local_hidden`
        (ATOM_DP_IDLE_WHEN_BLOCKED: unfinished work the vote left out) is
        reduced too, into `_dp_group_hidden_work`; every rank sends it, so the
        collective is the same whatever each rank's setting. So is whether
        this rank has a running decode (`Scheduler.has_running_decode`), into
        `dp_group_decoding`: some rank of the group decodes, so anything that
        delays this rank's next forward delays those decodes at the collective
        too (a step hook reads it). Kept until the next sync.

        The held `dp_sync` command rides the same all-reduce as ``(ready_id, -ready_id,
        expired)`` where ``ready_id`` is the command id if this rank holds it and
        ``ready`` is True (False in ``hold_round``), else ``0``: it is due (the fourth
        result) when ``head > 0`` and ``head == -neg_head``, i.e. every rank is ready
        with the same command. ``expired`` is the id of a command past its deadline on
        this rank's clock; the reduced value is the group's verdict, read alike by
        every rank, so the command fails on all of them and runs on none. Returns
        ``(unfinished, shutdown, held, command_due)``."""
        local_decoding = self.scheduler.has_running_decode()
        self._dp_group_hidden_work = local_hidden
        self.dp_group_decoding = local_decoding
        if self._shutting_down:
            return local_has_unfinished, True, local_held, False

        slot = self._dp_slot
        dp_id = slot[0] if slot else 0
        ready_id = dp_id if (slot is not None and ready) else 0
        try:
            state_tensor = torch.tensor(
                [
                    int(local_has_unfinished),
                    int(local_shutdown),
                    int(local_held),
                    int(local_hidden),
                    int(local_decoding),
                    ready_id,
                    -ready_id,
                    dp_id if slot and time.time() >= slot[2]["deadline"] else 0,
                ],
                dtype=torch.int64,
                device="cpu",
            )
            torch.distributed.all_reduce(
                state_tensor, op=torch.distributed.ReduceOp.MAX, group=self.dp_group
            )
            # One decode for the flags and the dp_sync command.
            (
                unfinished,
                shutdown,
                held,
                hidden,
                decoding,
                head,
                neg_head,
                expired,
            ) = state_tensor.tolist()
            self._dp_group_hidden_work = hidden == 1
            self.dp_group_decoding = decoding == 1
            due = False
            if expired:
                if expired not in self._dp_expired_ids:
                    self._dp_expired_ids.append(expired)
                if dp_id == expired:
                    self._dp_slot = None
                    self._answer_dp_expired(slot[1], slot[2])
            else:
                due = head > 0 and head == -neg_head
            return unfinished == 1, shutdown == 1, held == 1, due
        except RuntimeError as e:
            logger.warning(f"{self.label}: _sync_dp_state failed: {e}")
            self._shutting_down = True
            return local_has_unfinished, True, local_held, False


# ---------------------------------------------------------------------------
# Disaggregated prefill/decode engine cores
# ---------------------------------------------------------------------------


# Scheduler-side dimensions that get_num_blocks() derives in the process that
# owns the KV memory. Under intra-GPU disagg that is prefill only, so these ride
# the kvcache bootstrap bundle to decode, which applies them before building its
# BlockManager. Add here whenever get_num_blocks() starts feeding another value
# into config for the scheduler.
#
# These used to be four plain ints — `per_req_cache_equiv_blocks`,
# `num_per_req_cache_groups`, `num_swa_blocks`, `swa_window_size`. None of them
# survived #1771/#2147: their successor is the per-class entry table, which
# `BlockManager` reads as `pool_entries` / `pool_entries_per_req`. The rename
# went unnoticed here because both ends defaulted to 0, so the bundle kept
# shipping four keys that no longer existed and decode kept applying zeros —
# which reads as "this model has no per-request state" rather than as an error.
# Hence no defaults below: a key that stops existing must break the bootstrap,
# not quietly disable the state pool.
_SCHED_DIM_KEYS = (
    "pool_entries",
    "pool_entries_per_req",
    "pool_plan",
)


class PrefillEngineCore(DPEngineCoreProc):
    """Disaggregated prefill instance. Executes; does not schedule.

    Responsibilities:
    - Receives `PrefillBatchMsg` from DecodeEngineCore over a direct ZMQ PULL
      socket (disagg_d2p_addr) — decode has already chosen the sequences, the
      chunk widths and the checkpoint rungs, because it owns the BlockManager
      and this process owns nothing to decide with.
    - Runs the forward (enforce_eager=True, no CUDA graphs) on a dedicated CUDA
      stream. `prefill_forward` is a blocking `wait_out=True` RPC that ends in
      `stream.synchronize()`, so by the time it returns the whole batch's KV
      writes have retired — which is what lets a single `PrefillBatchDone`
      stand for every sequence in it.
    - Imports the KV cache tensor from decode via CUDA IPC at startup so that
      its forward pass writes directly into decode's GPU buffer.
    - Samples the first token and proposes drafts, both of which ride back in
      the batch result; it keeps no generated tokens of its own.
    """

    # Its own `_process_engine_step_inner` runs no step hooks.
    runs_step_hooks = False

    @property
    def _dp_lockstep(self) -> bool:
        return getattr(self, "dp_group", None) is not None

    def busy_loop(self):
        # DP=N: DPEngineCoreProc's loop, which keeps every rank issuing a
        # forward (real or dummy) so the MoE collectives always match. Under the
        # paired topology there are N prefill processes sharing one DP group, so
        # a rank with nothing to prefill must still take part.
        # DP=1 (symmetric rapidserve): nothing to synchronise, plain loop.
        if self._dp_lockstep:
            return DPEngineCoreProc.busy_loop(self)
        return EngineCore.busy_loop(self)

    def _maybe_attach_prefill_delayer(self, config: Config) -> None:
        """No-op: under rapidserve the delayer lives on the DECODE side.

        There is exactly ONE prefill gate now and it is decode's, because
        decode is what builds the batch. It also has every input this side
        lacks: real KV usage, a real decode batch to hide the hold behind, and
        the queue of requests not yet admitted. See
        `DecodeScheduler.build_prefill_batch`.
        """
        return

    def __init__(self, config: Config, input_address: str, output_address: str):

        # Force eager mode — no CUDA graph capture on the prefill side.
        config.enforce_eager = True

        # This process's own slice of the per-pair channels. Prefill rank k and
        # decode rank k share a GPU and talk only to each other — the IPC
        # handles are valid nowhere else — so each list is narrowed to one entry
        # and the loops below stay single-element fan-outs.
        self._pair_rank = config.disagg_decode_rank
        # Batches this process has resolved onto its own sequences and run.
        # Reported by the monitor: a queue that never drains says either the
        # step that would drain it is not running, or a batch names a sequence
        # whose ADD never arrived.
        self._batches_applied = 0
        # CU split every prefill rank runs on this step, real batch or dummy.
        # See `_sync_prefill_cu_fraction`.
        self._group_cu_fraction: float | None = None
        k = self._pair_rank
        # PULL: PrefillBatchMsg from THIS pair's decode rank only.
        self._disagg_d2p_addr = config.disagg_d2p_addrs[k]
        self._disagg_p2d_addrs = config.disagg_p2d_addrs[k : k + 1]
        self._disagg_weight_ipc_addrs = config.disagg_weight_ipc_addrs[k : k + 1]
        self._disagg_weight_ack_addrs = config.disagg_weight_ack_addrs[k : k + 1]
        self._disagg_kvcache_ipc_addrs = config.disagg_kvcache_ipc_addrs[k : k + 1]
        self._num_decode_ranks = 1

        # ZMQ context for disagg sockets (separate from the main engine sockets).
        self._disagg_ctx = zmq.Context()

        # Store config reference so _send_ready_signal can read num_kvcache_blocks
        # after EngineCore.__init__ sets it.
        self._config = config

        super().__init__(config, input_address, output_address)
        # Replace the base Scheduler created by EngineCore.__init__ with
        # PrefillExecutor, which has no BlockManager and schedules nothing --
        # it holds this process's sequences and runs the batches decode plans.
        # The base Scheduler may have started a KV event publisher with bound
        # sockets; prefill never publishes, so release it instead of leaking a
        # thread and an endpoint for the life of the process.
        if self.scheduler is not None:
            self.scheduler.shutdown_kv_events()
        self.scheduler = PrefillExecutor(config)
        self.utility_handler.scheduler = self.scheduler

    def _post_model_load_hook(self):
        """Round 1 bootstrap: export weights → send to decode → wait for ACK.

        Called after model is loaded but before get_num_blocks/allocate_kv_cache.
        Decode receives the handles, imports them, frees its own copy, and sends
        an ACK.  Only after the ACK does prefill proceed to measure free GPU memory
        and allocate KV cache — ensuring decode's weight tensors are already freed
        so prefill sees the full available memory budget.
        """
        logger.info("PrefillEngineCore: exporting weight IPC handles...")
        weight_handles = self.runner_mgr.call_func(
            "export_model_weight_ipc_handles", wait_out=True
        )
        weight_payload = pickle.dumps(weight_handles)
        logger.info(
            f"PrefillEngineCore: sending weight handles ({len(weight_payload)} bytes)..."
        )
        # Every decode rank gets the SAME payload — it holds one handle-file path
        # per prefill TP rank, and decode rank k picks out paths[k] itself.
        socks = []
        for addr in self._disagg_weight_ipc_addrs:
            s = self._disagg_ctx.socket(zmq.PUSH)
            s.bind(addr)
            s.send(weight_payload)
            socks.append(s)
        logger.info(
            f"PrefillEngineCore: weight handles sent to {len(socks)} decode "
            f"rank(s), waiting for ACKs..."
        )
        # Wait for ALL of them before returning: the ACK means that rank has
        # freed its own weight copy, and KV sizing below measures free VRAM.
        for addr in self._disagg_weight_ack_addrs:
            with self._disagg_ctx.socket(zmq.PULL) as ack_sock:
                ack_sock.connect(addr)
                ack_sock.recv()
        for s in socks:
            s.close()
        logger.info(
            "PrefillEngineCore: all weight ACKs received — decode weights freed"
        )

    def _send_ready_signal(self):
        """Round 2 bootstrap: export kvcache handle → send to decode → emit READY."""
        logger.info("PrefillEngineCore: exporting kvcache IPC handle...")
        kvcache_args = self.runner_mgr.call_func(
            "export_kv_cache_ipc_handle", wait_out=True
        )
        kvcache_bundle = pickle.dumps(
            {
                "kvcache_args": kvcache_args,
                "num_kvcache_blocks": self._config.num_kvcache_blocks,
                # Scheduler-side dims that get_num_blocks() derives HERE, in the
                # prefill process, from its memory profile. Decode's
                # get_num_blocks() short-circuits (it owns no KV memory), so
                # without these its BlockManager comes up with
                # `num_state_slots=0` and `can_allocate()` refuses every
                # sequence of a stateful model (DeepSeek-V4 → "Cannot allocate
                # prefill"). Both processes must agree on them: decode hands out
                # the indices prefill writes into.
                #
                # No getattr default — see _SCHED_DIM_KEYS. EngineCore.__init__
                # sets both from `block_info` before this runs, so a missing one
                # is a bug worth the AttributeError.
                **{k: getattr(self._config, k) for k in _SCHED_DIM_KEYS},
                # The transfer kind and, for a COPY backend, the PAGE checkpoint
                # geometry. Decode builds its own from its short-circuited
                # get_num_blocks, which knows the kind but never sized a pool
                # and so carries no `checkpoint_spec`; prefill's is the complete
                # one, and `StateRuntime.from_wire` re-validates that the
                # layout ids agree on the way in.
                "state_runtime": self.state_runtime.to_wire(),
            }
        )
        logger.info(
            f"PrefillEngineCore: sending kvcache bundle ({len(kvcache_bundle)} bytes)..."
        )
        # Keep sockets alive on self until exit() so linger doesn't block shutdown.
        self._bootstrap_push_socks = []
        for addr in self._disagg_kvcache_ipc_addrs:
            s = self._disagg_ctx.socket(zmq.PUSH)
            s.bind(addr)
            s.send(kvcache_bundle)
            self._bootstrap_push_socks.append(s)
        logger.info(
            f"PrefillEngineCore: kvcache bundle sent to "
            f"{len(self._bootstrap_push_socks)} decode rank(s)"
        )
        super()._send_ready_signal()

    def _init_disagg(self):
        """Start runtime coordination sockets and threads.

        Called from run_engine() after super().__init__().  The kvcache+weight
        bootstrap was already sent inside _send_ready_signal(), so _init_disagg
        only needs to set up the PrefillBatchMsg/PrefillBatchDone channel.
        """
        # # --- Create pool of CU-masked CUDA streams for prefill ---
        logger.info("PrefillEngineCore: creating prefill stream pool...")
        self.runner_mgr.call_func("create_prefill_stream_pool", wait_out=True)
        logger.info("PrefillEngineCore: prefill stream pool created")

        # --- Open one PUSH socket per decode rank for PrefillBatchDone ---
        # Prefill connects (not binds) so decode's PULL bind is ready first,
        # preventing messages from being dropped before decode connects.
        # Exactly one entry: the decode rank paired with this process.
        self._p2d_socks = []
        for addr in self._disagg_p2d_addrs:
            s = self._disagg_ctx.socket(zmq.PUSH)
            s.connect(addr)
            self._p2d_socks.append(s)

        # --- Start thread to receive PrefillBatchMsg from decode ---
        # Prefill binds so decode's PUSH connect finds a ready socket.
        self._batch_sock = self._disagg_ctx.socket(zmq.PULL)
        self._batch_sock.bind(self._disagg_d2p_addr)
        self._batch_thread = threading.Thread(
            target=self._recv_prefill_batches,
            daemon=True,
            name="PrefillEngineCore-BatchRecv",
        )
        self._batch_thread.start()
        # Reports on a timer rather than on arrival: the receive thread blocks
        # in recv() between batches, so an arrival-triggered report only ever
        # samples the instant a batch lands, when a stall is least visible.
        self._batch_monitor_thread = threading.Thread(
            target=self._monitor_prefill_backlog,
            daemon=True,
            name="PrefillEngineCore-BatchMonitor",
        )
        self._batch_monitor_thread.start()

    def _monitor_prefill_backlog(self):
        """Report undrained prefill batches on a timer, forever.

        Diagnostic for a prefill that never runs. `_process_engine_step_inner` -- the
        only consumer of the batch queue -- is reachable solely from
        `DPEngineCoreProc.busy_loop`, which skips it whenever `_sync_dp_state`
        reports the whole group idle. A batch that arrives but can never be
        resolved (its sequence's ADD never landed) therefore keeps this rank
        claiming work while nothing drains it, and nothing else would say so.
        This thread sits outside that gate.

        It matters more than it used to. Decode keeps ONE batch outstanding, so
        a batch that cannot be resolved does not hold up one request -- it
        holds up the whole pair, and decode will not plan another until this
        one reports back.

        Steady state readings, once the burst has settled:
          backlog>0, waiting=0  -> batches arrive, the ADD does not
          backlog>0, waiting>0  -> both arrived; the stall is downstream
          backlog=0, waiting>0  -> batches were applied; stall is in the
                                   worker RPC
        """
        while True:
            time.sleep(_PREFILL_BACKLOG_LOG_INTERVAL_S)
            sched = self.scheduler
            if sched is None:
                continue
            backlog = sched.pending_batch_count
            waiting_q = list(getattr(sched, "waiting", ()))
            running_q = list(getattr(sched, "running", ()))
            waiting = len(waiting_q)
            running = len(running_q)
            # An in-flight dummy counts as something to say even with nothing
            # owed: a forward stuck before the first request would otherwise
            # look identical to a genuinely idle engine.
            if (
                not backlog
                and not waiting
                and not running
                and self._dummy_inflight_since is None
            ):
                continue  # genuinely idle: nothing owed, nothing to say
            # A dummy forward in flight for longer than one report interval is
            # not slow, it is stuck: this is an empty batch, not real work.
            since = self._dummy_inflight_since
            stuck_for = f"{time.monotonic() - since:.1f}s" if since is not None else "-"
            logger.info(
                "PrefillEngineCore[pair %d]: batch backlog=%d | waiting=%d "
                "running=%d | applied=%d | adds_received=%d queued=%d | "
                "dummy_done=%d dummy_inflight=%s | waiting%s running%s",
                self._pair_rank,
                backlog,
                waiting,
                running,
                self._batches_applied,
                self._adds_received,
                self.input_queue.qsize(),
                self._dummy_seq,
                stuck_for,
                _describe_prefill_queue(waiting_q),
                _describe_prefill_queue(running_q),
            )

    def _recv_prefill_batches(self):
        """Background thread: pulls PrefillBatchMsg messages from decode."""
        from atom.model_engine.disagg_types import DisaggMsgType

        sock = self._batch_sock
        while True:
            try:
                raw = sock.recv()
            except zmq.error.ContextTerminated:
                break
            msg_type, payload = pickle.loads(raw)
            if msg_type == DisaggMsgType.PREFILL_BATCH:
                # Onto the executor, not a queue of our own: `is_finished()`
                # reads it, and that is what `_sync_dp_state` all-reduces to
                # decide whether this rank needs a dummy forward at all.
                self.scheduler.enqueue_batch(payload)
            elif msg_type == DisaggMsgType.ABORT:
                # Decode has given up on this request; drop our copy so this
                # rank can go idle. `drop` takes the executor's own lock -- the
                # queue it edits is the one `apply_batch` reads.
                self.scheduler.drop(payload)

    def _sync_prefill_cu_fraction(self, mine: float | None) -> float | None:
        """The CU split EVERY prefill rank runs this step on, real or dummy.

        The prefill ranks share one MoE all-to-all per step, so they must all
        enter it on the same stream. A fraction reaches this process inside a
        `PrefillBatchMsg`, and a rank with no batch has no message -- so a rank
        that has drained its queue would dummy on full CUs while its peers ran
        masked. Eight ranks, five on CUs [0,128) and three on [0,256): the
        group hung for six minutes with `dummy_inflight=356s` on exactly the
        three that had run out of work.

        MAX over the group, so a single rank with a masked batch pulls
        everyone onto that mask. Encoded as thousandths because the buffer is
        integral; 0 means no mask.

        MUST be called on every prefill rank on every tick that reaches
        `_process_engine_step_inner`, BEFORE any per-rank early return -- the same
        rule the decode group's reduction follows, and for the same reason:
        gloo matches collectives by arrival order, so a rank that skips this
        pairs its next `_sync_dp_state` against a peer's reduction here.

        Fail-open to no mask: an unmasked group is slower than a masked one,
        never wedged.
        """
        if not self._dp_lockstep:
            return mine
        buf = torch.tensor(
            [0 if mine is None else round(mine * 1000)],
            dtype=torch.int64,
            device="cpu",
        )
        try:
            torch.distributed.all_reduce(
                buf, op=torch.distributed.ReduceOp.MAX, group=self.dp_group
            )
        except RuntimeError as e:
            logger.warning(
                "%s: prefill CU-fraction all_reduce failed (%s); running "
                "unmasked this step",
                self.label,
                e,
            )
            return None
        thousandths = int(buf.item())
        return thousandths / 1000 if thousandths else None

    def _dummy_cu_fraction(self) -> float | None:
        """What the ranks running real work this step agreed on."""
        return self._group_cu_fraction

    def _process_engine_step_inner(self):
        from atom.model_engine.disagg_types import (
            DisaggMsgType,
            PrefillBatchDone,
            PrefillChunkResult,
        )

        # Take at most one batch per tick, and leave it queued if it cannot be
        # resolved yet: a batch may name a sequence whose ADD has not arrived,
        # because the manager sends decode's copy of a request first and decode
        # can plan a batch before this process has drained its own input queue.
        msg = self.scheduler.peek_batch()
        # UNCONDITIONAL, and BEFORE the returns below: a cross-DP collective on
        # the same gloo group as `_sync_dp_state`, which matches by arrival
        # order rather than by tag. It is also what a dummy needs -- the
        # branch right under this one -- so it could not sit any lower anyway.
        self._group_cu_fraction = self._sync_prefill_cu_fraction(
            msg.cu_stream_fraction if msg is not None else None
        )
        if msg is None:
            # Reached only when ANOTHER rank has a batch and this one does not:
            # `is_finished()` reports the batch queue, so a tick where every
            # rank is empty is skipped by `busy_loop` before it gets here.
            # Returning False then earns a `_execute_dummy_batch`, which is
            # exactly right -- it matches the MoE collective the ranks holding
            # a batch are about to enter.
            return False

        applied = self.scheduler.apply_batch(msg)
        if applied is None:
            # Sequences not here yet; retry next tick. The monitor thread is
            # what makes a batch that never resolves visible.
            return False
        # `seqs` alongside the batch, as `schedule()` used to return it:
        # `ScheduledBatch` consumes the mapping in `__init__` to derive
        # `req_ids` and the per-seq arrays and keeps none of it, so the reply
        # loop and the retirement below need their own reference.
        scheduled_batch, seqs = applied
        # The group's answer, not this batch's own. They agree whenever every
        # rank dispatched; when they do not, a peer's dummy is pinned to this
        # mask and this forward must be too.
        scheduled_batch.cu_stream_fraction = self._group_cu_fraction
        self.scheduler.drop_batch(msg)
        self._batches_applied += 1

        self.scheduler.metrics.record_forward(scheduled_batch, seqs)
        t0 = time.perf_counter()
        sampled_token_ids, draft_token_ids = self.runner_mgr.call_func(
            "prefill_forward", scheduled_batch, wait_out=True
        )
        iter_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            f"prefill batch {msg.batch_id} {iter_ms:.2f}ms | "
            f"reqs={scheduled_batch.total_seqs_num} | "
            f"tokens={scheduled_batch.total_tokens_num}"
        )

        # ONE reply for the whole batch. `prefill_forward` is synchronous and
        # ends in `stream.synchronize()`, so every sequence's KV has retired by
        # the time this is built -- the guarantee is batch-granular, and so is
        # the message. Decode also cannot dispatch again until it has the whole
        # batch back, so a per-sequence reply would only be reassembled.
        results = []
        for i, chunk in enumerate(msg.chunks):
            token_id = int(sampled_token_ids[i]) if i < len(sampled_token_ids) else -1
            results.append(
                PrefillChunkResult(
                    seq_id=chunk.seq_id,
                    prefill_pos=chunk.start + chunk.num_tokens,
                    sampled_token_id=token_id,
                    # Empty when no drafter ran here; decode substitutes
                    # placeholders.
                    draft_token_ids=(
                        [int(d) for d in draft_token_ids[i]]
                        if i < len(draft_token_ids)
                        else []
                    ),
                    is_final=chunk.is_final_chunk,
                )
            )
        # One socket: this prefill process serves exactly one decode rank.
        self._p2d_socks[0].send(
            pickle.dumps(
                (
                    DisaggMsgType.PREFILL_BATCH_DONE,
                    PrefillBatchDone(batch_id=msg.batch_id, results=results),
                )
            )
        )

        self.scheduler.retire_batch(seqs)
        return True

    @staticmethod
    def run_engine(config: Config, input_address: str, output_address: str):
        EngineCore._setup_engine_process("PrefillEngineCore")
        engine = None
        try:
            engine = PrefillEngineCore(config, input_address, output_address)
            engine._init_disagg()
            engine.busy_loop()
        except Exception:
            logger.exception("PrefillEngineCore.run_engine failed")
            raise
        finally:
            if engine is not None:
                engine.exit()

    def exit(self):
        super().exit()
        try:
            for s in getattr(self, "_bootstrap_push_socks", []):
                s.close(linger=0)
        except Exception:
            logger.debug("bootstrap socket close failed", exc_info=True)
        try:
            self._disagg_ctx.destroy(linger=0)
        except Exception:
            logger.debug("disagg context destroy failed", exc_info=True)


class DecodeEngineCore(DPEngineCoreProc):
    """Disaggregated decode instance.

    Inherits DPEngineCoreProc for the lockstep busy loop. Under a paired
    topology the N decode ranks form a DP group whose MoE all_gather /
    reduce_scatter (moe.py:362) is a COLLECTIVE — every rank must execute a
    forward on every step or the ones that do will block forever on the ones
    that do not. That is precisely what happens while draining: ranks run out of
    sequences at different times, and without the `has_unfinished` all-reduce
    plus `_execute_dummy_batch` the still-busy ranks hang and their in-flight
    requests are never completed.

    Degrades cleanly to the plain EngineCore loop at dp_size == 1 (symmetric
    rapidserve), where there is no peer to stay in step with.

    Responsibilities:
    - Owns the BlockManager and the KV cache tensor.
    - Schedules BOTH halves of the pair. Each tick it plans a prefill batch
      (allocating blocks, sizing chunks, choosing checkpoint rungs) and ships
      it, then schedules its own decode batch, so the two forwards overlap.
    - PrefillBatchDone moves finished sequences into the running queue and
      mid-prompt ones back into the queue the next batch draws from.
    - Exports the kv_cache IPC handle to prefill at startup.
    - Runs normal CUDA-graph-accelerated decode.
    """

    # Its own step runs no step hooks.
    runs_step_hooks = False

    def _maybe_attach_prefill_delayer(self, config: Config) -> None:
        """Deferred, not skipped.

        This runs inside super().__init__(), before decode has a scheduler —
        it defers creation until the kvcache IPC import has set
        num_kvcache_blocks (BlockManager asserts num_blocks > 0). The real
        attach happens right after DecodeScheduler is built; see the call in
        the kvcache bootstrap.
        """
        return

    @property
    def _dp_lockstep(self) -> bool:
        return getattr(self, "dp_group", None) is not None

    def busy_loop(self):
        # DP=N: DPEngineCoreProc's loop, which keeps every rank issuing a
        # forward (real or dummy) so the MoE collectives always match.
        # DP=1: nothing to synchronise, so take the plain loop.
        if self._dp_lockstep:
            return DPEngineCoreProc.busy_loop(self)
        return EngineCore.busy_loop(self)

    def __init__(self, config: Config, input_address: str, output_address: str):
        # This rank's own slice of the per-decode-rank channels. Under DP decode
        # rank k lives on GPU k and bootstraps against the prefill TP rank on the
        # same GPU — the IPC handles are only valid there.
        self._decode_rank = config.disagg_decode_rank
        # CU split the next dispatched batch will carry; see
        # `_process_engine_step_inner`.
        self._next_cu_fraction: float | None = None
        k = self._decode_rank
        # PUSH: PrefillBatchMsg to THIS pair's prefill rank only.
        self._disagg_d2p_addr = config.disagg_d2p_addrs[k]
        self._disagg_p2d_addr = config.disagg_p2d_addrs[k]  # PULL: batch done
        self._disagg_weight_ipc_addr = config.disagg_weight_ipc_addrs[k]
        self._disagg_weight_ack_addr = config.disagg_weight_ack_addrs[k]
        self._disagg_kvcache_ipc_addr = config.disagg_kvcache_ipc_addrs[k]

        # Regime-gated profiler window; see `_maybe_profile_window`. Read ONCE
        # here rather than per tick: it saves an os.getenv on the hot loop, and
        # more importantly it pins every decode rank to the same settings for
        # the life of the process, which is what keeps their windows aligned.
        self._rs_prof_regime = envs.ATOM_RS_PROFILE_REGIME
        self._rs_prof_iters = envs.ATOM_RS_PROFILE_ITERS
        self._rs_prof_skip = envs.ATOM_RS_PROFILE_SKIP
        self._rs_prof_max_windows = envs.ATOM_RS_PROFILE_WINDOWS
        # None = not armed. Otherwise: steps left in the open window.
        self._rs_prof_left: int | None = None
        self._rs_prof_warm = 0  # consecutive matching ticks while unarmed
        self._rs_prof_done = 0  # steps captured in the open window
        self._rs_prof_windows = 0  # windows completed
        # Per-regime tally within the open window. Reported at CLOSE, which is
        # how an `any` run shows at a glance whether it sampled both sides --
        # `solo=20 overlap=0` means widen ATOM_RS_PROFILE_ITERS, and is
        # otherwise indistinguishable from a trace that captured both.
        self._rs_prof_mix = {"solo": 0, "overlap": 0}
        # Falsy, not `is None`: the field comes from ATOM_TORCH_PROFILER_DIR,
        # which yields "" when the variable is set but empty.
        if self._rs_prof_regime is not None and not config.torch_profiler_dir:
            logger.warning(
                "ATOM_RS_PROFILE_REGIME=%s is set but --torch-profiler-dir is "
                "not; start_profiler no-ops without a trace dir, so the gate "
                "would open and close windows that write nothing. Disabling it.",
                self._rs_prof_regime,
            )
            self._rs_prof_regime = None
        # Last time an armed-but-unopened gate explained itself. 0.0 so the
        # first stall reports immediately rather than 10s in.
        self._rs_prof_last_report = 0.0
        if self._rs_prof_regime is not None:
            # Proof the env var reached THIS process. Without it, a gate that
            # never fires is indistinguishable from one that was never armed,
            # and both produce the same empty trace directory.
            logger.info(
                "[rs-prof] armed: mode=%s iters=%d skip=%d windows=%d dir=%s",
                self._rs_prof_regime,
                self._rs_prof_iters,
                self._rs_prof_skip,
                self._rs_prof_max_windows,
                config.torch_profiler_dir,
            )

        self._disagg_ctx = zmq.Context()

        # Store config so we can read/update num_kvcache_blocks after import.
        self._config = config

        # Suppress _send_ready_signal during super().__init__() — we send the
        # real READY only after kvcache IPC import and cudagraph capture.
        self._ready_deferred = True
        super().__init__(config, input_address, output_address)
        self._ready_deferred = False

        # --- Round 2: receive kvcache bundle from prefill ---
        logger.info("DecodeEngineCore: waiting for kvcache bundle from prefill...")
        with self._disagg_ctx.socket(zmq.PULL) as sock:
            sock.connect(self._disagg_kvcache_ipc_addr)
            raw = sock.recv()
        bundle = pickle.loads(raw)
        num_kvcache_blocks = bundle["num_kvcache_blocks"]
        # Checked here, before anything reads the bundle, rather than beside the
        # application further down: the runners are handed this sizing first,
        # and a short bundle should say so instead of surfacing as a KeyError
        # inside an IPC import.
        missing = [_k for _k in (*_SCHED_DIM_KEYS, "state_runtime") if _k not in bundle]
        if missing:
            raise RuntimeError(
                f"kvcache bundle from prefill is missing {missing}; prefill and "
                "decode disagree on what the bootstrap carries. Both processes "
                "must run the same ATOM revision."
            )
        logger.info(
            f"DecodeEngineCore: received kvcache bundle ({num_kvcache_blocks} blocks)"
        )

        # --- Import kvcache — sets self.kv_cache + binds to attention modules ---
        #
        # The sizing travels as arguments, not on `config`: the runners are
        # separate processes, so the `_SCHED_DIM_KEYS` applied to this process's
        # config below never reaches them. Read straight off the bundle here for
        # the same reason the application below cannot be hoisted — it has to
        # happen in both places, and this is the one that has to happen first.
        self.runner_mgr.call_func(
            "import_kv_cache_ipc_handle",
            bundle["kvcache_args"],
            num_kvcache_blocks,
            bundle["pool_plan"],
            bundle["state_runtime"],
            wait_out=True,
        )
        logger.info("DecodeEngineCore: kvcache IPC import complete")

        # --- Capture CUDA graphs now that kvcache is real ---
        config.num_kvcache_blocks = num_kvcache_blocks

        if not config.enforce_eager:
            cap_cost, decode_sizes, _ = self.runner_mgr.call_func(
                "capture_cudagraph", wait_out=True
            )
            logger.info(
                f"DecodeEngineCore: cudagraph capture{decode_sizes} cost: "
                f"{cap_cost:.2f}s"
            )

        # Apply prefill's scheduler dims BEFORE building DecodeScheduler — its
        # BlockManager reads them at construction (the state slot free list is
        # sized from `pool_entries`). Without them every allocate fails.
        #
        # Presence was demanded when the bundle arrived; this is the half that
        # has to happen in THIS process, after the runners got their own copy
        # as arguments.
        for _k in _SCHED_DIM_KEYS:
            setattr(config, _k, bundle[_k])
        # Prefill's is the one with a checkpoint_spec; see the send side.
        self.state_runtime = StateRuntime.from_wire(bundle["state_runtime"])
        logger.info(
            "DecodeEngineCore: scheduler dims from prefill: "
            + ", ".join(f"{k}={bundle[k]}" for k in _SCHED_DIM_KEYS)
            + f", state_transfer={self.state_runtime.transfer.kind}"
        )

        # --- Create DecodeScheduler now that num_kvcache_blocks is set ---
        self.scheduler = DecodeScheduler(
            config,
            state_runtime=self.state_runtime,
        )
        # The block pool exists only now, so the freeze inside
        # `super().__init__()` ran before there was one to take. Safe to repeat:
        # `_ready_deferred` held READY back, so nothing has been admitted yet
        # and `gc.freeze()` is additive.
        self._freeze_after_startup()

        # EngineUtilityHandler was built in super().__init__() with scheduler=None
        # (decode defers scheduler creation); wire the real one in for MTP stats.
        self.utility_handler.scheduler = self.scheduler
        # Now that the scheduler exists, attach the prefill delayer. It gates
        # DecodeScheduler.build_prefill_batch -- the single prefill gate, now
        # that decode is what builds the batch -- so KV blocks are not pinned
        # for a prefill that is not worth running yet, and every decode rank
        # dispatches in the same tick.
        #
        # Reaches past this class's own override, which exists only to DEFER
        # the attach out of super().__init__(). The base implementation is what
        # actually builds the delayer.
        DPEngineCoreProc._maybe_attach_prefill_delayer(self, config)

        # --- Now truly ready ---
        super()._send_ready_signal()
        logger.info("DecodeEngineCore: fully initialized and ready")

    def _post_model_load_hook(self):
        """Round 1 bootstrap: receive weight IPC handles from prefill, import them,
        free decode's own weight copy, then send ACK so prefill can proceed to
        allocate KV cache with the full GPU memory budget.
        """
        logger.info("DecodeEngineCore: waiting for weight IPC handles from prefill...")
        with self._disagg_ctx.socket(zmq.PULL) as w_sock:
            w_sock.connect(self._disagg_weight_ipc_addr)
            raw = w_sock.recv()
        weight_handles = pickle.loads(raw)
        logger.info(
            f"DecodeEngineCore: received weight handles ({len(weight_handles)} params), importing..."
        )
        self.runner_mgr.call_func(
            "import_model_weight_ipc_handles", weight_handles, wait_out=True
        )
        # Give the GPU allocator a moment to reclaim the freed weight memory
        # before prefill measures free VRAM for KV cache sizing.  Without this,
        # the freed pages may not yet be visible and prefill can OOM on alloc.

        time.sleep(2)
        logger.info(
            "DecodeEngineCore: weight import complete, sending ACK to prefill..."
        )
        with self._disagg_ctx.socket(zmq.PUSH) as ack_sock:
            ack_sock.bind(self._disagg_weight_ack_addr)
            ack_sock.send(b"ok")
        logger.info("DecodeEngineCore: weight ACK sent")

    def _send_ready_signal(self):
        """No-op during super().__init__(): READY is deferred until after IPC import."""
        if getattr(self, "_ready_deferred", False):
            return
        super()._send_ready_signal()

    def _init_disagg(self):
        """Start runtime coordination sockets and threads.

        Called from run_engine() after __init__().  The kvcache+weight bootstrap
        was already handled in __init__(), so _init_disagg only sets up the
        PrefillBatchMsg/PrefillBatchDone channel.
        """
        # Create pool of CU-masked CUDA streams for decode forward passes.
        self.runner_mgr.call_func("create_decode_stream_pool", wait_out=True)

        # Decode PUSH connects to prefill's bound PULL (d2p channel).
        self._d2p_sock = self._disagg_ctx.socket(zmq.PUSH)
        self._d2p_sock.connect(self._disagg_d2p_addr)

        # Decode PULL binds so prefill's connecting PUSH finds a ready socket (p2d channel).
        self._p2d_recv_sock = self._disagg_ctx.socket(zmq.PULL)
        self._p2d_recv_sock.bind(self._disagg_p2d_addr)

        # Start thread to receive PrefillBatchDone from prefill.
        self._prefill_done_thread = threading.Thread(
            target=self._recv_prefill_batch_done,
            daemon=True,
            name="DecodeEngineCore-BatchDoneRecv",
        )
        self._prefill_done_thread.start()

    def _recv_prefill_batch_done(self):
        """Background thread: receives PrefillBatchDone messages from prefill.

        Hands the message straight to the scheduler's queue and does nothing
        else. Applying a completion publishes block hashes and settles
        checkpoint records, both of which mutate structures the engine thread
        is simultaneously allocating out of in `build_prefill_batch` -- so the
        work belongs on that thread, in `drain_prefill_completions`.
        """
        from atom.model_engine.disagg_types import DisaggMsgType

        sock = self._p2d_recv_sock
        while True:
            try:
                raw = sock.recv()
            except zmq.error.ContextTerminated:
                break
            msg_type, payload = pickle.loads(raw)
            if msg_type != DisaggMsgType.PREFILL_BATCH_DONE:
                continue
            self.scheduler.on_prefill_batch_done(payload)
            logger.info(
                "DecodeEngineCore: prefill batch %s done (%d chunk(s))",
                payload.batch_id,
                len(payload.results),
            )

    def _flush_state_maintenance(self):
        """Run this pass's queued state moves now, and wait for them.

        The normal path lets `StateMaintenanceOps` ride the ScheduledBatch and
        executes them in `build()`, on the same stream as the forward that
        reads them. Under rapidserve an admission's restore has no such
        forward on this side: the request's next forward is prefill's. So the
        ops are drained here and executed against the shared per-request pool,
        and this side blocks until the copy has landed.

        Only reached when the pair shares that pool — otherwise
        `_bind_kv_cache_to_modules` refused at startup and there are no
        checkpoints to restore.

        Draining here is also what keeps the batch path correct: ops taken now
        are not taken again by `schedule()`, so no copy runs twice.
        """
        bm = getattr(self.scheduler, "block_manager", None)
        if bm is None:
            return
        ops = bm.take_state_maintenance_ops()
        if ops.empty:
            return
        logger.debug(
            "DecodeEngineCore: flushing state maintenance "
            "(%d relocations, %d stores, %d restores)",
            len(ops.relocations),
            len(ops.checkpoint_stores),
            len(ops.checkpoint_restores),
        )
        self.runner_mgr.call_func("flush_state_maintenance", ops, wait_out=True)

    def _send_prefill_batch(self, msg) -> None:
        """Ship one planned batch to this pair's prefill process."""
        from atom.model_engine.disagg_types import DisaggMsgType

        self._d2p_sock.send(pickle.dumps((DisaggMsgType.PREFILL_BATCH, msg)))
        logger.info(
            "DecodeEngineCore: prefill batch %s dispatched (%d chunk(s), " "%d tokens)",
            msg.batch_id,
            len(msg.chunks),
            sum(c.num_tokens for c in msg.chunks),
        )

    def _send_prefill_abort(self, seq_id: int) -> None:
        """Tell prefill to forget a request decode has abandoned.

        Without it prefill keeps the `Sequence` in its queues forever, and
        `is_finished()` reads off those queues -- so the rank never reports
        idle and the whole prefill DP group keeps stepping, running a dummy
        forward per tick for work that no longer exists.
        """
        from atom.model_engine.disagg_types import DisaggMsgType

        self._d2p_sock.send(pickle.dumps((DisaggMsgType.ABORT, seq_id)))

    def pull_and_process_input_queue(self):
        """Override: add new sequences to the waiting queue.

        Scheduling them is `_process_engine_step_inner`'s job, not this one's."""
        exiting = False
        recv_reqs = []
        while not self.input_queue.empty():
            seqs = self.input_queue.get_nowait()
            for seq in seqs:
                if seq.status == SequenceStatus.EXIT_ENGINE:
                    exiting = True
                    continue
                recv_reqs.append(seq)
        if recv_reqs:
            self.scheduler.extend(recv_reqs)
        # Admission happens in _process_engine_step_inner, NOT here. busy_loop calls
        # this method unconditionally every iteration, so ticking the delayer
        # from here spun every decode rank through a cross-DP all_reduce at full
        # speed on an idle server — 150k decisions in three minutes, all
        # fire_vacuous, starving the process of everything else.
        return exiting

    def _dummy_cu_fraction(self) -> float | None:
        """Whatever this rank's real decode batch would have run on.

        The decode ranks share an MoE all-to-all exactly as the prefill ranks
        do, and a rank with no decode batch still enters it with a dummy. Left
        at the base None, that dummy meets peers' masked batches on full CUs --
        the same divergence that hung the prefill group for six minutes, just
        on the other side of the pair.

        Uniform by construction: `cu_fraction` is set from `group_busy` and
        `_next_cu_fraction`, both derived from the one reduction, so every
        decode rank holds the same value on the same tick.
        """
        return self.scheduler.cu_fraction

    def _sync_decode_group_state(self) -> DecodeGroupState:
        """One reduction carrying everything the whole decode group must agree on.

        Reduced with MAX, not SUM. The two flags are 0/1 "any" predicates, for
        which `SUM > 0` and `MAX > 0` are identical, and the two counts want
        the largest rank's value rather than a total -- so one op serves all
        four and the group still needs only one collective per tick.
        `_sync_dp_state` already reduces this group with `ReduceOp.MAX`.

        ``group_busy`` -- ANY rank still holds a prefill batch. While that is
        true no rank may dispatch, so the pair's prefill ranks all receive
        their next batch on the same tick and forward together.

        That lockstep is the whole point. The prefill DP group runs one forward
        per step and its MoE all-to-all spans every rank, so a rank without a
        batch does not idle -- it runs a dummy and BLOCKS inside the collective
        until its peers finish their real forwards. The dummy is one sequence
        of ``mtp_k + 1`` tokens; its cost is the wait, not the compute.
        Dispatching independently therefore does not overlap anything, it just
        splits the group: measured on an agentic warmup, only 4.05 of 8 ranks
        started a real forward per step, 5 occurrences out of 356 had all
        eight, and prefill ran at 51% occupancy with one ~1.8s dummy per real
        1.9s chunk.

        Holding a free rank until its peers finish costs nothing it was not
        already paying at that collective.

        Skipping the delayer while busy also keeps its coalescing episode
        alive: a busy rank reports ``prefillable=False``, so with every rank
        busy the delayer short-circuits on ``n_prefillable == 0``, which RESETS
        ``_hold_ticks`` / ``_stall_count`` rather than holding. Measured on a
        670k-token warmup: 58% of 5000 decisions were that vacuous reset, and
        ``ttft_max_ticks`` was consequently never once reached.

        ``any_decode_work`` -- some rank has a decode batch to run, so every
        rank owes the group a forward, real or dummy. See `has_decode_work()`
        for why that question is `running` OR `prefill_done`: `_schedule()`
        promotes before it decides, and asking `running` alone stranded every
        finished request.

        BOTH are group decisions and both MUST be, because the things they
        gate are collectives. "Busy" and "has decode work" are per-rank
        conditions; acting on them locally is how a rank skips a reduction its
        peers entered, and gloo matches collectives by arrival order rather
        than by tag -- so the skipper pairs its next `_sync_dp_state` (3 int64)
        against a peer's 8-int64 delayer reduction and the group wedges.

        MUST itself be called on every decode rank on every tick that reaches
        `_process_engine_step_inner`, and BEFORE any per-rank early return in it --
        it is subject to the same rule it exists to enforce.

        `max_decode_tokens` and `max_prefill_pending` are the CU split's two
        operands. They are reduced rather than read locally because the two
        halves of a pair take COMPLEMENTARY masks off one fraction -- prefill
        CUs `[0, split)`, decode `[split, total)` -- so every rank has to reach
        the same number or the masks overlap and decode runs on prefill's CUs.
        Deriving the split from reduced values alone is what makes that
        agreement structural rather than hoped for.

        Fail-open on a collective error, as `_sync_dp_state` does: no skip,
        assume work exists, and no mask. That leaves every rank on exactly the
        path it took before this method existed.
        """
        busy = self.scheduler.prefill_batch_inflight
        work = self.scheduler.has_decode_work()
        decode_tokens = self.scheduler.decode_tokens_estimate()
        prefill_pending = self.scheduler.prefill_pending_estimate()
        # The straggler cap's row rides THIS reduction, not the delayer's.
        # The delayer's tick is reached only when every rank is free
        # (`build_prefill_batch` returns on `skip_delayer` first), which is
        # exactly when no rank has prefill in flight -- so a row carried there
        # is all zeros by construction and no straggler can ever be picked.
        # This reduction has no such hole: it is documented as running on
        # every tick before any early return, for the same lockstep reason.
        #
        # One-hot, and MAX is the right op for it despite being a row: each
        # slot has exactly one non-zero contributor, so MAX and SUM agree, and
        # reusing the existing op keeps this to one collective a tick.
        cap_on = bool(envs.ATOM_RS_PREFILL_STRAGGLER_DECODE_CAP)
        if not self._dp_lockstep:
            # Same rule at dp_size 1, where "the group" is this rank alone.
            return DecodeGroupState(
                busy, self._will_forward(work, busy), decode_tokens, prefill_pending
            )
        # `self.dp_group.rank()` / `.size()`, NOT `torch.distributed.get_rank
        # (group=...)`: this group is stateless and there is no DEFAULT process
        # group behind it, which those helpers look up first -- "Default
        # process group has not been initialized", on the first tick, on every
        # decode rank. `PrefillDelayer` documents the same trap. The
        # `all_reduce` below takes the group explicitly and is unaffected.
        row = [0] * (self.dp_group.size() if cap_on else 0)
        if cap_on:
            row[self.dp_group.rank()] = self.scheduler.inflight_prefill_tokens
        buf = torch.tensor(
            [1 if busy else 0, 1 if work else 0, decode_tokens, prefill_pending, *row],
            dtype=torch.int64,
            device="cpu",
        )
        try:
            torch.distributed.all_reduce(
                buf, op=torch.distributed.ReduceOp.MAX, group=self.dp_group
            )
        except RuntimeError as e:
            logger.warning(
                "%s: decode-group all_reduce failed (%s); not skipping the "
                "delayer, assuming decode work exists, and masking no CUs",
                self.label,
                e,
            )
            return DecodeGroupState(False, True, 0, 0)
        values = [int(v) for v in buf.tolist()]
        any_busy, any_work, max_decode, max_prefill = values[:4]
        return DecodeGroupState(
            any_busy > 0,
            self._will_forward(any_work > 0, any_busy > 0),
            max_decode,
            max_prefill,
            tuple(values[4:]),
        )

    @staticmethod
    def _will_forward(any_work: bool, any_busy: bool) -> bool:
        """Whether the group runs a decode forward at all this tick.

        Normally "some rank has decode work": a rank without a batch of its
        own still owes the group a DUMMY forward, because the MoE collective
        inside it spans every rank.

        Under the serialisation diagnostic there is no such debt. Suppressing
        the batch alone would leave this True and every rank would forward a
        dummy on every suppressed tick -- work the non-rapidserve baseline it
        is being compared against never does, which would bias the very
        measurement the diagnostic exists to make. So the suppression is
        folded in HERE, where it reaches the group's forward decision too.

        A pure function of two ALREADY-REDUCED values, so every rank computes
        the same answer off the same vector and no second collective is
        needed to agree on it.
        """
        if envs.ATOM_RS_NO_DECODE_DURING_PREFILL and any_busy:
            return False
        return any_work

    def _report_profile_stall(self, regime: str, group_will_forward: bool) -> None:
        """Say, on a timer, why an armed gate has not opened a window yet.

        A gate that never opens writes nothing, and an empty trace directory
        is the same artifact you get when the env var never reached this
        process. Two very different fixes, one indistinguishable symptom --
        so the gate reports the condition it is stuck on rather than waiting
        in silence.

        Timer rather than per-tick: this is the common case while a workload
        warms up, and a per-tick line would bury the log it is meant to help
        with. Pure logging -- no RPC, no collective -- so ranks drifting a few
        milliseconds apart on it costs nothing.
        """
        now = time.monotonic()
        if now - self._rs_prof_last_report < _RS_PROF_STALL_LOG_INTERVAL_S:
            return
        self._rs_prof_last_report = now
        if not group_will_forward:
            why = (
                "no decode rank has decode work -- every request is likely "
                "mid-prefill, so there is no decode step to capture"
            )
        else:
            why = f"group is {regime!r}, waiting for {self._rs_prof_regime!r}"
        logger.info(
            "[rs-prof] armed (mode=%s) but no window yet: %s", self._rs_prof_regime, why
        )

    def _maybe_profile_window(self, group_busy: bool, group_will_forward: bool) -> None:
        """Open/close a short profiler window over consecutive decode steps.

        A rapidserve decode step runs either SOLO -- no rank in the decode
        group is mid-prefill -- or OVERLAPPED with a prefill forward on the
        same GPUs. Comparing the two is the reason to profile this engine, and
        a whole-benchmark trace mixes them past reading. This captures
        `ATOM_RS_PROFILE_ITERS` steps into one named trace and then gets out
        of the way.

        Under `any` -- the mode to prefer -- it captures a run of CONSECUTIVE
        steps whatever each one overlapped, and the per-step `ov=` label
        separates them afterwards. That is not merely more convenient than two
        runs, it is more correct: one window holds one server state, one
        request mix and one KV pressure, so the two regimes differ in the
        thing being measured and nothing else. Two runs are two workloads
        sharing a command line. It also cannot come back empty the way a
        single-regime window can when that regime never arrives.

        Under `solo` / `overlap` it additionally filters, and closes early if
        the regime flips -- for when an uninterrupted stretch of one regime is
        specifically what is wanted.

        Keyed on `group_busy`, which `_sync_decode_group_state` ALL-REDUCED
        and which is therefore identical on every decode rank this tick. That
        is what makes it safe rather than merely convenient: the counters are
        per-rank, but every input driving them is group-wide, so all ranks
        open and close on the SAME tick. A rank that opened a window alone
        would run a blocking worker RPC its peers did not and stall them at
        the next MoE collective -- the same failure mode as a rank skipping a
        reduction, arriving by a different road.

        MUST therefore be called on every decode rank on every tick that
        reaches `_process_engine_step_inner`, BEFORE any early return in it -- the
        same rule the two reductions above it follow.

        Only REAL decode steps carry the matching `ov=` label: a DP-sync dummy
        is built by `_execute_dummy_batch` in the base class, which stamps
        nothing, so dummies inside the window are labelled `dummy_decode[...]`
        with no `ov=` field. They are still in the trace, and under rapidserve
        there are many of them.

        ONE STEP PER SOLO->OVERLAP TRANSITION IS BORDERLINE: the tick that
        DISPATCHES a prefill batch still reduces `busy=False` -- the batch has
        not left yet, which is the same reason decode runs unmasked for that
        one step (see `_process_engine_step_inner`) -- so it is stamped `ov=0` while
        prefill is starting up beside it. In the trace it is the last `ov=0`
        step before each `ov=1` run. Drop those when reading; under `any`
        there is one per transition rather than one per window.

        Deliberately not fixed by consulting `build_prefill_batch`'s return:
        that is a PER-RANK decision, and a gate keyed on anything per-rank is
        the desync this method is built to avoid.
        """
        if self._rs_prof_regime is None:
            return
        regime = "overlap" if group_busy else "solo"
        # `any` matches both, so the flip-close below never fires for it --
        # which is the whole point: the window spans the transitions and the
        # `ov=` labels sort the steps out afterwards.
        wanted = self._rs_prof_regime in ("any", regime)

        if self._rs_prof_left is None:
            # Not armed. Require a run of matching ticks before opening. In a
            # FILTERED mode that waits for a settled regime rather than the
            # one tick it happened to flip; under `any`, where every regime
            # matches, it waits for decode to be settled instead -- `skip`
            # consecutive ticks on which the group actually had work.
            #
            # `group_will_forward` is required too, and it is not redundant.
            # The regime says what the GPU is shared with; it says nothing
            # about whether decode has anything to run. Under a prefill-heavy
            # phase every request is mid-prefill and every decode rank sits at
            # `Running: 0` -- the pathology `_sync_decode_group_state`
            # documents -- so an `overlap` window keyed on the regime alone
            # opens over genuine idle. Measured: a window that stayed open
            # 32.9 ms across all 8 ranks and captured one
            # `hipDeviceSynchronize`, no forward at all.
            if not wanted or not group_will_forward:
                self._rs_prof_warm = 0
                self._report_profile_stall(regime, group_will_forward)
                return
            self._rs_prof_warm += 1
            if self._rs_prof_warm <= self._rs_prof_skip:
                return
            # The configured MODE, not this tick's regime: an `any` window
            # spans both, and naming it `rs_solo_...` because it happened to
            # open on a solo tick would mislabel the file it produces.
            name = f"rs_{self._rs_prof_regime}_dp{self._decode_rank}"
            self.runner_mgr.call_func("start_profiler", name, wait_out=True)
            # What `_handle_start_profile` does on the HTTP path, which this
            # gate deliberately bypasses. It is the only thing `profile_active`
            # gates (`compute_detailed_aggregates`), and without it a decode
            # step inside the window carries no `sk=` -- so the two regimes
            # could not be compared at matched CONTEXT, only at matched batch.
            self.scheduler.profile_active = True
            # This tick's forward is the window's first step, so the budget
            # left after it is one less than the total.
            self._rs_prof_left = self._rs_prof_iters - 1
            self._rs_prof_done = 1
            self._rs_prof_mix = {"solo": 0, "overlap": 0}
            self._rs_prof_mix[regime] = 1
            logger.info(
                "[rs-prof] window OPEN mode=%s first_step=%s iters=%d trace=%s",
                self._rs_prof_regime,
                regime,
                self._rs_prof_iters,
                name,
            )
            return

        # Armed. Close on budget, or -- in a FILTERED mode only -- the moment
        # the regime flips: a prefill batch landing mid-window is exactly the
        # contamination to keep out of a `solo` trace, and the symmetric case
        # out of an `overlap` one. Under `any`, `wanted` is always True, so a
        # transition is captured rather than fled from.
        if not wanted or self._rs_prof_left <= 0:
            self.runner_mgr.call_func("stop_profiler", wait_out=True)
            self.scheduler.profile_active = False
            self._rs_prof_windows += 1
            logger.info(
                "[rs-prof] window CLOSE mode=%s captured=%d/%d "
                "(solo=%d overlap=%d) reason=%s",
                self._rs_prof_regime,
                self._rs_prof_done,
                self._rs_prof_iters,
                self._rs_prof_mix["solo"],
                self._rs_prof_mix["overlap"],
                "budget" if self._rs_prof_left <= 0 else f"regime->{regime}",
            )
            self._rs_prof_left = None
            self._rs_prof_warm = 0
            self._rs_prof_done = 0
            if self._rs_prof_windows >= self._rs_prof_max_windows:
                logger.info(
                    "[rs-prof] %d window(s) captured; gate disarmed for the "
                    "life of this process",
                    self._rs_prof_windows,
                )
                self._rs_prof_regime = None
            return

        if not group_will_forward:
            # The window stays OPEN but this tick buys nothing: no rank is
            # decoding, so there is no step to capture. Spending budget on it
            # is how a 20-step window ends up holding three steps and a long
            # flat gap. Not a close, because the regime has not changed and
            # decode usually comes back within a tick or two.
            return

        self._rs_prof_left -= 1
        self._rs_prof_done += 1
        self._rs_prof_mix[regime] += 1

    def _process_engine_step_inner(self):
        """Schedule BOTH halves of the pair: prefill first, then decode.

        Prefill is dispatched before this process runs its own forward, so the
        two overlap on separate GPU streams -- which is the point of putting
        them on one device in the first place.
        """
        # Completions first: a batch that has retired frees the in-flight slot,
        # so this tick can plan the next one instead of waiting a tick for it.
        # On the engine thread, because applying a completion publishes block
        # hashes and settles checkpoint records against the same block pool
        # `build_prefill_batch` is about to allocate from.
        self.scheduler.drain_prefill_completions()
        if self.scheduler.pending_aborts:
            with self.scheduler._prefill_lock:
                aborted = self.scheduler.pending_aborts
                self.scheduler.pending_aborts = []
            for seq_id in aborted:
                self._send_prefill_abort(seq_id)
        # UNCONDITIONAL, and BEFORE every return below. Both facts it reduces
        # gate a collective -- the delayer's tick and this step's forward -- so
        # deciding either locally is how a rank skips a reduction its peers
        # entered. busy_loop only reaches this method when the all-reduced
        # global_has_unfinished says some rank has work, so the entry condition
        # is itself identical on every rank; an idle cluster reaches neither,
        # which is what stops the spin.
        group = self._sync_decode_group_state()
        group_busy, group_will_forward = group.busy, group.will_forward
        # The GROUP's answer, published for `_schedule` to read. Only the
        # serialisation diagnostic uses it (ATOM_RS_NO_DECODE_DURING_PREFILL),
        # and it must be the reduced value rather than this rank's own
        # `prefill_batch_inflight`, or ranks would suppress decode on
        # different ticks and one would enter a collective its peers skipped.
        self.scheduler.group_prefill_busy = group_busy
        # Here, not inside `build_prefill_batch`: that returns on
        # `skip_delayer` before its delayer block whenever ANY rank holds a
        # batch, which is precisely when this decision matters. Settled every
        # tick, off the row the reduction above just carried.
        self.scheduler.settle_decode_cap(
            group.inflight_prefill_tokens,
            # The SAME rank that wrote this rank's one-hot slot above, so a
            # reader cannot end up checking a neighbour's entry. -1 where the
            # group has no ranks to index (dp_size 1), which the callee
            # refuses on the row's length before it ever uses this.
            self.dp_group.rank() if self._dp_lockstep else -1,
        )

        # Also unconditional and also before every return below, for the same
        # reason: it opens and closes a profiler window with a blocking worker
        # RPC, and a rank that did so on a tick its peers skipped would stall
        # them at the next collective. No-ops unless ATOM_RS_PROFILE_REGIME is
        # set.
        self._maybe_profile_window(group_busy, group_will_forward)

        # ONE CU split for the whole pair, offered to the batch about to be
        # planned. `build_prefill_batch` ADOPTS it only if it actually
        # dispatches, and clears the mask otherwise -- the fraction is a
        # property of a running prefill, not of a backlog. Keyed on pending
        # work instead, a delayer hold left decode on half the CUs with the
        # other half idle.
        #
        # From REDUCED values only, so every rank that does dispatch reaches
        # the same answer without a second collective. A rank that dispatches
        # nothing does not mask: masking is a per-GPU partition between the two
        # halves of one pair, and that pair's prefill half is running a dummy,
        # so its decode may as well have the whole device.
        #
        # Not recomputed while a batch is in flight: `build_prefill_batch`
        # returns early on `skip_delayer` and leaves the fraction that batch
        # was dispatched under in place.
        # Chosen on a free tick and remembered, so the batch dispatched under
        # it and every decode forward that overlaps it use one number.
        if not group_busy:
            chosen = (
                _optimal_cu_fraction(group.max_decode_tokens, group.max_prefill_pending)
                if self.scheduler.cu_masking
                else None
            )
            if chosen != self._next_cu_fraction:
                # On change only -- this runs every tick. Nothing used to
                # record the chosen split at all, so the only way to tell a
                # masked run from an unmasked one was to infer it from
                # throughput, which is how a mask stuck on for an entire
                # warmup went unnoticed.
                logger.info(
                    "[cu-split] %s -> %s (max_decode_tokens=%d "
                    "max_prefill_pending=%d)",
                    self._next_cu_fraction,
                    chosen,
                    group.max_decode_tokens,
                    group.max_prefill_pending,
                )
            self._next_cu_fraction = chosen
        # Decode masks exactly while a prefill batch is in flight SOMEWHERE,
        # which is reduced and therefore identical on every decode rank. The
        # decode ranks share an MoE all-to-all of their own, so a rank that
        # masked while a peer did not would wedge it exactly as the prefill
        # ranks did.
        #
        # `group_busy` rather than "did I dispatch": a rank whose own queue has
        # drained still has peers prefilling, and its decode must leave them
        # the lower half. And on the tick that dispatches, `group_busy` is
        # still False -- the batch has not left yet -- so decode runs unmasked
        # for one step and then joins, which is when prefill actually starts.
        self.scheduler.set_cu_fraction(self._next_cu_fraction if group_busy else None)

        # `skip_delayer` is the all-reduced answer, never this rank's own: the
        # delayer's own tick is a cross-DP all_reduce, so the group skips it
        # together or not at all. It doubles as the dispatch gate -- while ANY
        # rank is mid-flight nobody plans a batch, so the pair's prefill ranks
        # receive theirs on the same tick and forward together instead of
        # splitting the group between real work and blocked dummies.
        prefill_batch = self.scheduler.build_prefill_batch(
            skip_delayer=group_busy, cu_fraction=self._next_cu_fraction
        )
        if prefill_batch is not None:
            # Before the batch goes out, not after. Admission is what queues a
            # checkpoint restore, and the forward that reads the restored slot
            # is PREFILL's — in the other process, on a stream this one cannot
            # order against. A ZMQ send is not a stream barrier, so the copy
            # has to be finished, not merely issued, before prefill is told to
            # run.
            self._flush_state_maintenance()
            self._send_prefill_batch(prefill_batch)
        # UNCONDITIONAL, whatever the gate said. `schedule()` is not merely a
        # batch builder: it promotes `prefill_done` into `running`, and it runs
        # `complete_previous_state_batch()`, "without which the pins taken by
        # every resume accumulate forever and admission starves". Both of those
        # are owed on every tick, and the ticks this gate fires on are exactly
        # the ones where decode has no batch -- i.e. all of them, while a long
        # prompt is prefilling. The gate decides whether a FORWARD happens, and
        # nothing else.
        result = self.scheduler.schedule()
        scheduled_batch, seqs = result if result is not None else (None, None)
        if scheduled_batch is None:
            # Nothing to forward on this rank.
            #
            # EVERY RANK RUNS EXACTLY ONE FORWARD PER STEP, real or dummy --
            # that is what keeps the MoE collective inside it matched, and
            # `busy_loop` supplies the dummy for whoever returns False. So this
            # rank owes a dummy only if some rank is forwarding; when none is,
            # the whole group skips together on the same all-reduced value.
            return not group_will_forward
        if not group_will_forward:
            # Unreachable: this rank's own `has_decode_work()` fed the
            # reduction, so a batch here means the sum was at least one, and
            # the collective fails open to True. Reported rather than assumed,
            # because the two disagreeing is a hang -- this rank would forward
            # into a collective the others skipped.
            logger.error(
                "%s: scheduled a decode batch after the group agreed not to "
                "forward; has_decode_work() and _schedule() disagree",
                self.label,
            )
        # Stamp the regime onto the batch so the step labels itself in the
        # trace (`decode[... ov=1]`). The group's answer, not this rank's own
        # `prefill_batch_inflight`: what this decode forward actually shares
        # the device with is its paired prefill rank, and under the dispatch
        # lockstep every prefill rank is running iff the group is busy. It is
        # also the value the CU mask was taken from, so the two agree by
        # construction.
        scheduled_batch.prefill_overlap = group_busy
        # Attention aggregates for the label (`sk=` = sum of KV lengths). The
        # base `_process_engine_step_inner` does this right before
        # `record_forward`; this method is a full override and so never
        # reached it, which left the rapidserve decode label carrying batch
        # size and no measure of CONTEXT at all -- and the cudagraph branch of
        # `build_run_label` emits no `ctx=` either. For MLA decode, KV length
        # is the dominant cost term, so without it a solo-vs-overlap
        # comparison cannot tell contention from context drift.
        #
        # Self-gating: a no-op unless `profile_active` and
        # ATOM_ENABLE_DETAILED_ANNOTATION, so it costs a predictable-branch
        # per step outside a profiler window.
        self.scheduler.compute_detailed_aggregates(scheduled_batch, seqs)
        self.scheduler.metrics.record_forward(scheduled_batch, seqs)
        t0 = time.perf_counter()
        fwd_out = self.runner_mgr.call_func("forward", scheduled_batch, wait_out=True)
        # DEBUG: at INFO, a line a decode step was formatted and written on
        # the scheduling thread every few ms.
        if logger.isEnabledFor(logging.DEBUG):
            iter_ms = (time.perf_counter() - t0) * 1000
            logger.debug(
                f"iter {iter_ms:.2f}ms | "
                f"reqs={scheduled_batch.total_seqs_num} "
                f"(prefill={scheduled_batch.total_seqs_num_prefill} "
                f"decode={scheduled_batch.total_seqs_num_decode}) | "
                f"tokens={scheduled_batch.total_tokens_num} "
                f"(prefill={scheduled_batch.total_tokens_num_prefill} "
                f"decode={scheduled_batch.total_tokens_num_decode})"
            )
        finished_seqs = self.scheduler.postprocess(
            seqs.values(), fwd_out, stream_output_queue=self.stream_output_queue
        )
        try:
            while not self.stream_output_queue.empty():
                stream_outputs = self.stream_output_queue.get_nowait()
                self.output_queue.put_nowait(("STREAM", stream_outputs))
        except queue.Empty:
            pass
        if finished_seqs:
            self.output_queue.put_nowait(finished_seqs)
        # A chance for the sender before a switch interval (`yield_gil`).
        yield_gil()
        return True

    @staticmethod
    def run_engine(config: Config, input_address: str, output_address: str):
        EngineCore._setup_engine_process("DecodeEngineCore")
        engine = None
        try:
            engine = DecodeEngineCore(config, input_address, output_address)
            engine._init_disagg()
            engine.busy_loop()
        except Exception:
            logger.exception("DecodeEngineCore.run_engine failed")
            raise
        finally:
            if engine is not None:
                engine.exit()

    def exit(self):
        self._flush_profile_window_at_exit()
        super().exit()
        try:
            self._disagg_ctx.destroy(linger=0)
        except Exception:
            logger.debug("disagg context destroy failed", exc_info=True)

    def _flush_profile_window_at_exit(self) -> None:
        """Close an open profiler window before anything is torn down.

        kineto writes the trace in `stop_profiler`'s `__exit__` and nowhere
        else, so a window still open when the engine stops is a window whose
        trace is never written -- silently, and indistinguishably from a gate
        that never armed. That happens two ways: the workload simply ends
        mid-window, or `ATOM_RS_PROFILE_ITERS` was set high on purpose to
        capture a whole run and is therefore never reached.

        Runs BEFORE `super().exit()`, which tears down the worker RPC this
        needs. `getattr` because `run_engine` calls `exit()` from a `finally`:
        a failure during the bootstrap leaves a partially built object, and an
        AttributeError here would mask it.
        """
        if getattr(self, "_rs_prof_left", None) is None:
            return
        logger.info(
            "[rs-prof] window FLUSH at exit: captured=%d/%d (solo=%d overlap=%d)",
            self._rs_prof_done,
            self._rs_prof_iters,
            self._rs_prof_mix["solo"],
            self._rs_prof_mix["overlap"],
        )
        try:
            self.runner_mgr.call_func("stop_profiler", wait_out=True)
        except Exception:
            logger.exception("[rs-prof] flushing the profiler window at exit failed")
        self._rs_prof_left = None
