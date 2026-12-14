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
from atom.model_engine.disagg_types import BlockAssignment, DisaggMsgType, PrefillDone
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
from atom.model_engine.request import (
    PARALLEL_SWITCH_EVACUATED,
    PARALLEL_SWITCH_UNRECEIVED,
)
from atom.model_engine.scheduler import DecodeScheduler, PrefillScheduler, Scheduler
from atom.model_engine.sequence import (
    Sequence,
    SequenceStatus,
    get_exit_sequence,
    new_block_table,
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
    publish = getattr(scheduler, "publish_source_saves", None)
    if callable(publish):
        publish()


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

    def __init__(self, config: Config, input_address: str, output_address: str):
        self.label = "Engine Core"
        # Requests taken from the input queue, and the last (ingested, prefill
        # left) pair reported to the CoreManager (`_report_prefill_backlog`).
        self._ingested_seqs = 0
        self._last_backlog_report: tuple[int, int] | None = None
        self._next_backlog_report = 0.0
        # Set by every input put and worker KV output: wakes a waiting busy loop.
        self._wake_event = threading.Event()
        self.input_queue = queue.Queue[Sequence]()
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
            if getattr(config, "parallel_switch_dir", None):
                # Pool and graphs in place: the other server may size its pool.
                self.runner_mgr.call_func("parallel_switch_ready", wait_out=True)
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
        if (
            not envs.ATOM_ENABLE_PREFILL_DELAYER
            or config.enable_rapidserve
            or self.scheduler is None
        ):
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

    def generation_paused(self) -> bool:
        return self._generation_paused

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

    # ------------------------------------------------------------------ #
    # Parallel switch, shared KV pool: hand the pool over without waiting
    # for the transfers in flight (`atom/parallel_switch/kv_handover.py`).
    # ------------------------------------------------------------------ #
    def kv_handover(self):
        """This engine's `KVHandover`, or None: only a parallel switch server
        sharing its pool, whose scheduler's block pool can lock blocks."""
        if hasattr(self, "_kv_handover"):
            return self._kv_handover
        self._kv_handover = None
        self._kv_handover_stats: dict = {}
        self._kv_handover_lock_t0: float | None = None
        self._kv_handover_next_publish = 0.0
        config = getattr(self.scheduler, "config", None)
        bm = getattr(self.scheduler, "block_manager", None)
        role = getattr(config, "parallel_switch_role", "")
        if (
            config is None
            or bm is None
            or not getattr(config, "parallel_switch_share_kv", False)
            or not getattr(config, "parallel_switch_dir", "")
            or role not in ("owner", "guest")
        ):
            return None
        if not getattr(bm.kv, "supports_lock", False):
            logger.warning(
                f"{self.label}: {type(bm.kv).__name__} cannot lock blocks: a "
                "parallel switch clear waits for its KV transfers"
            )
            return None
        from atom.parallel_switch.kv_handover import KVHandover

        pc = getattr(config, "parallel_config", None)
        if getattr(pc, "data_parallel_size", 1) > 1:
            # DP attention: one engine a GPU, its switch rank its local DP rank
            ranks = [int(pc.data_parallel_rank_local or 0)]
        else:
            world = int(config.tensor_parallel_size) * int(
                getattr(config, "pipeline_parallel_size", 1) or 1
            )
            # a guest of several on the owner's GPUs: its group's ranks
            first = int(getattr(config, "parallel_switch_group", 0) or 0) * world
            ranks = range(first, first + world)
        self._kv_handover = KVHandover(
            config.parallel_switch_dir,
            role,
            "guest" if role == "owner" else "owner",
            ranks,
        )
        return self._kv_handover

    def _kv_holders(self) -> tuple[dict, dict]:
        """The blocks and state slots this server still holds, by holder:
        a P/D send (``send:<transfer id>``), a Store save (``save:<req>``), a
        finished request kept for something else (``req:<id>``), the rest
        ``held``; slots ``state``."""
        bm = self.scheduler.block_manager
        blocks, slots = bm.units_in_use()
        left = set(blocks)
        by_holder: dict[str, list[int]] = {}

        def take(tag: str, ids) -> None:
            got = [b for b in ids if b in left]
            if got:
                left.difference_update(got)
                by_holder.setdefault(tag, []).extend(got)

        connector = getattr(self.scheduler, "kv_connector", None)
        members = list(getattr(connector, "_connectors", None) or [connector])
        for member in members:
            for operation, block_map in dict(
                getattr(member, "_save_operation_blocks", None) or {}
            ).items():
                req = getattr(operation, "req_id", operation)
                take(f"save:{req}", block_map.values())
        for sid, seq in dict(
            getattr(self.scheduler, "deferred_free_blocks", None) or {}
        ).items():
            params = getattr(seq, "kv_transfer_params", None) or {}
            tid = params.get("transfer_id")
            tag = f"send:{tid}" if tid else f"req:{sid}"
            take(tag, list(getattr(seq, "block_table", ()) or ()))
        if left:
            by_holder["held"] = sorted(left)
        return by_holder, ({"state": sorted(slots)} if slots else {})

    def _publish_kv_holdings(self, handover) -> int:
        blocks, slots = self._kv_holders()
        return handover.publish(blocks, slots)

    def _lock_kv_of_other(self, handover) -> None:
        """Lock (and unlock) this pool's blocks and slots as the other
        server's published holdings now overlap them."""
        bm = self.scheduler.block_manager
        num_blocks = int(bm.kv.num_blocks)
        want_b, want_s = handover.wanted(num_blocks, bm.num_all_state_slots)
        had_b, had_s = handover.locked_blocks, handover.locked_slots
        gone_b, gone_s = had_b - want_b, had_s - want_s
        new_b, new_s = want_b - had_b, want_s - had_s
        if gone_b or gone_s:
            bm.unlock_shared(gone_b, gone_s)
        if new_b or new_s:
            bm.lock_shared(new_b, new_s)
        handover.locked_blocks, handover.locked_slots = want_b, want_s
        handover.num_blocks = num_blocks
        pct = 100.0 * len(want_b) / max(1, num_blocks)
        now = time.monotonic()
        if new_b or new_s:
            if self._kv_handover_lock_t0 is None or not had_b:
                self._kv_handover_lock_t0 = now
            logger.info(
                f"parallel switch: {self.label} locked {len(want_b)} blocks "
                f"({pct:.1f}% of {num_blocks}) and {len(want_s)} state slots the "
                f"{handover.other}'s transfers still use"
            )
        elif gone_b or gone_s:
            since = now - (self._kv_handover_lock_t0 or now)
            logger.info(
                f"parallel switch: {self.label} released {len(gone_b)} blocks, "
                f"{len(gone_s)} slots at +{since:.3f}s; {len(want_b)} blocks "
                f"({pct:.1f}%), {len(want_s)} slots still locked"
            )
        self._kv_handover_stats.update(
            locked_blocks=len(want_b),
            locked_pct=round(pct, 3),
            locked_slots=len(want_s),
        )

    def poll_kv_handover(self) -> None:
        """Each loop: give back the blocks the other server stopped using (a
        stat per GPU file, a reread when one changed), and republish what this
        server still holds while it held anything (at most every 50 ms)."""
        handover = getattr(self, "_kv_handover", None)
        if handover is None:
            return
        if (handover.locked_blocks or handover.locked_slots) and handover.changed():
            self._lock_kv_of_other(handover)
        if handover.published_bytes or handover.has_published_units:
            now = time.monotonic()
            # throttled while transfers run; at once when none is left, so an
            # engine about to sleep for input leaves its file up to date
            if now >= self._kv_handover_next_publish or not self.has_pending_kv_work():
                self._kv_handover_next_publish = now + 0.05
                self._kv_handover_stats["published_bytes"] = self._publish_kv_holdings(
                    handover
                )

    def kv_handover_stats(self) -> dict:
        return dict(getattr(self, "_kv_handover_stats", {}) or {})

    def _hand_kv_over(self) -> bool:
        """A shared pool's clear without waiting for the transfers in flight:
        publish what this server's transfers still use, lock what the other
        server's do. False when this engine cannot (then it waits)."""
        handover = self.kv_handover()
        if handover is None:
            return False
        scheduler = self.scheduler
        if scheduler.running or scheduler.waiting:
            return False  # requests to recompute: the ordinary clear
        self._kv_handover_stats = {}
        published = self._publish_kv_holdings(handover)
        self._kv_handover_stats["published_bytes"] = published
        handover.changed()
        self._lock_kv_of_other(handover)
        return True

    def prepare_kv_change(
        self, *, weights: bool, deadline: float, handover: bool = False
    ) -> None:
        """Get the KV pool ready to be zeroed, freed or recomputed, or raise.

        ``handover`` (a parallel switch clearing a shared pool): with nothing
        to recompute, publish what the transfers in flight still use and lock
        what the other server's do, instead of waiting (`_hand_kv_over`).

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
        if handover and not weights and self._hand_kv_over():
            return
        if self.has_pending_kv_work():
            logger.info(
                f"{self.label}: waiting up to "
                f"{max(0.0, deadline - time.monotonic()):.0f}s for KV transfers "
                f"in flight before the KV pool changes: {self.pending_kv_summary()}"
            )
        logged = time.monotonic()
        while self.has_pending_kv_work():
            now = time.monotonic()
            if now >= deadline:
                raise RuntimeError(
                    f"KV transfers are still in flight: {self.pending_kv_summary()}"
                )
            if now - logged >= 5.0:
                logged = now
                logger.info(
                    f"{self.label}: still waiting for KV transfers: "
                    f"{self.pending_kv_summary()}"
                )
            self._next_idle_kv_drain = 0.0
            self._advance_idle_kv_transfer(dispatch_new=False)
            time.sleep(0.01)
        if not scheduler.can_recompute_prompts and not scheduler.is_finished():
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
        if handover and not weights:
            ho = self.kv_handover()
            if ho is not None:
                # waited: nothing held now; still say so (a file an earlier
                # handover left must not lock anything) and lock the other's
                self._kv_handover_stats = {
                    "published_bytes": self._publish_kv_holdings(ho)
                }
                ho.changed()
                self._lock_kv_of_other(ho)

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

    def pd_retire(self, reason: str, deadline: float) -> dict:
        """A parallel switch retires this P/D prefill server: after the step
        that runs (a PP head empties its pipeline), every request whose prompt
        prefill has not completed ends as ``reason`` -- its offload tier saves
        the chunks it computed, and the router sends it to another P -- and so
        does every waiting one. Scheduling goes on, which with nothing
        admitted (the server answers 503) only lets the saves and transfers in
        flight finish. A finished prefill no decode has asked for yet is given
        up by the connector (``ATOM_PD_RETIRE_FILE``)."""
        self.pause_generation(deadline)
        try:
            stopped = self.scheduler.stop_unfinished_prefills(reason)
            if stopped:
                self._release_request_resources(stopped)
                self.output_queue.put_nowait(stopped)
            waiting = self._end_waiting(reason)
            # Finished prefills whose Store save is in flight: still served
            # to the decodes that pull them, which keep pulling
            # (`source_retired`'s ``still_served``).
            still_served = self.scheduler.pd_retire_sources()
        finally:
            self.resume_generation()
        return {
            "stopped": len(stopped),
            "waiting": waiting,
            "still_served": still_served,
        }

    def pd_evacuate(self, reason: str, deadline: float) -> dict:
        """A parallel switch takes this decode away: after the step that runs,
        every request it has ends as ``reason`` (a stream with the tokens it
        made so far, which the router carries on on another decode). What
        waits for a P/D receive ends as an abort does (its pull released)."""
        self.pause_generation(deadline)
        try:
            stopped = self.scheduler.stop_running(reason)
            if stopped:
                self._release_request_resources(stopped)
                self.output_queue.put_nowait(stopped)
            waiting = self._end_waiting(
                reason,
                reason.replace(PARALLEL_SWITCH_EVACUATED, PARALLEL_SWITCH_UNRECEIVED),
            )
        finally:
            self.resume_generation()
        # A receive already in flight ends only when its writes report back:
        # until then its blocks are parked, and the KV clear that follows a
        # switch refuses. Let it report (bounded by the deadline).
        while (
            getattr(self.scheduler, "_num_parked_remote_kv", 0)
            and time.monotonic() < deadline
        ):
            self._next_idle_kv_drain = 0.0
            self._advance_idle_kv_transfer(dispatch_new=False)
            time.sleep(0.01)
        return {
            "stopped": len(stopped),
            "waiting": waiting,
            "parked": int(getattr(self.scheduler, "_num_parked_remote_kv", 0)),
            # Evacuated requests whose KV waits for its pull
            # (ATOM_PD_EVACUATE_PULL); `pd_evacuated_pinned` counts them down.
            "pinned": self.scheduler.pd_evacuated_pinned(),
        }

    def _end_waiting(self, reason: str, unreceived: str | None = None) -> int:
        """End every request that waits as ``reason`` (``unreceived``: one not
        yet pulling its prompt's KV, `Scheduler.abort_waiting`); how many.
        Answered from here: a held engine runs no step to hand them out."""
        ended = self.scheduler.abort_waiting(reason, unreceived)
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
                if getattr(self, "_kv_handover", None) is not None:
                    self.poll_kv_handover()  # a shared pool's handover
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
        return self._run_then_publish_kv_events(self._process_engine_step_inner)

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

    def pending_kv_summary(self) -> str:
        """What `has_pending_kv_work` waits for, in one line: requests whose
        blocks are held, P/D sends a decode has not pulled yet, offload saves
        in flight or queued; bytes are this rank's KV of those blocks/tokens."""
        scheduler = self.scheduler
        deferred = dict(getattr(scheduler, "deferred_free_blocks", None) or {})
        connector = getattr(scheduler, "kv_connector", None)
        summarize = getattr(connector, "pending_work_summary", None)
        try:
            summary = dict(summarize()) if callable(summarize) else {}
        except Exception as exc:  # noqa: BLE001  # a log line only
            summary = {"error": repr(exc)}
        config = getattr(scheduler, "config", None)
        per_req = getattr(config, "pool_entries_per_req", None) or {}
        block_bytes = sum(
            int(size)
            for name, size in (getattr(config, "pool_entry_bytes", None) or {}).items()
            if not per_req.get(name)
        )
        block_size = int(getattr(config, "kv_cache_block_size", 0) or 0)

        def blocks(seqs) -> int:
            return sum(len(getattr(seq, "block_table", ()) or ()) for seq in seqs)

        def mib(n_blocks: float) -> str:
            return f"{n_blocks * block_bytes / (1 << 20):.1f}MiB"

        pulls = summary.pop("pull_reqs", frozenset())
        pulled = [seq for sid, seq in deferred.items() if str(sid) in pulls]
        save_tokens = int(summary.pop("save_tokens", 0))
        save_blocks = save_tokens / block_size if block_size else 0
        held_blocks = blocks(deferred.values())
        pulled_blocks = blocks(pulled)
        saves = int(summary.pop("saves", 0))
        queued = int(summary.pop("queued_saves", 0))
        parts = [
            f"{len(deferred)} requests hold blocks "
            + f"({held_blocks} blocks, {mib(held_blocks)})",
            f"{len(pulls)} pulls pending "
            + f"({len(pulled)} held here, {pulled_blocks} blocks, {mib(pulled_blocks)})",
            f"{saves} saves in flight ({save_tokens} tokens, {mib(save_blocks)})",
            f"{queued} saves queued",
        ]
        parts += [f"{key}={value}" for key, value in sorted(summary.items())]
        return "; ".join(parts)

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
            connector.is_offload
            or getattr(connector, "is_producer", False)
            # A retired P/D source's release (`source_retired`) or evacuated
            # KV to serve (`pd_evacuate`) on an idle D.
            or getattr(connector, "has_idle_work", lambda: False)()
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

        self._init_prefill_delayer(config, self.dp_group)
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
                if getattr(self, "_kv_handover", None) is not None:
                    self.poll_kv_handover()  # a shared pool's handover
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
                    self._execute_dummy_batch()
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
        fwd_out = self.runner_mgr.call_func("dummy_execution", wait_out=True)
        # The dummy is paired with the peers' forwards: its wall time is the
        # group's step, which is what a step hook measures against.
        for hook in self.step_hooks:
            hook.on_forward_done(time.monotonic() - fwd_start)
        if self.scheduler.running:
            # The tokens this rank's last real step sampled come back with this
            # forward (deferred output), and land like any step's.
            self._postprocess((), fwd_out, None)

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


class PrefillEngineCore(EngineCore):
    """Disaggregated prefill instance.

    Responsibilities:
    - Runs only prefill forward passes (enforce_eager=True, no CUDA graphs).
    - Receives BlockAssignment messages from DecodeEngineCore over a direct
      ZMQ PULL socket (disagg_d2p_addr) and populates seq.block_table before
      calling schedule().
    - Runs each forward pass on a dedicated CUDA stream (_prefill_stream).
      Records a CUDA event immediately after each forward; a separate watcher
      thread polls the events and sends PrefillDone only after the GPU has
      committed all KV writes — ensuring decode never reads a partial cache.
    - Imports the KV cache tensor from decode via CUDA IPC at startup so that
      its forward pass writes directly into decode's GPU buffer.
    - Does NOT sample tokens; completed sequences are discarded here.
    """

    # Its own `_process_engine_step` runs no step hooks.
    runs_step_hooks = False

    def __init__(self, config: Config, input_address: str, output_address: str):

        # Force eager mode — no CUDA graph capture on the prefill side.
        config.enforce_eager = True

        self._disagg_d2p_addr = config.disagg_d2p_addr  # PULL: receive BlockAssignment
        self._disagg_p2d_addr = config.disagg_p2d_addr  # PUSH: send PrefillDone
        self._disagg_weight_ipc_addr = config.disagg_weight_ipc_addr
        self._disagg_weight_ack_addr = config.disagg_weight_ack_addr
        self._disagg_kvcache_ipc_addr = config.disagg_kvcache_ipc_addr

        # Maps seq_id → BlockAssignment, populated by the receiver thread.
        self._pending_assignments: dict = {}

        # ZMQ context for disagg sockets (separate from the main engine sockets).
        self._disagg_ctx = zmq.Context()

        # Store config reference so _send_ready_signal can read num_kvcache_blocks
        # after EngineCore.__init__ sets it.
        self._config = config

        super().__init__(config, input_address, output_address)
        # Replace the base Scheduler created by EngineCore.__init__ with
        # PrefillScheduler, which has no BlockManager and only schedules
        # sequences that already have a block_table from decode. The base
        # Scheduler may have started a KV event publisher with bound sockets;
        # prefill never publishes, so release it instead of leaking a thread
        # and an endpoint for the life of the process.
        if self.scheduler is not None:
            self.scheduler.shutdown_kv_events()
        self.scheduler = PrefillScheduler(
            config, disagg_cu_shm_name=config.disagg_cu_shm_name
        )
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
        with self._disagg_ctx.socket(zmq.PUSH) as w_sock:
            w_sock.bind(self._disagg_weight_ipc_addr)
            w_sock.send(weight_payload)
        logger.info("PrefillEngineCore: weight handles sent, waiting for ACK...")
        with self._disagg_ctx.socket(zmq.PULL) as ack_sock:
            ack_sock.connect(self._disagg_weight_ack_addr)
            ack_sock.recv()
        logger.info("PrefillEngineCore: weight ACK received — decode weights freed")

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
            }
        )
        logger.info(
            f"PrefillEngineCore: sending kvcache bundle ({len(kvcache_bundle)} bytes)..."
        )
        # Keep socket alive on self until exit() so linger doesn't block shutdown.
        self._bootstrap_push_sock = self._disagg_ctx.socket(zmq.PUSH)
        self._bootstrap_push_sock.bind(self._disagg_kvcache_ipc_addr)
        self._bootstrap_push_sock.send(kvcache_bundle)
        logger.info("PrefillEngineCore: kvcache bundle sent")
        super()._send_ready_signal()

    def _init_disagg(self):
        """Start runtime coordination sockets and threads.

        Called from run_engine() after super().__init__().  The kvcache+weight
        bootstrap was already sent inside _send_ready_signal(), so _init_disagg
        only needs to set up the per-request BlockAssignment/PrefillDone channel.
        """
        # # --- Create pool of CU-masked CUDA streams for prefill ---
        logger.info("PrefillEngineCore: creating prefill stream pool...")
        self.runner_mgr.call_func("create_prefill_stream_pool", wait_out=True)
        logger.info("PrefillEngineCore: prefill stream pool created")

        # --- Open the PUSH socket to send PrefillDone messages ---
        # Prefill connects (not binds) so decode's PULL bind is ready first,
        # preventing messages from being dropped before decode connects.
        self._p2d_sock = self._disagg_ctx.socket(zmq.PUSH)
        self._p2d_sock.connect(self._disagg_p2d_addr)

        # --- Start thread to receive BlockAssignment from decode ---
        # Prefill binds so decode's PUSH connect finds a ready socket.
        self._assignment_sock = self._disagg_ctx.socket(zmq.PULL)
        self._assignment_sock.bind(self._disagg_d2p_addr)
        self._assignment_thread = threading.Thread(
            target=self._recv_block_assignments,
            daemon=True,
            name="PrefillEngineCore-AssignmentRecv",
        )
        self._assignment_thread.start()

    def _recv_block_assignments(self):
        """Background thread: pulls BlockAssignment messages from decode."""
        sock = self._assignment_sock
        while True:
            try:
                raw = sock.recv()
            except zmq.error.ContextTerminated:
                break
            msg_type, payload = pickle.loads(raw)
            if msg_type == DisaggMsgType.BLOCK_ASSIGNMENT:
                assignment: BlockAssignment = payload
                with self.scheduler._pending_lock:
                    self._pending_assignments[assignment.seq_id] = assignment

    def _apply_pending_assignments(self):
        """Copy block assignments received from decode into waiting sequences.

        Must be called at the top of each engine step before schedule().
        """
        with self.scheduler._pending_lock:
            if not self._pending_assignments:
                return
            for seq in self.scheduler.waiting:
                if seq.id in self._pending_assignments:
                    assignment = self._pending_assignments.pop(seq.id)
                    seq.block_table = new_block_table(assignment.block_table)
                    seq.num_cached_tokens = assignment.num_cached_tokens

    def _process_engine_step(self):
        self._apply_pending_assignments()
        if not self.scheduler.has_requests():
            return False
        result = self.scheduler.schedule()
        if result is None:
            return False
        scheduled_batch, seqs = result
        if scheduled_batch is None:
            return False

        # Run on the dedicated prefill stream; returns sampled token IDs (one per seq).
        self.scheduler.metrics.record_forward(scheduled_batch, seqs)
        t0 = time.perf_counter()
        sampled_token_ids = self.runner_mgr.call_func(
            "prefill_forward", scheduled_batch, wait_out=True
        )
        # DEBUG, as `DecodeEngineCore`'s step line.
        if logger.isEnabledFor(logging.DEBUG):
            iter_ms = (time.perf_counter() - t0) * 1000
            logger.debug(
                f"prefill iter {iter_ms:.2f}ms | "
                f"reqs={scheduled_batch.total_seqs_num} | "
                f"tokens={scheduled_batch.total_tokens_num}"
            )

        # Notify decode that prefill is done, including the first generated token
        # so decode can append it before its first decode step.
        for seq_id, num_tokens, token_id in zip(
            scheduled_batch.req_ids,
            scheduled_batch.num_scheduled_tokens,
            sampled_token_ids,
        ):
            done = PrefillDone(
                seq_id=seq_id,
                num_tokens_computed=int(num_tokens),
                sampled_token_id=int(token_id),
            )
            self._p2d_sock.send(pickle.dumps((DisaggMsgType.PREFILL_DONE, done)))

        # Remove completed sequences — prefill produces no output tokens.
        for seq in list(seqs.values()):
            seq.status = SequenceStatus.FINISHED
            try:
                self.scheduler.running.remove(seq)
            except ValueError:
                pass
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
            if hasattr(self, "_bootstrap_push_sock"):
                self._bootstrap_push_sock.close(linger=0)
        except Exception:
            logger.debug("bootstrap socket close failed", exc_info=True)
        try:
            self._disagg_ctx.destroy(linger=0)
        except Exception:
            logger.debug("disagg context destroy failed", exc_info=True)


class DecodeEngineCore(EngineCore):
    """Disaggregated decode instance.

    Responsibilities:
    - Owns the BlockManager and the KV cache tensor.
    - On new request arrival: allocates KV blocks, sends BlockAssignment to
      prefill, and holds the sequence in prefill_pending until PrefillDone
      arrives.
    - PrefillDone signals move the sequence into the decode scheduler's
      running queue.
    - Exports the kv_cache IPC handle to prefill at startup.
    - Runs normal CUDA-graph-accelerated decode.
    """

    # Its own `_process_engine_step_inner` runs no step hooks.
    runs_step_hooks = False

    def __init__(self, config: Config, input_address: str, output_address: str):
        self._disagg_d2p_addr = config.disagg_d2p_addr  # PUSH: send BlockAssignment
        self._disagg_p2d_addr = config.disagg_p2d_addr  # PULL: receive PrefillDone
        self._disagg_weight_ipc_addr = config.disagg_weight_ipc_addr
        self._disagg_weight_ack_addr = config.disagg_weight_ack_addr
        self._disagg_kvcache_ipc_addr = config.disagg_kvcache_ipc_addr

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
        logger.info(
            f"DecodeEngineCore: received kvcache bundle ({num_kvcache_blocks} blocks)"
        )

        # --- Import kvcache — sets self.kv_cache + binds to attention modules ---
        self.runner_mgr.call_func(
            "import_kv_cache_ipc_handle",
            bundle["kvcache_args"],
            num_kvcache_blocks,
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

        # --- Create DecodeScheduler now that num_kvcache_blocks is set ---
        self.scheduler = DecodeScheduler(
            config,
            disagg_cu_shm_name=config.disagg_cu_shm_name,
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
        per-request BlockAssignment/PrefillDone channel.
        """
        # Create pool of CU-masked CUDA streams for decode forward passes.
        self.runner_mgr.call_func("create_decode_stream_pool", wait_out=True)

        # Decode PUSH connects to prefill's bound PULL (d2p channel).
        self._d2p_sock = self._disagg_ctx.socket(zmq.PUSH)
        self._d2p_sock.connect(self._disagg_d2p_addr)

        # Decode PULL binds so prefill's connecting PUSH finds a ready socket (p2d channel).
        self._p2d_recv_sock = self._disagg_ctx.socket(zmq.PULL)
        self._p2d_recv_sock.bind(self._disagg_p2d_addr)

        # Start thread to receive PrefillDone from prefill.
        self._prefill_done_thread = threading.Thread(
            target=self._recv_prefill_done,
            daemon=True,
            name="DecodeEngineCore-PrefillDoneRecv",
        )
        self._prefill_done_thread.start()

    def _recv_prefill_done(self):
        """Background thread: receives PrefillDone messages from prefill."""
        sock = self._p2d_recv_sock
        while True:
            try:
                raw = sock.recv()
            except zmq.error.ContextTerminated:
                break
            msg_type, payload = pickle.loads(raw)
            if msg_type != DisaggMsgType.PREFILL_DONE:
                continue
            done: PrefillDone = payload
            self.scheduler.on_prefill_done(
                done.seq_id, done.num_tokens_computed, done.sampled_token_id
            )
            logger.info(
                f"DecodeEngineCore: seq {done.seq_id} prefill done "
                f"({done.num_tokens_computed} tokens cached), moved to running queue"
            )

    def _send_block_assignment(self, seq: Sequence):
        """Send BlockAssignment to prefill for a newly allocated sequence."""
        assignment = BlockAssignment(
            seq_id=seq.id,
            block_table=list(seq.block_table),
            num_cached_tokens=seq.num_cached_tokens,
            context_len=seq.num_tokens,
        )
        self._d2p_sock.send(pickle.dumps((DisaggMsgType.BLOCK_ASSIGNMENT, assignment)))
        logger.info(
            f"DecodeEngineCore: seq {seq.id} blocks assigned "
            f"({len(assignment.block_table)} blocks), waiting for prefill"
        )

    def pull_and_process_input_queue(self):
        """Override: add new sequences to waiting queue, then allocate blocks
        and send BlockAssignment to prefill for any that fit."""
        recv_reqs = []
        while not self.input_queue.empty():
            seqs = self.input_queue.get_nowait()
            for seq in seqs:
                if seq.status == SequenceStatus.EXIT_ENGINE:
                    return True
                recv_reqs.append(seq)
        if recv_reqs:
            self.scheduler.extend(recv_reqs)
        for seq in self.scheduler.allocate_waiting():
            self._send_block_assignment(seq)
        return False

    def _process_engine_step_inner(self):
        """Override: handle None from DecodeScheduler when prefill_waiting is
        non-empty but running is empty (sequences are still being prefilled)."""
        if not self.scheduler.has_requests():
            return False
        result = self.scheduler.schedule()
        if result is None:
            # Sequences exist but are still waiting for PrefillDone — spin.
            return False
        scheduled_batch, seqs = result
        if scheduled_batch is None:
            return False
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
        super().exit()
        try:
            self._disagg_ctx.destroy(linger=0)
        except Exception:
            logger.debug("disagg context destroy failed", exc_info=True)
