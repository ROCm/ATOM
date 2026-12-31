# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Pipeline-parallel EngineCore: one per PP stage.
# Head (stage 0) owns the Scheduler; downstream stages are stateless executors.
# Hidden states move over NCCL (pp_comm.py) or HIP IPC (pp_ipc.py); batch
# metadata and sampled tokens cross stages via ZMQ (pp_transport.py).

import logging
import queue
import sys
import threading
import time
from collections import deque

from atom.distributed.pp_ipc import pp_ipc_enabled
from atom.distributed.pp_transport import (
    PPStageTransport,
    stages_push_load_terminals,
)
from atom.kv_transfer.disaggregation.pp_kv_aggregator import PPKVAggregator
from atom.kv_transfer.disaggregation.types import (
    KVConnectorOutput,
    connector_metadata_has_work,
)
from atom.model_engine.engine_core import (
    HELD_POLL_S,
    EngineCore,
    publish_idle_state_work,
    yield_gil,
)
from atom.model_engine.scheduler import ScheduledBatch
from atom.observability import tracing
from atom.utils import envs

logger = logging.getLogger("atom")

# Collect poll timeout when the step made no other progress: bounds both
# new-request admission latency and busy-spinning while batches are in flight.
_PP_IDLE_POLL_MS = 1
# ATOM_PP_HEAD_LEAN_LOOP's idle wait: completions, stage reports and new input
# end it at once; only state nothing signals (tier lookups, timers) waits it out.
_PP_HEAD_IDLE_WAIT_MS = 5


class _WakingEvent(threading.Event):
    """A `threading.Event` whose `set` also ends the head's idle wait."""

    def __init__(self, wake):
        super().__init__()
        self._wake = wake

    def set(self) -> None:
        super().set()
        self._wake()


def pp_max_inflight(pp_size: int, ipc_boundary: bool = False) -> int:
    """ATOM_PP_MAX_INFLIGHT, else the stage count, or twice it over the IPC
    stage boundary (`pp_ipc`), whose transfers overlap compute."""
    return envs.ATOM_PP_MAX_INFLIGHT or (2 * pp_size if ipc_boundary else pp_size)


class PPEngineCoreProc(EngineCore):
    # Its own stage loops run no step hooks.
    runs_step_hooks = False
    _pending_wake: tuple[str, tuple[str, ...]] | None = None
    # An IPC stage boundary: no stage holds a deferred send to flush.
    _pp_ipc = False
    # ATOM_PP_HEAD_LEAN_LOOP on the head.
    _lean_head = False

    def __init__(self, config, input_address, output_address):
        pc = config.parallel_config
        self.pp_rank = pc.pipeline_parallel_rank
        self.pp_size = config.pipeline_parallel_size
        self.is_head = self.pp_rank == 0
        self.is_last = self.pp_rank == self.pp_size - 1
        ipc = pp_ipc_enabled(config)
        self._pp_ipc = ipc
        self.pp_max_inflight = pp_max_inflight(self.pp_size, ipc)
        # Over the IPC boundary the last stage collects a batch's sampled ids
        # after launching the next forward (`_downstream_busy_loop`).
        self.pp_last_async_out = self.is_last and ipc
        # ATOM_PP_RUNNER_REPORTS over the IPC boundary (one rank a stage): the
        # last stage's runner sends its completions itself (`start_pp_reporting`),
        # and a later stage's runner pushes the stage's KV status
        # (`start_pp_kv_push`); this loop then only launches forwards.
        runner_reports = ipc and envs.ATOM_PP_RUNNER_REPORTS
        self.pp_runner_reports = self.is_last and runner_reports
        self.pp_kv_push = (
            not self.is_head
            and runner_reports
            and bool(getattr(pc, "pp_kv_status_addr", ""))
        )
        super().__init__(config, input_address, output_address)
        self.pp_transport = PPStageTransport(
            self.pp_rank,
            self.pp_size,
            pc.pp_meta_addrs,
            pc.pp_token_addr,
            kv_status_addr=getattr(pc, "pp_kv_status_addr", ""),
            sends_completions=not self.pp_runner_reports,
        )
        self._in_flight: deque = deque()
        # Only over the IPC boundary: the one the loop was run on.
        self._lean_head = self.is_head and ipc and envs.ATOM_PP_HEAD_LEAN_LOOP
        if self._lean_head:
            # Input and utility commands end the head's idle wait, and so do the
            # worker KV replies that report progress; an empty reply does not.
            self._wake_event = _WakingEvent(self.pp_transport.wake)
            self.runner_mgr.kv_progress_event = None
            self.runner_mgr.on_kv_progress = self._wake_event.set
        # Stage load terminals land any time: the head also polls between launches.
        self._stages_push_load_terminals = stages_push_load_terminals(config)
        self._pending_prefix_hash: deque = deque()
        bm = self.scheduler.block_manager
        # Deferring used to be off under SWA: the sliding window published its
        # blocks into a content index in lockstep with the compressed ones, and
        # a deferred hash would have let the two disagree. The window is a
        # per-request ring now and publishes nothing, so the exception is gone.
        self._defer_prefix_hash: bool = bm.enable_prefix_caching
        self._pp_kv_aggregator: PPKVAggregator | None = None
        # The aggregator's other terminal. Its tallies only drain on full
        # quorum, so a stage whose report is lost for good would keep
        # `has_pending_kv_work()` True for the life of the process. The
        # scheduler already decides when a save is beyond hope; this is the
        # only way that decision reaches a dict it has no handle on.
        self.scheduler.on_save_abandoned = self._forget_pp_save_quorum
        logger.info(
            f"{self.label}: PP stage {self.pp_rank}/{self.pp_size} "
            f"(head={self.is_head}, last={self.is_last}, "
            f"max_inflight={self.pp_max_inflight}) ready"
        )

    def busy_loop(self):
        try:
            if self.is_head:
                self._head_busy_loop()
            else:
                self._downstream_busy_loop()
        finally:
            tracing.shutdown()

    def _head_busy_loop(self):
        # The Store lookup thread answers admissions; at CPython's 5 ms it waits
        # that long for each GIL hand-back while the head is busy.
        switch_interval = envs.ATOM_PP_HEAD_SWITCH_INTERVAL
        if switch_interval > 0:
            sys.setswitchinterval(switch_interval)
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
                    self._report_held_kv_work()
                    time.sleep(HELD_POLL_S)
                    continue
                if self._in_flight or not self.scheduler.is_finished():
                    self._run_then_publish_kv_events(self._pp_head_step)
                else:
                    if self.has_pending_kv_work():
                        self._run_then_publish_kv_events(self._advance_idle_kv_transfer)
                    else:
                        self._wait_for_input()
                    yield_gil()
        finally:
            self._drain_kv_work_at_exit()
            try:
                # Over IPC no stage defers a send, and with the lagged reply the
                # flush would first wait for a forward a stopped stage never ends.
                if not (self._lean_head and self._pp_ipc):
                    self.runner_mgr.call_func("flush_pp_send", wait_out=True)
            except Exception:
                logger.exception("flush_pp_send during shutdown failed")
            try:
                self.scheduler.publish_kv_events()
            except Exception:
                logger.exception("KV event publish during shutdown failed")
            self.scheduler.shutdown_kv_events()
            self.scheduler.close_kv_connector()

    def pause_generation(self, deadline: float) -> None:
        """On the head, schedule nothing more and retire what is in flight.

        Only the head schedules, so a later stage has nothing to pause; it
        keeps forwarding what the head already sent, which is what lets the
        head's batches complete. Raises, unpaused, if they do not by
        *deadline*.
        """
        if not self.is_head:
            return
        self._generation_paused = True
        try:
            self._drain_pipeline(deadline)
        except RuntimeError:
            self._generation_paused = False
            raise

    def prepare_weight_sync(self, deadline: float) -> None:
        """The head retires the batches in the pipeline before a sync's first
        update. A later stage fenced by the sync forwards nothing, so they
        must be done before it hears of the sync, which CoreManager tells it
        only once the head has answered."""
        if self.is_head:
            self._drain_pipeline(deadline)

    def defer_memory_wake(self, args: dict, tags: tuple[str, ...]) -> bool:
        if not self.is_head or not args.get("pp_wake"):
            return False
        # The workers voted, but a later stage may still miss a worker reply.
        self._pending_wake = (args["request_id"], tags)
        return True

    def hold_group_command(self, cmd: str, args: object) -> bool:
        if not self.is_head:
            return False
        if cmd != "finish_pp_wake" or not isinstance(args, dict):
            return False
        reply = {"cmd": cmd, "request_id": args.get("request_id")}
        pending = self._pending_wake
        if pending is None or pending[0] != args.get("wake_id"):
            reply["error"] = "no matching pipeline wake"
        else:
            self._pending_wake = None
            self.utility_handler.finish_memory_wake(self, pending[1])
            reply["result"] = True
        self.output_queue.put_nowait(("UTILITY_RESPONSE", reply))
        return True

    def prepare_kv_change(self, *, weights: bool, deadline: float) -> None:
        """A KV change also waits for an empty pipeline: a batch in flight
        still writes KV into blocks the change would zero or free. The later
        stages run the change only once the head has answered, so until then
        they forward what it sent."""
        if self.is_head:
            self._drain_pipeline(deadline)
            # Deferred chunks refer to the sequence's current block table.
            # File them before preemption can replace it with unwritten KV.
            self._flush_pending_prefix_hashes()
        super().prepare_kv_change(weights=weights, deadline=deadline)

    def _drain_pipeline(self, deadline: float) -> None:
        """Retire the batches in the pipeline; raise if some are left at
        *deadline*. Schedules none, so the pipeline only empties."""
        logged = time.monotonic()
        while self._in_flight and time.monotonic() < deadline:
            self._collect_pp_completions(_PP_IDLE_POLL_MS)
            if self._in_flight and time.monotonic() - logged >= 1.0:
                logged = time.monotonic()
                logger.debug(
                    f"{self.label}: {len(self._in_flight)} batch(es) still in "
                    f"the pipeline, {max(0.0, deadline - logged):.0f}s left"
                )
        if self._in_flight:
            raise RuntimeError(
                f"{len(self._in_flight)} batch(es) still in the pipeline"
            )

    def _pp_head_step(self):
        launched = 0
        while len(self._in_flight) < self.pp_max_inflight:
            result = self.scheduler.schedule()

            rejected = self.scheduler.take_rejected()
            if rejected:
                self.output_queue.put_nowait(rejected)

            if result is None:
                # Deferred blocks keep `Scheduler.is_finished()` false, so
                # `_head_busy_loop` never reaches its own idle-drain branch;
                # the remaining suffix saves have to be dispatched here. Via
                # `_advance_idle_kv_transfer` to share the drain throttle --
                # this loop does not sleep.
                self._advance_idle_kv_transfer()
                break
            scheduled_batch, seqs = result
            if scheduled_batch is None:
                self._advance_idle_kv_transfer()
                break
            if len(scheduled_batch.req_ids) == 0:
                self._dispatch_connector_only_batch(scheduled_batch)
                break

            needs_output = scheduled_batch.produces_output()
            # A middle chunk is acked too: nothing else tells the head that
            # the last stage has run it, and a pause or a KV change must not
            # take the pipeline for empty while a chunk still writes KV.
            scheduled_batch.pp_completion_ack = not needs_output
            if (
                self.kv_transfer_enabled
                and scheduled_batch.connector_meta_output is not None
            ):
                self.runner_mgr.call_func(
                    "process_kvconnector_output",
                    scheduled_batch.connector_meta_output,
                )
            self.pp_transport.send_metadata(scheduled_batch)
            tracing.record_forward(scheduled_batch, seqs)
            self.scheduler.metrics.record_forward(scheduled_batch, seqs)
            if self._lean_head:
                # Waits for the previous forward's reply: the worker always has
                # the next one queued, and no batch is formed earlier than that.
                self.runner_mgr.call_func("forward", scheduled_batch, reply_lag=1)
            else:
                self.runner_mgr.call_func("forward", scheduled_batch, wait_out=True)
            self.scheduler.mark_pp_inflight(scheduled_batch)
            self._in_flight.append((scheduled_batch, seqs, needs_output))
            launched += 1
            if self._stages_push_load_terminals and (
                len(self._in_flight) < self.pp_max_inflight
            ):
                # Before the next schedule(): take the reports that landed during
                # the forward RPC, so a request loaded meanwhile can join.
                self._poll_kv_transfer_progress()

        # Flush deferred send when idle — otherwise it dangles until next forward.
        if launched == 0 and not (self._lean_head and self._pp_ipc):
            self.runner_mgr.call_func("flush_pp_send", wait_out=True)

        idle_poll_ms = 0 if launched else _PP_IDLE_POLL_MS
        if self._lean_head and not launched:
            # Before the ingest below, so a KV report that ends the wait reaches
            # the next schedule(); an already pending one ends it at once.
            self.pp_transport.wait_head(_PP_HEAD_IDLE_WAIT_MS)
            idle_poll_ms = 0
        self._poll_kv_transfer_progress()
        # The head is the only stage that sizes chunks, so it is also the one
        # that adopts a model calibrated from the prefills it launched.
        self._poll_dynamic_chunking_calibration()

        self._collect_pp_completions(idle_poll_ms)

    def _collect_pp_completions(self, poll_ms: int) -> None:
        """Retire in-flight batches from the FIFO head as the last stage
        completes them, waiting up to *poll_ms* for the first."""
        while self._in_flight:
            scheduled_batch, seqs, needs_output = self._in_flight[0]
            completion = self.pp_transport.recv_completion(timeout_ms=poll_ms)
            if completion is None:
                break
            poll_ms = 0
            completed_req_ids, fwd_out = completion

            assert list(completed_req_ids) == list(scheduled_batch.req_ids), (
                f"PP completion ordering violated: received "
                f"{list(completed_req_ids)}, "
                f"expected FIFO head {list(scheduled_batch.req_ids)}"
            )

            self._in_flight.popleft()
            self.scheduler.release_pp_inflight(scheduled_batch)
            if not needs_output:
                self._queue_or_flush_prefill_hashes(scheduled_batch, seqs)
                continue

            assert fwd_out is not None, "final PP chunk completed without output"
            assert list(fwd_out.req_ids) == list(scheduled_batch.req_ids), (
                f"PP token ordering violated: received {list(fwd_out.req_ids)}, "
                f"expected FIFO head {list(scheduled_batch.req_ids)}"
            )
            self._flush_pending_prefix_hashes()
            finished_seqs = self.scheduler.postprocess(
                seqs.values(),
                fwd_out,
                stream_output_queue=self.stream_output_queue,
                batch=scheduled_batch,
            )
            try:
                while not self.stream_output_queue.empty():
                    stream_outputs = self.stream_output_queue.get_nowait()
                    self.output_queue.put_nowait(("STREAM", stream_outputs))
            except queue.Empty:
                pass
            if finished_seqs:
                self.output_queue.put_nowait(finished_seqs)

    def _queue_or_flush_prefill_hashes(self, batch, seqs):
        """Queue a no-output chunk's hashes; flush the whole queue if it carries
        a held seq's chunk."""
        if not self._defer_prefix_hash:
            return
        self._pending_prefix_hash.append((batch, seqs))
        # A seq waiting on this chunk's state checkpoint is out of the prefill
        # scan, so no later step would flush for it. Filing a checkpoint copies
        # nothing; it only needs FIFO order, so flush now.
        if self.scheduler.carries_held_checkpoint(batch):
            self._flush_pending_prefix_hashes()

    def _flush_pending_prefix_hashes(self):
        while self._pending_prefix_hash:
            batch, seqs = self._pending_prefix_hash.popleft()
            try:
                self.scheduler.register_prefill_hashes(batch, seqs.values())
            except Exception:
                logger.exception(
                    "register_prefill_hashes failed for batch %s — "
                    "prefix-cache hits may degrade but inference continues",
                    list(batch.req_ids),
                )

    # -- KV transfer PP aggregation ------------------------------------------

    def _forget_pp_save_quorum(self, req_id) -> None:
        """Drop a request's partial stage tallies once its save is abandoned.

        Fires from `Scheduler._reconcile_stalled_deferred_saves`, so the
        aggregator gives up on exactly the requests the scheduler already has,
        and the two cannot drift.
        """
        # A save can time out before any stage reports. Its first late report
        # must encounter the terminal record too, not create a fresh tally.
        if self._pp_kv_aggregator is None:
            self._pp_kv_aggregator = PPKVAggregator(self.pp_size)
        self._pp_kv_aggregator.forget(req_id)

    def has_pending_kv_work(self) -> bool:
        """Keep polling while an offload operation lacks stage completions.

        The scheduler holds producer blocks until both send and offload work
        finish. The PP aggregator only tracks each offload operation's quorum.
        """
        if super().has_pending_kv_work():
            return True
        return (
            self._pp_kv_aggregator is not None and self._pp_kv_aggregator.has_pending()
        )

    def _dispatch_idle_offload_work(self, dispatch_new: bool = True) -> None:
        """Fan idle offload work and P/D terminal metadata to every PP stage.

        ``Scheduler.schedule()`` returns None once waiting and running are
        both empty, so the connector-only batch it normally builds never
        materializes while draining. Build the metadata directly instead, and
        ship it downstream too — otherwise the stages never save their layers
        and ``PPKVAggregator`` cannot reach a quorum.

        ``dispatch_new`` gates publishing new state loads/stores exactly as in
        the base: a request parked only on its state load would otherwise wait
        for some unrelated batch to be scheduled, and the shutdown drain must
        not hand out work that keeps it from converging.
        """
        if not self.kv_transfer_enabled:
            return
        connector = getattr(self.scheduler, "kv_connector", None)
        if connector is None or not (
            connector.is_offload or getattr(connector, "is_producer", False)
        ):
            return
        if dispatch_new:
            publish_idle_state_work(self.scheduler)
        self._dispatch_connector_only_batch(
            ScheduledBatch(
                seqs={},
                num_scheduled_tokens=[],
                total_tokens_num=0,
                connector_meta_output=connector.build_connector_meta(),
            )
        )

    def _dispatch_connector_only_batch(self, batch) -> None:
        """Dispatch the KV connector metadata of a batch that has no requests.

        The metadata starts offload loads; dropping it strands parked
        sequences. Every stage must see it so ``PPKVAggregator`` reaches
        global completion.
        """
        if not self.kv_transfer_enabled:
            return
        meta = batch.connector_meta_output
        if not connector_metadata_has_work(meta):
            return
        self.runner_mgr.call_func("process_kvconnector_output", meta)
        self.pp_transport.send_metadata(batch)

    def _poll_kv_transfer_progress(self):
        """Aggregate KV transfer status from local TP workers AND the kv_status
        socket (downstream stages' polls; where stages push, every stage's load
        terminals), then feed the result to the scheduler.

        For non-offload fields (finished_sending, finished_recving, etc.) the
        head's own TP-aggregated output goes directly to the scheduler — those
        are handled by mooncake's own PP-aware side-channel.

        For offload fields (finished_loading, failed_loading, finished_saving)
        the head's output is fed into :class:`PPKVAggregator` together with
        the kv_status reports, and only globally-complete items reach the
        scheduler.
        """
        if not self.kv_transfer_enabled:
            return

        # Reclaim any offload save whose completion report never came (worker
        # crash, dropped completion, LMCache force-unpin). This override fully
        # replaces the base `_poll_kv_transfer_progress`, whose getattr-guarded
        # call is the reclaimer's only caller repo-wide; without mirroring it
        # here, under `pp_size > 1` a stalled save stays in
        # `Scheduler.deferred_free_blocks` forever -- `has_pending_kv_work()`
        # stays True, so the engine busy-loops with every GPU idle, the blocks
        # never return to the pool, and `_drain_kv_work_at_exit` spins to
        # `KV_SHUTDOWN_DRAIN_TIMEOUT_S` on every shutdown. Self-throttled, so
        # calling it each poll is cheap; placed above the has_offload /
        # pp_messages early-returns so a quiet poll still reclaims.
        reconcile = getattr(self.scheduler, "_reconcile_stalled_deferred_saves", None)
        if callable(reconcile):
            reconcile()

        # Collect local TP-aggregated output.
        kvoutput = self.runner_mgr.call_func_with_aggregation("async_proc_aggregation")
        if kvoutput is None:
            kvoutput = KVConnectorOutput()

        # Mooncake's send already has PP-wide completion semantics. Report it
        # independently of saves: the scheduler owns the joint release barrier,
        # including suffix saves that have not been dispatched yet.
        non_offload = KVConnectorOutput(
            finished_sending=kvoutput.finished_sending,
            finished_recving=kvoutput.finished_recving,
            failed_recving=kvoutput.failed_recving,
            received_handoffs=kvoutput.received_handoffs,
        )
        if not non_offload.is_empty():
            self.scheduler._update_from_kv_xfer_finished(non_offload)

        # Offload fields go through PP aggregator.
        has_offload = (
            kvoutput.finished_loading
            or kvoutput.failed_loading
            or kvoutput.finished_saving
            # Connector channels include offload state events and chunked P/D
            # source-read completion. They all span every PP
            # stages, so they must reach the aggregator rather than the
            # scheduler directly -- and count as "offload work" so this poll
            # does not early-return and strand them.
            or kvoutput.connector_completions
        )
        pp_messages = self.pp_transport.recv_kv_status(timeout_ms=0)

        if not has_offload and not pp_messages:
            return

        if self._pp_kv_aggregator is None:
            self._pp_kv_aggregator = PPKVAggregator(self.pp_size)

        # Ingest head (stage 0) offload output.
        offload_local = KVConnectorOutput(
            finished_loading=kvoutput.finished_loading,
            failed_loading=kvoutput.failed_loading,
            finished_saving=kvoutput.finished_saving,
            connector_completions=kvoutput.connector_completions,
        )
        if not offload_local.is_empty():
            self._ingest_and_release(offload_local, 0)

        # Ingest the kv_status reports: downstream stages' polls, and pushed
        # load terminals, stage 0's included.
        for pp_rank, stage_output in pp_messages:
            self._ingest_and_release(stage_output, pp_rank)

    def _ingest_and_release(self, output: KVConnectorOutput, pp_rank: int):
        result = self._pp_kv_aggregator.ingest(pp_rank, output)
        if result.is_empty():
            return
        self.scheduler._update_from_kv_xfer_finished(result)

    # -- Downstream busy loop ------------------------------------------------

    def _downstream_busy_loop(self):
        # Chunked P waits for every stage's D-ready report before forwarding.
        # When all requests wait, no forward wakes recv_metadata. Poll status
        # at the head's idle cadence instead of adding up to 100 ms to TTFT.
        connector = getattr(self.scheduler, "kv_connector", None)
        metadata_poll_ms = (
            _PP_IDLE_POLL_MS
            if self.kv_transfer_enabled
            and getattr(connector, "is_producer", False)
            and getattr(connector, "enable_chunked_transfer", False)
            else 100
        )
        shutdown = False
        metrics_interval = envs.ATOM_METRICS_UPDATE_INTERVAL_S
        next_metrics_push = 0.0
        # (batch, forward output) not reported yet, oldest first: over the IPC
        # boundary the last stage reports a batch after launching the next one.
        runner_reports = getattr(self, "pp_runner_reports", False)
        async_last = getattr(self, "pp_last_async_out", False) and not runner_reports
        if runner_reports:
            self.runner_mgr.call_func("start_pp_reporting", wait_out=True)
        elif async_last:
            self.runner_mgr.call_func("set_pp_async_out", wait_out=True)
        kv_push = self.kv_transfer_enabled and getattr(self, "pp_kv_push", False)
        if kv_push:
            self.runner_mgr.call_func("start_pp_kv_push", wait_out=True)
        unreported: deque = deque()
        try:
            while True:
                self.utility_handler.process_queue(self.utility_queue, self)
                now = time.monotonic()
                if now >= next_metrics_push:
                    next_metrics_push = now + metrics_interval
                    self.utility_handler.push_metrics(scheduler_metrics=False)
                shutdown = shutdown or self.pull_and_process_input_queue()
                if shutdown:
                    break
                if self._is_engine_held():
                    if unreported:
                        self._report_last_stage(unreported)
                    # The head waits for every stage's report before a KV
                    # change, so a fenced stage still reports; one whose
                    # weights, and so its KV pool, are released runs nothing.
                    if self.kv_transfer_enabled and not self._is_rl_weights_offloaded:
                        self._poll_and_send_kv_status()
                    time.sleep(HELD_POLL_S)
                    continue
                batch = self.pp_transport.recv_metadata(
                    timeout_ms=0 if unreported else metadata_poll_ms
                )
                if batch is None and unreported:
                    self._report_last_stage(unreported)
                    continue
                if batch is None:
                    if self.kv_transfer_enabled:
                        self._poll_and_send_kv_status()
                    self.runner_mgr.call_func("flush_pp_send", wait_out=True)
                    continue

                if (
                    self.kv_transfer_enabled
                    and getattr(batch, "connector_meta_output", None) is not None
                ):
                    self.runner_mgr.call_func(
                        "process_kvconnector_output",
                        batch.connector_meta_output,
                    )

                if len(batch.req_ids) == 0:
                    if self.kv_transfer_enabled:
                        self._poll_and_send_kv_status()
                    continue

                fwd_out = self.runner_mgr.call_func("forward", batch, wait_out=True)

                if self.kv_transfer_enabled and not kv_push:
                    self._poll_and_send_kv_status()

                if runner_reports:
                    pass  # the runner queued this batch's completion itself
                elif async_last:
                    # Older batches first (FIFO), now that this one is launched.
                    self._report_last_stage(unreported)
                    unreported.append((batch, fwd_out))
                    if not isinstance(fwd_out, str):
                        self._report_last_stage(unreported)
                elif self.is_last:
                    if batch.produces_output():
                        self.pp_transport.send_completion(batch.req_ids, fwd_out)
                    elif batch.pp_completion_ack:
                        self.pp_transport.send_completion(batch.req_ids)
        finally:
            try:
                if unreported:
                    self._report_last_stage(unreported)
                if runner_reports:
                    self.runner_mgr.call_func("pp_drain_outputs", wait_out=True)
            except Exception:
                logger.exception("last-stage completions during shutdown failed")
            # One last report so the head's exit drain can still reach its
            # per-stage quorum for saves that landed after the final poll.
            try:
                if self.kv_transfer_enabled:
                    self._poll_and_send_kv_status()
            except Exception:
                logger.exception("final KV status report during shutdown failed")
            try:
                self.runner_mgr.call_func("flush_pp_send", wait_out=True)
            except Exception:
                logger.exception("flush_pp_send during shutdown failed")
            # Only the head publishes KV events; a later stage's scheduler has
            # the null publisher.
            self.scheduler.close_kv_connector()

    def _report_last_stage(self, unreported: deque) -> None:
        """Last stage: send the completions of `unreported` in order, waiting
        for a deferred output's sampled ids (`pp_collect_output`)."""
        while unreported:
            batch, fwd_out = unreported.popleft()
            if isinstance(fwd_out, str):
                fwd_out = self.runner_mgr.call_func("pp_collect_output", wait_out=True)
            if batch.produces_output():
                self.pp_transport.send_completion(batch.req_ids, fwd_out)
            elif batch.pp_completion_ack:
                self.pp_transport.send_completion(batch.req_ids)

    def _poll_and_send_kv_status(self):
        """Downstream: collect TP-aggregated KV status and send to head; where
        the runner pushes it (`pp_kv_push`), the poll has it push."""
        kvoutput = self.runner_mgr.call_func_with_aggregation("async_proc_aggregation")
        if kvoutput is not None and not kvoutput.is_empty():
            self.pp_transport.send_kv_status(kvoutput)
