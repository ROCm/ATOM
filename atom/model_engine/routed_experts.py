# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Rollout Router Replay (R3): the MoE expert ids each request's tokens ran.

All of R3's engine state lives here, behind two hooks that exist only with
``enable_return_routed_experts``:

- ``RoutedExpertsRunnerHook`` (``ModelRunner.step_hooks``): the capture buffer,
  its KV budget, and each step's rows until the token copy brought them to the
  host.
- ``RoutedExpertsSchedulerHook`` (``Scheduler.output_hooks``): which rows a step
  returns, and which each request still lacks.

They meet in the ``extra_output`` slot of the engine's three carriers: a
``ScheduledBatch`` holds the step's ``RoutesRequest``, a ``ScheduledBatchOutput``
its ``RoutedExpertsPatch``, and a ``Sequence`` its ``RequestRoutes``.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import torch

from atom.model_engine.sequence import Sequence, SequenceType
from atom.model_ops.attentions.pool_layout.sub_pool_spec import SubPoolSpec, page_pool
from atom.model_ops.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
    RoutedExpertsPatch,
    batch_prefix_slots,
    capture_bytes_per_kv_block,
    capture_row_bytes,
    current_slot_mapping,
    fused_moe_modules,
    merge_routed_patches,
)
from atom.models.utils import extract_layer_index


def runner_step_hooks(runner, config) -> tuple:
    """The ``ModelRunner.step_hooks`` R3 needs: none with it off."""
    if not config.enable_return_routed_experts:
        return ()
    return (RoutedExpertsRunnerHook(runner),)


def scheduler_output_hooks(config) -> tuple:
    """The ``Scheduler.output_hooks`` R3 needs: none with it off."""
    if not config.enable_return_routed_experts:
        return ()
    return (RoutedExpertsSchedulerHook(),)


class RoutesRequest(NamedTuple):
    """What the runner needs beyond the batch to return a step's routes."""

    # `(batch index, lo, hi)`: cached-prefix positions no earlier step returned.
    prefix_ranges: list[tuple[int, int, int]]
    # Each request's `RequestRoutes.epoch` in batch order; None while all are 0.
    epochs: list[int] | None


class RequestRoutes:
    """One request's routes: int16 ``[rows, layers, top_k]``, row ``i`` for token
    position ``i``, and what the scheduler tracks to know they are complete."""

    def __init__(self, req_id: int) -> None:
        self.req_id = req_id
        # Capacity doubles as it grows; `num_rows` is the live length.
        self._buf: np.ndarray | None = None
        self.num_rows = 0
        # Positions some scheduled forward already returns routes for since the
        # last preemption; a prefix-cache hit past it has its rows read from
        # the cache.
        self.forwarded_end = 0
        # First position whose routes a scheduled forward still owes (its patch
        # not yet received), or None. A request finishing early can be that
        # short; one finishing with nothing owed must hold every row.
        self.owed_from: int | None = None
        # First position of a pure middle chunk whose routes are still on the
        # device, waiting for the next step's copy, or None. They stay owed one
        # output past that step.
        self.held_from: int | None = None
        # Preemptions so far. A segment scheduled under an older epoch is from
        # a forward the resumed request no longer owes, and is dropped.
        self.epoch = 0

    @property
    def rows(self) -> np.ndarray | None:
        """The live rows, or None if no patch ever arrived."""
        return None if self._buf is None else self._buf[: self.num_rows]

    def outputs(self) -> dict[str, np.ndarray]:
        """The fields this adds to the request's ``generate()`` output.

        A finished request has ``num_tokens - 1`` rows, except:

        - one that finished from ``running`` (aborted, a structured-output or
          logprob error) while a scheduled forward still owed it routes, or
          mid-prefill / mid-recompute after a preemption: it has the rows that
          arrived;
        - one finished from ``waiting``: it has the rows it held, unchecked --
          0 after a preemption, no field at all if it was never scheduled.
        """
        rows = self.rows
        return {} if rows is None else {"routed_experts": rows}

    def apply(self, start: int, rows: np.ndarray) -> None:
        """Write ``rows`` from position ``start``; overlap overwrites.

        Rows starting past the ones held would leave positions no step
        returned, so that raises rather than handing the trainer a gap.
        """
        num_new_rows = int(rows.shape[0])
        if num_new_rows == 0:
            return
        if start > self.num_rows:
            raise RuntimeError(
                f"routed experts: request {self.req_id} got rows from position "
                f"{start} but holds only {self.num_rows}; positions "
                f"{self.num_rows}..{start - 1} were never returned"
            )
        end = start + num_new_rows
        self._reserve(end, rows.shape[1:])
        self._buf[start:end] = rows
        # A repeated range (stale deferred output, a resumed prefill) only
        # overwrites; dropping rows is `truncate`'s job.
        self.num_rows = max(self.num_rows, end)

    def _reserve(self, num_rows: int, row_shape: tuple[int, ...]) -> None:
        if self._buf is None:
            self._buf = np.empty((num_rows, *row_shape), dtype=np.int16)
            return
        capacity = self._buf.shape[0]
        if num_rows <= capacity:
            return
        capacity = max(capacity, 1)
        while capacity < num_rows:
            capacity *= 2
        grown = np.empty((capacity, *self._buf.shape[1:]), dtype=np.int16)
        grown[: self.num_rows] = self._buf[: self.num_rows]
        self._buf = grown

    def truncate(self, num_rows: int) -> None:
        """Drop the rows past ``num_rows`` (spec reject, stop trim)."""
        self.num_rows = min(self.num_rows, max(num_rows, 0))

    def rewind(self) -> None:
        """Forget everything on a preemption: the resumed request asks for every
        position again.

        The rows held go too: an early finish before the recompute ends would
        otherwise return old-weight routes past what the new forward rewrote.
        The patches in flight are from the old epoch and dropped on arrival.
        """
        self.forwarded_end = 0
        self.num_rows = 0
        self.owed_from = None
        self.held_from = None
        self.epoch += 1

    def finish(self, num_rows: int) -> None:
        """Trim to ``num_rows`` and freeze, so a pickle carries the live rows
        and not the spare capacity."""
        self.truncate(num_rows)
        if self._buf is not None:
            self._buf = self._buf[: self.num_rows]
            self._buf.flags.writeable = False


def request_routes(seq: Sequence) -> RequestRoutes:
    """``seq``'s routes, started on the first ask."""
    if seq.extra_output is None:
        seq.extra_output = RequestRoutes(seq.id)
    return seq.extra_output


class RoutedExpertsSchedulerHook:
    """Asks for each step's routes and writes them onto their requests."""

    def on_schedule(self, batch, seqs: dict[int, Sequence]) -> None:
        """Mark cached prefixes whose routes no earlier step returned, and the
        epochs the step's route segments are tagged with.

        The runner sends only the rows a step forwards, so a prefix-cache hit
        names its ``[forwarded_end, first_position)`` range for the runner to
        read from the cached blocks once.
        """
        prefix_ranges = []
        epochs = []
        for i, seq in enumerate(seqs.values()):
            routes = request_routes(seq)
            epochs.append(routes.epoch)
            if seq.type != SequenceType.PREFILL:
                continue
            num_tokens = int(batch.num_scheduled_tokens[i])
            first = int(batch.context_lens[i]) - num_tokens
            if first > routes.forwarded_end:
                prefix_ranges.append((i, routes.forwarded_end, first))
            routes.forwarded_end = max(routes.forwarded_end, first + num_tokens)
        if prefix_ranges or any(epochs):
            batch.extra_output = RoutesRequest(
                prefix_ranges, epochs if any(epochs) else None
            )

    def on_output(self, batch, output, running: list[Sequence]) -> None:
        """Take a step's patch, before the step's tokens are settled.

        ``batch`` is the step scheduled before the forward whose output this
        is, None for a DP dummy, whose output can still carry the previous
        step's routes.
        """
        running_by_id = {seq.id: seq for seq in running}
        if output.extra_output is not None:
            self._apply_patch(output.extra_output, running_by_id)
        self._record_owed(batch, running_by_id)

    @staticmethod
    def _apply_patch(
        patch: RoutedExpertsPatch, running_by_id: dict[int, Sequence]
    ) -> None:
        offsets = patch.offsets.tolist()
        req_ids = patch.req_ids.tolist()
        epochs = [0] * len(req_ids) if patch.epochs is None else patch.epochs.tolist()
        for j, (req_id, start) in enumerate(zip(req_ids, patch.starts.tolist())):
            seq = running_by_id.get(req_id)
            if seq is None or seq.is_finished:
                # It has left `running` and needs none of these rows:
                # - Finished: with deferred output, the step after its final
                #   token was already in flight and forwarded that token. That
                #   row is past the `num_tokens - 1` routes it returns.
                # - Preempted: it is back in `waiting` and rewound, so these
                #   positions are asked for again when it resumes.
                # Rows missing for a request still running are not silent:
                # `RequestRoutes.apply` raises on the gap.
                continue
            routes = request_routes(seq)
            if epochs[j] != routes.epoch:
                # Scheduled before a preemption: the resumed request re-owes
                # these positions, and its current rows may not reach them.
                continue
            routes.apply(start, patch.rows[offsets[j] : offsets[j + 1]])

    @staticmethod
    def _record_owed(batch, running_by_id: dict[int, Sequence]) -> None:
        """Set each running request's ``owed_from`` after this output.

        The output carries the previous copy's routes, so ``batch``'s own are
        still owed. An output-less middle chunk queues no copy: its rows stay
        on the device (``held_from``) and ride the next step that does -- any
        step with output, a DP dummy (``batch=None``) included -- so they are
        owed until the output after that one.
        """
        if batch is None or batch.produces_output():
            # This step's copy took every held row: they are owed with it.
            for seq in running_by_id.values():
                routes = request_routes(seq)
                routes.owed_from = routes.held_from
                routes.held_from = None
        if batch is None:
            return
        holds = not batch.produces_output()
        firsts = (
            np.asarray(batch.context_lens, dtype=np.int64)
            - np.asarray(batch.num_scheduled_tokens, dtype=np.int64)
        ).tolist()
        if batch.extra_output is not None:
            for i, lo, _ in batch.extra_output.prefix_ranges:
                firsts[i] = min(firsts[i], lo)
        for req_id, first in zip(batch.req_ids, firsts):
            seq = running_by_id.get(req_id)
            if seq is None:
                continue
            routes = request_routes(seq)
            # A speculative decode's `first` assumes the previous step's drafts
            # were all accepted, so it can sit above the position the runner
            # really forwards from (by that step's rejected drafts). The rows
            # below it came with the previous output, so none is owed there.
            owed = routes.owed_from
            routes.owed_from = first if owed is None else min(owed, first)
            if holds:
                held = routes.held_from
                routes.held_from = first if held is None else min(held, first)

    def on_settled(self, output, running: list[Sequence]) -> None:
        """Drop rejected drafts' rows, once the step's tokens are settled.

        The held count must stay the live length, or ``RequestRoutes.apply``'s
        gap check misses a lost patch under speculative decoding. Only requests
        with an output row this step were settled (``num_finalized_tokens``); a
        deferred prefill with empty ``req_ids`` must not trim from the prompt
        length.
        """
        by_id = {seq.id: seq for seq in running}
        for req_id in output.req_ids:
            seq = by_id.get(req_id)
            if seq is None or seq.is_finished or seq.is_partial_prefill:
                continue
            request_routes(seq).truncate(int(seq.num_finalized_tokens) - 1)

    def on_preempt(self, seq: Sequence) -> None:
        # A prefix hit on resume reads its rows from the blocks the request
        # then uses (after a weight sync, a newer forward's KV); recompute
        # fills the rest.
        request_routes(seq).rewind()

    def on_finish(self, seq: Sequence, reason: str) -> None:
        """Freeze the routes of a request finished from ``running``, raising if
        rows were lost."""
        routes = request_routes(seq)
        # Routes cover every position but the last token's, which never ran.
        num_rows = int(seq.num_tokens) - 1
        # A mid-prompt or mid-recompute abort leaves a tail that never ran, so
        # it is bounded by what was forwarded. A recompute after preemption is
        # partial with `forwarded_end` past the prompt, so the prompt bound
        # alone misses it. `forwarded_end < num_rows` alone would hide a lost
        # decode patch after the last chunk.
        expected = num_rows
        if seq.is_partial_prefill or routes.forwarded_end < seq.num_prompt_tokens:
            expected = min(num_rows, routes.forwarded_end)
        # An early finish (abort, structured-output or logprob error) can land
        # while a scheduled forward still owes the request routes; it returns
        # what arrived. Rows short of `expected` with nothing owed before it
        # are rows lost.
        owed = routes.owed_from
        if routes.num_rows < expected and (owed is None or owed >= expected):
            raise RuntimeError(
                f"routed experts: request {seq.id} finished ({reason}) "
                f"with {routes.num_rows} of {expected} rows"
            )
        routes.finish(num_rows)

    def on_reject(self, seq: Sequence) -> None:
        """Freeze what a request finished from ``waiting`` held, if it ever ran."""
        if seq.extra_output is not None:
            seq.extra_output.finish(int(seq.num_tokens) - 1)


class _RoutesCopy(NamedTuple):
    """The rows' copy beside one token copy. It has its own event: ids with a
    host mirror are read without a copy whose event could cover the rows."""

    # Alive until the copy completed: the allocator does not see it reading them.
    device: list[RoutedExpertsPatch]
    host: list[RoutedExpertsPatch]
    copy_done: torch.cuda.Event | None  # None without rows

    def wait(self) -> None:
        if self.copy_done is not None:
            self.copy_done.synchronize()


class RoutedExpertsRunnerHook:
    """The capture buffer and its rows' way to the host, for one ``ModelRunner``.

    Every TP rank charges the buffer to its KV budget, so all plan one block
    count; only rank 0 allocates it, captures and exports.
    """

    def __init__(self, runner) -> None:
        self._runner = runner
        self._geometry: tuple[int, int] | None = None
        self.capturer: RoutedExpertsCapturer | None = None
        self._copies: list[_RoutesCopy] = []
        self.reset()

    def reset(self) -> None:
        """Drop every row not yet handed out, once its copy has completed."""
        for copy in self._copies:
            copy.wait()
        # Rows on the device that no copy has taken: this step's, after those
        # of the output-less middle chunks before it.
        self._gathered: list[RoutedExpertsPatch] = []
        # One per queued token copy.
        self._copies = []
        self._received: RoutedExpertsPatch | None = None

    # --- Budget and lifetime, with the KV cache ---

    def geometry(self) -> tuple[int, int]:
        """``(num_layers, top_k)`` of the capture buffer.

        Raises for a model or attention backend whose routes cannot be
        captured. Taken once, so every pool plan sizes the buffer alike.
        """
        if self._geometry is None:
            self._geometry = self._check_model()
        return self._geometry

    def _layers(self) -> list[tuple[Any, int]]:
        """The target model's FusedMoE modules and their decoder layers.

        The exported layer axis is the decoder's, dense layers included, so a
        consumer indexes it by decoder layer. The drafter is not walked: its
        MoE must not write over the target's routes.
        """
        return [
            (moe, extract_layer_index(moe.prefix))
            for moe in fused_moe_modules(self._runner.model)
        ]

    def _check_model(self) -> tuple[int, int]:
        layers = self._layers()
        if not layers:
            raise ValueError(
                "enable_return_routed_experts requires at least one FusedMoE "
                "module; this model has none (dense checkpoints cannot "
                "return routed_experts)"
            )
        # Read through the instance: a wrapping builder (V4's Mono one) answers
        # for the builder it wraps.
        builder = self._runner.attn_metadata_builder
        if not builder.supplies_token_slots:
            raise ValueError(
                "enable_return_routed_experts requires per-token KV slots in the "
                f"attention metadata; {type(builder).__name__} does not supply "
                "them, so routes would never be written"
            )
        num_layers = int(self._runner.hf_text_config.num_hidden_layers)
        layer_ids = [layer_id for _, layer_id in layers]
        for moe, layer_id in layers:
            if not 0 <= layer_id < num_layers:
                raise ValueError(
                    f"FusedMoE {moe.prefix!r} resolves to layer {layer_id}, "
                    f"outside the model's {num_layers} decoder layers"
                )
            if moe.fused_route is not None:
                raise ValueError(
                    f"enable_return_routed_experts: FusedMoE {moe.prefix!r} routes "
                    "in its own launch (`fused_route`), not in `select_experts`, "
                    "where the routes are captured"
                )
        if len(set(layer_ids)) != len(layer_ids):
            shared = sorted({i for i in layer_ids if layer_ids.count(i) > 1})
            raise ValueError(
                f"FusedMoE modules share decoder layer ids {shared}; their routes "
                "would overwrite each other"
            )
        return num_layers, max(int(moe.top_k) for moe, _ in layers)

    def sub_pool_specs(self) -> list[SubPoolSpec]:
        """The buffer's rows, charged per KV block."""
        return [
            page_pool(
                capture_bytes_per_kv_block(self._runner.block_size, *self.geometry())
            )
        ]

    def fixed_bytes(self) -> int:
        """The buffer's pad row, charged once rather than per block."""
        return capture_row_bytes(*self.geometry())

    def unallocated_bytes(self, num_kvcache_blocks: int) -> int:
        """What the plan charged this rank but ``bind_kv_cache`` did not take."""
        if self._runner.rank == 0:
            return 0
        return num_kvcache_blocks * capture_bytes_per_kv_block(
            self._runner.block_size, *self.geometry()
        )

    def bind_kv_cache(self, num_kvcache_blocks: int) -> None:
        """Allocate the buffer and bind each target FusedMoE to its layer of it."""
        num_layers, top_k = self.geometry()
        layers = self._layers()
        for moe, _ in layers:
            # HERD drops one of K+1 candidates inside the kernel, so the ids it
            # ran are never seen here. Off on every rank, not only the one that
            # captures: the TP ranks must run the same experts.
            moe.quant_method.use_flydsl_herd = False
        if self._runner.rank != 0:
            return
        self.capturer = RoutedExpertsCapturer(
            num_slots=num_kvcache_blocks * self._runner.block_size,
            num_layers=num_layers,
            top_k=top_k,
            device=self._runner.device,
        )
        for moe, layer_id in layers:
            self.capturer.bind(moe, layer_id)

    def release_kv_cache(self) -> None:
        """Free the buffer; ``bind_kv_cache`` makes a new one on wake."""
        if self.capturer is not None:
            self.capturer.unbind()
            self.capturer = None

    # --- Each step ---

    def after_forward(self, batch) -> None:
        """Gather the step's rows on the device, for the next token copy.

        Runs in the forward it reads (``positions`` is that step's mirror) and
        before the drafter's propose, which rewrites ``slot_mapping`` in place.
        An output-less middle chunk queues no copy: its rows wait here for the
        next one, whose ``data_ready`` already orders after this forward.
        """
        if self.capturer is None or batch.is_dummy_run:
            return
        lens = batch.num_scheduled_tokens
        first = np.cumsum(lens) - lens
        request = batch.extra_output
        patch = self.capturer.gather_step(
            current_slot_mapping(),
            batch.req_ids,
            self._runner.forward_vars["positions"].np[first],
            lens,
            prefix=(
                batch_prefix_slots(
                    batch, request.prefix_ranges, self._runner.block_size
                )
                if request is not None and request.prefix_ranges
                else None
            ),
            epochs=None if request is None else request.epochs,
        )
        if patch is not None:
            self._gathered.append(patch)

    def copy_output(self) -> None:
        """Queue the gathered rows' copy on the current stream, the token copy's."""
        gathered, self._gathered = self._gathered, []
        host = [
            patch._replace(rows=patch.rows.to("cpu", non_blocking=True))
            for patch in gathered
        ]
        copy_done = None
        if gathered:
            copy_done = torch.cuda.Event()
            copy_done.record()
        self._copies.append(_RoutesCopy(gathered, host, copy_done))

    def receive_output(self) -> None:
        """Take the rows of the earliest token copy, once theirs has completed."""
        # Popped after the wait: the pop frees the device rows.
        self._copies[0].wait()
        host = self._copies.pop(0).host
        self._received = merge_routed_patches(host) if host else None

    def attach_output(self, output) -> None:
        """Hand the received rows to the scheduler with the ids they came with."""
        output.extra_output, self._received = self._received, None
