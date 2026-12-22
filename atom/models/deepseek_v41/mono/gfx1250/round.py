# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The single launch's decode round for V4.1's metadata builder (``model_hooks.DecodeRound``,
``DeepseekV41MetadataBuilder.use_decode_round``): the hi path's device round (``round.device_round``) on the steps the
single launch certainly serves.

The launch derives every input that depends on the previous verdict from the step's positions on the device (the
visible counts and the compress / write plans: the prep kernel; the window rows, key metadata and RoPE rows already
were). So on a step the launch serves:

- ``LEAN``: the builder skips the host's compress plans and step planners (nothing the launch runs reads them);
- ``DEVICE`` (the same request as the served step before it, which left a verdict): the host lays the step out as if no
  draft had been rejected, ``device_round.advance`` rewrites its positions from that verdict on the stream before any
  reader, and the runner takes the previous status after the launch -- the host prepares the next step while the
  current one runs (TileRT's host enqueueing ahead).

"Certainly serves" is decided on the host before the layout, from the scheduler's batch (TP-uniform): the request
shapes ``SingleStepModel.single_step_runner`` and ``StepInputs.precheck`` serve. A step decided here that the launch
then declines raises (``SingleStepModel.step_override``): its layout has no plans for the production path.

The launch reads Engram's staged rows: its runner stages them in full on its steps (``SingleStepRunner.launch``).
"""

from __future__ import annotations

import numpy as np

from atom.model_engine.model_hooks import DecodeRound
from atom.models.deepseek_v41.mono.gfx1250.config import MAX_REQUESTS, ROWS_PER_REQ
from atom.models.deepseek_v41.mono.gfx1250.tables import BCOLS, ILW
from atom.utils.forward_context import RoundService


class _Hook:
    """What ``device_round`` reads of a hook: the launch serves every layer, from its own plans (``lean_host``);
    ``pos``: each request's first position of the last served step (the runner's, written by its preparation).
    """

    lean_host = True
    runs_every_layer = True
    bmax = MAX_REQUESTS

    def __init__(self, model) -> None:
        self.model = model
        self.split = {
            n * ROWS_PER_REQ: (n, ROWS_PER_REQ) for n in range(1, MAX_REQUESTS + 1)
        }

    def ready(self, rows) -> bool:
        """The launch serves ``rows``: its runner exists (built at startup, ``SingleStepModel.startup``; without graph
        capture, by the first step it served, inside the forward that has the step's metadata; never from here) and the
        width is built."""
        return self.model.single_runner is not None and self.model.step_ready(rows)

    @property
    def served_widths(self):
        return {w for w in self.split if self.ready(w)}

    @property
    def pos(self):
        return self.model.single_runner.first_positions


class SingleStepRound(DecodeRound):
    def __init__(self, model, metadata_builder) -> None:
        # (imported here: it imports Triton)
        from atom.models.deepseek_v41.mono.round import device_round

        self.model, self.builder = model, metadata_builder
        self.hook = _Hook(model)
        self.device = device_round.install(metadata_builder, self.hook)

    def _serves(self, batch, max_q_len) -> bool:
        """The batch is one the launch serves (``single_step_runner``'s and ``precheck``'s batch conditions)."""
        if not hasattr(batch, "any_logprobs"):
            # a graph capture's synthetic batch: it records the production path
            return False
        n = batch.total_seqs_num
        if (
            batch.is_dummy_run
            or getattr(batch, "total_seqs_num_prefill", 0)
            or not 1 <= n <= MAX_REQUESTS
            or max_q_len != ROWS_PER_REQ
            or getattr(batch, "structured_requests", None)
            or batch.any_logprobs
            or getattr(batch, "required_channel", None) is not None
            or getattr(batch, "multimodal_data", None)
            or getattr(batch, "replaying", None)
            or (np.asarray(batch.top_ks[:n]) > 0).any()
        ):
            return False
        # the index capacity: a device-round step the launch then declines cannot fall back (its layout has no plans for the
        # production path: ``service`` raises), so the bound is part of the decision here, at every TP (ILW is the TP's: TP4
        # 524288, a 524207-token prompt's decode crosses it within 14 steps). A decode step's span ends at most ROWS_PER_REQ
        # rows past the sequence's token count (the verify rows; the device advance only moves it lower). Declined here, the
        # forward is no device-round step: the runner takes the previous verdict on the host and the production path runs.
        ctx = getattr(batch, "context_lens", None)
        if ctx is not None:
            end = int(np.max(ctx[:n])) + ROWS_PER_REQ
            block = self.builder.cache.geometry.block_size
            if end > ILW or -(-end // block) > BCOLS:
                return False
        return self.hook.ready(n * ROWS_PER_REQ)

    def consumes_device_verdict(self, batch, max_seqlen_q) -> bool:
        if self.device is None:
            return False
        # every forward: the device round keeps its history of the requests it served
        on = self.device.consumes(batch, max_seqlen_q)
        if on and not self._serves(batch, max_seqlen_q):
            state = self.device.state
            state.on = state.first = False
            state.advance_from = None
            on = False
        return on

    def service(
        self,
        batch,
        spans,
        running_bs,
        running_tokens,
        *,
        max_q_len,
        decode,
        tentative,
        is_prefill,
        resumes,
        image_rows,
    ) -> RoundService:
        served = (
            decode
            and tentative
            and not is_prefill
            and not image_rows
            and resumes is None
            and running_tokens == running_bs * ROWS_PER_REQ
            and len(spans) * ROWS_PER_REQ
            == running_tokens  # (no cudagraph padding: a batch of 3 requests under capture sizes [1, 2, 4] runs as 4 -> running_tokens 24 while the launch reads 18 rows; step_override takes the production path then, so the round must not have laid the step out for the launch alone)
            and len(spans) <= MAX_REQUESTS  # 8 up to a 48-row serve config
            and self._serves(batch, max_q_len)
        )
        if served:
            end = max((span.end for span in spans), default=1)
            block = self.builder.cache.geometry.block_size
            served = end <= ILW and -(-end // block) <= BCOLS
        if (
            decode and tentative and not is_prefill
        ):  # (telemetry, no behaviour: decode steps the round was offered / served / declined)
            cn = self.__dict__.setdefault(
                "_c16cnt",
                {
                    "offered": 0,
                    "served": 0,
                    "n>max": 0,
                    "padded": 0,
                    "other": 0,
                    "w": {},
                },
            )
            cn["offered"] += 1
            if served:
                cn["served"] += 1
                cn["w"][len(spans)] = cn["w"].get(len(spans), 0) + 1
            elif len(spans) > MAX_REQUESTS:
                cn["n>max"] += 1
            elif (
                running_tokens != running_bs * ROWS_PER_REQ
                or len(spans) * ROWS_PER_REQ != running_tokens
            ):
                cn["padded"] += 1
            elif not hasattr(batch, "any_logprobs"):
                cn["synth"] = (
                    cn.get("synth", 0) + 1
                )  # a graph capture's synthetic batch (backend.build_for_cudagraph_capture: no real request)
            elif (
                self.model.single_runner is None
            ):  # no runner yet: only a deployment without graph capture (startup builds it otherwise) -- its first decode step, where step_override creates the runner and serves the step on the launch (its production layout)
                cn["boot"] = cn.get("boot", 0) + 1
            else:
                cn["other"] += 1
            if cn["offered"] % 500 == 0:
                print(
                    f"V4.1 mono step counters: offered {cn['offered']} served {cn['served']} declined {cn['offered'] - cn['served']} (n>{MAX_REQUESTS} requests {cn['n>max']}, cudagraph-padded {cn['padded']}, capture-synthetic {cn.get('synth', 0)}, runner-bootstrap {cn.get('boot', 0)}, other {cn['other']}); served by requests {dict(sorted(cn['w'].items()))}",
                    flush=True,
                )
        on = self.device is not None and self.device.state.on
        if not served:
            if on:
                raise RuntimeError(
                    "V4.1 single-launch step: a device-round step the launch does not serve"
                )
            return RoundService.NONE
        return RoundService.DEVICE if on else RoundService.LEAN

    def laid_out(self, metadata) -> None:
        if self.device is not None:
            # the launch's preparation advances the positions itself (the prep kernel adv) from the verdict it left
            runner = self.model.single_runner
            self.device.laid_out(
                metadata, runner.advances if runner is not None else None
            )

    def committed(self, metadata, anchors) -> bool:
        """The launch's verify committed the Engram cursors at ``anchors`` (the sample kernel ``commit``): only the
        bookkeeping of ``cache.commit_tentative`` here, as the hi path's ``PostVerify.committed``. Any other step (anchors
        not the launch's verdict, a launch that did not stage every request's candidates) -> ATOM's commit, which rewrites
        the same rows where the kernel wrote them."""
        runner = self.model.single_runner
        if runner is not None:
            # the step's output copies are queued now (ModelRunner's postprocess): the held draft launch after them
            runner.launch_draft()
        if self.device is not None:
            self.device.committed(metadata, anchors)
        if runner is None or not runner.committed_in_kernel(anchors):
            return False
        cache = metadata.cache
        pending = getattr(cache, "pending", None)
        if pending is None or not pending.staged_on_device:
            return False
        if pending.step is not metadata.step:
            raise RuntimeError("Tentative state was not prepared for this step")
        cache.pending = None
        return True
