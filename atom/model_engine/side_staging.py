# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A verify step staged beside the draft pass of the step before it
(``ATOM_STAGE_BESIDE_DRAFT``).

Where a step takes its verdict on the device (`device_verdict`), the host has it
prepared while the card still runs the step before. The uploads, their scatters
and the launches that finish the step's metadata then wait on the compute stream
until the draft pass is over, and run there one small launch after the other with
the rest of the card idle.

They write the one copy of buffers which the running step reads, so they cannot go
up while it runs. Its last reader is the launch that aims its metadata at the
draft's block: behind that one (`metadata_read`) the pass of a window ring's draft
reads the drafter's own buffers and the rings alone. So the next step is staged from
there on, on a stream of its own, while the draft's layers run, and the compute
stream waits for the staging's completion ahead of the forward.

One launch stays on the compute stream, behind that wait: the draft's ids, the last
result of the pass, into the step's input ids (`tokenIDProcessor.fill_held_ids`). It
is also why a step's tokens go up ahead of its metadata. Here nothing on the device
reads them that early, so both are one upload and one scatter (`groups`).

A draft head that can write its ids into the input ids itself is told where they are
(`DSparkDraftModel.next_step_drafts`). Behind such a pass that launch goes too: the
upload leaves the ids out, and the token ahead of the drafts, known since the verify,
is copied beside the pass.

What the staging allocates comes from this stream's part of the caching allocator and
is read by the target's forward alone. The next staging waits for that forward's
last reader, so memory that the host dropped meanwhile is not written too early.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager

import torch

from atom.utils import envs

logger = logging.getLogger("atom")


class SideStaging:
    def __init__(self, runner) -> None:
        self.runner = runner
        self.stream = torch.cuda.Stream(runner.device)
        self.read = torch.cuda.Event()  # behind the running step's last reader
        self.armed = False  # the forward before this one set `read`
        self.anchors = None  # that forward's draft block's anchors: positions, ids
        self.steps = self.unfilled = 0  # staged here; of them without the ids' launch
        runner.drafter.model.next_step_drafts = runner.tokenID_processor.input_ids.gpu[
            1:
        ]
        # The runner's groups with the tokens' and the decode metadata's as one.
        groups = runner.h2d_groups
        both = groups["token_inputs"], groups["decode_metadata"]
        members = [binding for group in both for binding in group.members]
        one = runner.h2d_owner.group("staged_step", members)
        one.use_packed()
        self.groups = {**groups, "token_inputs": one, "decode_metadata": one}

    @classmethod
    def declare(cls, runner) -> SideStaging | None:
        """The runner's, known to its drafter; None where it is off or where
        nothing says when a step's buffers are read for the last time."""
        if not envs.ATOM_STAGE_BESIDE_DRAFT:
            return None
        drafter = getattr(runner, "drafter", None)
        if len(runner._h2d_owners) != 1:
            why = "a ring of staging slots"
        elif not getattr(drafter, "pass_reads_own_buffers", False):
            why = "the draft pass reads the step's own buffers"
        elif drafter.lossless is not None:
            why = "lossless drafts, whose key and rows are uploaded every step"
        else:
            why = None
        logger.info(
            "Staging beside the draft: %s", "on" if why is None else f"off ({why})"
        )
        if why is not None:
            return None
        drafter.side_staging = side = cls(runner)
        return side

    def metadata_read(self, positions: torch.Tensor, ids: torch.Tensor) -> None:
        """From the drafter, on the forward's stream, behind the last launch that
        reads a buffer the step uploaded. ``positions`` and ``ids``: the block's
        anchors, which it took from them into buffers of the drafter's.

        Where that launch is the verify, the runner has recorded its event behind it
        already, and a second one in a row costs the pass 4 us. The staging does not
        wait for that event itself: the copies of the step's outputs do so on their
        stream, and a second stream blocked at the same event makes the launches of the
        forward's stream follow each other in 5 us, against 2.7 where it is blocked at
        one of its own (2.2 for the copies' stream alone; eight cards, no tracer). So
        this event stands on the copies' stream, behind that wait."""
        copies = None
        if self.runner.drafter.model.block_with_verify:
            copies = self.runner.tokenID_processor.async_copy_stream
            copies.wait_event(self.runner.forward_done_event)
        self.read.record(copies)
        if envs.ATOM_KIMI_DEVICE_VERDICT_CHECK:
            # `check` comes behind the next verify, whose launch may have made the
            # next block in these buffers by then.
            positions, ids = positions.clone(), ids.clone()
        self.anchors, self.armed = (positions, ids), True

    def takes(self, batch) -> bool:
        """Whether ``batch``'s step is staged here: right behind a pass that said
        when it had read the last step's buffers, and nothing but uploads and the
        verdict's row stands in its preparation. State moves are not: they belong
        on the compute stream."""
        armed, self.armed = self.armed, False
        return (
            armed
            and batch.state_maintenance_ops.empty
            and batch.next_token_ids is None
            and self.runner.attn_metadata_builder.expects_device_verdict(batch)
        )

    def drafts_in_place(self) -> bool:
        """Whether the last pass wrote its ids into the input ids as well."""
        ahead = self.runner.drafter.model.drafts_written_ahead
        drafts = self.runner.tokenID_processor.draft_token_ids
        if ahead is None or drafts is None:
            return False
        return drafts.data_ptr() == ahead.data_ptr()

    @contextmanager
    def staging(self, batch):
        """Around a forward's preparation, from the gate on the staging buffers to
        the completion event, whose stream it sets."""
        if not self.takes(batch):
            yield
            return
        runner, processor = self.runner, self.runner.tokenID_processor
        self.stream.wait_event(self.read)
        processor.holds_fill = True
        processor.drafts_in_place = self.drafts_in_place()
        groups, runner.h2d_groups = runner.h2d_groups, self.groups
        try:
            with torch.cuda.stream(self.stream):
                yield
        finally:
            processor.holds_fill = processor.drafts_in_place = False
            runner.h2d_groups = groups
        torch.cuda.current_stream().wait_event(runner.h2d_owner.completion)
        self.unfilled += not processor.fill_held_ids()
        self.steps += 1

    def check(self) -> None:
        """Behind the verify of a step of one request (``ATOM_KIMI_DEVICE_VERDICT_CHECK``):
        the pass before it had read its anchor's position, the one ahead of this
        step's first, before this step's went up, and this step ran that pass's
        anchor and ids."""
        if self.anchors is None:
            return
        processor = self.runner.tokenID_processor
        first = int(self.runner.forward_vars["positions"].gpu[0])
        anchor = int(self.anchors[0][0])
        want = [int(self.anchors[1][0]), *processor.draft_token_ids[0].tolist()]
        ids = processor.input_ids.gpu[: len(want)].tolist()
        if first != anchor + 1 or ids != want:
            raise RuntimeError(
                f"staging beside the draft, step {self.steps}: the step ran {ids} from "
                f"position {first}; the pass had its anchor at {anchor} and gave {want}"
            )
