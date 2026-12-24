# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Step-RPC post-reply speculative drafter gate and reply sink."""

from typing import Any

from torch.profiler import record_function

_UNARMED = object()


class PostReplyDraft:
    """Step-RPC post-reply drafter gate and active reply sink."""

    UNARMED = _UNARMED
    __slots__ = ("_blocks_prefill", "_draft_inputs", "_replied", "_reply", "eligible")

    def __init__(self, runner: Any, runner_cls: type, get_kvconnector: Any) -> None:
        from atom.utils import envs

        self._reply: Any = _UNARMED
        self._replied = False
        self._draft_inputs: tuple | None = None
        self._blocks_prefill = False
        if type(runner) is not runner_cls or "drafter" not in vars(runner):
            self.eligible = False
            return
        drafter = runner.drafter
        tp = runner.tokenID_processor
        if (
            not envs.ATOM_POST_REPLY_DRAFTER
            or not tp.is_deferred_out
            or tp.is_pd_producer
            or runner._final_chunk_ready is not None
            or runner._kv_pool_memory_provider.shares_blocks
            or drafter.context_kv_only
            or drafter.verify_scheduler is not None
        ):
            self.eligible = False
            return
        self._blocks_prefill = get_kvconnector() is not None
        self.eligible = True

    def run_step_rpc(self, forward: Any, batch: Any, primary_output: Any) -> Any:
        self._reply = primary_output
        self._replied = False
        try:
            out = forward(batch)
            return None if self._replied else out
        finally:
            self._reply = _UNARMED
            self._replied = False
            self._draft_inputs = None

    def take_reply(self) -> Any:
        reply = self._reply
        if reply is not _UNARMED:
            self._reply = _UNARMED
        return reply

    def should_defer(self, reply: Any, batch: Any) -> bool:
        return reply is not _UNARMED and not (
            batch.total_seqs_num_prefill > 0 and self._blocks_prefill
        )

    def stash(self, draft_inputs: tuple) -> None:
        self._draft_inputs = draft_inputs

    def reply_and_draft(
        self,
        reply: Any,
        fwd_output: Any,
        runner: Any,
        batch: Any,
        hidden_states: Any,
        on_error: Any,
    ) -> None:
        draft_inputs = self._draft_inputs
        if draft_inputs is None:
            return
        self._draft_inputs = None
        if reply is not None:
            reply.send(fwd_output)
        self._replied = True
        try:
            if runner.profiler is not None:
                with record_function("ATOM::post_reply_draft"):
                    runner._draft_or_commit(
                        batch, hidden_states, *draft_inputs, queue_only=True
                    )
            else:
                runner._draft_or_commit(
                    batch, hidden_states, *draft_inputs, queue_only=True
                )
        except BaseException:
            on_error()
            raise
