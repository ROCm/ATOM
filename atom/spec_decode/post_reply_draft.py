# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Step-RPC post-reply speculative drafter gate and reply sink."""

from typing import Any

from torch.profiler import record_function

from atom.utils import envs


class PostReplyDraft:
    """Step-RPC post-reply drafter gate and active reply sink."""

    __slots__ = ("_blocks_prefill", "_replied", "_reply", "draft_inputs", "eligible")

    def __init__(self, runner: Any, runner_cls: type, get_kvconnector: Any) -> None:
        self._reply: Any = None
        self._replied = False
        self.draft_inputs: tuple | None = None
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
            or runner._kv_pool_memory().shares_blocks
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
            out = forward(batch, _post_reply=self)
            return None if self._replied else out
        finally:
            self._reply = None
            self._replied = False
            self.draft_inputs = None

    def should_defer(self, batch: Any, served_drafts: bool) -> bool:
        return not served_drafts and not (
            batch.total_seqs_num_prefill > 0 and self._blocks_prefill
        )

    def reply_and_draft(
        self,
        fwd_output: Any,
        runner: Any,
        batch: Any,
        hidden_states: Any,
        on_error: Any,
    ) -> None:
        next_token_ids, num_reject_tokens, anchors = self.draft_inputs
        self.draft_inputs = None
        if self._reply is not None:
            self._reply.send(fwd_output)
        self._replied = True
        try:
            if runner.profiler is not None:
                with record_function("ATOM::post_reply_draft"):
                    runner._draft_or_commit(
                        batch,
                        hidden_states,
                        next_token_ids,
                        num_reject_tokens,
                        anchors,
                        queue_only=True,
                    )
            else:
                runner._draft_or_commit(
                    batch,
                    hidden_states,
                    next_token_ids,
                    num_reject_tokens,
                    anchors,
                    queue_only=True,
                )
        except BaseException:
            on_error()
            raise
