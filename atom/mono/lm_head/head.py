# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The mono LM head launch (``kernel``) as a verify head's picks: a step of
whole verify requests (``rq`` rows each) gets each row's id over every rank in
one launch -- its greedy id, or with temperature T its draw of
softmax(logits / T), within its top-p where top_p < 1
(``verify_ids.HeadDraw``) -- and the verify on them
(``verify_head.ShardedPicks``).

``MonoLmHead`` is the launch over a vocab-parallel bf16 head's weights and,
optionally, a final RMSNorm before it; a model's mono decode binds it with its
own steps (DeepSeek-V4.1's ``MonoVerifyHead``). ``bind_verify_head`` binds it
for a drafted model whose logits are its ``ParallelLMHead`` of the final rows
(``ModelRunner._bind_verify_head``), ATOM's Triton head the fallback on the
steps it does not serve.
"""

from __future__ import annotations

import logging

import torch
from aiter.dist.parallel_state import get_tp_group
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from atom.model_ops.embed_head import ParallelLMHead
from atom.model_ops.verify_head import ArgmaxVerifyHead, ShardedPicks, VerifyHead
from atom.model_ops.verify_ids import IdVerifiers, VerifyOutput
from atom.mono.lm_head import kernel as lk
from atom.mono.lm_head.serves import deployment_refusal, measured_max_rows
from atom.mono.runtime.code_objects import COMPILED_CODE
from atom.mono.runtime.consensus import MonoUnsupported, bind_agreed
from atom.mono.runtime.lifecycle import owned_peer_buffer
from atom.mono.runtime.step_kernels import StepKernels
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")


class MonoLmHead(ShardedPicks):
    """The launch over this rank's head shard ``weight`` [vocab / tp, hidden]
    (bf16, contiguous) of a TP group of ``tp``, after the final RMSNorm
    ``norm`` ((weight, eps); None: the rows come normed), for steps of up to
    ``max_rows`` rows: its buffers, a width's build key (``key``), and (``open_peers``)
    its own peer buffer. ``verifiers`` / ``input_ids``: ``ShardedPicks``'.

    ``bind`` is local (no collective): the caller agrees with the other
    ranks that every one bound it, then opens the peers on every rank."""

    @staticmethod
    def refusal(weight: torch.Tensor, bias, norm, tp: int) -> str | None:
        """Why the launch does not serve this head (``bias``: the head's,
        which the launch does not add), None where it does: the deployment's
        (``serves.deployment_refusal``), then the head's shapes."""
        vocab, hidden = weight.shape
        why = deployment_refusal(tp)
        if why is not None:
            return why
        if bias is not None:
            return "a head bias"
        if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            return f"head weight {weight.dtype}, contiguous {weight.is_contiguous()}"
        if norm is not None and norm[0].dtype != torch.bfloat16:
            return f"final norm weight {norm[0].dtype}"
        return lk.shape_refusal(vocab, hidden, tp)

    @classmethod
    def bind(
        cls, weight, bias, norm, tp: int, max_rows: int, verifiers: IdVerifiers,
        input_ids,
    ) -> MonoLmHead | None:  # fmt: skip
        """The launch bound, None where it does not serve this head
        (``refusal``, logged)."""
        refusal = cls.refusal(weight, bias, norm, tp)
        if refusal is not None:
            logger.info("mono LM head not bound: %s", refusal)
            return None
        return cls(weight, norm, tp, max_rows, verifiers, input_ids)

    def __init__(self, weight, norm, tp, max_rows, verifiers, input_ids) -> None:
        self.vocab, self.hidden = weight.shape
        self.tp, self.weight, self.norm = tp, weight, norm
        self.max_rows = lk.launch_rows(max_rows, tp, self.vocab)
        dev = weight.device
        super().__init__(verifiers, input_ids, self.max_rows, dev)
        # the normed rows the launch writes and reads back (``norm``)
        self.x = (
            None
            if norm is None
            else torch.empty(self.max_rows, self.hidden, dtype=weight.dtype, device=dev)
        )
        self.peers = None
        # rows -> the width's build or None (``key``)
        self._keys: dict[int, lk.LmHeadBuild | None] = {}

    def open_peers(self, group, rank: int) -> None:
        """Its own peer buffer, zeroed once (``kernel``: a launch's
        hand-offs carry its own tag). Collective over ``group``: every rank
        that bound the launch, and only those."""
        nbytes = lk.peer_bytes(
            self.max_rows, lk.task_count(self.vocab), self.tp, draws=True
        )
        self.peers, self._finalizer = owned_peer_buffer(
            self, nbytes, group, rank, self.tp, self.weight.device
        )
        self.peers.bytes.zero_()

    def key(self, rows: int) -> lk.LmHeadBuild | None:
        """An S-row step's build, None where the launch does not pick its ids
        (``picks``) or does not take the step (``kernel.verify_build``, alike
        on every rank). A width's is made once: everything it reads is fixed
        once the head is bound."""
        if rows not in self._keys:
            self._keys[rows] = self._make_key(rows)
        return self._keys[rows]

    def _make_key(self, rows: int) -> lk.LmHeadBuild | None:
        if not self.picks(rows):
            return None
        draw = self.verifiers.draw()
        return lk.verify_build(
            rows, self.vocab, self.hidden, self.tp, self.max_rows,
            None if self.norm is None else self.norm[1],
            draw.rq, draw.greedy_t, draw.seed,
        )  # fmt: skip

    def launch(self, launcher, hidden: torch.Tensor) -> VerifyOutput:
        """``hidden`` [rows, hidden] (the step's final rows, contiguous) ->
        the rows' ids picked in the launch and the verify on them
        (``verify``), whose launch also advances the launch count the next
        launch's tag comes from: the two always run together. A top-p row's
        logits go to a buffer of the launch's own (``kernel.logit_put``),
        from the allocator: the logits this step's head would have made."""
        rows = hidden.shape[0]
        draw = self.verifiers.draw()
        peers = self.peers.kernel_args()
        lg = torch.empty(rows, self.vocab, dtype=torch.bfloat16, device=hidden.device)
        p = torch.Tensor.data_ptr
        args = {
            "hidden": p(hidden),
            "norm_w": 0 if self.norm is None else p(self.norm[0]),
            "x": 0 if self.x is None else p(self.x),
            "w": p(self.weight), "ids": p(self.row_ids),
            "temps": p(draw.temperatures), "top_ps": p(draw.top_ps), "lg": p(lg),
            "tag": p(draw.tag),
            "sym": peers["sym"], "peers": peers["peers"], "rank": peers["rank"],
            "tl": 0,
        }  # fmt: skip
        _run_compiled(launcher, *lk.ABI.pack(args), torch.cuda.current_stream())
        return self.verify(rows)


class MonoArgmaxVerifyHead(VerifyHead):
    """A drafted model's verify head over its ``ParallelLMHead``: the mono
    launch (``MonoLmHead``) on a decode step it serves, ATOM's Triton head
    (``fallback``, no top-p) on any other; both pick every row's id over
    every rank's vocab shard alike on every rank. A width's launch is built
    on its first step and held to the mono build gate by every rank of
    ``group`` together (``StepKernels``): a width any rank refuses takes the
    fallback on every rank."""

    samples = ids_agree = True

    def __init__(self, head: MonoLmHead, fallback: ArgmaxVerifyHead, group) -> None:
        self.head, self.fallback = head, fallback
        self.kernels = StepKernels(
            lambda rows: [head.key(rows)], group, "mono LM head", COMPILED_CODE
        )

    def serves(self, rows: int) -> bool:
        """Whether an S-row step takes the launch: every rank holds its build
        (collective on the width's first step)."""
        return self.head.key(rows) is not None and self.kernels.prepare(rows)

    def draws_top_p(self, rows: int) -> bool:
        return self.serves(rows)

    def sample_token_ids(self, hidden: torch.Tensor):
        context = get_forward_context().context
        if context is None or context.is_prefill:
            return None
        rows = hidden.shape[0]
        if not self.serves(rows):
            return self.fallback.sample_token_ids(hidden)
        launcher = self.kernels[rows][self.head.key(rows)]
        return self.head.launch(launcher, hidden.contiguous())


def bind_verify_head(fallback: ArgmaxVerifyHead, max_rows: int) -> VerifyHead:
    """``fallback``'s head (ATOM's Triton picks on a ``ParallelLMHead``) with
    the mono launch in front where every TP rank binds it, else
    ``fallback``. Collective over the TP group: every rank reaches it, and
    binds (``bind_agreed``) and opens the peers or falls back with the others."""
    lm_head: ParallelLMHead = fallback.lm_head
    tp = get_tp_group()
    bound = []
    # Past the measured crossover of this shard's shape the launch loses to
    # ATOM's picks (`serves.measured_max_rows`); wider steps take `fallback`.
    rq = fallback.verifiers.rq
    cap = measured_max_rows(tp.world_size, *lm_head.weight.shape, rq)
    if cap is not None:
        if cap < rq:  # serves no step: whole requests only
            logger.info(
                "mono LM head not bound: cap %d rows is below one request (%d rows)",
                cap,
                rq,
            )
            return fallback
        max_rows = min(max_rows, cap)

    def bind() -> None:
        head = MonoLmHead.bind(
            lm_head.weight, lm_head.bias, None, tp.world_size, max_rows,
            fallback.verifiers, fallback.input_ids,
        )  # fmt: skip
        if head is None:
            raise MonoUnsupported("the launch does not serve this head")
        bound.append(head)

    try:
        bind_agreed(bind, tp.cpu_group)
        (head,) = bound
        head.open_peers(tp.cpu_group, tp.rank_in_group)
    except MonoUnsupported as why:  # every rank's alike
        logger.info("mono LM head not bound: %s", why)
        return fallback
    logger.info(
        "mono LM head bound: up to %d rows a step, ATOM's picks past them",
        head.max_rows,
    )
    return MonoArgmaxVerifyHead(head, fallback, tp.cpu_group)
