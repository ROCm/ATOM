# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A model's DSA indexers on the mono indexer kernel: their binding, the step
widths the kernel serves, what they take of a step's scratch, plain words and
peer buffer, each width's launch, and their routing (``bind.IndexerHook``).
The buffers are a host runner's when the model has mono kernels of its own
(Kimi-K3's, past its regions), else the indexers' own (``IndexerRunner.alone``).
"""

import logging
import weakref
from dataclasses import replace

from aiter.dist.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)

from atom.config import get_current_atom_config
from atom.mono.dsa_indexer import kernel as kix
from atom.mono.dsa_indexer import runner_aot
from atom.mono.dsa_indexer.bind import IndexerHook, bind_indexers, logits_plane
from atom.mono.runtime.code_objects import COMPILED_CODE
from atom.mono.runtime.consensus import MonoUnsupported, bind_agreed
from atom.mono.runtime.lifecycle import owned_peer_buffer
from atom.mono.runtime.mailboxes import StepMailboxes
from atom.mono.runtime.step_kernels import StepKernels
from atom.mono.runtime.uncached import uncached_bytes

logger = logging.getLogger("atom")

# a model whose indexers are its only mono launches: one tag a layer from here
TAG0 = 1


class IndexerRunner:
    """Binds this rank's indexers (raising ``MonoUnsupported`` when the kernel
    cannot serve them; no collective: a host's or ``alone``'s vote decides)."""

    def __init__(
        self,
        inner,
        metadata_builder,
        *,
        hook: IndexerHook | None = None,
        peer_offset: int = 0,
        max_rows: int = kix.MAX_TOKENS,
    ) -> None:
        self.rank = get_tensor_model_parallel_rank()
        self.tp = get_tensor_model_parallel_world_size()
        ix = bind_indexers(inner, self.tp, self.rank)
        if ix is None:
            raise MonoUnsupported("no DSA indexer the kernel serves (logged above)")
        # a replicated build's ILOG
        self.ilog = logits_plane(metadata_builder)
        if ix.replicated and self.ilog is None:
            raise MonoUnsupported("no logits plane for a replicated step's ILOG")
        self.ix = replace(ix, peer_offset=peer_offset)
        self.device = next(iter(ix.modules.values())).wq_b.weight.device
        # Bound decode and qlen-6 verify independently by reachable requests.
        # Retain all legacy decode widths.
        max_rows = min(
            max_rows,
            max(kix.MAX_LEGACY_TOKENS, get_current_atom_config().max_num_seqs),
        )
        # the widest step it serves: its buffers are sized for it
        self.rows = max(
            (r for r in range(1, max_rows + 1) if self.ix.serves(r, 1, self.ilog)),
            default=0,
        )
        if not self.rows:
            raise MonoUnsupported("no step width the kernel serves")
        verify_limit = min(
            kix.MAX_VERIFY_TOKENS, get_current_atom_config().max_num_seqs * 6
        )
        self.verify_rows = max(
            (
                r
                for r in range(6, verify_limit + 1, 6)
                if self.ix.serves(r, 6, self.ilog)
            ),
            default=0,
        )
        built = max(r for r in range(1, max_rows + 1) if not kix.unfit(self.ix.key(r)))
        if self.rows < built:
            logger.info(
                "mono DSA indexer: the logits plane holds a %d-row step's ILOG; "
                "wider steps (to %d rows) run the production indexer",
                self.rows,
                built,
            )
        # Compact-radix buckets can need less peer storage than a smaller
        # legacy width. Cover every reachable layout, not only the last one.
        keys = [self.ix.key(r) for r in range(1, self.rows + 1)]
        keys += [self.ix.key(r, 6) for r in range(6, self.verify_rows + 1, 6)]
        self.scratch_bytes = max(kix.scratch_bytes(key) for key in keys)
        self.plain_bytes = max(kix.plain_bytes(key) for key in keys)
        # its regions start ``peer_offset`` into the peer buffer it shares
        self.peer_bytes = peer_offset + max(kix.peer_bytes(key) for key in keys)
        # the routing: a compiled stack's is installed before its first trace
        # (``dispatch``), an eager one's at ``attach``
        self.hook = hook
        self._unhook = None

    def serves(self, rows: int, qlen: int) -> bool:
        return (
            0 < rows <= (self.verify_rows if qlen == 6 else self.rows)
            and not rows % qlen
            and self.ix.serves(rows, qlen, self.ilog)
        )

    def key(self, rows: int, qlen: int) -> kix.IxBuild | None:
        """This step's build, or None: the DSA layers run their own forward."""
        return self.ix.key(rows, qlen) if self.serves(rows, qlen) else None

    def attach(self, scratch, plain, peers, tag0: int) -> None:
        """The step's buffers (the indexers' regions ``peer_offset`` into
        ``peers``) and their first tag. Hooks the indexers if not yet: once
        every rank holds a whole runner, so a refusal before leaves them
        untouched; dropping this (or ``close``) unhooks them."""
        if self.hook is None:
            self.hook = IndexerHook(self.ix.modules)
            self._unhook = weakref.finalize(self, self.hook.remove)
        self.hook.attach(self.ix, scratch, plain, self.ilog, peers, self.rank, tag0)

    # ------------------------------------------- a model's only mono launches
    @classmethod
    def alone(cls, inner, hook: IndexerHook, metadata_builder) -> "IndexerRunner":
        """Every rank's indexers with buffers, mailboxes and step kernels of
        their own, or none (``bind_agreed``)."""
        group = get_tp_group().cpu_group
        made = []

        def bind() -> None:
            runner = cls(inner, metadata_builder, hook=hook)
            runner.scratch = uncached_bytes(
                -(-runner.scratch_bytes // 16) * 16, runner.device
            )
            made.append(runner)

        bind_agreed(bind, group)
        (runner,) = made
        runner.peers, runner._finalizer = owned_peer_buffer(
            runner,
            runner.peer_bytes,
            group,
            runner.rank,
            runner.tp,
            runner.device,
            plain_bytes=runner.plain_bytes,
        )
        bind_agreed(lambda: runner._bind_after_handshake(group), group)
        return runner

    def _bind_after_handshake(self, group) -> None:
        """This rank's own step on its peer buffer: its mailboxes, the step
        kernels and the indexers hooked."""
        self.mailboxes = StepMailboxes(self.peers, self.scratch)
        # every decode graph's build made in the background from here
        # (``runner_aot``), each step's taken at its prepare
        self.kernels = StepKernels(
            lambda step: [self.key(*step)],
            group,
            "DSA indexer mono",
            COMPILED_CODE,
            runner_aot.start(self),
        )
        self.attach(self.scratch, self.peers.plain, self.peers, TAG0)

    def prepare(self, rows: int, qlen: int) -> bool:
        """Whether this step is one the kernel serves (``serves``) and every
        rank holds its build (``StepKernels``)."""
        return self.serves(rows, qlen) and self.kernels.prepare((rows, qlen))

    def serving(self, rows: int, qlen: int):
        """Serve this build after its local reset or original peer fence,
        on the step's stream."""
        from atom.mono.dsa_indexer.local_step import begin

        begin(self, rows, qlen)
        launcher = self.kernels[(rows, qlen)][self.key(rows, qlen)]
        return self.hook.serving(launcher)

    def unhook(self) -> None:
        """Give the indexers their own forward back if ``attach`` hooked them."""
        if self._unhook is not None:
            self._unhook()

    def close(self) -> None:
        """``unhook``, and close the peer mappings now (once no rank can launch
        another step)."""
        self.unhook()
        self._finalizer()
