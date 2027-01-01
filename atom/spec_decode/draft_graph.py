# SPDX-License-Identifier: MIT
"""One draft forward, warmed and optionally captured per captured size.

Kept out of ``drafter.py`` so it stays importable without a GPU AITER build:
the invariants below -- which batch a pass may run at, staging with a padded
tail, the pad contract -- are pure torch, and CI has no aiter. A flavor's own
passes still live with the flavor; only the machine is here.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from atom.utils import envs
from atom.utils.region_graph import ReqGraph

if TYPE_CHECKING:
    from atom.config import Config


def _grow_ring_slot(slot_buf: Any, value: Any, clones: Any) -> Any:
    """Size one reusable output slot to the largest captured batch.

    Allocates outside ``torch.inference_mode`` so ``copy_`` into a slice
    succeeds under ``inference_mode``, ``no_grad``, or eager execution.
    """
    if isinstance(value, torch.Tensor):
        if not clones:
            return slot_buf
        if isinstance(slot_buf, torch.Tensor):
            if (
                slot_buf.shape[1:] != value.shape[1:]
                or slot_buf.dtype != value.dtype
                or slot_buf.device != value.device
            ):
                have = (tuple(slot_buf.shape), slot_buf.dtype, slot_buf.device)
                got = (tuple(value.shape), value.dtype, value.device)
                raise ValueError(f"DraftGraph ring slot mismatch: {have} vs {got}")
            if slot_buf.shape[0] >= value.shape[0]:
                return slot_buf
        with torch.inference_mode(False):
            return torch.empty(value.shape, dtype=value.dtype, device=value.device)
    if isinstance(value, tuple):
        prev = slot_buf if isinstance(slot_buf, tuple) else (None,) * len(value)
        return tuple(
            _grow_ring_slot(b, v, c)
            for b, v, c in zip(prev, value, clones, strict=True)
        )
    return slot_buf


def _copy_into_ring_slot(value: Any, clones: Any, slot_buf: Any) -> Any:
    """Copy graph-pool outputs into the leading rows of ``slot_buf``."""
    if isinstance(value, torch.Tensor):
        if clones:
            view = slot_buf[: value.shape[0]]
            view.copy_(value)
            return view
        return value
    if isinstance(value, tuple):
        return tuple(
            _copy_into_ring_slot(v, c, b)
            for v, c, b in zip(value, clones, slot_buf, strict=True)
        )
    return value


@dataclass(frozen=True)
class StagedInput:
    """One staged input's type: everything but the batch axis, which sits at
    ``batch_dim`` (``1`` for MRoPE positions, ``[3, N]``)."""

    shape: tuple[int, ...] = ()
    dtype: torch.dtype = torch.int32
    batch_dim: int = 0


@dataclass
class DraftGraph:
    """One draft forward: declared by the flavor, bound to storage here.

    Named for what it is FOR, not for what it always holds -- a pass that
    declines to pad holds no graph at all (EPLB, eager, the separate-draft
    flavor), because a graph is one shape and only padding pins the shape.

    Three capabilities, each needing strictly more than the last:

    * **warmup** -- run it once per ``capture_sizes`` entry at startup, paying its
      per-shape JIT there rather than mid-serve. Needs nothing.
    * **pad** -- run at the batch the step settled on, which the startup sweep
      warmed, rather than at whatever this step's batch happens to be. Needs
      ``inputs``: fixed addresses for the fabricated rows to land in.
    * **capture** -- record it. Needs pad.

    The pass is ``epilogue ∘ forward``. Warmup always runs both, so nothing
    serving runs is left cold -- narrowing the warmup to the capturable part is
    how the LM head silently stopped being warmed once. Capture takes ``forward``
    alone, or both when ``capture_epilogue``; either way there is exactly one
    place a graph is replayed, so a flavor cannot put the seam in the wrong spot.

    ``warmup_inputs`` makes that startup batch plausible, since warming on zeros
    compiles a shape no real batch draws.

    Everything here counts SEQUENCES, in the target's own words:
    ``scheduled_bs`` is what this rank was handed, ``running_bs`` is the
    DP-agreed batch a recording holds, and ``capture_sizes`` is the ladder
    the startup sweep warms. A recording is a `ReqGraph` bucket per
    ``running_bs``.
    """

    forward: Callable[..., Any]  # (running_bs, **staged) -> Any
    epilogue: Callable[..., Any] | None = None  # (fwd_out, running_bs, **staged)
    capture_epilogue: bool = False
    capture_supported: bool = True
    inputs: "Mapping[str, StagedInput]" = field(default_factory=dict)
    warmup_inputs: Callable[..., None] | None = None
    # Tells apart two passes declared over one forward, in `name` and `label`.
    variant: str = ""
    # The pass whose storage this one stages into, bound before it: two passes
    # over one forward that a step picks between, or runs in turn.
    buffers_of: "DraftGraph | None" = None

    _buffers: dict[str, torch.Tensor] = field(init=False, default_factory=dict)
    # Keyed by `running_bs` alone: a pass drafts the same tokens per sequence
    # on every step.
    _graph: ReqGraph = field(init=False, default_factory=ReqGraph)
    _out_ring: tuple[Any, Any] | None = field(init=False, default=None)
    _out_slot: int = field(init=False, default=0)

    @property
    def name(self) -> str:
        """Which pass this is, for the assertions below.

        Taken from the forward rather than declared, so it cannot drift and it
        points at the exact function. A declared one would have to be unique
        across the repo on its own, and the words available -- "block", "step"
        -- are the three most overloaded in it.
        """
        name = self.forward.__qualname__
        return f"{name}[{self.variant}]" if self.variant else name

    def bind(self, config: "Config", device) -> "DraftGraph":
        """Give the declared pass its storage. Once, at drafter init.

        Buffers are allocated now rather than on first use: a capture bakes
        their addresses, and one born on the capture step would come out of the
        graph's own private pool.
        """
        assert self.inputs, (
            f"{self.name} stages nothing, so a fabricated row has no buffer "
            f"to land in -- declare no pass rather than an unpaddable one"
        )
        if self.buffers_of is not None:
            assert self.buffers_of._buffers, f"{self.name} is bound before its owner"
            self._buffers = self.buffers_of._buffers
            return self
        self._buffers = {
            role: torch.zeros(
                (
                    *staged.shape[: staged.batch_dim],
                    config.max_num_seqs,
                    *staged.shape[staged.batch_dim :],
                ),
                dtype=staged.dtype,
                device=device,
            )
            for role, staged in self.inputs.items()
        }
        return self

    @property
    def will_capture(self) -> bool:
        """Capture only a supported pass when the deployment enables it."""
        return self.capture_supported and envs.ATOM_DRAFT_CUDAGRAPH

    def label(self, scheduled_bs: int, running_bs: int) -> str:
        """``bs=<scheduled>/<running>``, plus ``graph`` when this step replays,
        plus the ``variant`` when there is one.

        One convention, one implementation: "did the draft get into a graph" is
        then a single grep across every flavor, rather than each flavor writing
        the same string and the answer holding by coincidence. Reads the same
        predicate `run` does, so the mark cannot claim a replay that did not
        happen.
        """
        label = f"bs={scheduled_bs}/{running_bs}" + (
            " graph" if self.is_captured(running_bs) else ""
        )
        return f"{label} {self.variant}" if self.variant else label

    def stage(
        self, running_bs: int, srcs: "Mapping[str, torch.Tensor]"
    ) -> dict[str, torch.Tensor]:
        """Copy every input into its fixed buffer, widening to ``running_bs``.

        How many rows are real comes from the sources, never from the caller: a
        count that cannot disagree with the tensor it describes.
        """
        undeclared = sorted(srcs.keys() - self._buffers.keys())
        assert not undeclared, (
            f"{self.name} has no staged inputs {undeclared}; "
            f"declared roles are {sorted(self._buffers)}"
        )
        counts = {t.shape[self.inputs[role].batch_dim] for role, t in srcs.items()}
        assert len(counts) <= 1, (
            f"{self.name} was handed batches of {sorted(counts)}; they "
            f"describe one step, so one of them is not this step's"
        )
        return {
            role: self._stage_one(role, running_bs, src) for role, src in srcs.items()
        }

    def buffer(self, role: str, bs: int) -> torch.Tensor:
        """Return the fixed-storage view a producer may fill for the real rows.

        A following :meth:`stage` still owns padding ``bs`` to ``running_bs``.
        The caller must not mutate this view between that stage and the pass
        consuming it.
        """
        assert role in self._buffers, (
            f"{self.name} has no staged input {role!r}; "
            f"declared roles are {sorted(self._buffers)}"
        )
        buf, d = self._buffers[role], self.inputs[role].batch_dim
        assert 0 <= bs <= buf.shape[d], (
            f"{self.name} requested {bs} rows from draft input {role!r}, "
            f"whose capacity is {buf.shape[d]}"
        )
        return buf.narrow(d, 0, bs)

    def _stage_one(self, role: str, running_bs: int, src: torch.Tensor | None):
        """Copy ``src`` into fixed storage and repeat its last row to ``running_bs``.

        Every input repeats the same last index along ``batch_dim``, so a pad
        row is a coherent copy of the last real one. Zero-filled tails faulted
        all ranks at the first padded decode step in the validated graph path.

        ``src=None`` hands back the view unwritten: warmup wants a well-formed
        batch, not a particular one.
        """
        buf, d = self._buffers[role], self.inputs[role].batch_dim
        out = buf.narrow(d, 0, running_bs)
        if src is None:
            return out
        assert src.dtype == buf.dtype, (
            f"draft input '{role}' of {self.name} arrived as {src.dtype}, but "
            f"its storage is {buf.dtype}; a capture has that address baked"
        )
        assert src.ndim == buf.ndim, (
            f"draft input '{role}' of {self.name} arrived as {tuple(src.shape)}, "
            f"but this pass stages {self.inputs[role].shape} per sequence with "
            f"the batch at axis {d}"
        )
        scheduled_bs = src.shape[d]
        assert scheduled_bs <= running_bs and (scheduled_bs > 0 or running_bs == 0), (
            f"draft input '{role}' of {self.name} arrived with {scheduled_bs} "
            f"rows for a running batch of {running_bs}; a pass widens one or "
            f"more real rows by repeating the last, so it needs "
            f"0 < rows <= running_bs (or both zero)"
        )
        dst = out.narrow(d, 0, scheduled_bs)
        assert src.shape == dst.shape, (
            f"draft input '{role}' of {self.name} arrived as {tuple(src.shape)}, "
            f"but its fixed storage expects {tuple(dst.shape)}"
        )
        # A producer may have written straight into this exact fixed-storage
        # view. Do not turn that into a self-copy launch.
        if src.data_ptr() != dst.data_ptr() or src.stride() != dst.stride():
            dst.copy_(src)
        if running_bs > scheduled_bs:
            out.narrow(d, scheduled_bs, running_bs - scheduled_bs).copy_(
                src.narrow(d, scheduled_bs - 1, 1)
            )
        return out

    def is_captured(self, running_bs: int) -> bool:
        """Whether a recording exists at this batch -- and so whether this step
        replays, the two having become one question.

        Nothing about the step enters. A recording holds its collective at one
        width, so the decision has to be one the whole DP group agrees on, and
        ``running_bs`` was reduced in ``sync_dp_metadata`` before it got here.
        That is what a second term used to buy: ``is_dummy_run`` and
        ``is_prefill`` are both per-rank, and either splits the group into two
        widths (measured -- V4-Flash-DSpark tp8 + DPA hung 8/8 on the first
        real decode). Neither is reachable from an agreed batch, so neither is
        available to get wrong. Safe on a dummy and on a prefill step for one
        reason: ``Drafter.warmup_draft_graphs`` records on a real decode-shaped
        context, and this pass is that shape whatever the target just did.
        """
        return running_bs in self._graph

    def release_graphs(self) -> int:
        """Drop every recording, so what it captured can be freed.

        A draft pass WRITES the KV it attends, so its recording holds the base
        of the pool exactly the way a decode graph does: a sleep that frees the
        pool has to drop these too, or the first replay after the wake reads a
        pool that has since been reallocated. `is_captured` answers False
        afterwards, so `run` calls the pass directly until the next warmup
        records it again -- which `capture_cudagraph` ends in with request
        graphs and token graphs alike.

        The staged `_buffers` stay: they are ordinary allocations, sized once at
        `bind` for the very reason that a capture must not be the thing that
        allocates them.
        """
        self._out_ring = None
        self._out_slot = 0
        return self._graph.release_graphs()

    @property
    def _to_capture(self) -> Callable[..., Any]:
        """What a graph holds -- and so what a replay stands in for."""
        return self._forward_and_epilogue if self.capture_epilogue else self.forward

    def run(self, running_bs: int, **staged) -> Any:
        """Replay this batch's graph, then whatever it did not cover.

        The batch is the whole argument. `running_bs` is the reduction's own
        answer rounded on a ladder every rank shares, so every rank answers
        alike and nothing about the step needs to reach here -- see
        :meth:`is_captured`.

        Pool-allocated outputs (``ReqGraph.allocated``) are copied into one of
        two pre-allocated ring slots (sliced along each output's leading
        dimension) and remain valid until the second-next replay of this
        ``DraftGraph``; an output in a buffer the model owns is handed back as
        the eager pass hands it. Only ``capture_epilogue`` can put a survivor
        in there; the eager path allocates normally and needs no copy.
        """
        if running_bs not in self._graph:
            out = self._to_capture(running_bs, **staged)
        else:
            out = self._graph.replay(key=running_bs)
            if self.capture_epilogue:
                clones = self._graph.allocated(running_bs, out)
                idx = self._out_slot
                self._out_slot = idx ^ 1
                out = _copy_into_ring_slot(out, clones, self._out_ring[idx])
        return (
            out
            if self.capture_epilogue
            else self._run_epilogue(out, running_bs, **staged)
        )

    def _forward_and_epilogue(self, running_bs: int, **staged) -> Any:
        return self._run_epilogue(
            self.forward(running_bs, **staged), running_bs, **staged
        )

    def _run_epilogue(self, out: Any, running_bs: int, **staged) -> Any:
        return (
            out if self.epilogue is None else self.epilogue(out, running_bs, **staged)
        )

    @torch.inference_mode()
    def warmup(self, running_bs: int):
        """Run the pass once at one captured size, paying its per-shape JIT
        here, then record it on the current stream -- a capture stream."""
        staged = {role: self._stage_one(role, running_bs, None) for role in self.inputs}
        if self.warmup_inputs is not None:
            self.warmup_inputs(running_bs, **staged)
        # forward AND epilogue, so nothing serving runs is left cold.
        self._forward_and_epilogue(running_bs, **staged)
        if not self.will_capture:
            return
        out = self._graph.record(
            lambda: self._to_capture(running_bs, **staged), key=running_bs
        )
        if self.capture_epilogue:
            # which outputs a replay copies, worked out here, not mid-serving;
            # one 2-slot ring per DraftGraph sized to the largest captured batch.
            clones = self._graph.allocated(running_bs, out)
            ring = self._out_ring
            self._out_ring = (
                _grow_ring_slot(ring[0] if ring is not None else None, out, clones),
                _grow_ring_slot(ring[1] if ring is not None else None, out, clones),
            )
