# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Return, with each finished request, the experts every MoE layer routed it to.

An RL trainer replays these routes (rollout routing replay) so the forward it
trains on picks the experts the rollout sampled with. The scheme is vLLM's:

- every MoE layer writes its top-k ids into one persistent GPU buffer
  (`RoutedExpertsCapture`), row for row with the forward;
- the runner copies the rows a batch scheduled to the host
  (`RoutedExpertsTransfer`), a forward late when outputs are deferred;
- the scheduler files them under their KV slots (`RoutedExpertsStore`) and,
  when a request finishes, reads its rows back through its block table.

Filing by KV slot keeps the rows a request did not compute itself: a
prefix-cache hit reads what the block's first owner filed. A preempted request's
recompute files over its own rows, so the scheduler keeps the rows it had when
preempted and reads those first. Weight updates and sleep clear the prefix
index, so no hit reads a row from older weights.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from atom.model_engine.output_transfer import D2HQueue
from atom.utils import get_hf_text_config

_NO_SLOTS = np.empty(0, dtype=np.int64)


@dataclass(frozen=True)
class RoutedExpertsShape:
    """Per token, `num_layers` x `top_k` expert ids."""

    num_layers: int
    top_k: int
    num_experts: int

    @classmethod
    def from_hf_config(cls, hf_config) -> "RoutedExpertsShape":
        num_experts = getattr(hf_config, "n_routed_experts", None) or getattr(
            hf_config, "num_experts", None
        )
        if not num_experts:
            raise ValueError("enable_return_routed_experts needs a MoE model")
        return cls(
            num_layers=int(hf_config.num_hidden_layers),
            top_k=int(hf_config.num_experts_per_tok),
            num_experts=int(num_experts),
        )

    @property
    def numpy_dtype(self) -> np.dtype:
        return np.dtype(np.uint8 if self.num_experts <= 256 else np.int16)

    @property
    def torch_dtype(self) -> torch.dtype:
        return torch.uint8 if self.num_experts <= 256 else torch.int16


def routed_experts_refusal(config) -> str | None:
    """The feature in `config` that keeps routes from being returned, or None.

    Each one runs a layer on part of a forward's rows (TBO, sequence or
    context parallel), on rows this scheduler never files (drafts, another
    engine's prefill, a DP peer's), on ids that are not the logical experts
    (EPLB), or on another rank (PP); EP has not been checked.
    """
    parallel = config.parallel_config
    refusals = (
        (config.speculative_config is not None, "speculative decoding"),
        (bool(config.kv_transfer_config), "KV transfer or offload"),
        (
            config.enable_rapidserve or config.disagg_is_decode,
            "disaggregated serving",
        ),
        (
            config.enable_dp_attention or parallel.data_parallel_size > 1,
            "data parallelism",
        ),
        (config.enable_expert_parallel, "expert parallelism"),
        (
            config.eplb_enable
            or config.fake_eplb
            or config.eplb_config.num_redundant_experts > 0,
            "expert load balancing",
        ),
        (config.enable_tbo or config.enable_tbo_decode, "two-batch overlap"),
        (config.pipeline_parallel_size > 1, "pipeline parallelism"),
        (config.sequence_parallel_size > 1, "sequence parallelism"),
        (
            config.prefill_context_parallel_size > 1
            or config.decode_context_parallel_size > 1,
            "context parallelism",
        ),
        (config.replay_history_tokens > 0, "replayed n-gram history"),
    )
    return next((why for refused, why in refusals if refused), None)


class RoutedExpertsCapture:
    """The GPU rows a forward's MoE layers write their top-k ids into.

    Persistent, so a captured CUDA graph replays into the buffer it recorded.
    Row r is forward row r; a padded graph's extra rows land past the
    scheduled ones and are never read.
    """

    def __init__(self, shape: RoutedExpertsShape, max_rows: int, device):
        self.shape = shape
        self.buffer = torch.zeros(
            (max_rows, shape.num_layers, shape.top_k),
            dtype=shape.torch_dtype,
            device=device,
        )
        # Filled on the host, so only by forwards that run eagerly or are
        # being captured: enough to check at startup that every layer writes.
        self.layers_seen: set[int] = set()

    def record(self, layer_id: int, topk_ids: torch.Tensor) -> None:
        if not 0 <= layer_id < self.shape.num_layers:
            # An MTP layer, numbered past the target's.
            return
        rows = topk_ids.shape[0]
        if rows > self.buffer.shape[0]:
            raise RuntimeError(
                f"a forward of {rows} rows exceeds the {self.buffer.shape[0]} "
                "rows kept for routed experts"
            )
        # A fused shared expert rides in a column after the routed ones.
        self.buffer[:rows, layer_id].copy_(topk_ids[:, : self.shape.top_k])
        self.layers_seen.add(layer_id)

    def rows(self, n: int) -> torch.Tensor:
        """The first `n` rows, copied where the next forward cannot reach."""
        return self.buffer[:n].clone()


_capture: RoutedExpertsCapture | None = None


def set_routed_experts_capture(capture: RoutedExpertsCapture | None) -> None:
    global _capture
    _capture = capture


def capture_routed_experts(layer: torch.nn.Module, topk_ids: torch.Tensor) -> None:
    """Called by every MoE layer with the experts it routed the rows to.

    Takes the layer, not its id: without a capture, a MoE pass reads nothing
    more than it did before routes could be returned."""
    if _capture is not None:
        _capture.record(layer.layer_id, topk_ids)


class RoutedExpertsTransfer:
    """Moves each forward's scheduled rows to the host, with their slots.

    One send and one receive per forward. With deferred outputs the rows come
    back a forward late, with that forward's tokens or ahead of them; the
    slots travel with the rows, so no output has to carry particular ones.
    """

    def __init__(
        self,
        capture: RoutedExpertsCapture,
        stream: torch.cuda.Stream,
        deferred: bool,
    ):
        self.capture = capture
        self.deferred = deferred
        self._queue = D2HQueue(capture.buffer.numel(), stream)
        self._slots: deque[np.ndarray] = deque()

    def send(self, batch) -> None:
        """Once the forward is enqueued: copy out the rows `batch` scheduled."""
        # Warmup and dummy batches have none, but still take their turn.
        slots = getattr(batch, "routed_slots", None)
        if slots is None:
            slots = _NO_SLOTS
        self._queue.send(self.capture.rows(len(slots)))
        self._slots.append(slots)

    def receive(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The oldest rows due now, as (slots, routes)."""
        if self.deferred and len(self._slots) < 2:
            return None
        routes = self._queue.receive()
        slots = self._slots.popleft()
        return (slots, routes) if len(slots) else None

    def clean(self) -> None:
        self._queue.drain()
        self._slots.clear()


def routed_slots(window_starts, num_tokens, block_tables, block_size: int):
    """The KV slot of every row a batch forwards, in row order.

    Row j of request i holds position `window_starts[i] + j`; its slot is
    where that position sits in the request's block table.
    """
    counts = np.asarray(num_tokens, dtype=np.int64)
    if len(block_tables) != len(counts):
        raise ValueError(f"{len(block_tables)} block tables for {len(counts)} requests")
    if not len(counts):
        return _NO_SLOTS
    tables = [np.asarray(table, dtype=np.int32) for table in block_tables]
    lengths = np.fromiter(map(len, tables), dtype=np.int64, count=len(tables))
    request = np.repeat(np.arange(len(counts)), counts)
    first_row = np.cumsum(counts) - counts
    pos = (
        np.asarray(window_starts, dtype=np.int64)[request]
        + np.arange(len(request))
        - first_row[request]
    )
    block = pos // block_size
    if np.any(block >= lengths[request]):
        raise ValueError("a scheduled row lies past its request's block table")
    table_start = np.cumsum(lengths) - lengths
    block_ids = np.concatenate(tables)[table_start[request] + block]
    return block_ids.astype(np.int64) * block_size + pos % block_size


class RoutedExpertsStore:
    """The scheduler's rows, filed by KV slot."""

    def __init__(self, shape: RoutedExpertsShape, num_blocks: int, block_size: int):
        self.block_size = block_size
        # np.zeros maps pages lazily: only slots ever filed cost memory.
        self.by_slot = np.zeros(
            (num_blocks * block_size, shape.num_layers, shape.top_k),
            dtype=shape.numpy_dtype,
        )

    @classmethod
    def from_config(cls, config) -> "RoutedExpertsStore":
        shape = RoutedExpertsShape.from_hf_config(get_hf_text_config(config.hf_config))
        return cls(shape, config.num_kvcache_blocks, config.kv_cache_block_size)

    def slots(self, batch, seqs: dict) -> np.ndarray:
        """The slots of the rows `batch` forwards; `seqs` by request id."""
        return routed_slots(
            batch.window_starts,
            batch.num_scheduled_tokens,
            [seqs[req_id].block_table for req_id in batch.req_ids],
            self.block_size,
        )

    def file(self, routed: tuple[np.ndarray, np.ndarray] | None) -> None:
        """File one forward's (slots, routes), as the runner returned them."""
        if routed is None:
            return
        slots, routes = routed
        if len(slots) != len(routes):
            raise ValueError(f"{len(routes)} routed rows for {len(slots)} slots")
        self.by_slot[slots] = routes

    def read(
        self, block_table, num_rows: int, kept: np.ndarray | None = None
    ) -> np.ndarray:
        """A request's rows 0 to `num_rows - 1`, through its block table; the first
        `len(kept)` from `kept`, the rows it had when preempted, which its
        recompute filed over with its own."""
        table = np.asarray(block_table, dtype=np.int64)
        pos = np.arange(num_rows)
        block = pos // self.block_size
        if num_rows and block[-1] >= len(table):
            raise ValueError(
                f"{num_rows} routed rows need {block[-1] + 1} blocks; "
                f"the request holds {len(table)}"
            )
        rows = self.by_slot[table[block] * self.block_size + pos % self.block_size]
        if kept is not None:
            n = min(len(kept), num_rows)
            rows[:n] = kept[:n]
        return rows
