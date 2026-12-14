# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Return, with each finished request, rows its layers computed for every token.

What an RL trainer replays so the forward it trains on makes the discrete
choices the rollout sampled with: the experts each MoE layer routed a token to
(`routed_experts.py`), the compressed rows each DeepSeek-V4 indexer selected
for it (`indexer_topk.py`). Both are `[tokens, layers, top_k]` integers and
take one path, vLLM's for routed experts:

- every layer writes its rows into one persistent GPU buffer
  (`TokenRowsCapture`), row for row with the forward;
- the runner copies the rows a batch scheduled to the host
  (`TokenRowsTransfer`), a forward late when outputs are deferred;
- the scheduler files them under their KV slots (`TokenRowsStore`) and, when a
  request finishes, reads its rows back through its block table.

Filing by KV slot keeps the rows a request did not compute itself: a
prefix-cache hit reads what the block's first owner filed. A preempted request's
recompute files over its own rows, so the scheduler keeps the rows it had when
preempted and reads those first. Weight updates and sleep clear the prefix
index, so no hit reads a row from older weights.
"""

import mmap
from collections import deque

import numpy as np
import torch

from atom.model_engine.output_transfer import D2HQueue
from atom.utils import get_hf_text_config

_NO_SLOTS = np.empty(0, dtype=np.int64)


def token_rows_refusal(config) -> str | None:
    """The feature in `config` that keeps a forward's rows from being returned,
    or None.

    Each one runs a layer on part of a forward's rows (TBO, sequence or
    context parallel), on rows this scheduler never files (drafts, another
    engine's prefill, a DP peer's), or on another rank (PP). A replay forwards
    rows below a prefix hit again, from less context than their first forward
    had, and would file them over the rows the hit reads.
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
        (config.enable_tbo or config.enable_tbo_decode, "two-batch overlap"),
        (config.pipeline_parallel_size > 1, "pipeline parallelism"),
        (config.sequence_parallel_size > 1, "sequence parallelism"),
        (
            config.prefill_context_parallel_size > 1
            or config.decode_context_parallel_size > 1,
            "context parallelism",
        ),
        (config.replay_history_tokens > 0, "replayed n-gram history"),
        (config.state_replay_tokens > 0, "bounded state replay"),
    )
    return next((why for refused, why in refusals if refused), None)


class TokenRowsCapture:
    """The GPU rows a forward's layers write into, `shape.num_layers` x
    `shape.top_k` per token.

    Persistent, so a captured CUDA graph replays into the buffer it recorded.
    Row r is forward row r; a padded graph's extra rows land past the
    scheduled ones and are never read.
    """

    def __init__(self, shape, max_rows: int, device):
        self.shape = shape
        self.buffer = torch.zeros(
            (max_rows, shape.num_layers, shape.top_k),
            dtype=shape.torch_dtype,
            device=device,
        )

    def layer_rows(self, rows: int, column: int) -> torch.Tensor:
        """Where the layer in `column` writes a forward of `rows` rows."""
        if rows > self.buffer.shape[0]:
            raise RuntimeError(
                f"a forward of {rows} rows exceeds the {self.buffer.shape[0]} "
                "rows the capture holds"
            )
        return self.buffer[:rows, column]

    def rows(self, n: int) -> torch.Tensor:
        """The first `n` rows, copied where the next forward cannot reach."""
        return self.buffer[:n].clone()


class TokenRowsTransfer:
    """Moves each forward's scheduled rows to the host, with their slots.

    One send and one receive per forward. With deferred outputs the rows come
    back a forward late, with that forward's tokens or ahead of them; the
    slots travel with the rows, so no output has to carry particular ones.
    """

    def __init__(
        self,
        capture: TokenRowsCapture,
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
        slots = getattr(batch, "row_slots", None)
        if slots is None:
            slots = _NO_SLOTS
        self._queue.send(self.capture.rows(len(slots)))
        self._slots.append(slots)

    def receive(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The oldest rows due now, as (slots, rows)."""
        if self.deferred and len(self._slots) < 2:
            return None
        rows = self._queue.receive()
        slots = self._slots.popleft()
        return (slots, rows) if len(slots) else None

    def clean(self) -> None:
        self._queue.drain()
        self._slots.clear()


def row_slots(window_starts, num_tokens, block_tables, block_size: int):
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


def _unreserved_zeros(shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    """Zeros whose pages are mapped as they are written and never reserved.

    A row for every slot of the KV pool is address space, not memory: only
    the slots ever filed are touched. The indexer's rows for a whole pool
    exceed a node's RAM, a size `np.zeros` is refused.
    """
    nbytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    # Python names the flag from 3.13 on.
    no_reserve = getattr(mmap, "MAP_NORESERVE", 0x4000)
    pages = mmap.mmap(
        -1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | no_reserve
    )
    return np.frombuffer(pages, dtype=dtype).reshape(shape)


class TokenRowsStore:
    """The scheduler's rows, filed by KV slot."""

    def __init__(self, shape, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.by_slot = _unreserved_zeros(
            (num_blocks * block_size, shape.num_layers, shape.top_k),
            shape.numpy_dtype,
        )

    @classmethod
    def from_config(cls, config, shape) -> "TokenRowsStore":
        """The store of `shape`'s rows (`RoutedExpertsShape`,
        `IndexerTopkShape`) for `config`'s model and KV pool."""
        rows = shape.from_hf_config(get_hf_text_config(config.hf_config))
        return cls(rows, config.num_kvcache_blocks, config.kv_cache_block_size)

    def file(self, filed: tuple[np.ndarray, np.ndarray] | None) -> None:
        """File one forward's (slots, rows), as the runner returned them."""
        if filed is None:
            return
        slots, rows = filed
        if len(slots) != len(rows):
            raise ValueError(f"{len(rows)} rows for {len(slots)} slots")
        self.by_slot[slots] = rows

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
                f"{num_rows} rows need {block[-1] + 1} blocks; "
                f"the request holds {len(table)}"
            )
        rows = self.by_slot[table[block] * self.block_size + pos % self.block_size]
        if kept is not None:
            n = min(len(kept), num_rows)
            rows[:n] = kept[:n]
        return rows
