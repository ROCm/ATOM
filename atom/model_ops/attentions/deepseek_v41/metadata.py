# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Request spans shared by CSA2 paging, compression and Engram staging."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NamedTuple, Protocol

import numpy as np
import torch

from atom.model_ops.attentions.token_layout.batch_ids import build_query_layout
from atom.model_ops.attentions.token_layout.prefill import prefill_positions
from atom.utils import CpuGpuBuffer
from atom.utils.block_tables import block_table_state


class TileWorkspace(Protocol):
    def unit_table(self, ratio: int, tokens: int, width: int) -> torch.Tensor: ...


@dataclass(frozen=True)
class RequestSpan:
    request_id: int
    position: int
    offset: int
    length: int
    slot: int

    @property
    def end(self):
        return self.position + self.length

    @property
    def token_slice(self):
        return slice(self.offset, self.offset + self.length)


@dataclass
class BatchStep:
    """One forward's shape, in rows the kernels run rather than tokens owned.

    Every tensor here spans the forward's own width -- `running_tokens` rows
    and `running_bs` requests -- and not the scheduled batch, because a
    captured graph replays the width it was captured at whatever the batch
    turns out to be. The tail past `scheduled_tokens` is padding: a token
    there carries batch id -1, which is what the scatters bail on, and a
    padding request has zero query length.
    """

    requests: tuple[RequestSpan, ...]
    positions: torch.Tensor
    cu_seqlens_q: torch.Tensor
    slots: torch.Tensor
    batch_ids: torch.Tensor
    block_tables: torch.Tensor
    # Tokens the requests own, against `running_tokens` rows the forward runs.
    scheduled_tokens: int = 0
    # Rows per request this forward runs -- the CUDAGraph query bucket, not
    # the longest request in the batch. A ragged verify step whose longest
    # request is shorter still replays the bucket's graph, so every shape
    # derived from it has to be the bucket's.
    max_q_len: int = 0
    # Everything below is one forward's, not one layer's. `visible` is
    # filled into fixed addresses before any layer runs; the rest, `indptrs`
    # included, are filled by the layer that gets there first and dropped by
    # `begin_forward`.
    selected: dict[int, torch.Tensor] = field(default_factory=dict)
    candidates: dict[int, torch.Tensor] = field(default_factory=dict)
    tiles: dict[int, torch.Tensor] = field(default_factory=dict)
    # candidate source layer -> its `CandidateBlocks`, bound for every layer
    # its candidates bound
    candidate_blocks: dict[int, object] = field(default_factory=dict)
    # First layer of an index group -> the `(prefix, pptr, extend, eptr)` one
    # launch wrote for the whole run.
    group_indices: dict[int | tuple[int, str], tuple[torch.Tensor, ...]] = field(
        default_factory=dict
    )
    # A split decode's window rows (`indices.build_window_rows`), every layer's.
    window_rows: torch.Tensor | None = None
    # One layer's live Q/KV preparation, consumed after the side-stream join.
    attention_inputs: tuple | None = None
    # Reusable raw storage for one layer's live SWA history/current-KV source.
    # The serving cache binds the parent's; TBO gives each child its own.
    # Keep this across begin_forward: only its live views depend on the step.
    prefill_window_staging: torch.Tensor | None = None
    # Prefill snapshots the SWA history and commits the new ring rows in the
    # RoPE producer, so attention reads staging and no write follows it. Only
    # `_prepare_step` sets it. A bounded-replay tail, whose layers
    # record inside a request graph, is built apart and keeps the deferred commit.
    prefill_window_fusion: bool = False
    # A bounded-replay forward's `ReplayPlan` (`models.deepseek_v41.
    # bounded_replay`): the rows its decoder ran on (`decoder_step`). None
    # where the forward did not replay.
    replay: object | None = None
    # The `ReplayPlan` a replaying prefill's decoder would run, as the backend
    # published it (`DeepseekV41MetadataBuilder._publish_decoder`): one set of
    # addresses for every such step. None where no replay can run.
    decoder: object | None = None
    # The forward's standalone indexer (`deepseek_v41.mono.indexer.MonoIndexer`)
    # where it serves this step's selecting layers, set for that forward by the
    # wrapper that routed the step (`MonoIndexerModel`); None: the native one.
    indexer: object | None = None
    indptrs: dict[int, tuple] = field(default_factory=dict)
    tail_plans: dict | None = None
    # A8W4 separates CSA/SWA even when the same step also uses the BF16
    # adapter (for example, an ASM query shape outside its supported range).
    a8w4_indptrs: dict[int, tuple] = field(default_factory=dict)
    # ratio -> [width] int32: compressed rows each query row may see. Worked
    # out on the host, where `positions` is staged and where RoPE takes its
    # own, so this adds no second source of truth.
    visible: dict[int, torch.Tensor] = field(default_factory=dict)
    # ratio -> CompressPlan. One per distinct compression ratio in the model,
    # built once per forward and read by every owner that shares that ratio.
    plans: dict[int, object] = field(default_factory=dict)
    tentative: bool = False
    # A one-token prefill, parent or microbatch, must not select decode kernels.
    is_prefill: bool = False
    # Queries per `packed_prefill` chunk of a step that prefills
    # (`prefill_tile`), set by the metadata builder.
    query_tile: int = 32
    # Where each request starts, on the host. Built for `prefill_positions`
    # anyway, and published so the state lifecycle compares against the same
    # array rather than walking the spans again per forward.
    request_positions: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int32)
    )
    # Host, per request, filled by `begin_step` (a bounded-replay row step
    # has none). `request_floors`: the lowest position it has a window row at,
    # above 0 for a forward recomputing rows below where it resumed
    # (`Sequence.replay_until`), which starts there. `request_cached_until`:
    # for such a forward whose state came with it, where it resumed -- its
    # ring already holds every row below, exact, and keeps them -- 0 for every
    # other (`swa_cached_until`). `request_finals`: whether its forward ends
    # its prompt. `start_histories`: the Engram history a recomputing forward
    # starts its slot's cursor at, if any request runs one.
    request_floors: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int32)
    )
    request_cached_until: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int32)
    )
    request_finals: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.bool_)
    )
    start_histories: np.ndarray | None = None
    # Host, per request: where a recomputing forward resumed, below which its
    # compress plans write nothing (`make_compress_plans`' `write_from`); None
    # when no request recomputes. A TBO child plans its slice from these.
    request_resumes: np.ndarray | None = None
    # buffer name -> GPU view of what a step planner (`add_step_planner`)
    # laid out for this step; absent when it planned nothing
    planned: dict[str, torch.Tensor] = field(default_factory=dict)
    # name -> what a step planner worked out on the host (`StepPlan.host`)
    planned_host: dict[str, object] = field(default_factory=dict)
    # TBO keeps memoized tile tables in a disjoint part of the parent budget,
    # and its indptrs in buffers of each microbatch's own.
    tile_workspace: TileWorkspace | None = None
    indptr_buffers: dict[int, tuple] | None = None
    # [requests] int32: the lowest position whose window row a request's
    # queries may read (SGLang's `swa_replay_start`). Zeros (the cache's fixed
    # buffer, so a capture records one address) except on a bounded-replay
    # tail step (`models.deepseek_v41.bounded_replay`), whose decoder layers
    # wrote no window row below the tail, and `request_floors`'.
    swa_replay_start: torch.Tensor | None = None
    # [requests] int32, `request_cached_until` on the device: zeros (as
    # `swa_replay_start`) but where a forward recomputes rows below a point
    # its ring already holds. Its rows from there on read the ring below it,
    # and only they are written to the ring.
    swa_cached_until: torch.Tensor | None = None

    def begin_forward(self):
        """Drop what the last forward over this step worked out.

        A capture runs the model twice on one step, so a table surviving into
        the recorded pass is a kernel that pass skips -- absent from the graph,
        and read at capture-time values on every replay.
        """
        self.selected.clear()
        self.candidates.clear()
        self.indptrs = {}
        self.a8w4_indptrs = {}
        self.tiles.clear()
        self.candidate_blocks.clear()
        self.group_indices.clear()
        self.window_rows = None
        self.attention_inputs = None
        self.replay = None

    @property
    def running_tokens(self):
        return self.positions.numel()

    @property
    def decoder_step(self) -> "BatchStep":
        """The step the decoder's layers ran this forward: a bounded replay's
        tail, else this step. Its requests' rows (``[0, scheduled_tokens)``)
        are the rows those layers' DSpark taps hold, which the draft's window
        takes after the forward."""
        return self if self.replay is None else self.replay.tail

    @property
    def scheduled_bs(self):
        return len(self.requests)

    @property
    def decode(self):
        # Verification has ring slack for the entire tentative block. All rows
        # can use the same causal paged-decode kernel as autoregressive decode.
        return self.tentative or (
            not self.is_prefill
            and all(request.length == 1 for request in self.requests)
        )


class StepPlan(NamedTuple):
    """What a step planner (`add_step_planner`) laid out for a step: the rows
    each of its buffers publishes, by name, and what it worked out on the
    host, by name (`BatchStep.planned_host`)."""

    rows: dict[str, int]
    host: Mapping[str, object] = MappingProxyType({})


def visible_buffer_name(ratio):
    """One spelling for the buffer the builder declares and this module fills."""
    return f"v41_index_visible_{ratio}"


def stage_positions(
    requests,
    buffers,
    cu,
    lengths,
    running_tokens,
    ratios,
    planners,
    *,
    publication_group=None,
    buffer_prefix="",
):
    """Stage what a step's rows owe their positions: the positions, each
    ratio's visible counts, and the planners' tables laid out over them,
    counting the planner buffers into ``publication_group`` (or publishing them
    directly when ungrouped). Returns ``(starts, planned views, planned host)``."""
    scheduled_bs, scheduled_tokens = len(requests), int(lengths.sum())
    positions = buffers["positions"]
    starts = np.asarray([span.position for span in requests], dtype=positions.np.dtype)
    prefill_positions(
        np.arange(scheduled_tokens, dtype=positions.np.dtype),
        starts,
        cu[: scheduled_bs + 1],
        lengths,
        out=positions.np[:scheduled_tokens],
    )
    positions.np[scheduled_tokens:running_tokens] = 0
    for ratio in ratios:
        # Padding rows hold position 0 and earn that position's count; the
        # scorer reaches them with no visible columns either way. Written
        # through the destination, which narrows serving's int64 positions to
        # the int32 the scorer reads and spares an expression's temporaries.
        visible = buffers[visible_buffer_name(ratio)].np[:running_tokens]
        np.add(positions.np[:running_tokens], 1, out=visible)
        if ratio != 1:
            np.floor_divide(visible, ratio, out=visible)
    # Planners read the rows staged above and publish with them.
    planned_counts, planned_host = {}, {}
    for planner in planners:
        plan = planner(buffers, running_tokens)
        planned_counts.update(plan.rows)
        planned_host.update(plan.host)
    if not planned_counts:
        return starts, {}, planned_host
    if publication_group is not None:
        publication_group.set_counts(
            {f"{buffer_prefix}{name}": count for name, count in planned_counts.items()}
        )
        planned = {
            name: publication_group.members[
                publication_group.indices[f"{buffer_prefix}{name}"]
            ].destination[:count]
            for name, count in planned_counts.items()
        }
    else:
        planned = {
            name: buffers[name].copy_to_gpu(count)
            for name, count in planned_counts.items()
        }
    return starts, planned, planned_host


def prepare_batch_step(
    requests,
    device,
    *,
    block_tables,
    page_limit=None,
    tentative=False,
    is_prefill=False,
    buffers=None,
    buffer_prefix="",
    running_bs=None,
    running_tokens=None,
    max_q_len=None,
    state_slot_out=None,
    ratios=(),
    publication_group=None,
    query_prefix_ready=False,
    planners=(),
    defer_positions=False,
):
    """Stage request metadata using the same persistent buffers/layout as V4.

    The serving builder owns buffers; isolated cache callers may allocate private
    ones. CPU request spans remain available for Engram and state lifecycle work.
    The published views span the forward's full width, padding included, since
    that is the width its kernels run; the backing token map uses V4's -1
    padding sentinel and block-table stride stays fixed across steps.
    `planners` are called as `planner(buffers, running_tokens)` once the rows
    are staged, return a `StepPlan`, and need the serving buffers. When
    ``defer_positions`` is True (requires ``publication_group``), staging of
    positions, visibility, and `planners` is skipped for `_settle_heads`.
    With ``publication_group`` the step is only counted into it: the caller
    publishes the group before any GPU use.
    """
    if defer_positions and publication_group is None:
        raise ValueError("defer_positions requires a publication_group")
    scheduled_bs = len(requests)
    lengths = np.asarray([span.length for span in requests], dtype=np.int32)
    scheduled_tokens = int(lengths.sum())
    running_bs = scheduled_bs if running_bs is None else running_bs
    running_tokens = scheduled_tokens if running_tokens is None else running_tokens
    if running_bs < scheduled_bs or running_tokens < scheduled_tokens:
        raise ValueError("Request metadata exceeds the declared batch/token capacity")
    if max_q_len is not None and lengths.size and max_q_len < int(lengths.max()):
        raise ValueError("A request is longer than the query width this forward runs")
    if buffers is None:
        width = max((len(row) for row in block_tables), default=0)
        shapes = {
            "positions": (running_tokens,),
            "cu_seqlens_q": (running_bs + 1,),
            "batch_id_per_q_token": (running_tokens,),
            "block_tables": (running_bs, width),
            **{visible_buffer_name(ratio): (running_tokens,) for ratio in ratios},
        }
        buffers = {
            name: CpuGpuBuffer(
                *shape,
                dtype=torch.int32,
                device=device,
                pin_memory=torch.device(device).type != "cpu",
            )
            for name, shape in shapes.items()
        }
    required = {
        "positions": running_tokens,
        "cu_seqlens_q": running_bs + 1,
        "batch_id_per_q_token": running_tokens,
        "block_tables": running_bs,
        **{visible_buffer_name(ratio): running_tokens for ratio in ratios},
    }
    for name, count in required.items():
        if count > buffers[name].np.shape[0]:
            raise ValueError(f"{name} metadata buffer cannot hold {count} rows")
    if publication_group is not None:
        publication_group.check_writable()
    tables = block_table_state(buffers["block_tables"]).prepare(
        block_tables, pad_to=running_bs, page_limit=page_limit
    )
    # The serving buffers' query metadata (`cu_seqlens_q`, the token map) is
    # the step's own (`prepare_query_metadata`): ``query_prefix_ready``. A row
    # domain's and an isolated caller's are built here.
    cu = buffers["cu_seqlens_q"]
    batches = buffers["batch_id_per_q_token"]
    if not query_prefix_ready:
        for staged in (cu, batches):
            staged.acquire_write()
        build_query_layout(
            lengths,
            running_bs,
            running_tokens,
            cu_seqlens_q=cu.np,
            batch_ids=batches.np,
        )
    else:
        del required["batch_id_per_q_token"]
    if defer_positions:
        starts = np.empty(0, dtype=buffers["positions"].np.dtype)
        planned, planned_host = {}, {}
    else:
        starts, planned, planned_host = stage_positions(
            requests,
            buffers,
            cu.np,
            lengths,
            running_tokens,
            ratios,
            planners,
            publication_group=publication_group,
            buffer_prefix=buffer_prefix,
        )
    if state_slot_out is None:
        # Isolated eager cache callers have no metadata builder. Serving passes
        # the already-published V4 state_slot_out view; it is never restaged here.
        # Padded to the same width serving publishes, so a caller that asks for
        # a wider forward than its batch gets the shape the kernels will see.
        state_slot_out = torch.tensor(
            [span.slot for span in requests] + [0] * (running_bs - scheduled_bs),
            dtype=torch.int32,
            device=device,
        )
    if publication_group is not None:
        # A TBO microbatch's group names its members `{buffer_prefix}name`
        # (`ub{i}_positions`, ...); find them by the parent's names. Members
        # staged by the builder (plans, state slots, Engram rows) keep their
        # counts in this combined publication.
        members = {
            name: publication_group.members[publication_group.indices[key]]
            for name in required
            if (key := f"{buffer_prefix}{name}") in publication_group.indices
        }
        publication_group.set_counts(
            {
                f"{buffer_prefix}{name}": required[name]
                for name in members
                if name != "block_tables"
            }
        )
        if "block_tables" in members:
            tables.stage(running_bs, publication_group)
        published = {
            name: member.destination[: required[name]]
            for name, member in members.items()
        }
    else:
        published = {
            name: buffers[name].copy_to_gpu(count)
            for name, count in required.items()
            if name not in ("block_tables", "cu_seqlens_q")
        }
    # The query metadata no group carried: already published, or built above.
    for name, staged, count in (
        ("cu_seqlens_q", cu, running_bs + 1),
        ("batch_id_per_q_token", batches, running_tokens),
    ):
        if name not in published:
            published[name] = (
                staged.gpu[:count] if query_prefix_ready else staged.copy_to_gpu(count)
            )
    if "block_tables" not in published:
        published["block_tables"] = tables.publish(running_bs)
    slots = (
        state_slot_out
        if state_slot_out.shape[0] == running_bs
        else state_slot_out[:running_bs]
    )
    return BatchStep(
        requests,
        published["positions"],
        published["cu_seqlens_q"],
        slots,
        published["batch_id_per_q_token"],
        published["block_tables"],
        scheduled_tokens=scheduled_tokens,
        max_q_len=(
            max((span.length for span in requests), default=0)
            if max_q_len is None
            else max_q_len
        ),
        tentative=tentative,
        is_prefill=is_prefill,
        visible={ratio: published[visible_buffer_name(ratio)] for ratio in ratios},
        request_positions=starts,
        planned=planned,
        planned_host=planned_host,
    )
