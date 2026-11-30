# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Complete AITER QSA indexers with request-owned eight-slot pending state."""

import functools
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import torch
import triton
import triton.language as tl

from atom.utils import envs
from atom.utils.custom_register import direct_register_custom_op

RING_SLOTS = 8
SELECTION_WIDTH = 2051
_SPLIT_MIN_ROWS = 2048
_SPLIT_MIN_KEYS_PER_ROW = 32768


@functools.cache
def _apis():
    from aiter.ops.qsa import qsa_decode_indexer, qsa_prefill_indexer

    return qsa_prefill_indexer, qsa_decode_indexer


def check_device(device):
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("ATOM_QSA_AITER_INDEXER=1 requires MI308X gfx942 with 80 CUs")
    props = torch.cuda.get_device_properties(device)
    if props.gcnArchName.split(":")[0] != "gfx942" or props.multi_processor_count != 80:
        raise ValueError("ATOM_QSA_AITER_INDEXER=1 requires MI308X gfx942 with 80 CUs")
    _apis()


@dataclass
class IndexerState:
    key: torch.Tensor
    rope: torch.Tensor
    compressed: torch.Tensor
    cos_sin: torch.Tensor
    axis_map: torch.Tensor


def bind_state(indexer, key, rope, compressed):
    """Bind pool storage; only the layer's rotary lookup is materialized."""
    shape = (
        indexer.index_n_heads,
        indexer.index_kv_heads,
        indexer.index_head_dim,
        indexer.compress_ratio,
        indexer.token_topk,
    )
    if shape != (4, 1, 128, 4, 2048):
        raise ValueError(f"AITER QSA requires (4,1,128,4,2048), got {shape}")
    for name, tensor in (("pending keys", key), ("compressed keys", compressed)):
        if (
            tensor.dtype != torch.bfloat16
            or tensor.ndim != 3
            or tensor.shape[1:] != (1, 128)
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"AITER QSA {name} must be contiguous BF16 [slots,1,128]")
    if key.shape[0] % RING_SLOTS or rope.shape != (key.shape[0], 3):
        raise ValueError("AITER QSA needs eight key/RoPE slots per request")
    rotary = indexer.rotary_emb
    prepare_rope(rotary)
    return IndexerState(
        key, rope, compressed, rotary._atom_qsa_cos_sin, rotary._atom_qsa_axis_map
    )


def prepare_rope(rotary):
    """Build the shared lookup during model loading, before KV pool sizing."""
    if hasattr(rotary, "_atom_qsa_cos_sin"):
        return
    if not rotary.is_neox_style or rotary.rotary_dim != 64:
        raise ValueError("AITER QSA requires NeoX RoPE with rotary_dim=64")
    sections = getattr(rotary, "mrope_section", None)
    axis = torch.zeros(32, dtype=torch.int32)
    if sections:
        if len(sections) != 3 or sum(sections) != 32:
            raise ValueError("QSA MRoPE sections must cover 32 rotary pairs")
        t, h, w = (int(n) for n in sections)
        if getattr(rotary, "mrope_interleaved", False):
            pairs = torch.arange(32)
            axis[(pairs % 3 == 1) & (pairs < h * 3)] = 1
            axis[(pairs % 3 == 2) & (pairs < w * 3)] = 2
        else:
            axis[t : t + h] = 1
            axis[t + h :] = 2
    # ATOM exposes separate cos/sin views, including the YaRN-scaled values.
    cos_sin = torch.cat(
        (rotary.cos_cache.reshape(-1, 32), rotary.sin_cache.reshape(-1, 32)), dim=1
    ).to(dtype=torch.bfloat16)
    rotary.register_buffer("_atom_qsa_cos_sin", cos_sin, persistent=False)
    rotary.register_buffer(
        "_atom_qsa_axis_map", axis.to(cos_sin.device), persistent=False
    )


@dataclass
class PrefillMetadata:
    state_slots: torch.Tensor
    write_locs: torch.Tensor
    member_rows: torch.Tensor
    group_sequences: torch.Tensor
    group_ends: torch.Tensor
    token_slot_table: torch.Tensor
    seq_lens: tuple[int, ...]
    extend_lens: tuple[int, ...]
    logical_positions: torch.Tensor

    def for_tokens(self, rows):
        if rows < sum(self.extend_lens):
            raise ValueError("Cannot truncate live QSA prefill rows")
        return self


@functools.lru_cache(maxsize=8)
def _prefill_group_layout(queries, prefixes, device, stream):
    """Immutable group metadata, shared only by calls on the same stream."""
    query = np.asarray(queries, dtype=np.int64)
    prefix = np.asarray(prefixes, dtype=np.int64)
    counts = query // 4
    groups = int(counts.sum())
    owner = np.repeat(np.arange(len(query), dtype=np.int64), counts)
    first = (np.arange(groups, dtype=np.int64) - (counts.cumsum() - counts)[owner]) * 4
    # Views into one upload; no device scatter or request-owned addresses.
    host = torch.empty(
        len(query) + 3 * groups, dtype=torch.int64, device="cpu", pin_memory=True
    )
    packed = host.numpy()
    packed[: len(query)] = query + prefix
    packed[len(query) : len(query) + groups] = (query.cumsum() - query)[owner] + first
    packed[len(query) + groups : len(query) + 2 * groups] = owner
    packed[len(query) + 2 * groups :] = prefix[owner] + first + 3
    uploaded = host.to(device, non_blocking=True)
    return uploaded.split((len(query), groups, groups, groups))


def prefill_metadata(qsa, req_pool_indices, req_to_token, queries, prefixes):
    queries, prefixes = tuple(queries), tuple(prefixes)
    if len(queries) != len(prefixes) or any(p % 4 for p in prefixes):
        raise ValueError("AITER QSA prefill needs prefixes aligned to four tokens")
    if any(q < 0 or p < 0 for q, p in zip(queries, prefixes)):
        raise ValueError("AITER QSA prefill lengths must be nonnegative")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Build AITER QSA prefill metadata before graph capture")
    lengths = tuple(q + p for q, p in zip(queries, prefixes))
    rows = sum(queries)
    device = qsa.slot_mapping.device
    seq_lens, members, sequences, ends = _prefill_group_layout(
        queries, prefixes, device, torch.cuda.current_stream(device).cuda_stream
    )
    logical = qsa.logical_positions[:rows].contiguous()
    batch_ids = qsa.token_to_req[:rows].long()
    requests = req_pool_indices[: len(queries)].long()
    row_requests = requests[batch_ids]
    row_lengths = seq_lens[batch_ids]
    # Completed groups read raw keys directly from this QK batch. Only its
    # incomplete tail must survive in the request ring; other rows use dump 0.
    pending = logical >= row_lengths // 4 * 4
    state_slots = torch.where(
        pending, row_requests * RING_SLOTS + logical % RING_SLOTS, logical % RING_SLOTS
    )
    writes = (qsa.slot_mapping[members + 3] // 4).to(torch.int32)
    table = (
        req_to_token[:, : max(lengths, default=0)]
        .index_select(0, requests)
        .to(torch.int32)
    )
    return PrefillMetadata(
        state_slots,
        writes,
        members,
        sequences,
        ends,
        table,
        lengths,
        queries,
        logical,
    )


@dataclass
class DecodeMetadata:
    state_slots: torch.Tensor
    write_locs: torch.Tensor
    group_locs: torch.Tensor
    page_table: torch.Tensor
    lengths: torch.Tensor
    seq_lens: torch.Tensor
    logical_positions: torch.Tensor
    verify: bool = False

    @classmethod
    def allocate(cls, rows, pages, device):
        def empty(shape, dtype=torch.int32):
            return torch.empty(shape, dtype=dtype, device=device)

        return cls(
            empty((rows,), torch.int64),
            empty((rows,)),
            empty((rows, 4)),
            empty((rows, pages)),
            empty((rows,)),
            empty((rows,)),
            empty((rows,), torch.int64),
        )

    def for_tokens(self, rows):
        return replace(
            self,
            **{
                name: getattr(self, name)[:rows]
                for name in (
                    "state_slots",
                    "write_locs",
                    "group_locs",
                    "page_table",
                    "lengths",
                    "seq_lens",
                    "logical_positions",
                )
            },
        )


@triton.jit
def _decode_metadata_kernel(
    TokenToReq,
    Logical,
    Slots,
    SeqLens,
    Requests,
    Pages,
    StateSlots,
    Writes,
    Groups,
    Table,
    Lengths,
    RowSeqLens,
    RowLogical,
    page_stride: tl.constexpr,
    pages: tl.constexpr,
    table_stride: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    batch = tl.load(TokenToReq + row)
    pos = tl.load(Logical + row)
    slot = tl.load(Slots + row)
    valid = (batch >= 0) & (pos >= 0) & (slot > 0)
    request = tl.load(Requests + batch, mask=valid, other=0).to(tl.int64)
    limit = tl.load(SeqLens + batch, mask=valid, other=0)
    visible = tl.where(valid, tl.minimum(pos + 1, limit), 0).to(tl.int32)
    position = tl.where(valid, pos, 0).to(tl.int64)
    if tile == 0:
        tl.store(StateSlots + row, request * 8 + position % 8)
        boundary = valid & ((pos + 1) % 4 == 0)
        tl.store(Writes + row, tl.where(boundary, slot // 4, 0).to(tl.int32))
        member = tl.arange(0, 4)
        member_pos = tl.maximum(position - 3 + member, 0)
        tl.store(Groups + row * 4 + member, (request * 8 + member_pos % 8).to(tl.int32))
        tl.store(Lengths + row, visible // 4)
        tl.store(RowSeqLens + row, visible)
        tl.store(RowLogical + row, position)
    column = tile * BLOCK + tl.arange(0, BLOCK)
    page = tl.load(
        Pages + batch * page_stride + column, mask=valid & (column < pages), other=0
    )
    tl.store(
        Table + row * table_stride + column, tl.maximum(page, 0), mask=column < pages
    )


def decode_metadata(qsa, req_pool_indices, *, verify, out=None):
    rows, pages = qsa.slot_mapping.numel(), qsa.block_tables.shape[1]
    if out is None:
        out = DecodeMetadata.allocate(rows, pages, qsa.slot_mapping.device)
    if out.state_slots.numel() < rows or out.page_table.shape[1] != pages:
        raise ValueError("AITER QSA decode metadata capacity changed after capture")
    view = out.for_tokens(rows)
    view.verify = verify
    if rows:
        _decode_metadata_kernel[(rows, triton.cdiv(pages, 256))](
            qsa.token_to_req,
            qsa.logical_positions,
            qsa.slot_mapping,
            qsa.seq_lens,
            req_pool_indices,
            qsa.block_tables,
            view.state_slots,
            view.write_locs,
            view.group_locs,
            view.page_table,
            view.lengths,
            view.seq_lens,
            view.logical_positions,
            qsa.block_tables.stride(0),
            pages,
            view.page_table.stride(0),
            BLOCK=256,
            num_warps=4,
        )
    return view


def _prefill(
    qk: torch.Tensor,
    positions: torch.Tensor,
    logical_positions: torch.Tensor,
    state_slots: torch.Tensor,
    key_state: torch.Tensor,
    rope_state: torch.Tensor,
    compressed: torch.Tensor,
    write_locs: torch.Tensor,
    member_rows: torch.Tensor,
    group_sequences: torch.Tensor,
    group_ends: torch.Tensor,
    token_slot_table: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_eps: float,
    k_eps: float,
    seq_lens: list[int],
    extend_lens: list[int],
    first: int,
    end: int,
    out: torch.Tensor,
) -> None:
    if positions.ndim == 1:
        rope_matrix = positions[:, None].expand(-1, 3).contiguous()
    else:
        rope_matrix = positions.expand(3, -1).transpose(0, 1).contiguous()
    _apis()[0](
        qk,
        heads=4,
        positions=positions,
        logical_positions=logical_positions,
        state_slots=state_slots,
        key_state=key_state,
        rope_state=rope_state,
        compressed=compressed,
        write_locs=write_locs,
        member_rows=member_rows,
        group_sequences=group_sequences,
        group_ends=group_ends,
        rope_matrix=rope_matrix,
        token_slot_table=token_slot_table,
        cos_sin_cache=cos_sin_cache,
        axis_map=axis_map,
        q_weight=q_weight,
        k_weight=k_weight,
        q_eps=q_eps,
        k_eps=k_eps,
        seq_lens=seq_lens,
        extend_lens=extend_lens,
        row_range=(first, end),
        out=out,
    )


def _decode(
    qk: torch.Tensor,
    positions: torch.Tensor,
    logical_positions: torch.Tensor,
    state_slots: torch.Tensor,
    key_state: torch.Tensor,
    rope_state: torch.Tensor,
    compressed: torch.Tensor,
    write_locs: torch.Tensor,
    group_locs: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    seq_lens: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_eps: float,
    k_eps: float,
    verify: bool,
) -> torch.Tensor:
    return _apis()[1](
        qk,
        positions=positions,
        logical_positions=logical_positions,
        state_slots=state_slots,
        key_state=key_state,
        rope_state=rope_state,
        compressed=compressed,
        write_locs=write_locs,
        group_locs=group_locs,
        page_table=page_table,
        lengths=lengths,
        seq_lens=seq_lens,
        cos_sin_cache=cos_sin_cache,
        axis_map=axis_map,
        q_weight=q_weight,
        k_weight=k_weight,
        q_eps=q_eps,
        k_eps=k_eps,
        verify=verify,
    )


def _fake(qk, *args, **kwargs):
    return torch.empty(
        (qk.shape[0], SELECTION_WIDTH), dtype=torch.int32, device=qk.device
    )


def _prefill_fake(*args, **kwargs):
    return None


prefill_op = direct_register_custom_op(
    "atom_qsa_prefill_indexer",
    _prefill,
    mutates_args=["key_state", "rope_state", "compressed", "out"],
    fake_impl=_prefill_fake,
)
decode_op = direct_register_custom_op(
    "atom_qsa_decode_indexer",
    _decode,
    mutates_args=["key_state", "rope_state", "compressed"],
    fake_impl=_fake,
)


def select(indexer, state, metadata, hidden, positions, rows=None, *, out=None):
    """Projection stays in ATOM; AITER owns all indexer preparation and selection."""
    total_rows = hidden.shape[0]
    if total_rows == 0:
        if out is not None:
            return out
        return torch.empty(
            (0, SELECTION_WIDTH), dtype=torch.int32, device=hidden.device
        )
    if metadata is None:
        raise RuntimeError("AITER QSA caches are bound but forward metadata is missing")
    live_rows = (
        sum(metadata.extend_lens)
        if isinstance(metadata, PrefillMetadata)
        else total_rows
    )
    if live_rows == 0:
        if out is not None:
            return out.fill_(-1)
        return torch.full(
            (total_rows, SELECTION_WIDTH), -1, dtype=torch.int32, device=hidden.device
        )
    qk = indexer.index_qk_proj(hidden[:live_rows], otype=torch.bfloat16).contiguous()
    positions = positions[..., :live_rows].to(torch.int64)
    if positions.ndim == 2 and positions.shape[0] == 1:
        positions = positions[0]
    common = (
        qk,
        positions,
        metadata.logical_positions,
        metadata.state_slots,
        state.key,
        state.rope,
        state.compressed,
    )
    norm = (
        state.cos_sin,
        state.axis_map,
        indexer.q_layernorm.weight,
        indexer.k_layernorm.weight,
        indexer.q_layernorm.variance_epsilon,
        indexer.k_layernorm.variance_epsilon,
    )
    if isinstance(metadata, PrefillMetadata):
        first, end = (
            (0, live_rows)
            if rows is None
            else (min(rows.start, live_rows), min(rows.start + rows.chunk, live_rows))
        )
        result = (
            out
            if out is not None
            else torch.empty(
                (total_rows, SELECTION_WIDTH), dtype=torch.int32, device=hidden.device
            )
        )
        # The custom op writes the caller's tensor and returns no alias. This
        # lets Dynamo/functionalization track the output mutation explicitly.
        prefill_op(
            *common,
            metadata.write_locs,
            metadata.member_rows,
            metadata.group_sequences,
            metadata.group_ends,
            metadata.token_slot_table,
            *norm,
            list(metadata.seq_lens),
            list(metadata.extend_lens),
            first,
            end,
            result,
        )
        if live_rows < total_rows:
            result[live_rows:].fill_(-1)
    else:
        if rows is not None:
            raise ValueError("AITER QSA only shards query rows during prefill")
        result = decode_op(
            *common,
            metadata.write_locs,
            metadata.group_locs,
            metadata.page_table,
            metadata.lengths,
            metadata.seq_lens,
            *norm,
            metadata.verify,
        )
    return result


def _worth_splitting(seq_lens, extend_lens):
    rows = sum(extend_lens)
    keys = sum(e * (2 * s - e + 1) for s, e in zip(seq_lens, extend_lens)) // 8
    return rows >= _SPLIT_MIN_ROWS and keys >= _SPLIT_MIN_KEYS_PER_ROW * rows


def _indexer_tp_group():
    from aiter.dist.parallel_state import get_tp_group

    return get_tp_group()


def _prefill_split_group(metadata):
    # HC SP and indexer query sharding have separate policies, as in SGLang.
    if (
        not isinstance(metadata, PrefillMetadata)
        or not envs.ATOM_QSA_AITER_SPLIT_INDEXER
        or torch.compiler.is_compiling()
        or not _worth_splitting(metadata.seq_lens, metadata.extend_lens)
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    group = _indexer_tp_group()
    return group if group.world_size > 1 else None


def _split_prefill(layer, metadata, hidden, positions, group, out=None):
    rows = hidden.shape[0]
    share = -(-rows // group.world_size)
    padded = share * group.world_size
    first = share * group.rank_in_group
    gathered = (
        out
        if out is not None
        else torch.empty(
            (padded, SELECTION_WIDTH), dtype=torch.int32, device=hidden.device
        )
    )
    select(
        layer.indexer,
        layer.aiter_indexer_state,
        metadata,
        hidden,
        positions,
        SimpleNamespace(start=first, chunk=share),
        out=gathered,
    )
    if padded > rows:
        gathered[rows:].fill_(-1)
    # NCCL supports an in-place all-gather when the input is this rank's
    # slice of the destination. These are already-expanded int32 token IDs.
    local = gathered[first : first + share]
    comm = group._pynccl_comm(local.dtype)
    if comm is not None:
        comm.all_gather(gathered, local)
    else:
        torch.distributed.all_gather_into_tensor(
            gathered, local, group=group.device_group
        )
    return gathered[:rows]


def select_tokens(layer, qsa, hidden, positions, rows=None, out=None):
    # `rows` describes the caller's HC partition. It does not decide whether
    # the complete indexer splits its score/top-k work.
    del rows
    group = _prefill_split_group(qsa.aiter_indexer)
    direct_out = None
    if out is not None:
        if out.shape[0] != hidden.shape[0] or out.shape[1] < SELECTION_WIDTH:
            raise ValueError("AITER QSA output must have at least 2051 columns")
        out = out[:, :SELECTION_WIDTH]
        if (
            isinstance(qsa.aiter_indexer, PrefillMetadata)
            and out.dtype == torch.int32
            and out.device == hidden.device
            and out.is_contiguous()
            and (group is None or hidden.shape[0] % group.world_size == 0)
        ):
            direct_out = out
    if group is None:
        selected = select(
            layer.indexer,
            layer.aiter_indexer_state,
            qsa.aiter_indexer,
            hidden,
            positions,
            out=direct_out,
        )
    else:
        selected = _split_prefill(
            layer, qsa.aiter_indexer, hidden, positions, group, out=direct_out
        )
    if direct_out is not None:
        return selected
    if out is not None:
        out.copy_(selected)
        return out
    return selected
