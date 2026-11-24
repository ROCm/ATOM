"""Opt-in M3 candidate exchange: local top-k per shard, then a cross-rank merge.

The alternative to exchanging every block score. Each rank still scores all
index heads over its own 1/P of the context, but sends only its own top-k
candidates instead of the full score row, so the payload stops growing with
context. Correctness rests on one fact: a rank that keeps k candidates cannot
drop a global winner, because a block it discarded lost to k blocks it kept,
all of which are also in the global candidate set. Keeping k/P per rank would
NOT be safe -- the global top-k may lie entirely inside one shard.

Scores and ids travel as the packed int64 sort key the native selector already
uses, so the merge is another tl.topk over the same key space and the tie rule
survives the round trip unchanged.
"""

import torch
import triton
import triton.language as tl

from atom.model_ops.minimax_m3.index_topk import (
    DECODE_TOPK_NUM_WARPS,
    PAGES_PER_SPARSE_BLOCK,
    SCORE_KEY_BITS,
    _alloc_emit,
    _emit_sparse_block_table_row,
    _pack_score_key,
    _require_packable,
)

# Live blocks one _local_topk tile selects from; longer rows stream more tiles.
LOCAL_TOPK_TILE = 512
# The tile of rows longer than two narrow tiles: one 2048 tile covers a 1M row
# at TP4, where walking narrow tiles costs more than one wide tile.
LOCAL_TOPK_WIDE_TILE = 2048


def _topk_block_t(topk: int) -> int:
    """Power-of-two selection width required by tl.topk and fused emission."""
    return triton.next_power_of_2(topk)


def _topk_tiles(topk: int, launch_blocks: int) -> tuple[int, int, int]:
    """The narrow and wide score tiles and the selection width shared by both
    local-top-k paths, for a launch ``launch_blocks`` local blocks wide."""
    block_t = _topk_block_t(topk)
    width = triton.next_power_of_2(launch_blocks)
    block_k = max(16, block_t, min(width, LOCAL_TOPK_TILE))
    return block_k, max(block_k, min(width, LOCAL_TOPK_WIDE_TILE)), block_t


def _exchange_tiles(local, topk):
    """``_select_exchange_merge``'s tile constexprs for ``local`` blocks a
    shard (`_topk_tiles`)."""
    block_k, block_w, block_t = _topk_tiles(topk, local)
    return {
        "BLOCK_SIZE_K": block_k,
        "BLOCK_SIZE_W": block_w,
        "WIDE_LOOP": local > block_w,
        "BLOCK_SIZE_T": block_t,
    }


def exchange_variants(max_local, topk):
    """One ``LOCAL_BLOCKS`` per ``_select_exchange_merge`` build a decode with up
    to ``max_local`` local blocks reaches: its tiles (`_exchange_tiles`), and
    the class Triton specializes the integer on (1, a multiple of 16, any
    other)."""
    picked = {}
    for local in range(1, max_local + 1):
        cls = 1 if local == 1 else 16 if local % 16 == 0 else 0
        picked.setdefault((*_exchange_tiles(local, topk).values(), cls), local)
    return list(picked.values())


@triton.jit
def _force(score, block, valid, local_start, INIT_BLOCKS: tl.constexpr):
    """Lift the always-selected blocks above every scored one.

    Two tiers so the sink blocks outrank the sliding window, matching the
    native selector's ordering; both sit above any real score.
    """
    score = tl.where(valid & (block < INIT_BLOCKS), 1e30, score)
    return tl.where(valid & (block >= local_start), 1e29, score)


@triton.jit
def _walk_tiles(
    s_row,
    live_end,
    causal_blocks,
    local_start,
    GLOBAL_BLOCKS,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    INIT_BLOCKS: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    LOOP: tl.constexpr,
):
    """Top-BLOCK_SIZE_T packed keys of a score row's first live_end blocks,
    TILE blocks at a time; without LOOP, the launch fits in one tile."""
    off = tl.arange(0, TILE)
    local_valid = off < live_end
    block = off * WORLD + RANK
    valid = local_valid & (block < GLOBAL_BLOCKS) & (block < causal_blocks)
    score = tl.load(s_row + off, mask=local_valid, other=-1e30).to(tl.float32)
    score = _force(score, block, valid, local_start, INIT_BLOCKS)
    winners = tl.topk(_pack_score_key(score, block + 1, valid), BLOCK_SIZE_T)
    if LOOP:
        for start in tl.range(TILE, live_end, TILE):
            off = start + tl.arange(0, TILE)
            local_valid = off < live_end
            block = off * WORLD + RANK
            valid = local_valid & (block < GLOBAL_BLOCKS) & (block < causal_blocks)
            score = tl.load(s_row + off, mask=local_valid, other=-1e30).to(tl.float32)
            score = _force(score, block, valid, local_start, INIT_BLOCKS)
            tile = tl.topk(_pack_score_key(score, block + 1, valid), BLOCK_SIZE_T)
            winners = tl.topk(tl.cat(winners, tile, can_reorder=True), BLOCK_SIZE_T)
    return winners


@triton.jit
def _shard_winners(
    Scores,
    Lengths,
    row,
    head,
    tokens,
    QUERY_LEN: tl.constexpr,
    LOCAL_BLOCKS,
    GLOBAL_BLOCKS,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    INIT_BLOCKS: tl.constexpr,
    LOCAL_KEEP: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_W: tl.constexpr,
    WIDE_LOOP: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
):
    """This shard's top-BLOCK_SIZE_T packed keys for one (head, query row)."""
    request = row // QUERY_LEN
    token = row % QUERY_LEN
    length = tl.load(Lengths + request)
    # Blocks this query token may attend, in global numbering.
    causal_blocks = (length - QUERY_LEN + token + 128) // 128
    local_start = tl.maximum(0, causal_blocks - LOCAL_KEEP)
    s_row = Scores + (head * tokens + row) * LOCAL_BLOCKS
    # Lanes past this rank's blocks the token may attend key to zero, so tiles
    # stop there rather than at the launch width.
    live_end = tl.minimum(
        LOCAL_BLOCKS,
        tl.maximum(
            0, (tl.minimum(GLOBAL_BLOCKS, causal_blocks) - RANK + WORLD - 1) // WORLD
        ),
    )

    # One wide tile costs about two narrow ones, so a long row takes the wide
    # tile rather than walking many narrow ones. When the launch fits in one
    # wide tile (up to 1M at TP4) its loop is not compiled.
    if live_end > 2 * BLOCK_SIZE_K:
        winners = _walk_tiles(
            s_row,
            live_end,
            causal_blocks,
            local_start,
            GLOBAL_BLOCKS,
            RANK,
            WORLD,
            INIT_BLOCKS,
            BLOCK_SIZE_W,
            BLOCK_SIZE_T,
            WIDE_LOOP,
        )
    else:
        winners = _walk_tiles(
            s_row,
            live_end,
            causal_blocks,
            local_start,
            GLOBAL_BLOCKS,
            RANK,
            WORLD,
            INIT_BLOCKS,
            BLOCK_SIZE_K,
            BLOCK_SIZE_T,
            True,
        )
    return winners


# Retain bounded alignment specialization for the score row stride.
@triton.jit(do_not_specialize=["GLOBAL_BLOCKS"])
def _local_topk(
    Scores,
    Keys,
    Lengths,
    QUERY_LEN: tl.constexpr,
    LOCAL_BLOCKS,
    GLOBAL_BLOCKS,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    TOPK: tl.constexpr,
    INIT_BLOCKS: tl.constexpr,
    LOCAL_KEEP: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_W: tl.constexpr,
    WIDE_LOOP: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
):
    """Pack this shard's [heads, tokens, local] scores down to its own top-k keys.

    The id inside each key is the GLOBAL block id, so the receiving merge never
    needs to know which rank a candidate came from.

    Forced blocks are pinned HERE as well as in the merge. Pinning only at the
    merge loses them: a forced block that lost its own shard's top-k never
    arrives to be pinned. Pinning here costs nothing, because the candidate it
    evicts could not have placed globally anyway -- that block lost to k-1 other
    candidates on this rank plus the forced one, and the global top-k is k wide.
    """
    row = tl.program_id(0)
    head = tl.program_id(1)
    tokens = tl.num_programs(0)
    winners = _shard_winners(
        Scores,
        Lengths,
        row,
        head,
        tokens,
        QUERY_LEN=QUERY_LEN,
        LOCAL_BLOCKS=LOCAL_BLOCKS,
        GLOBAL_BLOCKS=GLOBAL_BLOCKS,
        RANK=RANK,
        WORLD=WORLD,
        INIT_BLOCKS=INIT_BLOCKS,
        LOCAL_KEEP=LOCAL_KEEP,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        BLOCK_SIZE_W=BLOCK_SIZE_W,
        WIDE_LOOP=WIDE_LOOP,
        BLOCK_SIZE_T=BLOCK_SIZE_T,
    )
    off_t = tl.arange(0, BLOCK_SIZE_T)
    tl.store(
        Keys + (head * tokens + row) * TOPK + off_t,
        winners,
        mask=off_t < TOPK,
    )


@triton.jit
def _merge_winners(
    key,
    row,
    Indices,
    Lengths,
    Table,
    SparseBt,
    SparseCtx,
    TABLE_STRIDE: tl.constexpr,
    SBT_STRIDE: tl.constexpr,
    QUERY_LEN: tl.constexpr,
    TOPK: tl.constexpr,
    INIT_BLOCKS: tl.constexpr,
    LOCAL_KEEP: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    PAGES_PER_BLOCK: tl.constexpr,
    BLOCK_PAGE_STRIDE: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    EMIT: tl.constexpr,
):
    """The global top-k of one query row's gathered keys (0 for an empty slot),
    stored as block indices and, with EMIT, as its sparse block-table row."""
    request = row // QUERY_LEN
    token = row % QUERY_LEN
    length = tl.load(Lengths + request)
    causal_len = length - QUERY_LEN + token + 1
    valid_blocks = (causal_len + 127) // 128
    local_start = tl.maximum(0, valid_blocks - LOCAL_KEEP)

    # Unpack the id, re-pin forced blocks, repack. Padding lanes carry key 0.
    block = (key & 0xFFFF).to(tl.int32) - 1
    real = key != 0
    score = ((key >> 16) & 0xFFFFFFFF).to(tl.uint32)
    # Inverse of the order-preserving image: a set top bit means the original
    # was positive (it was flipped in), a clear one means the whole word was.
    bits = score ^ tl.where(score >> 31 != 0, 0x80000000, 0xFFFFFFFF)
    value = bits.to(tl.float32, bitcast=True)
    value = _force(value, block, real, local_start, INIT_BLOCKS)
    winners = tl.topk(_pack_score_key(value, block + 1, real), BLOCK_SIZE_T)

    off_t = tl.arange(0, BLOCK_SIZE_T)
    topk_idx = (winners & 0xFFFF).to(tl.int32) - 1
    topk_idx = tl.where(off_t < tl.minimum(TOPK, valid_blocks), topk_idx, -1)
    tl.store(Indices + row * TOPK + off_t, topk_idx, mask=off_t < TOPK)
    if EMIT:
        _emit_sparse_block_table_row(
            topk_idx,
            Table + request * TABLE_STRIDE,
            SparseBt + row * SBT_STRIDE,
            SparseCtx + row,
            causal_len,
            TOPK,
            0,
            128,
            PAGES_PER_BLOCK,
            # Passed by keyword: the parameter sits between `pages_per_block`
            # and `NUM_KV_HEADS`, so a positional list silently shifts the two
            # constexprs after it.
            block_page_stride=BLOCK_PAGE_STRIDE,
            NUM_KV_HEADS=NUM_KV_HEADS,
            BLOCK_SIZE_T=BLOCK_SIZE_T,
        )


@triton.jit(do_not_specialize=["SRC_STRIDE"])
def _merge_topk(
    Keys,
    Indices,
    Lengths,
    Table,
    SparseBt,
    SparseCtx,
    TABLE_STRIDE: tl.constexpr,
    SBT_STRIDE: tl.constexpr,
    QUERY_LEN: tl.constexpr,
    TOPK: tl.constexpr,
    INIT_BLOCKS: tl.constexpr,
    LOCAL_KEEP: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    PAGES_PER_BLOCK: tl.constexpr,
    BLOCK_PAGE_STRIDE: tl.constexpr,
    KEYS_PER_SHARD: tl.constexpr,
    SRC_STRIDE,
    ROW_STRIDE: tl.constexpr,
    REAL_CANDIDATES: tl.constexpr,
    CANDIDATES: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    EMIT: tl.constexpr,
):
    """Merge WORLD*TOPK gathered candidates into the global top-k for one head.

    Forced blocks are re-pinned here even though the shard pass already pinned
    them, because the pin has to survive the score round trip: this is what
    keeps a forced block ahead of a real block that happens to score above
    1e29. It is not what makes forced blocks arrive -- see ``_local_topk``.
    """
    row = tl.program_id(0)
    off = tl.arange(0, CANDIDATES)
    # The all-to-all delivers [shard, token, topk]; reading it with a stride
    # costs two integer ops and saves the contiguous() copy that flattening the
    # shard axis into the token axis would otherwise need.
    # CANDIDATES is rounded up to a power of two; the pad lanes must read 0,
    # the same key an empty shard slot carries, so _pack_score_key ranks them
    # below every real candidate.
    src = (off // KEYS_PER_SHARD) * SRC_STRIDE + row * ROW_STRIDE + off % KEYS_PER_SHARD
    key = tl.load(Keys + src, mask=off < REAL_CANDIDATES, other=0)
    _merge_winners(
        key,
        row,
        Indices,
        Lengths,
        Table,
        SparseBt,
        SparseCtx,
        TABLE_STRIDE=TABLE_STRIDE,
        SBT_STRIDE=SBT_STRIDE,
        QUERY_LEN=QUERY_LEN,
        TOPK=TOPK,
        INIT_BLOCKS=INIT_BLOCKS,
        LOCAL_KEEP=LOCAL_KEEP,
        NUM_KV_HEADS=NUM_KV_HEADS,
        PAGES_PER_BLOCK=PAGES_PER_BLOCK,
        BLOCK_PAGE_STRIDE=BLOCK_PAGE_STRIDE,
        BLOCK_SIZE_T=BLOCK_SIZE_T,
        EMIT=EMIT,
    )


def _validate_local_candidate_inputs(
    scores,
    seq_lens,
    topk,
    rank,
    world_size,
    max_query_len,
    global_blocks,
    init_blocks,
    local_blocks,
):
    """Validate the score/local-selection inputs shared by both paths."""
    if scores.ndim != 3 or scores.dtype != torch.float32:
        raise ValueError("scores must be FP32 [heads,tokens,local_blocks]")
    heads, tokens, local = scores.shape
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("invalid context partition")
    if max_query_len < 1 or tokens != seq_lens.numel() * max_query_len:
        raise ValueError("score rows must equal batch * max_query_len")
    if topk < 1 or topk > 512:
        raise ValueError("unsupported top-k")
    if min(init_blocks, local_blocks) < 0:
        raise ValueError("forced-block counts must be non-negative")
    _require_packable(global_blocks)
    if (
        not scores.is_contiguous()
        or seq_lens.dtype != torch.int32
        or not seq_lens.is_contiguous()
        or not scores.is_cuda
        or not seq_lens.is_cuda
        or seq_lens.device != scores.device
    ):
        raise ValueError("scores and lengths must be contiguous FP32/int32 on one GPU")
    return heads, tokens, local


def _validate_merge_metadata(
    block_table,
    seq_lens,
    tokens,
    candidates,
    topk,
    init_blocks,
    local_blocks,
    max_query_len,
    device,
):
    """Validate the table/length metadata shared by merge and fused paths."""
    if max_query_len < 1 or tokens != seq_lens.numel() * max_query_len:
        raise ValueError("key rows must equal batch * max_query_len")
    if topk < 1 or topk > candidates:
        raise ValueError("top-k must not exceed the gathered candidate count")
    if min(init_blocks, local_blocks) < 0:
        raise ValueError("forced-block counts must be non-negative")
    if block_table.ndim != 2 or block_table.shape[0] != seq_lens.numel():
        raise ValueError("block table must have one row per request")
    if (
        block_table.dtype != torch.int32
        or seq_lens.dtype != torch.int32
        or not seq_lens.is_contiguous()
        or block_table.stride(1) != 1
    ):
        raise ValueError("metadata must be int32 with contiguous inner dimensions")
    if any(
        not tensor.is_cuda or tensor.device != device
        for tensor in (block_table, seq_lens)
    ):
        raise ValueError("selection metadata must share the input GPU")


def local_candidate_keys(
    scores,
    seq_lens,
    topk,
    rank,
    world_size,
    max_query_len,
    global_blocks,
    init_blocks=0,
    local_blocks=0,
):
    """Reduce [heads,tokens,local] scores to [heads,tokens,topk] packed keys.

    Keys carry global block ids, so the exchange needs no rank metadata.

    The forced-block counts must match the ones the merge is given: a forced
    block has to be pinned on the rank that owns it or it never reaches the
    merge to be pinned there.
    """
    heads, tokens, local = _validate_local_candidate_inputs(
        scores,
        seq_lens,
        topk,
        rank,
        world_size,
        max_query_len,
        global_blocks,
        init_blocks,
        local_blocks,
    )
    keys = torch.empty((heads, tokens, topk), dtype=torch.int64, device=scores.device)
    if tokens:
        # Each tile must be at least as wide as the top-k it selects:
        # `_walk_tiles` runs its FIRST `tl.topk(x[TILE], BLOCK_SIZE_T)` before
        # any `tl.cat`, with TILE = BLOCK_SIZE_K or BLOCK_SIZE_W, so a tile
        # narrower than BLOCK_SIZE_T cannot compile. A small
        # shard reaches that -- e.g. 8 local blocks with topk 32 gives a 16-wide
        # tile and a 32-wide selection. M3 ships sparse_topk_blocks=16, which
        # the max(16, ...) floor already covers, so this is unreachable on the
        # shipped config and costs it exactly nothing; it is here so the
        # function is correct for the topk its own guard admits (<= 512), rather
        # than only for the one value production happens to pass.
        block_k, block_w, block_t = _topk_tiles(topk, local)
        _local_topk[(tokens, heads)](
            scores,
            keys,
            seq_lens,
            QUERY_LEN=max_query_len,
            LOCAL_BLOCKS=local,
            GLOBAL_BLOCKS=global_blocks,
            RANK=rank,
            WORLD=world_size,
            TOPK=topk,
            INIT_BLOCKS=init_blocks,
            LOCAL_KEEP=local_blocks,
            BLOCK_SIZE_K=block_k,
            BLOCK_SIZE_W=block_w,
            WIDE_LOOP=local > block_w,
            BLOCK_SIZE_T=block_t,
            num_warps=DECODE_TOPK_NUM_WARPS,
        )
    return keys


def merge_candidate_keys(
    keys,
    block_table,
    seq_lens,
    topk,
    init_blocks,
    local_blocks,
    max_query_len,
    pages_per_block=PAGES_PER_SPARSE_BLOCK,
    block_page_stride=PAGES_PER_SPARSE_BLOCK,
    emit_sparse_block_table=True,
):
    """Select the global top-k from gathered candidates for this rank's head.

    ``keys`` holds every shard's candidates for the one head this rank owns
    after the exchange, either already flattened to [tokens, world*topk] or in
    the [world, tokens, topk] layout the all-to-all writes. The 3D form is read
    with a stride rather than copied.

    ``pages_per_block`` / ``block_page_stride`` shape the emitted sparse block
    table as for the native selector: the page-16 SHUFFLE cache by default, one
    page-128 page a block (1, 1) for the MXFP4 KV. Without
    ``emit_sparse_block_table`` (the NVFP4 KV, which reads the logical block
    ids) only the indices are returned, as from the native selector.
    """
    if keys.dtype != torch.int64 or keys.ndim not in (2, 3):
        raise ValueError(
            "keys must be int64 [tokens, world*topk] or [world,tokens,topk]"
        )
    if keys.ndim == 3:
        shards, tokens, per_shard = keys.shape
        src_stride, row_stride, key_stride = keys.stride()
        candidates = shards * per_shard
    else:
        tokens, candidates = keys.shape
        per_shard, src_stride = candidates, 0
        row_stride, key_stride = keys.stride()
    if key_stride != 1:
        raise ValueError("the candidate axis must be contiguous")
    if not keys.is_cuda:
        raise ValueError("candidate keys must be on a GPU")
    _validate_merge_metadata(
        block_table,
        seq_lens,
        tokens,
        candidates,
        topk,
        init_blocks,
        local_blocks,
        max_query_len,
        keys.device,
    )
    indices = torch.empty((1, tokens, topk), dtype=torch.int32, device=keys.device)
    output, emit = _alloc_emit(
        tokens,
        1,
        topk,
        block_table,
        emit_sparse_block_table,
        keys.device,
        pages_per_block,
    )
    if tokens:
        block_t = _topk_block_t(topk)
        _merge_topk[(tokens,)](
            keys,
            indices,
            seq_lens,
            block_table,
            emit[0],
            emit[1],
            TABLE_STRIDE=block_table.stride(0),
            SBT_STRIDE=emit[3],
            QUERY_LEN=max_query_len,
            TOPK=topk,
            INIT_BLOCKS=init_blocks,
            LOCAL_KEEP=local_blocks,
            NUM_KV_HEADS=1,
            PAGES_PER_BLOCK=pages_per_block,
            BLOCK_PAGE_STRIDE=block_page_stride,
            KEYS_PER_SHARD=per_shard,
            SRC_STRIDE=src_stride,
            ROW_STRIDE=row_stride,
            REAL_CANDIDATES=candidates,
            CANDIDATES=triton.next_power_of_2(candidates),
            # Exactly next_pow2(topk), as the native selector uses: the fused
            # emit's zero-fill spans BLOCK_SIZE_T*pages_per_block unmasked, and
            # the sparse_bt row is only topk*pages_per_block wide. A padded
            # BLOCK_SIZE_T writes past the row into the next allocation.
            BLOCK_SIZE_T=block_t,
            EMIT=emit_sparse_block_table,
            num_warps=DECODE_TOPK_NUM_WARPS,
        )
    return indices if output is None else (indices, *output)


# A mailbox word carries its tag above the packed score key. The tag is never
# zero, which is the value of an empty mailbox word.
_TAG_SHIFT = tl.constexpr(SCORE_KEY_BITS)
_TAG_MASK = tl.constexpr((1 << (64 - SCORE_KEY_BITS)) - 1)
# Divisible by both banks, so bank alternation survives the counter wrap.
_CALL_PERIOD = tl.constexpr(1 << 30)


@triton.jit
def _next_call(counter, BANKS: tl.constexpr):
    """Return the next counter value and its mailbox bank/tag."""
    tl.static_assert(_CALL_PERIOD % BANKS == 0)
    call = tl.load(counter) % _CALL_PERIOD + 1
    return call, call % BANKS, (call % _TAG_MASK + 1).to(tl.int64)


@triton.jit(do_not_specialize=["GLOBAL_BLOCKS"])
def _select_exchange_merge(
    Scores,
    Lengths,
    Peers,
    SendCalls,
    RecvCalls,
    Indices,
    Table,
    SparseBt,
    SparseCtx,
    QUERY_LEN: tl.constexpr,
    LOCAL_BLOCKS,
    GLOBAL_BLOCKS,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    BANKS: tl.constexpr,
    TOPK: tl.constexpr,
    INIT_BLOCKS: tl.constexpr,
    LOCAL_KEEP: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_W: tl.constexpr,
    WIDE_LOOP: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    CANDIDATES: tl.constexpr,
    MAX_ROWS: tl.constexpr,
    SLOT_KEYS: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    SBT_STRIDE: tl.constexpr,
    PAGES_PER_BLOCK: tl.constexpr,
    BLOCK_PAGE_STRIDE: tl.constexpr,
    EMIT: tl.constexpr,
):
    """_local_topk, the exchange and _merge_topk in one launch.

    A program selects one (head, row)'s shard top-k and stores it, tagged with
    its call, in the mailbox of the rank that owns the head. The programs of
    this rank's own head then wait until every shard's keys for their row carry
    the call's tag, and merge them. They come last in the grid, so a program
    that waits never holds a slot a sender of this GPU still needs. Even and odd
    calls use 2 banks: a rank can be one call ahead of a peer.
    """
    tokens = tl.num_programs(0) // WORLD
    pid = tl.program_id(0)
    row = pid % tokens
    head = (RANK + 1 + pid // tokens) % WORLD
    counter = SendCalls + head * MAX_ROWS + row
    call, bank, tag = _next_call(counter, BANKS)
    peer = tl.load(Peers + head).to(tl.pointer_type(tl.int64))
    winners = _shard_winners(
        Scores,
        Lengths,
        row,
        head,
        tokens,
        QUERY_LEN=QUERY_LEN,
        LOCAL_BLOCKS=LOCAL_BLOCKS,
        GLOBAL_BLOCKS=GLOBAL_BLOCKS,
        RANK=RANK,
        WORLD=WORLD,
        INIT_BLOCKS=INIT_BLOCKS,
        LOCAL_KEEP=LOCAL_KEEP,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        BLOCK_SIZE_W=BLOCK_SIZE_W,
        WIDE_LOOP=WIDE_LOOP,
        BLOCK_SIZE_T=BLOCK_SIZE_T,
    )
    tl.debug_barrier()  # every wave has read the old call
    tl.store(counter, call)
    off_t = tl.arange(0, BLOCK_SIZE_T)
    slot = (bank * WORLD + RANK) * MAX_ROWS + row
    tl.store(
        peer + slot * SLOT_KEYS + off_t,
        winners | (tag << _TAG_SHIFT),
        mask=off_t < TOPK,
        cache_modifier=".wt",
    )
    if head == RANK:
        counter = RecvCalls + row
        call, bank, tag = _next_call(counter, BANKS)
        off = tl.arange(0, CANDIDATES)
        bank_offset = bank * WORLD * MAX_ROWS
        src = peer + (
            (bank_offset + (off // TOPK) * MAX_ROWS + row) * SLOT_KEYS + off % TOPK
        )
        # The pad lanes of a power-of-two CANDIDATES read as an empty slot that arrived.
        real = off < WORLD * TOPK
        empty = tag << _TAG_SHIFT
        late = 1
        # Match the collective this replaces: a delayed peer may stall the
        # group, but must never turn stale mailbox words into a wrong top-k.
        while late > 0:
            seen = tl.load(
                src, mask=real, other=empty, cache_modifier=".cv", volatile=True
            )
            late = tl.sum(
                (((seen >> _TAG_SHIFT) & _TAG_MASK) != tag).to(tl.int32), axis=0
            )
        tl.debug_barrier()
        tl.store(counter, call)
        # The poll checked one copy of each key; the waves holding the others
        # may have read them before they arrived, so every copy reads them now.
        word = tl.load(src, mask=real, other=empty, cache_modifier=".cv", volatile=True)
        _merge_winners(
            word & ((1 << _TAG_SHIFT) - 1),
            row,
            Indices,
            Lengths,
            Table,
            SparseBt,
            SparseCtx,
            TABLE_STRIDE=TABLE_STRIDE,
            SBT_STRIDE=SBT_STRIDE,
            QUERY_LEN=QUERY_LEN,
            TOPK=TOPK,
            INIT_BLOCKS=INIT_BLOCKS,
            LOCAL_KEEP=LOCAL_KEEP,
            NUM_KV_HEADS=1,
            PAGES_PER_BLOCK=PAGES_PER_BLOCK,
            BLOCK_PAGE_STRIDE=BLOCK_PAGE_STRIDE,
            BLOCK_SIZE_T=BLOCK_SIZE_T,
            EMIT=EMIT,
        )


_prewarmed = set()


def _prewarm_exchange(args, kw, max_local):
    """Build and load every ``_select_exchange_merge`` this call's geometry can
    reach, the first time it is seen outside a graph capture (the capture
    warmup, at startup).

    The kernel specializes on the query length and on the context through
    its tiles and ``LOCAL_BLOCKS``, so an eager decode -- every decode of
    a P/D producer, which runs q=1 against graphs recorded at q=mtp_k+1, and a
    batch past the capture ladder -- otherwise JIT-builds and loads a new code
    object mid-serving: with the KV pool and a long prefill's buffers holding
    the device, and the peers polling the mailbox (a load that failed there
    took a producer rank down, "device kernel image is invalid"). q=1 is built
    whatever this call's query length: it is the producer's decode, which
    capture never runs. Rank-local (``warmup`` launches nothing), so no peer
    waits on it.
    """
    key = tuple(
        (k, v)
        for k, v in kw.items()
        if k not in ("QUERY_LEN", "LOCAL_BLOCKS", "GLOBAL_BLOCKS")
        and k not in _exchange_tiles(1, kw["TOPK"])
    ) + (args[0].device, max_local)
    for query_len in dict.fromkeys((kw["QUERY_LEN"], 1)):
        if (key, query_len) in _prewarmed:
            continue
        for local in exchange_variants(max_local, kw["TOPK"]):
            _select_exchange_merge.warmup(
                *args,
                grid=(1,),
                **{
                    **kw,
                    "QUERY_LEN": query_len,
                    "LOCAL_BLOCKS": local,
                    **_exchange_tiles(local, kw["TOPK"]),
                },
            )._init_handles()
        _prewarmed.add((key, query_len))


def select_exchanged_candidates(
    scores,
    seq_lens,
    block_table,
    topk,
    rank,
    world_size,
    max_query_len,
    init_blocks,
    local_blocks,
    mailbox,
    pages_per_block=PAGES_PER_SPARSE_BLOCK,
    block_page_stride=PAGES_PER_SPARSE_BLOCK,
    emit_sparse_block_table=True,
):
    """``local_candidate_keys``, the exchange and ``merge_candidate_keys`` in one
    launch, through ``mailbox`` (an ``indexer_cp.CandidateMailbox`` that
    ``fits`` this call). Returns what ``merge_candidate_keys`` returns (with the
    same ``pages_per_block``), bit for bit.

    Every rank of the group must make the same calls in the same order, as for
    any collective.
    """
    if block_table.ndim != 2:
        raise ValueError("block table must have one row per request")
    global_blocks = block_table.shape[1]
    heads, tokens, local = _validate_local_candidate_inputs(
        scores,
        seq_lens,
        topk,
        rank,
        world_size,
        max_query_len,
        global_blocks,
        init_blocks,
        local_blocks,
    )
    _validate_merge_metadata(
        block_table,
        seq_lens,
        tokens,
        world_size * topk,
        topk,
        init_blocks,
        local_blocks,
        max_query_len,
        scores.device,
    )
    if world_size != mailbox.world or not mailbox.fits(heads, tokens, topk):
        raise ValueError(
            "the mailbox exchange needs one head a rank and room for the call"
        )
    indices = torch.empty((1, tokens, topk), dtype=torch.int32, device=scores.device)
    output, emit = _alloc_emit(
        tokens,
        1,
        topk,
        block_table,
        emit_sparse_block_table,
        scores.device,
        pages_per_block,
    )
    args = (
        scores,
        seq_lens,
        mailbox.peers,
        mailbox.send_calls,
        mailbox.recv_calls,
        indices,
        block_table,
        emit[0],
        emit[1],
    )
    kw = {
        "QUERY_LEN": max_query_len,
        "LOCAL_BLOCKS": local,
        "GLOBAL_BLOCKS": global_blocks,
        "RANK": rank,
        "WORLD": world_size,
        "BANKS": mailbox.BANKS,
        "TOPK": topk,
        "INIT_BLOCKS": init_blocks,
        "LOCAL_KEEP": local_blocks,
        **_exchange_tiles(local, topk),
        "CANDIDATES": triton.next_power_of_2(world_size * topk),
        "MAX_ROWS": mailbox.max_rows,
        "SLOT_KEYS": mailbox.MAX_TOPK,
        "TABLE_STRIDE": block_table.stride(0),
        "SBT_STRIDE": emit[3],
        "PAGES_PER_BLOCK": pages_per_block,
        "BLOCK_PAGE_STRIDE": block_page_stride,
        "EMIT": emit_sparse_block_table,
        "num_warps": DECODE_TOPK_NUM_WARPS,
    }
    if not torch.cuda.is_current_stream_capturing():
        _prewarm_exchange(args, kw, triton.cdiv(global_blocks, world_size))
    if tokens:
        _select_exchange_merge[(tokens * heads,)](*args, **kw)
    return indices if output is None else (indices, *output)
