# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Where a verify's logits lie, and how every ratio verify kernel
(`ratio_verify`) reads a slot's token logits and their tiles.

A token's logits lie as ``num_vocab_shards`` vocab shards of
``vocab_shard_size`` ids each, shard ``s`` holding ids
``[s * vocab_shard_size, (s + 1) * vocab_shard_size)``. The verify reads its
logits as the head hands them, ``(num_tokens, num_vocab_shards,
vocab_shard_size)`` (stride 1 along the ids,
`embed_head.ParallelLMHead.forward`): contiguous logits are one shard of
``vocab_size`` ids a token; the pure-DP head's all2all
(`ParallelLMHead._dp_sharded_logits`) leaves every peer's shard where the
exchange received it, ``num_vocab_shards`` the DP size, so no step copies
them into ``(num_tokens, vocab_size)`` first. A token's shard ``s`` starts
``s * vocab_shard_stride`` elements past its first logit, a step argument
(`launch_keys.VerifyArg.VOCAB_SHARD_STRIDE`): the receive buffer's peers lie
the step's padded tokens apart. Over the TP ranks' peer buffers
(`PeerShardLogits`, `LogitShards.peer_tables`) shard ``s`` lies entry ``s``
of the token's int64 shard table elements past its first logit
(`shard_delta`), the table ``vocab_shard_stride`` elements past that logit
(`shard_table`). A shard is read through its own buffer
resource or a lane's own 64-bit address, never one resource over the
token's logits, so its shards may lie any distance apart.

Tiles are cut per shard:
``tiles_per_vocab_shard = cdiv(vocab_shard_size, tile_size)`` tiles a shard,
tile ``t`` in shard ``t // tiles_per_vocab_shard``, starting
``(t % tiles_per_vocab_shard) * tile_size`` ids into it; a shard's last tile holds
the ids short of ``vocab_shard_size`` (the others masked, ``local <
vocab_shard_size``). Tiles ascend with their ids, so "tiles ascending, ids
ascending within a tile" is id order whatever ``num_vocab_shards``.

With one shard every helper folds at build time to the contiguous formulas
(tile ``t`` from id ``t * tile_size``, an id's tile ``id >> log2(tile_size)``, an
id's logit at ``id``, the mask ``id < vocab_size``): no extra instruction.

The device helpers (`tile_vocab_shard_and_offset`, `tile_of_id`,
`logit_offset`) are plain functions over FlyDSL values, ``geometry`` a
`LogitShards`, a build constant.

A kernel reads which token's logits a slot reads (`verify_token_index`,
`slot_span_and_logits_base`), where one of its tiles lies (`tile_read`), a
CTA's read of a tile whole (`tile_words`), and a logit's bits, value and
order key in its `layout.LogitFormat` (``fmt``, a build constant):
`unpack_logit_bits`, `logit_bits_to_f32`, `logit_key`, `max_key`,
`key_logit`.

Slot ``req_idx * slots_per_req + slot_in_req`` is request req_idx's draft
token slot_in_req for ``slot_in_req < num_draft_tokens`` and its bonus token
at ``slot_in_req == num_draft_tokens`` (past it, nothing). The tokens lie as
the drafter lays them (`verify_token_index`), derived from
``cu_num_draft_tokens`` alone: no token map is read.
"""

from typing import NamedTuple

import flydsl.expr as fx
import torch
import triton
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import arith
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Float32, Int32, Int64, T

from atom.model_ops.spec_sampling.sampling_request import (
    request_span_from_words,
    request_span_words,
)
from atom.model_ops.spec_sampling.verify.layout import (
    BF16,
    F16,
    F32,
    IDS_PER_THREAD,
    LogitFormat,
    logit_format,
)
from atom.mono.device.halves import ashr2, hi_u, lo_u, splat, sub2
from atom.mono.device.ops import i64_of, ld_i32, rsrc, traced, uniform
from atom.mono.device.pointers import g_ld, raw


class LogitShards(NamedTuple):
    """The shard geometry a verify's kernels are built for."""

    #: Vocab shards a token's logits lie in.
    num_vocab_shards: int
    #: Ids a vocab shard.
    vocab_shard_size: int
    #: Ids a tile, a power of two.
    tile_size: int
    #: The shards lie in the TP ranks' peer buffers (`PeerShardLogits`), each
    #: at its own distance, read from the token's shard table: the vocab
    #: shard stride is then the elements from a token's first logit to its
    #: table (`shard_delta`).
    peer_tables: bool = False

    @property
    def tiles_per_vocab_shard(self) -> int:
        return triton.cdiv(self.vocab_shard_size, self.tile_size)

    @property
    def num_tiles(self) -> int:
        """Tiles a token's logits."""
        return self.num_vocab_shards * self.tiles_per_vocab_shard

    @property
    def vocab_size(self) -> int:
        return self.num_vocab_shards * self.vocab_shard_size

    @property
    def tile_shift(self) -> int:
        return self.tile_size.bit_length() - 1


class StatsPush(NamedTuple):
    """Where a verify over the ranks' peer buffers leaves its tile
    statistics when each rank takes its own shard's tiles alone
    (`peer_logits.PeerVerifyLogits`): it stores them into every rank's
    ``stats`` (the regions of its verify parity ``half``, each rank's at the
    same offsets of its buffer, ``peer_bases`` the device address of the
    ranks' buffer bases, int64 each, this one ``tp_rank``), and the verify
    waits on ``sync`` (every rank's statistics in) before it reads them."""

    tp_rank: int
    peer_bases: int
    stats: object
    half: int
    sync: object


class PeerShardLogits:
    """A verify's logits left where each TP rank's LM head wrote its vocab
    shard: this rank's ``(num_tokens, vocab_shard_size)`` (``local``, in its
    uncached peer buffer), every peer's at the same place in its own, the
    ``num_vocab_shards`` ranks' shards read where each token's shard table
    says (`shard_delta`, ``table_offset`` elements past the token's first
    logit). Read through the verify's kernels alone: as a tensor it is the
    rank's own shard. ``push`` (`StatsPush`): the tile statistics are each
    rank's own shard's, stored into every rank's (the rest of the verify
    still reads the peers' logits through the tables); None: every rank
    reads every shard."""

    def __init__(
        self,
        local: torch.Tensor,
        num_vocab_shards: int,
        table_offset: int,
        push: StatsPush | None = None,
    ):
        assert local.dim() == 2 and local.stride(1) == 1, local.stride()
        assert -(1 << 31) <= table_offset < 1 << 31, table_offset
        self.local = local
        self.num_vocab_shards = num_vocab_shards
        self.table_offset = table_offset
        self.push = push
        self.shape = torch.Size((local.shape[0], num_vocab_shards, local.shape[1]))
        self.dtype = local.dtype
        self.device = local.device

    def dim(self) -> int:
        return 3

    def stride(self, dim: int | None = None):
        strides = (self.local.stride(0), self.table_offset, 1)
        return strides if dim is None else strides[dim]

    def data_ptr(self) -> int:
        return self.local.data_ptr()


def logit_shards(logits: torch.Tensor, tile_size: int) -> LogitShards:
    """The geometry of ``logits`` ``(num_tokens, num_vocab_shards,
    vocab_shard_size)``, tiles of ``tile_size`` ids."""
    if isinstance(logits, PeerShardLogits):
        assert tile_size > 0 and tile_size & (tile_size - 1) == 0
        return LogitShards(
            logits.num_vocab_shards, logits.local.shape[1], tile_size, True
        )
    assert logits.dim() == 3 and logits.stride(2) == 1, (
        f"verify logits are (num_tokens, num_vocab_shards, vocab_shard_size) "
        f"with unit id stride, got shape {tuple(logits.shape)} strides "
        f"{logits.stride()}"
    )
    assert (
        tile_size > 0 and tile_size & (tile_size - 1) == 0
    ), f"tile size {tile_size} not a power of two"
    return LogitShards(logits.shape[1], logits.shape[2], tile_size)


def vocab_shard_stride(logits: torch.Tensor) -> int:
    """Elements from a token's vocab shard to its next (``logits``
    ``(num_tokens, num_vocab_shards, vocab_shard_size)``)."""
    return logits.stride(1)


def vocab_shard_stride_arg(geometry: LogitShards, stride):
    """The vocab shard stride a kernel built for ``geometry`` reads of its
    argument ``stride``: 0 with one shard, so no stage reads it
    (`tile_read`, `logit_offset`)."""
    return 0 if geometry.num_vocab_shards == 1 else stride


class LogitLayout(NamedTuple):
    """How a verify's ``(num_tokens, num_vocab_shards, vocab_shard_size)``
    logits lie, as every launch of it is built and called for
    (`logit_layout`); the vocab shard stride is the step's (module doc)."""

    geometry: LogitShards
    #: Elements from a token's first logit to the next token's.
    logits_stride: int
    #: The CUDA device the logits lie on.
    device: int
    #: The logits' element format.
    fmt: LogitFormat
    #: Each rank's statistics of its own shard, stored into every rank's
    #: (`PeerShardLogits.push`), or None.
    push: StatsPush | None = None


def logit_layout(logits: torch.Tensor, tile_size: int) -> LogitLayout:
    """The `LogitLayout` of ``logits``, tiles of ``tile_size`` ids: a shard's
    bytes one buffer resource's, its stride an int32 argument."""
    geometry = logit_shards(logits, tile_size)
    fmt = logit_format(logits.dtype)
    assert geometry.vocab_shard_size * fmt.bytes < 1 << 31
    assert vocab_shard_stride(logits) < 1 << 31
    push = logits.push if isinstance(logits, PeerShardLogits) else None
    return LogitLayout(geometry, logits.stride(0), logits.device.index, fmt, push)


def tile_vocab_shard_and_offset(tile, geometry: LogitShards):
    """``(shard, local, first_id)`` of ``tile``: its shard, its first id
    within the shard (offset from the shard's first logit; ids ``local + k``
    with ``local + k >= vocab_shard_size`` lie past the shard), and its
    first id."""
    if geometry.num_vocab_shards == 1:
        first = tile * geometry.tile_size
        return 0, first, first
    shard = tile // geometry.tiles_per_vocab_shard
    local = (tile - shard * geometry.tiles_per_vocab_shard) * geometry.tile_size
    return shard, local, shard * geometry.vocab_shard_size + local


def tile_of_id(token_id, geometry: LogitShards):
    """The tile holding ``token_id``."""
    if geometry.num_vocab_shards == 1:
        return token_id >> geometry.tile_shift
    shard = token_id // geometry.vocab_shard_size
    local = token_id - shard * geometry.vocab_shard_size
    return shard * geometry.tiles_per_vocab_shard + (local >> geometry.tile_shift)


def shard_resource(shard_base, vocab_shard_size, fmt: LogitFormat):
    """The buffer resource of a shard's ``vocab_shard_size`` logits of
    ``fmt`` from ``shard_base``, read a word or more at a time: its bounds
    rounded up to whole words, since the hardware checks a word load against
    them whole and reads a word straddling the end as 0, a 16-bit shard's
    last id with it where ``vocab_shard_size`` is odd. The id past an odd
    shard is read and masked by its position, as every id past it is."""
    if fmt.bytes == 4:
        return rsrc(shard_base, vocab_shard_size * 4)
    return rsrc(shard_base, (vocab_shard_size + 1) // 2 * 4)


def shard_table(base, vocab_shard_stride, fmt: LogitFormat):
    """The address of the shard table of the token whose first logit is at
    ``base`` (`LogitShards.peer_tables`): ``vocab_shard_stride`` elements
    past it."""
    return base + Int64(vocab_shard_stride) * fmt.bytes


def shard_delta(
    base,
    shard,
    vocab_shard_stride,
    geometry: LogitShards,
    fmt: LogitFormat,
    is_uniform: bool,
):
    """Elements (Int64) from the first logit at ``base`` to shard ``shard``'s
    of the same token, a peer's (`LogitShards.peer_tables`): entry ``shard``
    of the token's table (`shard_table`), int64. ``is_uniform``: ``shard``
    is the wave's one, read once a wave."""
    table = shard_table(base, vocab_shard_stride, fmt)
    if const_expr(is_uniform):
        v = fx.Vector(
            bo.buffer_load(
                rsrc(table, geometry.num_vocab_shards * 8),
                shard * 2,
                vec_width=2,
                dtype=T.i32,
            )
        )
        return i64_of(uniform(Int32(v[0])), uniform(Int32(v[1])))
    return Int64(g_ld(table + Int64(shard) * 8, T.i64, 8))


def logit_offset(
    token_id,
    geometry: LogitShards,
    vocab_shard_stride,
    base=None,
    fmt: LogitFormat | None = None,
):
    """Elements (Int64) from a token's first logit to ``token_id``'s;
    ``vocab_shard_stride`` the step's (`vocab_shard_stride`, unread with one
    shard); ``base`` (the token's first logit's address) and ``fmt`` read
    only where the shards lie in peer buffers (`shard_delta`)."""
    if geometry.num_vocab_shards == 1:
        return Int64(token_id)
    shard = token_id // geometry.vocab_shard_size
    local = token_id - shard * geometry.vocab_shard_size
    if const_expr(geometry.peer_tables):
        delta = shard_delta(base, shard, vocab_shard_stride, geometry, fmt, False)
        return delta + Int64(local)
    return Int64(shard) * Int64(vocab_shard_stride) + Int64(local)


class LogitsArgs(NamedTuple):
    """A verify kernel's logits arguments: the step's first logit and the
    elements from a token's first logit to the next token's."""

    logits: object
    logits_stride: object


def verify_token_index(slot_in_req, req_idx, start, num_draft_tokens):
    """The token index (and input position) of request req_idx's slot
    slot_in_req, ``start`` and ``num_draft_tokens`` its span
    (`sampling_request.request_span_from_words`): where the drafter lays a
    verify's tokens (`drafter.verify_logits_indices`), each request's drafts
    and then its bonus token, so req_idx's token slot_in_req is
    ``start + req_idx + slot_in_req``; a ``slot_in_req`` past
    ``num_draft_tokens`` reads the bonus token. Uniform where
    ``slot_in_req`` is, per lane where it is a lane's."""
    return start + req_idx + fx.min(slot_in_req, num_draft_tokens)


def token_logits_base(logits_args: LogitsArgs, token_index, fmt: LogitFormat):
    """The address of token ``token_index``'s first logit, of ``fmt``."""
    return (
        logits_args.logits
        + Int64(token_index) * Int64(logits_args.logits_stride) * fmt.bytes
    )


def slot_span_and_logits_base(
    slot,
    cu_num_draft_tokens,
    logits_args: LogitsArgs,
    slots_per_req: int,
    fmt: LogitFormat,
):
    """`slot_span_and_logits_base_from_words` of the slot's request's span
    words, read here."""
    span_words = request_span_words(cu_num_draft_tokens, slot // slots_per_req)
    return slot_span_and_logits_base_from_words(
        slot, span_words, logits_args, slots_per_req, fmt
    )


@traced
def slot_span_and_logits_base_from_words(
    slot,
    span_words,
    logits_args: LogitsArgs,
    slots_per_req: int,
    fmt: LogitFormat,
):
    """``(span, the token's first logit's address)`` of one slot, from its
    request's `request_span_words` (``span_words``, issued where the caller
    chose), span = ``(req_idx, slot_in_req, req_idx's first draft token,
    its num_draft_tokens)``: the slot is live for ``slot_in_req <=
    num_draft_tokens``. Every value is wave uniform, so the token logits'
    buffer resource sits in SGPRs."""
    req_idx = slot // slots_per_req
    slot_in_req = slot - req_idx * slots_per_req
    start, num_draft_tokens = request_span_from_words(span_words, req_idx)
    token_index = verify_token_index(slot_in_req, req_idx, start, num_draft_tokens)
    return (req_idx, slot_in_req, start, num_draft_tokens), token_logits_base(
        logits_args, token_index, fmt
    )


class TileRead(NamedTuple):
    """Where one tile of a token's logits lies (`tile_read`)."""

    #: Buffer resource from the tile's shard's first logit,
    #: ``vocab_shard_size`` ids long (`shard_resource`): an id past it reads
    #: as 0.
    rsrc: object
    #: The tile's first id within its shard.
    local: object
    #: Ids the shard holds: the runtime vocabulary with one shard.
    vocab_shard_size: object
    #: The tile's first id in the vocab: id ``first + k`` at tile position k.
    first: object


def tile_read(base, tile, geometry: LogitShards, vocab_shard_stride, vocab_size, fmt):
    """`TileRead` of ``tile`` of the token whose first logit is at ``base``
    (`slot_span_and_logits_base`), its logits ``geometry`` shards
    ``vocab_shard_stride`` elements apart, of ``fmt``."""
    shard, local, first = tile_vocab_shard_and_offset(tile, geometry)
    if const_expr(geometry.num_vocab_shards == 1):
        return TileRead(shard_resource(base, vocab_size, fmt), local, vocab_size, first)
    if const_expr(geometry.peer_tables):
        delta = shard_delta(base, shard, vocab_shard_stride, geometry, fmt, True)
        shard_base = base + delta * fmt.bytes
    else:
        shard_base = base + Int64(shard) * Int64(vocab_shard_stride) * fmt.bytes
    size = geometry.vocab_shard_size
    return TileRead(shard_resource(shard_base, size, fmt), local, size, first)


def own_tile_read(base, tile, geometry: LogitShards, fmt):
    """`TileRead` of ``tile`` of this rank's own vocab shard, the token's
    first logit at ``base`` in the rank's peer buffer (`PeerShardLogits`,
    its ``local``): read where the rank's LM head wrote it, no table."""
    _, local, first = tile_vocab_shard_and_offset(tile, geometry)
    size = geometry.vocab_shard_size
    return TileRead(shard_resource(base, size, fmt), local, size, first)


def load_words(resource, first, count: int, fmt: LogitFormat):
    """``count`` words (a multiple of 4) from id ``first`` (a word's first)
    on, logits of ``fmt``, through the buffer resource ``resource``."""
    words = []
    for h in range_constexpr(count // 4):
        if const_expr(fmt.bytes == 4):
            word_offset = first + 4 * h
        else:
            word_offset = first // 2 + 4 * h
        v = fx.Vector(bo.buffer_load(resource, word_offset, vec_width=4, dtype=T.i32))
        for e in range_constexpr(4):
            words.append(Int32(v[e]))
    return words


def tile_words(read: TileRead, tid, fmt: LogitFormat):
    """Thread ``tid``'s `IDS_PER_THREAD` ids of a tile (`tile_read`) read by
    a CTA whole, as words of ``fmt`` (`unpack_logit_bits`), and its first
    tile position; ids past the shard read as 0 and are masked by their
    position (`ids_left_in_vocab_shard`)."""
    k0 = tid * IDS_PER_THREAD
    return (
        load_words(read.rsrc, read.local + k0, IDS_PER_THREAD // fmt.ids_per_word, fmt),
        k0,
    )


def unpack_logit_bits(words, fmt: LogitFormat):
    """Each id's bits (Int32; a 16-bit logit's high half clear), in id
    order: a 16-bit format's two a word, the lower id low."""
    if fmt.bytes == 4:
        return list(words)
    bits = []
    for w in words:
        bits.append(lo_u(w))
        bits.append(hi_u(w))
    return bits


def is_nan_bits(word):
    """Do fp32 bits ``word`` (Int32) hold a NaN: past +inf's once the sign
    is cleared."""
    return (word & 0x7FFFFFFF) > F32.inf_bits


def ids_left_in_vocab_shard(read: TileRead, k0):
    """Tile positions from ``k0`` on still in the shard (`tile_read`): a
    position ``k0 + e`` is in it where ``e`` is below this (taken once a
    thread, then a compare a position): the shard size less the position's
    offset in it, the offset its load reads at (`tile_words`)."""
    return read.vocab_shard_size - (read.local + k0)


def half_logit(bits):
    """fp16 ``bits`` (Int32, high half ignored) widened to fp32."""
    half = arith.bitcast(T.f16, arith.trunci(T.i16, raw(Int32(bits))))
    return Float32(arith.extf(T.f32, half))


def half_bits(x):
    """The fp16 bits (Int32, high half clear) of an fp32 that is an fp16
    widened (exactly)."""
    half = arith.truncf(T.f16, raw(Float32(x)))
    return Int32(arith.extui(T.i32, arith.bitcast(T.i16, half)))


def logit_bits_to_f32(bits, fmt: LogitFormat):
    """A logit's bits (`unpack_logit_bits`) widened to fp32."""
    if fmt == BF16:
        return (bits << 16).bitcast(Float32)
    if fmt == F16:
        return half_logit(bits)
    return Int32(bits).bitcast(Float32)


def logit_type(fmt: LogitFormat):
    """The element type a buffer load of one logit of ``fmt`` reads."""
    if fmt == BF16:
        return T.bf16
    if fmt == F16:
        return T.f16
    return T.f32


def logit_key(bits, fmt: LogitFormat):
    """The key ordering logits of ``fmt`` as their values
    (`layout.LogitFormat`) from their ``bits`` (`unpack_logit_bits`): a
    16-bit format's ``0x8000`` plus or minus the magnitude bits, fp32's the
    magnitude bits, negated where the sign is set; -0 keys as +0 either way
    (the two tie as they compare)."""
    if fmt.key_bits == 32:
        mag = bits & 0x7FFFFFFF
        return (bits < 0).select(0 - mag, mag)
    mag = bits & 0x7FFF
    return ((bits & 0x8000) != 0).select(0x8000 - mag, 0x8000 + mag)


def key_below(top, bits, fmt: LogitFormat):
    """``top - logit_key(bits, fmt)``, a 16-bit format's without the
    select: with ``neg`` -1 where the sign is set (else 0), its key is
    ``0x8000 - neg + (mag ^ neg)`` (``mag ^ -1`` is ``-mag - 1``)."""
    if fmt.key_bits == 32:
        return top - logit_key(bits, fmt)
    neg = (bits << 16) >> 31
    return (top - 0x8000) + neg - ((bits & 0x7FFF) ^ neg)


#: A word's two 16-bit sign bits, 0x80008000 as an Int32.
_HALF_SIGNS = 0x8000 - (1 << 31)


def logit_key_pair(word):
    """`logit_key` of a 16-bit format's two logits in ``word`` (the lower id
    low, `unpack_logit_bits`), each in its half (`halves`): ``word ^ (neg |
    0x8000)`` less ``neg``, ``neg`` a half's sign spread over it, as ``-x``
    modulo 2**16 is ``(x ^ 0xFFFF) + 1`` (a negative logit's key ``0x8000 -
    mag``). The statistics' `softmax_tile_stats_from_logits.pair_keys` is the
    same key less ``0x8000``, a signed half each, for their signed packed
    max / min."""
    neg = ashr2(word, 15)
    return sub2(word ^ (neg | _HALF_SIGNS), neg)


def key_below_pair(top, word):
    """`key_below` of a 16-bit format's two logits in ``word``, each in its
    half modulo 2**16: the key below ``top`` itself where it lies in
    ``[0, 2**16)``, as every key at or below a token's top key does."""
    return sub2(splat(top), logit_key_pair(word))


def logit_keys(words, fmt: LogitFormat):
    """Each id's `logit_key` of ``words`` (`tile_words`), in id order: a
    16-bit format's two a word from one `logit_key_pair`."""
    if fmt.bytes == 4:
        return [logit_key(w, fmt) for w in words]
    keys = []
    for w in words:
        pair = logit_key_pair(w)
        keys += [lo_u(pair), hi_u(pair)]
    return keys


def keys_below(top, words, fmt: LogitFormat):
    """Each id's `key_below` ``top`` of ``words`` (`tile_words`), in id
    order: a 16-bit format's two a word from one `key_below_pair`, exact
    where it lies in ``[0, 2**16)``."""
    if fmt.bytes == 4:
        return [key_below(top, w, fmt) for w in words]
    below = []
    for w in words:
        pair = key_below_pair(top, w)
        below += [lo_u(pair), hi_u(pair)]
    return below


def max_key(m, fmt: LogitFormat):
    """`logit_key` of a max held as fp32 (a logit of ``fmt`` widened)."""
    if fmt == BF16:
        return logit_key((m.bitcast(Int32) >> 16) & 0xFFFF, fmt)
    if fmt == F16:
        return logit_key(half_bits(m), fmt)
    return logit_key(m.bitcast(Int32), fmt)


def key_logit(k, fmt: LogitFormat):
    """The fp32 logit of a key less ``fmt.key_offset`` (a signed key)."""
    if fmt.key_bits == 32:
        return (k < 0).select(Int32(-(1 << 31)) | (0 - k), k).bitcast(Float32)
    bits = (k < 0).select(0x8000 | (0 - k), k)
    if fmt == F16:
        return half_logit(bits)
    return (bits << 16).bitcast(Float32)


def load_index_entry(ptr, i, words: int):
    """Entry i of an int32 (``words`` 1) or int64 (2, its low word) index
    tensor, every lane's alike: `uniform` where it is read, so its wait
    follows the loads issued between."""
    return ld_i32(ptr, i * words)
