# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A ratio verify's logits left where each TP rank's LM head wrote them.

A TP LM head computes each rank's vocab shard; the verify reads every
token's whole vocabulary. Instead of all-gathering the logits (RCCL, then a
copy into ``(num_tokens, vocab_size)``), each rank's GEMM writes its shard
into its own uncached peer buffer, and the verify reads the shards in place
(`logits.PeerShardLogits`, `logits.LogitShards.peer_tables`). Its one read
of every logit, the tile statistics, stays on each rank's own shard: a rank
takes its shard's tiles alone and stores their statistics into every rank's
(`logits.StatsPush`); a flag kernel then waits until every rank's statistics,
and so its GEMM, are in (`_shard_flag_sync`, inside the verify), and the
renorm and the chain read the statistics, and the peers' logits at the few
ids they need, in place. The race fix-up reads the rank's own shard alone.
The tokens and the statistics are the gathered verify's bit for bit: the
same logits, tiled per shard as the strided view of a gather would be, each
tile's statistics by the same code.

The buffer, one a rank, every rank's at the same offsets
(`PeerVerifyLogits`):

* two halves of ``max_tokens`` rows of ``vocab_shard_size`` logits, a
  verify's the half its count's parity picks: a rank writes verify L + 2's
  shard only past its verify L + 1's flag wait, which every rank reaches
  only past its verify L's reads (same stream);
* the shard tables, ``max_tokens`` rows as far apart as the logits' rows,
  each ``num_vocab_shards`` int64: entry s the elements from this rank's
  buffer to rank s's (the same for every row and half), so a token's table
  lies a fixed distance from its first logit in either half;
* the flags, a rank's own 128 B line each: rank r's verify count, stored by
  rank r into every rank's buffer;
* two halves of tile statistics (`TileStats` of ``max_tokens`` tokens'
  tiles), by the same parity: a rank stores verify L + 2's statistics into
  a peer's half only past its own verify L + 1's flag wait, which that peer
  reaches only past its verify L's reads.

The verify count is a device word (``counter``), so a verify recorded in a
CUDA graph tags its flags as an eager one does.

Every TP rank must take this path on the same verifies (`fits` and the
caller's conditions read the batch alone), or the flag wait never ends.

Only verifies of up to `peer_verify_max_tokens` tokens take it
(`PEER_VERIFY_MAX_TOKENS`: by default the race's largest verify; each rank's
statistics read its own shard alone, so the fabric carries the statistics'
words, not the shards, and the in-place verify stays cheaper than the
gather as the batch grows). A larger verify all-gathers, and its logits are verified as the same per-shard view
(`shard_view`), so which path a verify takes changes no bit of it.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from atom.model_ops.spec_sampling.verify.logits import PeerShardLogits, StatsPush

#: A rank's flag line, in int32 words.
FLAG_WORDS = tl.constexpr(32)
_FLAG_BYTES = 32 * 4

#: The most tokens a verify reads the peer shards in place for, unless
#: ``ATOM_SPEC_LOSSLESS_PEER_VERIFY_MAX_TOKENS`` says otherwise (module doc):
#: MI355X, TP8 DeepSeek-V4.1, 5 drafts, each rank's statistics pushed
#: (`logits.StatsPush`): in place against the gather, 6 tokens -37 us a
#: verify, 48 tokens -78 us, 96 tokens -110 us, so the cap is the race's
#: largest verify (16 requests). Reading the peers' shards (no push), they
#: crossed between 36 and 48 tokens.
PEER_VERIFY_MAX_TOKENS = 96


#: The GPUs the peer verify has been run on, bit for bit against the gathered
#: verify on real ranks (tests/gpu/test_peer_verify_logits.py, TP2 / TP4 /
#: TP8) and served: MI355X. Its ordering across devices (each rank's flag
#: stored by a system-scope release after its GEMM and its statistics' stores
#: into the peers' buffers, volatile spins on uncached peer memory) is not
#: arch-specific code, but no other GPU has run it; elsewhere the verify
#: keeps the all-gather, verified as the same per-shard view (`shard_view`).
PEER_VERIFY_ARCHS = ("gfx950",)


def peer_verify_unsupported_reason(arch: str) -> str | None:
    """Why the peer verify stays closed on ``arch`` (None: it opens)."""
    if arch in PEER_VERIFY_ARCHS:
        return None
    return f"validated on {', '.join(PEER_VERIFY_ARCHS)} only, this GPU is {arch}"


def peer_verify_max_tokens(race_tokens: int, tokens_per_req: int) -> int:
    """The tokens a rank's peer buffer holds (`PeerVerifyLogits`
    ``max_tokens``): a race-sized verify's ``race_tokens``, capped by
    ``ATOM_SPEC_LOSSLESS_PEER_VERIFY_MAX_TOKENS`` (unset:
    `PEER_VERIFY_MAX_TOKENS`); 0, no buffer, where the cap holds no request
    of ``tokens_per_req`` tokens."""
    from atom.utils import envs

    cap = envs.ATOM_SPEC_LOSSLESS_PEER_VERIFY_MAX_TOKENS
    cap = PEER_VERIFY_MAX_TOKENS if cap is None else cap
    tokens = min(race_tokens, cap)
    return tokens if tokens >= tokens_per_req else 0


def shard_view(logits, peer):
    """A verify's logits as the peer verify tiles them: the gathered
    ``(num_tokens, 1, vocab_size)`` logits of a step the peer buffer ``peer``
    did not take (`fits`) viewed as ``peer.tp_size`` vocab shards, so the
    verify reads the logits it would read in the peer buffers, tiled alike
    (no copy). Anything else (no buffer, the buffer's own logits, a
    DP-sharded head's shards) as it is."""
    if (
        peer is None
        or not isinstance(logits, torch.Tensor)
        or logits.dim() != 3
        or logits.shape[1] != 1
        or not logits.is_contiguous()
    ):
        return logits
    num_tokens, _, vocab_size = logits.shape
    assert vocab_size % peer.tp_size == 0, (vocab_size, peer.tp_size)
    return logits.view(num_tokens, peer.tp_size, vocab_size // peer.tp_size)


@triton.jit
def _shard_flag_sync(
    counter_ptr,
    flags_ptr,
    peers_ptr,
    tp_rank,
    FLAG_OFF: tl.constexpr,
    TP_SIZE: tl.constexpr,
):
    """This rank's verify count into every rank's flag ``tp_rank`` (one vector
    release store at system scope: the GEMM that wrote the shard ran
    before), then wait until every rank's flag in ours reaches it. The int32
    count wraps: a flag is behind while its wrapping difference from the
    tag is negative, and no rank gets more than a verify ahead of another,
    so a peer already a verify ahead passes, across the wrap too."""
    offs = tl.arange(0, TP_SIZE)
    tag = tl.load(counter_ptr) + 1
    tl.store(counter_ptr, tag)
    bases = tl.load(peers_ptr + offs).to(tl.pointer_type(tl.int32))
    tl.atomic_xchg(
        bases + FLAG_OFF + tp_rank * FLAG_WORDS,
        tl.zeros([TP_SIZE], tl.int32) + tag,
        sem="release",
        scope="sys",
    )
    v = tl.load(flags_ptr + offs * FLAG_WORDS, volatile=True)
    while tl.min(v - tag, axis=0) < 0:
        v = tl.load(flags_ptr + offs * FLAG_WORDS, volatile=True)


class PeerVerifyLogits:
    """A rank's peer logits buffer (module doc) for verifies of up to
    ``max_tokens`` tokens over ``tp_size`` vocab shards of
    ``vocab_shard_size`` ids; opened over ``group`` (the TP CPU group),
    collective: every rank must reach it."""

    def __init__(
        self,
        max_tokens: int,
        vocab_shard_size: int,
        tp_rank: int,
        tp_size: int,
        group,
        device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        from atom.mono.runtime.lifecycle import owned_peer_buffer

        assert 1 < tp_size and tp_size & (tp_size - 1) == 0, tp_size
        esize = torch.empty(0, dtype=dtype).element_size()
        self.max_tokens = max_tokens
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        row_bytes = vocab_shard_size * esize
        # a row's shard table: tp_size int64 entries, 8-byte aligned in
        # every row (the verify's 8-byte loads)
        assert row_bytes % 8 == 0 and row_bytes >= 8 * tp_size, (
            vocab_shard_size,
            tp_size,
        )
        half_bytes = max_tokens * row_bytes
        tables_off = 2 * half_bytes
        flags_off = tables_off + half_bytes
        # the statistics' two halves, each of every token's tiles
        stats_off = _aligned(flags_off + tp_size * _FLAG_BYTES)
        slot_tiles = max_tokens * num_vocab_tiles(vocab_shard_size, tp_size)
        stats_bytes = _tile_stats_bytes(slot_tiles)
        nbytes = stats_off + 2 * stats_bytes
        buffer, _ = owned_peer_buffer(self, nbytes, group, tp_rank, tp_size, device)
        buffer.bytes.zero_()
        addresses = [int(a) for a in buffer.addresses.tolist()]
        mine = addresses[tp_rank]
        assert all((a - mine) % esize == 0 for a in addresses)
        deltas = torch.tensor(
            [(a - mine) // esize for a in addresses], dtype=torch.int64
        )
        tables = buffer.bytes[tables_off:flags_off].view(max_tokens, row_bytes)
        tables[:, : 8 * tp_size].copy_(
            deltas.to(device).view(torch.uint8).unsqueeze(0).expand(max_tokens, -1)
        )
        self.halves = [
            buffer.bytes[h * half_bytes : (h + 1) * half_bytes]
            .view(dtype)
            .view(max_tokens, vocab_shard_size)
            for h in (0, 1)
        ]
        # elements from a token's first logit (either half) to its table
        self.table_offsets = [(tables_off - h * half_bytes) // esize for h in (0, 1)]
        self.flags = buffer.bytes[flags_off:stats_off].view(torch.int32)
        self.flag_offset = flags_off // 4
        self.peers = buffer.addresses
        assert self.peers.is_cuda and self.peers.dtype == torch.int64
        stats = [
            _tile_stats_regions(buffer.bytes, stats_off + h * stats_bytes, slot_tiles)
            for h in (0, 1)
        ]
        # each half's statistics push (`logits.StatsPush`)
        self.pushes = [
            StatsPush(tp_rank, self.peers.data_ptr(), stats[h], h, self.verify_sync)
            for h in (0, 1)
        ]
        self.counter = torch.zeros(1, dtype=torch.int32, device=device)
        self.verifies = 0
        # a verify's GEMM ran whose verify has not waited yet (`verify_sync`)
        self._owed = False
        self._buffer = buffer
        # every rank past its zeroing and its tables before any rank's flag
        torch.cuda.synchronize(device)
        torch.distributed.barrier(group=group)
        # the flag kernel compiled here, every rank at once, not inside the
        # first verify while the peers wait (its count's first tag)
        self.sync()
        torch.cuda.synchronize(device)

    def fits(self, num_tokens: int) -> bool:
        return 0 < num_tokens <= self.max_tokens

    def half(self) -> int:
        """The half the next verify writes."""
        return self.verifies & 1

    def logits(self, head, x: torch.Tensor) -> PeerShardLogits:
        """``head``'s logits of ``x`` (``(num_tokens, hidden)``, `fits`): this
        rank's shard written into the next half. The verify of them waits on
        the ranks' flags once its statistics are stored (`verify_sync`, the
        half's `logits.StatsPush`); a verify that never did (none ran on
        these logits, on every rank alike) waits here first, before this
        GEMM overwrites what its peers may still read."""
        if self._owed:
            self.verify_sync()
        h = self.half()
        self.verifies += 1
        out = self.halves[h][: x.shape[0]]
        head.local_logits(x, out=out)
        self._owed = True
        return PeerShardLogits(out, self.tp_size, self.table_offsets[h], self.pushes[h])

    def verify_sync(self) -> None:
        """The verify's flag wait (`logits.StatsPush.sync`): every rank's
        statistics, and its GEMM before them, in."""
        self._owed = False
        self.sync()

    def sync(self) -> None:
        _shard_flag_sync[(1,)](
            self.counter,
            self.flags,
            self.peers,
            self.tp_rank,
            FLAG_OFF=self.flag_offset,
            TP_SIZE=self.tp_size,
            num_warps=1,
        )

    def warmup_logits(self, num_tokens: int) -> PeerShardLogits:
        """Logits laid as a verify's (no GEMM: every rank's buffer holds what
        it holds, zeros before serving), for compiling the verify's builds.
        A ratio verify of them pushes its statistics and waits on the flags
        as a serving one does: every rank warms up alike, on the same zero
        logits, so each stores the same statistics and waits as often."""
        return PeerShardLogits(
            self.halves[0][:num_tokens],
            self.tp_size,
            self.table_offsets[0],
            self.pushes[0],
        )


def _aligned(nbytes: int, align: int = 256) -> int:
    return -(-nbytes // align) * align


def num_vocab_tiles(vocab_shard_size: int, tp_size: int) -> int:
    """Tiles a token's logits cut over ``tp_size`` shards of
    ``vocab_shard_size`` ids (`logits.LogitShards.num_tiles`)."""
    from atom.model_ops.spec_sampling.verify.layout import TILE
    from atom.model_ops.spec_sampling.verify.logits import LogitShards

    return LogitShards(tp_size, vocab_shard_size, TILE).num_tiles


def _tile_stats_fields(slot_tiles: int):
    """Each `TileStats` region's (shape, dtype), in order."""
    from atom.model_ops.spec_sampling.verify.layout import WINDOW

    return (
        ((slot_tiles,), torch.float32),
        ((slot_tiles,), torch.int32),
        ((slot_tiles,), torch.float32),
        ((slot_tiles, WINDOW), torch.int16),
    )


def _region_bytes(shape, dtype) -> int:
    n = 1
    for d in shape:
        n *= d
    return _aligned(n * torch.empty(0, dtype=dtype).element_size())


def _tile_stats_bytes(slot_tiles: int) -> int:
    """Bytes of one half's statistics regions, each 256-byte aligned."""
    return sum(_region_bytes(*f) for f in _tile_stats_fields(slot_tiles))


def _tile_stats_regions(raw: torch.Tensor, offset: int, slot_tiles: int):
    """The `TileStats` of ``slot_tiles`` slot tiles in the bytes ``raw``
    from ``offset`` on (`_tile_stats_bytes` of them)."""
    from atom.model_ops.spec_sampling.verify.softmax_tile_stats_from_logits import (
        TileStats,
    )

    regions = []
    for shape, dtype in _tile_stats_fields(slot_tiles):
        nbytes = _region_bytes(shape, dtype)
        size = 1
        for d in shape:
            size *= d
        region = raw[offset : offset + nbytes].view(dtype)[:size].view(shape)
        regions.append(region)
        offset += nbytes
    return TileStats(*regions)
