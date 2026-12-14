# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Re-shard a TP-split weight between its TP shards and its full form, both as
post-load processing left them.

Post-load processing (shuffle, swizzle, tiling) runs on the full tensor in one
configuration and on each shard in the other, so a shard is in general not a
slice of the full tensor: its bytes are there, but scattered at the
processing's tile granularity. Both are byte permutations of the same
payload, so the move is:

- byte moves (``relayout``) land the shards back to back in the full tensor's
  own region, in shard order ("concat order");
- one on-device permutation of that region, ``to_full`` (concat -> full
  order) or ``to_concat`` (back), through a temporary buffer of the region's
  size (an idle workspace during a switch).

The permutation is a block map found by content: blocks of both sides are
hashed and sorted, equal hashes paired in position order (so equal blocks,
e.g. padding, pair up in order and the map keeps its structure), and the
paired bytes are checked. It does not depend on what the processing is.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

_BLOCKS = (64, 32, 16, 8)
_CHUNK = 1 << 22  # index entries materialized at a time


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(-1).view(torch.uint8)


def _hash(data: torch.Tensor, block: int) -> torch.Tensor:
    """A 64-bit hash of each ``block`` bytes of ``data``, a chunk of blocks at
    a time. Each word is mixed before the sum: a sum of words times
    constants alone collides on low-entropy data (MX scales repeating a few
    values), and then a larger block size fails for no reason."""
    words = data.view(-1, block).view(torch.int64)
    k = torch.arange(1, block // 8 + 1, dtype=torch.int64, device=data.device)
    k = k * -7046029254386353131 + 7809847782465536322
    out = torch.empty(words.shape[0], dtype=torch.int64, device=data.device)
    step = max(1, _CHUNK // k.numel())
    for a in range(0, words.shape[0], step):
        x = words[a : a + step] * k
        x ^= x >> 31
        x *= -4658895280553007687
        h = x.sum(-1)
        out[a : a + step] = h ^ (h >> 29)
    return out


@dataclass
class BlockMap:
    """Concat-order block ``k * J + j`` is full-order block
    ``outer[k] + inner[j]`` (``J = inner.numel()``). Uncompressed: one row,
    ``outer = [0]``, ``inner`` the whole map; ``compress`` finds a smaller J
    where the map repeats (one row a shard x expert, say)."""

    block: int
    inner: torch.Tensor  # int64
    outer: torch.Tensor  # int64
    nbytes: int

    @property
    def nblocks(self) -> int:
        return self.nbytes // self.block

    @property
    def identity(self) -> bool:
        j = self.inner.numel()
        dev = self.inner.device
        return bool(
            torch.equal(self.inner, torch.arange(j, device=dev))
            and torch.equal(self.outer, torch.arange(0, self.nblocks, j, device=dev))
        )

    def index(self, k0: int = 0, k1: int | None = None, device=None) -> torch.Tensor:
        """The full-order blocks of rows ``k0:k1``, flat, as int64 on
        ``device`` (default: where the map is). The map may be stored int32
        on the host (``to_host``) and is materialized a chunk at a time."""
        dev = device if device is not None else self.inner.device
        outer = self.outer[k0:k1].to(dev, torch.int64, non_blocking=True)
        inner = self.inner.to(dev, torch.int64, non_blocking=True)
        return (outer[:, None] + inner[None, :]).view(-1)

    def to_host(self) -> BlockMap:
        """Stored int32 in host memory (pinned where CUDA is), off the GPU."""
        pin = torch.cuda.is_available()

        def host(t):
            t = t.to("cpu", torch.int32)
            return t.pin_memory() if pin else t

        self.inner, self.outer = host(self.inner), host(self.outer)
        return self

    def stored_entries(self) -> int:
        return self.inner.numel() + self.outer.numel()


def _divisors(n: int) -> list[int]:
    small = [d for d in range(1, int(n**0.5) + 1) if n % d == 0]
    return sorted(set(small + [n // d for d in small]))


def compress(bmap: BlockMap) -> BlockMap:
    """The same map at the ``J`` (a divisor of the block count) that stores
    the fewest entries, among those for which every row is the first row's
    pattern shifted."""
    full = bmap.index()
    n = full.numel()
    best = bmap
    for j in _divisors(n):
        if j + n // j >= best.stored_entries():
            continue
        rows = full.view(-1, j)
        inner = rows[0] - rows[0, 0]
        # a few rows first: most candidates fail there, without a pass over
        # the whole map
        few = rows[-4:]
        if not torch.equal(few, few[:, :1] + inner[None, :]):
            continue
        outer = rows[:, 0].clone()
        if torch.equal(rows, outer[:, None] + inner[None, :]):
            best = BlockMap(bmap.block, inner.clone(), outer, bmap.nbytes)
    return best


def _gcd_all(x: torch.Tensor, g: int) -> int:
    """gcd of ``g`` and every element of ``x`` (int64, host or device)."""
    import math

    import numpy as np

    if g == 1 or x.numel() == 0:
        return g
    return math.gcd(g, int(np.gcd.reduce(x.detach().to("cpu", torch.int64).numpy())))


def widen(bmap: BlockMap) -> BlockMap:
    """The same map in blocks ``g`` times larger, ``g`` the largest factor
    that keeps it a block map: every run of consecutive blocks it moves
    starts and ends on a ``g`` boundary on both sides. A map found at 16 or 64
    B blocks often moves runs of hundreds of them (a shard's rows): one index
    per run instead of one per 16 B, so the permute kernels walk a few wide
    rows instead of ~10^9 narrow ones."""
    inner = bmap.inner.to(torch.int64)
    outer = bmap.outer.to(torch.int64)
    j = inner.numel()
    if j < 2:
        return bmap
    cut = torch.nonzero(inner[1:] - inner[:-1] != 1).flatten() + 1
    starts = torch.cat([torch.zeros(1, dtype=torch.int64, device=cut.device), cut])
    ends = torch.cat([cut, torch.full((1,), j, dtype=torch.int64, device=cut.device)])
    g = j
    for part in (starts, ends - starts, inner[starts], outer):
        g = _gcd_all(part, g)
        if g == 1:
            return bmap
    return BlockMap(bmap.block * g, inner[::g] // g, outer // g, bmap.nbytes)


def find_block_map(
    full: torch.Tensor, shards: list[torch.Tensor], blocks=_BLOCKS
) -> BlockMap | None:
    """The block permutation from ``cat(shards)`` bytes to ``full``'s, at the
    largest block size that works; None when the bytes differ as multisets
    (processing that is not a permutation of the shards' bytes)."""
    fb = _bytes(full)
    cb = torch.cat([_bytes(s) for s in shards])
    if fb.numel() != cb.numel():
        return None
    n = fb.numel()
    for block in blocks:
        if n % block:
            continue
        fh, ch = _hash(fb, block), _hash(cb, block)
        # stable sorts: equal blocks keep position order on both sides
        f_order = torch.argsort(fh, stable=True)
        c_order = torch.argsort(ch, stable=True)
        if not torch.equal(fh[f_order], ch[c_order]):
            continue
        index = torch.empty_like(c_order)
        index[c_order] = f_order
        if torch.equal(fb.view(-1, block)[index], cb.view(-1, block)):
            return compress(
                BlockMap(
                    block,
                    index,
                    torch.zeros(1, dtype=index.dtype, device=index.device),
                    n,
                )
            )
    return None


def locate(full: torch.Tensor, part: torch.Tensor, blocks=_BLOCKS) -> BlockMap | None:
    """Where ``part``'s blocks are in ``full`` (a slice of it, e.g. a TP shard
    of a tensor another layout holds whole): a map from ``part``'s blocks to
    ``full``'s (``nbytes`` the part's), at the largest block size that places
    every one; equal blocks go to equal ones in order (`merge_located` makes
    the parts' maps one permutation). None if some block is nowhere."""
    fb, pb = _bytes(full), _bytes(part)
    for block in blocks:
        if fb.numel() % block or pb.numel() % block:
            continue
        fh, ph = _hash(fb, block), _hash(pb, block)
        f_order = torch.argsort(fh, stable=True)
        sorted_f = fh[f_order]
        lo = torch.searchsorted(sorted_f, ph, side="left")
        hi = torch.searchsorted(sorted_f, ph, side="right")
        if bool((lo == hi).any()):
            continue
        index = _in_order(ph, f_order, lo, hi)
        if torch.equal(fb.view(-1, block)[index], pb.view(-1, block)):
            zero = torch.zeros(1, dtype=index.dtype, device=index.device)
            return compress(BlockMap(block, index, zero, pb.numel()))
    return None


def _in_order(ph, f_order, lo, hi) -> torch.Tensor:
    """The full block of each part block (hashes ``ph``, matches
    ``f_order[lo:hi]``): the n-th of equal part blocks to the n-th match."""
    p_order = torch.argsort(ph, stable=True)
    sorted_p = ph[p_order]
    nth = torch.arange(sorted_p.numel(), device=sorted_p.device)
    nth = nth - torch.searchsorted(sorted_p, sorted_p, side="left")
    index = torch.empty_like(p_order)
    index[p_order] = f_order[torch.minimum(lo[p_order] + nth, hi[p_order] - 1)]
    return index


def _place(fh, ph, f_order, lo, hi) -> torch.Tensor:
    """The full block of each part block. A block whose bytes are once in the
    full is placed there; one of equal blocks (padding, a scale repeated
    over rows) continues the run of the nearest uniquely placed block before
    it or after it, else takes the n-th equal one in order: a part that is
    runs of the full (a TP slice of experts) keeps its runs. Between two
    places where both continuations fit but differ (a run ends somewhere in
    equal blocks), the run before ends at the parts' most common run length
    (a layout's runs are alike: a slice's rows)."""
    index = f_order[lo]
    amb = (hi - lo) > 1
    if not bool(amb.any()):
        return index
    nf, m = fh.numel(), ph.numel()
    pos = torch.arange(m, device=ph.device)
    before = torch.where(amb, -1, pos).cummax(0).values
    after = torch.where(amb, m, pos).flip(0).cummin(0).values.flip(0)
    fwd = index[before.clamp(min=0)] + (pos - before)
    ok_f = amb & (before >= 0) & (fwd < nf)
    ok_f &= fh[fwd.clamp(max=nf - 1)] == ph
    bwd = index[after.clamp(max=m - 1)] - (after - pos)
    ok_b = amb & (after < m) & (bwd >= 0)
    ok_b &= fh[bwd.clamp(min=0)] == ph
    rest = amb & ~ok_f & ~ok_b
    if bool(rest.any()):
        index = torch.where(rest, _in_order(ph, f_order, lo, hi), index)
    index = torch.where(ok_f, fwd, torch.where(ok_b, bwd, index))
    both = ok_f & ok_b & (fwd != bwd)
    if bool(both.any()):
        head = torch.ones(m, dtype=torch.bool, device=ph.device)
        head[1:] = index[1:] != index[:-1] + 1
        run_at = torch.where(head, pos, 0).cummax(0).values
        heads = torch.nonzero(head).flatten()
        lengths = torch.diff(torch.cat([heads, heads.new_tensor([m])]))
        common = int(torch.mode(lengths).values)
        a1 = before.clamp(min=0)
        take_f = (pos - run_at[a1]) < common
        index = torch.where(both & ~take_f, bwd, index)
    return index


def _runs_of(index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``index`` (int64) as maximal runs of consecutive values: (first
    value, length) of each, in order."""
    n = index.numel()
    cut = torch.nonzero(index[1:] != index[:-1] + 1).flatten() + 1
    zero = torch.zeros(1, dtype=torch.int64, device=index.device)
    at = torch.cat([zero, cut])
    ln = torch.diff(torch.cat([at, zero + n]))
    return index[at], ln


def _from_runs(
    block: int, first: torch.Tensor, length: torch.Tensor, nbytes: int
) -> BlockMap:
    """The block map whose concat-order blocks are the runs ``first[i]``,
    ``first[i] + 1``, ... (``length[i]`` blocks each), back to back: in blocks
    as wide as every run allows, compressed. Its size follows the runs, not
    the bytes (a slice of 128 experts: a row a run, not one a 64 B block)."""
    import numpy as np

    first = first.to("cpu", torch.int64)
    length = length.to("cpu", torch.int64)
    keep = length > 0
    first, length = first[keep], length[keep]
    if first.numel() > 1:
        # merge runs that continue each other
        cont = first[1:] == first[:-1] + length[:-1]
        head = torch.cat([torch.ones(1, dtype=torch.bool, device="cpu"), ~cont])
        gid = torch.cumsum(head.to(torch.int64), 0) - 1
        length = torch.zeros(
            int(gid[-1]) + 1, dtype=torch.int64, device="cpu"
        ).index_add_(0, gid, length)
        first = first[head]
    g = 0
    if first.numel():
        g = int(np.gcd.reduce(np.concatenate([first.numpy(), length.numpy()])))
    if g == 0:  # one run from block 0, or none
        g = int(length.sum()) or 1
    rep = length // g
    total = int(rep.sum())
    lead = torch.cumsum(rep, 0) - rep
    coarse = torch.repeat_interleave(first // g, rep) + (
        torch.arange(total, device="cpu") - torch.repeat_interleave(lead, rep)
    )
    zero = torch.zeros(1, dtype=torch.int64, device="cpu")
    return compress(BlockMap(block * g, coarse, zero, nbytes))


def compact(block: int, index: torch.Tensor, nbytes: int) -> BlockMap:
    """``BlockMap`` of the full-order block ``index[k]`` of each part block
    ``k``, as small as its runs make it."""
    first, length = _runs_of(index.to(torch.int64))
    return _from_runs(block, first, length, nbytes)


def locate_part(
    full: torch.Tensor, part: torch.Tensor, blocks=_BLOCKS
) -> BlockMap | None:
    """Where ``part``'s blocks are in ``full`` (``full`` the T parts back to
    back, ``part`` a P layout's part of it, e.g. every expert's TP slice):
    like `locate`, at the largest block size that places every block and
    whose placed bytes compare equal, but equal blocks keep the part's runs
    (`_place`) and the map is kept as runs (`compact`): a few KiB for an
    expert tensor, not an index a block. Parts' maps that use a block twice
    are made one permutation by `deal_parts`. None if some block is
    nowhere."""
    fb, pb = _bytes(full), _bytes(part)
    for block in blocks:
        if fb.numel() % block or pb.numel() % block:
            continue
        fh, ph = _hash(fb, block), _hash(pb, block)
        f_order = torch.argsort(fh, stable=True)
        sorted_f = fh[f_order]
        lo = torch.searchsorted(sorted_f, ph, side="left")
        hi = torch.searchsorted(sorted_f, ph, side="right")
        if bool((lo == hi).any()):
            continue
        index = _place(fh, ph, f_order, lo, hi)
        if _equal_rows(fb.view(-1, block), index, pb.view(-1, block)):
            return compact(block, index, pb.numel())
    return None


def _equal_rows(fv: torch.Tensor, index: torch.Tensor, pv: torch.Tensor) -> bool:
    """``fv[index] == pv``, a chunk of rows at a time."""
    step = max(1, (_CHUNK * 16) // fv.shape[1])
    for a in range(0, index.numel(), step):
        if not torch.equal(fv[index[a : a + step]], pv[a : a + step]):
            return False
    return True


def placed(full: torch.Tensor, part: torch.Tensor, bmap: BlockMap) -> bool:
    """Whether ``bmap`` (e.g. another layer's `locate_part`) places
    ``part``'s bytes in ``full``."""
    fb, pb = _bytes(full), _bytes(part)
    if pb.numel() != bmap.nbytes or fb.numel() % bmap.block:
        return False
    j = bmap.inner.numel()
    fv, pv = fb.view(-1, bmap.block), pb.view(-1, bmap.block)
    step = max(1, _CHUNK // j)
    for k0 in range(0, bmap.outer.numel(), step):
        k1 = min(k0 + step, bmap.outer.numel())
        idx = bmap.index(k0, k1, fv.device)
        if bool(((idx < 0) | (idx >= fv.shape[0])).any()):
            return False
        if not torch.equal(fv[idx], pv[k0 * j : k1 * j]):
            return False
    return True


def _base_block(maps: list[BlockMap]) -> int:
    import math

    return math.gcd(*[m.block for m in maps])


def _part_runs(maps: list[BlockMap], base: int):
    """Every part's runs in ``base`` blocks: (part, offset in the part,
    first full block, length), each int64 on the host."""
    pid, at, first, length = [], [], [], []
    for p, m in enumerate(maps):
        f, n = _runs_of(m.index(device="cpu").to(torch.int64))
        w = m.block // base
        f, n = f * w, n * w
        pid.append(torch.full_like(f, p))
        at.append(torch.cumsum(n, 0) - n)
        first.append(f)
        length.append(n)
    return torch.cat(pid), torch.cat(at), torch.cat(first), torch.cat(length)


def tiles(maps: list[BlockMap], total_bytes: int) -> bool:
    """Whether the parts' maps place the ``total_bytes`` of the full each
    once (on their runs, not their blocks)."""
    if not maps:
        return False
    base = _base_block(maps)
    if total_bytes % base or sum(m.nbytes for m in maps) != total_bytes:
        return False
    _, _, first, length = _part_runs(maps, base)
    o = torch.argsort(first)
    first, length = first[o], length[o]
    end = first + length
    return bool(
        first[0] == 0
        and int(end[-1]) == total_bytes // base
        and torch.equal(first[1:], end[:-1])
    )


def _expanded(m: BlockMap, base: int, device) -> torch.Tensor:
    """``m``'s full-order blocks in ``base`` blocks (int64 on ``device``)."""
    w = m.block // base
    i = m.index(device=device).to(torch.int64)
    return (i[:, None] * w + torch.arange(w, device=device)[None, :]).view(-1)


def same_bytes(full: torch.Tensor, a: BlockMap, b: BlockMap) -> bool:
    """Whether maps ``a`` and ``b`` of one part take the same bytes of
    ``full`` (``b`` another layer's dealt map, ``a`` this layer's)."""
    import math

    fb = _bytes(full)
    base = math.gcd(a.block, b.block)
    if a.nbytes != b.nbytes or fb.numel() % base:
        return False
    ia, ib = _expanded(a, base, fb.device), _expanded(b, base, fb.device)
    n = fb.numel() // base
    if bool(((ib < 0) | (ib >= n)).any()):
        return False
    fv = fb.view(-1, base)
    step = max(1, (_CHUNK * 16) // base)
    return all(
        torch.equal(fv[ia[k : k + step]], fv[ib[k : k + step]])
        for k in range(0, ia.numel(), step)
    )


def deal_parts(
    full: torch.Tensor, maps: list[BlockMap], tried: list | None = None
) -> list[BlockMap] | None:
    """The parts' maps made one permutation of ``full``'s blocks: a block
    some parts use twice stays with the use that fits its part's runs best
    (`_use_scores`), the others take the blocks no part uses, of equal
    bytes, in order. ``tried``: maps
    dealt before (other layers'), each taken whole if it places every part's
    bytes (layers share one dealing, and its objects); a new dealing is
    added to it. None if the parts' blocks are not ``full``'s once."""
    for dealt in tried or ():
        if len(dealt) == len(maps) and all(
            same_bytes(full, m, d) for m, d in zip(maps, dealt)
        ):
            return dealt
    got = _deal(full, maps)
    if got is not None and tried is not None:
        tried.append(got)
    return got


def _use_scores(index: torch.Tensor) -> torch.Tensor:
    """Per block of one part's map (``index``, int64): 4 if it lies further
    than the part's most common run length from its run's start or end, plus
    the number of its neighbours (0-2) it does not continue."""
    m = index.numel()
    pos = torch.arange(m, device=index.device)
    head = torch.ones(m, dtype=torch.bool, device=index.device)
    head[1:] = index[1:] != index[:-1] + 1
    tail = torch.ones(m, dtype=torch.bool, device=index.device)
    tail[:-1] = head[1:]
    heads = torch.nonzero(head).flatten()
    common = int(
        torch.mode(torch.diff(torch.cat([heads, heads.new_tensor([m])]))).values
    )
    run_at = torch.where(head, pos, 0).cummax(0).values
    run_end = torch.where(tail, pos, m).flip(0).cummin(0).values.flip(0)
    far = ((pos - run_at) >= common) | ((run_end - pos) >= common)
    return far.to(torch.int64) * 4 + head.to(torch.int64) + tail.to(torch.int64)


def _deal(full: torch.Tensor, maps: list[BlockMap]) -> list[BlockMap] | None:
    fb = _bytes(full)
    base = _base_block(maps)
    if fb.numel() % base or sum(m.nbytes for m in maps) != fb.numel():
        return None
    n = fb.numel() // base
    dev = fb.device
    idx = [_expanded(m, base, dev) for m in maps]
    flat = torch.cat(idx)
    if bool(((flat < 0) | (flat >= n)).any()):
        return None
    counts = torch.bincount(flat, minlength=n)
    if not bool((counts != 1).any()):
        return list(maps)
    # of a block's uses keep one inside a run of its part's common length
    # (not where a run went on past its end into equal blocks), then one
    # continuing a run
    score = torch.cat([_use_scores(i) for i in idx])
    one = torch.ones(1, dtype=torch.bool, device=dev)
    order = torch.argsort(flat * 8 + score, stable=True)
    sf = flat[order]
    dup = torch.cat([~one, sf[1:] == sf[:-1]])
    excess = order[dup].sort().values
    free = torch.nonzero(counts == 0).flatten()
    fh = _hash(fb, base)
    eh, frh = fh[flat[excess]], fh[free]
    eo, fo = torch.argsort(eh, stable=True), torch.argsort(frh, stable=True)
    if excess.numel() != free.numel() or not torch.equal(eh[eo], frh[fo]):
        return None
    fv = fb.view(-1, base)
    old = flat[excess[eo]]
    if not torch.equal(fv[free[fo]], fv[old]):
        return None
    flat[excess[eo]] = free[fo]
    out = []
    for m, i in zip(maps, flat.split([i.numel() for i in idx])):
        out.append(compact(base, i, m.nbytes))
    return out


def reshard_moves(
    located: list[BlockMap], t_bytes: list[int]
) -> tuple[list[list[tuple[int, int, int, int]]], list[BlockMap], list[BlockMap]]:
    """Plan an all-to-all re-shard: P part ``p`` is the blocks
    ``located[p]`` of the concat of the T parts (``t_bytes`` each, in rank
    order), the P parts together each of those blocks once (`deal_parts`).
    Each T part is permuted so that what goes to each P rank lies back to
    back in P rank order, moved as one piece a pair of ranks, and each P part
    permuted from source rank order to its own. Returns, per P rank, its
    moves ``(T rank, offset in the permuted T part, offset in the P part
    before its permute, bytes)``; the P permutes; the T permutes (concat
    order = the permuted order). Worked on the maps' runs, so its cost
    follows them, not the bytes. Raises ``ValueError`` if the parts are not
    one permutation."""
    base = _base_block(located)
    if any(n % base for n in t_bytes):
        raise ValueError("the T parts are not whole blocks of the parts' maps")
    nb = [n // base for n in t_bytes]
    total = sum(nb)
    if not tiles(located, total * base):
        raise ValueError("the parts are not the T parts' blocks, each once")
    pid, at, first, _ = _part_runs(located, base)
    o = torch.argsort(first)
    pid, at, first = pid[o], at[o], first[o]
    tb = torch.tensor([0] + nb, dtype=torch.int64, device="cpu").cumsum(0)
    # the runs cut where a T part starts: each segment one P part's, one T's
    seg = torch.unique(torch.cat([first, tb[:-1]]))
    seg = seg[seg < total]
    seg_n = torch.diff(torch.cat([seg, seg.new_tensor([total])]))
    run = torch.searchsorted(first, seg, right=True) - 1
    t = torch.searchsorted(tb, seg, right=True) - 1
    p = pid[run]
    p_at = at[run] + seg - first[run]
    t_at = seg - tb[t]

    def order(*keys):  # lexicographic, first key outermost
        o = torch.arange(seg.numel(), device="cpu")
        for k in reversed(keys):
            o = o[torch.argsort(k[o], stable=True)]
        return o

    nt = len(nb)
    moves: list[list] = [[] for _ in located]
    # each T part: what goes to P rank 0, then 1, ...; each in P order
    t_maps, t_where = [], {}
    o = order(t, p, p_at)
    for r in range(nt):
        sel = o[t[o] == r]
        t_maps.append(_from_runs(base, t_at[sel], seg_n[sel], nb[r] * base))
        c = 0
        for q in range(len(located)):
            n = int(seg_n[sel[p[sel] == q]].sum())
            if n:
                t_where[(q, r)] = (c, n)
            c += n
    p_maps = []
    o = order(p, t, p_at)
    for q, m in enumerate(located):
        sel = o[p[o] == q]
        p_maps.append(_from_runs(base, p_at[sel], seg_n[sel], m.nbytes))
        c = 0
        for r in range(nt):
            if (q, r) in t_where:
                ta, n = t_where[(q, r)]
                moves[q].append((r, ta * base, c * base, n * base))
                c += n
    return moves, p_maps, t_maps


def merge_located(full: torch.Tensor, parts: list[BlockMap]) -> BlockMap | None:
    """The permutation from ``cat`` of the parts (each placed in ``full`` by
    `locate`, the parts together ``full``'s bytes) to ``full``: blocks of
    equal bytes paired in order. None if the parts do not make ``full``."""
    fb = _bytes(full)
    block = parts[0].block if parts else 0
    if not parts or any(p.block != block for p in parts):
        return None
    if sum(p.nbytes for p in parts) != fb.numel():
        return None
    idx = torch.cat([p.index(device=fb.device) for p in parts])
    fh = _hash(fb, block)
    ch = fh[idx]
    f_order = torch.argsort(fh, stable=True)
    c_order = torch.argsort(ch, stable=True)
    if not torch.equal(fh[f_order], ch[c_order]):
        return None
    index = torch.empty_like(c_order)
    index[c_order] = f_order
    fv = fb.view(-1, block)
    if not torch.equal(fv[index], fv[idx]):
        return None
    zero = torch.zeros(1, dtype=index.dtype, device=index.device)
    return compress(BlockMap(block, index, zero, fb.numel()))


def check_block_map(
    full: torch.Tensor, shards: list[torch.Tensor], bmap: BlockMap
) -> bool:
    """Whether ``bmap`` (e.g. another layer's) places these shards' bytes."""
    fb = _bytes(full)
    cb = torch.cat([_bytes(s) for s in shards])
    if fb.numel() != bmap.nbytes or cb.numel() != bmap.nbytes:
        return False
    j = bmap.inner.numel()
    fv, cv = fb.view(-1, bmap.block), cb.view(-1, bmap.block)
    step = max(1, _CHUNK // j)
    for k0 in range(0, bmap.outer.numel(), step):
        k1 = min(k0 + step, bmap.outer.numel())
        if not torch.equal(fv[bmap.index(k0, k1, fv.device)], cv[k0 * j : k1 * j]):
            return False
    return True


class MapCache:
    """Block maps by size signature: layers that share shapes and processing
    share one map, checked against each layer's bytes before it is reused."""

    def __init__(self):
        self.maps: dict[tuple, list[BlockMap]] = {}

    def find(self, full: torch.Tensor, shards: list[torch.Tensor]) -> BlockMap | None:
        key = (full.dtype, tuple(full.shape), tuple(_bytes(s).numel() for s in shards))
        for m in self.maps.get(key, ()):
            if check_block_map(full, shards, m):
                return m
        m = find_block_map(full, shards)
        if m is not None:
            self.maps.setdefault(key, []).append(m)
        return m


# inner maps up to this many entries are kept on the device between switches
# (int32): the maps are shared by every layer of a shape, a few MiB in all
_DEVICE_INNER_MAX = 1 << 22


def _device_inner(bmap: BlockMap, device) -> torch.Tensor:
    """``bmap.inner`` as int64 on ``device``: kept there (int32) once, when
    small, instead of copied from the host every chunk of every switch."""
    cache = bmap.__dict__.setdefault("_device_inner", {})
    key = str(device)
    got = cache.get(key)
    if got is None:
        got = bmap.inner.to(device, non_blocking=True)
        if got.dtype != torch.int32:
            got = got.to(torch.int32)
        if bmap.inner.numel() <= _DEVICE_INNER_MAX:
            cache[key] = got
    return got.to(torch.int64)


def _rows(bmap: BlockMap, device):
    """(first, end, full-order index) a chunk of concat-order blocks at a
    time; the index made on ``device`` (the host map copied as int32, widened
    there)."""
    j = bmap.inner.numel()
    step = max(1, _CHUNK // j)
    inner = _device_inner(bmap, device)
    for k0 in range(0, bmap.outer.numel(), step):
        k1 = min(k0 + step, bmap.outer.numel())
        outer = bmap.outer[k0:k1].to(device, non_blocking=True).to(torch.int64)
        yield k0 * j, k1 * j, (outer[:, None] + inner[None, :]).view(-1)


def _block_rows(x: torch.Tensor, block: int) -> torch.Tensor:
    """``x`` (uint8) as rows of one block, in the widest element that fits
    (fewer, wider elements for the gather / scatter kernels)."""
    for dtype, width in ((torch.int64, 8), (torch.int32, 4)):
        if block % width == 0 and x.data_ptr() % width == 0:
            return x.view(dtype).view(-1, block // width)
    return x.view(-1, block)


def to_full(region: torch.Tensor, bmap: BlockMap, tmp: torch.Tensor) -> None:
    """Permute ``region`` (uint8, concat order) into full order in place,
    through ``tmp`` (at least the region's bytes)."""
    t = tmp[: bmap.nbytes]
    t.copy_(region)
    dst, src = _block_rows(region, bmap.block), _block_rows(t, bmap.block)
    if dst.dtype != src.dtype:
        dst, src = region.view(-1, bmap.block), t.view(-1, bmap.block)
    for a, b, idx in _rows(bmap, region.device):
        dst.index_copy_(0, idx, src[a:b])


def to_concat(region: torch.Tensor, bmap: BlockMap, tmp: torch.Tensor) -> None:
    """Permute ``region`` (uint8, full order) into concat order in place."""
    t = tmp[: bmap.nbytes]
    t.copy_(region)
    dst, src = _block_rows(region, bmap.block), _block_rows(t, bmap.block)
    if dst.dtype != src.dtype:
        dst, src = region.view(-1, bmap.block), t.view(-1, bmap.block)
    for a, b, idx in _rows(bmap, region.device):
        torch.index_select(src, 0, idx, out=dst[a:b])


@dataclass
class Runs:
    """A TP-split weight whose shards repeat some of its bytes (a replicated
    part, e.g. KV heads every rank holds): moved as byte runs straight to their
    places, no permutation. ``to_full``: (shard, offset in it, offset in the
    full tensor, bytes), each full byte once; ``to_shards``: (offset in the
    full tensor, bytes, ((shard, offset in it), ...)), every shard byte."""

    to_full: list[tuple[int, int, int, int]]
    to_shards: list[tuple[int, int, tuple[tuple[int, int], ...]]]


def _runs(pairs):
    """(shard, shard block, full block) sorted by shard order -> maximal runs
    (shard, first shard block, first full block, length)."""
    out = []
    for s, a, f in pairs:
        if (
            out
            and out[-1][0] == s
            and out[-1][1] + out[-1][3] == a
            and out[-1][2] + out[-1][3] == f
        ):
            out[-1][3] += 1
        else:
            out.append([s, a, f, 1])
    return out


def _longest_runs(fv, svs, fh, order, sorted_h, candidates: int = 16):
    """Each shard as runs of the full tensor's blocks, greedily: at each shard
    block the longest match among (up to ``candidates``) places with its hash,
    preferring the previous run's continuation, then places not yet taken.
    Returns each shard's full block indices, or None."""
    nf = fv.shape[0]
    taken = torch.zeros(nf, dtype=torch.bool, device=fv.device)
    out = []
    for xv in svs:
        m = xv.shape[0]
        ch = _hash(xv.reshape(-1), xv.shape[1])
        lo_all = torch.searchsorted(sorted_h, ch, side="left").tolist()
        hi_all = torch.searchsorted(sorted_h, ch, side="right").tolist()
        idx = torch.empty(m, dtype=torch.int64, device=fv.device)
        j, prev_end = 0, -1
        while j < m:
            lo, hi = lo_all[j], hi_all[j]
            if lo == hi:
                return None
            cands = order[lo:hi]
            if cands.numel() > candidates:
                free = cands[~taken[cands]]
                cands = torch.cat([free[:candidates], cands[:1]])
            cl = cands.tolist()
            if 0 <= prev_end < nf and fh[prev_end] == ch[j] and prev_end not in cl:
                cl.insert(0, prev_end)
            best, best_len = -1, 0
            for c in cl:
                k = min(m - j, nf - c)
                eq = (fv[c : c + k] == xv[j : j + k]).all(dim=1)
                ln = k if bool(eq.all()) else int(torch.argmin(eq.to(torch.uint8)))
                # a longer run, or as long but continuing or not yet taken
                if ln > best_len or (
                    ln == best_len and ln > 0 and (c == prev_end or not bool(taken[c]))
                ):
                    best, best_len = c, ln
            if best_len == 0:
                return None
            idx[j : j + best_len] = torch.arange(
                best, best + best_len, device=fv.device
            )
            taken[best : best + best_len] = True
            j += best_len
            prev_end = best + best_len
        out.append(idx)
    return out


def find_runs(
    full: torch.Tensor,
    shards: list[torch.Tensor],
    blocks=_BLOCKS,
    max_runs: int = 1 << 16,
) -> Runs | None:
    """``Runs`` placing every shard block in ``full`` (shards may repeat full
    blocks), at the largest block size that works; None if some shard byte
    is nowhere in ``full``, some full byte in no shard, or the runs are too
    many to move as pieces."""
    fb = _bytes(full)
    sbs = [_bytes(s) for s in shards]
    n = fb.numel()
    for block in blocks:
        if n % block or any(x.numel() % block for x in sbs):
            continue
        fh = _hash(fb, block)
        order = torch.argsort(fh, stable=True)
        sorted_h = fh[order]
        fv = fb.view(-1, block)
        idx_all, ok = [], True
        for x in sbs:
            ch = _hash(x, block)
            lo = torch.searchsorted(sorted_h, ch, side="left")
            hi = torch.searchsorted(sorted_h, ch, side="right")
            if bool((lo == hi).any()):
                ok = False
                break
            idx = order[lo.clamp(max=order.numel() - 1)]
            # equal blocks in the full tensor: prefer continuing the previous
            # block's place (a few vectorized passes)
            amb = (hi - lo) > 1
            for _ in range(4):
                if not bool(amb.any()):
                    break
                nxt = torch.cat([idx[:1], idx[:-1] + 1]).clamp(max=fh.numel() - 1)
                good = amb & (fh[nxt] == ch)
                idx = torch.where(good, nxt, idx)
            if not torch.equal(fv[idx], x.view(-1, block)):
                ok = False
                break
            idx_all.append(idx)
        covered = torch.zeros(n // block, dtype=torch.bool, device=fb.device)
        if ok:
            covered[torch.cat(idx_all)] = True
        if not ok or not bool(covered.all()):
            # many equal blocks (e.g. scales repeating one value): a block
            # may have taken another's place; place whole runs instead
            idx_all = _longest_runs(
                fv, [x.view(-1, block) for x in sbs], fh, order, sorted_h
            )
            if idx_all is None:
                continue
            covered.zero_()
            covered[torch.cat(idx_all)] = True
            if not bool(covered.all()):
                continue
        cat_idx = torch.cat(idx_all)
        shard_of = torch.cat(
            [
                torch.full((i.numel(),), s, dtype=torch.int64, device=fb.device)
                for s, i in enumerate(idx_all)
            ]
        )
        local = torch.cat([torch.arange(i.numel(), device=fb.device) for i in idx_all])
        # each full block from its first shard block
        first = torch.full(
            (n // block,), cat_idx.numel(), dtype=torch.int64, device=fb.device
        )
        first.scatter_reduce_(
            0, cat_idx, torch.arange(cat_idx.numel(), device=fb.device), "amin"
        )
        keep = torch.zeros(cat_idx.numel(), dtype=torch.bool, device=fb.device)
        keep[first] = True
        rows = list(
            zip(shard_of.tolist(), local.tolist(), cat_idx.tolist(), keep.tolist())
        )
        to_full = _runs([(s, a, f) for s, a, f, k in rows if k])
        back = _runs([(s, a, f) for s, a, f, _ in rows])
        if len(back) > max_runs:
            return None
        # cut the back runs at every boundary of each other in full space, so
        # runs with one source either match exactly or do not overlap
        cuts = sorted({f for _, _, f, _ in back} | {f + m for _, _, f, m in back})
        grouped: dict[tuple[int, int], list[tuple[int, int]]] = {}
        import bisect

        for s, a, f, m in back:
            i = bisect.bisect_left(cuts, f)
            while cuts[i] < f + m:
                e = cuts[i + 1]
                grouped.setdefault((cuts[i], e - cuts[i]), []).append(
                    (s, a + cuts[i] - f)
                )
                i += 1
        return Runs(
            [(s, a * block, f * block, m * block) for s, a, f, m in to_full],
            [
                (f * block, m * block, tuple((s, a * block) for s, a in d))
                for (f, m), d in sorted(grouped.items())
            ],
        )
    return None
