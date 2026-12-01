# SPDX-License-Identifier: MIT
"""The MiniMax-M3.1 draft's atomic sharded Markov block
(`dspark._markov_step_atomic`, `_markov_last_atomic`) against the whole-vocab
`dspark_markov_argmax` position by position, the TP4 exchange emulated on one
GPU: the same ids, with ties across ranks and the packed buffers left at their
reset value."""

import threading

import pytest
import torch

triton = pytest.importorskip("triton")
import triton.language as tl

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

W, VS, R, T = 4, 50016, 256, 7


pack_max_id = pytest.importorskip("atom.models.minimax_m3.packed_argmax").pack_max_id
ranks_best = pytest.importorskip("atom.models.minimax_m3.packed_argmax").ranks_best
unpack_id = pytest.importorskip("atom.models.minimax_m3.packed_argmax").unpack_id


@triton.jit
def _pack_kernel(val_ptr, idx_ptr, out_ptr):
    i = tl.program_id(0)
    tl.store(out_ptr + i, pack_max_id(tl.load(val_ptr + i), tl.load(idx_ptr + i)))


def _tables(dev):
    w1 = (torch.randn(W * VS, R, device=dev) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(W * VS, R, device=dev) * 0.05).to(torch.bfloat16)
    return w1, w2


def _whole_vocab_ids(base, anchors, w1, w2):
    from atom.model_ops.dspark_markov_argmax import dspark_markov_argmax

    ref = torch.empty(base.shape[0], T + 1, dtype=torch.int32, device=base.device)
    ref[:, 0] = anchors
    for k in range(T):
        dspark_markov_argmax(base[:, k], ref[:, k], w1, w2, ref[:, k + 1])
    return ref[:, 1:]


def _atomic_ids(base, anchors, w1, w2, packed):
    """One block, each rank's launches run in turn; ``packed`` is
    ``[W, T, max_bs]`` and is the buffers' state across blocks."""
    import triton

    from atom.model_ops.dspark_markov_stage1 import (
        BLOCK_K,
        BLOCK_V,
        markov_launch_geometry,
    )
    from atom.models.minimax_m3.dspark import (
        _markov_last_atomic,
        _markov_step_atomic,
    )

    bs = base.shape[0]
    out = torch.empty(bs, T, dtype=torch.int32, device=base.device)
    geometry = markov_launch_geometry(bs, VS)
    gathered = None
    for k in range(T):
        words = []
        for r in range(W):
            shard = base[:, k, r * VS : (r + 1) * VS]
            mine = packed[r, k, :bs]
            _markov_step_atomic[(geometry.v_tiles, geometry.row_tiles)](
                shard, anchors, mine if gathered is None else gathered,
                packed[r, max(k - 1, 0), :bs], out[:, max(k - 1, 0)], w1, w2, mine,
                bs, VS, R, shard.stride(0), anchors.stride(0), out.stride(0),
                w1.stride(0), w2.stride(0), r * VS, FIRST=k == 0, W=W,
                BLOCK_ROW=geometry.block_row, BLOCK_V=BLOCK_V, BLOCK_K=BLOCK_K,
                num_warps=geometry.num_warps, num_stages=2,
            )  # fmt: skip
            words.append(mine.clone())
        gathered = torch.cat(words)
    block_row = min(1024, triton.next_power_of_2(bs))
    for r in range(W):
        _markov_last_atomic[(triton.cdiv(bs, block_row),)](
            gathered, packed[r, T - 1, :bs], out[:, T - 1], bs, out.stride(0),
            W=W, BLOCK_ROW=block_row, num_warps=1,
        )  # fmt: skip
    return out


@pytest.mark.parametrize("bs", [1, 3, 16, 64])
def test_atomic_matches_whole_vocab_over_two_blocks(bs):
    from atom.models.minimax_m3.packed_argmax import EMPTY

    torch.manual_seed(bs)
    dev = torch.device("cuda")
    w1, w2 = _tables(dev)
    packed = torch.full((W, T, 64), EMPTY, dtype=torch.int64, device=dev)
    # Two blocks in a row on the same buffers: the second reads whatever the
    # first left behind.
    for _ in range(2):
        base = (torch.randn(bs, T, W * VS, device=dev) * 2).to(torch.bfloat16)
        anchors = torch.randint(0, W * VS, (bs,), device=dev, dtype=torch.int32)
        out = _atomic_ids(base, anchors, w1, w2, packed)
        torch.testing.assert_close(
            out, _whole_vocab_ids(base, anchors, w1, w2), atol=0, rtol=0
        )
        assert bool((packed == EMPTY).all())


def test_ties_across_ranks_pick_the_lowest_id():
    from atom.models.minimax_m3.packed_argmax import EMPTY

    dev = torch.device("cuda")
    bs = 5
    w1, w2 = _tables(dev)
    w2.zero_()  # no bias: the base logits alone decide
    base = torch.zeros(bs, T, W * VS, device=dev, dtype=torch.bfloat16)
    # The same maximum in every rank's shard (and twice in one tile of rank 2).
    for r in range(W):
        base[:, :, r * VS + 7 + r] = 3.0
    base[:, :, 2 * VS + 8] = 3.0
    anchors = torch.zeros(bs, device=dev, dtype=torch.int32)
    packed = torch.full((W, T, 64), EMPTY, dtype=torch.int64, device=dev)
    out = _atomic_ids(base, anchors, w1, w2, packed)
    assert bool((out == 7).all())
    torch.testing.assert_close(
        out, _whole_vocab_ids(base, anchors, w1, w2), atol=0, rtol=0
    )


def test_pack_max_id_signed_zero_is_one_value():
    dev = torch.device("cuda")
    vals = torch.tensor([-0.0, 0.0, -0.0, 0.0], device=dev)
    idx = torch.tensor([5, 5, 7, 7], device=dev, dtype=torch.int32)
    out = torch.empty(4, dtype=torch.int64, device=dev)
    _pack_kernel[(4,)](vals, idx, out)
    assert out[0] == out[1] and out[2] == out[3]
    assert out[0] > out[3]  # equal values: the lower id packs larger


def test_signed_zero_ties_pick_the_lowest_id():
    """-0.0 and +0.0 are equal: the lowest id wins across ranks, whichever sign."""
    from atom.models.minimax_m3.packed_argmax import EMPTY

    dev = torch.device("cuda")
    bs = 4
    w1, w2 = _tables(dev)
    w2.zero_()
    # The row maximum is an exact zero; rank 0 holds -0.0 at id 5, rank 1 +0.0
    # at its id 100000 (and the other way round for the last two rows).
    base = torch.full((bs, T, W * VS), -1.0, device=dev, dtype=torch.bfloat16)
    neg_zero = -torch.zeros((), device=dev, dtype=torch.bfloat16)
    base[:2, :, 5] = neg_zero
    base[:2, :, VS + 50] = 0.0
    base[2:, :, 5] = 0.0
    base[2:, :, VS + 50] = neg_zero
    anchors = torch.zeros(bs, device=dev, dtype=torch.int32)
    packed = torch.full((W, T, 64), EMPTY, dtype=torch.int64, device=dev)
    out = _atomic_ids(base, anchors, w1, w2, packed)
    assert bool((out == 5).all())
    torch.testing.assert_close(
        out, _whole_vocab_ids(base, anchors, w1, w2), atol=0, rtol=0
    )


def test_sharded_head_dispatch_layout(monkeypatch):
    """`_head_and_sample_sharded` end to end on a one-rank group whose
    all_gather is a copy: the [bs, 2] float32 view of the packed words
    and the int64 view back must round-trip to the whole-vocab ids."""
    from types import SimpleNamespace

    from atom.models.minimax_m3 import dspark as mod
    from atom.models.minimax_m3.packed_argmax import EMPTY

    dev = torch.device("cuda")
    bs, vs = 7, 4096
    w1 = (torch.randn(vs, R, device=dev) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(vs, R, device=dev) * 0.05).to(torch.bfloat16)
    base = (torch.randn(bs, T, vs, device=dev) * 2).to(torch.bfloat16)
    anchors = torch.randint(0, vs, (bs,), device=dev, dtype=torch.int32)

    group = SimpleNamespace(
        world_size=1, all_gather=lambda x, dim, use_custom: x.clone()
    )
    monkeypatch.setattr(mod, "get_tp_group", lambda: group)
    monkeypatch.setattr(mod.tgemm, "mm", lambda x, w: x)
    model = object.__new__(mod.MiniMaxM3DSpark)
    model.emit_confidence = False
    model._mk_packed = torch.full((T, 64), EMPTY, dtype=torch.int64, device=dev)
    model.lm_head = SimpleNamespace(weight=base.view(bs * T, vs), vocab_start_idx=0)
    model.markov_head = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=w1), markov_w2=SimpleNamespace(weight=w2)
    )
    out, confidence = model._head_and_sample_sharded(base.view(bs * T, vs), anchors, T)
    assert confidence is None
    torch.testing.assert_close(
        out, _whole_vocab_ids(base, anchors, w1, w2), atol=0, rtol=0
    )
    assert bool((model._mk_packed == EMPTY).all())


def test_sharded_head_fallback_above_the_gate(monkeypatch):
    """Force the >gate path (`_MARKOV_ATOMIC_MAX_ROWS = 0`): `_head_and_sample_sharded`
    takes the two-stage `dspark_markov_argmax_tp` fallback instead of the atomic fold,
    and its ids must still match the whole-vocab op."""
    from types import SimpleNamespace

    from atom.models.minimax_m3 import dspark as mod
    from atom.models.minimax_m3.packed_argmax import EMPTY

    dev = torch.device("cuda")
    bs, vs = 7, 4096
    w1 = (torch.randn(vs, R, device=dev) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(vs, R, device=dev) * 0.05).to(torch.bfloat16)
    base = (torch.randn(bs, T, vs, device=dev) * 2).to(torch.bfloat16)
    anchors = torch.randint(0, vs, (bs,), device=dev, dtype=torch.int32)

    group = SimpleNamespace(
        world_size=1, all_gather=lambda x, dim, use_custom: x.clone()
    )
    monkeypatch.setattr(mod, "get_tp_group", lambda: group)
    monkeypatch.setattr(mod.tgemm, "mm", lambda x, w: x)
    monkeypatch.setattr(mod, "_MARKOV_ATOMIC_MAX_ROWS", 0)  # force the fallback path
    assert not mod._markov_atomic_fits(bs)
    model = object.__new__(mod.MiniMaxM3DSpark)
    model.emit_confidence = False
    model._mk_packed = torch.full((T, 64), EMPTY, dtype=torch.int64, device=dev)
    model.lm_head = SimpleNamespace(weight=base.view(bs * T, vs), vocab_start_idx=0)
    model.markov_head = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=w1), markov_w2=SimpleNamespace(weight=w2)
    )
    out, confidence = model._head_and_sample_sharded(base.view(bs * T, vs), anchors, T)
    assert confidence is None
    torch.testing.assert_close(
        out, _whole_vocab_ids(base, anchors, w1, w2), atol=0, rtol=0
    )


def test_markov_bs_gate_dispatch():
    """The bs gate: the single-launch atomic fold runs at M <= the gate, and the
    two-stage sharded-TP argmax (`dspark_markov_argmax_tp`) takes over above it."""
    from atom.models.minimax_m3.dspark import (
        _MARKOV_ATOMIC_MAX_ROWS,
        _markov_atomic_fits,
    )

    assert _MARKOV_ATOMIC_MAX_ROWS == 512
    assert _markov_atomic_fits(1)
    assert _markov_atomic_fits(128)
    assert _markov_atomic_fits(_MARKOV_ATOMIC_MAX_ROWS)
    assert not _markov_atomic_fits(_MARKOV_ATOMIC_MAX_ROWS + 1)
    assert not _markov_atomic_fits(2048)


class _ThreadGroup:
    """``world_size`` ranks as threads on one GPU; ``all_gather(dim=0)`` is a
    barrier + ``cat``, so the real ``_markov_atomic`` all-gather and the
    ``ranks_best`` per-rank stride run as the production paths do, without a
    process group -- the idiom of ``tests/test_dspark_markov_sample_tp.py``. One
    rank holds the lock at a time (releasing only while it waits in the
    collective), so kernel launches never interleave across ranks."""

    def __init__(self, world_size):
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size)
        self._parts = [None] * world_size
        self._local = threading.local()
        self._lock = threading.Lock()

    @property
    def rank_in_group(self):
        return self._local.rank

    def run(self, fn):
        errors = []

        def body(rank):
            self._local.rank = rank
            self._lock.acquire()
            try:
                fn(rank)
            except BaseException as e:  # noqa: BLE001 -- re-raised below
                errors.append(e)
                self._barrier.abort()
            finally:
                self._lock.release()

        threads = [
            threading.Thread(target=body, args=(r,)) for r in range(self.world_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]

    def all_gather(self, t, use_custom=False, dim=0):
        assert dim == 0
        torch.cuda.synchronize()
        self._parts[self.rank_in_group] = t.clone()
        self._wait()
        out = torch.cat(self._parts, dim=0)
        self._wait()
        return out

    def _wait(self):
        self._lock.release()
        try:
            self._barrier.wait()
        finally:
            self._lock.acquire()


def test_atomic_two_ranks_distinct_blocks_match_whole_vocab(monkeypatch):
    """world_size=2 sharded atomic fold through the REAL ``_head_and_sample_sharded``
    + all-gather path, with DISTINCT per-rank winner blocks.

    The single-GPU emulation above (`_atomic_ids`) and the one-rank dispatch tests
    run at ``world_size=1``: there ``ranks_best``'s ``for j in range(1, W)`` loop is
    empty, so the per-rank stride ``1 * num_rows + row`` is never read. At ``W=2`` each
    row's cross-rank winner is read at that stride. Winners alternate ranks with
    distinct ids and the losing rank holds a lower value at a different id, so a wrong
    per-rank stride reads the wrong rank's packed word and yields a different argmax --
    this case fails on a stride bug (valar-cop, #3721)."""
    from types import SimpleNamespace

    from atom.models.minimax_m3 import dspark as mod
    from atom.models.minimax_m3.packed_argmax import EMPTY

    dev = torch.device("cuda")
    world, bs, vs, Tn = 2, 6, 4096, T
    torch.manual_seed(20260)
    w1 = (torch.randn(world * vs, R, device=dev) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(world * vs, R, device=dev) * 0.05).to(torch.bfloat16)
    # A low floor with two spikes per (row, position): the global max (30) and a
    # lower runner-up (10) in the OTHER rank, so the spike dominates the Markov
    # bias (|W1[prev] @ W2^T| ~ 1e-1) and the winner is a known, unique id.
    base = torch.full((bs, Tn, world * vs), -30.0, device=dev, dtype=torch.bfloat16)
    win_ids = torch.empty(bs, Tn, dtype=torch.int64)
    for row in range(bs):
        win_rank = 1 if row % 2 == 0 else 0  # winners span BOTH ranks
        lose_rank = 1 - win_rank
        for k in range(Tn):
            win = win_rank * vs + (100 + row * 3 + k * 7)
            lose = lose_rank * vs + (200 + row * 5 + k * 11)
            base[row, k, win] = 30.0
            base[row, k, lose] = 10.0
            win_ids[row, k] = win
    anchors = torch.randint(0, world * vs, (bs,), device=dev, dtype=torch.int32)

    ref = _whole_vocab_ids(base, anchors, w1, w2)
    # the spikes dominate the bias, so the whole-vocab op IS the constructed winners,
    # and those winners genuinely come from both rank blocks (distinct-block property).
    assert torch.equal(ref.cpu().to(torch.int64), win_ids)
    rc = ref.cpu().to(torch.int64)
    assert bool((rc >= vs).any()) and bool((rc < vs).any())

    group = _ThreadGroup(world)
    monkeypatch.setattr(mod, "get_tp_group", lambda: group)
    monkeypatch.setattr(mod.tgemm, "mm", lambda x, w: x)
    outs = [torch.empty(bs, Tn, dtype=torch.int32, device=dev) for _ in range(world)]
    packs = [
        torch.full((Tn, 64), EMPTY, dtype=torch.int64, device=dev) for _ in range(world)
    ]

    def rank_fn(r):
        model = object.__new__(mod.MiniMaxM3DSpark)
        model.emit_confidence = False
        model._mk_packed = packs[r]
        shard = base[:, :, r * vs : (r + 1) * vs].reshape(bs * Tn, vs).contiguous()
        model.lm_head = SimpleNamespace(weight=shard, vocab_start_idx=r * vs)
        model.markov_head = SimpleNamespace(
            markov_w1=SimpleNamespace(weight=w1),
            markov_w2=SimpleNamespace(weight=w2),
        )
        out, conf = model._head_and_sample_sharded(shard, anchors, Tn)
        assert conf is None
        outs[r].copy_(out)

    group.run(rank_fn)
    torch.cuda.synchronize()
    for r in range(world):
        torch.testing.assert_close(outs[r], ref, atol=0, rtol=0)
        assert bool((packs[r] == EMPTY).all())  # buffers reset for the next block


@triton.jit
def _ranks_best_id_probe(
    gathered_ptr, out_ptr, num_rows, W: tl.constexpr, BLOCK: tl.constexpr
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < num_rows
    tl.store(
        out_ptr + rows,
        unpack_id(ranks_best(gathered_ptr, rows, mask, num_rows, W, 1)),
        mask=mask,
    )  # fmt: skip


def test_ranks_best_distinguishes_rank_major_from_row_major_layout():
    """``ranks_best`` folds the gathered words as ``[W, num_rows]`` -- rank-major, the
    all-gather of each rank's whole ``[bs, 2]`` block over ``dim=0`` -- reading rank ``j``
    at ``j * num_rows + row``. If that per-rank stride were wrong (the words laid out
    row-major ``[num_rows, W]``, ranks interleaved), it would read the wrong rank's word.
    With distinct per-row, per-rank winners the two layouts give DIFFERENT ids, and only
    the rank-major fold matches the true cross-rank argmax -- the sensitivity the
    world_size=2 case above relies on (valar-cop, #3721)."""
    dev = torch.device("cuda")
    W_, bs = 2, 8
    vals = torch.empty(W_, bs, device=dev)
    ids = torch.empty(W_, bs, dtype=torch.int32, device=dev)
    truth = torch.empty(bs, dtype=torch.int64)
    for row in range(bs):
        v0, id0 = 1.0 + row, 10 + row
        v1 = (1.5 + row) if row % 2 == 0 else (0.5 + row)  # rank 1 wins even rows
        id1 = 1000 + row
        vals[0, row], ids[0, row] = v0, id0
        vals[1, row], ids[1, row] = v1, id1
        truth[row] = id1 if v1 > v0 else id0
    packed = torch.empty(W_ * bs, dtype=torch.int64, device=dev)
    _pack_kernel[(W_ * bs,)](vals.reshape(-1), ids.reshape(-1).to(torch.int32), packed)
    pk = packed.view(W_, bs)
    rank_major = pk.reshape(-1).contiguous()  # [W, bs]: correct per-rank stride
    row_major = pk.t().reshape(-1).contiguous()  # [bs, W]: a wrong per-rank stride
    out_ok = torch.empty(bs, dtype=torch.int32, device=dev)
    out_bad = torch.empty(bs, dtype=torch.int32, device=dev)
    blk = triton.next_power_of_2(bs)
    _ranks_best_id_probe[(1,)](rank_major, out_ok, bs, W=W_, BLOCK=blk)
    _ranks_best_id_probe[(1,)](row_major, out_bad, bs, W=W_, BLOCK=blk)
    torch.cuda.synchronize()
    assert torch.equal(
        out_ok.cpu().to(torch.int64), truth
    )  # correct stride -> true argmax
    assert not torch.equal(out_ok, out_bad)  # a wrong per-rank stride would fail
