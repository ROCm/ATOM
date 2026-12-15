# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""I3 (DESIGN_v3 4.9) for the V4.1 mono indexer: for any token bound, every
mailbox cell a stage polls is one its producer writes this step. The functions
under test are the ones the kernel calls (``mono/dsa_indexer/plan.py``)."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.mono.dsa_indexer import plan as ip

EDGES = [0, 1, 2, ip.CHUNK - 1, ip.CHUNK, ip.CHUNK + 1, ip.TOPK - 1, ip.TOPK,
         ip.TOPK + 1, ip.SEG - 1, ip.SEG, ip.SEG + 1, 2 * ip.SEG - 1, 2 * ip.SEG,
         2 * ip.SEG + 1, 1 << 20, (1 << 21) - 1]  # fmt: skip


def bounds():
    rng = random.Random(0)
    return EDGES + [rng.randrange(0, 1 << 21) for _ in range(300)]


class Lanes(np.ndarray):
    """An int numpy array the plan functions take as a traced operand (``sel``
    selects lane-wise), so one call evaluates them on every cell at once."""

    def __new__(cls, values):
        return np.asarray(values).view(cls)

    def select(self, a, b):
        return np.where(self, a, b)


def written_chunks(bound, chunks_fn=ip.chunks):
    return {ch for ch in range(chunks_fn(bound) + 1) if ip.chunk_written(bound, ch)}


def written_cells(bounds):
    """(rows, chunks): every (token, chunk) the score stage writes, ``written_chunks``
    of each token."""
    rows, chs = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]
    for t, b in enumerate(bounds):
        ch = Lanes(np.arange(ip.chunks(int(b)) + 1))
        hit = np.asarray(ip.chunk_written(int(b), ch), dtype=bool)
        rows.append(np.full(int(hit.sum()), t))
        chs.append(np.asarray(ch)[hit])
    return np.concatenate(rows), np.concatenate(chs)


def cell_keys(rows, chs):
    """(token, chunk) cells as one sorted int64 key each: equal key arrays are
    equal multisets of cells."""
    rows, chs = np.asarray(rows, dtype=np.int64), np.asarray(chs, dtype=np.int64)
    assert (chs >= 0).all() and (chs < 1 << 32).all()
    return np.sort((rows << 32) | chs)


def whole_row_chunks(bound, s):
    """The chunk flags segment s of an unsplit row polls (``stage_ilist``)."""
    return ip.share_chunks(ip.scored(bound), bound, s)


def polled_chunks(bound, seg_chunks=whole_row_chunks):
    return {
        ip.CHUNKS_PER_SEG * s + c
        for s in range(ip.segments(bound))
        for c in range(seg_chunks(bound, s))
    }


@pytest.mark.parametrize("k", [ip.TOPK, ip.TOPK_BLOCKS])
def test_every_polled_cell_is_written(k):
    for bound in bounds():
        assert polled_chunks(bound) == written_chunks(bound), bound
        for level in range(1, ip.levels(bound, k) + 1):
            below = ip.lists(bound, level - 1, k)
            for j in range(ip.lists(bound, level, k)):
                # list j reads its children end to end: entry i is child
                # fan j + i // k, slot i % k; each child must hold every slot
                # read from it as a valid, written entry
                n = ip.list_inputs(bound, level, j, k)
                for c in range(ip.fan(k)):
                    read = min(k, max(n - c * k, 0))
                    child = j * ip.fan(k) + c
                    if read:
                        assert child < below, (bound, level, j, c)
                        assert read <= ip.list_valid(bound, level - 1, child, k)


@pytest.mark.parametrize("k", [ip.TOPK, ip.TOPK_BLOCKS])
def test_every_list_but_a_levels_last_is_full(k):
    for bound in bounds():
        for level in range(ip.levels(bound, k) + 1):
            n = ip.lists(bound, level, k)
            for j in range(n - 1):
                assert ip.list_valid(bound, level, j, k) == k, (bound, level, j)


@pytest.mark.parametrize("k", [ip.TOPK, ip.TOPK_BLOCKS])
def test_the_final_list_holds_the_selection(k):
    depth_max = ip.levels(max(bounds()), k)
    for bound in bounds():
        top = ip.final_level(bound, depth_max, k)
        assert ip.lists(bound, top, k) <= 1, bound
        assert ip.list_valid(bound, top, 0, k) == ip.selected(bound, k), bound


def test_positive_control_floor_chunks_leave_logits_unpolled():
    """A segment that polls floor(len / CHUNK) chunks misses a partial chunk: the
    property must report it (so the tests above can fail)."""

    def floor_seg_chunks(bound, s):
        return ip.seg_len(bound, s) // ip.CHUNK

    missed = [
        b for b in bounds() if polled_chunks(b, floor_seg_chunks) != written_chunks(b)
    ]
    assert missed and ip.CHUNK + 1 in missed


def test_int32_guard():
    with pytest.raises(AssertionError):
        ip.i32(1 << 31)


def test_positive_control_assuming_full_children_reads_invalid_entries():
    """A merge that takes every child as full (count x k inputs) reads past a
    partial last child's valid entries: the check above must catch it."""
    k = ip.TOPK
    caught = []
    for bound in bounds():
        for level in range(1, ip.levels(bound, k) + 1):
            below = ip.lists(bound, level - 1, k)
            for j in range(ip.lists(bound, level, k)):
                count = min(below - j * ip.fan(k), ip.fan(k))
                last = j * ip.fan(k) + count - 1
                if count * k > (count - 1) * k + ip.list_valid(
                    bound, level - 1, last, k
                ):
                    caught.append(bound)
    assert caught


def test_block_segments_poll_written_chunks_only():
    for bound in bounds():
        blocks = ip.blocks(bound)
        polled = set()
        for j in range(ip.segments(blocks)):
            first, count = ip.block_chunks(bound, j)
            polled |= set(range(first, first + count))
        assert polled == written_chunks(bound), bound


def test_flat_tasks_cover_every_token_index_once():
    rng = random.Random(1)
    for _ in range(300):
        counts = [rng.choice([0, 1, 2, rng.randrange(0, 70)]) for _ in range(6)]
        seen = [ip.flat_task(counts, task) for task in range(ip.flat_total(counts))]
        expected = [(t, j) for t, n in enumerate(counts) for j in range(n)]
        assert seen == expected, counts


CTAS = 256
# random steps a case: fewer at the widest bound (a step there is thousands of
# chunks a row, every one checked; the structure is the narrower cases')
STEPS = {8192: 25}


def ragged_step(rng, chunks_max):
    """(bounds, owners): up to 8 requests of 1..6 adjacent tokens each, a few
    pad tokens (owner 0, bound 0) after them."""
    owners = []
    for request in range(1, rng.randrange(1, 9) + 1):
        owners += [request * 1000] * rng.randrange(1, 7)
    owners += [0] * rng.randrange(0, 3)
    bounds = [0 if o == 0 else rng.randrange(0, chunks_max * ip.CHUNK) for o in owners]
    return bounds, owners


def scored_cells(bounds, owners, width_log2_max, score_tasks=None):
    """Every (token, chunk) the score stage writes, a task's chunks for each of
    its tokens as the kernel runs them (``index_score.stage_iscore``)."""
    plan = score_tasks or ip.score_tasks
    counts, spans, width_log2 = plan(bounds, owners, CTAS, width_log2_max)
    assert width_log2 <= width_log2_max
    width = 1 << width_log2
    lead, i = ip.flat_task(counts, Lanes(np.arange(ip.flat_total(counts))))
    lead, ch0 = np.asarray(lead), np.asarray(i) << width_log2
    task, row = spread(np.asarray(spans)[lead], lead)
    owners, inside = np.asarray(owners), row < len(owners)
    assert (owners[row[inside]] == owners[lead[task[inside]]]).all()
    assert inside.all()
    m = np.arange(1 << width_log2_max)
    starts = Lanes(ch0[task][:, None])
    writes = ip.task_writes(Lanes(np.asarray(bounds)[row][:, None]), starts, width, m)
    hit = np.asarray(writes, dtype=bool)
    cells = np.asarray(starts) + m
    return np.broadcast_to(row[:, None], hit.shape)[hit], cells[hit]


@pytest.mark.parametrize("width_log2_max", [0, 2, 3])
@pytest.mark.parametrize("chunks_max", [5, 8, 64, 2048, 8192])
def test_score_tasks_write_every_chunk_once(chunks_max, width_log2_max):
    rng = random.Random(chunks_max)
    for _ in range(STEPS.get(chunks_max, 100)):
        bounds, owners = ragged_step(rng, chunks_max)
        expected = cell_keys(*written_cells(bounds))
        cells = cell_keys(*scored_cells(bounds, owners, width_log2_max))
        assert np.array_equal(cells, expected), (bounds, owners)


def test_score_tasks_share_and_widen_only_with_a_task_for_every_cta():
    owners = [1] * 6 + [2] * 3 + [3]
    # 3 runs x 256 chunks: shared; 2 chunks a task keeps 384 >= 256, 4 would not
    counts, spans, width_log2 = ip.score_tasks([CTAS * ip.CHUNK] * 10, owners, CTAS, 2)
    assert spans[0] == 6 and spans[6] == 3 and spans[9] == 1
    assert width_log2 == 1 and ip.flat_total(counts) == 3 * CTAS // 2
    # just past a take-all selection, 5 chunks a token: 50 tasks, nothing shared
    # or widened
    counts, spans, width_log2 = ip.score_tasks([ip.TOPK + 1] * 10, owners, CTAS, 2)
    assert set(spans) == {1} and width_log2 == 0
    assert ip.flat_total(counts) == 50
    # 1M columns: the widest group the build allows
    _, _, width_log2 = ip.score_tasks([1 << 20] * 10, owners, CTAS, 2)
    assert width_log2 == 2


def test_a_selection_of_every_column_is_not_scored():
    # bound <= TOPK: the top-k takes every column in column order, no score read
    for bound in (0, 1, ip.TOPK - 1, ip.TOPK):
        assert ip.score_chunks(bound) == 0 and not written_chunks(bound)
        assert not polled_chunks(bound)
        assert ip.block_chunks(bound, 0)[1] == 0
    assert ip.score_chunks(ip.TOPK + 1) == ip.chunks(ip.TOPK + 1)
    assert polled_chunks(ip.TOPK + 1) == written_chunks(ip.TOPK + 1) != set()


def test_positive_control_fixed_runs_mix_requests():
    def fixed_six(bounds, owners, ctas, width_log2_max):
        own = list(range(len(bounds)))
        counts, _, width_log2 = ip.score_tasks(bounds, own, ctas, width_log2_max)
        return counts, [6] * len(bounds), width_log2

    owners = [1] * 3 + [2] * 6
    with pytest.raises(AssertionError):
        scored_cells([CTAS * ip.CHUNK] * len(owners), owners, 0, fixed_six)


@pytest.mark.parametrize("k", [ip.TOPK, ip.TOPK_BLOCKS])
def test_each_token_runs_exactly_its_tree(k):
    depth_max = ip.levels(max(bounds()), k)
    for bound in bounds():
        top = ip.final_level(bound, depth_max, k)
        for level in range(depth_max + 1):
            expected = max(ip.lists(bound, level, k), 1) if level <= top else 0
            assert ip.list_count(bound, level, k) == expected, (bound, level)


def irdy_publishes(bound, depth, k):
    """The levels at which a token's selection publishes IRDY
    (``index_score``: a list it runs that ``is_final``)."""
    return [
        level
        for level in range(depth + 1)
        if ip.list_count(bound, level, k) > 0 and ip.is_final(bound, level, k)
    ]


@pytest.mark.parametrize("k", [ip.TOPK, ip.TOPK_BLOCKS])
@pytest.mark.parametrize("bound_max", [ip.CHUNK, ip.SEG, 4 * ip.SEG, 1 << 20])
def test_irdy_is_published_once_at_the_final_level(k, bound_max):
    depth = ip.levels(bound_max, k)
    for bound in [b for b in bounds() if b <= bound_max] + [bound_max]:
        assert irdy_publishes(bound, depth, k) == [
            ip.final_level(bound, depth, k)
        ], bound


def test_a_bound_past_the_build_never_publishes_irdy():
    """Positive control: the consumer polls IRDY for every token, so a bound
    beyond ``index_bound_max`` (whose depth the build fixed) would hang it."""
    k, bound_max = ip.TOPK, ip.SEG
    depth = ip.levels(bound_max, k)
    assert irdy_publishes(64 * ip.SEG * ip.fan(k), depth, k) == []


def walked_cells(bounds, owners, tasks):
    """Every (token, chunk) the FP4 score stage writes, a task's chunks for
    each of its tokens as the kernel runs them (``index_score_fp4``)."""
    lead, span, ch0, ch1 = np.asarray(tasks, dtype=np.int64).reshape(-1, 4).T
    assert ((1 <= span) & (span <= ip.NARROW_WALK_ROWS) & (ch0 < ch1)).all(), tasks
    task, row = spread(span, lead)
    owners, inside = np.asarray(owners), row < len(owners)
    assert (owners[row[inside]] == owners[lead[task[inside]]]).all()
    assert inside.all()
    pair, ch = spread(ch1[task] - ch0[task], ch0[task])
    row = row[pair]
    written = ip.chunk_written(Lanes(np.asarray(bounds)[row]), Lanes(ch))
    hit = np.asarray(written, dtype=bool)
    return row[hit], ch[hit]


def spread(lengths, starts):
    """(owner, value): entry e of ``lengths`` / ``starts`` expanded to the values
    ``starts[e] + [0, lengths[e])``, each tagged with its e."""
    owner = np.repeat(np.arange(lengths.size), lengths)
    offset = np.arange(owner.size) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    return owner, starts[owner] + offset


def walk_tasks(bounds, owners):
    """``fill_walk_plan``'s tasks: its rows before the first span-0 one, every
    row past them zero."""
    plan = np.full((CTAS, 4), -9, dtype=np.int32)
    ip.fill_walk_plan(
        np.asarray(bounds, dtype=np.int32),
        ip.walk_pieces(np.asarray(owners, dtype=np.int32), ip.NARROW_WALK_ROWS),
        plan,
    )
    live = int(np.argmin(plan[:, 1] > 0)) if (plan[:, 1] == 0).any() else CTAS
    assert (plan[live:] == 0).all(), plan
    return [tuple(row) for row in plan[:live].tolist()]


@pytest.mark.parametrize("chunks_max", [5, 8, 64, 2048, 8192])
def test_walk_tasks_write_every_chunk_once(chunks_max):
    rng = random.Random(chunks_max)
    steps = [ragged_step(rng, chunks_max) for _ in range(STEPS.get(chunks_max, 100))]
    # the most pieces a step has: every row its own request
    rows = 48
    steps.append(([ip.TOPK + 1] * rows, list(range(rows))))
    steps.append(([chunks_max * ip.CHUNK] * rows, list(range(rows))))
    for bounds, owners in steps:
        tasks = walk_tasks(bounds, owners)
        expected = cell_keys(*written_cells(bounds))
        cells = cell_keys(*walked_cells(bounds, owners, tasks))
        assert np.array_equal(cells, expected), (bounds, owners)


def test_walk_tasks_take_the_narrowest_width_that_fits():
    # one request of 6 rows at 1024 chunks: 4 chunks a task fills the grid
    # exactly; the old ceil(total / (ctas - pieces)) gave 5 (205 tasks)
    tasks = walk_tasks([1024 * ip.CHUNK] * 6, [7] * 6)
    assert len(tasks) == CTAS and {ch1 - ch0 for *_, ch0, ch1 in tasks} == {4}
    # runs longer than NARROW_WALK_ROWS split into pieces of at most that
    tasks = walk_tasks([2 * ip.CHUNK * 64] * 9, [1] * 9)
    assert sorted({(lead, span) for lead, span, *_ in tasks}) == [(0, 6), (6, 3)]
    # nothing to score: no task
    assert walk_tasks([ip.TOPK] * 6, [1] * 6) == []


def test_positive_control_a_wider_piece_mixes_owners():
    owners = [1] * 3 + [2] * 3
    tasks = [(0, 6, 0, 8)]
    with pytest.raises(AssertionError):
        walked_cells([8 * ip.CHUNK] * 6, owners, tasks)


@pytest.mark.parametrize("tokens", [1, 2, 5, 6, 12, 24, 48, 64])
def test_reindex_split_covers_each_tokens_chunks_once(tokens):
    per = ip.reindex_split(tokens, CTAS, 4)
    assert tokens * per <= CTAS or per == 1
    ranges = [ip.reindex_chunks(i, per) for i in range(per)]
    covered = [ch for ch0, ch1 in ranges for ch in range(ch0, ch1)]
    assert covered == list(range(ip.REINDEX_CHUNKS))
    assert min(ch1 - ch0 for ch0, ch1 in ranges) >= 4


def device_step(rng, rows, position_max):
    """(owners, positions) of a decode step ``rows`` wide: requests of 1..9
    adjacent rows (a run past NARROW_WALK_ROWS splits) at random positions, then pad
    rows (batch id -1, position 0)."""
    owners, positions, request = [], [], 0
    while len(owners) < rows - rng.randrange(0, 4):
        length = min(rng.randrange(1, 10), rows - len(owners))
        start = rng.randrange(0, position_max)
        owners += [request] * length
        positions += range(start, start + length)
        request += 1
    pad = rows - len(owners)
    return owners + [-1] * pad, positions + [0] * pad


@pytest.mark.parametrize("position_max", [ip.TOPK, 64 * ip.CHUNK, 1 << 20])
def test_device_walk_plan_is_the_host_plan(position_max):
    """``step_meta``'s plan, the one the FP4 score stage reads, is
    ``fill_walk_plan``'s: every row, past the last task included."""
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    from atom.models.deepseek_v41.mono.step_meta import KMETA, write_step_meta

    rng = random.Random(position_max)
    ratios = (1, 2)
    for rows in [1, 6, 7, 24, 47, 48] * 10:
        owners, positions = device_step(rng, rows, position_max)
        step = SimpleNamespace(
            batch_ids=torch.tensor(owners, dtype=torch.int32, device="cuda"),
            positions=torch.tensor(positions, dtype=torch.int64, device="cuda"),
            slots=torch.zeros(rows, dtype=torch.int32, device="cuda"),
            block_tables=torch.zeros(rows, 4, dtype=torch.int32, device="cuda"),
        )
        plans = {
            r: torch.full((CTAS + rows, 4), -9, dtype=torch.int32, device="cuda")
            for r in ratios
        }
        # a token-parallel step's rank plans its own rows (TP 4: rank 1's);
        # another splits its long FULL rows over TP 8 (a random rank's share)
        tok_par = rows % 4 == 0 and rng.random() < 0.5
        lo, n = (rows // 4, rows // 4) if tok_par else (0, rows)
        tp, rank = (1, 0) if tok_par else (8, rng.randrange(8))
        write_step_meta(
            step,
            SimpleNamespace(window_size=128),
            SimpleNamespace(slot_rows=256, ring_slots=134),
            torch.empty(rows, dtype=torch.int32, device="cuda"),
            torch.empty(rows, KMETA, dtype=torch.int32, device="cuda"),
            plans,
            (lo, n),
            tp,
            rank,
        )
        for ratio, plan in plans.items():
            bounds = ((np.asarray(positions) + 1) // ratio)[lo : lo + n]
            mine = np.asarray(owners, dtype=np.int32)[lo : lo + n]
            shares = ip.row_shares(bounds, mine, tp, ratio, rank)
            expected = np.full((CTAS + rows, 4), -9, dtype=np.int32)
            pieces = ip.walk_pieces(mine, walk_rows=ip.NARROW_WALK_ROWS)
            ip.fill_walk_plan(bounds, pieces, expected[:CTAS], shares[:2])
            expected[:CTAS][expected[:CTAS, 1] > 0, 0] += lo
            prefilter = ip.prefilter_step(bounds, CTAS)
            ip.fill_shares(shares, expected, lo, CTAS, prefilter)
            got = plan.cpu().numpy()[: CTAS + lo + n]
            assert got.tolist() == expected[: CTAS + lo + n].tolist(), (
                ratio,
                owners,
                positions,
                tp,
                rank,
            )


def long_requests(rng, rows_each=6, requests=4, bound_max=1 << 20):
    """(bounds, owners): requests of ``rows_each`` rows, their bounds rising
    by one a row, from short to past SPLIT_FROM."""
    bounds, owners = [], []
    for r in range(requests):
        top = rng.randrange(ip.TOPK, bound_max)
        bounds += range(top - rows_each + 1, top + 1)
        owners += [r] * rows_each
    return np.asarray(bounds), np.asarray(owners)


@pytest.mark.parametrize("tp", [4, 8])
def test_row_shares_partition_every_row(tp):
    """A split row's shares, in rank order, tile its columns in column order
    (the kernel's merge relies on it); a whole row's every rank holds whole
    (``plan.row_shares``)."""
    rng = random.Random(tp)
    for _ in range(200):
        bounds, owners = long_requests(rng)
        ranks = [ip.row_shares(bounds, owners, tp, 2, r) for r in range(tp)]
        for t, b in enumerate(bounds):
            splits = {bool(ranks[r][2][t]) for r in range(tp)}
            assert len(splits) == 1
            if splits.pop():
                shares = [(int(ranks[r][0][t]), int(ranks[r][1][t])) for r in range(tp)]
                assert all(first % ip.CHUNK == 0 and n >= 0 for first, n in shares)
                # The non-empty shares, in rank order, each start where the one
                # before ends, from 0 to b.
                end = 0
                for first, n in (s for s in shares if s[1]):
                    assert first == end, (t, b)
                    end += n
                assert end == b, (t, b)
            else:
                assert all(
                    (ranks[r][0][t], ranks[r][1][t]) == (0, b) for r in range(tp)
                )
    # the candidate producer (ratio 1) and a TP without whole quads stay whole
    bounds, owners = np.asarray([1 << 19] * 6), np.asarray([0] * 6)
    assert not ip.row_shares(bounds, owners, 8, 1, 3)[2].any()
    assert not ip.row_shares(bounds, owners, 2, 2, 1)[2].any()


@pytest.mark.parametrize("tp", [4, 8])
def test_split_walk_tasks_write_each_share_once(tp):
    """A rank's walk plan scores exactly its shares' written chunks."""
    rng = random.Random(10 + tp)
    for _ in range(20):
        bounds, owners = long_requests(rng)
        rows = bounds.tolist()
        t, ch = written_cells(rows)
        for rank in range(tp):
            first, cols, _ = ip.row_shares(bounds, owners, tp, 2, rank)
            plan = np.full((CTAS, 4), -9, dtype=np.int32)
            pieces = ip.walk_pieces(owners, walk_rows=ip.NARROW_WALK_ROWS)
            ip.fill_walk_plan(bounds, pieces, plan, (first, cols))
            live = int(np.argmin(plan[:, 1] > 0)) if (plan[:, 1] == 0).any() else CTAS
            tasks = [tuple(row) for row in plan[:live].tolist()]
            mine = (first[t] <= ch * ip.CHUNK) & (ch * ip.CHUNK < first[t] + cols[t])
            expected = cell_keys(t[mine], ch[mine])
            cells = cell_keys(*walked_cells(rows, owners.tolist(), tasks))
            assert np.array_equal(cells, expected)


def stable_top(scores, cols, k):
    """The top-k columns of ``scores`` at ``cols`` as the select takes them
    (ties to the lower column), in column order, with their values."""
    scores, cols = np.asarray(scores), np.asarray(cols)
    order = np.lexsort((cols, -scores))[:k]
    order = order[np.argsort(cols[order], kind="stable")]
    return list(zip(cols[order].tolist(), scores[order].tolist()))


def test_merged_shares_select_the_unsplit_top_k():
    """Each rank's top-k of its share, ranked together in rank order, is the
    top-k of every column -- the same ids in the same order, ties included
    (``index_score.stage_imerge``)."""
    rng = np.random.default_rng(3)
    for tp in (4, 8):
        for _ in range(12):
            bound = int(rng.integers(ip.SPLIT_FROM + 1, 1 << 19))
            if not ip.row_shares([bound], [0], tp, 2, 0)[2][0]:
                continue  # a split would add a level (``plan.split_gains``)
            # few distinct values: ties everywhere
            scores = rng.integers(0, 40, bound).astype(np.float32)
            whole = stable_top(scores, list(range(bound)), ip.TOPK)
            answers = []
            for rank in range(tp):
                first, n, _ = ip.row_shares([bound], [0], tp, 2, rank)
                lo, hi = int(first[0]), int(first[0] + n[0])
                answers += stable_top(scores[lo:hi], list(range(lo, hi)), ip.TOPK)
            cols = [c for c, _ in answers]
            merged = stable_top([v for _, v in answers], cols, ip.TOPK)
            assert merged == whole


EDGE_BLOCKS = (ip.TOPK_BLOCKS - 1) * ip.BLOCK_ROWS


@pytest.mark.parametrize(
    "bound", [*bounds(), *range(EDGE_BLOCKS - 9, EDGE_BLOCKS + 3 * ip.BLOCK_ROWS)]
)
def test_candidate_bound_is_the_candidate_blocks_rows(bound):
    """A candidate producer's row ranks its candidate blocks' rows: every
    column up to TOPK_BLOCKS blocks, else TOPK_BLOCKS - 1 whole blocks and the
    newest one's visible rows; it selects within its candidates from
    TOPK_BLOCKS blocks on, the same answer from its bound or its candidates'
    columns."""
    blocks = ip.blocks(bound)
    newest = bound - (blocks - 1) * ip.BLOCK_ROWS
    want = bound if blocks <= ip.TOPK_BLOCKS else EDGE_BLOCKS + newest
    cols = ip.candidate_bound(bound)
    assert cols == want
    assert ip.selects_within_candidates(bound) == (blocks >= ip.TOPK_BLOCKS)
    assert ip.selects_within_candidates(cols) == ip.selects_within_candidates(bound)


def test_candidate_rows_select_the_whole_top_k():
    """The top-TOPK of a row's columns is the top-TOPK of its top-TOPK_BLOCKS
    blocks' rows (block maxima, the newest pinned; ties to the lower block
    and the lower column), lifted back -- the same ids, ties included
    (``index_score._candidate_column``)."""
    rng = np.random.default_rng(4)
    for bound in (EDGE_BLOCKS + 1, ip.TOPK_BLOCKS * ip.BLOCK_ROWS + 3, 40000, 70001):
        # few distinct values: ties everywhere
        scores = rng.integers(0, 40, bound).astype(np.float32)
        whole = stable_top(scores, list(range(bound)), ip.TOPK)
        blocks = ip.blocks(bound)
        maxima = [
            scores[b * ip.BLOCK_ROWS : (b + 1) * ip.BLOCK_ROWS].max()
            for b in range(blocks)
        ]
        maxima[-1] = np.inf
        kept = [b for b, _ in stable_top(maxima, list(range(blocks)), ip.TOPK_BLOCKS)]
        rows = [
            c
            for b in kept
            for c in range(b * ip.BLOCK_ROWS, min((b + 1) * ip.BLOCK_ROWS, bound))
        ]
        assert len(rows) == ip.candidate_bound(bound)
        within = stable_top(scores[rows], list(range(len(rows))), ip.TOPK)
        assert [(rows[i], v) for i, v in within] == whole


def order_keys(scores):
    """The select's order (``select.order_key``) as signed ints: NaN above
    +inf, -NaN below -inf, -0 below +0."""
    bits = np.asarray(scores, dtype=np.float32).view(np.int32).astype(np.int64)
    return np.where(bits < 0, bits ^ 0x7FFFFFFF, bits)


def test_rows_prefilter_past_topk_blocks():
    """A FULL row prefilters once it has more than TOPK blocks; else it ranks
    every column, at most PREFILTER_COLS."""
    for bound in EDGES + [ip.PREFILTER_COLS, ip.PREFILTER_COLS + 1]:
        assert ip.prefilters(bound) == (ip.blocks(bound) > ip.TOPK), bound
        assert ip.ranks_whole(bound) == (not ip.prefilters(bound)), bound
        if ip.ranks_whole(bound):
            assert bound <= ip.PREFILTER_COLS, bound


@pytest.mark.parametrize(
    "longest, rows, want",
    [
        (2048, 48, True),
        (ip.PREFILTER_COLS, 1, True),
        (ip.PREFILTER_COLS + 1, 1, False),
        (ip.SEG, 24, False),
        (ip.SEG + 1, 6, True),
        (ip.SEG * ip.BLOCK_ROWS, 6, True),
        (ip.SEG * ip.BLOCK_ROWS + 1, 6, False),
        (131072, 12, False),
        (131072, 24, True),
        (ip.PREFILTER_LONG, 1, False),
        (ip.PREFILTER_LONG + 1, 1, True),
        (200000, 12, True),
    ],
)
def test_prefilter_step_by_the_longest_row(longest, rows, want):
    """A step prefilters by its longest row and its width: at most one
    REINDEX_SEG list, the whole-row tree past one list while the blocks' tree
    is one, the whole-row tree's level 0 past a CTA round, or past
    PREFILTER_LONG; else every row takes the whole-row tree."""
    bounds = np.full(rows, ip.TOPK + 1)
    bounds[rows // 2] = longest
    assert ip.prefilter_step(bounds, CTAS) == want


@pytest.mark.parametrize("bound", [ip.PREFILTER_COLS + 1, ip.PREFILTER_COLS + 8,
                                   9001, 70003, 131073, 131085])  # fmt: skip
def test_prefiltered_rows_select_the_whole_top_k(bound):
    """A row of more than TOPK blocks: the top-TOPK of its TOPK best blocks'
    rows (block maxima under the select's own order, nothing pinned; ties to
    the lower block), in block order with the newest block's rows past the
    bound the lowest key, is the top-TOPK of every column -- the same ids,
    ties, NaN, the infinities and -0 / +0 included
    (``index_score._select_within_blocks``; a prefiltering row,
    ``plan.prefilters``, has that many blocks)."""
    rng = np.random.default_rng(bound)
    vals = np.array([np.nan, -np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0, -1.0, 3.0],
                    dtype=np.float32)  # fmt: skip
    for _ in range(4):
        # few distinct values, the non-finite among them: ties everywhere
        scores = vals[rng.integers(0, len(vals), bound)]
        keys = order_keys(scores)
        whole = stable_top(keys, list(range(bound)), ip.TOPK)
        blocks = ip.blocks(bound)
        assert blocks > ip.TOPK and ip.prefilters(bound)
        maxima = [
            keys[b * ip.BLOCK_ROWS : (b + 1) * ip.BLOCK_ROWS].max()
            for b in range(blocks)
        ]
        kept = [b for b, _ in stable_top(maxima, list(range(blocks)), ip.TOPK)]
        lowest = order_keys([np.float32(-np.nan)])[0]
        rows, ranked = [], []
        for b in kept:
            for c in range(b * ip.BLOCK_ROWS, (b + 1) * ip.BLOCK_ROWS):
                rows.append(c)
                ranked.append(keys[c] if c < bound else lowest)
        assert len(rows) == ip.PREFILTER_COLS
        within = stable_top(ranked, list(range(len(rows))), ip.TOPK)
        assert [(rows[i], v) for i, v in within] == whole
