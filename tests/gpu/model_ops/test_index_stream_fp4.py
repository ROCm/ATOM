# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""index_stream's FP4 launches on the GPU, prefill_topk_fp4's and decode_topk_fp4's: their
ids against an exact top-K of the logits in fp64. Prefill: requests from one row to
thousands and from one key to 60,000 in one launch. Decode: a few rows each, up to
250,000 keys, and texts in which a key comes up to 100,000 times. Pages and keys no row
may see hold values that would win."""

from itertools import accumulate

import pytest
import torch

from atom.model_ops import stream_gemm
from atom.model_ops.index_stream import decode_topk_fp4 as decode
from atom.model_ops.index_stream import prefill_topk_fp4 as fp4

pytestmark = pytest.mark.arch("gfx950")

TOPK = 2048
LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Keys before a request's rows, and its rows: prompts shorter than K and just longer,
# a single row, blocks of rows that end within a request.
REQUESTS = ((0, 1), (0, 2300), (3500, 200), (20000, 9), (1000, 1), (60000, 700))
HUGE = 147  # the scale 2^20 of what no row may see


def values_of(codes, scales):
    """`[.., 128]` fp64 of 4-bit codes and `[.., 4]` E8M0 scales."""
    levels = torch.tensor(LEVELS, dtype=torch.float64, device=codes.device)
    scale = torch.exp2(scales.double() - 127).masked_fill(scales == 255, torch.nan)
    value = torch.cat((levels, -levels))[codes.long()]
    return value * scale.repeat_interleave(32, dim=-1)


def packed(codes):
    return (codes[..., 0::2] | codes[..., 1::2] << 4).to(torch.uint8)


class Step:
    """Random rows and keys in the layouts of the gfx950 index, and their fp64 values.
    `loops`, by request: (first key, period, keys) of a stretch that repeats itself."""

    def __init__(self, block, requests=REQUESTS, seed=0, loops=()):
        self.block, self.requests = block, requests
        cuda = {"device": "cuda"}
        rng = torch.Generator("cuda").manual_seed(seed)
        ints = lambda low, high, *shape: torch.randint(
            low, high, shape, generator=rng, dtype=torch.uint8, **cuda
        )
        rows = sum(count for _, count in requests)
        contexts = [before + count for before, count in requests]
        codes, scales = ints(0, 16, rows, 32, 128), ints(124, 128, rows, 32, 4)
        self.query = values_of(codes, scales)
        self.q = packed(codes)
        self.q_scale = scales.view(rows, 32, 2, 2).permute(0, 3, 1, 2).contiguous()
        weights = torch.randn(rows, 32, generator=rng, **cuda)
        self.weights = weights.to(torch.bfloat16)
        blocks = [-(-context // block) for context in contexts]
        groups, width = block // 64, max(blocks) + 3
        order = torch.randperm(sum(blocks) + 4, generator=rng, **cuda).int()
        self.kv_cache = ints(0, 256, len(order) * groups, 4, 64, 16)
        self.kv_scale = torch.full((len(order) * groups, 2, 32, 4), HUGE, **cuda)
        self.kv_scale = self.kv_scale.to(torch.uint8)
        # Behind a request's last block its table names blocks of others.
        self.tables = order[ints(0, 255, len(requests), width).long() % len(order)]
        self.keys, first = [], 0
        for r, (table, context, count) in enumerate(zip(self.tables, contexts, blocks)):
            table[:count] = order[first : first + count]
            first += count
            codes = ints(0, 16, count * block, 128)
            scales = ints(124, 128, count * block, 4)
            if r < len(loops):
                start, period, many = loops[r]
                again = start + torch.arange(many, **cuda) % period
                codes[start : start + many] = codes[again]
                scales[start : start + many] = scales[again]
            scales[context:] = HUGE
            at = table[:count, None].long() * groups + torch.arange(groups, **cuda)
            lanes = packed(codes).view(-1, 64, 4, 16).transpose(1, 2)
            self.kv_cache[at.flatten()] = lanes
            planes = scales.view(-1, 2, 32, 2, 2).permute(0, 4, 2, 3, 1)
            self.kv_scale[at.flatten()] = planes.reshape(-1, 2, 32, 4)
            self.keys.append(values_of(codes, scales)[:context])
        ends = [torch.arange(b + 1, b + n + 1, **cuda) for b, n in requests]
        self.row_ends = torch.cat(ends).int()
        self.rows = tuple(count for _, count in requests)
        starts = torch.tensor([0, *self.rows], **cuda)
        self.starts = starts.cumsum(0).int()
        self.contexts = tuple(contexts)
        self.lost = []  # keys of the first request that have no logit

    def ids(self, **extra):
        rows = sum(self.rows)
        elements = fp4.workspace_elements(rows, len(self.rows))
        ids = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
        workspace = torch.full((elements,), torch.nan, device="cuda")
        call = (self.q, self.q_scale, self.kv_cache, self.kv_scale, self.weights)
        call += (self.tables, self.starts, self.row_ends, ids, workspace)
        said = {"block_rows": self.block, "request_rows": self.rows}
        said["request_keys"] = self.contexts
        assert fp4.topk_refusal(*call, **said) is None
        return ids, int(fp4.topk_prefill_fp4(*call, **said, **extra))

    def check(self, ids, tolerance=2e-6):
        """Every row has as many ids as it can, each once, and no key that it leaves
        out is better than one of them by more than `tolerance` of its largest logit."""
        first = 0
        for keys, count in zip(self.keys, self.rows):
            for lo in range(first, first + count, 256):
                span = slice(lo, min(lo + 256, first + count))
                logits = self.logits(span, keys)
                self.check_rows(ids[span].long(), logits, span, tolerance)
            first += count

    def logits(self, span, keys):
        rows = len(self.query[span])
        logits = torch.zeros(rows, len(keys), dtype=torch.float64, device="cuda")
        for head in range(32):
            dots = (self.query[span, head] @ keys.T).clamp_(min=0)
            logits += dots * self.weights[span, head, None].double()
        return logits

    def check_rows(self, ids, logits, span, tolerance):
        ends = self.row_ends[span, None].long()
        want = ends.clamp(max=TOPK)
        place = torch.arange(TOPK, device="cuda")
        assert torch.equal(ids >= 0, place < want)
        assert (ids < ends).all() and (ids[place >= want] == -1).all()
        ordered = ids.sort(dim=1).values
        assert (ordered[:, 1:] > ordered[:, :-1])[ordered[:, 1:] >= 0].all()
        unseen = torch.arange(logits.shape[1], device="cuda") >= ends
        if span.start < self.rows[0] and self.lost:  # no logit is worse than none
            logits[:, self.lost] = logits.amin(dim=1, keepdim=True)
        logits = logits.masked_fill(unseen, -torch.inf)
        largest = logits.masked_fill(unseen, 0).abs().amax(dim=1)
        named = ids.clamp(min=0)  # 0 where a row has no more: it has all its keys
        worst = logits.gather(1, named).masked_fill(ids < 0, torch.inf).amin(dim=1)
        missed = logits.scatter(1, named, -torch.inf).amax(dim=1) - worst
        assert (missed <= tolerance * largest).all(), float((missed / largest).max())


def test_the_check_finds_a_better_key_that_is_missing():
    """Where equal keys lie at the cut, the worst id is as good as the K-th best even if
    one of them has the place of a better key."""
    step = Step(128, ((5000, 1),))
    logits = torch.zeros(1, 5001, dtype=torch.float64, device="cuda")
    logits[0, 0] = 1
    ids = torch.arange(TOPK, device="cuda")[None]
    step.check_rows(ids, logits, slice(0, 1), 2e-6)
    with pytest.raises(AssertionError):
        step.check_rows(ids + 1, logits, slice(0, 1), 2e-6)


@pytest.mark.parametrize("block", [64, 128])
def test_the_best_keys_of_every_row(block):
    step = Step(block)
    ids, twice = step.ids()
    step.check(ids)
    assert twice <= len(ids) // 100


# One key 20,000 times beside 20,400 others, nothing but one key, a loop of 7 keys, and
# one of 1,344: as far as 32 keys of the sample reach.
REPEATS = ((40000, 400), (30000, 100), (60000, 300), (100000, 200))
LOOPS = ((9000, 1, 20000), (0, 1, 30100), (5000, 7, 50000), (0, 1344, 100000))


@pytest.mark.parametrize("block", [64, 128])
def test_equal_keys_are_scored_once(block):
    """However many of them lie at a row's K-th best: its list has all that it needs."""
    step = Step(block, REPEATS, seed=3, loops=LOOPS)
    step.weights[::4] = 0  # all logits of such a row are equal, whatever the keys
    ids, twice = step.ids()
    step.check(ids)
    assert twice == 0


def test_rows_whose_list_runs_over_are_scored_again():
    """The same rows without a share of the keys at their thresholds: `CROWD` is out of
    reach. A list is that of two rows."""
    step = Step(128, REPEATS[:2], seed=3, loops=LOOPS)
    step.weights[::4] = 0
    ids, twice = step.ids(CROWD=1 << 20)
    step.check(ids)
    assert twice >= 300  # every second pair of the first request, all of the other


def test_a_scale_that_is_none_harms_its_row_or_key_only():
    step = Step(128, ((30000, 64), (9000, 33)), seed=2)
    bad = (5, 70)
    for row in bad:
        step.q_scale[row, 1, 7, 0] = 255
    group = int(step.tables[0, 11]) * 2
    step.kv_scale[group, 0, 3, 1] = 255  # dims 0-31 of the group's key 35
    lost = 11 * 128 + 35
    ids, _ = step.ids()
    assert not (ids[:64][torch.arange(64) != 5] == lost).any()
    for row in bad:
        end = int(step.row_ends[row])
        assert ((ids[row] >= 0) & (ids[row] < end)).all()
        assert len(ids[row].unique()) == TOPK
        step.weights[row], step.query[row] = 0, 0
    step.lost = [lost]
    step.keys[0][lost] = 0
    step.check(ids)


def test_the_first_step_loads_nothing(monkeypatch):
    """`install` leaves no kernel to be built or loaded in traffic."""
    loaded, load = [], stream_gemm._load
    monkeypatch.setattr(
        stream_gemm, "_load", lambda *a: loaded.append(a[1]) or load(*a)
    )
    fp4._function.cache_clear()
    fp4.install(torch.device("cuda", 0))
    assert len(loaded) == len(fp4._KERNELS)
    Step(128, ((9000, 20),)).ids()
    assert len(loaded) == len(fp4._KERNELS)


GROUP = 7
# Decode steps' contexts: at most K keys, just more, so few that a row lists them all,
# the first that are sampled, usual ones and one that takes most of the scan.
CONTEXTS = (GROUP, 2048, 2053, 5100, 5140, 16000, 60000, 250000)
HELD = 14336  # entries of a row that the last launch can choose from
# Keys that a request's first row has to see for a sample of 40, one in 128. With fewer
# there is no threshold: a row lists all of its keys.
SAMPLED = 40 * 128


class DecodeStep(Step):
    """Requests of ``group`` rows each, and what a recorded step holds for them."""

    def __init__(self, contexts, block=128, group=GROUP, seed=0):
        super().__init__(block, tuple((n - group, group) for n in contexts), seed)
        self.group = group
        rows, cuda = sum(self.rows), {"device": "cuda", "dtype": torch.int32}
        self.out = torch.full((rows, TOPK), -7, **cuda)
        self.first = torch.tensor([0, *contexts], **cuda).cumsum(0).int()
        self.slots = torch.randperm(sum(contexts), **cuda)
        request = torch.arange(len(contexts), **cuda).repeat_interleave(group)
        place = torch.arange(rows + 1, **cuda) * TOPK
        self.chosen = torch.full((rows * TOPK,), -7, **cuda)
        self.maps = (self.slots, self.first, request, place, self.chosen)
        elements = decode.workspace_elements(rows)
        self.workspace = torch.full((elements,), torch.nan, device="cuda")

    def run(self, **extra):
        call = (self.q, self.q_scale, self.kv_cache, self.kv_scale, self.weights)
        call += (self.tables, self.row_ends, self.out, self.workspace)
        said = {"group": self.group, "block_rows": self.block, "slots": self.maps}
        assert decode.topk_refusal(*call, **said) is None
        return decode.topk_decode_fp4(*call, **said, **extra)

    def at(self, request, places):
        """The groups and the lanes of the keys at `places` of the request's text."""
        block = self.tables[request, places // self.block].long()
        return block * (self.block // 64) + places % self.block // 64, places % 64

    def scales(self, request, places):
        """The four scale bytes of these keys, each to be read and written in place."""
        group, lane = self.at(request, places)
        for d in range(4):
            plane = self.kv_scale[:, d % 2, :, d // 2 * 2 : d // 2 * 2 + 2]
            yield plane, (group, lane % 32, lane // 32)

    def write_head(self, request, places):
        """The keys at `places` become the first head of the step's first row."""
        group, lane = self.at(request, places)
        self.kv_cache[group, :, lane] = self.q[0, 0].view(4, 16)
        for d, (plane, place) in enumerate(self.scales(request, places)):
            plane[place] = self.q_scale[0, d % 2, 0, d // 2]
        self.keys[request][places] = self.query[0, 0]

    def write(self, request, places, keys, changed=0):
        """The keys at `places` of the request's text become copies of its `keys`, each
        with random values in `changed` places of its own."""
        (group, lane), (group0, lane0) = self.at(request, places), self.at(
            request, keys
        )
        self.kv_cache[group, :, lane] = self.kv_cache[group0, :, lane0]
        for _ in range(changed):
            chunk, byte = torch.randint(0, 64, (2, len(places)), device="cuda")
            value = torch.randint_like(chunk, 0, 256).to(torch.uint8)
            self.kv_cache[group, chunk % 4, lane, byte % 16] = value
        scales = []
        for (plane, to), (_, source) in zip(
            self.scales(request, places), self.scales(request, keys)
        ):
            plane[to] = plane[source]
            scales.append(plane[to])
        pairs = self.kv_cache[group, :, lane].flatten(1)
        codes = torch.stack((pairs & 15, pairs >> 4), dim=-1).flatten(1)
        self.keys[request][places] = values_of(codes, torch.stack(scales, dim=1))

    def ranked(self, row, rank, among):
        """Which of the first `among` keys has the row's `rank`-th largest logit."""
        keys = self.keys[row // self.group][:among]
        logits = self.logits(slice(row, row + 1), keys)
        return int(logits[0].argsort(descending=True)[rank])

    def left(self, name):
        """The integers that the last run left in a part of the workspace."""
        sizes = decode._workspace(len(self.out))
        at = dict(zip(sizes, accumulate(sizes.values(), initial=0)))
        return self.workspace.view(torch.int32)[at[name] :][: sizes[name]]

    def listed(self):
        """How many keys each row listed in the last run: the launches' own counts."""
        requests = self.left("shares")[: 4 * len(self.rows)].view(-1, 4).tolist()
        counts = self.left("counts").view(-1, 8)
        runs = [counts[first : first + runs].sum(0) for first, runs, *_ in requests]
        return [int(run[row]) for run in runs for row in range(self.group)]

    def turns(self):
        """How often the last run, one with `TURNS=1`, parted the bin of each row's K-th
        best: once more, over all that the row lists, while the bin has more than 512.
        """
        turns = self.left("sample").view(len(self.out), -1)[:, 0]
        return turns[self.row_ends > TOPK].tolist()  # the others' keys are all chosen

    def check(self, ids=None, tolerance=2e-6):
        ids = self.out if ids is None else ids
        super().check(ids, tolerance)
        first = self.first[:-1].repeat_interleave(self.group)[:, None]
        slots = self.slots[(first + ids.clamp(min=0)).long()]
        assert torch.equal(self.chosen.view_as(ids), slots.where(ids >= 0, 0))


@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("group", [1, 2, 5, 7, 8])
def test_a_decode_steps_best_keys_and_their_slots(group, block):
    contexts = [max(context, group) for context in CONTEXTS]
    step = DecodeStep(contexts, block, group)
    step.run()
    step.check()


def test_as_many_requests_as_a_step_has_rows_for():
    contexts = [9000 + 517 * request for request in range(decode.MAX_ROWS // GROUP)]
    step = DecodeStep(contexts)
    step.run()
    step.check()


def test_a_recorded_step_follows_its_requests():
    """A graph recorded with one step's requests serves another's: their lengths,
    their pages and which of them has no key at all are read at every replay."""
    old = DecodeStep((40000, 2100, 700, 90000))
    new = DecodeStep((3000, 150000, 16000, 8), seed=1)
    pages = max(len(old.kv_cache), len(new.kv_cache))
    width = max(old.tables.shape[1], new.tables.shape[1])
    held = DecodeStep((40000, 2100, 700, 90000))
    held.kv_cache = torch.empty(
        pages, *old.kv_cache.shape[1:], dtype=torch.uint8
    ).cuda()
    held.kv_scale = torch.empty(
        pages, *old.kv_scale.shape[1:], dtype=torch.uint8
    ).cuda()
    held.tables = torch.zeros(4, width, dtype=torch.int32, device="cuda")
    room = max(len(old.slots), len(new.slots))
    held.slots = torch.empty(room, dtype=torch.int32, device="cuda")
    held.maps = (held.slots, *held.maps[1:])
    names = ["q", "q_scale", "kv_cache", "kv_scale", "weights"]
    names += ["row_ends", "slots", "first"]

    def load(step):
        for name in names:
            values = getattr(step, name)
            getattr(held, name)[: len(values)] = values
        held.tables[:, : step.tables.shape[1]] = step.tables
        held.out.fill_(-7)
        held.keys, held.query = step.keys, step.query

    load(old)
    held.run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        held.run()
    for step in (new, old):
        load(step)
        graph.replay()
        held.check()
    padding = slice(GROUP, 2 * GROUP)  # a request that has no key
    held.row_ends[padding] = 0
    held.out.fill_(-7)
    graph.replay()
    assert (held.out[padding] == -1).all()
    held.row_ends[padding], held.out[padding, 0] = 1, 0  # what `Step.check` can take
    Step.check(held, held.out)


@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("group", [1, GROUP])
def test_rows_too_short_for_a_sample_are_chosen_from_at_once(group, block):
    """Lengths about those that change how a row is served, K keys and one more and the
    first that is sampled, for a request's first row and for its last. A row without a
    threshold had one bin for all of its keys, which took 2 to 6 turns, 17 at most."""
    edges = (TOPK, TOPK + 1, 3000, SAMPLED - 1, SAMPLED)
    contexts = {max(edge + more, group) for edge in edges for more in (0, group - 1)}
    step = DecodeStep(sorted(contexts), block, group, seed=7)
    step.run(TURNS=1)
    step.check()
    # One where the K-th best is in the least key's bin, as all entries of no key are.
    assert max(step.turns()) <= 1


@pytest.mark.parametrize("length", [TOPK, SAMPLED + GROUP - 1])
def test_a_recorded_request_grows_past_a_length_that_changes_its_rows(length):
    """A key a step: from no row with more than K keys to some and to all, and from no
    sample to one."""
    step = DecodeStep((length + GROUP, 30000), seed=8)
    ends = step.row_ends[:GROUP].clone()
    step.run(TURNS=1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step.run(TURNS=1)
    for fewer in range(2 * GROUP, -1, -1):
        step.row_ends[:GROUP] = ends - fewer
        step.out.fill_(-7)
        graph.replay()
        step.check()
        assert max(step.turns()) <= 1


def test_requests_in_the_same_blocks_of_keys():
    """A prompt's blocks serve every request that starts with it. The shorter ones end
    inside a block of the longest, whose further keys they may not see."""
    step = DecodeStep((3000, 4700, 16000), seed=9)
    for request, context in enumerate(step.contexts[:2]):
        blocks = -(-context // step.block)
        step.tables[request, :blocks] = step.tables[2, :blocks]
        step.keys[request] = step.keys[2][:context]
    step.run()
    step.check()


short = pytest.mark.parametrize(
    "contexts", [(3000, 4700), (SAMPLED - 1, TOPK + GROUP)], ids=str
)


@short
def test_short_rows_whose_sums_are_all_equal(contexts):
    step = DecodeStep(contexts, seed=10)
    step.weights[:] = 0
    step.run(TURNS=1)
    step.check()
    assert set(step.turns()) == {1}


@short
@pytest.mark.parametrize("infinite", [False, True], ids=["far", "infinite"])
def test_a_short_row_with_one_key_far_from_all_others(contexts, infinite):
    """It is the best key of every second row and the worst of the rest. The others all
    share a bin then, which is parted turn by turn: the right ids, if not at once."""
    step = DecodeStep(contexts, seed=10)
    best = torch.arange(len(step.out), device="cuda") % GROUP % 2 == 0
    signs = torch.where(best, 1.0, -1.0)[:, None]
    if infinite:
        # All heads are the same, and so is the key; the weights add up to 1. The scan's
        # sum is then infinite where a product is. With others it may be no number.
        for part, one in (
            (step.q, step.q[:1, :1]),
            (step.q_scale, step.q_scale[:1, :, :1]),
            (step.query, step.query[:1, :1]),
        ):
            part[:] = one.clone()
        step.weights[:] = signs / 32
    else:
        step.weights[:] = (step.weights.abs() + 0.1) * signs
    far = []
    for request, context in enumerate(contexts):
        far.append(step.ranked(request * GROUP, 0, among=context - GROUP))
        key = torch.tensor(far[-1:], device="cuda")
        if infinite:
            step.write_head(request, key)
        for plane, place in step.scales(request, key):
            plane[place] = 254 if infinite else plane[place] + 40
        # The check takes it for 8 times what it was: as good or as bad a key, by which
        # the errors of the others can still be measured.
        step.keys[request][key] *= 8
    step.run(TURNS=1)
    step.check()
    sums = step.left("lists")[::2].view(torch.float32)
    assert bool((sums == torch.inf).any()) == infinite
    held = [(ids == far[row // GROUP]).any() for row, ids in enumerate(step.out)]
    assert torch.equal(torch.stack(held), best)
    assert 1 <= min(step.turns()) and max(step.turns()) <= 40


@pytest.mark.parametrize("lost", [1, 2])
def test_a_short_row_with_as_many_sums_as_ids_or_one_fewer(lost):
    """K + 1 keys. One has no sum: the K others are listed. Two have none: the row's
    keys are scored again, and one of the two fills up."""
    step = DecodeStep((TOPK + 1,), group=1, seed=11)
    step.lost = [700, 1900][:lost]
    keys = torch.tensor(step.lost, device="cuda")
    for plane, place in step.scales(0, keys):
        plane[place] = 255
    step.keys[0][keys] = 0
    step.run()
    step.check()
    assert step.listed() == [TOPK + 1 - lost]
    assert int(torch.isin(step.out, keys).sum()) == lost - 1


@pytest.mark.parametrize("count", [6400, 20000, 100000])
@pytest.mark.parametrize("period, changed", [(1, 0), (2, 0), (7, 0), (64, 0), (1, 1)])
@pytest.mark.parametrize("block", [64, 128])
def test_a_text_that_repeats_itself_fills_no_list(block, period, changed, count):
    """One of a row's best keys comes again and again, alone, in a loop or nearly the
    same. A threshold that takes all of them or none leaves too many or too few. The
    second of the two rows has no logit above 0."""
    torch.manual_seed(5)
    step = DecodeStep((16000 + count, 120000 + count), block, seed=3)
    step.weights[2 * GROUP - 1] = -step.weights[2 * GROUP - 1].abs()
    text = torch.arange(count, device="cuda")
    for request, row in enumerate((2, 2 * GROUP - 1)):
        start = step.contexts[request] - count
        first = step.ranked(row, 1500, among=start - period)
        step.write(request, start + text, first + text % period, changed)
    step.run()
    step.check()
    assert all(TOPK <= listed <= HELD for listed in step.listed())


def test_decode_rows_without_weights_fill_no_list():
    """All their logits are equal, and a share of the keys is enough."""
    step = DecodeStep((40000, 9000), seed=1)
    step.weights[::4] = 0
    step.run()
    step.check()
    assert all(TOPK <= listed <= HELD for listed in step.listed())


@pytest.mark.parametrize("context, period", [(130000, 143), (300000, 91)])
def test_no_loop_hides_from_the_sample(context, period):
    """Periods that fall in with a sample taken at places that follow a rule: most of
    the loop's keys are never seen, and the lists of some rows hold too few or too many.
    """
    step = DecodeStep((context,), 64, seed=6)
    text = torch.arange(30000, context, device="cuda")
    step.write(0, text, 7 + text % period)
    step.run()
    step.check()
    assert all(TOPK <= listed <= HELD for listed in step.listed())


def sampled_keys(count):
    """The keys that `sampled_key` of sampled_key.h takes of the first `count`, up to
    262,144: one in 128."""
    sample = torch.arange(count // 128, device="cuda")
    x = sample * 0x9E3779B1 % 2**32
    x = (x ^ x >> 15) * 0x2C1B3C6D % 2**32
    return sample * 128 + ((x ^ x >> 12) >> 25)


def test_decode_rows_that_their_sample_misleads_are_scored_again():
    """Every key that is sampled is the same poor one, every other the same good one."""
    keys = 40000
    step = DecodeStep((keys + GROUP - 1,), seed=4)
    good, poor = (step.ranked(3, rank, among=keys) for rank in (100, 30000))
    text = torch.arange(keys + GROUP - 1, device="cuda")
    wanted = torch.full_like(text, good)
    wanted[sampled_keys(keys)] = poor
    step.write(0, text, wanted)
    step.run()
    step.check()
    assert step.listed()[3] > HELD


def test_worse_keys_fill_no_decode_rows_list():
    """Every key that is sampled is the same good one, which only every 40th of the
    others is; the rest are a little worse. A small share of the lanes takes what is as
    good as the sample: too few keys, and worse ones must not make up for that."""
    keys = 40000
    step = DecodeStep((keys + GROUP - 1,), seed=4)
    logits = step.logits(slice(3, 4), step.keys[0][:keys])[0]
    order = logits.argsort(descending=True)[4000:6000]
    behind = -logits[order].diff() / logits[order[:-1]].abs()
    place = ((behind > 5e-5) & (behind < 4e-4)).nonzero()[0, 0]
    good, worse = order[place], order[place + 1]
    text = torch.arange(keys + GROUP - 1, device="cuda")
    wanted = torch.where(text % 40 == 0, good, worse)
    wanted[sampled_keys(keys)] = good
    step.write(0, text, wanted)
    step.run()
    step.check()
    assert step.listed()[3] < TOPK


@pytest.mark.parametrize("context", [30000, 3000])
def test_a_scale_that_is_none_harms_its_decode_row_or_key_only(context):
    step = DecodeStep((context, 9000), seed=2)
    step.q_scale[3, 1, 7, 0] = 255
    group = int(step.tables[0, 11]) * 2
    step.kv_scale[group, 0, 3, 1] = 255  # dims 0-31 of the group's key 35
    lost = 11 * 128 + 35
    ids = step.run()
    assert not (ids[:GROUP][torch.arange(GROUP) != 3] == lost).any()
    assert ((ids[3] >= 0) & (ids[3] < int(step.row_ends[3]))).all()
    assert len(ids[3].unique()) == TOPK
    step.weights[3], step.query[3] = 0, 0
    step.lost = [lost]
    step.keys[0][lost] = 0
    step.check()
