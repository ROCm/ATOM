# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_INDEX_SCORE_TOPK_PREFILL on an FP4 index without a GPU: which launches a
step's rows go in, what they are handed, who scores where they do not serve, and
that the ids stay those of the bands. The kernels are a torch reference that checks
every call (`index_topk_fp4_reference`), AITER's scorer and top-k numpy ones that
read the layout through `indexer.layout`'s byte addresses."""

import sys
from itertools import accumulate, pairwise
from types import SimpleNamespace

import index_topk_fp4_reference as reference
import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs

TOPK, WEIGHT_SCALE = 64, 0.015625
OPUS = "aiter.ops.opus.pa_mqa_logits_mxfp4"
SWITCH = "ATOM_INDEX_SCORE_TOPK_PREFILL"


@pytest.fixture(scope="module")
def mods():
    """The modules under test, imported against the suite's AITER stand-ins."""
    with atom_under_stubs() as load:
        yield SimpleNamespace(
            aiter_mla=load("atom.model_ops.attentions.aiter_mla"),
            chunk=load("atom.model_ops.sparse_indexer_chunk"),
            kernels=load("atom.model_ops.index_stream.prefill_topk_fp4"),
            layout=load("atom.model_ops.indexer.layout"),
            opus=load(OPUS),
            rows=load("atom.model_ops.indexer.rows"),
            score=load("atom.model_ops.indexer.score"),
            stream=load("atom.model_ops.index_stream"),
            workspace=load("atom.model_ops.indexer.workspace"),
        )


# ---- AITER's side: a config that keeps its bounds, the logits, a decode top-k
def aiter_config(calls, device, **bounds):
    calls.append(("config", bounds["max_rows"]))
    entry = bounds["page_size"] * bounds["pages_per_block"]
    return SimpleNamespace(
        block_table_width=-(-bounds["max_seq_len"] // entry), **bounds
    )


def aiter_logits(
    layout,
    calls,
    q,
    q_scale,
    kv_cache,
    kv_scale,
    weights,
    block_tables,
    query_start_loc,
    row_ends,
    *,
    cfg,
    schedule,
    weight_scale,
    out,
    out_offsets,
):
    assert schedule is None and out_offsets is None
    calls.append(("aiter", len(q)))
    levels = np.array([*reference.LEVELS, *(-v for v in reference.LEVELS)])
    plane, plane_scale = kv_cache.numpy().reshape(-1), kv_scale.numpy().reshape(-1)
    chunks, columns = np.arange(4), np.arange(64)

    def vectors(packed, scale):
        codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(len(packed), 128)
        return levels[codes] * np.repeat(np.exp2(scale - 127.0), 32, axis=1)

    entry = cfg.page_size * cfg.pages_per_block
    for request, (lo, hi) in enumerate(pairwise(query_start_loc.tolist())):
        for row in range(lo, hi):
            j = np.arange(int(row_ends[row]))
            at = block_tables[request].numpy()[j // entry] * np.int64(entry) + j % entry
            packed = plane[layout.fp4_cache_byte(at[:, None], columns)]
            scale = plane_scale[layout.fp4_scale_byte(at[:, None], chunks)]
            query = vectors(
                q[row].numpy(), q_scale[row].numpy()[chunks % 2, :, chunks // 2].T
            )
            dots = np.maximum(vectors(packed, scale) @ query.T, 0)
            logits = dots @ weights[row].double().numpy() * weight_scale
            out[row, : len(j)] = torch.from_numpy(logits)
    return out


def aiter_topk(scores, group, row_ends, out, count, *strides, k, **shape):
    assert group == 1 and len(scores) == len(row_ends) == len(out) == count
    out.fill_(-1)
    for logits, end, ids in zip(scores, row_ends.tolist(), out):
        best = logits[:end].topk(min(k, end)).indices
        ids[: len(best)] = best.int()


def blocks_of(rows, requests):
    """The most blocks of 32 rows that `rows` rows of `requests` requests make."""
    return (rows + 31 * requests) // 32


def elements_of(rows, requests):
    return 1000 * blocks_of(rows, requests)


@pytest.fixture
def server(mods, monkeypatch):
    """A prefill server's metadata builder as far as its FP4 index rows go, and a
    step through it: `step(contexts, counts)` returns the ids of the last `counts[b]`
    rows of requests of `contexts[b]` keys, and everything the kernels were called with.
    """
    calls, asked, score, kernels = [], [], mods.score, mods.kernels
    # `score` and the builder import the package's submodules by name.
    for module in (mods.stream, kernels, mods.opus):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(mods.stream, "prefill_topk_fp4", kernels, raising=False)
    monkeypatch.setattr(mods.aiter_mla, "get_pcp_world_size", lambda: 1)

    def new(*args, **host):
        reference.check_call(elements_of, *args, **host)
        calls.append(("new", len(args[0])))
        return reference.topk_prefill_fp4(*args, **host)

    refusal = {"config": None, "call": None}
    ask = lambda *a, **k: asked.append((a, k)) or refusal["call"]
    monkeypatch.setattr(kernels, "topk_prefill_fp4", new)
    monkeypatch.setattr(kernels, "topk_refusal", ask)
    monkeypatch.setattr(kernels, "config_refusal", lambda *a: refusal["config"])
    # Limits of the test's own, so that it holds for whatever the kernels need.
    monkeypatch.setattr(kernels, "BLOCK_ROWS", 32)
    monkeypatch.setattr(kernels, "MAX_REQUESTS", 64)
    monkeypatch.setattr(kernels, "MIN_ROWS", 1)
    monkeypatch.setattr(kernels, "MIN_WORK", 0)
    monkeypatch.setattr(kernels, "workspace_elements", elements_of)
    config = lambda device, **bounds: aiter_config(calls, device, **bounds)
    monkeypatch.setattr(mods.opus, "mqa_logits_mxfp4_config", config)
    logits = lambda *a, **k: aiter_logits(mods.layout, calls, *a, **k)
    monkeypatch.setattr(mods.opus, "mqa_logits_mxfp4", logits)
    monkeypatch.setattr(score, "top_k_per_row_decode", aiter_topk)
    score._say_refused.cache_clear()

    def build(on=True, *, block=128, elements=1 << 25, **change):
        env = SimpleNamespace(
            ATOM_INDEX_SCORE_TOPK_PREFILL=on,
            ATOM_INDEX_TOPK_BYLEN=False,
            ATOM_INDEX_TOPK_SAMPLED=False,
            ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB=2048,
        )
        for module in (score, mods.aiter_mla, mods.chunk):
            monkeypatch.setattr(module, "envs", env)
        builder = reference.index_builder(
            mods.aiter_mla, topk=TOPK, block_rows=block, **change
        )
        plane = mods.aiter_mla.LogitsWorkspace(elements, "cpu")
        builder.index_prefill_logits_workspace = plane
        return builder

    def step(builder, contexts, counts, *, layers=1, stable=False, **score_args):
        calls.clear(), asked.clear()
        generator = torch.Generator().manual_seed(5)
        block = builder.model_runner.block_size
        kv_cache, kv_scale, tables = reference.key_pages(contexts, block, generator)
        rows = reference.index_rows(mods.aiter_mla, builder, contexts, counts, tables)
        cache = mods.rows.IndexCache(kv_cache, kv_scale, block, mods.layout.MFMA)
        selected = []
        for _ in range(layers):
            q, q_scale, weights = reference.query_rows(sum(counts), generator)
            ids = torch.full((sum(counts), TOPK), -7, dtype=torch.int32)
            score.score_topk(
                (q.unsqueeze(1), q_scale.unsqueeze(1)),
                weights,
                cache,
                rows,
                topk=TOPK,
                weight_scale=WEIGHT_SCALE,
                stable=stable,
                out=ids,
                request_local=False,
                **score_args,
            )
            selected.append(ids)
        return SimpleNamespace(ids=selected, calls=list(calls), rows=rows)

    return SimpleNamespace(
        build=build, step=step, refusal=refusal, asked=asked, calls=calls
    )


def same_ids(mine, todays, contexts, counts):
    """The same ids a row, in any order, and -1 behind them where a row has fewer keys."""
    first = 0
    for context, count in zip(contexts, counts, strict=True):
        for row in range(count):
            keys = min(TOPK, context - count + 1 + row)
            new, old = mine[first + row], todays[first + row]
            assert (new[:keys] >= 0).all() and (new[keys:] == -1).all()
            assert torch.equal(new[:keys].sort().values, old[:keys].sort().values)
        first += count


BORDERS = (63, 64, 65, 127, 128, 129, 192, 256, 257)
CASES = {
    "one cold request": ((300,), (300,)),
    "a prefix before it": ((700,), (90,)),
    "several requests": ((300, 64, 129, 520, 128), (40, 1, 33, 32, 100)),
    "contexts at block borders": (BORDERS, (3,) * len(BORDERS)),
    "rows at launch borders": ((400,) * 5, (31, 32, 33, 64, 65)),
}


@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("case", CASES)
def test_the_ids_are_those_of_the_bands(server, block, case):
    contexts, counts = CASES[case]
    new = server.step(server.build(block=block), contexts, counts, layers=2)
    # One launch a layer, and nothing cut into bands for it.
    assert new.calls == [("new", sum(counts))] * 2
    old = server.step(server.build(False, block=block), contexts, counts, layers=2)
    assert [c[0] for c in old.calls] == ["config", "aiter", "aiter"]
    for mine, todays in zip(new.ids, old.ids, strict=True):
        same_ids(mine, todays, contexts, counts)


@pytest.mark.parametrize("block", [64, 128])
def test_a_small_workspace_takes_the_step_in_several_launches(server, block):
    contexts, counts = (300, 129, 520), (40, 33, 100)
    # Room for three blocks of 32 rows: 32 + 8, then 32 + 1 and 32, then 32 + 32 + 4.
    small = server.build(block=block, elements=elements_of(96, 1))
    new = server.step(small, contexts, counts)
    assert new.calls == [("new", 40), ("new", 65), ("new", 68)]
    requests = [(x.launch.lo, x.launch.hi) for x in new.rows.launches]
    assert requests == [(0, 1), (1, 3), (2, 3)]
    old = server.step(server.build(False, block=block), contexts, counts)
    same_ids(new.ids[0], old.ids[0], contexts, counts)


def test_the_kernels_are_handed_views_not_copies(server):
    """The keys stay where they lie, the ids go where the step wants them and the
    launches work in the plane the logits would have filled."""
    builder = server.build()
    new = server.step(builder, (300, 129), (40, 33))
    ((args, host),) = server.asked
    plane = builder.index_prefill_logits_workspace.packed_logits()
    assert args[8].data_ptr() == new.ids[0].data_ptr()
    assert args[9].data_ptr() == plane.data_ptr() and args[9].shape == plane.shape
    assert args[5].shape[0] == 2 and args[6].tolist() == [0, 40, 73]
    assert host == {
        "block_rows": 128,
        "request_rows": (40, 33),
        "request_keys": (300, 129),
    }


# ---- who scores where the launches do not serve
def test_off_nothing_is_planned_or_asked(server):
    builder = server.build(False)
    assert builder._prefill_topk_fp4 is None
    old = server.step(builder, (300,), (40,))
    assert not old.rows.launches and old.rows.bands == ((0, 40),)
    assert server.asked == []


def test_a_refused_call_goes_to_the_bands_and_says_so_once(server, caplog):
    contexts, counts = (300, 129), (40, 33)
    old = server.step(server.build(False), contexts, counts, layers=3)
    server.refusal["call"] = "a key plane too large"
    builder = server.build()
    with caplog.at_level("WARNING", logger="atom"):
        new = server.step(builder, contexts, counts, layers=3)
        again = server.step(builder, contexts, counts, layers=3)
    # The bands of a step are cut once for all its layers, and only now.
    assert new.calls == again.calls == [("config", 73)] + [("aiter", 73)] * 3
    for mine, todays in zip(new.ids, old.ids, strict=True):
        assert torch.equal(mine, todays)
    assert caplog.text.count(f"{SWITCH}: AITER scores this band: a key plane") == 1


def test_who_needs_the_logits_or_an_order_gets_them(server):
    contexts, counts = (300, 129), (40, 33)
    seen = []
    reads = {"on_band": lambda scores, span: seen.append(scores.shape)}
    for change in ({"stable": True}, reads):
        new = server.step(server.build(), contexts, counts, **change)
        assert new.calls == [("config", 73), ("aiter", 73)] and server.asked == []
    assert seen == [(73, 300)]


@pytest.mark.parametrize(
    "change, why",
    [
        ({"dcp_world_size": 8}, "DCP ranks"),
        ({"tensor_parallel_size": 2}, "TP ranks"),
        ({"index_cache_layout": "preshuffle"}, "layout preshuffle, not mfma"),
        ({}, "not a gfx950"),
    ],
)
def test_a_server_the_launches_do_not_serve_says_so_at_start(
    server, caplog, change, why
):
    server.refusal["config"] = None if change else "not a gfx950 with 256 CUs"
    with caplog.at_level("WARNING", logger="atom"):
        assert server.build(**change)._prefill_topk_fp4 is None
    assert caplog.text.count(SWITCH) == 1 and why in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger="atom"):
        assert server.build(False, **change)._prefill_topk_fp4 is None
        assert server.build(_indexer_fp4=False)._prefill_topk_fp4 is None
    assert caplog.text == ""


def test_a_pcp_rank_keeps_aiters_bands(server, mods, monkeypatch, caplog):
    """It owns every n-th row of a request, whose bounds do not grow by one."""
    monkeypatch.setattr(mods.aiter_mla, "get_pcp_world_size", lambda: 2)
    with caplog.at_level("WARNING", logger="atom"):
        assert server.build()._prefill_topk_fp4 is None
    assert f"{SWITCH}: AITER scores the FP4 prefill: PCP ranks" in caplog.text


@pytest.mark.parametrize("least, step", [("MIN_ROWS", 73), ("MIN_WORK", 73 * 300)])
def test_a_small_step_keeps_its_bands_and_is_not_news(
    server, mods, monkeypatch, caplog, least, step
):
    """A step's size is that of the logits it would need, as wide as its longest row."""
    contexts, counts = (300, 129), (40, 33)
    builder = server.build()
    monkeypatch.setattr(mods.kernels, least, step)
    assert server.step(builder, contexts, counts).calls == [("new", 73)]
    monkeypatch.setattr(mods.kernels, least, step + 1)
    caplog.clear()
    old = server.step(builder, contexts, counts)
    assert old.calls == [("config", 73), ("aiter", 73)] and caplog.text == ""


# ---- the plan
def plan(mods, counts, blocks, contexts=None, most=64):
    row_cu = [0, *accumulate(counts)]
    contexts = contexts or [1000 * (b + 1) for b in range(len(counts))]
    ends = np.concatenate([np.arange(c - n, c) + 1 for c, n in zip(contexts, counts)])
    return mods.workspace.topk_launches(row_cu, ends, blocks, 32, most, blocks_of)


def test_a_step_that_fits_is_one_launch(mods):
    (whole,) = plan(mods, (16000, 1, 383), 515)
    assert whole == (0, 16384, 0, 3, (16000, 1, 383), (1000, 2000, 3000))


@pytest.mark.parametrize("most", [1, 2, 64])
@pytest.mark.parametrize("blocks", [1, 2, 3, 7, 40, 200])
@pytest.mark.parametrize(
    "counts", [(4100,), (1, 1, 1, 1), (31, 32, 33), (700, 5, 5, 64, 2000, 1)]
)
def test_launches_part_between_blocks_and_stay_within_limits(
    mods, counts, blocks, most
):
    contexts = [5000 + 7 * b for b in range(len(counts))]
    launches = plan(mods, counts, blocks, contexts, most)
    row_cu = [0, *accumulate(counts)]
    assert [x.first for x in launches] == [0, *(x.end for x in launches[:-1])]
    assert launches[-1].end == row_cu[-1]
    for x in launches:
        assert blocks_of(x.end - x.first, x.hi - x.lo) <= blocks
        assert 1 <= x.hi - x.lo <= most
        assert sum(x.request_rows) == x.end - x.first and min(x.request_rows) >= 1
        assert len(x.request_rows) == len(x.request_keys) == x.hi - x.lo
        at = x.first
        for b, rows, keys in zip(range(x.lo, x.hi), x.request_rows, x.request_keys):
            assert row_cu[b] <= at < at + rows <= row_cu[b + 1]
            assert (at - row_cu[b]) % 32 == 0
            assert (at + rows - row_cu[b]) % 32 == 0 or at + rows == row_cu[b + 1]
            # The last of the rows sees all of its request but what comes after it.
            assert keys == contexts[b] - (row_cu[b + 1] - at - rows)
            at += rows


def test_no_plan_for_a_request_without_rows_or_a_workspace_without_room(mods):
    assert plan(mods, (40, 0, 33), 100) == ()
    assert plan(mods, (40,), 0) == ()


def test_the_kernels_room_grows_with_a_step(mods):
    """What the planner searches by, and what a plane for the largest step rests on."""
    room = mods.kernels.workspace_elements
    for rows, requests in ((1, 1), (31, 2), (512, 1), (16383, 27), (16384, 64)):
        assert 0 < room(rows, requests) <= room(rows + 1, requests)
        assert room(rows, requests) <= room(rows, requests + 1)
    # Never more than the logits of these rows at a context of 32,768 keys.
    assert room(16384, 32) <= 16384 * 32768


def test_a_padded_replay_scores_the_rows_its_step_planned(mods, monkeypatch):
    """A token graph hands over all rows of its bucket. AITER's launch refuses a query
    of more rows than its plan, and a rank without a request has planned no band."""
    seen = []

    def scorer(q, q_scale, *args, row_ends, **kwargs):
        assert len(q) == len(q_scale) == len(row_ends)
        seen.append(q)

    monkeypatch.setitem(sys.modules, mods.opus.__name__, mods.opus)
    monkeypatch.setattr(mods.opus, "mqa_logits_mxfp4", scorer)
    values = torch.arange(42 * 32 * 64).view(42, 1, 32, 64)
    scales = torch.empty(42, 1, 32, 4, dtype=torch.uint8)
    weights, out = torch.empty(42, 32, dtype=torch.bfloat16), torch.empty(42, 64)
    cache = SimpleNamespace(values=None, scales=None, layout=mods.rows.MFMA)
    for planned in ([21], [21, 7], []):
        seen.clear()
        bands = tuple({"row_ends": torch.ones(n, dtype=torch.int32)} for n in planned)
        rows = SimpleNamespace(fp4_bands=bands)
        for band in range(2):  # as many as the graph was recorded with
            result = mods.score._fp4_band_logits(
                values, scales, weights, cache, out, None, 1.0, band, rows
            )
            assert result is out
        assert [len(q) for q in seen] == planned
        assert all(torch.equal(q, values[: len(q), 0]) for q in seen)
