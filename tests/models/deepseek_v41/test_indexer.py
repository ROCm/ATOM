# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The contract the paged index scorer rests on: one id per visible row.

Here the score workspace's host arithmetic and the indexer's projection gate;
the scorer, selector and candidate tables on the device are in
tests/gpu/models/deepseek_v41/test_indexer.py.
"""

import itertools

import pytest
import torch


def _workspace_geometry():
    """Two index ratios with different PAGE widths, so a table sized for one
    ratio would be too small or too large for the other."""
    from types import SimpleNamespace

    return SimpleNamespace(
        owners=((0, 1), (1, 2), (2, 2)),
        rows_per_page=lambda ratio: 64 // ratio,
        index_block_rows=8,
        index_blocks_per_page=lambda ratio: 64 // ratio // 8,
        index_fp4=False,
    )


def test_score_workspace_holds_no_tile_tables_for_the_fp4_plane():
    """The FP4 plane's scorers read the PAGE table itself, so the workspace
    reserves no tile table, and asking for one is refused rather than met."""
    import atom.model_ops.deepseek_v41.score_workspace as ws

    fp8 = ws.ScoreWorkspace(_workspace_geometry(), 40, 9, "cpu")
    fp4 = ws.ScoreWorkspace(_pool_geometry(True), 40, 9, "cpu", pages=1)
    assert fp8.unit_table(1, 40, 9 * 8).numel() == 40 * 9 * 8
    assert not fp4._tiles
    with pytest.raises(ValueError, match="FP4"):
        fp4.unit_table(1, 1, 1)


@pytest.mark.parametrize("max_tokens,columns", [(5, 3), (40, 9)])
def test_score_workspace_holds_every_view_the_scorer_asks_for(max_tokens, columns):
    """The largest view of each kind fits and one element more is refused.

    The workspace is sized once, before the memory profile; a request past it
    would otherwise read beyond the allocation or need a fresh one mid-serving.
    """
    from atom.model_ops.deepseek_v41 import score_workspace as ws

    geometry = _workspace_geometry()
    space = ws.ScoreWorkspace(geometry, max_tokens, columns, "cpu")
    for ratio in (1, 2):
        width = columns * geometry.rows_per_page(ratio) // geometry.index_block_rows
        assert space.unit_table(ratio, max_tokens, width).shape == (max_tokens, width)
        with pytest.raises(ValueError):
            space.unit_table(ratio, max_tokens, width + 1)
        plane = columns * geometry.rows_per_page(ratio)
        band = min(max_tokens, ws.plane_rows(plane))
        assert space.logits(band, plane).shape == (band, plane)
    widest = columns * geometry.rows_per_page(1)
    with pytest.raises(ValueError):
        space.logits(min(max_tokens, ws.plane_rows(widest)) + 1, widest)


def test_score_workspace_band_stops_at_the_int32_reach(monkeypatch):
    """A long-context width bounds the band by `plane_rows`, not by the tokens."""
    from atom.model_ops import sparse_indexer_chunk as chunk
    from atom.model_ops.deepseek_v41 import score_workspace as ws

    monkeypatch.setattr(ws, "plane_rows", lambda width: 2)
    monkeypatch.setattr(chunk, "plane_rows", lambda width: 2)
    space = ws.ScoreWorkspace(_workspace_geometry(), 40, 3, "cpu")
    assert space.logits(2, 3 * 64).shape == (2, 3 * 64)
    with pytest.raises(ValueError):
        space.logits(3, 3 * 64)


@pytest.mark.parametrize("seed", range(4))
def test_packed_bands_hold_each_row_aligned_and_fill_before_cutting(seed):
    """Bands partition the rows in order; a row starts on `ROW_ALIGN`, at its
    band's running total; no band is past the capacity, and none could have
    taken the next row."""
    import numpy as np

    from atom.model_ops.deepseek_v41 import score_workspace as ws

    rng = np.random.default_rng(seed)
    visible = rng.integers(0, 700, size=50).astype(np.int32)
    visible[::7] = 0
    capacity = 2048
    offsets = np.full(50, -1, dtype=np.int32)
    bands = ws.band_offsets(visible, capacity, offsets)
    spans = ws.aligned_spans(visible.astype(np.int64))
    assert bands[0][0] == 0 and bands[-1][1] == 50
    assert all(a[1] == b[0] for a, b in itertools.pairwise(bands))
    for first, end in bands:
        within = spans[first:end]
        assert np.array_equal(offsets[first:end], np.cumsum(within) - within)
        assert int(within.sum()) <= capacity
        if end < 50:
            assert int(within.sum() + spans[end]) > capacity
    assert not (offsets % ws.ROW_ALIGN).any()
    with pytest.raises(ValueError, match="exceeds"):
        ws.band_offsets(np.array([capacity + 1], np.int32), capacity, offsets)


def _pool_geometry(index_fp4, speculative_tokens=5):
    from types import SimpleNamespace

    return SimpleNamespace(
        **{**vars(_workspace_geometry()), "index_fp4": index_fp4},
        speculative_tokens=speculative_tokens,
    )


def test_packed_capacity_follows_the_pool_up_to_the_plane():
    """Every decode row of a full pool at the widest ratio, its alignment
    for every token row, and never more than the plane it replaces."""
    from atom.model_ops.deepseek_v41 import score_workspace as ws

    geometry = _pool_geometry(True, speculative_tokens=3)
    # widest ratio 1: 64 rows a PAGE, 4 rows a request
    assert ws.packed_capacity(geometry, 10, 7, 1 << 30) == 10 * 64 * 4 + 7 * 64
    assert ws.packed_capacity(geometry, 10, 7, 100) == 100


def test_score_workspace_packs_only_the_fp4_plane_and_holds_its_maxima():
    """Given the pool's PAGEs, the FP4 workspace packs its logits, and holds
    the block maxima beside them, each row's starting at its logits' over the
    block; an FP8 one keeps its plane."""
    import numpy as np

    from atom.model_ops.deepseek_v41 import score_workspace as ws

    fp4 = ws.ScoreWorkspace(_pool_geometry(True), 40, 9, "cpu", pages=10)
    fp8 = ws.ScoreWorkspace(_pool_geometry(False), 40, 9, "cpu", pages=10)
    assert fp4.packed and fp4.capacity == 10 * 64 * 6 + 40 * 64
    assert fp4.packed_logits().numel() == fp4.capacity
    assert fp4.packed_maxima().numel() == fp4.capacity // 8
    visible = np.array([5, 0, 70, 64], np.int32)
    offsets, block_offsets = np.empty(4, np.int32), np.empty(4, np.int32)
    assert fp4.pack(visible, offsets, block_offsets) == ((0, 4),)
    assert offsets.tolist() == [0, 64, 64, 192]
    assert block_offsets.tolist() == [0, 8, 8, 24]
    # 192 elements: rows 0-2 (64 + 0 + 128), then row 3
    small = ws.ScoreWorkspace(_pool_geometry(True, 0), 2, 9, "cpu", pages=1)
    assert small.pack(visible, offsets, block_offsets) == ((0, 3), (3, 4))
    assert not fp8.packed and fp8.capacity == 40 * 9 * 64
    with pytest.raises(ValueError, match="FP4"):
        fp8.packed_logits()


@pytest.mark.parametrize("ratio,longest", [(1, 640), (2, 1409)])
def test_a_step_fits_one_packed_band_exactly_while_its_rows_do(ratio, longest):
    """A step fits (and so runs from a graph, `step_needs_eager`) exactly
    while its rows -- each seeing its request's context in rows of the widest
    ratio, aligned -- fit one band beside the padding rows a graph adds (at
    ratio 1 each sees a row). Ten PAGEs, 40 token rows: ratio 1 leaves 3840
    elements, six rows of 640; ratio 2 leaves 4480, six of 704 (contexts to
    1409 tokens). A plane always fits."""
    from types import SimpleNamespace

    from atom.model_ops.deepseek_v41.score_workspace import ScoreWorkspace

    def fits(geometry, context):
        workspace = ScoreWorkspace(geometry, 40, 9, "cpu", pages=10)
        return workspace.fits((6,), (context,))

    fp4 = SimpleNamespace(**{**vars(_pool_geometry(True)), "owners": ((0, ratio),)})
    assert fits(fp4, longest)
    assert not fits(fp4, longest + 1)
    fp8 = SimpleNamespace(**{**vars(fp4), "index_fp4": False})
    assert fits(fp8, 1 << 20)


@pytest.mark.parametrize(
    "enabled,layout,rows,expected",
    [
        # Folds: the fuse flag, the gfx1250 FP4 NATURAL plane, 1..128 rows.
        (True, "natural", 1, True),
        (True, "natural", 48, True),
        (True, "natural", 128, True),
        # Falls back to the standalone GEMM, which is always correct.
        (True, "natural", 129, False),  # above the 128-row gate
        (True, "natural", 0, False),  # an empty step
        (False, "natural", 48, False),  # fuse flag off
        (True, "mfma", 48, False),  # gfx950 OPUS plane, no such kernel
        (True, "preshuffle", 48, False),  # FlyDSL plane, no such kernel
    ],
)
def test_indexer_project_fuses_only_the_natural_plane(
    monkeypatch, enabled, layout, rows, expected
):
    """The gate that `Indexer.project` actually runs: the fuse flag, the
    NATURAL plane and 1..128 rows. Other FP4 steps keep `quantize_query_fp4`
    plus the standalone GEMM. CPU only — both launches are patched."""
    from types import SimpleNamespace

    from aiter_stub import atom_without_aiter
    from torch import nn

    with atom_without_aiter() as load:
        attention = load("atom.models.deepseek_v41.attention")
        layout_tags = load("atom.model_ops.indexer.layout")

    assert {layout_tags.MFMA, layout_tags.NATURAL, layout_tags.PRESHUFFLE} == {
        "mfma",
        "natural",
        "preshuffle",
    }

    branch = {}

    def fused(*args):
        branch["name"] = "fused"
        return "fused"

    def quant(*args, **kwargs):
        branch["name"] = "quant"
        branch["layout"] = kwargs["layout"]
        return "quant"

    monkeypatch.setattr(attention, "project_query_fp4", fused)
    monkeypatch.setattr(attention, "quantize_query_fp4", quant)

    indexer = attention.Indexer.__new__(attention.Indexer)
    nn.Module.__init__(indexer)
    indexer.heads, indexer.head_dim = 4, 8
    indexer.fuse_weights_proj = enabled
    indexer.spec = SimpleNamespace(kv_owner=0)
    indexer.wq_b = lambda qr, x_scale=None: torch.zeros(
        1, rows, indexer.heads * indexer.head_dim
    )

    class Weights:
        weight = "proj"

        def __call__(self, hidden):
            return ("standalone",)

    indexer.weights_proj = Weights()
    cache = SimpleNamespace(
        geometry=SimpleNamespace(index_fp4=True),
        index_units={0: SimpleNamespace(layout=layout)},
        rope_positions=lambda step: "positions",
    )
    got = indexer.project(torch.zeros(1, rows, 4), None, None, cache, None, "rope")
    if expected:
        assert branch == {"name": "fused"}
        assert got == "fused"
    else:
        assert branch == {"name": "quant", "layout": layout}
        assert got == ("quant", "standalone")


@pytest.fixture(scope="module")
def prefill_indexer_modules():
    from aiter_stub import atom_under_stubs

    # These host dispatch checks use CPU metadata. Load the real ATOM code
    # with the repository's AITER/Triton stubs on the plain CPU CI runner.
    with atom_under_stubs() as load:
        yield (
            load("atom.model_ops.deepseek_v41.paged_scoring"),
            load("atom.models.deepseek_v41.attention"),
        )


@pytest.mark.parametrize(
    "rows,width,rank,split_world",
    [
        (8192, 49024, 0, 4),
        (8192, 49024, 3, 4),
        (2048, 50048, 2, 4),
        (2048, 50048, None, 1),
        (128, 50048, 0, 1),
        (2048, 1024, 0, 1),
    ],
)
def test_prefill_tp_score_bands(
    prefill_indexer_modules, rows, width, rank, split_world
):
    scoring, _ = prefill_indexer_modules
    cache = scoring.IndexCache(torch.empty(1, 8, 132, device="meta"), None, 8)
    weights = torch.empty(rows, 32, device="meta")
    ends = torch.empty(rows, dtype=torch.int32, device="meta")
    table = torch.empty(rows, width // 8, dtype=torch.int32, device="meta")
    plan = scoring._index_rows(
        cache, weights, table, ends, width, None, None, None, rank
    )
    stride = rows // split_world
    start = (rank or 0) * stride if split_world > 1 else 0
    assert plan.split.world == split_world
    assert plan.out_rows == rows
    assert (plan.bands[0][0], plan.bands[-1][1]) == (start, start + stride)
    assert all(left[1] == right[0] for left, right in zip(plan.bands, plan.bands[1:]))


def test_score_topk_paged_gathers_four_prefill_partitions(
    prefill_indexer_modules, monkeypatch
):
    from types import SimpleNamespace

    from atom.model_ops.deepseek_v41.index_plane import IndexUnits
    from atom.model_ops.indexer import score as shared

    scoring, _ = prefill_indexer_modules
    rows, live, width, k = 2048, 1952, 50048, 512
    query = torch.arange(rows).view(rows, 1, 1)
    weights = torch.ones(rows, 1)
    units = IndexUnits(torch.empty(1, 8, 132, dtype=torch.uint8))
    tiles = torch.zeros(1, width // 8, dtype=torch.int32).expand(rows, -1)
    visible = torch.full((rows,), k + 1, dtype=torch.int32)
    visible[live:] = 0
    keys = torch.arange(k + 1)
    scored_rows, gathers = [], []

    # Only 513 keys are live. Give each query a different ranking and run the
    # GPU kernels' part on CPU, leaving the scorer's band and slot slicing intact.
    def logits(q, cache, weights, scores, ends, table, width, **kwargs):
        row_ids = q[:, 0, 0, 0]
        scored_rows.append(row_ids)
        scores[:, : len(keys)] = -(keys - (row_ids % len(keys))[:, None]).abs()

    def select(scores, group, ends, out, *strides, k, stable, max_row_len):
        assert stable and max_row_len == width
        order = scores[:, : len(keys)].argsort(dim=1, descending=True, stable=True)
        indices = order[:, :k].sort(dim=1).values
        out.copy_(torch.where(ends[:, None] > 0, indices, -1))

    # Run the ranks in order. Once all four have contributed their actual
    # local slot, complete the in-place CPU gather into every rank's output.
    def all_gather(out, slot, *, group):
        assert group == "tp"
        gathers.append((out, slot.clone()))
        if len(gathers) == 4:
            joined = torch.cat([part for _, part in gathers])
            for target, _ in gathers:
                target.copy_(joined)

    monkeypatch.setenv("ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB", "2")
    monkeypatch.setattr(scoring, "quantize_query_rows", lambda q: (q, weights))
    monkeypatch.setattr(scoring, "fold_query_scale", lambda w, s, factor: w)
    monkeypatch.setattr(shared, "_fp8_paged_mqa_logits", logits)
    monkeypatch.setattr(shared, "top_k_per_row_decode", select)
    monkeypatch.setattr(
        shared, "get_tp_group", lambda: SimpleNamespace(device_group="tp")
    )
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", all_gather)

    args = (query, weights, units, tiles, visible)
    reference, _ = scoring.score_topk_paged(*args, topk=k, weights_scale=1)
    assert not gathers
    assert torch.equal(reference[0], keys[:k])
    assert (reference[live:] == -1).all()
    results = []
    for rank, local_rows in enumerate(query.flatten().chunk(4)):
        scored_rows.clear()
        selected, _ = scoring.score_topk_paged(
            *args, topk=k, weights_scale=1, prefill_tp_rank=rank
        )
        assert torch.equal(torch.cat(scored_rows), local_rows)
        results.append(selected)
    assert len(gathers) == 4
    for selected in results:
        torch.testing.assert_close(selected, reference, rtol=0, atol=0)


@pytest.mark.parametrize("striped,next_n", [(True, 1), (False, 2)])
def test_paged_fp8_split_requires_contiguous_single_rows(
    prefill_indexer_modules, striped, next_n
):
    scoring, _ = prefill_indexer_modules
    split = scoring.RowSplit.striped if striped else scoring.RowSplit.of
    ends = torch.zeros(8, dtype=torch.int32)
    table = torch.zeros(8, 1, dtype=torch.int32)
    with pytest.raises(ValueError, match="contiguous single-query rows"):
        scoring.fp8_rows(
            ends, 8, None, table, next_n=next_n, split=split(8 * next_n, 0, 4)
        )


@pytest.mark.parametrize("producer", [True, False])
def test_prefill_tp_keeps_candidate_rows_replicated(
    prefill_indexer_modules, monkeypatch, producer
):
    from unittest.mock import Mock

    from atom.model_ops.deepseek_v41.candidate_table import CandidateBlocks
    from atom.model_ops.deepseek_v41.index_plane import IndexUnits

    scoring, _ = prefill_indexer_modules
    # Give the compacted plane the same width as a splittable full plane.
    rows, width = 2048, 50048
    tiles = torch.empty(rows, width // 8, dtype=torch.int32, device="meta")
    ends = torch.empty(rows, dtype=torch.int32, device="meta")
    units = IndexUnits(torch.empty(1, 8, 132, device="meta"))
    candidates = None if producer else CandidateBlocks(tiles, tiles, ends, 8)
    score = Mock()
    monkeypatch.setattr(scoring, "score_topk", score)
    monkeypatch.setattr(scoring, "lift_candidate_selection", Mock())
    scoring.score_topk_quantized(
        torch.empty(rows, 32, 128, device="meta"),
        torch.empty(rows, 32, device="meta"),
        units,
        tiles,
        ends,
        topk=512,
        candidates=candidates,
        candidate_count=64 if producer else 0,
        prefill_tp_rank=2,
    )
    plan = score.call_args.args[3]
    assert plan.width == width and plan.split.world == 1


@pytest.mark.parametrize(
    "mode,expected_rank",
    [
        ("tp4", 0),
        ("last_rank", 3),
        ("pd_producer", 0),
        ("offload_consumer", 0),
        ("off", None),
        ("unset", None),
        ("fp4", None),
        ("decode", None),
        ("tentative", None),
        ("batched", None),
        ("tp8", None),
        ("dp", None),
        ("pcp", None),
        ("dcp", None),
        ("sp", None),
        ("tbo", None),
        ("simulated", None),
        ("pd_consumer", None),
        ("multi_pd_consumer", None),
        ("other_arch", None),
        ("other_cus", None),
        ("other_ratio", None),
        ("candidate", None),
        ("other_heads", None),
        ("other_dim", None),
        ("other_topk", None),
    ],
)
def test_indexer_score_forwards_rank_only_for_single_prefill(
    prefill_indexer_modules, monkeypatch, small_config, mode, expected_rank
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from atom.model_ops.attentions.deepseek_v41.metadata import BatchStep, RequestSpan
    from atom.models.deepseek_v41.config import AttentionMode, LayerAttentionSpec

    _, attention = prefill_indexer_modules
    if mode == "unset":
        monkeypatch.delenv("ATOM_DSV41_PREFILL_INDEXER_TP", raising=False)
    else:
        monkeypatch.setenv(
            "ATOM_DSV41_PREFILL_INDEXER_TP", "0" if mode == "off" else "1"
        )
    consumer = {"kv_connector": "mooncake", "kv_role": "kv_consumer"}
    transfers = {
        "pd_consumer": consumer,
        "multi_pd_consumer": {"kv_connector": "multi", "connectors": [consumer]},
        "pd_producer": dict(consumer, kv_role="kv_producer"),
        "offload_consumer": dict(consumer, kv_connector="lmcache_mp"),
    }
    config = SimpleNamespace(
        index_cache_dtype="fp4" if mode == "fp4" else "fp8",
        kv_transfer_config=transfers.get(mode),
        enable_dp_attention=mode == "dp",
        enable_tbo=mode == "tbo",
        sequence_parallel_size=2 if mode == "sp" else 1,
        prefill_context_parallel_size=2 if mode == "pcp" else 1,
        decode_context_parallel_size=2 if mode == "dcp" else 1,
    )
    tp = SimpleNamespace(
        world_size=8 if mode == "tp8" else 4,
        rank_in_group=3 if mode == "last_rank" else 0,
        device_group=object(),
    )
    props = SimpleNamespace(
        gcnArchName="gfx950" if mode == "other_arch" else "gfx942:sramecc+",
        multi_processor_count=304 if mode == "other_cus" else 80,
    )
    monkeypatch.setattr(attention, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(attention, "get_tp_group", lambda: tp)
    monkeypatch.setattr(
        torch.distributed,
        "get_world_size",
        lambda _: 1 if mode == "simulated" else tp.world_size,
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)

    # Exercise the production constructor and its cached rank through score().
    monkeypatch.setattr(attention, "ReplicatedLinear", Mock())
    monkeypatch.setattr(attention, "RMSNorm", Mock())
    small_config.index_n_heads = 16 if mode == "other_heads" else 32
    small_config.index_head_dim = 64 if mode == "other_dim" else 128
    small_config.index_topk = 256 if mode == "other_topk" else 512
    spec = LayerAttentionSpec(
        layer_id=2,
        ratio=1 if mode == "other_ratio" else 2,
        mode=AttentionMode.FULL,
        kv_owner=2,
        candidate_owner=2 if mode == "candidate" else None,
    )
    indexer = attention.Indexer(small_config, spec)
    gather = Mock()
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    attention.bind_prefill_indexer_tp(
        [SimpleNamespace(attn=SimpleNamespace(indexer=indexer))]
    )
    if mode in {
        "off",
        "unset",
        "tp8",
        "dp",
        "pcp",
        "dcp",
        "sp",
        "tbo",
        "simulated",
        "pd_consumer",
        "multi_pd_consumer",
    }:
        gather.assert_not_called()
    else:
        gather.assert_called_once()
    cache = SimpleNamespace(
        geometry=SimpleNamespace(index_fp4=False),
        index_units={2: None},
        unit_tiles=Mock(),
        workspace=None,
    )
    step = BatchStep(
        requests=tuple(
            RequestSpan(i, 0, i, 1, i) for i in range(2 if mode == "batched" else 1)
        ),
        positions=None,
        cu_seqlens_q=None,
        slots=None,
        batch_ids=None,
        block_tables=None,
        visible={spec.ratio: None},
        is_prefill=mode != "decode",
        tentative=mode == "tentative",
    )
    scorer = Mock(return_value=(torch.empty(1, indexer.topk), None))
    monkeypatch.setattr(attention, "score_topk_paged", scorer)
    indexer.score(None, None, cache, step)
    scorer.assert_called_once()
    assert scorer.call_args.kwargs.get("prefill_tp_rank") == expected_rank


@pytest.mark.parametrize("cus", [(80, 80, 80, 80), (80, 304, 80, 80), (304,) * 4])
def test_model_votes_once_before_binding_prefill_indexers(
    prefill_indexer_modules, monkeypatch, cus
):
    from types import SimpleNamespace

    from atom.config import get_hf_config
    from atom.models.deepseek_v41 import model
    from atom.models.deepseek_v41.config import AttentionMode

    from .reference import FIXTURES

    _, attention = prefill_indexer_modules
    hf = get_hf_config(str(FIXTURES))
    config = SimpleNamespace(
        index_cache_dtype="fp8",
        sequence_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_dp_attention=False,
        enable_tbo=False,
        kv_transfer_config=None,
    )
    tp = SimpleNamespace(world_size=4, device_group=object())
    monkeypatch.setenv("ATOM_DSV41_PREFILL_INDEXER_TP", "1")
    monkeypatch.setenv("ATOM_DSV41_FUSE_WEIGHTS_PROJ", "0")
    monkeypatch.setattr(attention, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(attention, "get_tp_group", lambda: tp)
    monkeypatch.setattr(model, "get_tp_group", lambda: tp)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _: 4)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(
            gcnArchName="gfx942", multi_processor_count=cus[tp.rank_in_group]
        ),
    )

    # Keep the real model constructor, topology and indexers, without weights.
    class Block(torch.nn.Module):
        def __init__(self, config, spec, **kwargs):
            super().__init__()
            builds_indexer = spec.mode in (AttentionMode.FULL, AttentionMode.REINDEX)
            self.attn = SimpleNamespace(
                indexer=attention.Indexer(config, spec) if builds_indexer else None
            )

    monkeypatch.setattr(model.DeepseekV41ForCausalLM, "block_cls", Block)
    for name in (
        "VocabParallelEmbedding",
        "RMSNorm",
        "ParallelHead",
        "RotaryEmbedding",
    ):
        monkeypatch.setattr(model, name, torch.nn.Identity)
    monkeypatch.setattr(model, "make_v4_quant_config", lambda *a, **kw: None)
    monkeypatch.setattr(attention, "ReplicatedLinear", torch.nn.Identity)
    monkeypatch.setattr(attention, "RMSNorm", torch.nn.Identity)

    votes = [int(cu == 80) for cu in cus]
    submitted = []

    def gather(out, slot, *, group):
        rank = tp.rank_in_group
        assert group is tp.device_group
        assert out.shape == (4,) and out.dtype == torch.int32
        assert slot.shape == (1,) and slot.data_ptr() == out[rank].data_ptr()
        submitted.append((rank, slot.item()))
        out.copy_(torch.tensor(votes))

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    for rank in range(4):
        tp.rank_in_group = rank
        backbone = model.DeepseekV41ForCausalLM(hf, max_length=32)
        assert submitted == list(enumerate(votes[: rank + 1]))
        bound = {
            i: block.attn.indexer.prefill_tp_rank
            for i, block in enumerate(backbone.layers)
            if block.attn.indexer is not None
            and block.attn.indexer.prefill_tp_rank is not None
        }
        assert bound == ({2: rank, 8: rank, 14: rank} if all(votes) else {})
