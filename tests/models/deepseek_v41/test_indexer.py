# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The contract the paged index scorer rests on: one id per visible row.

Here the score workspace's host arithmetic and the indexer's projection gate;
the scorer, selector and candidate tables on the device are in
tests/gpu/models/deepseek_v41/test_indexer.py.
"""

import itertools
from types import SimpleNamespace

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


class _Callable(SimpleNamespace):
    """A layer as `Indexer` reads it: attributes, and `call` when called."""

    def __call__(self, *args, **kwargs):
        return self.call(*args, **kwargs)


def _query_indexer(attention, wq_b, weights_proj, *, fuse_query=True):
    from torch import nn

    indexer = attention.Indexer.__new__(attention.Indexer)
    nn.Module.__init__(indexer)
    indexer.heads, indexer.head_dim, indexer.topk = 32, 128, 512
    indexer.spec = SimpleNamespace(kv_owner=0)
    indexer.fuse_weights_proj = False
    indexer.fuse_query = fuse_query
    indexer.wq_b, indexer.weights_proj = wq_b, weights_proj
    return indexer


@pytest.mark.parametrize(
    "change",
    [
        {},  # gfx942, one quantized decode row: one launch
        {"fuse_query": False},  # another arch, or another shape
        {"index_fp4": True},  # the FP4 plane quantizes the query its own way
        {"qr_scale": None},
        {"quant_type": "per_Tensor"},
        {"bias": True},
        {"shuffled": False},  # the Triton GEMM's unshuffled weight
        {"supported": False},  # e.g. more than one row
    ],
)
def test_indexer_project_fuses_one_gfx942_decode_row(monkeypatch, change):
    """The gate `Indexer.project` runs for AITER's one-launch FP8 query:
    anything it does not take keeps wq_b, RoPE and the scorer's own quant.
    CPU only: the launch is patched."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        attention = load("atom.models.deepseek_v41.attention")

    case = {
        "fuse_query": True,
        "index_fp4": False,
        "qr_scale": "qr_scale",
        "quant_type": "per_Token",
        "bias": None,
        "shuffled": True,
        "supported": True,
    } | change
    launches = []
    monkeypatch.setattr(
        attention,
        "dsv41_indexer_query",
        lambda *args: launches.append(args) or ("query", "q_scale", "scaled"),
    )
    monkeypatch.setattr(
        attention,
        "dsv41_indexer_query_supported",
        lambda qr, weight, cos, positions: case["supported"],
    )
    monkeypatch.setattr(attention, "quantize_query_fp4", lambda *a, **k: "fp4")
    weight = torch.zeros(1)
    weight.is_shuffled = case["shuffled"]
    wq_b = _Callable(
        weight=weight,
        weight_scale="weight_scale",
        quant_type=getattr(attention.QuantType, case["quant_type"]),
        bias=torch.zeros(1) if case["bias"] else None,
        call=lambda qr, x_scale=None: torch.zeros(1, 1, 32 * 128),
    )
    indexer = _query_indexer(
        attention,
        wq_b,
        lambda hidden: ("head weights",),
        fuse_query=case["fuse_query"],
    )
    rope = _Callable(cos_cache="cos", sin_cache="sin", call=lambda x, positions: x)
    cache = SimpleNamespace(
        geometry=SimpleNamespace(index_fp4=case["index_fp4"]),
        index_units={0: SimpleNamespace(layout="mfma")},
        rope_positions=lambda step: "positions",
    )
    got = indexer.project("hidden", "qr", case["qr_scale"], cache, None, rope)
    if not change:
        assert got == ("query", "scaled")
        assert launches == [
            (
                "qr",
                "qr_scale",
                weight,
                "weight_scale",
                "head weights",
                indexer.weights_scale,
                "cos",
                "sin",
                "positions",
            )
        ]
        return
    assert launches == []
    assert got[1] == "head weights"
    if case["index_fp4"]:
        assert got[0] == "fp4"
    else:
        assert got[0].shape == (1, 32, 128)


@pytest.mark.parametrize("quantized", [True, False])
def test_indexer_scores_a_quantized_query_as_it_is(monkeypatch, quantized):
    """An FP8 query is `project`'s one launch: its weights already carry the
    query scales and `weights_scale`, so the scorer folds nothing. A BF16 one
    is quantized and folded by `score_topk_paged`."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        attention = load("atom.models.deepseek_v41.attention")

    seen = []
    monkeypatch.setattr(
        attention,
        "score_topk_paged",
        lambda *a, **k: seen.append(("paged", a, k)) or ("selected", None),
    )
    indexer = _query_indexer(attention, None, None)
    indexer.score_quantized = lambda *a, **k: seen.append(("quantized", a, k))
    indexer._plane = lambda cache, step: ("plane",)
    indexer._bounds = lambda cache, step: {}
    indexer._publish = lambda selected, chosen, step: seen.append(("publish",))
    dtype = attention.FP8_DTYPE if quantized else torch.bfloat16
    query = torch.zeros(1, 32, 128, dtype=dtype)
    cache = SimpleNamespace(geometry=SimpleNamespace(index_fp4=False), workspace="ws")
    indexer.score(query, "weights", cache, "step")
    if quantized:
        assert len(seen) == 1
        name, args, kwargs = seen[0]
        assert name == "quantized" and kwargs == {}
        assert args[0] is query and args[1:] == ("weights", cache, "step")
        return
    assert [entry[0] for entry in seen] == ["paged", "publish"]
    _, args, kwargs = seen[0]
    assert args[0] is query and args[1:] == ("weights", "plane")
    assert kwargs["weights_scale"] == indexer.weights_scale


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("position", [0, 777, 8191])
def test_fused_indexer_query_is_what_the_scorer_would_have_quantized(
    position_dtype, position
):
    """gfx942 with AITER's `dsv41_indexer_query`: `project`'s one launch hands
    the scorer the FP8 query and folded head weights, bit for bit, that wq_b,
    RoPE, `quantize_query_rows` and `fold_query_scale` make apart."""
    from aiter import gemm_a8w8_bpreshuffle
    from aiter.ops.shuffle import shuffle_weight

    from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding
    from atom.model_ops.indexer.query import fold_query_scale, quantize_query_rows
    from atom.models.deepseek_v41 import attention

    if attention.dsv41_indexer_query is None:
        pytest.skip("this AITER has no dsv41_indexer_query")
    if attention.get_gfx_runtime() != "gfx942":
        pytest.skip("dsv41_indexer_query is gfx942's")
    heads, head_dim, q_lora, rope_dim = attention.DSV41_INDEXER_QUERY_SHAPE
    torch.manual_seed(position)
    device, hidden_size = "cuda", 512
    qr, qr_scale = quantize_query_rows(
        torch.randn(1, 1, q_lora, dtype=torch.bfloat16, device=device)
    )
    w, w_scale = quantize_query_rows(
        torch.randn(heads * head_dim, q_lora, dtype=torch.bfloat16, device=device) / 32
    )
    weight = shuffle_weight(w, layout=(16, 16))
    weight.is_shuffled = True
    wq_b = _Callable(
        weight=weight,
        weight_scale=w_scale,
        quant_type=attention.QuantType.per_Token,
        bias=None,
        call=lambda x, x_scale=None: gemm_a8w8_bpreshuffle(
            x.flatten(0, -2), weight, x_scale, w_scale, dtype=torch.bfloat16
        ).unflatten(0, x.shape[:-1]),
    )
    proj = torch.randn(heads, hidden_size, dtype=torch.bfloat16, device=device)
    indexer = _query_indexer(
        attention,
        wq_b,
        lambda hidden: torch.nn.functional.linear(hidden, proj / 16),
    )
    rope = RotaryEmbedding(rope_dim, 8192, base=10000.0).to(device)
    positions = torch.tensor([position], dtype=position_dtype, device=device)
    cache = SimpleNamespace(
        geometry=SimpleNamespace(index_fp4=False),
        rope_positions=lambda step: positions,
    )
    hidden = torch.randn(1, 1, hidden_size, dtype=torch.bfloat16, device=device)

    query, scaled = indexer.project(hidden, qr, qr_scale, cache, None, rope)
    assert query.dtype == attention.FP8_DTYPE
    indexer.fuse_query = False
    rotated, weights = indexer.project(hidden, qr, qr_scale, cache, None, rope)
    # what `score_topk_paged` does to `project`'s BF16 pair
    expected, scales = quantize_query_rows(rotated)
    folded = fold_query_scale(weights, scales.view(1, heads, 1), indexer.weights_scale)
    assert torch.equal(query.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(scaled, folded)
