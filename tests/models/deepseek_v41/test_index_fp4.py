# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The FP4 index plane: what its writer stores and what its scorer selects."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="ROCm GPU required"
)

DIM, HEADS, PAGE = 128, 32, 8


@pytest.fixture
def gfx950():
    """The preshuffle and mfma planes are gfx950's (`fp4_index_layout_for_arch`;
    gfx1250 scores the natural plane): their scorers are gfx950 kernels, and the
    FlyDSL one compiled for another target fails LLVM's instruction selection
    (`llvm.amdgcn.permlane32.swap`), which aborts the process."""
    from aiter.jit.utils.chip_info import get_gfx

    if get_gfx() != "gfx950":
        pytest.skip(f"the preshuffle and mfma scorers are gfx950's, not {get_gfx()}")


def _norm(monkeypatch, eps=1e-20):
    """The indexer's `k_norm` as the model builds it, bf16 weight."""
    from atom.model_ops import layernorm

    monkeypatch.setattr(layernorm, "get_tensor_model_parallel_world_size", lambda: 1)
    norm = layernorm.RMSNorm(DIM, eps)
    norm.weight = torch.nn.Parameter(
        (1 + 0.3 * torch.randn(DIM)).bfloat16().cuda(), requires_grad=False
    )
    return norm


def _rope():
    from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding

    return RotaryEmbedding(
        64, 1 << 16, base=160000.0, original_length=65536, factor=16.0,
        beta_fast=32, beta_slow=1,
    ).cuda()  # fmt: skip


def _pool(pages, per_page, layout="preshuffle"):
    """One owner's two FP4 planes, `[pages, rows, bytes]`, and their units."""
    from atom.model_ops.deepseek_v41.index_plane import IndexUnits

    values = torch.zeros(pages, per_page, DIM // 2, dtype=torch.uint8, device="cuda")
    scales = torch.zeros(pages, per_page, DIM // 32, dtype=torch.uint8, device="cuda")
    units = IndexUnits(
        values.view(-1, PAGE, DIM // 2), scales.view(-1, PAGE, DIM // 32), layout
    )
    return values, scales, units


def _write(keys, table, per_page, ratio, rows, units, norm, rope, batch=0):
    """Compression boundaries of request `batch` whose index rows are `rows`
    (position rows x ratio + ratio - 1, rotated at rows x ratio), through the
    FP4 writer; every third plan row a sentinel. -> the slots they should land
    at, -1 for a sentinel."""
    from atom.model_ops.deepseek_v41.index_write import write_index_rows_fp4

    plan = torch.zeros(keys.shape[0], 4, dtype=torch.int32, device="cuda")
    plan[:, 1] = batch
    plan[::3, 1] = -1
    plan[:, 2] = rows * ratio + ratio - 1
    write_index_rows_fp4(
        keys, units, plan, table, per_page, ratio=ratio, norm=norm, rope=rope
    )
    slots = table[batch, (rows // per_page).long()].long() * per_page + rows % per_page
    return torch.where(plan[:, 1] >= 0, slots, -1)


@pytest.mark.parametrize("layout", ["preshuffle", "natural", "mfma"])
@pytest.mark.parametrize("ratio", [1, 2])
def test_fp4_writer_stores_the_quantized_key_in_the_selected_layout(
    monkeypatch, ratio, layout
):
    """Bytes equal to the model's own key chain (RMSNorm, RoPE, `quantize_fp4`)
    packed by the scorer's `pack_kv_cache` at the slot the plan and PAGE table
    give; a sentinel row writes nothing."""
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup import (
        pack_kv_cache,
    )

    from atom.model_ops.blockscale import quantize_fp4

    torch.manual_seed(0)
    pages, per_page = 4, 128 // ratio
    norm, rope = _norm(monkeypatch), _rope()
    values, scales, units = _pool(pages, per_page)
    units = units._replace(layout=layout)
    table = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32, device="cuda")
    rows = pages * per_page
    keys = (3 * torch.randn(rows, DIM, device="cuda")).bfloat16()
    index_rows = torch.randperm(rows, device="cuda").int()
    slots = _write(keys, table, per_page, ratio, index_rows, units, norm, rope)
    live = slots >= 0

    key = rope(norm(keys.clone())[None], index_rows.long() * ratio)[0]
    ref_v, ref_s = quantize_fp4(key, group_size=32, scale_dtype=torch.float8_e8m0fnu)
    natural_v = torch.zeros(rows, DIM // 2, dtype=torch.uint8, device="cuda")
    natural_s = torch.zeros(rows, DIM // 32, dtype=torch.uint8, device="cuda")
    natural_v[slots[live]] = ref_v.view(torch.uint8)[live]
    natural_s[slots[live]] = ref_s.view(torch.uint8)[live]
    if layout == "mfma":
        packed_v = natural_v.view(-1, 64, 4, 16).permute(0, 2, 1, 3).contiguous()
        packed_s = natural_s.view(-1, 2, 32, 2, 2).permute(0, 4, 2, 3, 1).contiguous()
    else:
        packed_v, packed_s = (
            (natural_v, natural_s)
            if layout == "natural"
            else pack_kv_cache(natural_v, natural_s, PAGE)
        )
    assert torch.equal(values.flatten(), packed_v.flatten())
    assert torch.equal(scales.flatten(), packed_s.flatten())


@pytest.mark.usefixtures("gfx950")
@pytest.mark.parametrize(
    "layout,far", [("preshuffle", False), ("preshuffle", True), ("mfma", False)]
)
def test_fp4_scorer_selects_the_official_top_k(monkeypatch, far, layout):
    """The FP4 plane's scoring (`quantize_query_fp4` with the query's RoPE,
    `score_topk_quantized`) picks the rows the official FP4 arithmetic ranks
    highest (q after its bf16 RoPE and k through `quantize_fp4`, fp32 logits
    = sum_h w_h relu(q_h . k) x weights_scale), a row's own visibility only;
    ids may differ only where two logits tie within the summation's rounding.
    ``far``: the pages sit past 4 GiB of the values plane, out of a 32-bit
    offset's reach."""
    from atom.model_ops.blockscale import quantize_fp4
    from atom.model_ops.deepseek_v41 import paged_scoring as scoring
    from atom.model_ops.deepseek_v41.unit_table import unit_table

    torch.manual_seed(1)
    pages, per_page, topk = 4, 128, 64
    # pages past 4.5 GiB of values when far
    skip = (9 << 29) // (per_page * DIM // 2) if far else 0
    norm, rope = _norm(monkeypatch), _rope()
    _, _, units = _pool(skip + pages, per_page, layout)
    table = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32, device="cuda") + skip
    width = pages * per_page
    keys = (3 * torch.randn(width, DIM, device="cuda")).bfloat16()
    positions = torch.arange(width, device="cuda", dtype=torch.int32)
    slots = _write(keys, table, per_page, 1, positions, units, norm, rope)
    written = torch.zeros(width, dtype=torch.bool, device="cuda")
    written[positions[slots >= 0].long()] = True

    rows = 7
    tiles = unit_table(
        table, torch.zeros(rows, dtype=torch.int32, device="cuda"), per_page // PAGE
    )
    query = torch.randn(rows, HEADS, DIM, dtype=torch.bfloat16, device="cuda")
    q_pos = torch.randint(0, 1 << 16, (rows,), device="cuda")
    weights = torch.rand(rows, HEADS, dtype=torch.bfloat16, device="cuda")
    visible = torch.tensor([0, 1, 33, 64, 129, 511, 512], device="cuda").int()
    weights_scale = (HEADS * DIM) ** -0.5
    selected, _ = scoring.score_topk_quantized(
        scoring.quantize_query_fp4(query, rope, q_pos, layout=layout), weights, units, tiles,
        visible, topk=topk, weight_scale=weights_scale,
    )  # fmt: skip

    key = rope(norm(keys.clone())[None], positions.long())[0]
    kd = quantize_fp4(key, group_size=32, dequantize=True).float()
    kd[~written] = 0  # a sentinel's row was never written: zero bytes, zero key
    rotated = rope(query.clone()[None], q_pos)[0]
    qd = quantize_fp4(rotated, group_size=32, dequantize=True).float()
    logits = torch.einsum("rhd,kd->rkh", qd, kd).relu()
    logits = (logits * weights.float()[:, None, :]).sum(-1) * weights_scale
    for r in range(rows):
        seen = int(visible[r])
        got = selected[r][selected[r] >= 0]
        assert got.numel() == min(seen, topk)
        assert (got < seen).all() and torch.equal(got, got.sort().values)
        if seen <= topk:
            assert torch.equal(got, torch.arange(seen, device="cuda", dtype=got.dtype))
            continue
        row = logits[r, :seen]
        threshold = row.topk(topk).values[-1]
        tol = 1e-4 * row.abs().max()
        reference = set(row.topk(topk).indices.tolist())
        for i in set(got.tolist()) ^ reference:
            assert abs(row[i] - threshold) <= tol, (r, i, row[i], threshold)


@pytest.mark.usefixtures("gfx950")
@pytest.mark.parametrize("layout", ["preshuffle", "mfma"])
@pytest.mark.parametrize("band", [None, 3])
@pytest.mark.parametrize("lengths", [(3, 2), (20, 1)])
def test_fp4_rows_by_sequence_select_what_rows_alone_do(
    monkeypatch, band, lengths, layout
):
    """A request's rows as one sequence (`ragged`: its rows share each key
    load) select exactly what scoring every row alone does: ragged requests (a
    decode step's few rows, or a prefill's more than one M tile holds), an
    empty padding request and padding rows; ``band`` cuts the rows into bands
    that split requests."""
    from atom.model_ops import sparse_indexer_chunk as chunk
    from atom.model_ops.deepseek_v41 import paged_scoring as scoring
    from atom.model_ops.deepseek_v41 import score_workspace as ws
    from atom.model_ops.deepseek_v41.unit_table import unit_table
    from atom.model_ops.fp4_mqa_ragged_metadata import Fp4MqaRaggedMetadata

    if band is not None:
        # Forced where `logits_rows` looks it up, not on the scorer.
        monkeypatch.setattr(ws, "plane_rows", lambda width: band)
        monkeypatch.setattr(chunk, "plane_rows", lambda width: band)
    torch.manual_seed(3)
    pages, per_page = 8, 128
    _, _, units = _pool(pages, per_page, layout)
    for t in (units.values, units.scales):
        t.copy_(torch.randint(0, 256, t.shape, dtype=torch.uint8, device="cuda"))
    units.scales.clamp_(120, 132)
    tables = torch.tensor(
        [[2, 0, 3, 1], [5, 7, 4, 6], [0, 0, 0, 0]], dtype=torch.int32, device="cuda"
    )
    # the two requests, an empty padding request, then 2 padding rows; a
    # request's last row sees its whole context, each row before it one less
    contexts = (302, 512)
    starts = torch.tensor(
        [0, lengths[0], sum(lengths), sum(lengths)], dtype=torch.int32, device="cuda"
    )
    owners = [b for b, n in enumerate(lengths) for _ in range(n)] + [-1, -1]
    seen = [c - n + 1 + r for c, n in zip(contexts, lengths) for r in range(n)]
    owners = torch.tensor(owners, dtype=torch.int32, device="cuda")
    tiles = unit_table(tables, owners, per_page // PAGE)
    visible = torch.tensor(seen + [0, 0], dtype=torch.int32, device="cuda")
    rows = visible.numel()
    query = scoring.quantize_query_fp4(
        torch.randn(rows, HEADS, DIM, device="cuda").bfloat16(), _rope(),
        torch.randint(0, 1 << 16, (rows,), device="cuda"), layout=layout,
    )  # fmt: skip
    weights = torch.rand(rows, HEADS, device="cuda").bfloat16()

    def select(ragged):
        return scoring.score_topk_quantized(
            query, weights, units, None if ragged else tiles, visible, topk=64,
            weight_scale=(HEADS * DIM) ** -0.5, ragged=ragged,
        )[0]  # fmt: skip

    # a request's rows one sequence, off its PAGE table of per_page // PAGE pages
    ragged = Fp4MqaRaggedMetadata(starts, max(lengths), tables, per_page // PAGE)
    assert torch.equal(select(ragged), select(None))


def _packed_workspace(capacity):
    """A `ScoreWorkspace`'s packed side alone, `capacity` elements, NaN
    between rows so a read past one shows."""
    from types import SimpleNamespace

    from atom.model_ops.deepseek_v41.score_workspace import ScoreWorkspace

    logits = torch.full((capacity,), float("nan"), dtype=torch.float32, device="cuda")
    maxima = torch.full(
        (capacity // PAGE,), float("nan"), dtype=torch.float32, device="cuda"
    )
    # The compacted candidate plane (`candidate_scratch`): 16 rows of 64
    # blocks, NaN too.
    rows, blocks = 16, 64
    workspace = SimpleNamespace(
        packed=True, capacity=capacity, block_rows=PAGE,
        packed_logits=lambda: logits, packed_maxima=lambda: maxima,
        candidate_rows=rows,
        _candidate_plane=torch.full(
            (rows * blocks * PAGE,), float("nan"), device="cuda"
        ),
        _candidate_lengths=torch.full((rows,), -7, dtype=torch.int32, device="cuda"),
    )  # fmt: skip
    workspace.pack = lambda *rows: ScoreWorkspace.pack(workspace, *rows)
    workspace.candidate_scratch = lambda *a: ScoreWorkspace.candidate_scratch(
        workspace, *a
    )
    return workspace


def _plan_step(workspace, seen):
    """A step's rows at ratio 1 through `ScorePlanner`, its buffers published
    by plain copies: the step's `PackedRows` (`score_layout`)."""
    from types import SimpleNamespace

    import numpy as np

    from atom.model_ops.attentions.deepseek_v41.metadata import visible_buffer_name
    from atom.model_ops.attentions.deepseek_v41.score_planner import (
        ScorePlanner,
        score_layout,
    )

    planner = ScorePlanner(workspace, (1,), len(seen))
    buffers = planner.buffers("cpu", None)
    buffers[visible_buffer_name(1)] = SimpleNamespace(np=np.asarray(seen, np.int32))
    plan = planner(buffers, len(seen))
    step = SimpleNamespace(
        visible={1: torch.tensor(seen, dtype=torch.int32, device="cuda")},
        planned={
            name: torch.from_numpy(buffers[name].np[:count]).cuda()
            for name, count in plan.rows.items()
        },
        planned_host=plan.host,
    )
    return score_layout(step, 1)


@pytest.mark.usefixtures("gfx950")
@pytest.mark.parametrize("layout", ["preshuffle", "mfma"])
@pytest.mark.parametrize("capacity", [1 << 16, 640])
def test_fp4_packed_rows_select_and_pick_what_the_plane_does(capacity, layout):
    """A whole-context layer's logits packed (`PackedRows`: each row at its
    band offset in a flat buffer) select the same rows and pick the same
    candidate blocks as the plane: one band, and bands of a row or two
    (``640``)."""

    from atom.model_ops.deepseek_v41 import paged_scoring as scoring
    from atom.model_ops.fp4_mqa_ragged_metadata import Fp4MqaRaggedMetadata

    torch.manual_seed(5)
    pages, per_page = 8, 128
    _, _, units = _pool(pages, per_page, layout)
    for t in (units.values, units.scales):
        t.copy_(torch.randint(0, 256, t.shape, dtype=torch.uint8, device="cuda"))
    units.scales.clamp_(120, 132)
    tables = torch.tensor(
        [[2, 0, 3, 1], [5, 7, 4, 6]], dtype=torch.int32, device="cuda"
    )
    # 3 rows of a 302-row context, 2 of a 512-row one, 2 padding rows
    seen = [300, 301, 302, 511, 512, 0, 0]
    starts = torch.tensor([0, 3, 5], dtype=torch.int32, device="cuda")
    visible = torch.tensor(seen, dtype=torch.int32, device="cuda")
    rows = visible.numel()
    query = scoring.quantize_query_fp4(
        torch.randn(rows, HEADS, DIM, device="cuda").bfloat16(), _rope(),
        torch.randint(0, 1 << 16, (rows,), device="cuda"), layout=layout,
    )  # fmt: skip
    weights = torch.rand(rows, HEADS, device="cuda").bfloat16()
    ragged = Fp4MqaRaggedMetadata(starts, 3, tables, per_page // PAGE)

    workspace = _packed_workspace(capacity)
    packed = _plan_step(workspace, seen)
    assert (len(packed.bands) > 1) == (capacity == 640)

    def score(packed):
        return scoring.score_topk_quantized(
            query, weights, units, None, visible, topk=64,
            weight_scale=(HEADS * DIM) ** -0.5, ragged=ragged, block_size=PAGE,
            candidate_count=16, workspace=workspace if packed else None,
            packed=packed,
        )  # fmt: skip

    want, got = score(None), score(packed)
    assert torch.equal(got[0], want[0])
    assert torch.equal(got[1], want[1])


@pytest.mark.parametrize("ratio", [1, 2])
def test_only_a_full_layers_fp4_rows_score_by_sequence(ratio):
    """`Indexer._ragged`: a FULL layer's FP4 rows, prefill and decode alike,
    its PAGE holding `rows_per_page / index_block_rows` plane pages (the
    expansion `unit_tiles` makes); None for a candidate-bounded layer or FP8."""
    from types import SimpleNamespace

    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import (
        V41PoolGeometry,
    )
    from atom.models.deepseek_v41.attention import Indexer

    def ragged(source=None, fp4=True):
        fp4_plane = {"index_block_rows": PAGE, "index_fp4": True} if fp4 else {}
        geometry = V41PoolGeometry(1, ((0, ratio),), 256, 128, 512, DIM, **fp4_plane)
        indexer = Indexer.__new__(Indexer)
        object.__setattr__(
            indexer, "spec", SimpleNamespace(ratio=ratio, candidate_source=source)
        )
        step = SimpleNamespace(cu_seqlens_q="starts", max_q_len=6, block_tables="table")
        return indexer._ragged(SimpleNamespace(geometry=geometry), step)

    assert ragged() == ("starts", 6, "table", 256 // ratio // PAGE)
    assert ragged(source=20) is None
    assert ragged(fp4=False) is None


@pytest.mark.usefixtures("gfx950")
def test_fp4_scorer_builds_one_kernel_for_every_band_length():
    """Bands of different lengths share one mqa_rowgroup build: its batch is a
    runtime argument, as Triton's is. A build per batch size was a JIT stall
    per new prefill length, on whichever rank met it first, every other rank
    waiting at the next all-reduce."""
    rope = _rope()
    from aiter.ops.flydsl.kernels.mqa_logits import pa_mqa_logits_fp4_rowgroup as rg

    from atom.model_ops.deepseek_v41 import paged_scoring as scoring
    from atom.model_ops.deepseek_v41.unit_table import unit_table

    torch.manual_seed(2)
    pages, per_page = 4, 128
    _, _, units = _pool(pages, per_page)
    table = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32, device="cuda")
    rg.compile_pa_mqa_logits_fp4_rowgroup.cache_clear()
    for rows in (7, 13, 40, 130):
        tiles = unit_table(
            table, torch.zeros(rows, dtype=torch.int32, device="cuda"), per_page // PAGE
        )
        visible = torch.randint(100, pages * per_page, (rows,), device="cuda").int()
        query = scoring.quantize_query_fp4(
            torch.randn(rows, HEADS, DIM, device="cuda").bfloat16(), rope,
            torch.randint(0, 1 << 16, (rows,), device="cuda"),
        )  # fmt: skip
        scoring.score_topk_quantized(
            query, torch.rand(rows, HEADS, device="cuda").bfloat16(), units, tiles,
            visible, topk=64, weight_scale=(HEADS * DIM) ** -0.5,
        )  # fmt: skip
    assert rg.compile_pa_mqa_logits_fp4_rowgroup.cache_info().misses == 1


@pytest.mark.usefixtures("gfx950")
@pytest.mark.parametrize("per_page", [64, 128])
def test_mfma_candidates_cross_groups_and_replay(per_page):
    """Candidate IDs stay page-8 IDs across 64-row groups and PAGE boundaries."""
    from atom.model_ops.blockscale import quantize_fp4
    from atom.model_ops.deepseek_v41 import paged_scoring as scoring
    from atom.model_ops.deepseek_v41.candidate_table import bind_candidates

    torch.manual_seed(6952)
    rows, topk = 3, 16
    values, scales, units = _pool(4, per_page, "mfma")
    key = torch.randn(4 * per_page, DIM, dtype=torch.bfloat16, device="cuda")
    kv, ks = quantize_fp4(key, group_size=32, scale_dtype=torch.float8_e8m0fnu)
    values.copy_(
        kv.view(torch.uint8).view(-1, 64, 4, 16).permute(0, 2, 1, 3).reshape_as(values)
    )
    scales.copy_(
        ks.view(torch.uint8)
        .view(-1, 2, 32, 2, 2)
        .permute(0, 4, 2, 3, 1)
        .reshape_as(scales)
    )
    table = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32, device="cuda")
    ids = torch.tensor(
        [[0, 1, 7, 8, 15, 16, 23, 25], [2, 3, 6, 9, 11, 20, 24, 31], [-1] * 8],
        dtype=torch.int32,
        device="cuda",
    )
    owners = torch.tensor([0, 0, -1], dtype=torch.int32, device="cuda")
    visible = torch.tensor([205, 256, 0], dtype=torch.int32, device="cuda")
    q = torch.randn(rows, HEADS, DIM, dtype=torch.bfloat16, device="cuda")
    rope, pos = _rope(), torch.tensor([201, 253, 0], device="cuda")
    weights = torch.rand(rows, HEADS, dtype=torch.bfloat16, device="cuda")
    query = scoring.quantize_query_fp4(q, rope, pos, layout="mfma")
    kd = quantize_fp4(key, group_size=32, dequantize=True).float()
    kd = kd.view(4, per_page, DIM)[table[0].long()].reshape(-1, DIM)
    qd = quantize_fp4(rope(q[None], pos)[0], group_size=32, dequantize=True).float()

    def run():
        candidates = bind_candidates(
            ids, table, owners, per_page // PAGE, visible, rows_per_block=PAGE
        )
        return scoring.score_topk_quantized(
            query, weights, units, None, visible, topk=topk, candidates=candidates
        )[0]

    def check(selected):
        logits = (
            torch.einsum("rhd,kd->rkh", qd, kd).relu() * weights.float()[:, None]
        ).sum(-1)
        for r in range(rows):
            eligible = (
                ids[r, :, None] * PAGE + torch.arange(PAGE, device="cuda")
            ).flatten()
            eligible = eligible[(eligible >= 0) & (eligible < visible[r])].long()
            got = selected[r][selected[r] >= 0].long()
            assert got.numel() == min(topk, eligible.numel())
            if not got.numel():
                continue
            assert torch.isin(got, eligible).all()
            threshold = logits[r, eligible].topk(topk).values[-1]
            assert (logits[r, got] >= threshold - 1e-4 * logits[r].abs().max()).all()

    check(run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = run()
    weights.mul_(0.7)
    # Same pointers, different candidate tables, including the partial tail.
    ids[0, :4] = torch.tensor([2, 3, 9, 10], device="cuda")
    graph.replay()
    check(selected)
    # Relocate whole PAGEs, as pool transfer/prefix copies do: both ratio-2
    # (one group) and ratio-1 (two groups) keep every group within its PAGE.
    move = torch.tensor([2, 0, 3, 1], device="cuda")
    values.copy_(values[move])
    scales.copy_(scales[move])
    table.copy_(move.argsort()[table.long()].int())
    graph.replay()
    check(selected)


@pytest.mark.parametrize("capacity", [1 << 16, 640])
def test_fp4_packed_candidate_source_takes_its_top_k_inside_its_picks(capacity):
    """A candidate-source layer keeping more blocks than its top-k takes that
    top-k over its picks (`top_k_within_candidates`): the same rows as the
    plane's whole-row top-k, and the same picks."""

    from atom.model_ops.deepseek_v41 import paged_scoring as scoring
    from atom.model_ops.fp4_mqa_ragged_metadata import Fp4MqaRaggedMetadata

    torch.manual_seed(7)
    pages, per_page = 8, 128
    _, _, units = _pool(pages, per_page)
    for t in (units.values, units.scales):
        t.copy_(torch.randint(0, 256, t.shape, dtype=torch.uint8, device="cuda"))
    units.scales.clamp_(120, 132)
    tables = torch.tensor(
        [[2, 0, 3, 1], [5, 7, 4, 6]], dtype=torch.int32, device="cuda"
    )
    seen = [300, 301, 302, 511, 512, 0, 0]
    starts = torch.tensor([0, 3, 5], dtype=torch.int32, device="cuda")
    visible = torch.tensor(seen, dtype=torch.int32, device="cuda")
    rows = visible.numel()
    query = scoring.quantize_query_fp4(
        torch.randn(rows, HEADS, DIM, device="cuda").bfloat16(), _rope(),
        torch.randint(0, 1 << 16, (rows,), device="cuda"),
    )  # fmt: skip
    weights = torch.rand(rows, HEADS, device="cuda").bfloat16()
    ragged = Fp4MqaRaggedMetadata(starts, 3, tables, per_page // PAGE)
    workspace = _packed_workspace(capacity)
    packed = _plan_step(workspace, seen)

    def score(packed):
        return scoring.score_topk_quantized(
            query, weights, units, None, visible, topk=24,
            weight_scale=(HEADS * DIM) ** -0.5, ragged=ragged, block_size=PAGE,
            candidate_count=32, workspace=workspace if packed else None,
            packed=packed,
        )  # fmt: skip

    want, got = score(None), score(packed)
    assert torch.equal(got[0], want[0])
    assert torch.equal(got[1], want[1])
    # It took the compacted top-k, on the workspace's plane.
    assert int(workspace._candidate_lengths[0]) >= 0


@pytest.mark.parametrize("levels", [0, 3])
def test_top_k_within_candidates_selects_what_the_whole_row_does(levels):
    """Packed rows of mixed lengths (a padding row included); with `levels`,
    scores on a few values so the k-th score ties across blocks."""
    from aiter.ops.topk import top_k_per_row_decode

    from atom.model_ops.deepseek_v41.indexer import (
        pick_candidate_blocks_packed,
        top_k_within_candidates,
    )

    torch.manual_seed(11)
    seen = [1, 7, 8, 9, 300, 1000, 4095, 4096, 0]
    k, keep, block = 64, 128, PAGE
    width = max(seen)
    row_blocks = [-(-s // block) for s in seen]

    def offsets(sizes):
        return torch.tensor(
            [sum(sizes[:i]) for i in range(len(sizes))],
            dtype=torch.int32,
            device="cuda",
        )

    starts, block_starts = offsets(seen), offsets(row_blocks)
    ends = torch.tensor(seen, dtype=torch.int32, device="cuda")
    logits = torch.randn(sum(seen), device="cuda")
    if levels:
        logits = torch.round(logits * levels) / levels
    maxima = torch.empty(sum(row_blocks), device="cuda")
    rows = len(seen)
    chosen = torch.empty(rows, keep, dtype=torch.int32, device="cuda")
    pick_candidate_blocks_packed(
        logits, starts, maxima, block_starts, ends, block, chosen,
        -(-width // block) * block,
    )  # fmt: skip
    got = torch.empty(rows, k, dtype=torch.int32, device="cuda")
    plane = torch.full((rows, keep * block), float("nan"), device="cuda")
    lengths = torch.full((rows,), -7, dtype=torch.int32, device="cuda")
    top_k_within_candidates(logits, starts, ends, chosen, block, got, k, plane, lengths)
    want = torch.empty_like(got)
    top_k_per_row_decode(
        logits, 1, ends, want, rows, 0, 1, k=k, stable=True,
        row_starts=starts, plane_width=width,
    )  # fmt: skip
    assert torch.equal(got, want)
