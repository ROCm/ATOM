# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DCP's FP4 prefill rows scored into a plane held for the server's life
(`LogitsWorkspace.for_any_width`) instead of one allocated per call: the
same bands, launches and selections, only another home for the logits."""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import gpu_stack_missing, importable, stubbed_aiter

try:  # a GPU AITER build; else the rows' AITER imports are faked (CPU CI)
    from atom.model_ops.fp4_mqa_ragged_metadata import Fp4MqaRaggedMetadata
    from atom.model_ops.indexer import rows as rows_module
except ImportError:
    if importable("aiter"):  # an AITER build without what the rows import
        pytest.skip("this AITER lacks the indexer rows' ops", allow_module_level=True)
    with stubbed_aiter("aiter.ops", "aiter.ops.flydsl"):
        from atom.model_ops.fp4_mqa_ragged_metadata import Fp4MqaRaggedMetadata
        from atom.model_ops.indexer import rows as rows_module

from atom.model_ops import sparse_indexer_chunk as chunk
from atom.model_ops.sparse_indexer_chunk import LogitsWorkspace
from atom.utils import envs


def _covers(bands, first, end):
    starts = [b for b, _ in bands]
    stops = [e for _, e in bands]
    return (
        (not bands or (starts[0] == first and stops[-1] == end))
        and starts[1:] == stops[:-1]
        and all(b < e for b, e in bands)
    )


def test_dcp_fp4_prefill_plane_keeps_every_rank_s_launches(monkeypatch):
    """Every rank's bands and their OPUS launch bounds, at every width up to
    the model length, are the ones it has without the plane, and each band's
    view fits it."""
    monkeypatch.setattr(chunk, "_BUFFER_DESCRIPTOR_LIMIT_BYTES", 40_000)
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.opus.pa_mqa_logits_mxfp4",
        SimpleNamespace(
            mqa_logits_mxfp4_config=lambda device, **bounds: SimpleNamespace(
                block_table_width=1, bounds=bounds
            ),
            mqa_logits_mxfp4_schedule=None,
        ),
    )
    world, rows, max_len, page = 8, 300, 2000, 64
    plane = LogitsWorkspace.for_any_width(-(-rows // world), max_len, "cpu")
    sequences = Fp4MqaRaggedMetadata(
        torch.tensor([0, 100, rows], dtype=torch.int32),
        200,
        torch.zeros(2, -(-max_len // page), dtype=torch.int32),
    )
    ends = torch.ones(rows, dtype=torch.int32)
    for width in [*range(1, max_len + 1, 37), max_len]:
        for rank in range(world):
            split = rows_module.RowSplit.of(rows, rank, world)
            held, fresh = (
                rows_module.fp4_rows(
                    ends,
                    width,
                    workspace,
                    sequences,
                    heads=64,
                    page_size=page,
                    layout=rows_module.MFMA,
                    split=split,
                )
                for workspace in (plane, None)
            )
            assert held.bands == fresh.bands
            assert _covers(held.bands, split.first, split.end)
            assert [b["cfg"].bounds for b in held.fp4_bands] == [
                b["cfg"].bounds for b in fresh.fp4_bands
            ]
            assert held.workspace is plane and fresh.workspace is None
            for first, end in held.bands:
                assert plane.logits(end - first, width).shape == (end - first, width)


@pytest.mark.parametrize(
    "switch, dcp, fp4, kpool, held",
    [
        (None, 8, True, 1, False),  # off by default
        ("0", 8, True, 1, False),
        ("1", 8, True, 1, True),
        ("1", 1, True, 1, False),  # no DCP: the decode plane serves
        ("1", 8, False, 1, False),  # FP8: the packed prefill plane serves
        ("1", 8, True, 4, False),  # a pooled indexer plans its own
    ],
)
def test_the_dcp_prefill_plane_is_held_only_when_asked(
    monkeypatch, switch, dcp, fp4, kpool, held
):
    """`ATOM_DCP_FP4_PREFILL_PLANE` holds the plane for DCP's FP4 prefill
    rows only, and nothing else changes while it is unset."""
    if switch is None:
        monkeypatch.delenv("ATOM_DCP_FP4_PREFILL_PLANE", raising=False)
    else:
        monkeypatch.setenv("ATOM_DCP_FP4_PREFILL_PLANE", switch)
    builder = SimpleNamespace(
        is_sparse=True, dcp_world_size=dcp, _indexer_fp4=fp4, index_kpool=kpool
    )
    assert bool(_builder_method("_holds_dcp_fp4_prefill_plane")(builder)) is held


def test_the_builder_sizes_the_plane_for_a_rank_s_rows_at_any_width():
    """16384 batched tokens under DCP8 (PCP 1): 2048 rows a rank, any width up
    to the model length; the plane holds every band each rank's rows need."""
    builder = SimpleNamespace(max_num_batched_tokens=16384, dcp_world_size=8)
    size = _builder_method("_dcp_fp4_prefill_plane_capacity")
    assert size(builder, 3000, 1) == chunk.paged_plane_capacity(2048, 3000)
    assert size(builder, 3000, 2) == chunk.paged_plane_capacity(1024, 3000)
    plane = LogitsWorkspace(size(builder, 3000, 1), "cpu")
    for width in (1, 2999, 3000):
        rows = plane.logits_rows(2048, width)
        assert plane.logits(rows, width).shape == (rows, width)


def _builder_method(name):
    """The MLA builder's method `name`, its production body, without importing
    the module (it imports aiter, whose Triton probe needs a GPU stack)."""
    path = "atom/model_ops/attentions/aiter_mla.py"
    tree = ast.parse((Path(__file__).parents[2] / path).read_text(encoding="utf-8"))
    (node,) = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    namespace = {
        "envs": envs,
        "cdiv": lambda a, b: -(-a // b),
        "paged_plane_capacity": chunk.paged_plane_capacity,
    }
    exec(  # noqa: S102 -- the real body, without the module's GPU imports
        compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), namespace
    )
    return namespace[name]


def _permute_scales(scale):
    n, h = scale.shape[:2]
    return (
        scale.reshape(n, h // 32, 32, 2, 2)
        .permute(0, 4, 2, 3, 1)
        .reshape(n, 2, 32, h // 16)
        .contiguous()
    )


def _same_live(a, b, ends, step=128):
    """`a` and `b` hold the same bits in every row's columns `[0, end)`."""
    cols = torch.arange(a.shape[1], device=a.device)
    for first in range(0, a.shape[0], step):
        live = cols[None, :] < ends[first : first + step, None]
        x = a[first : first + step].view(torch.int32)
        y = b[first : first + step].view(torch.int32)
        if not torch.equal(torch.where(live, x, 0), torch.where(live, y, 0)):
            return False
    return True


def _by_row(selected):
    """Each row's selection as a set: sorted ids."""
    return selected.sort(dim=1).values


def _picked(bands, out, ends):
    """Each row's selected logits, sorted, after checking every selected id
    is a live column (`[0, end)`): what a top-k over equal live logits must
    agree on, whichever of several equal values it takes."""
    picked = []
    for span, scores in bands:
        ids = out[span].long()
        assert bool(((ids >= 0) & (ids < ends[span, None].long())).all())
        picked.append(scores.gather(1, ids).sort(dim=1).values)
    return torch.cat(picked)


@pytest.mark.skipif(gpu_stack_missing() is not None, reason="ROCm GPU required")
@pytest.mark.parametrize("stable", [False, True], ids=["radix", "stable"])
@pytest.mark.parametrize("rank", [0, 7])
@pytest.mark.parametrize(
    "width",
    # one band; two (1664 + 384 rows: 2048 rows of 300K keys pass 2 GiB)
    [65536, 300_000],
)
def test_dcp_fp4_prefill_plane_scores_bit_identically(width, rank, stable):
    """A Kimi-K3.1 DCP8 prefill step's share -- 2048 of 16384 rows, the last
    at `width` keys -- scored with and without the plane: the bands' logits
    agree bit for bit over every row's keys, and so do the selections, also
    with the plane full of another step's logits."""
    from aiter.jit.utils.chip_info import get_gfx

    from atom.model_ops.indexer.query import quantize_query
    from atom.model_ops.indexer.score import score_topk

    if get_gfx() != "gfx950":
        pytest.skip("gfx950 OPUS layout")
    torch.manual_seed(564)
    dev, heads, page, step, world, topk = "cuda", 64, 64, 16384, 8, 2048
    pages = -(-width // page)
    q = torch.randn(step, heads, 128, device=dev).bfloat16()
    angles = torch.randn(step, 32)
    cos, sin = angles.cos().bfloat16().to(dev), angles.sin().bfloat16().to(dev)
    query = quantize_query(
        q,
        cos,
        sin,
        torch.arange(step, device=dev),
        64,
        fp4=True,
        layout=rows_module.MFMA,
    )
    kv = torch.randint(0, 256, (pages, page, 64), dtype=torch.uint8, device=dev)
    ks = torch.randint(122, 129, (pages, page, 4), dtype=torch.uint8, device=dev)
    cache = rows_module.IndexCache(
        kv.reshape(pages, page, 4, 16).permute(0, 2, 1, 3).contiguous(),
        _permute_scales(ks),
        page,
        rows_module.MFMA,
    )
    weights = torch.randn(step, heads, dtype=torch.bfloat16, device=dev)
    ends = torch.arange(width - step + 1, width + 1, dtype=torch.int32, device=dev)
    sequences = Fp4MqaRaggedMetadata(
        torch.tensor([0, step], dtype=torch.int32, device=dev),
        step,
        torch.arange(pages, dtype=torch.int32, device=dev)[None],
    )
    split = rows_module.RowSplit.of(step, rank, world)
    plane = LogitsWorkspace.for_any_width(-(-step // world), 1 << 20, dev)

    def run(workspace):
        rows = rows_module.fp4_rows(
            ends,
            width,
            workspace,
            sequences,
            heads=heads,
            page_size=page,
            layout=rows_module.MFMA,
            split=split,
        )
        bands = []
        out = torch.full((rows.out_rows, topk), -2, dtype=torch.int32, device=dev)
        score_topk(  # this rank's rows only, as the DCP exchange scores them
            query,
            weights,
            cache,
            rows._replace(split=rows.split._replace(world=1)),
            topk=topk,
            weight_scale=0.125,
            stable=stable,
            out=out,
            on_band=lambda scores, span: bands.append((span, scores.clone())),
        )
        torch.cuda.synchronize()
        return rows.bands, bands, out

    fresh_bands, fresh, fresh_out = run(None)
    assert len(fresh_bands) == (1 if width < 262_144 else 2)
    for stale in (float("nan"), 3.0e38):
        plane.logits(1, plane.capacity).fill_(stale)
        held_bands, held, held_out = run(plane)
        assert held_bands == fresh_bands
        for (span, a), (held_span, b) in zip(fresh, held):
            assert span == held_span
            assert _same_live(a, b, ends[span])
        # Bit-identical live logits give the same picked values. Which of
        # several equal values a radix top-k takes need not follow the logits
        # alone: on two gfx950 nodes a 300K-key band picked other ids with and
        # without the plane while every live logit matched.
        assert torch.equal(
            _picked(held, held_out, ends), _picked(fresh, fresh_out, ends)
        )
        if stable:  # ties go to the lower id, wherever the logits live
            assert torch.equal(held_out, fresh_out)
