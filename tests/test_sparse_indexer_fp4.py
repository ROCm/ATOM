# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The FP4 sparse indexer: the predicate, the ABI shapes, the KV pool and the
DCP query-row split. The FP8 default has to come out of all of it untouched.

The component cross-check against the bytes the production writer emits, the
DCP prefill staging and the writer adapter need the GPU stack:
`gpu.test_sparse_indexer_fp4`.
"""

from types import SimpleNamespace

import pytest
import torch
from sparse_indexer_fp4_helpers import expect_scale_row

from atom.model_ops import sparse_indexer_fp4
from atom.model_ops.attentions.mla_kv_pool import MlaKvPool
from atom.model_ops.sparse_indexer_chunk import qsplit_rows
from atom.model_ops.sparse_indexer_fp4 import (
    FP4_KV_BLOCK_SIZE,
    assert_fp4_indexer_supported,
    fp4_index_block_shapes,
    fp4_index_scale_rows,
    fp4_q_scale_shape,
    sparse_indexer_fp4_enabled,
)

# The DSA indexer geometry GLM-5.2 and DeepSeek-V3.2 share.
DSA = SimpleNamespace(index_topk=2048, index_n_heads=32, index_head_dim=128)

_BLOCK = FP4_KV_BLOCK_SIZE


def _pool(**overrides):
    args = {
        "layers": 2,
        "block_size": 64,
        "entry_dim": 576,
        "kv_dtype": torch.bfloat16,
        "index_layers": 3,
        "index_rows_per_block": 64,
        "index_dim": 144,
        "index_dtype": torch.uint8,
        "index_head_dim": 128,
    }
    args.update(overrides)
    return MlaKvPool(**args)


def test_predicate_is_structural_and_never_probes_the_chip_for_fp8(monkeypatch):
    monkeypatch.setattr(sparse_indexer_fp4, "_gfx", lambda: "gfx950")
    assert sparse_indexer_fp4_enabled("fp4", DSA)
    # An MTP draft: `_MTP_TYPE_MAP` rewrote its model_type but not its indexer,
    # and it shares the target's cache, so it must reach the target's verdict.
    assert sparse_indexer_fp4_enabled(
        "fp4", SimpleNamespace(model_type="deepseek_mtp", **vars(DSA))
    )

    monkeypatch.delattr(sparse_indexer_fp4, "_gfx")
    assert not sparse_indexer_fp4_enabled("fp8", DSA)
    assert not sparse_indexer_fp4_enabled(None, DSA)


@pytest.mark.parametrize(
    ("override", "gfx", "why"),
    [
        ({"index_topk": 0}, "gfx950", "no sparse indexer"),
        ({"index_head_dim": 64}, "gfx950", "index_head_dim is 64"),
        ({"index_n_heads": 24}, "gfx950", "index_n_heads is 24"),
        ({"index_kpool": 2}, "gfx950", "index_kpool is 2"),
        ({}, "gfx942", "gfx942"),
    ],
)
def test_predicate_falls_back_and_names_what_blocked_it(
    monkeypatch, caplog, override, gfx, why
):
    monkeypatch.setattr(sparse_indexer_fp4, "_gfx", lambda: gfx)
    config = SimpleNamespace(**{**vars(DSA), **override})
    assert not sparse_indexer_fp4_enabled("fp4", config)
    with caplog.at_level("WARNING", logger="atom"):
        assert not sparse_indexer_fp4_enabled("fp4", config, warn=True)
    assert why in caplog.text


def test_unsupported_fp4_requests_name_the_knob_that_blocked_them():
    def check(**overrides):
        assert_fp4_indexer_supported(
            **{
                "packed_writer": True,
                "prefill_context_parallel": False,
                **overrides,
            }
        )

    check()
    with pytest.raises(ValueError, match="fused QK/RoPE/cache"):
        check(packed_writer=False)
    # PCP's candidate exchange needs fp32 weights that the FP4 writer does not
    # produce, independently of the native custom op's side-effect-only ABI.
    with pytest.raises(ValueError, match="does not support PCP"):
        check(prefill_context_parallel=True)


def test_the_builder_compares_the_indexer_s_fp4_verdict_instead_of_setting_it():
    """The builder and `Indexer.__init__` answer the same predicate from the
    same two inputs, and the Indexer has already built `k_cache` from its answer
    by the time the builder reaches it. Assigning over it cannot fix a
    divergence -- the object is already built -- it only hides one, to surface
    later as a graph/eager dtype mismatch. Read off the source because reaching
    that line needs an allocated pool and a loaded model."""
    import ast
    import pathlib

    root = pathlib.Path(sparse_indexer_fp4.__file__).parent
    tree = ast.parse((root / "attentions" / "aiter_mla.py").read_text(encoding="utf-8"))
    overwrites = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Attribute)
        and target.attr == "_indexer_fp4"
        and isinstance(target.value, ast.Attribute)
        and target.value.attr == "indexer"
    ]
    assert not overwrites, f"builder overwrites the Indexer's verdict at {overwrites}"


def test_q_scale_shape_pads_the_m_tile_axis_to_one_dword():
    # H=32 is two M-tiles, still loaded as one dword of four scale bytes.
    assert fp4_q_scale_shape(7, 32, 128) == (7, 1, 4, 16, 4)
    assert fp4_q_scale_shape(7, 64, 128) == (7, 1, 4, 16, 4)
    assert fp4_q_scale_shape(7, 128, 128) == (7, 1, 4, 16, 8)


def test_index_field_narrows_under_fp4_without_adding_an_arena():
    fp8, fp4 = _pool(), _pool(index_fp4=True)
    assert len(fp8.field_groups) == len(fp4.field_groups) == 2
    assert [f.name for f in fp8.index_fields] == ["index"]
    assert [f.name for f in fp4.index_fields] == ["index", "index_scale"]
    assert fp8.entry_bytes == 2 * 64 * 576 * 2 + 3 * 64 * 144
    assert fp4.entry_bytes == 2 * 64 * 576 * 2 + 3 * (4 * 64 * 16) + 3 * (4 * 64)
    assert fp4.entry_bytes < fp8.entry_bytes

    fp8.allocate(3, "cpu")
    fp4.allocate(3, "cpu")
    assert fp8.layer("index", 0).shape == (3, 64, 144)
    data, scale = fp4.layer("index", 0), fp4.layer("index_scale", 0)
    assert data.shape == (3, 1, 4, 64, 16) and data.dtype is torch.uint8
    assert scale.shape == (3, 1, 4, 64) and scale.dtype is torch.uint8
    spans = [
        (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size())
        for t in (fp4.layer("kv", 0), data, scale)
    ]
    for i, lhs in enumerate(spans):
        for rhs in spans[i + 1 :]:
            assert lhs[1] <= rhs[0] or rhs[1] <= lhs[0]

    # The indexer rows per block are constrained, the KV block size is not.
    _pool(index_fp4=True, block_size=32, index_rows_per_block=64)
    with pytest.raises(ValueError, match="--block-size 64"):
        _pool(index_fp4=True, index_rows_per_block=32)


def test_scale_row_swizzle_matches_its_oracle():
    """The e8m0 row swizzle on CPU: a wrong one is silent, every index in bounds."""
    rows = torch.arange(_BLOCK)
    want = expect_scale_row(rows, _BLOCK)
    assert torch.equal(fp4_index_scale_rows(rows, _BLOCK), want)
    assert sorted(want.tolist()) == list(range(_BLOCK))

    with pytest.raises(ValueError, match="64-row blocks"):
        fp4_index_scale_rows(rows, 16)


def _qsplit_roundtrip(full_topk, world_size, sentinel=-7):
    """Replay what the DCP prefill path does to a selection, on one process.

    Modelled the way the path actually runs it: ONE buffer of
    ``world_size`` strides, each rank writing the rows it scored into its own
    slot, which is what the in-place all-gather makes the ranks agree on. The
    first ``num_rows`` rows are then the result. Everything else is filled with
    a sentinel, so a failure tells us whether an unwritten row leaked into the
    result rather than just that something moved.
    """
    num_rows, topk = full_topk.shape
    stride = qsplit_rows(num_rows, 0, world_size)[0]
    gathered = torch.full((stride * world_size, topk), sentinel, dtype=full_topk.dtype)
    for rank in range(world_size):
        rows_per_rank, slot_lo, row_lo, row_hi = qsplit_rows(num_rows, rank, world_size)
        assert rows_per_rank == stride
        gathered[slot_lo : slot_lo + (row_hi - row_lo)] = full_topk[row_lo:row_hi]
    return gathered[:num_rows]


@pytest.mark.parametrize("world_size", [4, 8])
@pytest.mark.parametrize(
    "num_rows",
    [
        4096,  # divides evenly
        4097,  # one row over -- the last rank carries a single row
        4095,  # one row under -- the last rank's tail is padding
        12,  # small but still even
        7,  # fewer rows than ranks at W=8, uneven at W=4
        3,  # fewer rows than ranks at both widths
        1,  # one row, every other rank is empty
    ],
)
def test_qsplit_reassembles_the_unsplit_selection_exactly(num_rows, world_size):
    """Reassembly must return the selection the unsplit path would.

    Splitting the QUERY rows leaves each rank scoring its rows against the whole
    key set, so its top-k is the global one; what remains between "scored" and
    "used" is the partition and the reassembly, which is what this pins.
    Compared element-wise against the unsplit tensor, not against a tolerance --
    there is no arithmetic here to be approximate about.

    The scorer under a restricted row range is the other half, and it needs a
    GPU: see `gpu.test_sparse_indexer_fp4`'s
    test_prefill_band_selects_as_the_whole_batch.
    """
    torch.manual_seed(num_rows * 100 + world_size)
    full = torch.randint(0, 1 << 20, (num_rows, 2048), dtype=torch.int32)
    out = _qsplit_roundtrip(full, world_size)
    assert out.shape == full.shape
    assert torch.equal(out, full)


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
@pytest.mark.parametrize("num_rows", [1, 3, 7, 12, 4095, 4096, 4097])
def test_qsplit_rows_partition_covers_every_row_once(num_rows, world_size):
    """Every row belongs to exactly one rank, and the padding is bounded.

    The reassembly above would also pass if two ranks claimed the same row and
    a third claimed none, as long as the concatenation happened to line up, so
    pin the partition itself: the slices tile [0, num_rows) in order, the
    stride is uniform, and the gathered payload exceeds num_rows by less than
    world_size rows (this is the padding the all-gather pays for).
    """
    seen = []
    strides = set()
    slots = []
    for rank in range(world_size):
        rows_per_rank, slot_lo, row_lo, row_hi = qsplit_rows(num_rows, rank, world_size)
        strides.add(rows_per_rank)
        assert row_lo <= row_hi <= num_rows
        assert row_hi - row_lo <= rows_per_rank
        # The slot is where the in-place all-gather reads this rank's input
        # from, so it must be the rank's OWN stride -- including for a rank
        # with no rows, whose clamped row range sits in a lower rank's slot.
        assert slot_lo == rank * rows_per_rank
        # A rank with rows scores at the head of its own slot; one without
        # rows has a clamped, empty range that must NOT be read as a slot.
        assert row_lo == row_hi or (
            row_lo == slot_lo and row_hi <= slot_lo + rows_per_rank
        )
        slots.append((slot_lo, slot_lo + rows_per_rank))
        seen.extend(range(row_lo, row_hi))
    assert seen == list(range(num_rows))
    assert len(strides) == 1
    stride = strides.pop()
    gathered_rows = stride * world_size
    assert num_rows <= gathered_rows < num_rows + world_size
    # The slots tile the gathered buffer exactly, in rank order: no two ranks
    # read from the same rows, and the last slot ends at the buffer's end.
    assert slots == [(r * stride, (r + 1) * stride) for r in range(world_size)]


def test_qsplit_degenerates_to_the_whole_range_without_dcp():
    """At dcp=1 the rank's slice is every row, i.e. the pre-DCP behaviour."""
    assert qsplit_rows(4096, 0, 1) == (4096, 0, 0, 4096)


def test_pool_abi_is_explicitly_opt_in():
    assert fp4_index_block_shapes(64, 128) == ((1, 4, 64, 16), (1, 4, 64))
    assert fp4_index_block_shapes(64, 128, layout="mfma") == ((4, 64, 16), (2, 32, 4))
    assert fp4_q_scale_shape(8, 32, 128, layout="mfma") == (8, 2, 32, 2)
    assert fp4_q_scale_shape(8, 64, 128, layout="mfma") == (8, 2, 32, 4)
    with pytest.raises(ValueError, match="Unsupported"):
        fp4_index_block_shapes(64, 128, layout="natural")
    with pytest.raises(ValueError, match="H=32/64"):
        fp4_q_scale_shape(8, 16, 128, layout="mfma")
