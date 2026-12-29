# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4 prefill on a step with no scheduled request: an idle DP rank's
dummy step writes nothing into the KV pool.

Its padding is laid out as one request of nonzero length on state slot 0, and
physical slot 0 is no spare slot: its rows are the pool's first KV blocks. The
window writes run here through `swa_write`'s pure-PyTorch reference, on planes
laid out by the real geometry, so no device is needed."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_ops.attentions.pool_layout.v4_pool_geometry import UnifiedPoolGeometry
from atom.utils.forward_context import AttnState

RATIOS = [0, 4, 128]
BLOCKS, SLOTS, WINDOW, RING = 64, 4, 8, 11
ROWS, H, D, ROPE = 2, 2, 16, 4  # an idle rank under TBO runs two padding tokens


@pytest.fixture(scope="module")
def load():
    with atom_without_aiter() as load:
        yield load


@pytest.fixture(scope="module")
def geometry():
    return UnifiedPoolGeometry(
        RATIOS,
        num_blocks=BLOCKS,
        num_slots=SLOTS,
        ring_slots=RING,
        block_size=256,
        arena_rows=6,
    )


def test_physical_slot_0_overlaps_the_first_kv_blocks(geometry):
    """Why a padding request may not write through slot 0: it lies in the KV
    blocks, and every slot a request can hold lies past them."""
    block_rows = BLOCKS * geometry.envelope_rows
    start, stop = geometry.slot_span(0)
    assert start == 0 and stop <= block_rows
    lowest = min(geometry.physical_slot(group) for group in range(SLOTS))
    assert geometry.slot_span(lowest)[0] >= block_rows


def _reference_swa_write(load):
    reference = load("atom.model_ops.v4_kernels.state_writes").swa_write_reference

    def swa_write(kv, positions, cu, slots, pool, window, width, **kw):
        if kw.get("pool_rope") is None:
            return reference(kv, positions, cu, slots, pool, window, width)
        for name, plane in (("k_packed", pool), ("k_rope", kw["pool_rope"])):
            rows = kw[name].view(kw[name].shape[0], -1)
            reference(rows, positions, cu, slots, plane, window, width)

    return swa_write


def _forward_context(geometry, requests):
    """A prefill of ``ROWS`` tokens: ``requests`` of them scheduled (0: an idle
    rank's padding), at position 0 on, the rest of the layout as V4's builder
    stages it. The scheduled request holds pool slot 0."""
    slot = geometry.physical_slot(0) if requests else 0
    metadata = SimpleNamespace(
        state=AttnState.PREFILL_NATIVE,
        cu_seqlens_q=torch.tensor([0, ROWS], dtype=torch.int32),
        max_seqlen_q=ROWS,
        state_slot_out=torch.tensor([slot], dtype=torch.int32),
        kv_indices_extend=None,
        kv_indptr_extend=None,
        **{
            f"kv_{kind}_prefix_{region}": None
            for kind in ("indices", "indptr")
            for region in ("swa", "csa", "hca")
        },
    )
    context = SimpleNamespace(is_dummy_run=False, scheduled_bs=requests, running_bs=1)
    return SimpleNamespace(context=context, attn_metadata=metadata)


def _planes(geometry, fp8):
    widths = (D - ROPE, ROPE) if fp8 else (D,)
    return [torch.zeros(geometry.plane_rows, width) for width in widths]


def _written_rows(planes):
    return torch.cat(planes, 1).ne(0).any(1).nonzero().flatten().tolist()


def _positions(requests):
    # The builder zeroes the positions past the scheduled tokens.
    return torch.arange(ROWS) if requests else torch.zeros(ROWS, dtype=torch.long)


def _expected_rows(geometry, layer, requests):
    """Plane rows of the scheduled request's window, none on an idle rank."""
    if not requests:
        return []
    window = geometry.window_params(RATIOS[layer])
    slot = geometry.physical_slot(0)
    return sorted(
        geometry.absolute_row(layer, window.index(slot, pos)) for pos in range(ROWS)
    )


def _run_target_attention(monkeypatch, load, geometry, layer, fp8, requests):
    """One target layer's prefill attention: its planes, and its output, which
    is the attention kernel's own (all ones here)."""
    model = load("atom.models.deepseek_v4")
    fc = _forward_context(geometry, requests)
    monkeypatch.delenv("ATOM_V4_BYPASS_ATTN", raising=False)
    monkeypatch.setattr(model, "get_forward_context", lambda: fc)
    monkeypatch.setattr(
        model, "sparse_attn_v4_paged_2src", lambda *a, **k: torch.ones(ROWS, H, D)
    )
    monkeypatch.setattr(model, "swa_write", _reference_swa_write(load))
    planes = _planes(geometry, fp8)
    views = [plane[geometry.layer_base_row(layer) :] for plane in planes]
    q = torch.ones(ROWS, H, D)
    qkn = (
        model.QKNormRopeOut(
            q_packed=q,
            q_rope=q,
            k_packed=torch.ones(ROWS, 1, D - ROPE),
            k_rope=torch.ones(ROWS, 1, ROPE),
        )
        if fp8
        else model.QKNormRopeOut(q_sa=q, kv=torch.ones(ROWS, D))
    )
    attn = SimpleNamespace(
        n_local_heads=H,
        head_dim=D,
        compress_ratio=RATIOS[layer],
        _join_compressors=lambda: None,
        indexer=None,
        skip_topk=True,
        unified_kv=None,
        unified_kv_rope=None,
        attn_sink=None,
        softmax_scale=1.0,
        layer_name="test",
        swa_plane=views[0],
        swa_plane_rope=views[1] if fp8 else None,
        swa_window=geometry.window_params(RATIOS[layer]),
        window_size=WINDOW,
        kv_fp8=fp8,
    )

    out = model.DeepseekV4Attention._sparse_attention(attn, qkn, _positions(requests))

    assert torch.equal(out, torch.ones(ROWS, H * D))
    return planes


@pytest.mark.parametrize("requests", [0, 1], ids=["idle", "scheduled"])
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
@pytest.mark.parametrize("layer", range(len(RATIOS)), ids=["dense", "csa", "hca"])
def test_target_attention(monkeypatch, load, geometry, layer, fp8, requests):
    model = load("atom.models.deepseek_v4")
    monkeypatch.setattr(model, "_pcp_active", lambda: False)
    planes = _run_target_attention(monkeypatch, load, geometry, layer, fp8, requests)
    assert _written_rows(planes) == _expected_rows(geometry, layer, requests)


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_an_idle_rank_still_joins_the_pcp_gather(monkeypatch, load, geometry, fp8):
    """Its peers wait in that all-gather: only the write is skipped."""
    model = load("atom.models.deepseek_v4")
    gathers = []

    def gather(tensors, world_size):
        gathers.append(world_size)
        return tensors

    monkeypatch.setattr(model, "_pcp_active", lambda: True)
    monkeypatch.setattr(model, "get_pcp_world_size", lambda: 2)
    monkeypatch.setattr(model, "tbo_on_comm", lambda fn, *args: fn(*args))
    monkeypatch.setattr(model, "pcp_allgather_rerange_many", gather)
    planes = _run_target_attention(monkeypatch, load, geometry, 0, fp8, 0)
    assert gathers == [2]
    assert _written_rows(planes) == []


@pytest.mark.parametrize("requests", [0, 1], ids=["idle", "scheduled"])
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_dspark_context(monkeypatch, load, geometry, fp8, requests):
    dspark = load("atom.models.deepseek_v4_dspark")
    forward_context = load("atom.utils.forward_context")
    fc = _forward_context(geometry, requests)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: fc)
    monkeypatch.setattr(dspark, "swa_write", _reference_swa_write(load))
    dtype = torch.uint8 if fp8 else torch.bfloat16
    nope, rope = dspark.V4_DIM_QK_PACKED, dspark.V4_DIM_ROPE
    widths = (nope, rope) if fp8 else (D,)
    planes = [torch.zeros(geometry.plane_rows, width, dtype=dtype) for width in widths]
    layer = SimpleNamespace(
        attn=SimpleNamespace(
            swa_plane=planes[0],
            swa_plane_rope=planes[1] if fp8 else None,
            swa_window=geometry.window_params(RATIOS[0]),
            layer_name="test",
        ),
        write_per_batch=WINDOW,
    )
    rows = tuple(torch.ones(ROWS, width, dtype=dtype) for width in widths)

    dspark.DSparkLayer.write_context_kv_rows(layer, rows, _positions(requests))

    assert _written_rows(planes) == _expected_rows(geometry, 0, requests)
