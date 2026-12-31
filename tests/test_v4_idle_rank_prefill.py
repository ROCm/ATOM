# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4 prefill on a step with no scheduled request: an idle DP rank's
dummy step writes nothing into the KV pool.

Its padding is laid out as one request of nonzero length on state slot 0, and
physical slot 0 is no spare slot: its rows are the pool's first KV blocks. What
keeps them is each padding token's batch id, -1, which the window write masks as
a decode's does. The writes run here through `swa_write`'s pure-PyTorch
reference, on planes laid out by the real geometry, so no device is needed; the
kernel against that reference is in tests/gpu/test_swa_write_ring.py."""

import ast
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter, stubbed_external_modules

import atom
from atom.model_ops.attentions.pool_layout.v4_pool_geometry import UnifiedPoolGeometry
from atom.utils.forward_context import AttnState

COMPRESS_RATIOS = [0, 4, 128]
NUM_BLOCKS, NUM_SLOTS, RING_SLOTS, WINDOW_SIZE = 64, 4, 11, 8
NUM_TOKENS = 2  # an idle rank under TBO runs two padding tokens
N_LOCAL_HEADS, HEAD_DIM, ROPE_HEAD_DIM = 2, 16, 4

idle_or_scheduled = pytest.mark.parametrize(
    "scheduled_bs", [0, 1], ids=["idle", "scheduled"]
)
kv_dtypes = pytest.mark.parametrize("kv_fp8", [False, True], ids=["bf16", "fp8"])


@pytest.fixture(scope="module")
def load():
    """The import function of `atom_without_aiter`, with a whole DSpark module.

    `deepseek_v4_dspark` imports without AITER too, less its layer's names, and
    `atom_without_aiter` keeps what an earlier test file imported. A copy
    imported that way makes room here for one under the stand-ins; afterwards
    `patch` puts it back in `sys.modules`, and `atom_without_aiter` on the
    `atom.models` package."""
    with atom_without_aiter() as load, pytest.MonkeyPatch.context() as patch:
        dspark = load("atom.models.deepseek_v4_dspark")
        if not dspark._ATOM_V4_AVAILABLE:
            patch.delitem(sys.modules, dspark.__name__)
        yield load


@pytest.fixture(scope="module")
def geometry():
    return UnifiedPoolGeometry(
        COMPRESS_RATIOS,
        num_blocks=NUM_BLOCKS,
        num_slots=NUM_SLOTS,
        ring_slots=RING_SLOTS,
        block_size=256,
        arena_rows=6,
    )


def test_physical_slot_0_overlaps_the_first_kv_blocks(geometry):
    """Why a padding request may not write through slot 0: it lies in the KV
    blocks, and every slot a request can hold lies past them."""
    block_rows = NUM_BLOCKS * geometry.envelope_rows
    start, stop = geometry.slot_span(0)
    assert start == 0 and stop <= block_rows
    lowest = min(geometry.physical_slot(group) for group in range(NUM_SLOTS))
    assert geometry.slot_span(lowest)[0] >= block_rows


# ---- where the -1 comes from: the step's and a micro-batch's query layout


def _builder(load, prefixes):
    """V4's builder over the query layout's host buffers alone."""
    cls = load(
        "atom.model_ops.attentions.deepseek_v4_attn"
    ).DeepseekV4AttentionMetadataBuilder
    builder = cls.__new__(cls)
    group = SimpleNamespace(check_writable=lambda: None, set_counts=lambda counts: None)
    builder.model_runner = SimpleNamespace(
        forward_vars={
            prefix + name: SimpleNamespace(np=np.full(8, 7, dtype=np.int32))
            for prefix in prefixes
            for name in ("cu_seqlens_q", "batch_id_per_q_token")
        }
        | {"positions": SimpleNamespace(np=np.zeros(8, dtype=np.int64))},
        h2d_groups={
            name: group
            for name in ("early", "token_inputs", "ub0_metadata", "ub1_metadata")
        },
    )
    return builder


def _batch(scheduled_bs):
    return SimpleNamespace(
        total_seqs_num=scheduled_bs,
        total_seqs_num_prefill=scheduled_bs,
        num_scheduled_tokens=np.full(scheduled_bs, NUM_TOKENS, dtype=np.int32),
        num_spec_step=0,
        is_mixed=False,
        is_dummy_run=False,
    )


def _query_layout(monkeypatch, load, scheduled_bs, running_tokens):
    """The `cu_seqlens_q` and `batch_id_per_q_token` that `prepare_model` stages
    for a prefill of ``scheduled_bs`` requests, none on an idle rank."""
    module = load("atom.model_engine.model_runner")
    builder = _builder(load, [""])
    builder.step_needs_eager = lambda batch: False
    builder.consumes_device_verdict = lambda *args: False
    builder.settles_spec_status = lambda *args: False
    builder.take_spec_status = lambda processor: None
    mode = SimpleNamespace(
        sync=None,
        is_prefill=True,
        running_bs=1,
        running_tokens=running_tokens,
        decode_ubatch_slices=None,
        max_seqlen_q=1,
    )
    monkeypatch.setattr(module, "ForwardMode", SimpleNamespace(decide=lambda **_: mode))
    runner = object.__new__(module.ModelRunner)
    runner.config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1),
        enable_tbo=False,
        enable_tbo_decode=False,
        enable_dwdp=False,
    )
    runner.enforce_eager = True
    runner.capture_sizes_np = np.array([], np.int64)
    runner.running_tokens_per_dp_rank = np.zeros(1, np.int64)
    runner.tbo_decode_graphs = False
    runner.attn_metadata_builder = builder
    runner.h2d_groups = builder.model_runner.h2d_groups
    runner.tokenID_processor = SimpleNamespace(
        prepare_input_ids=lambda *args, **kwargs: None
    )
    runner._dspark_apply_q_bucket = lambda batch: None
    runner._local_tbo_eligibility = lambda batch: (False, False, 0, 0)
    runner._producer_graph_shapes = lambda: None
    runner._cut_ubatches = lambda mode, batch: mode
    runner.prepare_sample = lambda *args: (None, None, None, True, False)
    runner.prepare_inputs = lambda *args, **kwargs: None

    runner.prepare_model(_batch(scheduled_bs))

    forward_vars = builder.model_runner.forward_vars
    return (
        forward_vars["cu_seqlens_q"].np[:2],
        forward_vars["batch_id_per_q_token"].np[:running_tokens],
    )


@idle_or_scheduled
def test_the_step_numbers_padding_tokens_minus_one(monkeypatch, load, scheduled_bs):
    """An idle rank's padding keeps the span of the request it is laid out as,
    and belongs to none."""
    cu_seqlens_q, batch_ids = _query_layout(
        monkeypatch, load, scheduled_bs, NUM_TOKENS + 1
    )
    if scheduled_bs:
        assert cu_seqlens_q.tolist() == [0, NUM_TOKENS]
        assert batch_ids.tolist() == [0] * NUM_TOKENS + [-1]
    else:
        assert cu_seqlens_q.tolist() == [0, NUM_TOKENS + 1]
        assert batch_ids.tolist() == [-1] * (NUM_TOKENS + 1)


def test_v41_lays_out_no_padding(load):
    """Its padding stays zero long, so the step is not told it is padding."""
    backend = load("atom.model_ops.attentions.deepseek_v41.backend")
    builder = object.__new__(backend.DeepseekV41MetadataBuilder)
    lengths, is_padding = builder.query_lengths(_batch(0), True, NUM_TOKENS)
    assert lengths.tolist() == [] and is_padding is False


@idle_or_scheduled
def test_each_micro_batch_numbers_padding_tokens_minus_one(load, scheduled_bs):
    builder_class = load("atom.model_ops.attentions.backends").CommonAttentionBuilder
    splitting = load("atom.utils.tbo.ubatch_splitting")
    builder = _builder(load, ["", "ub0_", "ub1_"])
    builder._stage_prefill_batch = lambda *args: None
    batch = _batch(scheduled_bs)
    batch.context_lens = batch.num_scheduled_tokens
    batch.block_tables = [[0]] * scheduled_bs
    forward_vars = builder.model_runner.forward_vars
    forward_vars["cu_seqlens_q"].np[:2] = 0, NUM_TOKENS
    slices = splitting.cut_prefill_ubatches(
        scheduled_bs, batch.num_scheduled_tokens, NUM_TOKENS
    )
    ubatches = builder_class._prefill_ubatches(builder, batch, slices, None)

    builder_class.stage_ubatch_prefill(
        builder, batch, SimpleNamespace(), ubatches, None
    )

    for i in range(2):  # one token each
        assert forward_vars[f"ub{i}_cu_seqlens_q"].np[:2].tolist() == [0, 1]
        assert forward_vars[f"ub{i}_batch_id_per_q_token"].np[0] == scheduled_bs - 1


@idle_or_scheduled
@pytest.mark.parametrize("rank", [0, 1])
def test_pcp_keeps_the_whole_map_for_the_window_write(
    monkeypatch, load, rank, scheduled_bs
):
    """The builder hands the window write the step's map. PCP then cuts the
    queries' to this rank's rows, but the write runs on every rank's, gathered
    and padded, and keeps the whole."""
    attn_module = load("atom.model_ops.attentions.deepseek_v4_attn")
    monkeypatch.setattr(attn_module, "get_pcp_world_size", lambda: 2)
    monkeypatch.setattr(attn_module, "get_pcp_rank", lambda: rank)
    builder = _builder(load, [])
    builder._indexer_fp4 = False
    for name in (
        "_build_paged_prefill_meta",
        "_stage_prefill_index_keys",
        "_attach_v4_index_rows",
    ):
        setattr(builder, name, lambda *args, **kwargs: None)
    scheduled, running = scheduled_bs * NUM_TOKENS, NUM_TOKENS + 1
    batch_ids = torch.full((running,), -1, dtype=torch.int32)
    batch_ids[:scheduled] = 0
    metadata = SimpleNamespace(
        state=AttnState.PREFILL_NATIVE, n_committed_csa_per_seq_cpu=None
    )
    builder._attach_v4_per_fwd_meta(
        metadata, batch_ids, None, scheduled_bs, scheduled, running_tokens=running
    )
    assert metadata.swa_batch_ids is batch_ids

    builder._apply_pcp_reindex(
        metadata,
        torch.arange(running),
        scheduled_bs,
        1,
        scheduled,
        running,
        np.arange(scheduled_bs + 1) * NUM_TOKENS,
        cu_q_per_seq_gpu=None,
        block_tables_gpu=None,
    )

    whole = [0] * scheduled + [-1] * (running + 1 - scheduled)
    assert metadata.swa_batch_ids.tolist() == whole
    assert metadata.batch_id_per_q_token.tolist() == whole[rank::2]


def _count_sets(function, field):
    """How often ``function`` assigns ``<metadata>.<field>``."""
    return sum(
        isinstance(target, ast.Attribute) and target.attr == field
        for node in ast.walk(function)
        if isinstance(node, ast.Assign)
        for target in node.targets
    )


def test_whoever_sets_the_batch_ids_sets_the_window_write_s():
    """Every window write but a mixed step's fused one reads `swa_batch_ids`, None
    until it is set: each function of V4's, its plugin bridges' too, that gives a
    step's metadata `batch_id_per_q_token` gives it both, as many times. The
    assignments are counted, not the branches they are on."""
    setters, missing = [], []
    for path in sorted(Path(atom.__file__).parent.rglob("*.py")):
        name = path.as_posix()
        if "deepseek_v4" not in name or "deepseek_v41" in name:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.FunctionDef):
                continue
            count = _count_sets(node, "batch_id_per_q_token")
            if not count:
                continue
            setters.append(node.name)
            if _count_sets(node, "swa_batch_ids") < count:
                missing.append(f"{path.name}:{node.name}")
    assert setters and not missing, missing


def test_a_sglang_capture_bucket_narrows_the_window_write_s_map(load):
    with stubbed_external_modules(("sglang",)):
        module = load("atom.plugin.sglang.runtime.forward_context")
    batch_ids = torch.arange(4, dtype=torch.int32)
    metadata = SimpleNamespace(batch_id_per_q_token=batch_ids, swa_batch_ids=batch_ids)
    narrowed = module._slice_v4_graph_metadata_for_capture(metadata, num_tokens=2, bs=2)
    assert narrowed.batch_id_per_q_token.tolist() == [0, 1]
    assert narrowed.swa_batch_ids.tolist() == [0, 1]


# ---- the writes, at their call sites


def _reference_swa_write(load):
    reference = load("atom.model_ops.v4_kernels.state_writes").swa_write_reference

    def swa_write(
        kv,
        positions,
        cu_seqlens_q,
        state_slot_per_seq,
        pool,
        window,
        write_per_batch,
        *,
        batch_id_per_q_token,
        k_packed=None,
        k_rope=None,
        pool_rope=None,
        prefix="",
    ):
        planes = [(kv, pool)]
        if pool_rope is not None:
            planes = [(k_packed, pool), (k_rope, pool_rope)]
        for rows, plane in planes:
            rows = rows.view(rows.shape[0], -1)
            reference(
                rows,
                positions,
                cu_seqlens_q,
                state_slot_per_seq,
                plane,
                window,
                write_per_batch,
                batch_id_per_q_token=batch_id_per_q_token,
            )

    return swa_write


def _stage(monkeypatch, load, geometry, step, scheduled_bs):
    """A prefill of ``scheduled_bs`` requests into the step's buffers, in place:
    one request of ``NUM_TOKENS`` tokens, on pool slot 0 from position 0 on, or
    as many padding tokens on an idle rank."""
    fc, positions = step
    metadata = fc.attn_metadata
    cu_seqlens_q, batch_ids = _query_layout(monkeypatch, load, scheduled_bs, NUM_TOKENS)
    metadata.cu_seqlens_q.copy_(torch.from_numpy(cu_seqlens_q))
    metadata.swa_batch_ids.copy_(torch.from_numpy(batch_ids))
    metadata.state_slot_out.fill_(geometry.physical_slot(0) if scheduled_bs else 0)
    positions.copy_(torch.arange(NUM_TOKENS) * scheduled_bs)


def _step(monkeypatch, load, geometry, scheduled_bs):
    """The step's forward context and positions."""
    batch_ids = torch.empty(NUM_TOKENS, dtype=torch.int32)
    metadata = SimpleNamespace(
        state=AttnState.PREFILL_NATIVE,
        cu_seqlens_q=torch.empty(2, dtype=torch.int32),
        max_seqlen_q=NUM_TOKENS,
        state_slot_out=torch.empty(1, dtype=torch.int32),
        batch_id_per_q_token=batch_ids,
        swa_batch_ids=batch_ids,
        kv_indices_extend=None,
        kv_indptr_extend=None,
        kv_indices_prefix_swa=None,
        kv_indptr_prefix_swa=None,
        kv_indices_prefix_csa=None,
        kv_indptr_prefix_csa=None,
        kv_indices_prefix_hca=None,
        kv_indptr_prefix_hca=None,
    )
    context = SimpleNamespace(
        is_dummy_run=False, scheduled_bs=scheduled_bs, running_bs=1
    )
    step = (
        SimpleNamespace(context=context, attn_metadata=metadata),
        torch.empty(NUM_TOKENS, dtype=torch.long),
    )
    _stage(monkeypatch, load, geometry, step, scheduled_bs)
    return step


def _written_rows(planes):
    return torch.cat(planes, 1).ne(0).any(1).nonzero().flatten().tolist()


def _expected_rows(geometry, layer, scheduled_bs):
    """Plane rows of the scheduled request's window, none on an idle rank."""
    if not scheduled_bs:
        return []
    window = geometry.window_params(COMPRESS_RATIOS[layer])
    slot = geometry.physical_slot(0)
    return sorted(
        geometry.absolute_row(layer, window.index(slot, pos))
        for pos in range(NUM_TOKENS)
    )


def _run_target_attention(
    monkeypatch, load, geometry, step, layer, kv_fp8, swa_write, num_tokens=NUM_TOKENS
):
    """One target layer's prefill attention over ``num_tokens`` queries: its planes.
    Its output is the attention kernel's own (all ones here)."""
    model = load("atom.models.deepseek_v4")
    fc, positions = step
    monkeypatch.delenv("ATOM_V4_BYPASS_ATTN", raising=False)
    monkeypatch.setattr(model, "get_forward_context", lambda: fc)
    monkeypatch.setattr(
        model,
        "sparse_attn_v4_paged_2src",
        lambda *args, **kwargs: torch.ones(num_tokens, N_LOCAL_HEADS, HEAD_DIM),
    )
    monkeypatch.setattr(model, "swa_write", swa_write)
    dims = (HEAD_DIM - ROPE_HEAD_DIM, ROPE_HEAD_DIM) if kv_fp8 else (HEAD_DIM,)
    planes = [torch.zeros(geometry.plane_rows, dim) for dim in dims]
    views = [plane[geometry.layer_base_row(layer) :] for plane in planes]
    query = torch.ones(num_tokens, N_LOCAL_HEADS, HEAD_DIM)
    qkn = (
        model.QKNormRopeOut(
            q_packed=query,
            q_rope=query,
            k_packed=torch.ones(num_tokens, 1, HEAD_DIM - ROPE_HEAD_DIM),
            k_rope=torch.ones(num_tokens, 1, ROPE_HEAD_DIM),
        )
        if kv_fp8
        else model.QKNormRopeOut(q_sa=query, kv=torch.ones(num_tokens, HEAD_DIM))
    )
    attn = SimpleNamespace(
        n_local_heads=N_LOCAL_HEADS,
        head_dim=HEAD_DIM,
        compress_ratio=COMPRESS_RATIOS[layer],
        _join_compressors=lambda: None,
        indexer=None,
        skip_topk=True,
        unified_kv=None,
        unified_kv_rope=None,
        attn_sink=None,
        softmax_scale=1.0,
        layer_name="test",
        swa_plane=views[0],
        swa_plane_rope=views[1] if kv_fp8 else None,
        swa_window=geometry.window_params(COMPRESS_RATIOS[layer]),
        window_size=WINDOW_SIZE,
        kv_fp8=kv_fp8,
    )

    out = model.DeepseekV4Attention._sparse_attention(attn, qkn, positions[:num_tokens])

    assert torch.equal(out, torch.ones(num_tokens, N_LOCAL_HEADS * HEAD_DIM))
    return planes


def _run_dspark_context(monkeypatch, load, geometry, step, kv_fp8, swa_write):
    """One DSpark stage's context write: its planes."""
    dspark = load("atom.models.deepseek_v4_dspark")
    forward_context = load("atom.utils.forward_context")
    fc, positions = step
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: fc)
    monkeypatch.setattr(dspark, "swa_write", swa_write)
    dtype = torch.uint8 if kv_fp8 else torch.bfloat16
    fp8_dims = (dspark.V4_DIM_QK_PACKED, dspark.V4_DIM_ROPE)
    dims = fp8_dims if kv_fp8 else (HEAD_DIM,)
    planes = [torch.zeros(geometry.plane_rows, dim, dtype=dtype) for dim in dims]
    layer = SimpleNamespace(
        attn=SimpleNamespace(
            swa_plane=planes[0],
            swa_plane_rope=planes[1] if kv_fp8 else None,
            swa_window=geometry.window_params(COMPRESS_RATIOS[0]),
            layer_name="test",
        ),
        write_per_batch=WINDOW_SIZE,
    )
    rows = tuple(torch.ones(NUM_TOKENS, dim, dtype=dtype) for dim in dims)

    dspark.DSparkLayer.write_context_kv_rows(layer, rows, positions)

    return planes


@idle_or_scheduled
@kv_dtypes
@pytest.mark.parametrize(
    "layer", range(len(COMPRESS_RATIOS)), ids=["dense", "csa", "hca"]
)
def test_target_attention(monkeypatch, load, geometry, layer, kv_fp8, scheduled_bs):
    model = load("atom.models.deepseek_v4")
    monkeypatch.setattr(model, "_pcp_active", lambda: False)
    step = _step(monkeypatch, load, geometry, scheduled_bs)
    planes = _run_target_attention(
        monkeypatch, load, geometry, step, layer, kv_fp8, _reference_swa_write(load)
    )
    assert _written_rows(planes) == _expected_rows(geometry, layer, scheduled_bs)


@kv_dtypes
def test_a_map_past_the_rows_changes_nothing(monkeypatch, load, geometry, kv_fp8):
    """SGLang's V4 attention runs a padded step's real rows and leaves the map at
    the padded length."""
    model = load("atom.models.deepseek_v4")
    monkeypatch.setattr(model, "_pcp_active", lambda: False)
    step = _step(monkeypatch, load, geometry, 1)
    metadata = step[0].attn_metadata
    metadata.swa_batch_ids = torch.nn.functional.pad(
        metadata.swa_batch_ids, (0, 3), value=-1
    )
    planes = _run_target_attention(
        monkeypatch, load, geometry, step, 0, kv_fp8, _reference_swa_write(load)
    )
    assert _written_rows(planes) == _expected_rows(geometry, 0, 1)


@idle_or_scheduled
@kv_dtypes
def test_pcp_gathers_on_every_rank_and_masks_the_gathered_rows(
    monkeypatch, load, geometry, kv_fp8, scheduled_bs
):
    """The write is masked by the gathered rows' map: this rank's own is shorter.
    Serving has no idle rank here today, since `llm_engine` refuses PCP with DP
    attention. That case holds the order for when it does: its peers would wait
    in the all-gather, so skipping the write must not skip the gather."""
    model = load("atom.models.deepseek_v4")
    fc, positions = step = _step(monkeypatch, load, geometry, scheduled_bs)
    fc.attn_metadata.batch_id_per_q_token = fc.attn_metadata.swa_batch_ids[::2]
    gathers = []

    def gather(tensors, world_size):
        gathers.append(world_size)
        *rows, _ = tensors
        return [*(torch.cat([row] * world_size) for row in rows), positions]

    monkeypatch.setattr(model, "_pcp_active", lambda: True)
    monkeypatch.setattr(model, "get_pcp_world_size", lambda: 2)
    monkeypatch.setattr(model, "tbo_on_comm", lambda fn, *args: fn(*args))
    monkeypatch.setattr(model, "pcp_allgather_rerange_many", gather)
    planes = _run_target_attention(
        monkeypatch,
        load,
        geometry,
        step,
        0,
        kv_fp8,
        _reference_swa_write(load),
        num_tokens=NUM_TOKENS // 2,
    )
    assert gathers == [2]
    assert _written_rows(planes) == _expected_rows(geometry, 0, scheduled_bs)


@idle_or_scheduled
@kv_dtypes
def test_dspark_context(monkeypatch, load, geometry, kv_fp8, scheduled_bs):
    step = _step(monkeypatch, load, geometry, scheduled_bs)
    planes = _run_dspark_context(
        monkeypatch, load, geometry, step, kv_fp8, _reference_swa_write(load)
    )
    assert _written_rows(planes) == _expected_rows(geometry, 0, scheduled_bs)


@kv_dtypes
@pytest.mark.parametrize("site", ["target", "dspark"])
def test_a_write_recorded_with_a_request_writes_nothing_on_an_idle_rank(
    monkeypatch, load, geometry, site, kv_fp8
):
    """A graph records the launches of a step with a request and replays them on
    whatever the buffers hold; no Python of the step runs again. So the same
    calls, on the same tensors, must write nothing once an idle rank's step is
    staged into them, and the request's rows once a request is again."""
    model = load("atom.models.deepseek_v4")
    monkeypatch.setattr(model, "_pcp_active", lambda: False)
    swa_write, recorded = _reference_swa_write(load), []

    def record(*args, **kwargs):
        recorded.append(partial(swa_write, *args, **kwargs))
        recorded[-1]()

    step = _step(monkeypatch, load, geometry, 1)
    planes = (
        _run_target_attention(monkeypatch, load, geometry, step, 0, kv_fp8, record)
        if site == "target"
        else _run_dspark_context(monkeypatch, load, geometry, step, kv_fp8, record)
    )
    assert len(recorded) == 1
    for scheduled_bs in (0, 1):
        for plane in planes:
            plane.zero_()
        _stage(monkeypatch, load, geometry, step, scheduled_bs)
        recorded[0]()
        assert _written_rows(planes) == _expected_rows(geometry, 0, scheduled_bs)
