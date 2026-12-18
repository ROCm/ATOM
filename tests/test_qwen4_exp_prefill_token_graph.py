# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Qwen3.8-Flash-Next (qwen4_exp) prefill token graphs: the deployments the
attention builder records them for and the dummy prefill a bucket is recorded
on; and the rows the two host-data regions -- the QSA core and the PLE -- run
on a prefill padded to a bucket, against the same prefill unpadded.

The builder and the layers are made with ``__new__`` or stand-ins holding only
what each method reads, so no device is needed: on a host without a usable
AITER (the CPU job) every test runs against its stand-ins. The model module
needs the GPU stack, so its pieces are read from source."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

BUDGET = 4096
H, D = 3, 4  # query heads, head dim


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            qsa=load("atom.model_ops.qwen4_exp.qsa_attention"),
            attn=load("atom.model_ops.attentions.qwen4_exp_attn"),
        )


# ---------------------------------------------------------------- builder --


def _builder(m, dp=1, tp=1, sp=1, pcp=1, mrope=False):
    cls = m.attn.Qwen4ExpMetadataBuilder
    builder = cls.__new__(cls)
    runner = SimpleNamespace(
        config=SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_size=dp),
            tensor_parallel_size=tp,
            sequence_parallel_size=sp,
            prefill_context_parallel_size=pcp,
            max_num_batched_tokens=BUDGET,
        ),
        forward_vars={
            "positions": SimpleNamespace(gpu=torch.arange(1, BUDGET + 1)),
            "input_ids": SimpleNamespace(gpu=torch.arange(1, BUDGET + 1)),
        },
        use_mrope=mrope,
    )
    if mrope:
        plane = torch.arange(1, 3 * BUDGET + 1)
        runner.plane = plane
        runner._mrope_positions_view = lambda n: plane.as_strided((3, n), (n, 1))
    builder.model_runner = runner
    return builder


@pytest.mark.parametrize(
    "deployment, enabled",
    [
        ({}, True),
        ({"dp": 2}, False),
        ({"tp": 2}, False),
        ({"sp": 2}, False),
        ({"pcp": 2}, False),
    ],
)
def test_token_graphs_are_recorded_on_one_rank_of_one(m, deployment, enabled):
    assert _builder(m, **deployment).supports_token_graph is enabled


@pytest.mark.parametrize("tokens", [1, 256, BUDGET])
def test_a_bucket_records_on_a_dummy_prefill_of_its_height(m, tokens):
    builder = _builder(m)
    attn_metadata, context = builder.build_for_token_graph_capture(tokens)

    assert context.is_prefill and context.is_dummy_run
    assert (context.scheduled_bs, context.running_bs) == (1, 1)
    assert (context.scheduled_tokens, context.running_tokens) == (tokens, tokens)
    assert (attn_metadata.max_seqlen_q, attn_metadata.max_seqlen_k) == (tokens, tokens)
    # No per-request metadata: every region runs its profiling path.
    assert attn_metadata.gdn_metadata is None
    assert attn_metadata.qsa_metadata is None
    assert attn_metadata.ple_metadata is None
    # The recording reads the persistent buffers a live step fills, legal.
    var = builder.model_runner.forward_vars
    assert context.positions.data_ptr() == var["positions"].gpu.data_ptr()
    assert context.positions.shape == (tokens,) and not context.positions.any()
    assert not var["input_ids"].gpu[:tokens].any()
    assert var["input_ids"].gpu[tokens:].all()


def test_an_mrope_model_records_on_its_position_plane(m):
    builder = _builder(m, mrope=True)
    _, context = builder.build_for_token_graph_capture(256)

    plane = builder.model_runner.plane
    assert context.positions.shape == (3, 256)
    assert context.positions.data_ptr() == plane.data_ptr()
    assert not context.positions.any() and plane[3 * 256 :].all()


@pytest.mark.parametrize("tokens", [0, BUDGET + 1])
def test_a_bucket_outside_the_token_budget_is_refused(m, tokens):
    message = f"bucket {tokens} is outside \\(0, max_num_batched_tokens={BUDGET}]"
    with pytest.raises(ValueError, match=message):
        _builder(m).build_for_token_graph_capture(tokens)


# --------------------------------------------------------------- QSA core --


def _step(monkeypatch, m, is_prefill, live=None):
    """Make the forward context a step whose QSA metadata covers ``live``
    rows (None: no QSA metadata)."""
    qsa = None if live is None else SimpleNamespace(slot_mapping=torch.arange(live))
    step = SimpleNamespace(
        attn_metadata=SimpleNamespace(qsa_metadata=qsa),
        context=SimpleNamespace(is_prefill=is_prefill),
    )
    monkeypatch.setattr(m.qsa, "get_forward_context", lambda: step)


@pytest.mark.parametrize(
    "is_prefill, live, expected",
    [
        (True, 5, 5),  # a prefill padded to the 8-row bucket
        (True, 8, 8),  # an eager prefill: its metadata covers every row
        (False, 5, 8),  # a decode's metadata spans its own padded batch
        (True, None, 8),  # a profiling or capture pass
    ],
)
def test_the_qsa_core_counts_the_rows_its_metadata_covers(
    monkeypatch, m, is_prefill, live, expected
):
    _step(monkeypatch, m, is_prefill, live)
    assert m.qsa.live_prefill_rows(8) == expected


def _core_inputs(rows, mrope):
    torch.manual_seed(0)
    query = torch.randn(rows, H, D)
    key, value = torch.randn(rows, 1, D), torch.randn(rows, 1, D)
    hidden = torch.randn(rows, 2 * D)
    positions = torch.arange(3 * rows).view(3, rows) if mrope else torch.arange(rows)
    return query, key, value, hidden, positions


class _RecordingCore:
    """A layer whose `_core_rows` -- the cache writes, selection and attention
    -- is a per-row function of its inputs, recording what it was handed."""

    def __init__(self):
        self.calls = []

    def _core_rows(self, query, key, value, hidden_states, positions, rows=None):
        self.calls.append((query, key, value, hidden_states, positions, rows))
        return query * 2 + key


@pytest.mark.parametrize("mrope", [False, True])
def test_a_padded_prefill_runs_its_scheduled_rows_through_the_qsa_core(
    monkeypatch, m, mrope
):
    """The bucket's leading rows give what the unpadded prefill gives; the
    pad rows are zero, and the kernels never see them."""
    live, bucket = 5, 8
    padded = _core_inputs(bucket, mrope)
    unpadded = tuple(t[..., :live] if t is padded[4] else t[:live] for t in padded)

    _step(monkeypatch, m, True, live)
    layer = _RecordingCore()
    out = m.qsa.Qwen4ExpAttention._core(layer, *padded)
    (call,) = layer.calls
    assert [t.shape[0] for t in call[:4]] == [live] * 4
    assert call[4].shape[-1] == live

    eager = _RecordingCore()
    _step(monkeypatch, m, True, live)
    reference = m.qsa.Qwen4ExpAttention._core(eager, *unpadded)
    assert out.shape == (bucket, H, D)
    torch.testing.assert_close(out[:live], reference)
    assert not out[live:].any()


def test_an_unpadded_forward_hands_the_qsa_core_every_row(monkeypatch, m):
    inputs = _core_inputs(8, mrope=False)
    for is_prefill, live in ((True, 8), (False, 5), (True, None)):
        _step(monkeypatch, m, is_prefill, live)
        layer = _RecordingCore()
        out = m.qsa.Qwen4ExpAttention._core(layer, *inputs)
        (call,) = layer.calls
        assert all(a is b for a, b in zip(call[:5], inputs))
        assert out.shape[0] == 8


# -------------------------------------------------------------------- PLE --


@pytest.mark.parametrize(
    "context, expected",
    [
        (SimpleNamespace(is_prefill=True, scheduled_tokens=5), 5),
        (SimpleNamespace(is_prefill=True, scheduled_tokens=8), 8),
        (SimpleNamespace(is_prefill=False, scheduled_tokens=5), 8),
        (SimpleNamespace(is_prefill=True, scheduled_tokens=0), 8),
        (None, 8),
    ],
)
def test_the_ple_counts_the_scheduled_rows_of_a_padded_prefill(m, context, expected):
    assert m.qsa.live_prefill_tokens(context, 8) == expected


_MODEL = Path(__file__).parents[1] / "atom/models/qwen4_exp.py"


def _model_source(*names):
    """Top-level definitions of the model module, which needs the GPU stack
    to import, parsed from its source."""
    tree = ast.parse(_MODEL.read_text())
    found = {}
    defs = (ast.FunctionDef, ast.ClassDef)
    for node in ast.walk(tree):
        if isinstance(node, defs) and node.name in names and node.name not in found:
            found[node.name] = node
    assert set(found) == set(names)
    return [found[n] for n in names]


def _ple_step(monkeypatch, m, metadata, is_prefill=True, scheduled=0):
    """Make the forward context a step with ``metadata`` as its PLE metadata."""
    step = SimpleNamespace(
        attn_metadata=SimpleNamespace(ple_metadata=metadata),
        context=SimpleNamespace(is_prefill=is_prefill, scheduled_tokens=scheduled),
    )
    monkeypatch.setattr(m.qsa, "get_forward_context", lambda: step)


class _RecordingPle:
    """A PLE whose stateful path is a per-row function of its inputs."""

    def __init__(self):
        self.calls = []

    def forward_with_state(self, hidden_states, input_ids, metadata):
        self.calls.append((hidden_states, input_ids.reshape(-1), metadata))
        return hidden_states * 3 + input_ids.reshape(-1, 1)


def test_a_padded_prefill_runs_its_scheduled_rows_through_the_ple(monkeypatch, m):
    live, bucket = 5, 8
    hidden = torch.randn(bucket, 2 * D)
    ids = torch.arange(bucket)
    metadata = object()

    def run(rows_hidden, rows_ids):
        _ple_step(monkeypatch, m, metadata, scheduled=live)
        ple = _RecordingPle()
        return m.qsa.live_ple_delta(ple, rows_hidden, rows_ids), ple.calls

    out, (call,) = run(hidden, ids)
    assert call[0].shape[0] == call[1].shape[0] == live and call[2] is metadata
    reference, _ = run(hidden[:live], ids[:live])
    assert out.shape == hidden.shape
    torch.testing.assert_close(out[:live], reference)
    assert not out[live:].any()

    # A decode, and an eager prefill, hand it every row.
    for is_prefill, scheduled in ((False, live), (True, bucket)):
        _ple_step(monkeypatch, m, metadata, is_prefill, scheduled)
        ple = _RecordingPle()
        assert m.qsa.live_ple_delta(ple, hidden, ids).shape == hidden.shape
        assert ple.calls[0][0].shape[0] == bucket


def test_a_forward_without_ple_metadata_takes_the_profiling_path(monkeypatch, m):
    _ple_step(monkeypatch, m, None)
    ple = _RecordingPle()
    assert m.qsa.live_ple_delta(ple, torch.randn(8, 2 * D), torch.arange(8)) is None
    assert not ple.calls


# ---------------------------------------------------------- QSA forward --


class _ForwardLayer:
    """A QSA layer whose projections are identities around a spied `_core`."""

    num_heads, num_kv_heads, head_dim = H, 1, D
    q_size, kv_size = H * D, D
    rotary_emb = None

    def __init__(self):
        self.cores = []

    def qkv_proj(self, hidden_states):
        rows = hidden_states.shape[0]
        return (
            torch.arange(rows * (2 * self.q_size + 2 * self.kv_size))
            .view(rows, -1)
            .float()
        )

    def qk_norm(self, q, k):
        return q, k

    def o_proj(self, x):
        return x

    def _core(self, query, key, value, hidden_states, positions, rows=None):
        self.cores.append((query, key, value, hidden_states, positions, rows))
        return torch.ones_like(query)


@pytest.mark.parametrize("rows", [None, "shard"])
def test_the_qsa_forward_runs_its_core_through_the_eager_region(monkeypatch, m, rows):
    """`forward` hands `_core` its query, key and value: through
    `_qsa_core_region` (a token graph's break) on an unsharded forward,
    directly on a sequence-parallel one, whose sharding the region does not
    take."""
    monkeypatch.setattr(m.qsa, "qsa_apply_mrope", lambda rope, pos, q, k: (q, k))
    monkeypatch.setattr(m.qsa, "is_per_token_fp8_linear", lambda proj: False)
    monkeypatch.setattr(m.qsa, "sigmoid_mul", lambda x, gate: x)
    regions = []
    region = m.qsa._qsa_core_region

    def spy(*args):
        regions.append(args)
        return region(*args)

    monkeypatch.setattr(m.qsa, "_qsa_core_region", spy)
    layer = _ForwardLayer()
    hidden, positions = torch.randn(8, 2 * D), torch.arange(8)
    out = m.qsa.Qwen4ExpAttention.forward(layer, positions, hidden, rows=rows)

    (core,) = layer.cores
    assert len(regions) == (rows is None)
    assert core[5] == rows and core[3] is hidden and core[4] is positions
    assert core[0].shape == (8, H, D) and core[1].shape == core[2].shape == (8, 1, D)
    assert torch.equal(out, torch.ones(8, H * D))


# ------------------------------------------------------------------ model --


def _calls(node):
    return {ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}


def test_the_decoder_layer_adds_the_ple_through_its_eager_region():
    """The model module needs the GPU stack to import, so its wiring is read
    from source: `_apply_ple` adds `_ple_region`, which runs `_ple_delta`,
    which takes the live rows through `live_ple_delta` (tested above)."""
    apply, delta, region = _model_source("_apply_ple", "_ple_delta", "_ple_region")
    assert ast.unparse(apply.body[-1]) == (
        "return hidden_states + _ple_region(self, hidden_states, input_ids)"
    )
    assert "layer._ple_delta" in _calls(region)
    assert "live_ple_delta" in _calls(delta)


def test_the_model_records_its_prefill_buckets_apart_from_its_decode_ones():
    """A prefill bucket and a decode one can hold the same token count, and
    the regions branch on the phase."""
    (model,) = _model_source("Qwen4ExpModel")
    assert "token_graph(per_phase=True)" in map(ast.unparse, model.decorator_list)


def test_the_host_data_layers_are_eager_regions():
    regions = _model_source("_ple_region")
    assert "eager_region()" in map(ast.unparse, regions[0].decorator_list)
    qsa = Path(__file__).parents[1] / "atom/model_ops/qwen4_exp/qsa_attention.py"
    tree = ast.parse(qsa.read_text())
    (core,) = [n for n in tree.body if getattr(n, "name", None) == "_qsa_core_region"]
    assert "eager_region()" in map(ast.unparse, core.decorator_list)
