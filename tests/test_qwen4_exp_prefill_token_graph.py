# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Qwen3.8-Flash-Next (qwen4_exp) prefill token graphs: the deployments the
attention builder records them for and the dummy prefill a bucket is recorded
on; and the rows the two host-data regions -- the QSA core and the PLE -- run
on a prefill padded to a bucket, against the same prefill unpadded.

The builder and the layers are made with ``__new__`` or stand-ins holding only
what each method reads, so no device is needed: on a host without a usable
AITER (the CPU job) every test runs against its stand-ins."""

import sys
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
            model=load("atom.models.qwen4_exp"),
            rg=load("atom.utils.region_graph"),
        )


# ---------------------------------------------------------------- builder --


def _config(dp=1, tp=1, sp=1, pcp=1):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=dp),
        tensor_parallel_size=tp,
        sequence_parallel_size=sp,
        prefill_context_parallel_size=pcp,
        max_num_batched_tokens=BUDGET,
    )


# Each deployment and whether it records prefill token graphs.
DEPLOYMENTS = [
    ({}, True),
    ({"dp": 2}, False),
    ({"tp": 2}, False),
    ({"sp": 2}, False),
    ({"pcp": 2}, False),
    ({"plugin": True}, False),
]


def _deploy(monkeypatch, m, plugin=False, **sizes):
    """The config of ``sizes``, under a plugin host when ``plugin``."""
    monkeypatch.setattr(m.qsa, "is_plugin_mode", lambda: plugin)
    return _config(**sizes)


def _builder(m, config=None, mrope=False):
    cls = m.attn.Qwen4ExpMetadataBuilder
    builder = cls.__new__(cls)
    runner = SimpleNamespace(
        config=config or _config(),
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


@pytest.mark.parametrize("deployment, enabled", DEPLOYMENTS)
def test_token_graphs_are_recorded_on_one_rank_of_one(
    monkeypatch, m, deployment, enabled
):
    config = _deploy(monkeypatch, m, **deployment)
    assert m.qsa.records_token_graphs(config) is enabled
    assert _builder(m, config).supports_token_graph is enabled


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


# ------------------------------------------------------- scheduled rows --


def _step(monkeypatch, m, context, **metadata):
    """Make the forward context a step of ``context`` (a namespace or None)
    with ``metadata`` as its attention metadata, for the QSA and model
    modules and for the shared scheduled-rows helper alike."""
    step = SimpleNamespace(attn_metadata=SimpleNamespace(**metadata), context=context)
    monkeypatch.setattr(m.qsa, "get_forward_context", lambda: step)
    monkeypatch.setattr(m.model, "get_forward_context", lambda: step)
    monkeypatch.setattr(m.rg.forward_context, "get_forward_context", lambda: step)


def _prefill(scheduled, is_prefill=True):
    return SimpleNamespace(is_prefill=is_prefill, scheduled_tokens=scheduled)


@pytest.mark.parametrize(
    "context, expected",
    [
        (_prefill(5), 5),  # a prefill padded to the 8-row bucket
        (_prefill(8), 8),  # an eager prefill: every row is scheduled
        (_prefill(5, is_prefill=False), 8),  # a decode spans its own padding
        (_prefill(0), 8),  # a capture context counts none
        (None, 8),  # off a step
    ],
)
def test_a_padded_prefill_counts_its_scheduled_rows(monkeypatch, m, context, expected):
    _step(monkeypatch, m, context)
    assert m.rg.scheduled_rows(8) == expected


def _buckets(monkeypatch, m, sizes):
    """Make ``sizes`` the recorded prefill buckets (`captured_sizes`)."""
    monkeypatch.setattr(m.rg.TokenGraph, "_sizes", {"prefill": sizes})


@pytest.mark.parametrize(
    "context, recording, compiling, expected",
    [
        (_prefill(8), False, False, False),  # an unpadded eager prefill
        (_prefill(5, is_prefill=False), False, False, False),  # an eager decode
        (_prefill(0), False, False, False),  # a capture's warmup forward
        (None, False, False, False),  # off a step (a plugin's profile run)
        (_prefill(5), False, False, True),  # a padded prefill run eagerly
        (_prefill(8), True, False, True),  # a recording
        (_prefill(8), False, True, True),  # a compiled forward keeps its trace
    ],
)
def test_only_a_recording_or_a_padded_prefill_takes_the_region(
    monkeypatch, m, context, recording, compiling, expected
):
    """`takes_region` is False exactly where `eager_region` and
    `on_scheduled_rows` would both just call the work on its arguments."""
    _step(monkeypatch, m, context)
    _buckets(monkeypatch, m, (4, 8))
    monkeypatch.setattr(m.rg, "_recordings", int(recording))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    assert m.rg.takes_region(8) is expected
    if not (recording or compiling):
        assert expected == (m.rg.scheduled_rows(8) != 8)


@pytest.mark.parametrize("sizes", [(), (4,)])
def test_rows_no_recorded_bucket_holds_are_never_padded(monkeypatch, m, sizes):
    """With no prefill bucket recorded (TP, DP, SP or PCP > 1, a plugin), or
    above the largest one, a step cannot be padded to one, so the step's
    context is not read: not even one that would count fewer rows."""
    _step(monkeypatch, m, None)
    monkeypatch.setattr(m.rg.forward_context, "get_forward_context", None)
    _buckets(monkeypatch, m, sizes)
    monkeypatch.setattr(m.rg, "_recordings", 0)
    assert m.rg.takes_region(8) is False


def test_a_recording_counts_while_it_runs(m):
    """`_record_segments` holds `_recordings` up for exactly its forward,
    also when the forward raises."""
    seen = []

    def forward():
        seen.append(m.rg._recordings)
        raise RuntimeError("stop")

    class Recorder:
        def __init__(self, pool):
            pass

        def begin(self):
            pass

        def abort(self):
            pass

    real = m.rg._Recorder
    m.rg._Recorder = Recorder
    try:
        with pytest.raises(RuntimeError, match="stop"):
            m.rg._record_segments(forward)
    finally:
        m.rg._Recorder = real
    assert seen == [1] and m.rg._recordings == 0


# --------------------------------------------------------------- QSA core --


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

    _step(monkeypatch, m, _prefill(live))
    layer = _RecordingCore()
    out = m.qsa.Qwen4ExpAttention._core(layer, *padded)
    (call,) = layer.calls
    assert [t.shape[0] for t in call[:4]] == [live] * 4
    assert call[4].shape[-1] == live

    eager = _RecordingCore()
    reference = m.qsa.Qwen4ExpAttention._core(eager, *unpadded)
    assert out.shape == (bucket, H, D)
    torch.testing.assert_close(out[:live], reference)
    assert not out[live:].any()


def test_an_unpadded_forward_hands_the_qsa_core_every_row(monkeypatch, m):
    """Uncut: the very tensors, as a forward that records nothing calls it."""
    inputs = _core_inputs(8, mrope=False)
    for context in (_prefill(8), _prefill(5, is_prefill=False), _prefill(0), None):
        _step(monkeypatch, m, context)
        layer = _RecordingCore()
        out = m.qsa.Qwen4ExpAttention._core(layer, *inputs)
        (call,) = layer.calls
        assert all(a is b for a, b in zip(call[:5], inputs))
        assert out.shape[0] == 8


# -------------------------------------------------------------------- PLE --


class _RecordingPle:
    """A PLE whose stateful path is a per-row function of its inputs."""

    def __init__(self):
        self.calls = []

    def forward_with_state(self, hidden_states, input_ids, metadata):
        self.calls.append((hidden_states, input_ids, metadata))
        return hidden_states * 3 + input_ids.reshape(-1, 1)


def test_a_padded_prefill_runs_its_scheduled_rows_through_the_ple(monkeypatch, m):
    live, bucket = 5, 8
    hidden = torch.randn(bucket, 2 * D)
    ids = torch.arange(bucket)
    metadata = object()

    def run(rows_hidden, rows_ids):
        _step(monkeypatch, m, _prefill(live), ple_metadata=metadata)
        ple = _RecordingPle()
        return m.qsa.live_ple_delta(ple, rows_hidden, rows_ids), ple.calls

    out, (call,) = run(hidden, ids)
    assert call[0].shape[0] == call[1].shape[0] == live and call[2] is metadata
    reference, _ = run(hidden[:live], ids[:live])
    assert out.shape == hidden.shape
    torch.testing.assert_close(out[:live], reference)
    assert not out[live:].any()

    # A decode, and an eager prefill, hand it every row: the very tensors.
    for context in (_prefill(live, is_prefill=False), _prefill(bucket)):
        _step(monkeypatch, m, context, ple_metadata=metadata)
        ple = _RecordingPle()
        assert m.qsa.live_ple_delta(ple, hidden, ids).shape == hidden.shape
        ((rows_hidden, rows_ids, _),) = ple.calls
        assert rows_hidden is hidden and rows_ids is ids


def test_a_forward_without_ple_metadata_takes_the_profiling_path(monkeypatch, m):
    _step(monkeypatch, m, _prefill(0), ple_metadata=None)
    ple = _RecordingPle()
    assert m.qsa.live_ple_delta(ple, torch.randn(8, 2 * D), torch.arange(8)) is None
    assert not ple.calls


# ---------------------------------------------------------- QSA forward --


class _ForwardLayer:
    """A QSA layer whose projections are identities around a spied `_core`."""

    num_heads, num_kv_heads, head_dim = H, 1, D
    q_size, kv_size = H * D, D
    rotary_emb = None
    is_gqa_prologue_fused = False

    def __init__(self, may_take_region=True):
        self.may_take_region = may_take_region
        self.cores = []
        self.direct = []
        self.selected = []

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

    def _core_rows(
        self,
        query,
        key,
        value,
        hidden_states,
        positions,
        rows=None,
        forward_context=None,
    ):
        self.direct.append((query, key, value, hidden_states, positions, rows))
        return torch.ones_like(query)

    def _core_selected_rows(
        self, query, key, value, hidden_states, positions, selected_rows
    ):
        self.selected.append((query, key, value, hidden_states, positions))
        return torch.ones(selected_rows.shape[0], *query.shape[1:])


# A sequence-parallel forward's sharding: its projections as the layer's own,
# the all-gather and reduce-scatter around them out of these tests.
_SHARD = SimpleNamespace(
    project_input=lambda proj, x: proj(x),
    project_scatter=lambda proj, x: proj(x),
)


def _qsa_forward_step(monkeypatch, m, step):
    """A ``step`` ("eager", "padded" or "recording") prefill of 8 rows with
    an 8-row bucket recorded, the QSA forward's kernels as identities and
    `_qsa_core_region` a spy; returns the spy's calls."""
    monkeypatch.setattr(m.qsa, "qsa_apply_mrope", lambda rope, pos, q, k: (q, k))
    monkeypatch.setattr(m.qsa, "is_per_token_fp8_linear", lambda proj: False)
    monkeypatch.setattr(m.qsa, "sigmoid_mul", lambda x, gate: x)
    _step(monkeypatch, m, _prefill(5 if step == "padded" else 8))
    _buckets(monkeypatch, m, (8,))
    monkeypatch.setattr(m.rg, "_recordings", int(step == "recording"))
    regions = []

    def spy(layer, *args):
        regions.append(args)
        return layer._core(*args)

    monkeypatch.setattr(m.qsa, "_qsa_core_region", spy)
    return regions


def _no_takes_region(monkeypatch, *modules):
    """Fail the test if a layer bound off token graphs asks `takes_region`."""

    def asked(rows):
        raise AssertionError("takes_region read on a layer that cannot record")

    for module in modules:
        monkeypatch.setattr(module, "takes_region", asked)


@pytest.mark.parametrize("rows", [None, _SHARD], ids=["None", "shard"])
@pytest.mark.parametrize("step", ["eager", "padded", "recording"])
def test_the_qsa_forward_takes_the_eager_region_only_when_it_must(
    monkeypatch, m, rows, step
):
    """A forward that records nothing and pads nothing (a TP1 prefill above
    the largest bucket or within it unpadded, an eager decode) calls
    `_core_rows` directly, as main did. A recording, or a prefill padded to
    a bucket, hands `_core` its query, key and value: through
    `_qsa_core_region` (a token graph's break) on an unsharded forward,
    directly on a sequence-parallel one, whose sharding the region does not
    take."""
    regions = _qsa_forward_step(monkeypatch, m, step)
    layer = _ForwardLayer()
    hidden, positions = torch.randn(8, 2 * D), torch.arange(8)
    out = m.qsa.Qwen4ExpAttention.forward(layer, positions, hidden, rows=rows)

    if step == "eager":
        assert not regions and not layer.cores
        (core,) = layer.direct
    else:
        assert not layer.direct
        assert len(regions) == (rows is None)
        (core,) = layer.cores
    assert core[5] == rows and core[3] is hidden and core[4] is positions
    assert core[0].shape == (8, H, D) and core[1].shape == core[2].shape == (8, 1, D)
    assert torch.equal(out, torch.ones(8, H * D))


def test_the_direct_qsa_core_matches_the_region_path_bit_for_bit(monkeypatch, m):
    """On an unpadded eager forward the direct call and the region path
    (`_qsa_core_region` -> `_core` -> `on_scheduled_rows`) hand `_core_rows`
    the very same tensors, so their outputs are identical."""
    _step(monkeypatch, m, _prefill(8))
    monkeypatch.setattr(m.rg, "_recorder", lambda: None)
    inputs = _core_inputs(8, mrope=True)
    direct, region = _RecordingCore(), _RecordingCore()
    out_direct = direct._core_rows(*inputs)
    region._core = lambda *a: m.qsa.Qwen4ExpAttention._core(region, *a)
    out_region = m.qsa._qsa_core_region(region, *inputs)
    (d,), (r,) = direct.calls, region.calls
    assert all(a is b for a, b in zip(d, r))
    assert torch.equal(out_direct, out_region)


@pytest.mark.parametrize("rows", [None, _SHARD], ids=["None", "shard"])
@pytest.mark.parametrize("step", ["eager", "padded", "recording"])
def test_a_qsa_layer_that_cannot_record_calls_its_core_directly(
    monkeypatch, m, rows, step
):
    """Bound off token graphs at load (TP, DP, SP or PCP > 1, a plugin
    host), the forward calls `_core_rows` without asking `takes_region`,
    whatever the step."""
    regions = _qsa_forward_step(monkeypatch, m, step)
    _no_takes_region(monkeypatch, m.qsa)
    layer = _ForwardLayer(may_take_region=False)
    hidden, positions = torch.randn(8, 2 * D), torch.arange(8)
    out = m.qsa.Qwen4ExpAttention.forward(layer, positions, hidden, rows=rows)

    assert not regions and not layer.cores
    (core,) = layer.direct
    assert core[5] == rows and core[3] is hidden and core[4] is positions
    assert torch.equal(out, torch.ones(8, H * D))


@pytest.mark.parametrize(
    "rows, is_fused, is_prefill, selected_rows, asks",
    [
        (None, True, False, None, True),
        (None, True, True, None, False),
        (_SHARD, True, False, None, False),
        (None, False, False, None, False),
        (None, True, False, torch.tensor([7]), False),
    ],
    ids=["fused", "fused-prefill", "row-cut", "never-fused", "selected-rows"],
)
def test_a_fused_decode_prologue_hands_its_query_to_the_core(
    monkeypatch, m, rows, is_fused, is_prefill, selected_rows, asks
):
    """When `_gqa_prologue` normed, rotated and stored a step (a decode with
    an FP8 KV cache), `forward` hands its query to `_core_rows` with no key,
    and runs neither the separate norm nor mRoPE. A prefill, a
    sequence-parallel row cut, the MTP draft's `selected_rows` (whose core
    stores the key) and a layer `bind_caches` did not fuse never ask for the
    prologue."""
    _qsa_forward_step(monkeypatch, m, "eager")
    metadata = object()
    _step(monkeypatch, m, _prefill(8, is_prefill=is_prefill), qsa_metadata=metadata)
    layer = _ForwardLayer(may_take_region=False)
    layer.is_gqa_prologue_fused = is_fused
    fused = torch.full((8, H, D), 3.0)
    asked = []
    hidden, positions = torch.randn(8, 2 * D), torch.arange(8)
    _, q_in, k_in, v_in = layer.qkv_proj(hidden).split(
        [layer.q_size, layer.q_size, layer.kv_size, layer.kv_size], -1
    )

    def prologue(q, k, value, prologue_positions, qsa):
        assert qsa is metadata and prologue_positions is positions
        # The projection's Q and K slices, and the value as heads.
        assert torch.equal(q, q_in) and torch.equal(k, k_in)
        assert torch.equal(value, v_in.view(8, 1, D))
        asked.append(q.shape[0])
        return fused

    def separate(*args):
        raise AssertionError("the separate norm / mRoPE ran")

    layer._gqa_prologue = prologue
    if asks:
        layer.qk_norm = separate
        monkeypatch.setattr(m.qsa, "qsa_apply_mrope", separate)
    m.qsa.Qwen4ExpAttention.forward(
        layer, positions, hidden, rows=rows, selected_rows=selected_rows
    )

    if selected_rows is not None:
        assert not layer.direct
        (core,) = layer.selected
    else:
        assert not layer.selected
        (core,) = layer.direct
    if asks:
        assert asked == [8]
        assert core[0] is fused and core[1] is None
    else:
        assert not asked
        assert core[1] is not None
    assert core[2].shape == (8, 1, D)


# ---------------------------------------------------------- PLE forward --


def _ple_layer(m, may_take_region=True):
    """A decoder layer holding a recording PLE, with the real `_ple_delta`."""
    layer = SimpleNamespace(may_take_region=may_take_region, ple=_RecordingPle())
    layer._ple_delta = lambda hidden_states, input_ids: (
        m.model.Qwen4ExpDecoderLayer._ple_delta(layer, hidden_states, input_ids)
    )
    return layer


def _ple_step(monkeypatch, m, step):
    """A ``step`` ("eager", "padded" or "recording") prefill of 8 rows with
    PLE metadata and an 8-row bucket recorded, and `_ple_region` wrapped in
    a spy; returns the metadata and the spy's calls."""
    metadata = object()
    live = 5 if step == "padded" else 8
    _step(monkeypatch, m, _prefill(live), ple_metadata=metadata)
    _buckets(monkeypatch, m, (8,))
    monkeypatch.setattr(m.rg, "_recordings", int(step == "recording"))
    regions = []
    region = m.model._ple_region

    def spy(layer, *args):
        regions.append(args)
        return region(layer, *args)

    monkeypatch.setattr(m.model, "_ple_region", spy)
    return metadata, regions


@pytest.mark.parametrize("step", ["eager", "padded", "recording"])
def test_the_decoder_layer_adds_the_ple_through_its_region_only_when_it_must(
    monkeypatch, m, step
):
    """`_apply_ple` on an unpadded eager step calls `forward_with_state`
    directly on its tensors, as main did; a recording or a padded prefill
    adds `_ple_region`, whose `_ple_delta` runs the scheduled rows
    (`live_ple_delta`) and leaves the pad rows as they were."""
    metadata, regions = _ple_step(monkeypatch, m, step)
    layer = _ple_layer(m)
    hidden, ids = torch.randn(8, 2 * D), torch.arange(8)
    out = m.model.Qwen4ExpDecoderLayer._apply_ple(layer, hidden, ids)

    ((rows_hidden, rows_ids, seen),) = layer.ple.calls
    assert seen is metadata
    live = 5 if step == "padded" else 8
    assert len(regions) == (step != "eager")
    if live == 8:
        assert rows_hidden is hidden and rows_ids is ids
    else:
        assert rows_hidden.shape[0] == rows_ids.shape[0] == live
    expected = hidden.clone()
    expected[:live] += hidden[:live] * 3 + ids[:live].reshape(-1, 1)
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("step", ["eager", "padded", "recording"])
def test_a_decoder_layer_that_cannot_record_runs_the_ple_directly(monkeypatch, m, step):
    """Bound off token graphs at load, `_apply_ple` runs `forward_with_state`
    on its tensors without asking `takes_region`, whatever the step."""
    metadata, regions = _ple_step(monkeypatch, m, step)
    _no_takes_region(monkeypatch, m.model)
    layer = _ple_layer(m, may_take_region=False)
    hidden, ids = torch.randn(8, 2 * D), torch.arange(8)
    out = m.model.Qwen4ExpDecoderLayer._apply_ple(layer, hidden, ids)

    assert not regions
    ((rows_hidden, rows_ids, seen),) = layer.ple.calls
    assert rows_hidden is hidden and rows_ids is ids and seen is metadata
    torch.testing.assert_close(out, hidden * 4 + ids.reshape(-1, 1))


class _ProfilingPle:
    """A PLE whose stateless path records the request starts and n-gram
    context it is handed; its stateful path must not run."""

    short_conv_dilation = 3
    ple_embedding = SimpleNamespace(eos_token_id=7)
    forward_with_state = None

    def __init__(self):
        self.calls = []

    def __call__(self, hidden_states, input_ids, starts, context):
        self.calls.append((starts.tolist(), context.tolist()))
        return torch.ones_like(hidden_states)


@pytest.mark.parametrize("may_take_region", [True, False])
def test_a_forward_without_ple_metadata_runs_the_profiling_ple(
    monkeypatch, m, may_take_region
):
    """A profiling or capture forward has no PLE metadata: the stateless PLE
    over every row, added to the hidden states."""
    _step(monkeypatch, m, _prefill(0), ple_metadata=None)
    _buckets(monkeypatch, m, (8,))
    monkeypatch.setattr(m.rg, "_recordings", 0)
    layer = _ple_layer(m, may_take_region)
    layer.ple = _ProfilingPle()
    hidden, ids = torch.randn(8, 2 * D), torch.arange(8)
    out = m.model.Qwen4ExpDecoderLayer._apply_ple(layer, hidden, ids)
    assert layer.ple.calls == [([0, 8], [[7, 7]])]
    torch.testing.assert_close(out, hidden + 1)


# --------------------------------------------------------- load binding --


def _stand_in(*args, **kwargs):
    return torch.nn.Identity()


@pytest.mark.parametrize("deployment, enabled", DEPLOYMENTS)
def test_the_qsa_layer_binds_at_load_whether_it_can_record(
    monkeypatch, m, deployment, enabled
):
    config = _deploy(monkeypatch, m, **deployment)
    for name in (
        "QKVGParallelLinear",
        "RowParallelLinear",
        "GemmaRMSNorm",
        "DualRMSNorm",
        "build_qwen4_exp_rope",
        "Qwen4ExpIndexer",
    ):
        monkeypatch.setattr(m.qsa, name, _stand_in)
    monkeypatch.setattr(m.qsa, "qsa_cache_formats", lambda c: ("bf16", "bf16"))
    monkeypatch.setattr(
        sys.modules["aiter.dist.parallel_state"],
        "get_tensor_model_parallel_world_size",
        lambda: 1,
        raising=False,
    )
    hf_config = SimpleNamespace(
        hidden_size=2 * D,
        num_attention_heads=H,
        num_key_value_heads=1,
        head_dim=D,
        indexer_head_dim=D,
        rms_norm_eps=1e-6,
        num_hidden_layers=2,
    )
    layer = m.qsa.Qwen4ExpAttention(hf_config, config)
    assert layer.may_take_region is enabled


@pytest.mark.parametrize("deployment, enabled", DEPLOYMENTS)
def test_the_decoder_layer_binds_at_load_whether_it_can_record(
    monkeypatch, m, deployment, enabled
):
    config = _deploy(monkeypatch, m, **deployment)
    config.max_num_seqs = 4
    config.hf_config = SimpleNamespace(
        ple_layer_ids=[1],
        hidden_size=2 * D,
        hc_count=4,
        hc_lowrank=1,
        rms_norm_eps=1e-6,
    )
    for name in (
        "Qwen4ExpPLELayer",
        "Qwen4ExpHyperConnection",
        "Qwen4ExpLinearAttention",
        "Qwen4ExpSparseMoeBlock",
    ):
        monkeypatch.setattr(m.model, name, _stand_in)
    monkeypatch.setattr(m.model, "get_tensor_model_parallel_world_size", lambda: 1)
    layer = m.model.Qwen4ExpDecoderLayer(config, "linear_attention")
    assert layer.ple is not None
    assert layer.may_take_region is enabled


# ------------------------------------------------------------------ model --


class _Recorder:
    """A recording in progress that runs each eager region it is handed."""

    def __init__(self):
        self.regions = []

    def eager(self, fn, args, kwargs, side, live):
        self.regions.append(fn.__name__)
        return fn(*args, **kwargs)


def test_the_host_data_work_runs_as_eager_regions(monkeypatch, m):
    """While a forward records, the QSA core and the PLE delta are handed to
    the recorder as breaks, which a replay runs again on the live step,
    rather than captured with the step recorded."""
    recorder = _Recorder()
    monkeypatch.setattr(m.rg, "_recorder", lambda: recorder)
    layer = SimpleNamespace(_core=lambda *a: "core", _ple_delta=lambda *a: "ple")
    assert m.qsa._qsa_core_region(layer, 1, 2, 3, 4, 5) == "core"
    assert m.model._ple_region(layer, 1, 2) == "ple"
    assert recorder.regions == ["_qsa_core_region", "_ple_region"]


def test_the_model_records_its_prefill_buckets_apart_from_its_decode_ones(
    monkeypatch, m
):
    """A prefill bucket and a decode one can hold the same token count, and
    the regions branch on the phase: the model's calls run as token graphs
    keyed per phase."""
    seen = []

    def run(owner, forward, args, kwargs, per_phase=False):
        seen.append(per_phase)

    monkeypatch.setattr(m.rg, "_run_token_graph", run)
    m.model.Qwen4ExpModel.__call__(SimpleNamespace(), "input_ids")
    assert seen == [True]
