# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""How the SGLang plugin wires aiter's FlyDSL GDN prefill front, without aiter.

A GDN layer decides when it is built whether it may run the front. The layers
of an extend share one schedule, taken from the scheduler's host lengths and
built by the first layer aiter accepts. `GatedDeltaNet.forward` reaches the
front through `prefill_front` and then skips the recurrence's q/k norm. aiter's
entry points are stand-ins here; tests/gpu/test_gdn_prefill_front.py compares
the kernel with the Triton conv on gfx942.
"""

import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

LENGTHS = (3, 5)
T = sum(LENGTHS)
HK, HV, D = 8, 24, 2  # per rank at TP2
CONV_DIM = (2 * HK + HV) * D
SLOTS = 4


@pytest.fixture(scope="module")
def gdn():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            native=load("atom.model_ops.attention_gdn"),
            plugin=load("atom.plugin.sglang.attention_backend.attention_gdn"),
            front=load("atom.model_ops.fla_ops.gdn_prefill_front"),
            flydsl=load("atom.model_ops.fla_ops.gdn_flydsl"),
        )


class _Aiter:
    """aiter's front entry points, recording their calls."""

    def __init__(self):
        self.accepts = True
        self.asked = []
        self.built = []
        self.launched = []

    def supported(self, qkv, weight, conv_state, hk, hv, *, qkvz_layout):
        self.asked.append((hk, hv, qkvz_layout))
        return self.accepts

    def build(self, lengths, *, query_start_loc, block_sizes):
        self.built.append((lengths, query_start_loc, block_sizes))
        return SimpleNamespace(lengths=lengths)

    def launch(
        self,
        qkv,
        weight,
        conv_state,
        write_slots,
        has_initial_state,
        query_start_loc,
        hk,
        hv,
        metadata,
        *,
        qkvz_layout,
        cache_indices_in,
    ):
        self.launched.append(
            SimpleNamespace(
                write_slots=write_slots,
                read_slots=cache_indices_in,
                has_initial_state=has_initial_state,
                query_start_loc=query_start_loc,
                metadata=metadata,
                qkvz_layout=qkvz_layout,
            )
        )
        q = torch.ones(1, qkv.shape[0], hk, D)
        return q, 2 * q, torch.full((1, qkv.shape[0], hv, D), 3.0)


@pytest.fixture
def aiter(gdn, monkeypatch):
    fake = _Aiter()
    monkeypatch.setattr(gdn.front, "gdn_prefill_front_supported", fake.supported)
    monkeypatch.setattr(gdn.front, "build_causal_conv_prefill_metadata", fake.build)
    monkeypatch.setattr(gdn.front, "flydsl_gdn_prefill_front", fake.launch)
    monkeypatch.setattr(gdn.front, "CHUNK_TOKENS", 128)
    return fake


def _batch(lengths=LENGTHS):
    """An SGLang extend batch without radix tracking."""
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: False),
        mamba_track_mask=None,
        extend_seq_lens_cpu=None if lengths is None else list(lengths),
    )


@contextmanager
def _forward_of(gdn, monkeypatch, forward_batch, bound=None):
    """The plugin's current forward batch, and the step that `bind` publishes
    for `bound` (that batch by default)."""
    runtime = ModuleType("atom.plugin.sglang.runtime")
    runtime.get_current_forward_batch = lambda: forward_batch
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    step = gdn.plugin._GDNStep(forward_batch if bound is None else bound)
    token = gdn.plugin._GDN_STEP.set(step)
    try:
        yield step
    finally:
        gdn.plugin._GDN_STEP.reset(token)


def _layer(cls, layer_num=0, **attrs):
    impl = cls.__new__(cls)
    torch.nn.Module.__init__(impl)
    impl.layer_num, impl.tp_size = layer_num, 2
    impl.num_k_heads, impl.num_v_heads = 2 * HK, 2 * HV
    impl.head_k_dim = impl.head_v_dim = D
    impl.activation = "silu"
    impl.conv1d = SimpleNamespace(weight=torch.zeros(CONV_DIM, 1, 4), bias=None)
    impl.A_log, impl.dt_bias = torch.zeros(HV), torch.zeros(HV)
    for key, value in attrs.items():
        setattr(impl, key, value)
    return impl


def _metadata():
    starts = torch.tensor([0, LENGTHS[0], T], dtype=torch.int32)
    writes = torch.tensor([3, 1], dtype=torch.int32)
    reads = torch.tensor([2, 1], dtype=torch.int32)
    initial = torch.tensor([True, False])
    return SimpleNamespace(
        has_initial_state=initial,
        spec_query_start_loc=None,
        non_spec_query_start_loc=starts,
        spec_sequence_masks=None,
        spec_token_indx=None,
        non_spec_token_indx=None,
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=writes,
        non_spec_state_indices_in_tensor=reads,
        num_actual_tokens=T,
        num_accepted_tokens=None,
        num_prefills=2,
        num_decodes=0,
        ssm_checkpoints=None,
        flydsl_prefill_metadata=None,
        keep_intermediate_states=False,
        non_spec_state_indices_in_i64=reads.long(),
        non_spec_state_indices_i64=writes.long(),
        no_initial_state=~initial,
    )


class _Recurrence(Exception):
    """The prefill reached its recurrence: (args, kwargs) it was called with."""


def _prefill(gdn, monkeypatch, impl, metadata, flydsl=False):
    """Run `GatedDeltaNet.forward` on a prefill up to its recurrence; return the
    recurrence's arguments and the Triton conv calls."""
    ctx = SimpleNamespace(
        attn_metadata=SimpleNamespace(gdn_metadata=metadata),
        kv_cache_data={
            f"layer_{impl.layer_num}": SimpleNamespace(
                k_cache=torch.zeros(SLOTS, CONV_DIM, 3),
                v_cache=torch.zeros(SLOTS, HV, D, D),
            )
        },
    )
    convs = []

    def conv(x, *args, **kwargs):
        convs.append(kwargs)
        rows = x.shape[1]
        return (
            torch.zeros(rows, HK * D),
            torch.zeros(rows, HK * D),
            torch.zeros(rows, HV * D),
        )

    def recurrence(*args, **kwargs):
        raise _Recurrence(args, kwargs)

    gates = torch.zeros(1, T, HV)
    monkeypatch.setattr(gdn.native, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(gdn.native, "causal_conv1d_fn", conv)
    monkeypatch.setattr(gdn.native, "fused_gdn_gating", lambda *a: (gates, gates))
    monkeypatch.setattr(gdn.native, "chunk_gated_delta_rule", recurrence)
    monkeypatch.setattr(gdn.flydsl, "prefill_supported", lambda *a: True)
    monkeypatch.setattr(gdn.flydsl, "prefill", recurrence)
    impl.gdn_flydsl_policy = SimpleNamespace(prefill=flydsl, decode=False)
    with pytest.raises(_Recurrence) as reached:
        gdn.native.GatedDeltaNet.forward(
            impl,
            torch.zeros(T, CONV_DIM),
            torch.zeros(T, HV),
            torch.zeros(T, HV),
            torch.zeros(T, HV, D),
            f"layer_{impl.layer_num}",
        )
    args, kwargs = reached.value.args
    return SimpleNamespace(args=args, kwargs=kwargs, convs=convs)


def _normalizes_qk(reached, flydsl):
    """What the recurrence was told about q/k normalization: FlyDSL's prefill
    gets the argument only after the front, as on main."""
    if flydsl:
        return reached.kwargs.get("use_qk_l2norm_in_kernel", "not passed")
    return reached.kwargs["use_qk_l2norm_in_kernel"]


@pytest.mark.parametrize(
    "flag, bias, activation, used",
    [
        ("1", None, "silu", True),
        ("1", None, "swish", True),
        ("1", None, True, True),
        ("0", None, "silu", False),
        ("1", torch.zeros(CONV_DIM), "silu", False),
        ("1", None, None, False),
    ],
    ids=["silu", "swish", "true", "flag-off", "conv-bias", "no-activation"],
)
def test_a_layer_decides_when_built_whether_it_runs_the_front(
    gdn, monkeypatch, flag, bias, activation, used
):
    monkeypatch.setenv("ATOM_ENABLE_GDN_PREFILL_FRONT", flag)
    layer = gdn.plugin.SGLangGatedDeltaNet(
        hidden_size=8,
        num_k_heads=2 * HK,
        num_v_heads=2 * HV,
        head_k_dim=D,
        head_v_dim=D,
        key_dim=2 * HK * D,
        value_dim=2 * HV * D,
        dt_bias=torch.zeros(2 * HV),
        A_log=torch.zeros(2 * HV),
        conv1d=SimpleNamespace(weight=torch.zeros(CONV_DIM, 1, 4), bias=bias),
        activation=activation,
    )
    assert layer.use_prefill_front is used
    monkeypatch.setenv("ATOM_ENABLE_GDN_PREFILL_FRONT", "0" if used else "1")
    assert layer.use_prefill_front is used


def test_an_extend_takes_its_schedule_once_from_the_host_lengths(gdn, monkeypatch):
    reads = []
    host_lengths = gdn.plugin._host_prefill_lengths

    def counted(*args):
        reads.append(args)
        return host_lengths(*args)

    monkeypatch.setattr(gdn.plugin, "_host_prefill_lengths", counted)
    step = gdn.plugin._GDNStep(_batch())
    starts = _metadata().non_spec_query_start_loc
    schedule = step.prefill_front_schedule(starts)
    assert isinstance(schedule, gdn.front.FrontSchedule)
    assert schedule.lengths == LENGTHS and schedule.query_start_loc is starts
    assert step.prefill_front_schedule(starts) is schedule
    assert len(reads) == 1
    assert "metadata" not in vars(schedule)  # built by the first accepted layer


@pytest.mark.parametrize("case", ["no-host-lengths", "too-few", "capturing"])
def test_no_schedule_without_host_lengths_or_under_capture(gdn, monkeypatch, case):
    lengths = {"no-host-lengths": None, "too-few": LENGTHS[:1]}.get(case, LENGTHS)
    if case == "capturing":
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    step = gdn.plugin._GDNStep(_batch(lengths))
    starts = _metadata().non_spec_query_start_loc
    assert step.prefill_front_schedule(starts) is None
    monkeypatch.setattr(gdn.plugin, "_host_prefill_lengths", None)
    assert step.prefill_front_schedule(starts) is None  # decided once


@pytest.mark.parametrize("flydsl", [False, True], ids=["chunk", "flydsl"])
def test_layers_share_the_schedule_the_first_layer_builds(
    gdn, monkeypatch, aiter, flydsl
):
    metadata = _metadata()
    layers = [
        _layer(gdn.plugin.SGLangGatedDeltaNet, n, use_prefill_front=True)
        for n in range(3)
    ]
    with _forward_of(gdn, monkeypatch, _batch()):
        reached = [_prefill(gdn, monkeypatch, x, metadata, flydsl) for x in layers]
    starts = metadata.non_spec_query_start_loc
    assert aiter.asked == [(HK, HV, "flat")] * 3
    assert aiter.built == [(LENGTHS, starts, (128,))]
    assert len(aiter.launched) == 3
    for launch in aiter.launched:
        assert launch.metadata.lengths == LENGTHS
        assert launch.metadata is aiter.launched[0].metadata
        assert launch.write_slots is metadata.non_spec_state_indices_tensor
        assert launch.read_slots is metadata.non_spec_state_indices_in_tensor
        assert launch.has_initial_state is metadata.has_initial_state
        assert launch.query_start_loc is starts
        assert launch.qkvz_layout == "flat"
    for r in reached:
        assert r.convs == []
        assert _normalizes_qk(r, flydsl) is False
        q, k, v = r.args[:3] if flydsl else (r.kwargs[x] for x in "qkv")
        assert torch.equal(q, torch.ones(1, T, HK, D))
        assert torch.equal(k, torch.full((1, T, HK, D), 2.0))
        assert torch.equal(v, torch.full((1, T, HV, D), 3.0))


@pytest.mark.parametrize("flydsl", [False, True], ids=["chunk", "flydsl"])
def test_a_layer_aiter_rejects_builds_nothing_and_keeps_the_triton_conv(
    gdn, monkeypatch, aiter, flydsl
):
    aiter.accepts = False
    impl = _layer(gdn.plugin.SGLangGatedDeltaNet, use_prefill_front=True)
    with _forward_of(gdn, monkeypatch, _batch()) as step:
        reached = _prefill(gdn, monkeypatch, impl, _metadata(), flydsl)
    assert len(aiter.asked) == 1
    assert aiter.built == aiter.launched == []
    assert "metadata" not in vars(step.front_schedule)
    assert len(reached.convs) == 1
    assert _normalizes_qk(reached, flydsl) == ("not passed" if flydsl else True)


@pytest.mark.parametrize("flydsl", [False, True], ids=["chunk", "flydsl"])
@pytest.mark.parametrize("layer", ["sglang-off", "native"])
def test_a_layer_without_the_front_runs_as_main(gdn, monkeypatch, aiter, flydsl, layer):
    if layer == "native":
        impl = _layer(gdn.native.GatedDeltaNet)
    else:
        impl = _layer(gdn.plugin.SGLangGatedDeltaNet, use_prefill_front=False)
    with _forward_of(gdn, monkeypatch, _batch()) as step:
        reached = _prefill(gdn, monkeypatch, impl, _metadata(), flydsl)
    assert aiter.asked == aiter.built == aiter.launched == []
    assert step.front_schedule is gdn.plugin._NOT_TAKEN
    assert len(reached.convs) == 1
    assert _normalizes_qk(reached, flydsl) == ("not passed" if flydsl else True)


@pytest.mark.parametrize("case", ["no-host-lengths", "unbound"])
def test_without_a_schedule_the_triton_conv_runs(gdn, monkeypatch, aiter, case):
    impl = _layer(gdn.plugin.SGLangGatedDeltaNet, use_prefill_front=True)
    if case == "unbound":
        runtime = ModuleType("atom.plugin.sglang.runtime")
        runtime.get_current_forward_batch = lambda: None
        monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
        reached = _prefill(gdn, monkeypatch, impl, _metadata())
    else:
        with _forward_of(gdn, monkeypatch, _batch(None)):
            reached = _prefill(gdn, monkeypatch, impl, _metadata())
    assert aiter.asked == aiter.built == aiter.launched == []
    assert len(reached.convs) == 1
    assert reached.kwargs["use_qk_l2norm_in_kernel"] is True


def test_a_step_bound_for_another_batch_is_not_used(gdn, monkeypatch, aiter):
    impl = _layer(gdn.plugin.SGLangGatedDeltaNet, use_prefill_front=True)
    other = _batch((1, T - 1))
    with _forward_of(gdn, monkeypatch, _batch(), bound=other) as bound:
        reached = _prefill(gdn, monkeypatch, impl, _metadata())
    assert bound.front_schedule is gdn.plugin._NOT_TAKEN
    assert [lengths for lengths, *_ in aiter.built] == [LENGTHS]
    assert reached.convs == []
