# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A PP stage's DSpark aux relay under prefill token graphs
(`ATOM_PP_PREFILL_TOKEN_GRAPH`): a replay runs no capture hook, so a recording
captures into the relay's reserved buffer and the replayed step sends a copy
of its rows; the runner reserves it before recording and drops the capture
the recording left. On a host without a usable AITER, against its stand-ins."""

import contextlib
import types
from unittest import mock

import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn

HIDDEN = 4


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        yield types.SimpleNamespace(
            relay=load("atom.spec_decode.pp_aux_relay"),
            drafter=load("atom.spec_decode.drafter"),
            aux_capture=load("atom.spec_decode.aux_capture"),
            utils=load("atom.models.utils"),
            runner=load("atom.model_engine.model_runner"),
            tg=load("atom.model_engine.pp_prefill_token_graphs"),
        )


# The architecture a serving run covers (`registry.pp_prefill_token_graph_archs`).
COVERED = types.SimpleNamespace(
    architectures=["MiniMaxM3SparseForConditionalGeneration"]
)


class _Target(nn.Module):
    def __init__(self, m, n_layers, lo, hi):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Identity() if lo <= i < hi else m.utils.PPMissingLayer()
            for i in range(n_layers)
        )
        self.embed_tokens = nn.Identity()


@contextlib.contextmanager
def _step(m, mode):
    """A step's forward context: `tr_graph` ``mode``, a target forward."""
    ctx = types.SimpleNamespace(
        is_draft=False, ubatch_token_offset=0, ubatch_token_order=None
    )
    fc = types.SimpleNamespace(context=ctx, tr_graph=mode)
    with (
        mock.patch.object(m.drafter, "get_forward_context", return_value=fc),
        mock.patch.object(m.aux_capture, "get_forward_context", return_value=fc),
    ):
        yield


def _middle_stage(m):
    """Stage 1 of 2 over 8 layers (4..7): tap 2 arrives, tap 6 is its own."""
    target = _Target(m, 8, 4, 8)
    spec = m.drafter.AuxCaptureSpec(
        layer_ids=(2, 6), hidden_size=HIDDEN, extract=lambda out, mod: out
    )
    group = types.SimpleNamespace(is_first_rank=False, is_last_rank=False)
    with mock.patch.object(m.relay, "get_pp_group", return_value=group):
        relay = m.relay.PPAuxRelay(spec, target)
        relay.arm(target)
    return relay, target


def _forward(target, rows, value):
    """The stage's layers on ``rows`` rows of ``value``: the tap hooks fire."""
    x = torch.full((rows, HIDDEN), float(value))
    for layer in target.layers:
        if isinstance(layer, nn.Identity):
            layer(x)


def test_a_recording_captures_into_the_reserved_rows_and_a_replay_sends_a_copy(m):
    relay, target = _middle_stage(m)
    relay.reserve(16, "cpu", torch.float32)
    with _step(m, "record"):
        _forward(target, 8, 1.0)
    # The recording baked the reserved buffer, not an allocation of its own.
    assert relay._send.data_ptr() == relay._resident.data_ptr()
    relay.discard()
    assert relay._send is None

    # A replay runs no hook; what its recorded copy writes lands in the rows.
    relay._resident[:8, HIDDEN:] = 7.0
    received = torch.full((8, HIDDEN), 2.0)
    with _step(m, "replay"):
        sent = relay.pack(received, 8)
    assert sent.shape == (8, 2 * HIDDEN)
    torch.testing.assert_close(sent[:, :HIDDEN], received)
    torch.testing.assert_close(sent[:, HIDDEN:], torch.full((8, HIDDEN), 7.0))
    # A copy: the next replay writes over the reserved rows while it is sent.
    assert sent.data_ptr() != relay._resident.data_ptr()
    relay._resident.fill_(0)
    torch.testing.assert_close(sent[:, HIDDEN:], torch.full((8, HIDDEN), 7.0))

    # An eager step writes the same resident rows (the compiled forward's
    # buffer choice is fixed before warmup), and its send is a copy too.
    with _step(m, None):
        _forward(target, 3, 5.0)
        sent = relay.pack(torch.ones(3, HIDDEN), 3)
    assert sent.data_ptr() != relay._resident.data_ptr()
    torch.testing.assert_close(sent[:, HIDDEN:], torch.full((3, HIDDEN), 5.0))


def test_a_step_that_fell_back_to_eager_sends_its_own_capture(m):
    """The step was marked for replay but its forward ran eagerly: the hooks
    captured into the reserved rows, and a copy of what they wrote goes on,
    not stale rows of an earlier replay."""
    relay, target = _middle_stage(m)
    relay.reserve(16, "cpu", torch.float32)
    relay._resident.fill_(9.0)
    with _step(m, "replay"):
        _forward(target, 4, 3.0)
        sent = relay.pack(torch.ones(4, HIDDEN), 4)
    assert sent.data_ptr() != relay._resident.data_ptr()
    torch.testing.assert_close(sent[:, HIDDEN:], torch.full((4, HIDDEN), 3.0))


def test_an_eager_embedding_tap_around_a_replay_shares_the_reserved_rows(m):
    """A head stage whose embedding runs outside the graph (tap -1 eager)
    while a recorded layer tap writes the reserved rows: both columns of the
    send come from the same buffer, none left uninitialized."""
    target = _Target(m, 8, 0, 4)
    spec = m.drafter.AuxCaptureSpec(
        layer_ids=(-1, 2), hidden_size=HIDDEN, extract=lambda out, mod: out
    )
    group = types.SimpleNamespace(is_first_rank=True, is_last_rank=False)
    with mock.patch.object(m.relay, "get_pp_group", return_value=group):
        relay = m.relay.PPAuxRelay(spec, target)
        relay.arm(target)
    relay.reserve(16, "cpu", torch.float32)
    relay._resident.fill_(0.0)
    with _step(m, "replay"):
        target.embed_tokens(torch.full((4, HIDDEN), 4.0))  # eager, hooks run
        relay._resident[:4, HIDDEN:] = 6.0  # what the recorded layer tap wrote
        sent = relay.pack(None, 4)
    torch.testing.assert_close(sent[:, :HIDDEN], torch.full((4, HIDDEN), 4.0))
    torch.testing.assert_close(sent[:, HIDDEN:], torch.full((4, HIDDEN), 6.0))


def test_without_token_graphs_a_step_captures_into_a_send_of_its_own(m):
    """No reserve (the flag off, or an uncovered architecture): each step
    allocates its own send buffer and hands it over as it is, as on main."""
    relay, target = _middle_stage(m)
    with _step(m, None):
        _forward(target, 3, 5.0)
        captured = relay._send
        sent = relay.pack(torch.ones(3, HIDDEN), 3)
    assert relay._resident is None and sent is captured
    torch.testing.assert_close(sent[:, HIDDEN:], torch.full((3, HIDDEN), 5.0))
    with pytest.raises(AssertionError, match="no capture"):
        relay.pack(torch.ones(8, HIDDEN), 8)


def test_a_stage_with_no_tap_of_its_own_reserves_nothing_and_relays_its_input(m):
    target = _Target(m, 12, 4, 8)
    spec = m.drafter.AuxCaptureSpec(
        layer_ids=(2, 10), hidden_size=HIDDEN, extract=lambda out, mod: out
    )
    group = types.SimpleNamespace(is_first_rank=False, is_last_rank=False)
    with mock.patch.object(m.relay, "get_pp_group", return_value=group):
        relay = m.relay.PPAuxRelay(spec, target)
    relay.reserve(16, "cpu", torch.float32)
    assert relay._resident is None
    received = torch.arange(8 * HIDDEN, dtype=torch.float32).view(8, HIDDEN)
    with _step(m, "replay"):
        torch.testing.assert_close(relay.pack(received, 8), received)


@pytest.mark.parametrize("covered", [True, False])
def test_the_relay_rows_are_reserved_before_warmup_for_a_covered_architecture(
    m, covered, monkeypatch
):
    """`reserve_relay` (called right after the relay is built, before the
    warmup compiles the forward): the step's token budget of rows, only for
    an architecture these graphs cover."""
    seen = []
    relay = types.SimpleNamespace(
        reserve=lambda rows, device, dtype: seen.append((rows, device, dtype))
    )
    hf = (
        COVERED
        if covered
        else types.SimpleNamespace(architectures=["DeepseekV41ForCausalLM"])
    )
    monkeypatch.setenv("ATOM_PP_PREFILL_TOKEN_GRAPH", "1")
    runner = types.SimpleNamespace(
        config=types.SimpleNamespace(
            max_num_batched_tokens=8192,
            torch_dtype=torch.bfloat16,
            hf_config=hf,
            enforce_eager=True,
            pipeline_parallel_size=2,
        ),
        device="cpu",
    )
    m.tg.PPPrefillTokenGraphs(runner).reserve_relay(relay)
    assert seen == ([(8192, "cpu", torch.bfloat16)] if covered else [])


def test_recording_reserves_nothing_and_drops_the_recordings_capture(m, monkeypatch):
    seen = []
    relay = types.SimpleNamespace(
        reserve=lambda rows, device, dtype: seen.append(("reserve", rows)),
        discard=lambda: seen.append("discard"),
    )
    runner = types.SimpleNamespace(
        config=types.SimpleNamespace(
            disagg_is_decode=False, torch_dtype=torch.float32, hf_config=COVERED
        ),
        attn_metadata_builder=types.SimpleNamespace(
            supports_token_graph=True, reset_cache_after_capture=lambda: None
        ),
        pp_aux_relay=relay,
        warmup_max_tokens=lambda: 1024,
        device="cpu",
        _fv_idx=0,
        _fv_ring=[{}, {}],
        forward_vars={},
        _select_forward_vars=lambda idx: None,
        _record_tr_graphs=lambda buckets: seen.append(("record", tuple(buckets))),
    )
    monkeypatch.delenv("ATOM_TOKEN_GRAPH_SIZES", raising=False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    tg = m.tg
    monkeypatch.setattr(tg, "graph_capture", contextlib.nullcontext)
    monkeypatch.setattr(tg, "reset_forward_context", lambda: None)
    monkeypatch.setattr(tg, "release_eager_cache", lambda: None)
    monkeypatch.setattr(
        tg, "get_pp_group", lambda: types.SimpleNamespace(cpu_group=None)
    )
    tg.PPPrefillTokenGraphs(runner).record()
    # Reserved before the warmup already (`reserve_relay`), not here.
    assert seen == [("record", m.tg.SIZES)] * 2 + ["discard"]


def test_no_stage_records_unless_every_stage_takes_token_graphs(m, monkeypatch):
    """A stage-local backend without token graphs (a KDA-only head before an
    MLA stage, say) keeps every stage eager: one stage padding a prefill to a
    bucket would send the next rows it never recorded for."""
    seen = []
    runner = types.SimpleNamespace(
        config=types.SimpleNamespace(disagg_is_decode=False, hf_config=COVERED),
        attn_metadata_builder=types.SimpleNamespace(supports_token_graph=True),
        _record_tr_graphs=lambda buckets: seen.append(buckets),
    )
    asked = []

    def agree(ok, group):
        asked.append((ok, group))
        return False  # another stage has no token graph

    group = object()
    monkeypatch.setattr(m.tg, "group_agree", agree)
    monkeypatch.setattr(
        m.tg, "get_pp_group", lambda: types.SimpleNamespace(cpu_group=group)
    )
    assert m.tg.PPPrefillTokenGraphs(runner).record() == 0
    assert asked == [(True, group)] and seen == []


def _outputs(m, rows=4):
    return m.tg.IntermediateTensors(
        {
            "hidden_states": torch.randn(rows, HIDDEN),
            "residual": torch.randn(rows, HIDDEN),
        }
    )


@pytest.mark.parametrize("mode", ["replay", "record", None])
def test_owned_output_clones_only_a_replayed_graphs_outputs(m, mode):
    out = _outputs(m)
    fc = types.SimpleNamespace(tr_graph=mode)
    with mock.patch.object(m.tg, "get_forward_context", return_value=fc):
        owned = m.tg.owned_output(out)
    if mode != "replay":
        assert owned is out
        return
    assert owned is not out
    for key, tensor in out.tensors.items():
        assert owned.tensors[key].data_ptr() != tensor.data_ptr()
        torch.testing.assert_close(owned.tensors[key], tensor)


@pytest.mark.parametrize(
    "arch", ["DeepseekV41ForCausalLM", "KimiK3ForConditionalGeneration"]
)
def test_an_architecture_no_run_covers_stays_eager(m, monkeypatch, arch):
    """No stage records for an architecture outside the covered list: the
    check comes before any collective, from the config every rank shares."""
    seen = []
    runner = types.SimpleNamespace(
        config=types.SimpleNamespace(
            disagg_is_decode=False,
            hf_config=types.SimpleNamespace(architectures=[arch]),
        ),
        attn_metadata_builder=types.SimpleNamespace(supports_token_graph=True),
        _record_tr_graphs=lambda buckets: seen.append(buckets),
    )
    monkeypatch.setattr(
        m.tg, "group_agree", lambda ok, group: pytest.fail("no agreement needed")
    )
    assert m.tg.PPPrefillTokenGraphs(runner).record() == 0
    assert seen == []


def _keyed_run(monkeypatch, variant, args):
    """`_run_token_graph` on a replay step: the key it replays under, and
    whether it spread a container of named tensors."""
    from atom.utils import forward_context as fc
    from atom.utils import region_graph
    from atom.utils.region_graph import TokenGraph

    spread = []
    flatten = region_graph._flatten_named_tensors

    def watched(*a):
        spread.append(True)
        return flatten(*a)

    monkeypatch.setattr(region_graph, "_flatten_named_tensors", watched)
    monkeypatch.setattr(TokenGraph, "has", lambda self, key, phase=None: True)
    monkeypatch.setattr(
        TokenGraph,
        "replay",
        lambda self, args=(), kwargs=None, key=None, phase=None: key,
    )
    ctx = types.SimpleNamespace(tr_graph="replay", token_graph_variant=variant)
    monkeypatch.setattr(fc, "get_forward_context", lambda: ctx)
    owner = types.SimpleNamespace()
    key = region_graph._run_token_graph(owner, lambda *a: None, args, {})
    TokenGraph._live.discard(owner.__dict__["_token_graph"])
    return key, bool(spread)


def test_a_pp_stage_container_is_spread_and_keyed_by_its_ring_slot(m, monkeypatch):
    """PP prefill token graphs (a ring slot set): a stage's
    `IntermediateTensors` are spread into tensors and the key carries the slot."""
    ids = torch.zeros(8)
    it = m.utils.IntermediateTensors({"hidden_states": torch.zeros(8, HIDDEN)})
    key, spread = _keyed_run(monkeypatch, 1, (ids, it))
    assert spread and key == ((8,), (8, HIDDEN), ("variant", 1))


def test_the_default_path_keys_by_its_arguments_alone(monkeypatch):
    """No ring slot (every other `@token_graph` user): nothing is spread or
    scanned for a container, and the key is the arguments' shapes, as before."""
    ids = torch.zeros(8)
    key, spread = _keyed_run(monkeypatch, None, (ids, ids))
    assert not spread and key == ((8,), (8,))
