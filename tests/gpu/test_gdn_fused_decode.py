# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The SGLang plugin's GDN layer on aiter's fused decode / verify, on gfx942.

The reference is the same layer with the fused path off: the Triton conv update with
the FlyDSL decode, and the Triton conv + recurrence of the batched verify.
"""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from atom.model_ops import attention_gdn as native
from atom.model_ops.fla_ops import gdn_fused_decode as fused
from atom.model_ops.fla_ops.gdn_flydsl import GDNFlyDSLPolicy
from atom.model_ops.fla_ops.replayssm import replayssm_commit
from atom.plugin.sglang.attention_backend import attention_gdn as plugin
from atom.plugin.sglang.attention_backend import gdn_replayssm as ring

pytestmark = pytest.mark.arch("gfx942")

HK, HV, DIM, SLOTS, TRACK = 16, 48, 128, 12, 11
BF16 = torch.bfloat16


def _randn(*shape, scale=1.0, dtype=BF16):
    return (torch.randn(*shape, device="cuda") * scale).to(dtype)


class _Model:
    """One TP rank's GDN layer with its state pools and SGLang's verify buffers."""

    def __init__(self, monkeypatch, tp, draft=1):
        monkeypatch.setattr(
            native, "get_tp_group", lambda: SimpleNamespace(world_size=tp)
        )
        monkeypatch.setenv("ATOM_ENABLE_GDN_FUSED_DECODE", "1")
        monkeypatch.setenv("ATOM_ENABLE_REPLAYSSM", "0")
        runtime = ModuleType("atom.plugin.sglang.runtime")
        runtime.get_current_forward_batch = lambda: self.batch
        monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
        for module in (native, plugin):
            monkeypatch.setattr(module, "get_forward_context", lambda: self.context)

        torch.manual_seed(8792)
        self.hv, self.draft = HV // tp, draft
        self.v_dim = self.hv * DIM
        self.conv_dim = 2 * HK // tp * DIM + self.v_dim
        self.layer = plugin.SGLangGatedDeltaNet(
            hidden_size=2560,
            num_k_heads=HK,
            num_v_heads=HV,
            head_k_dim=DIM,
            head_v_dim=DIM,
            key_dim=HK * DIM,
            value_dim=HV * DIM,
            dt_bias=torch.nn.Parameter(_randn(self.hv), False),
            A_log=torch.nn.Parameter(_randn(self.hv), False),
            conv1d=SimpleNamespace(
                weight=_randn(self.conv_dim, 1, 4, scale=0.5), bias=None
            ),
            activation="silu",
            flat_in_proj_rows=True,
        )
        self.fused = self.layer.fused_decode, self.layer.fused_verify
        assert None not in self.fused
        self.layer.gdn_flydsl_policy = GDNFlyDSLPolicy(prefill=True, decode=True)
        self.conv = _randn(SLOTS, self.conv_dim, 3)
        # The pool stores VK; the layers see it as a KV view.
        self.ssm = _randn(SLOTS, self.hv, DIM, DIM, scale=0.1, dtype=torch.float32)
        self.states = torch.zeros(
            SLOTS, draft, self.hv, DIM, DIM, device="cuda", dtype=torch.float32
        )
        rows = torch.zeros(SLOTS, self.conv_dim, draft + 2, device="cuda", dtype=BF16)
        self.windows = rows.as_strided(
            (SLOTS, draft, self.conv_dim, 3),
            (rows.stride(0), rows.stride(2), rows.stride(1), rows.stride(2)),
        )

    def use_replayssm(self, monkeypatch, capacity):
        """What the server does before its first forward: choose the pool layout."""
        monkeypatch.setenv("ATOM_ENABLE_REPLAYSSM", "1")
        monkeypatch.setenv("ATOM_REPLAYSSM_CACHE_LEN", str(capacity))
        monkeypatch.setattr(plugin, "server_draft_tokens", lambda: self.draft)
        monkeypatch.setattr(plugin, "_flydsl_linear_impls", lambda: [self.layer])
        self.layer.gdn_flydsl_policy = None
        self.layer.fused_decode, self.layer.fused_verify = self.fused
        assert plugin._ensure_flydsl_policy(self.ssm, self.conv).decode

    def save(self):
        return self.conv.clone(), self.ssm.clone()

    def restore(self, saved):
        self.conv.copy_(saved[0])
        self.ssm.copy_(saved[1])
        self.states.zero_()
        self.windows.zero_()

    def projections(self, tokens):
        return (
            _randn(tokens, self.conv_dim + self.v_dim),
            _randn(tokens, 2 * self.hv),
        )

    def _forward(self, rows, use_fused):
        qkvz, ba = rows
        mixed_qkv, z = qkvz.split([self.conv_dim, self.v_dim], dim=-1)
        b, a = ba.chunk(2, dim=-1)
        out = torch.empty_like(z.view(-1, self.hv, DIM))
        self.layer.fused_decode, self.layer.fused_verify = (
            self.fused if use_fused else (None, None)
        )
        return self.layer(mixed_qkv, b, a, out, "layer_0")

    def decode(self, rows, slots, use_fused):
        n = slots.numel()
        self.batch = None
        self.context = SimpleNamespace(
            attn_metadata=SimpleNamespace(
                gdn_metadata=plugin.GDNAttentionMetadata(
                    num_prefills=0,
                    num_prefill_tokens=0,
                    num_decodes=n,
                    num_decode_tokens=n,
                    num_spec_decodes=0,
                    num_spec_decode_tokens=0,
                    num_actual_tokens=n,
                    has_initial_state=None,
                    spec_query_start_loc=None,
                    non_spec_query_start_loc=None,
                    spec_state_indices_tensor=None,
                    non_spec_state_indices_tensor=slots,
                    non_spec_state_indices_in_tensor=slots,
                    spec_sequence_masks=None,
                    spec_token_indx=None,
                    non_spec_token_indx=None,
                    num_accepted_tokens=None,
                    nums_dict=None,
                    batch_ptr=None,
                    token_chunk_offset_ptr=None,
                )
            ),
            kv_cache_data={
                "layer_0": SimpleNamespace(
                    k_cache=self.conv, v_cache=self.ssm.transpose(-1, -2)
                )
            },
        )
        return self._forward(rows, use_fused)

    def verify(self, rows, slots, use_fused):
        cache = SimpleNamespace(
            conv=[self.conv],
            temporal=self.ssm,
            intermediate_ssm=self.states,
            intermediate_conv_window=[self.windows],
        )
        self.batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_target_verify=lambda: True),
            mamba_track_mask=None,
            batch_size=slots.numel(),
            spec_info=SimpleNamespace(draft_token_num=self.draft),
            attn_backend=SimpleNamespace(
                forward_metadata=SimpleNamespace(mamba_cache_indices=slots),
                req_to_token_pool=self.pool(cache),
            ),
        )
        return self._forward(rows, use_fused)

    def pool(self, cache=None):
        """SGLang's mamba pool of this one layer."""
        state = SimpleNamespace(temporal=self.ssm[None])
        return SimpleNamespace(
            mamba_map={0: 0},
            mamba2_layer_cache=lambda _: cache,
            mamba2_layer_index=lambda _: 0,
            mamba_pool=SimpleNamespace(mamba_cache=state),
        )

    def commit(self, slots, last_accepted, track_row, track_step):
        """SGLang's scatter_mamba_states_after_mtp_verify: the live slot takes its
        last accepted step, the radix track slot the step on the track boundary."""
        for row, (slot, step) in enumerate(zip(slots.tolist(), last_accepted)):
            if slot >= 0:
                self.conv[slot] = self.windows[row, step]
                self.ssm[slot] = self.states[row, step]
        self.conv[TRACK] = self.windows[track_row, track_step]
        self.ssm[TRACK] = self.states[track_row, track_step]


def _slots(*values):
    return torch.tensor(values, device="cuda", dtype=torch.int32)


def _close(actual, expected, rel_rms, atol):
    assert torch.isfinite(actual).all()
    actual, expected = actual.float(), expected.float()
    error = (actual - expected).square().mean().sqrt()
    assert error < rel_rms * expected.square().mean().sqrt()
    torch.testing.assert_close(actual, expected, rtol=0.03, atol=atol)


@pytest.fixture
def launches(monkeypatch):
    """Count the fused launches: a silent fallback would compare equal."""
    counts = {}
    for kind in ("decode", "verify"):
        name = f"fused_qkvzba_conv1d_gated_delta_rule_{kind}_flydsl"
        counts[kind] = Mock(wraps=getattr(fused, name))
        monkeypatch.setattr(fused, name, counts[kind])
    return counts


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_decode_matches_the_unfused_path(monkeypatch, launches, tp):
    model = _Model(monkeypatch, tp)
    slots = _slots(5, -1, 2, 9, 0)
    live = slots >= 0
    steps = [model.projections(slots.numel()) for _ in range(4)]
    start = model.save()
    expected = [model.decode(rows, slots, False).clone() for rows in steps]
    expected_conv, expected_ssm = model.save()
    assert launches["decode"].call_count == 0

    model.restore(start)
    for rows, reference in zip(steps, expected):
        out = model.decode(rows, slots, True)
        assert not out[~live].any()
        _close(out[live], reference[live], 0.015, 0.015)
    assert launches["decode"].call_count == len(steps)
    assert torch.equal(model.conv, expected_conv)
    _close(model.ssm, expected_ssm, 0.015, 0.015)
    idle = [s for s in range(SLOTS) if s not in slots.tolist()]
    assert torch.equal(model.ssm[idle], start[1][idle])


@pytest.mark.parametrize("draft", [2, 4])
@pytest.mark.parametrize("tp", [1, 2, 4])
def test_verify_commits_the_unfused_states(monkeypatch, launches, tp, draft):
    model = _Model(monkeypatch, tp, draft)
    slots = _slots(5, -1, 2, 9)
    live = slots >= 0
    accepted, track = (draft - 1, 0, 0, draft // 2), (0, draft // 2 - 1)
    rounds = [model.projections(slots.numel() * draft) for _ in range(3)]
    start = model.save()
    results = {}
    for use_fused in (False, True):
        model.restore(start)
        outs = []
        for rows in rounds:
            ssm_before = model.ssm.clone()
            out = model.verify(rows, slots, use_fused)
            assert torch.equal(model.ssm, ssm_before)
            outs.append(out.unflatten(0, (-1, draft)).clone())
            # The commit must hide that the fused kernel moved the live conv state.
            model.commit(slots, accepted, *track)
        results[use_fused] = (torch.stack(outs), *model.save())
    assert launches["verify"].call_count == len(rounds)
    out, conv, ssm = results[True]
    expected_out, expected_conv, expected_ssm = results[False]
    assert not out[:, ~live].any()
    _close(out[:, live], expected_out[:, live], 0.015, 0.015)
    assert torch.equal(conv, expected_conv)
    _close(ssm, expected_ssm, 0.015, 0.015)


@pytest.fixture
def fresh_ring():
    ring.reset_replay_runtime_for_tests()
    yield
    ring.reset_replay_runtime_for_tests()


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_replayssm_verify_rebuilds_the_unfused_states(
    monkeypatch, launches, fresh_ring, tp
):
    """Rounds of verify, radix materialize and commit on a VK checkpoint, against the
    batched verify's full states. Two of the requests flush in the fourth round."""
    draft, capacity = 4, 16
    model = _Model(monkeypatch, tp, draft)
    slots = _slots(5, -1, 2, 9)
    live = slots >= 0
    accepted = (3, 0, 0, 2)  # last accepted step of each request
    # Where each request's accepted state is materialized: a track slot each.
    tracks = _slots(TRACK, -1, 7, 8)
    rounds = [model.projections(slots.numel() * draft) for _ in range(5)]
    start = model.save()

    expected = []
    for rows in rounds:
        out = model.verify(rows, slots, False).unflatten(0, (-1, draft)).clone()
        states = model.states[torch.arange(4), list(accepted)]
        expected.append((out, states.clone()))
        model.commit(slots, accepted, 0, accepted[0])
    expected_conv = model.conv.clone()

    model.restore(start)
    model.states.fill_(float("nan"))  # ReplaySSM keeps no per-step state
    model.use_replayssm(monkeypatch, capacity)
    steps = torch.tensor(accepted, device="cuda", dtype=torch.int32)
    for n, (rows, (expected_out, expected_states)) in enumerate(zip(rounds, expected)):
        before = model.ssm[slots[live]].clone()
        out = model.verify(rows, slots, True).unflatten(0, (-1, draft))
        assert not out[~live].any()
        _close(out[live], expected_out[live], 0.015, 0.015)
        flushed = [
            not torch.equal(a, b) for a, b in zip(before, model.ssm[slots[live]])
        ]
        assert flushed == [n == 3, False, n == 3]
        ring._materialize_track_states(
            SimpleNamespace(req_to_token_pool=model.pool()), slots, tracks, steps
        )
        _close(model.ssm[tracks[live]], expected_states[live], 0.015, 0.015)
        runtime = ring.replay_runtime()
        replayssm_commit(runtime.write_pos, slots, steps + 1, draft, capacity)
        for row, (slot, step) in enumerate(zip(slots.tolist(), accepted)):
            if slot >= 0:
                model.conv[slot] = model.windows[row, step]
        model.conv[TRACK] = model.windows[0, accepted[0]]
    assert launches["verify"].call_count == len(rounds)
    assert torch.equal(model.conv, expected_conv)


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_radix_snapshot_matches_the_live_replay(monkeypatch, fresh_ring, tp):
    """A track slot restored from 12 records against the checkpoint that aiter's verify
    flushes from the same 12, with a decay that an fp32 prefix sum loses the next to."""
    draft, capacity, slot = 4, 16, 5
    model = _Model(monkeypatch, tp, draft)
    model.use_replayssm(monkeypatch, capacity)
    slots, step = _slots(slot), _slots(draft - 1)
    rows = model.projections(draft)
    model.verify(rows, slots, True)  # allocates the ring; 0 records, so no flush
    runtime = ring.replay_runtime()
    k, u, g = (buf[0, slot] for buf in runtime.layer_major_bufs[:3])
    k.normal_()
    u.normal_()
    g.uniform_(-1, 0)
    g[::2, 10], g[::2, 11] = -(2.0**25), -1.0

    # A step that appended rows 8 to 11, tracked at its last token.
    runtime.write_pos[slot] = 8
    ring._materialize_track_states(
        SimpleNamespace(req_to_token_pool=model.pool()), slots, _slots(TRACK), step
    )
    replayssm_commit(runtime.write_pos, slots, step + 1, draft, capacity)
    before = model.ssm[slot].clone()
    model.verify(rows, slots, True)
    assert not torch.equal(model.ssm[slot], before), "12 records flush"
    torch.testing.assert_close(model.ssm[TRACK], model.ssm[slot], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "kind,draft,replayssm",
    [("decode", 1, False), ("verify", 4, False), ("verify", 4, True)],
)
def test_graph_replay_follows_new_slots_and_inputs(
    monkeypatch, launches, fresh_ring, kind, draft, replayssm
):
    model = _Model(monkeypatch, 2, draft)
    if replayssm:
        model.use_replayssm(monkeypatch, 16)
    run = getattr(model, kind)
    slots = _slots(5, 2, 9)
    rows = model.projections(slots.numel() * draft)
    start = model.save()
    run(rows, slots, True)  # SGLang warms a graph up eagerly first
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run(rows, slots, True)
    assert launches[kind].call_count == 2

    runtime = ring.replay_runtime()
    records = runtime.layer_major_bufs[:3] if replayssm else ()
    held = [records_.clone() for records_ in records]

    def restore():
        model.restore(start)
        for buffer, values in zip(records, held):
            buffer.copy_(values)
        if replayssm:  # by slot: some append, some flush
            runtime.write_pos.copy_(torch.arange(SLOTS, device="cuda") % 3 * 6)

    for new_slots in ((1, -1, 7), (0, 3, 5)):
        slots.copy_(_slots(*new_slots))
        for buffer, values in zip(rows, model.projections(slots.numel() * draft)):
            buffer.copy_(values)
        restore()
        expected = run(rows, slots, True).clone()
        pools = (model.conv, model.ssm, model.states, model.windows, *records)
        expected_pools = [pool.clone() for pool in pools]
        restore()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, expected)
        for actual, reference in zip(pools, expected_pools):
            assert torch.equal(actual, reference)
