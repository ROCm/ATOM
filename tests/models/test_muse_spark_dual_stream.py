# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for Muse Spark MoE dual-stream input preparation."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("aiter")

from atom.models import muse_spark as ms


class _FakeStream:
    def __init__(self, name: str, trace: list[tuple]):
        self.name = name
        self.trace = trace

    def wait_event(self, event: "_FakeEvent") -> None:
        self.trace.append(("wait_event", self.name, event.name))


class _FakeEvent:
    def __init__(self, name: str, trace: list[tuple]):
        self.name = name
        self.trace = trace

    def record(self, stream: _FakeStream) -> None:
        self.trace.append(("record", self.name, stream.name))


class _FakeCudaTensor(torch.Tensor):
    _record_log: list[tuple]

    @staticmethod
    def __new__(cls, data: torch.Tensor, record_log: list[tuple]):
        t = torch.Tensor._make_subclass(cls, data, require_grad=False)
        t._record_log = record_log
        return t

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True

    def record_stream(self, stream) -> None:  # type: ignore[override]
        self._record_log.append(("record_stream", getattr(stream, "name", str(stream))))

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        log = next(
            (a._record_log for a in args if isinstance(a, _FakeCudaTensor)), None
        )
        u_args = tuple(
            a.as_subclass(torch.Tensor) if isinstance(a, _FakeCudaTensor) else a
            for a in args
        )
        u_kw = {
            k: (v.as_subclass(torch.Tensor) if isinstance(v, _FakeCudaTensor) else v)
            for k, v in kwargs.items()
        }
        res = func(*u_args, **u_kw)
        if isinstance(res, torch.Tensor) and log is not None:
            return _FakeCudaTensor(res, log)
        return res


def _build_stub_moe(trace, active_stream, *, alt_stream=None, threshold=128):
    moe = object.__new__(ms.MuseSparkMoE)
    nn.Module.__init__(moe)
    torch.manual_seed(7)
    hidden, expert_dim, num_experts, top_k = 16, 8, 6, 2
    moe.prefix = "model.language_model.layers.0.mlp"
    moe.top_k, moe.multiplier, moe.route_scale = top_k, 0.25, 1.0
    moe.expert_dim, moe.post_norm_eps = expert_dim, 1e-6

    gate = ms.MuseRouter(hidden, num_experts)
    gate.weight.data.copy_(torch.randn(num_experts, hidden))
    gate.e_score_correction_bias.data.copy_(torch.randn(num_experts) * 0.1)
    orig_gate = gate.forward
    gate.forward = lambda x: (trace.append(("gate", active_stream[0])), orig_gate(x))[1]
    moe.gate = gate

    pre_w = torch.randn(expert_dim, hidden, dtype=torch.bfloat16)
    post_w = torch.randn(hidden, expert_dim, dtype=torch.bfloat16)
    moe.pre_expert_proj = lambda x: (
        trace.append(("pre_expert_proj", active_stream[0])),
        torch.nn.functional.linear(x, pre_w),
    )[1]
    moe.post_expert_proj = lambda x: (
        trace.append(("post_expert_proj", active_stream[0])),
        torch.nn.functional.linear(x, post_w),
    )[1]

    pre_norm = ms.MuseRMSNorm(expert_dim, 1e-5)
    pre_norm.weight.data.copy_(torch.randn(expert_dim, dtype=torch.bfloat16) * 0.1)
    pre_norm.process_weights_after_loading()
    orig_pre = pre_norm.forward
    pre_norm.forward = lambda x: (
        trace.append(("pre_expert_norm", active_stream[0])),
        orig_pre(x),
    )[1]
    moe.pre_expert_norm = pre_norm

    post_norm = ms.MuseRMSNorm(expert_dim, 1e-6, input_scale=True)
    post_norm.weight.data.copy_(torch.randn(expert_dim, dtype=torch.bfloat16) * 0.1)
    post_norm.process_weights_after_loading()
    moe.post_expert_norm = post_norm

    def fake_experts(slots, slot_ids):
        trace.append(("experts", active_stream[0]))
        return slots * ((slot_ids.to(slots.dtype) + 1.0) * 0.1)

    fake_experts.tp_size = 1
    fake_experts.ep_size = 1
    moe.experts = fake_experts
    moe.alt_stream = alt_stream
    moe._dual_stream_token_threshold = threshold
    moe._dual_stream_decode_token_threshold = threshold
    moe._use_dual_stream = alt_stream is not None and threshold > 0
    moe._prepare_fork_event = (
        _FakeEvent("fork", trace) if moe._use_dual_stream else None
    )
    moe._prepare_ready_event = (
        _FakeEvent("ready", trace) if moe._use_dual_stream else None
    )
    return moe


def test_threshold_defaults_to_128_and_respects_env_override(monkeypatch):
    monkeypatch.delenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", raising=False)
    assert ms._muse_dual_stream_token_threshold() == 128
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "0")
    assert ms._muse_dual_stream_token_threshold() == 0
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "256")
    assert ms._muse_dual_stream_token_threshold() == 256


@pytest.mark.parametrize("capturing", [False, True])
def test_dual_stream_fork_overlap_join_and_parity(monkeypatch, capturing):
    trace, active = [], ["main"]
    main_s, alt_s = _FakeStream("main", trace), _FakeStream("alt", trace)

    @contextmanager
    def fake_ctx(s):
        prev = active[0]
        active[0] = s.name
        try:
            yield
        finally:
            active[0] = prev

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: main_s)
    monkeypatch.setattr(torch.cuda, "stream", fake_ctx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)

    moe = _build_stub_moe(trace, active, alt_stream=alt_s, threshold=128)
    x_raw = torch.randn(4, 16, dtype=torch.bfloat16)
    expected = moe.single_stream_moe_forward(x_raw)

    trace.clear()
    actual = moe.dual_stream_moe_forward(_FakeCudaTensor(x_raw.clone(), trace))
    assert torch.equal(actual.as_subclass(torch.Tensor), expected)

    order = [
        trace.index(("record", "fork", "main")),
        trace.index(("wait_event", "alt", "fork")),
        trace.index(("pre_expert_proj", "alt")),
        trace.index(("pre_expert_norm", "alt")),
        trace.index(("record", "ready", "alt")),
        trace.index(("gate", "main")),
        trace.index(("wait_event", "main", "ready")),
        trace.index(("experts", "main")),
    ]
    assert order == sorted(order)
    rec = [e for e in trace if e[0] == "record_stream"]
    assert rec == ([] if capturing else [("record_stream", "main")])


def test_dual_stream_falls_back_past_threshold_or_on_cpu(monkeypatch):
    trace, active = [], ["main"]
    alt_s = _FakeStream("alt", trace)

    def fail(*_a, **_kw):
        raise AssertionError("alt_stream must not be used on fallback")

    monkeypatch.setattr(torch.cuda, "current_stream", fail)
    monkeypatch.setattr(torch.cuda, "stream", fail)
    moe = _build_stub_moe(trace, active, alt_stream=alt_s, threshold=8)

    x_big = _FakeCudaTensor(torch.randn(9, 16, dtype=torch.bfloat16), trace)
    assert torch.equal(
        moe.dual_stream_moe_forward(x_big).as_subclass(torch.Tensor),
        moe.single_stream_moe_forward(x_big.as_subclass(torch.Tensor)),
    )
    x_cpu = torch.randn(4, 16, dtype=torch.bfloat16)
    assert torch.equal(
        moe.dual_stream_moe_forward(x_cpu), moe.single_stream_moe_forward(x_cpu)
    )


def test_forward_routes_through_custom_op_only_when_enabled(monkeypatch):
    trace = []
    moe = _build_stub_moe(
        trace, ["main"], alt_stream=_FakeStream("alt", trace), threshold=128
    )
    called = []
    monkeypatch.setattr(
        torch.ops.aiter,
        "maybe_dual_stream_forward",
        lambda x, name: (called.append(name), moe.single_stream_moe_forward(x))[1],
    )
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    moe(x)
    assert called == [moe.prefix]
    called.clear()
    moe._use_dual_stream = False
    moe(x)
    assert called == []


def test_text_model_shares_one_alt_stream_across_layers(monkeypatch):
    streams, seen = [], []

    class _DummyStream:
        def __init__(self):
            streams.append(self)

    class _DummyLayer(nn.Module):
        def __init__(self, atom_config, prefix, layer_num, alt_stream=None):
            super().__init__()
            seen.append(alt_stream)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", _DummyStream)
    monkeypatch.setattr(ms, "get_pp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(ms, "VocabParallelEmbedding", lambda v, h: nn.Identity())
    monkeypatch.setattr(ms, "MuseSparkDecoderLayer", _DummyLayer)
    monkeypatch.setattr(
        ms,
        "make_layers",
        lambda n, fn, prefix: (
            0,
            n,
            nn.ModuleList([fn(f"{prefix}.{i}", layer_num=i) for i in range(n)]),
        ),
    )
    cfg = SimpleNamespace(
        hf_config=SimpleNamespace(
            vocab_size=32, hidden_size=16, num_hidden_layers=3, rms_norm_eps=1e-5
        ),
        compilation_config=SimpleNamespace(level=0, static_forward_context={}),
    )
    monkeypatch.delenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", raising=False)
    ms.MuseSparkTextModel(atom_config=cfg)
    assert len(streams) == 1 and seen == [streams[0]] * 3

    streams.clear()
    seen.clear()
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "0")
    model_off = ms.MuseSparkTextModel(atom_config=cfg)
    assert model_off.alt_stream is None and streams == [] and seen == [None, None, None]
