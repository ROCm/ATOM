# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU coverage for Muse DFlash2 guard paths (no GPU kernels launched)."""

from __future__ import annotations

import enum
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def mods():
    added_str_enum = False
    if not hasattr(enum, "StrEnum"):

        class _StrEnum(str, enum.Enum):
            def __str__(self):
                return str(self.value)

        enum.StrEnum = _StrEnum
        added_str_enum = True
    try:
        with atom_without_aiter() as load:
            yield {
                "dflash2": load("atom.models.muse_spark.dflash2"),
                "dba": load("atom.model_ops.attentions.dspark_block_attn"),
                "proposer": load("atom.spec_decode.dspark_proposer"),
                "runner": load("atom.model_engine.model_runner"),
                "verify_head": load("atom.model_ops.verify_head"),
            }
    finally:
        if added_str_enum:
            del enum.StrEnum


# ---- fused conv.finish + add_rmsnorm eligibility ---------------------------------------


def _conv_eligible_args():
    conv = SimpleNamespace(
        kernel_size=2,
        block_width=4,
        hidden_size=4,
        base_kernel=SimpleNamespace(dtype=torch.bfloat16),
    )
    out = SimpleNamespace(
        is_cuda=True,
        dtype=torch.bfloat16,
        shape=(2, 8),
        numel=lambda: 16,
        is_contiguous=lambda: True,
    )
    out_coef = SimpleNamespace(dtype=torch.bfloat16)
    residual = SimpleNamespace(
        dtype=torch.bfloat16,
        shape=(16, 4),
        is_contiguous=lambda: True,
    )
    weight = SimpleNamespace(
        dtype=torch.bfloat16,
        shape=(4,),
        numel=lambda: 4,
        is_contiguous=lambda: True,
    )
    norm = SimpleNamespace(
        weight=weight,
        x_pad_to_multiple=0,
        fused_allreduce=False,
        use_fused_quant=False,
    )
    return conv, out, out_coef, residual, norm


def test_fuse_conv_finish_norm_eligibility_gates(mods, monkeypatch):
    mod = mods["dflash2"]
    eligible = mod.MuseSparkDFlash2DecoderLayer._fuse_conv_finish_norm_eligible
    monkeypatch.setattr(mod.envs, "ATOM_USE_MODEL_SENSITIVE_RMSNORM", False)

    with torch.no_grad():
        assert eligible(*_conv_eligible_args()) is True

        # Residual is required for a fused add + norm.
        conv, out, coef, residual, norm = _conv_eligible_args()
        assert not eligible(conv, out, coef, None, norm)

        # Only the CUDA, no-grad, two-tap bf16 kernel path is fused.
        conv, out, coef, residual, norm = _conv_eligible_args()
        out.is_cuda = False
        assert not eligible(conv, out, coef, residual, norm)

        conv, out, coef, residual, norm = _conv_eligible_args()
        conv.kernel_size = 3
        assert not eligible(conv, out, coef, residual, norm)

        conv, out, coef, residual, norm = _conv_eligible_args()
        out.dtype = torch.float32
        assert not eligible(conv, out, coef, residual, norm)

        conv, out, coef, residual, norm = _conv_eligible_args()
        norm.weight = None
        assert not eligible(conv, out, coef, residual, norm)

        conv, out, coef, residual, norm = _conv_eligible_args()
        norm.x_pad_to_multiple = 16
        assert not eligible(conv, out, coef, residual, norm)

        conv, out, coef, residual, norm = _conv_eligible_args()
        norm.fused_allreduce = True
        assert not eligible(conv, out, coef, residual, norm)

        conv, out, coef, residual, norm = _conv_eligible_args()
        norm.use_fused_quant = True
        assert not eligible(conv, out, coef, residual, norm)

        monkeypatch.setattr(mod.envs, "ATOM_USE_MODEL_SENSITIVE_RMSNORM", True)
        conv, out, coef, residual, norm = _conv_eligible_args()
        assert not eligible(conv, out, coef, residual, norm)


# ---- TP4 auxiliary tap slicing ---------------------------------------------------------


def test_tp4_fc_input_builds_only_this_ranks_slice(mods):
    cls = mods["dflash2"].MuseSparkDFlash2
    concat_calls = []

    def concat_taps(taps):
        concat_calls.append(len(taps))
        return torch.cat(tuple(taps), dim=-1)

    taps = [
        torch.tensor([[0, 1], [10, 11]]),
        torch.tensor([[2, 3], [12, 13]]),
        torch.tensor([[4, 5], [14, 15]]),
    ]

    def run(tp_rank, tp_size=2, row_sharded=True, input_taps=taps):
        obj = SimpleNamespace(
            _fc_row_sharded=row_sharded,
            hidden_size=2,
            concat_taps=concat_taps,
            fc=SimpleNamespace(tp_size=tp_size, tp_rank=tp_rank, input_size=3),
        )
        return cls._fc_input(obj, input_taps)

    rank0 = run(0)
    assert rank0.tolist() == [[0, 1, 2], [10, 11, 12]]
    rank1 = run(1)
    assert rank1.tolist() == [[3, 4, 5], [13, 14, 15]]
    assert concat_calls == []

    # A single tap slices directly; uneven pre-joined taps concat then slice.
    joined = [torch.tensor([[0, 1, 2, 3, 4, 5], [10, 11, 12, 13, 14, 15]])]
    assert run(1, input_taps=joined).tolist() == [[3, 4, 5], [13, 14, 15]]

    uneven = [
        torch.tensor([[0, 1, 2, 3], [10, 11, 12, 13]]),
        torch.tensor([[4, 5], [14, 15]]),
    ]
    assert run(1, input_taps=uneven).tolist() == [[3, 4, 5], [13, 14, 15]]
    assert concat_calls == [2]

    # Replicated layouts (non-TP4 or tp==1) keep concatenating every tap.
    assert run(1, row_sharded=False).shape == (2, 6)
    assert run(0, tp_size=1).shape == (2, 6)


# ---- Gluon gate sliding-window compatibility -----------------------------------------


def test_gluon_gate_drops_sliding_window_for_older_aiter(mods, monkeypatch):
    dba = mods["dba"]
    calls = []

    def old_gate(**kwargs):
        calls.append(dict(kwargs))
        if "sliding_window" in kwargs:
            raise TypeError("unexpected keyword argument 'sliding_window'")
        return True

    monkeypatch.setattr(
        dba.ua, "unified_attention_gluon_supported", old_gate, raising=False
    )
    assert dba.gluon_takes_pool_dtype_q(64, 1024, torch.float8_e4m3fn, window_left=100)
    assert len(calls) == 2
    assert calls[0]["sliding_window"] is True
    assert "sliding_window" not in calls[1]
    assert dba.gluon_takes_pool_dtype_q(64, 1024, torch.float8_e4m3fn)
    assert "sliding_window" not in calls[-1]

    def broken_gate(**kwargs):
        raise TypeError("unexpected keyword argument 'other'")

    monkeypatch.setattr(
        dba.ua, "unified_attention_gluon_supported", broken_gate, raising=False
    )
    with pytest.raises(TypeError, match="other"):
        dba.gluon_takes_pool_dtype_q(64, 1024, torch.float8_e4m3fn)


def test_window_walk_refuses_another_pool(mods):
    read = mods["dba"].DSparkGQAWindowWalkAttention(
        num_query_heads=16,
        num_kv_heads=2,
        head_size=128,
        block_size=16,
        kv_dtype=torch.bfloat16,
        softmax_scale=1.0,
        window=8,
    )
    cache = torch.empty(4, 32, 2, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="a K cache"):
        read.check_cache(cache, cache)


# ---- context-KV CUDA graph gating ------------------------------------------------------


def _bound_write(proposer_cls, writer):
    func = {
        "pooled": proposer_cls._write_pooled_context,
        "window": proposer_cls._write_window_state_context,
    }.get(writer, lambda self, *args, **kwargs: None)
    return func.__get__(object(), proposer_cls)


def _proposer_state(proposer_cls, **overrides):
    values = {
        "model": SimpleNamespace(
            supports_context_kv_graph=True,
            kv_pool_spec=SimpleNamespace(needs_own_ctx_slots=lambda config: False),
        ),
        "_with_draft": True,
        "_captures_aux": True,
        "_relayed_aux": None,
        "config": SimpleNamespace(pipeline_parallel_size=1),
        "runner": SimpleNamespace(forward_vars={"positions": None}),
        "_write_context": _bound_write(proposer_cls, "pooled"),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_context_kv_graph_capability_gating(mods):
    cls = mods["proposer"].DSparkProposer

    assert cls._context_kv_graph_capable(_proposer_state(cls)) is True

    window = _proposer_state(
        cls,
        _write_context=_bound_write(cls, "window"),
        runner=SimpleNamespace(forward_vars={"draft_ring_slots": object()}),
    )
    assert cls._context_kv_graph_capable(window) is True

    no_ring = _proposer_state(
        cls,
        _write_context=_bound_write(cls, "window"),
        runner=SimpleNamespace(forward_vars={}),
    )
    assert cls._context_kv_graph_capable(no_ring) is False

    assert cls._context_kv_graph_capable(_proposer_state(cls, model=None)) is False
    assert (
        cls._context_kv_graph_capable(_proposer_state(cls, _with_draft=False)) is False
    )
    assert (
        cls._context_kv_graph_capable(
            _proposer_state(
                cls,
                model=SimpleNamespace(
                    supports_context_kv_graph=False, kv_pool_spec=None
                ),
            )
        )
        is False
    )
    assert (
        cls._context_kv_graph_capable(_proposer_state(cls, _captures_aux=False))
        is False
    )
    assert (
        cls._context_kv_graph_capable(_proposer_state(cls, _relayed_aux=object()))
        is False
    )
    assert (
        cls._context_kv_graph_capable(
            _proposer_state(cls, config=SimpleNamespace(pipeline_parallel_size=2))
        )
        is False
    )
    assert (
        cls._context_kv_graph_capable(
            _proposer_state(
                cls,
                model=SimpleNamespace(
                    supports_context_kv_graph=True,
                    kv_pool_spec=SimpleNamespace(
                        needs_own_ctx_slots=lambda config: True
                    ),
                ),
            )
        )
        is False
    )
    assert (
        cls._context_kv_graph_capable(
            _proposer_state(cls, _write_context=_bound_write(cls, "other"))
        )
        is False
    )


class _Graphs:
    def __init__(self, keys=()):
        self.keys = set(keys)
        self.recorded = []
        self.replayed = []

    def __contains__(self, key):
        return key in self.keys

    def record(self, forward, key):
        out = forward()
        self.keys.add(key)
        self.recorded.append((key, out))
        return out

    def replay(self, key):
        self.replayed.append(key)


def test_replay_context_kv_gating(mods, monkeypatch):
    proposer_mod = mods["proposer"]
    cls = proposer_mod.DSparkProposer
    positions = torch.zeros(8, dtype=torch.int64)
    hidden = torch.zeros(8, 4, dtype=torch.bfloat16)
    slot = torch.arange(8, dtype=torch.int64)
    graphs = _Graphs({1})

    def state(**overrides):
        fv = {
            "positions": SimpleNamespace(gpu=positions),
            "outputs": hidden,
            "slot_mapping": SimpleNamespace(gpu=slot),
        }
        values = {
            "_context_kv_graphs": graphs,
            "_context_kv_graph_capable": lambda: True,
            "runner": SimpleNamespace(enforce_eager=False, forward_vars=fv),
            "draft_tokens_per_seq": 8,
            "_write_context": _bound_write(cls, "pooled"),
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    context = SimpleNamespace(is_prefill=False, is_dummy_run=False)
    metadata = SimpleNamespace(served_by_round=False, slot_mapping=slot)
    fp = SimpleNamespace(context=context, attn_metadata=metadata)
    monkeypatch.setattr(proposer_mod, "get_forward_context", lambda: fp)
    monkeypatch.setattr(proposer_mod, "pcp_aux_rows", lambda n: None)

    assert cls._replay_context_kv(state(), positions, hidden) is True
    assert graphs.replayed == [1]

    graphs.replayed.clear()
    assert (
        cls._replay_context_kv(
            state(
                runner=SimpleNamespace(
                    enforce_eager=True,
                    forward_vars={
                        "positions": SimpleNamespace(gpu=positions),
                        "outputs": hidden,
                        "slot_mapping": SimpleNamespace(gpu=slot),
                    },
                )
            ),
            positions,
            hidden,
        )
        is False
    )
    assert (
        cls._replay_context_kv(
            state(_context_kv_graph_capable=lambda: False), positions, hidden
        )
        is False
    )
    assert (
        cls._replay_context_kv(state(_context_kv_graphs=None), positions, hidden)
        is False
    )
    assert (
        cls._replay_context_kv(
            state(_context_kv_graphs=_Graphs({4})), positions, hidden
        )
        is False
    )
    assert (
        cls._replay_context_kv(state(), torch.zeros(7, dtype=torch.int64), hidden)
        is False
    )
    assert (
        cls._replay_context_kv(
            state(), positions, torch.zeros(8, 4, dtype=torch.bfloat16)
        )
        is False
    )

    context.is_prefill = True
    assert cls._replay_context_kv(state(), positions, hidden) is False
    context.is_prefill = False
    context.is_dummy_run = True
    assert cls._replay_context_kv(state(), positions, hidden) is False
    context.is_dummy_run = False
    metadata.served_by_round = True
    assert cls._replay_context_kv(state(), positions, hidden) is False
    metadata.served_by_round = False
    metadata.slot_mapping = slot.clone()
    assert cls._replay_context_kv(state(), positions, hidden) is False
    metadata.slot_mapping = slot
    monkeypatch.setattr(proposer_mod, "pcp_aux_rows", lambda n: 4)
    assert cls._replay_context_kv(state(), positions, hidden) is False
    monkeypatch.setattr(proposer_mod, "pcp_aux_rows", lambda n: None)
    assert graphs.replayed == []


# ---- verify-head graph gating ----------------------------------------------------------


class _Head:
    def __init__(self, supports=True, result=None):
        self.supports_lm_head_graph = supports
        self.calls = []
        self.result = result

    def sample_token_ids(self, hidden):
        self.calls.append(hidden)
        return self.result


def test_record_lm_head_graph_gating(mods):
    ModelRunner = mods["runner"].ModelRunner
    outputs = torch.arange(32, dtype=torch.float32).view(8, 4)

    def runner(head, graphs=None):
        return SimpleNamespace(
            verify_head=head,
            _lm_head_graphs=graphs,
            forward_vars={"outputs": outputs},
        )

    head = _Head(result=SimpleNamespace(kind="verified"))
    graphs = _Graphs()
    ModelRunner._record_lm_head_graph(
        runner(head), 4, outputs, warmed=object(), graphs=graphs
    )
    assert graphs.keys == {4}
    assert len(head.calls) == 1 and head.calls[0].data_ptr() == outputs.data_ptr()
    assert head.calls[0].shape[0] == 4

    # Existing bucket, unsupported head, missing warm-up, short output, absent
    # head, or no graph store all decline to record.
    cases = [
        (runner(head), 4, object(), _Graphs({4})),
        (runner(_Head(supports=False)), 4, object(), _Graphs()),
        (runner(head), 4, None, _Graphs()),
        (runner(head), 9, object(), _Graphs()),
        (runner(None), 4, object(), _Graphs()),
        (runner(head, graphs=None), 4, object(), None),
    ]
    for r, rows, warmed, g in cases:
        calls_before = len(r.verify_head.calls) if r.verify_head is not None else 0
        ModelRunner._record_lm_head_graph(r, rows, outputs, warmed, graphs=g)
        if g is not None:
            assert len(g.recorded) == 0
        if r.verify_head is not None:
            assert len(r.verify_head.calls) == calls_before

    # Passing graphs=None falls back to the runner's stored graph set.
    stored = _Graphs()
    r = runner(head, graphs=stored)
    ModelRunner._record_lm_head_graph(r, 4, outputs, object(), graphs=None)
    assert stored.keys == {4}


def test_supports_lm_head_graph_defaults_and_can_replay_gating(mods, monkeypatch):
    vh = mods["verify_head"]
    assert vh.VerifyHead.supports_lm_head_graph is False
    assert vh.ArgmaxVerifyHead.supports_lm_head_graph is False

    runner_mod = mods["runner"]
    ModelRunner = runner_mod.ModelRunner
    outputs = torch.arange(32, dtype=torch.float32).view(8, 4)
    hidden = outputs[:4]
    context = SimpleNamespace(is_prefill=False, is_draft=False)
    monkeypatch.setattr(
        runner_mod,
        "get_forward_context",
        lambda: SimpleNamespace(context=context),
    )
    graphs = _Graphs({4})
    head = _Head()

    def state(**overrides):
        values = {
            "_lm_head_graphs": graphs,
            "verify_head": head,
            "enforce_eager": False,
            "forward_vars": {"outputs": outputs},
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    assert ModelRunner._can_replay_lm_head(state(), hidden, True) is True

    assert ModelRunner._can_replay_lm_head(state(), hidden, False) is False
    assert (
        ModelRunner._can_replay_lm_head(
            state(verify_head=_Head(supports=False)), hidden, True
        )
        is False
    )
    assert (
        ModelRunner._can_replay_lm_head(state(enforce_eager=True), hidden, True)
        is False
    )
    assert (
        ModelRunner._can_replay_lm_head(state(_lm_head_graphs=None), hidden, True)
        is False
    )
    assert (
        ModelRunner._can_replay_lm_head(state(verify_head=None), hidden, True) is False
    )
    assert ModelRunner._can_replay_lm_head(state(), outputs[:3], True) is False
    assert (
        ModelRunner._can_replay_lm_head(
            state(), torch.zeros(4, 4, dtype=torch.float32), True
        )
        is False
    )
    assert ModelRunner._can_replay_lm_head(state(), outputs[:4].t(), True) is False

    monkeypatch.setattr(
        runner_mod,
        "get_forward_context",
        lambda: SimpleNamespace(context=None),
    )
    assert ModelRunner._can_replay_lm_head(state(), hidden, True) is False
    monkeypatch.setattr(
        runner_mod,
        "get_forward_context",
        lambda: SimpleNamespace(context=context),
    )
    context.is_prefill = True
    assert ModelRunner._can_replay_lm_head(state(), hidden, True) is False
    context.is_prefill = False
    context.is_draft = True
    assert ModelRunner._can_replay_lm_head(state(), hidden, True) is False


# ---- candidate selector ---------------------------------------------------------------


@pytest.mark.parametrize("gfx", ["gfx1250", "gfx950", "gfx942"])
def test_fused_walks_use_tgemm_only_on_gfx1250(mods, monkeypatch, gfx):
    mod = mods["dflash2"]
    monkeypatch.setattr(mod, "get_gfx_runtime", lambda: gfx)
    selector = mod.CandidateSelector(
        hidden_size=4, vocab_size=8, state_rank=2, top_k=4, dtype=torch.bfloat16
    )
    hidden = torch.arange(24, dtype=torch.bfloat16).view(2, 3, 4)
    expected = selector.hidden_projection(hidden)
    calls = []

    def mm(x, weight, bias):
        calls.append(x.shape)
        assert weight is selector.hidden_projection.weight and bias is None
        return torch.nn.functional.linear(x, weight)

    # Inspect the actual projection handed to each Triton kernel on a CPU host.
    def capture(_ids, _logits, proj, *args):
        return proj

    monkeypatch.setattr(mod, "tgemm", SimpleNamespace(mm=mm))
    monkeypatch.setattr(mod, "candidate_walk", capture)
    monkeypatch.setattr(mod, "candidate_walk_sampled", capture)
    sampling = SimpleNamespace(
        q_store=None, q_row_base=None, temperatures=None, seed=None
    )
    greedy = selector.greedy_path_fused(None, None, hidden, None)
    sampled = selector.sample_path_fused(None, None, hidden, None, sampling)
    torch.testing.assert_close(greedy, expected)
    torch.testing.assert_close(sampled, expected)
    assert calls == ([(6, 4), (6, 4)] if gfx == "gfx1250" else [])


def test_candidate_selector_fused_walk_supported_and_greedy_path(mods):
    sel_mod = mods["dflash2"]
    selector = sel_mod.CandidateSelector(
        hidden_size=4, vocab_size=8, state_rank=2, top_k=4, dtype=torch.bfloat16
    )
    hidden_cpu = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
    assert selector.fused_walk_supported(hidden_cpu) is False

    hidden_cuda = SimpleNamespace(dtype=torch.bfloat16, is_cuda=True)
    assert selector.fused_walk_supported(hidden_cuda) is True
    assert (
        selector.fused_walk_supported(
            SimpleNamespace(dtype=torch.float32, is_cuda=True)
        )
        is False
    )

    bad_k = sel_mod.CandidateSelector(
        hidden_size=4, vocab_size=8, state_rank=2, top_k=3, dtype=torch.bfloat16
    )
    assert bad_k.fused_walk_supported(hidden_cuda) is False
    bad_r = sel_mod.CandidateSelector(
        hidden_size=4, vocab_size=8, state_rank=3, top_k=4, dtype=torch.bfloat16
    )
    assert bad_r.fused_walk_supported(hidden_cuda) is False
    bad_contig = sel_mod.CandidateSelector(
        hidden_size=4, vocab_size=8, state_rank=2, top_k=4, dtype=torch.bfloat16
    )
    bad_contig.predecessor_codebook = torch.nn.Parameter(
        torch.zeros((2, 8), dtype=torch.bfloat16).t()
    )
    assert bad_contig.fused_walk_supported(hidden_cuda) is False

    # Zero transition weights reduce greedy_path to per-position unary argmax.
    with torch.no_grad():
        selector.predecessor_codebook.zero_()
        selector.successor_codebook.zero_()
        selector.hidden_projection.weight.zero_()
    candidate_ids = torch.tensor([[[1, 4], [2, 3]]], dtype=torch.int64)
    unary_logits = torch.tensor([[[0.1, 0.9], [0.8, 0.2]]])
    hidden = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
    anchor = torch.tensor([0], dtype=torch.int64)
    path = selector.greedy_path(candidate_ids, unary_logits, hidden, anchor)
    assert path.dtype == torch.int64
    assert path.tolist() == [[4, 2]]
