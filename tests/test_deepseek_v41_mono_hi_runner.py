# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ModelRunner's two generic switches DeepSeek-V4.1's hi path uses, and the hi verify head's sampling rows.

- The verify head (``VerifyHead``): a decode graph records the forward alone; after it, ``run_lm_head`` takes the
  verify head's output ids and spec status where they stand for the step (``VerifyHead.samples_step``), else the
  logits. ``postprocess`` broadcasts the ids over TP unless the head's agree on every rank, and takes the next
  step's ids from the broadcast ones.
- The deferrable status wait: an attention builder that advances the step from the device-resident verdict
  (``consumes_device_verdict``) has the runner build it from zero counts and take the status after the target's launch.
- In-place weight updates (``weight_refresh``): a derived weight is rebuilt in place, its address kept; the bind-time
  audit passes a pointer in a parameter's storage or a registered derived buffer and names any other, raised under a
  runner that takes weight updates; ATOM's own copies of the weights are refreshed in place
  (``refresh_model_copies``). The hi hook registers what it packs (the aliased plain tensors
  excluded), its draft context write reads the draft stages' own ``wkv`` packs, its compressor its norms in place, and
  nothing aliases a buffer.

Pure Python against stand-ins: no Triton, AITER or FlyDSL."""

import ast
import inspect
import textwrap
import types
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn

from atom.models.deepseek_v41.mono.weight_refresh import (
    DerivedWeights,
    ParameterStorage,
)
from atom.mono.runtime.consensus import MonoUnsupported


@pytest.fixture(scope="module")
def load():
    """``importlib.import_module`` under the module's ``atom_without_aiter``: the tests above the hi hook's import
    through it."""
    with atom_without_aiter() as load:
        yield load


@pytest.fixture(scope="module")
def runner_module(load):
    return load("atom.model_engine.model_runner")


class _Logits:
    """A model whose head is its logits."""

    def compute_logits(self, hidden_states):
        return hidden_states + 1


def _graph_head(runner_module, verified=None):
    """Read the in-graph output at its captured width."""

    class Head(runner_module.VerifyHead):
        def samples_step(self, batch, spec, rows):
            return rows == verified.token_ids.numel()

        def sample_token_ids(self, hidden):
            assert hidden.shape[0] == verified.token_ids.numel()
            return verified

    return Head()


def _runner(runner_module, model):
    """A runner with ``model`` installed, its verify head bound as ``ModelRunner.__init__`` binds it."""
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner._return_routed_experts = False
    runner._routed_experts_capturer = None
    runner.model = model
    runner.rejection_sampler = SimpleNamespace(synthetic_acceptance_rates=None)
    runner._bind_verify_head()
    return runner


# ---- the verify head


def test_a_model_without_a_verify_head_binds_none(runner_module):
    assert _runner(runner_module, _Logits()).verify_head is None


def test_the_models_own_verify_head_is_bound(runner_module):
    model = _Logits()
    model.verify_head = _graph_head(runner_module)
    assert _runner(runner_module, model).verify_head is model.verify_head


def test_the_recorded_forward_is_the_forward_alone(runner_module):
    """``capture_cudagraph`` records the forward without its head (the head runs eagerly after a replay,
    ``run_lm_head``); its warmup runs the verify head once, so its kernels build before serving.
    """
    src = textwrap.dedent(
        inspect.getsource(runner_module.ModelRunner.capture_cudagraph)
    )
    (full,) = [
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.FunctionDef) and n.name == "full_forward"
    ]
    body = ast.unparse(full)
    assert "compute_logits" not in body and "sample_token_ids" not in body
    assert "self.verify_head.sample_token_ids(outputs[:running_tokens])" in src


@pytest.mark.parametrize("bs, nb", [(2, 2), (2, 4)])
def test_postprocess_takes_the_verify_and_the_broadcast_ids(
    monkeypatch, runner_module, bs, nb
):
    """A step the verify head stands for: its output ids and spec status (the step's requests: the first of a padded
    bucket's) in place of the samplers'; the ids are broadcast over TP and every id that feeds the next step (the
    next forward's ids, the drafter's anchors) is taken from the broadcast ids, at the spec status's accepted counts,
    as on every other step."""
    spec = SimpleNamespace(
        num_spec_steps=5,
        bonus_logits_indices=torch.tensor([5, 11]),
        target_logits_indices=torch.arange(10),
    )
    monkeypatch.setattr(
        runner_module,
        "get_forward_context",
        lambda: SimpleNamespace(spec_decode_metadata=spec),
    )
    # rank 0's ids, as a rank that is not rank 0 receives them
    rank0 = torch.arange(bs * 6, dtype=torch.int32).view(bs, 6) + 100
    broadcasts = []
    monkeypatch.setattr(
        runner_module,
        "get_tp_group",
        lambda: SimpleNamespace(
            world_size=4, broadcast=lambda t, src: broadcasts.append(t) or rank0
        ),
    )
    monkeypatch.setattr(runner_module, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(runner_module, "pcp_is_enabled", lambda: False)
    monkeypatch.setattr(runner_module, "sp_is_enabled", lambda: False)
    out = torch.zeros(nb, 6, dtype=torch.int32)  # this rank's own picks
    spec_status = torch.zeros(3, nb, dtype=torch.int32)
    spec_status[:, :bs] = torch.tensor([[3, 5], [2, 0], [3, 11]], dtype=torch.int32)
    sent, proposed = [], []

    class Stop(Exception):
        pass

    def propose(batch, input_ids, hidden, next_token_ids, num_reject, anchors):
        proposed.append(next_token_ids)
        # the spec status's own anchor row (``commit_speculative_state`` sees the verify's buffer)
        assert anchors.data_ptr() == spec_status[2].data_ptr()
        assert anchors.tolist() == [3, 11]
        raise Stop

    model = _Logits()
    model.verify_head = _graph_head(
        runner_module, SimpleNamespace(token_ids=out, spec_status=spec_status)
    )
    runner = _runner(runner_module, model)
    runner.tokenID_processor = SimpleNamespace(
        is_deferred_out=True,
        is_pd_producer=False,
        prev_batch=None,
        prev_rejected_num=None,
        prev_bonus_num=None,
        prepare_sampled_ids=lambda *a, **kw: ({7: (3,), 8: (5,), -1: 1}, None, None),
        spec_status_queue=SimpleNamespace(send=lambda t, **kw: sent.append(t)),
        input_ids=SimpleNamespace(gpu=torch.zeros(16, dtype=torch.int32)),
    )
    runner.forward_done_event = SimpleNamespace(record=lambda stream=None: None)
    runner._served = None  # (no step override served this step)
    runner._settle_outputs = None
    runner.drafter = SimpleNamespace(context_kv_only=False, lossless=None)
    runner.structured_output = None
    runner.propose_draft_token_ids = propose
    batch = SimpleNamespace(
        total_seqs_num=bs,
        total_tokens_num=12,
        num_spec_step=5,
        any_logprobs=False,
        structured_requests={},
        required_channel=None,
    )
    hidden = torch.zeros(nb * 6, 4)
    sampling = runner_module._step_sampling(batch, None, None, None, True, False)
    with pytest.raises(Stop):
        runner.postprocess(
            batch,
            sampling,
            runner.run_lm_head(batch, hidden, sampling),
            hidden_states=hidden,
        )
    assert len(broadcasts) == 1 and broadcasts[0].shape == (bs, 6)
    assert broadcasts[0].data_ptr() == out.data_ptr()
    assert sent[0].tolist() == [[3, 5], [2, 0]]
    # rank 0's ids at each request's accepted count (3 and 5), not this rank's picks
    assert proposed[0].tolist() == [103, 111]
    assert runner.tokenID_processor.prev_token_ids is proposed[0]


# ---- the deferrable status wait


def test_no_builder_consumes_the_device_verdict_by_default(load):
    backends = load("atom.model_ops.attentions.backends")
    builder = backends.AttentionMetadataBuilder
    assert not builder.consumes_device_verdict(None, None, 6)


def _processor(runner_module):
    """A token processor as ``prepare_input_ids`` sees it, a prefill batch's (``_stage_input_ids`` stubbed)."""
    processor = object.__new__(runner_module.tokenIDProcessor)
    processor.return_routed_experts = False
    processor.runner = SimpleNamespace(h2d_groups=None)  # (no publication registry)
    processor.batch_info = SimpleNamespace(np=np.zeros(3, dtype=np.int32))
    processor.draft_tokens_per_seq = 0
    processor._stage_input_ids = lambda batch, q, group: ("ids", None)
    processor.recv_spec_status = mock.Mock(
        return_value=(np.array([2, 1], np.int32), np.array([1, 0], np.int32))
    )
    processor.prev_batch = SimpleNamespace(total_seqs_num=2)
    processor.spec_status_owed = False
    return processor


def _output_batch():
    return SimpleNamespace(
        total_seqs_num=2, total_tokens_num=12, produces_output=lambda: True
    )


def test_a_step_that_consumes_the_device_verdict_waits_after_the_launch(runner_module):
    """Built from zero counts (one a request of the forward the status is for), the wait owed; taken once, after."""
    processor = _processor(runner_module)
    cls = runner_module.tokenIDProcessor
    cls.prepare_input_ids(processor, _output_batch(), 6, None, defer_spec_status=True)
    processor.recv_spec_status.assert_not_called()
    assert processor.prev_rejected_num.tolist() == [0, 0] and processor.spec_status_owed
    assert processor.prev_bonus_num.tolist() == [0, 0]
    assert processor.prev_bonus_num is not processor.prev_rejected_num
    cls.take_deferred_spec_status(processor)
    processor.recv_spec_status.assert_called_once()
    assert (
        processor.prev_rejected_num.tolist() == [2, 1]
        and not processor.spec_status_owed
    )
    cls.take_deferred_spec_status(processor)
    processor.recv_spec_status.assert_called_once()


def test_any_other_step_waits_where_it_did(runner_module):
    processor = _processor(runner_module)
    runner_module.tokenIDProcessor.prepare_input_ids(
        processor, _output_batch(), 6, None
    )
    processor.recv_spec_status.assert_called_once()
    assert processor.prev_rejected_num.tolist() == [2, 1]
    assert not processor.spec_status_owed


def test_the_builder_decides_the_deferral_before_the_input_ids(runner_module):
    """``prepare_model`` asks the attention builder once a step and hands its answer to ``prepare_input_ids``."""
    src = textwrap.dedent(inspect.getsource(runner_module.ModelRunner.prepare_model))
    ask = src.index("self.attn_metadata_builder.consumes_device_verdict(")
    assert ask < src.index("self.tokenID_processor.prepare_input_ids(")
    assert "defer_spec_status=self.spec_status_deferred" in src


@pytest.mark.parametrize("cls", ["ModelRunner", "RapidServeModelRunner"])
def test_the_deferred_wait_follows_every_target_launch(runner_module, cls):
    """Each ``forward`` that runs a step takes the deferred status right after ``run_model`` (the target's launch),
    at that one call site."""
    tree = ast.parse(
        textwrap.dedent(inspect.getsource(getattr(runner_module, cls).forward))
    )
    found = 0
    for node in ast.walk(tree):
        for field in ("body", "orelse"):
            body = getattr(node, field, None)
            if not isinstance(body, list):
                continue
            for i, s in enumerate(body):
                if isinstance(s, (ast.Assign, ast.Expr)) and "self.run_model(" in (
                    ast.unparse(s)
                ):
                    nxt = ast.unparse(body[i + 1])
                    assert nxt.startswith("if self.spec_status_deferred:")
                    assert "self.tokenID_processor.take_deferred_spec_status()" in nxt
                    found += 1
    assert found == 1


# ---- the head's sampling rows (``HiLayers.set_head_sampling``)


class _Event:
    def synchronize(self):
        pass

    def record(self):
        pass


def _sampling_hook(load):
    """``HiLayers`` with only ``set_head_sampling``'s state, as ``_head_tables`` lays it out: two launches of 6 rows
    (a 2-request split) and one of 12 (a wide head), each block its rows' (T, top_p) then the seed's two words.
    """
    hr = load("atom.models.deepseek_v41.mono.hi_runner")
    m = object.__new__(hr.HiLayers)
    m.par_blocks, off = {}, 0
    for key, (r0, n) in {(12, 0): (0, 6), (12, 1): (6, 6), (24, 0): (0, 12)}.items():
        m.par_blocks[key] = (off, r0, n)
        off += 2 * n + 2
    m.par_last = np.zeros(off, dtype=np.int32)
    for o, _, n in m.par_blocks.values():
        m.par_last[o + 2 * n : o + 2 * n + 2] = (7, 9)  # (the seed words)
    m.par_rows = 12
    m.head_par = torch.from_numpy(m.par_last.copy())
    m.par_ring = [torch.zeros(off, dtype=torch.int32) for _ in range(4)]
    m.par_events = [_Event() for _ in range(4)]
    m.par_next = 0
    m.par_row_buf = np.zeros((m.par_rows, 2), dtype=np.float32)
    m.par_work = m.par_last.copy()
    m.par_work_f = m.par_work.view(np.float32)
    m.par_ring_np = [t.numpy() for t in m.par_ring]
    return m


def test_set_head_sampling_fills_persistent_buffers_in_place(load, monkeypatch):
    """Request i's (T, top_p) on its rows, into the same host buffers every step (nothing allocated); one staged
    copy when they change, none when they do not; greedy (None) zeroes the rows and keeps the seed words.
    """
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    m = _sampling_hook(load)
    bufs = (m.par_row_buf, m.par_work, m.par_last, *m.par_ring_np)
    temps = np.asarray([0.7, 0.5], dtype=np.float32)
    top_ps = np.asarray([0.9, 1.0], dtype=np.float32)
    assert m.set_head_sampling(temps, top_ps, np.asarray([6, 6], dtype=np.int32))
    par = m.head_par.numpy().view(np.float32)
    for o, r0, n in m.par_blocks.values():
        rows = par[o : o + 2 * n].reshape(n, 2)
        want_t = [0.7 if r < 6 else 0.5 for r in range(r0, r0 + n)]
        want_p = [0.9 if r < 6 else 1.0 for r in range(r0, r0 + n)]
        assert rows[:, 0].tolist() == pytest.approx(want_t)
        assert rows[:, 1].tolist() == pytest.approx(want_p)
        assert m.head_par[o + 2 * n : o + 2 * n + 2].tolist() == [7, 9]
    assert m.par_next == 1
    # unchanged: nothing staged
    assert m.set_head_sampling(temps, top_ps, np.asarray([6, 6], dtype=np.int32))
    assert m.par_next == 1
    # one request of 3 rows: the rows past it greedy
    assert m.set_head_sampling(temps[:1], top_ps[:1], np.asarray([3], dtype=np.int32))
    o, r0, n = m.par_blocks[24, 0]
    rows = m.head_par.numpy().view(np.float32)[o : o + 2 * n].reshape(n, 2)
    assert rows[:, 0].tolist() == pytest.approx([0.7] * 3 + [0.0] * 9)
    assert m.par_next == 2
    # greedy
    assert m.set_head_sampling(None, None, None)
    for o, _, n in m.par_blocks.values():
        assert not m.head_par[o : o + 2 * n].any()
        assert m.head_par[o + 2 * n : o + 2 * n + 2].tolist() == [7, 9]
    assert all(
        a is b
        for a, b in zip(bufs, (m.par_row_buf, m.par_work, m.par_last, *m.par_ring_np))
    )


# ---- in-place weight updates (``weight_refresh``)

BF16, HIDDEN, KV_DIM = torch.bfloat16, 5120, 512


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.Parameter(torch.arange(8, dtype=torch.float32), False)
        self.w = nn.Parameter(torch.arange(32, dtype=torch.float32).view(4, 8), False)


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = _Block()


def _packed(block):
    """A derived copy of ``block.w``: re-laid out (transposed) and re-encoded."""
    return (block.w.t() * 2).contiguous()


def _register(derived, block, packed):
    return derived.register(
        "packed w", (block.w,), {"w.p": packed}, lambda: packed.copy_(_packed(block))
    )


def test_a_rebuild_rederives_every_entry_in_place():
    model, derived = _Model(), DerivedWeights()
    packed = _packed(model.block)
    _register(derived, model.block, packed)
    scaled = model.block.norm * 2
    derived.register(
        "norm x2",
        (model.block.norm,),
        {"n": scaled},
        lambda: scaled.copy_(model.block.norm * 2),
    )
    addresses = packed.data_ptr(), scaled.data_ptr()
    model.block.w.data.copy_(torch.full((4, 8), 3.0))
    model.block.norm.data.fill_(1.0)

    report = derived.rebuild()

    assert report.rebuilt == ("packed w", "norm x2")
    assert (packed.data_ptr(), scaled.data_ptr()) == addresses
    assert torch.equal(packed, torch.full((8, 4), 6.0))
    assert torch.equal(scaled, torch.full((8,), 2.0))


def test_a_rebuild_that_moves_its_destination_raises():
    model, derived = _Model(), DerivedWeights()
    packed = _packed(model.block)

    def rebuild():
        packed.data = _packed(model.block)  # a new allocation: the old address dangles

    derived.register("moving", (model.block.w,), {"w.p": packed}, rebuild)
    with pytest.raises(RuntimeError, match="moved"):
        derived.rebuild()


def test_a_destination_inside_a_source_is_refused():
    model, derived = _Model(), DerivedWeights()
    with pytest.raises(ValueError, match="overlaps a source"):
        derived.register("self", (model.block.w,), {"w": model.block.w[0]}, print)


def test_parameter_storage_holds_views_not_copies():
    model = _Model()
    storage = ParameterStorage(model, None)
    assert model.block.w in storage
    assert model.block.w.view(-1)[3:9] in storage
    assert model.block.w.t() in storage
    assert model.block.w.clone() not in storage


def test_the_audit_passes_in_place_and_registered_pointers():
    model = _Model()
    derived = DerivedWeights(strict=True, models=(model, None))
    packed = _packed(model.block)
    _register(derived, model.block, packed)
    weights = {"norm": model.block.norm, "w rows": model.block.w[1:], "w.p": packed}

    assert derived.audit("path", weights) is None


def test_the_audit_names_an_unregistered_copy_and_a_strict_one_raises_it():
    model = _Model()
    copy = model.block.norm.float().clone()
    weights = {"norm": model.block.norm, "norm f32 copy": copy}

    why = DerivedWeights(models=(model,)).audit("V4.1 mono layer kernel", weights)

    assert "V4.1 mono layer kernel" in why and "norm f32 copy" in why
    with pytest.raises(MonoUnsupported, match="norm f32 copy"):
        DerivedWeights(strict=True, models=(model,)).audit("path", weights)


def test_the_audit_refuses_a_derived_weight_rebuilt_from_a_copy():
    model = _Model()
    derived = DerivedWeights(models=(model,))
    stale = model.block.w.clone()  # e.g. a cache derived once at load
    packed = (stale * 2).contiguous()
    derived.register("from a cache", (stale,), {"p": packed}, print)

    why = derived.audit("path", {"p": packed})

    assert "from a cache" in why and "stale copy" in why


def test_the_audit_reads_every_model_of_the_registry_whichever_path_asks():
    """A path that reads only the draft is audited against the target's parameters too: an entry another path
    registered from the target's weights is no stale copy to it."""
    target, draft = _Model(), _Model()
    derived = DerivedWeights(strict=True, models=(target, draft))
    _register(derived, target.block, _packed(target.block))
    assert derived.audit("draft path", {"draft norm": draft.block.norm}) is None


@pytest.fixture(scope="module")
def hi_load():
    """The hi hook's host modules: against the stand-ins where AITER cannot run."""
    with atom_without_aiter() as load:
        yield load


class _Stage(nn.Module):
    """A DSpark context stage as ``refresh_model_copies`` reads it: its ``wkv`` rows and scales, its KV norm."""

    def __init__(self, s: int) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.full((4, 8), float(s)), False)
        self.ws = nn.Parameter(torch.full((1, 8), float(s)), False)
        self.kv_norm = nn.LayerNorm(8)
        # a native A8 linear's shard as ``concat_linears`` fuses it
        shard = SimpleNamespace(weight=self.w, weight_scale=self.ws, native_a8_group_rows=32, input_size=8,
                                output_size=4, runs_bf16=False, bias=None)  # fmt: skip
        object.__setattr__(self, "wkv_shard", shard)


class _DSpark(nn.Module):
    """The DSpark draft's copies, built: the fused context KV, the stacked KV-tail norms, the noise row. Their
    rebuild and the row's read are ``DeepseekV41DSpark``'s own, bound here."""

    def __init__(self, load) -> None:
        super().__init__()
        self.stages = nn.ModuleList(_Stage(s) for s in range(3))
        self.embed = nn.Embedding(16, 8)
        self._embed_peer = None  # (no peer embedding bound: the table's own lookup)
        self.config = SimpleNamespace(dspark_noise_token_id=5)
        real = load("atom.models.deepseek_v41.dspark").DeepseekV41DSpark
        for name in ("built_copy", "rebuild_weight_copies", "read_noise_row"):
            object.__setattr__(self, name, types.MethodType(getattr(real, name), self))
        from atom.models.dspark_draft import concat_linears

        self._context_kv_fused = concat_linears(
            [a.wkv_shard for a in self.context_layers]
        )
        self._draft_kv_tail = (
            torch.stack([a.kv_norm.weight.detach() for a in self.stages]),
            1e-6,
        )
        self._noise_row = self.embed.weight[5].detach().clone()

    @property
    def context_layers(self):
        return list(self.stages)


def test_atoms_copies_follow_an_update_in_place(hi_load, monkeypatch):
    """``refresh_model_copies``: every copy ATOM derives from V4.1's weights at load, re-derived as ATOM derives it,
    at its address: Engram's ``gate_weight``, the blocks' packed mHC ``fn``, the draft's fused context KV and stacked
    KV-tail norms; the noise row only marked, re-read on the next step (``refresh_pending_noise_rows``).
    """
    layer = hi_load("atom.model_ops.engram.device.layer")
    mhc = hi_load("atom.model_ops.deepseek_v41.mhc_pre_delayed")
    weight_refresh = hi_load("atom.models.deepseek_v41.mono.weight_refresh")
    refresh = weight_refresh.refresh_model_copies
    monkeypatch.setattr(
        mhc, "pack_mhc_fn", lambda fn: fn * 3
    )  # (the HIP pack, stood in for)
    block = nn.Module()
    block.hc_attn_fn = nn.Parameter(torch.ones(2, 4), False)
    block.hc_ffn_fn = nn.Parameter(torch.ones(2, 4), False)
    block.hc_attn_fn_packed = block.hc_attn_fn.detach() * 3
    block.hc_ffn_fn_packed = None  # (not packed at load: nothing to refresh)
    op = layer.EngramOp.__new__(layer.EngramOp)
    nn.Module.__init__(op)
    op.q_weight = nn.Parameter(torch.full((4, 8), 2.0, dtype=BF16), False)
    op.k_weight = nn.Parameter(torch.full((4, 8), 3.0, dtype=BF16), False)
    op.gate_weight = op.q_weight.float() * op.k_weight.float()
    block.engram = op
    model, draft = nn.ModuleList([block]), _DSpark(hi_load)
    copies = [block.hc_attn_fn_packed, op.gate_weight, *draft._context_kv_fused[:2], draft._draft_kv_tail[0],
              draft._noise_row]  # fmt: skip
    addresses = [t.data_ptr() for t in copies]
    with torch.no_grad():
        block.hc_attn_fn.fill_(2.0)
        op.q_weight.fill_(5.0)
        for s, stage in enumerate(draft.stages):
            stage.w.fill_(10.0 + s)
            stage.ws.fill_(20.0 + s)
            stage.kv_norm.weight.fill_(30.0 + s)
        draft.embed.weight[5].fill_(7.0)

    done = refresh(model, draft)

    assert done == ("0.hc_attn_fn_packed", "0.engram.gate_weight", "draft._context_kv_fused", "draft._draft_kv_tail",
                    "draft._noise_row (next step)")  # fmt: skip
    assert [t.data_ptr() for t in copies] == addresses
    assert torch.equal(block.hc_attn_fn_packed, torch.full((2, 4), 6.0))
    assert block.hc_ffn_fn_packed is None
    assert torch.equal(op.gate_weight, torch.full((4, 8), 15.0))
    assert torch.equal(draft._context_kv_fused[0][4:8], torch.full((4, 8), 11.0))
    assert torch.equal(draft._context_kv_fused[1][2], torch.full((8,), 22.0))
    assert torch.equal(draft._draft_kv_tail[0][1], torch.full((8,), 31.0))
    # the sync itself reads nothing of another rank: the row waits for the next step's host side
    assert not torch.equal(draft._noise_row, torch.full((8,), 7.0))
    assert weight_refresh.refresh_pending_noise_rows() == 1
    assert torch.equal(draft._noise_row, torch.full((8,), 7.0))
    assert [t.data_ptr() for t in copies] == addresses
    assert weight_refresh.refresh_pending_noise_rows() == 0


def test_a_copy_of_another_type_is_an_error_not_a_skip(hi_load):
    """A copy the refresh no longer recognises (renamed type, another container) would be left stale with no error:
    the refresh raises instead."""
    refresh = hi_load(
        "atom.models.deepseek_v41.mono.weight_refresh"
    ).refresh_model_copies
    draft = _DSpark(hi_load)
    draft._context_kv_fused = tuple(draft._context_kv_fused)
    with pytest.raises(TypeError, match="_context_kv_fused"):
        refresh(None, draft)
    draft = _DSpark(hi_load)
    draft._context_kv_fused = None  # (not fused at load: nothing to refresh)
    draft._noise_row = None  # (not bound yet)
    assert refresh(None, draft) == ("draft._draft_kv_tail",)


def _hi_self(hi_runner, *models):
    fake = SimpleNamespace(
        _in_params=ParameterStorage(*models),
        derived=DerivedWeights(models=models),
        _weight_sets=[],
    )
    fake._register_packed = types.MethodType(hi_runner.HiLayers._register_packed, fake)
    return fake


def test_hi_registers_what_it_packs_and_rebuilds_it_in_place(hi_load):
    hi_runner = hi_load("atom.models.deepseek_v41.mono.hi_runner")
    block = nn.Linear(8, 8)
    fake = _hi_self(hi_runner, block)

    defaults = []

    def pack():
        # (what the packers assume of torch's defaults, seen from inside)
        defaults.append(torch.get_default_dtype())
        return {
            "norm.g": block.bias.detach(),
            "w.packed": (block.weight.t() * 2).contiguous(),
        }

    packed = pack()
    fake._register_packed("hi layer 0", packed, tuple(block.parameters()), pack)
    (entry,) = fake.derived.entries
    assert set(entry.dests) == {"w.packed"}  # the in-place one is not a copy
    address = packed["w.packed"].data_ptr()
    with torch.no_grad():
        block.weight.fill_(1.5)
    # serving's torch defaults: whatever dtype the caller left, no default device installed (``ModelRunner``'s init
    # ends so; an earlier test in this process may have left one, restored below)
    installed = getattr(torch._GLOBAL_DEVICE_CONTEXT, "device_context", None)
    torch.set_default_device(None)
    torch.set_default_dtype(torch.bfloat16)
    try:
        assert fake.derived.rebuild().rebuilt == ("hi layer 0",)
        # the packers saw float32; the caller's dtype is back, and no default device was installed (an explicit
        # CPU one would intercept every torch call of serving: ``_pack_defaults``)
        assert defaults[-1] == torch.float32
        assert torch.get_default_dtype() == torch.bfloat16
        assert getattr(torch._GLOBAL_DEVICE_CONTEXT, "device_context", None) is None
    finally:
        torch.set_default_dtype(torch.float32)
        torch.set_default_device(None if installed is None else installed.device)
    assert packed["w.packed"].data_ptr() == address
    assert torch.equal(packed["w.packed"], torch.full((8, 8), 3.0))
    # a shared destination is registered once, by its first set
    fake._register_packed(
        "hi draft head", {"mk.w": packed["w.packed"]}, (block.weight,), pack
    )
    assert len(fake.derived.entries) == 1
    weights = {f"{n} {k}": t for n, ws in fake._weight_sets for k, t in ws.items()}
    assert fake.derived.audit("hi", weights) is None


def test_hi_draft_context_reads_the_stages_own_wkv_packs(hi_load):
    hi_runner = hi_load("atom.models.deepseek_v41.mono.hi_runner")
    hi_draft = hi_load("atom.models.deepseek_v41.mono.hi_draft")
    draft = nn.Module()
    draft.mtp = nn.ModuleList([nn.Module()])
    draft.mtp[0].main_proj = nn.Linear(4, 4)
    draft.mtp[0].main_norm = nn.LayerNorm(4)
    stages = [
        SimpleNamespace(wqkv_a=nn.Linear(4, 4), kv_norm=nn.LayerNorm(4))
        for _ in range(3)
    ]
    draft.context_layers = stages
    fake = _hi_self(
        hi_runner, draft, *(nn.ModuleList([s.wqkv_a, s.kv_norm]) for s in stages)
    )
    fake.D = SimpleNamespace(STAGES=3)
    fake.dr_w = [
        {"wkv.w": torch.full((16,), s), "wkv.ws": torch.full((2,), s)} for s in range(3)
    ]
    for s, packed in enumerate(fake.dr_w):  # the stages' packs: registered first
        fake.derived.register(f"stage {s}", (stages[s].wqkv_a.weight,), packed, print)
    fake.cx_w = {
        "cx_main_proj.w": torch.zeros(8),
        "cx.main_norm.g": draft.mtp[0].main_norm.weight,
    }
    for s in range(3):
        fake.cx_w[f"cx_wkv{s}.w"] = fake.dr_w[s]["wkv.w"].clone()
        fake.cx_w[f"cx_wkv{s}.ws"] = fake.dr_w[s]["wkv.ws"].clone()
    fake._pack_ctx = lambda d: dict(fake.cx_w)

    freed = hi_draft.HiDraft._ctx_reads_stage_wkv(fake, draft)

    assert freed == sum(
        t.numel() * t.element_size() for ws in fake.dr_w for t in ws.values()
    )
    for s in range(3):
        assert fake.cx_w[f"cx_wkv{s}.w"] is fake.dr_w[s]["wkv.w"]
    ctx = fake.derived.entries[-1]
    assert ctx.name == "hi draft ctx" and set(ctx.dests) == {"cx_main_proj.w"}


def test_hi_aliases_parameters_only(hi_load):
    hw = hi_load("atom.models.deepseek_v41.mono.hi_weights")
    assert "eng.gw" not in hw.PLAIN
    assert {"comp.norm", "comp.knorm"} <= set(hw.PLAIN)
    block = nn.Module()
    block.attn_norm = nn.Module()
    block.attn_norm.weight = nn.Parameter(torch.ones(8, dtype=BF16), False)
    # a buffer at a plain tensor's name, the same bytes as its pack: ATOM derives a buffer at load, so it is no
    # tensor an update writes, and the pack keeps its own bytes
    block.ffn_norm = nn.Module()
    block.ffn_norm.register_buffer("weight", torch.ones(8, dtype=BF16))
    packed = {
        "attn_norm.g": torch.ones(8, dtype=BF16),
        "ffn_norm.g": torch.ones(8, dtype=BF16),
    }
    assert hw.alias_plain(block, packed) == 1
    assert packed["attn_norm.g"].data_ptr() == block.attn_norm.weight.data_ptr()
    assert packed["ffn_norm.g"].data_ptr() != block.ffn_norm.weight.data_ptr()


def test_hi_compressor_reads_its_norms_in_place(hi_load):
    base = hi_load("atom.models.deepseek_v41.mono.hi.blocks.base")
    comp_mod = hi_load("atom.models.deepseek_v41.mono.hi.blocks.gfx950.compressor")
    program = hi_load("atom.models.deepseek_v41.mono.hi.plan.program")
    Channel, Fmt = base.Channel, base.Fmt
    comp = comp_mod.Compressor(
        "comp", Channel("xab", HIDDEN, Fmt.BF16), 2, Channel("ckvn", KV_DIM, Fmt.BF16), "pos", "rope", "ckv",
        4096, kv_state="comp.kv_state", score_state="comp.score_state",
        index_out=Channel("ikey", comp_mod.IHD, Fmt.BF16),
    )  # fmt: skip
    layer = {
        "attn.compressor.wkv.weight": torch.zeros(KV_DIM, HIDDEN, dtype=BF16),
        "attn.compressor.wgate.weight": torch.zeros(KV_DIM, HIDDEN, dtype=BF16),
        "attn.compressor.norm.weight": torch.ones(KV_DIM, dtype=BF16),
        "attn.indexer.wk.weight": torch.arange(comp_mod.IHD * KV_DIM)
        .view(comp_mod.IHD, KV_DIM)
        .to(BF16),
        "attn.indexer.k_norm.weight": torch.ones(comp_mod.IHD, dtype=BF16),
    }
    out = comp.pack(layer)
    assert (
        out["comp.norm"].data_ptr() == layer["attn.compressor.norm.weight"].data_ptr()
    )
    assert (
        out["comp.knorm"].data_ptr() == layer["attn.indexer.k_norm.weight"].data_ptr()
    )
    assert torch.equal(
        out["comp.aux"], comp_mod.pack_wk(layer["attn.indexer.wk.weight"]).flatten()
    )
    pool = comp.stages(program.Scenario(1, 6, 8))[-1]
    assert {"comp.norm", "comp.aux", "comp.knorm"} <= set(pool.args)
    # without the index keys: the norm alone, no aux
    plain = comp_mod.Compressor(
        "comp", Channel("xab", HIDDEN, Fmt.BF16), 1, Channel("ckvn", KV_DIM, Fmt.BF16), "pos", "rope", "ckv", 4096,
    )  # fmt: skip
    pool = plain.stages(program.Scenario(1, 6, 8))[-1]
    assert "comp.norm" in pool.args and "comp.aux" not in pool.args
    assert set(plain.pack(layer)) == {"comp.wkv", "comp.norm"}
