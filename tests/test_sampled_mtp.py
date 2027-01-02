# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Sampled MTP drafts (`atom/models/sampled_mtp.py`, `EagleProposer`) without a
GPU: the real arming, propose loop, draft passes and q staging, around a torch
stand-in of the sampled op. `tests/gpu/test_sampled_mtp.py` runs the kernels."""

import logging
import sys
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn

from atom.config import SpeculativeConfig
from atom.models.sampled_mtp import SampledMTPDraft
from atom.sampling_params import SAMPLER_EPS

V = 8
OP = "atom.model_ops.spec_sampling.draft.dspark_markov_sample"
WORK = "atom.model_ops.spec_sampling.draft.markov_sample_launch"


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            eagle=load("atom.spec_decode.eagle_proposer"),
            drafter=load("atom.spec_decode.drafter"),
            lossless=load("atom.spec_decode.dspark_lossless"),
            deepseek=load("atom.models.deepseek_mtp"),
            resolve=load("atom.utils").resolve_obj_by_qualname,
        )


def filtered(logits, temps, top_k, top_p):
    """Every row's sampling law: softmax(l / T) within its top-k and top-p, a
    point mass on the argmax where greedy."""
    p = torch.softmax(logits.double() / temps[:, None].double(), -1)
    order = p.argsort(dim=-1, descending=True, stable=True)
    ranked = p.gather(-1, order)
    keep = (ranked.cumsum(-1) - ranked) < top_p[:, None].double()
    keep &= torch.arange(V) < torch.where(top_k > 0, top_k, V)[:, None]
    p = torch.zeros_like(p).scatter(-1, order, ranked * keep)
    p /= p.sum(-1, keepdim=True)
    point = nn.functional.one_hot(logits.argmax(-1), V).double()
    return torch.where(temps[:, None] > SAMPLER_EPS, p, point)


def sample_position(logits, prev_ids, w1, w2, out, sampling, position, noise_offset):
    """`dspark_markov_sample.sample_position` in torch, on a dense [rows, V] q."""
    n = len(out)
    assert logits.shape == (n, V) and w1.shape == w2.shape and w1.shape[0] == V
    assert prev_ids.dtype == torch.int32 and prev_ids.shape == out.shape
    assert not (w1.any() or w2.any() or prev_ids.any())  # the logits as they are
    base = sampling.q_row_base[:n].long()
    q = filtered(
        logits, sampling.temperatures[:n], sampling.top_k[:n], sampling.top_p[:n]
    )
    gen = torch.Generator().manual_seed(int(sampling.seed[0]) * 1009 + noise_offset)
    u = torch.rand(len(sampling.q_row_base), dtype=torch.float64, generator=gen)[:n]
    ids = (u[:, None] >= q.cumsum(-1)).sum(-1).clamp(max=V - 1)
    out.copy_(torch.where(base >= 0, ids, logits.argmax(-1)))
    sampling.q_store[base[base >= 0] + position] = q[base >= 0]


class Draft(SampledMTPDraft, nn.Module):
    """A draft whose step reads its input id alone: the law of draft 1 is row
    V of ``table``, that of a later one the row of the draft before it."""

    reuse_draft_graph_step_buffers = True

    def __init__(self, table):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=V)
        self.table, self.greedy_heads, self.sampled_heads = table, 0, 0
        self.step = 0

    @staticmethod
    def draft_graph_hidden_state_shape(_):
        return (V + 1,)

    def __call__(self, input_ids, positions, hidden_states):
        first = torch.full_like(input_ids, V) if self.step == 0 else input_ids
        self.step += 1
        return nn.functional.one_hot(first.long(), V + 1).float()

    def compute_logits(self, hidden_states):
        self.sampled_heads += 1
        return (hidden_states @ self.table)[:, None]  # [N, 1, V]

    def compute_draft_ids(self, hidden_states, out):
        self.greedy_heads += 1
        return out.copy_((hidden_states @ self.table).argmax(-1))


def make_proposer(m, monkeypatch, draft, max_bs, *, flag=True, dp=1, k=2, pcp=1):
    """An `EagleProposer` around ``draft``, armed and declared as its
    ``__init__`` and the runner do."""
    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1" if flag else "0")
    monkeypatch.setitem(
        sys.modules, OP, SimpleNamespace(sample_position=sample_position)
    )
    work = SimpleNamespace(dspark_markov_sample_work=lambda *args: ())
    monkeypatch.setitem(sys.modules, WORK, work)
    for name, value in {
        "get_pcp_world_size": lambda: pcp,
        "AITER_TOPK_TOPP_AVAILABLE": True,
        "get_gfx_runtime": lambda: "gfx950",
    }.items():
        monkeypatch.setattr(m.lossless, name, value)
    p = object.__new__(m.eagle.EagleProposer)
    p.model, p.mtp_k, p.device, p.dtype = draft, k, torch.device("cpu"), torch.bfloat16
    p.share_mtp_indices, p.metadata_buffers = False, {}
    p.speculative_config = SimpleNamespace(
        draft_model_hf_config=SimpleNamespace(hidden_size=V + 1),
        synthetic_acceptance_rates=None,
    )
    p.config = SimpleNamespace(
        max_num_seqs=max_bs,
        torch_dtype=torch.bfloat16,
        parallel_config=SimpleNamespace(data_parallel_size=dp),
        pipeline_parallel_size=1,
        kv_transfer_config={},
        enable_rapidserve=False,
        enable_mixed_prefill_decode=False,
    )
    p.runner = SimpleNamespace(
        rank=0,
        use_mrope=False,
        forward_vars={
            "batch_info": SimpleNamespace(gpu=torch.zeros(2)),
            "temperatures": SimpleNamespace(gpu=torch.ones(max_bs)),
            "top_ks": SimpleNamespace(gpu=torch.full((max_bs,), -1)),
            "top_ps": SimpleNamespace(gpu=torch.ones(max_bs)),
        },
        attn_metadata_builder=None,
        gpu_forward_metrics=None,
    )
    p.aux_for = lambda hidden: None
    p._publish_draft_shape = lambda *args, **kwargs: None
    p._enter_decode_metadata = lambda bs, running_bs, pos, *_, **__: (
        1,
        pos[:running_bs],
    )
    p._advance_decode_metadata = lambda *args, **kwargs: {}
    p.lossless = p._arm_lossless_draft()
    p.dtype = torch.float32  # the stand-in's hidden states
    p._build_draft_graphs()
    if p.lossless is not None:
        p.lossless.bind_target(p.runner.forward_vars, p)
        rows = p.lossless.q_store.ids.shape[0]
        draft.draft_sampling = replace(
            draft.draft_sampling, q_store=torch.zeros(rows, V, dtype=torch.float64)
        )
    return p


def batch(temps, top_k=-1, top_p=1.0, first_id=100):
    n = len(temps)
    return SimpleNamespace(
        req_ids=np.arange(first_id, first_id + n),
        temperatures=np.asarray(temps, np.float32),
        top_k=torch.full((n,), top_k),
        top_p=torch.full((n,), top_p),
        is_final_chunk=None,
    )


def stage(p, b, *, drafts=True, verifies=False, running_bs=None):
    """`DSparkLossless.stage` and the upload of all it staged."""
    bs, lossless = len(b.req_ids), p.lossless
    flags = {"drafts_verifiable": drafts, "verifies": verifies}
    lossless.staging.stage(b, bs, running_bs=running_bs or bs, **flags)
    for name in ("seed", "q_row_base", "verify_q_row_base"):
        buf = getattr(lossless, name)
        buf.gpu.copy_(torch.from_numpy(buf.np))
    s = p.model.draft_sampling
    s.temperatures[:bs] = torch.from_numpy(b.temperatures).clamp_min(SAMPLER_EPS)
    s.top_k[:bs], s.top_p[:bs] = b.top_k, b.top_p


def propose(m, monkeypatch, p, b, running_bs=None, *, drafts=True):
    bs, running_bs = len(b.req_ids), running_bs or len(b.req_ids)
    if p.lossless is not None:
        stage(p, b, drafts=drafts, running_bs=running_bs)
    context = SimpleNamespace(
        scheduled_bs=bs, scheduled_tokens=bs, running_bs=running_bs, is_prefill=False
    )
    meta = SimpleNamespace(slot_mapping=torch.zeros(running_bs))
    fwd = SimpleNamespace(context=context, attn_metadata=meta)
    monkeypatch.setattr(m.eagle, "get_forward_context", lambda: fwd)
    monkeypatch.setattr(m.eagle, "_pcp_active_for_draft_model", lambda _: False)
    p.model.step = 0
    return p.propose(
        torch.zeros(running_bs, dtype=torch.int32),
        torch.arange(running_bs),
        torch.zeros(running_bs, V + 1),
        torch.zeros(bs, dtype=torch.int32),
        torch.zeros(bs, dtype=torch.int32),
        torch.arange(bs),
    )


def greedy_chain(table, k):
    """The k drafts of the greedy head: each the argmax after the last."""
    ids = [V]
    for _ in range(k):
        ids.append(int(table[ids[-1]].argmax()))
    return ids[1:]


def ratio_verify(drafts, q_store, base, b, target):
    """The first two emitted ids by the token rule: keep draft x iff
    ``u q(x) < p(x)``, else sample ``relu(p - q)``; past a rejection the next
    step samples p. Without a q row: exact match with p's own sample."""
    n, temps = len(drafts), torch.from_numpy(b.temperatures).clamp_min(SAMPLER_EPS)
    out, alive = torch.zeros(n, 2, dtype=torch.long), torch.ones(n, dtype=torch.bool)
    prev, has_q = torch.full((n,), V), base[:, None] >= 0
    for pos in range(2):
        p = filtered(target[prev], temps, b.top_k, b.top_p)
        x = drafts[:, pos].long()[:, None]
        q = q_store[base.long().clamp_min(0) + pos]
        own = torch.multinomial(p, 1)
        u = torch.rand(n, 1, dtype=torch.float64)
        kept = torch.where(has_q, u * q.gather(1, x) < p.gather(1, x), own == x)
        rest = (p - q).clamp_min(0)
        rest = torch.where(rest.sum(-1, keepdim=True) > 1e-12, rest, p)
        other = torch.where(has_q & alive[:, None], torch.multinomial(rest, 1), own)
        alive &= kept[:, 0]
        out[:, pos] = prev = torch.where(alive[:, None], x, other)[:, 0]
    return out


@pytest.mark.parametrize("top_k, top_p", [(-1, 1.0), (5, 0.85)])
def test_the_emitted_pair_follows_the_target(m, monkeypatch, top_k, top_p):
    """200k requests: the first two emitted ids have the target's joint law, by
    chi-square, from drafts far from it. Greedy requests beside them emit the
    target's argmaxes."""
    torch.manual_seed(1)
    n = 200_000
    target = torch.randn(V + 1, V) * 1.2
    draft = Draft(target + torch.randn(V + 1, V))
    p = make_proposer(m, monkeypatch, draft, n)
    temps = np.full(n, 0.9)
    temps[::1000] = 0.0
    b = batch(temps, top_k, top_p)
    drafts = propose(m, monkeypatch, p, b)
    assert draft.greedy_heads == 0 and drafts.dtype == torch.int32
    stage(p, b, drafts=False, verifies=True)
    base = p.lossless.verify_q_row_base.gpu
    greedy = torch.from_numpy(temps == 0)
    assert torch.equal(base < 0, greedy)
    out = ratio_verify(drafts, draft.draft_sampling.q_store, base, b, target)

    assert drafts[greedy].unique(dim=0).tolist() == [greedy_chain(draft.table, 2)]
    assert out[greedy].unique(dim=0).tolist() == [greedy_chain(target, 2)]
    pairs = out[~greedy]
    seen = torch.bincount(pairs[:, 0] * V + pairs[:, 1], minlength=V * V).double()
    law = filtered(target, *(torch.full((V + 1,), x) for x in (0.9, top_k, top_p)))
    want = (law[V][:, None] * law[:V]).flatten() * len(pairs)
    assert not seen[want == 0].any()
    cells = want > 0
    chi2 = float(((seen - want)[cells] ** 2 / want[cells]).sum())
    dof = int(cells.sum()) - 1
    assert chi2 < dof + 5 * (2 * dof) ** 0.5, (chi2, dof)


@pytest.mark.parametrize("k", [1, 2, 3, 5])
@pytest.mark.parametrize("dp", [1, 8])
def test_each_draft_stores_the_q_it_was_drawn_from(m, monkeypatch, k, dp):
    torch.manual_seed(2)
    draft = Draft(torch.randn(V + 1, V))
    p = make_proposer(m, monkeypatch, draft, 4, k=k, dp=dp)
    b = batch([1.0, 0.0, 0.5], first_id=7)
    drafts = propose(m, monkeypatch, p, b, running_bs=4)
    assert drafts.shape == (3, k)
    assert drafts[1].tolist() == greedy_chain(draft.table, k)
    base, q_store = p.lossless.q_row_base.gpu, draft.draft_sampling.q_store
    assert base[1] == base[3] == -1  # greedy, padding
    for row, temp in ((0, 1.0), (2, 0.5)):
        prev = V
        for pos in range(k):
            want = torch.softmax(draft.table[prev].double() / temp, -1)
            torch.testing.assert_close(q_store[base[row] + pos], want)
            prev = int(drafts[row, pos])
    assert int((q_store != 0).any(-1).sum()) == 2 * k


@pytest.mark.parametrize("flag, temps", [(False, [1.0, 0.0]), (True, [0.0, 0.0])])
@pytest.mark.parametrize("k", [1, 3])
def test_no_sampled_request_takes_the_greedy_heads(m, monkeypatch, flag, temps, k):
    torch.manual_seed(3)
    draft = Draft(torch.randn(V + 1, V))
    p = make_proposer(m, monkeypatch, draft, 2, flag=flag, k=k)
    drafts = propose(m, monkeypatch, p, batch(temps))
    assert drafts.tolist() == [greedy_chain(draft.table, k)] * 2
    assert (draft.greedy_heads, draft.sampled_heads) == (k, 0)


@pytest.mark.parametrize(
    "temp, variants", [(1.0, [" sampled1", " sampled2"]), (0.0, ["", ""])]
)
def test_a_steps_trace_range_names_the_pass_it_runs(m, monkeypatch, temp, variants):
    p = make_proposer(m, monkeypatch, Draft(torch.randn(V + 1, V)), 4, k=3)
    named = []
    monkeypatch.setattr(
        m.eagle, "record_function", lambda name: named.append(name) or nullcontext()
    )
    propose(m, monkeypatch, p, batch([temp, temp]), running_bs=4)
    assert named == ["propose_eagle[0/3 tok=4 bs=2]"] + [
        f"propose_eagle[{i}/3 tok=4 bs=2/4{v}]" for i, v in enumerate(variants, 1)
    ]


def test_the_flag_off_allocates_nothing_and_declares_one_pass(m, monkeypatch):
    draft = Draft(torch.randn(V + 1, V))
    monkeypatch.setattr(draft, "build_zero_inputs", None)
    p = make_proposer(m, monkeypatch, draft, 2, flag=False, k=3)
    assert p.lossless is None and not p.metadata_buffers
    assert p.draft_graphs == (p.step,)
    assert p.step.variant == "" and not list(draft.buffers())


def test_arming_sizes_the_store_by_the_drafts_of_a_step(m, monkeypatch):
    p = make_proposer(m, monkeypatch, Draft(torch.randn(V + 1, V)), 4, k=3)
    assert p.lossless.staging.slots.rows_per_slot == 3
    assert p.draft_graphs[0] is p.step
    assert [s.variant for s in p.draft_graphs] == ["", "sampled1", "sampled2"]
    assert all(s.epilogue.func == p._step_head for s in p.draft_graphs[1:])
    # Only a block drafter is asked: a serial one would raise (`LosslessDraft`).
    assert not hasattr(p.model, "draft_block_has_anchor")
    for s in p.draft_graphs:
        for role in s.inputs:
            assert s.buffer(role, 2).data_ptr() == p.step.buffer(role, 2).data_ptr()


@pytest.mark.parametrize(
    "pcp, head_input, why",
    [(2, False, "not implemented under PCP"), (1, True, "returns the head's input")],
)
def test_a_refused_arming_keeps_greedy_drafts(
    m, monkeypatch, caplog, pcp, head_input, why
):
    draft = Draft(torch.randn(V + 1, V))
    draft.draft_returns_head_input = head_input
    with caplog.at_level(logging.WARNING, "atom"):
        p = make_proposer(m, monkeypatch, draft, 2, pcp=pcp)
    assert p.lossless is None and not list(draft.buffers())
    assert why in caplog.text


@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("bs, temp", [(2, 0.0), (0, 0.0), (2, 1.0)])
def test_under_dp_every_rank_runs_the_same_step_passes(m, monkeypatch, bs, temp, k):
    """The greedy head may exchange vocab shards with the DP peers, so no rank
    picks it by its own requests, at one draft a step (no pass) either."""
    draft = Draft(torch.randn(V + 1, V))
    p = make_proposer(m, monkeypatch, draft, 4, dp=8, k=k)
    passes = [f"sampled{i}" for i in range(1, k)]
    assert [s.variant for s in p.draft_graphs] == passes
    assert p.step is (p.draft_graphs[0] if passes else None)
    ran, run = [], m.eagle.DraftGraph.run
    monkeypatch.setattr(
        m.eagle.DraftGraph,
        "run",
        lambda self, n, **staged: ran.append(self.variant) or run(self, n, **staged),
    )
    propose(m, monkeypatch, p, batch([temp] * bs), running_bs=4, drafts=bs > 0)
    assert ran == passes and (draft.greedy_heads, draft.sampled_heads) == (0, k)


def test_one_draft_a_step_warms_the_sampler_at_every_size(m, monkeypatch):
    """No pass is declared at k = 1, so nothing else builds its kernels."""
    draft = Draft(torch.randn(V + 1, V))
    p = make_proposer(m, monkeypatch, draft, 4, k=1)
    p.runner.capture_sizes = [4, 1, 2]
    p.runner.forward_vars = {}
    warmed = []
    monkeypatch.setattr(draft, "_sample", lambda x, k, out: warmed.append(x.shape))
    p.warmup_draft_graphs(None)
    assert warmed == [(1, V), (2, V), (4, V)]


@pytest.mark.parametrize("num_layers", [1, 2])
def test_deepseek_mtp_samples_from_its_greedy_head(m, monkeypatch, num_layers):
    """`DeepSeekMTP`'s sampled ids come from the head `compute_draft_ids`
    reads: every draft step runs the first MTP layer, whatever the count."""
    mtp = object.__new__(m.deepseek.DeepSeekMTP)
    nn.Module.__init__(mtp)
    mtp.config = SimpleNamespace(vocab_size=V)
    read = []

    class Head:
        def __init__(self, layer):
            self.layer = layer

        def __call__(self, hidden):
            read.append(self.layer)
            return hidden[:, None]

        def compute_argmax_token(self, hidden, *, out):
            read.append(self.layer)
            return out.copy_(hidden.argmax(-1))

    predictor = object.__new__(m.deepseek.DeepSeekMultiTokenPredictor)
    nn.Module.__init__(predictor)
    predictor.num_mtp_layers, predictor.mtp_start_layer_idx = num_layers, 5
    predictor.layers = {
        str(5 + i): SimpleNamespace(shared_head=SimpleNamespace(head=Head(i)))
        for i in range(num_layers)
    }
    mtp.model = predictor
    make_proposer(m, monkeypatch, mtp, 3, k=3)
    assert dict(mtp.named_buffers()).keys() == {"zero_table", "zero_ids"}
    assert not mtp.state_dict()
    hidden = torch.randn(3, V)
    out = [torch.empty(3, dtype=torch.int32) for _ in range(2)]
    mtp.sample_draft_ids(hidden, 2, out=out[0])  # no request holds a q row
    mtp.compute_draft_ids(hidden, out=out[1])
    assert torch.equal(*out) and read == [0, 0]


def test_every_other_draft_keeps_its_greedy_path(m, monkeypatch, caplog):
    """The config's list, read where no model is built, is the draft models
    that sample; the flag leaves any other serial draft as it is."""
    sampled = set()
    for arch, path in m.drafter.support_draft_model_arch_dict.items():
        cls = m.resolve(path)
        if issubclass(cls, SampledMTPDraft):
            sampled.add(arch)
        elif "MTP" in arch or arch.startswith("Eagle3"):
            draft = object.__new__(cls)
            nn.Module.__init__(draft)
            caplog.clear()
            with caplog.at_level(logging.WARNING, "atom"):
                p = make_proposer(m, monkeypatch, draft, 2, k=1)
            assert p.lossless is None and p.draft_graphs == ()
            assert f"{cls.__name__} has no sampled draft" in caplog.text
            serial = caplog.messages
            caplog.clear()
            assert m.lossless.DSparkLossless.arm(p) is None
            assert caplog.messages == serial  # the DSpark drafter's own words
    assert sampled == SpeculativeConfig._SAMPLED_MTP_ARCHS
