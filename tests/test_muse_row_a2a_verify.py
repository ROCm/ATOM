# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU coverage for `MuseRowA2AVerifyHead` and `logits_kernel.muse_logits_bf16`."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import triton_cpu_emulator as emu
from aiter_stub import atom_without_aiter

STEPS, VOCAB, TP, QPAD = 7, 32, 4, 8
K = STEPS + 1
BATCHES = (1, 3, 4, 7, 16)
MULT = 0.17677669529663687
CAP = 30.0
_MASK64 = (1 << 64) - 1
_TP1 = SimpleNamespace(world_size=1, rank_in_group=0)
_META_N = "input_ids num_spec_steps num_draft_tokens_np cu_num_draft_tokens target_logits_indices bonus_logits_indices"
_BATCH_N = "structured_requests required_channel total_seqs_num any_logprobs is_mixed temperatures top_ks top_ps needs_independent_noise"
_MODS = "rs=atom.model_ops.rejection_sampler vb=atom.model_ops.verify_head rv=atom.model_ops.spec_sampling.verify.ratio_verify vs=atom.model_ops.spec_sampling.verify.verify_step sq=atom.model_ops.spec_sampling.sparse_q_store mo=atom.models.muse_spark.math_ops lk=atom.models.muse_spark.logits_kernel vh=atom.models.muse_spark.verify_head rn=atom.model_engine.model_runner"
_CASE_N = "batch metadata sampling full_logits ratio_spec verify_inputs"


def _ns(names, *vals):
    return SimpleNamespace(**dict(zip(names.split(), vals)))


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        mods = dict(p.split("=") for p in _MODS.split())
        yield SimpleNamespace(**{k: load(v) for k, v in mods.items()})


@pytest.fixture(autouse=True)
def _harness(monkeypatch, m):
    monkeypatch.setattr(m.vb, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(m.vh, "get_tp_group", lambda: _TP1)
    emu.emulate(monkeypatch, m.lk, "_muse_logits_bf16_kernel")
    emu.emulate(monkeypatch, m.vh, "_row_a2a_pack_kernel", "_row_a2a_unpack_kernel")


def _unit(*values):
    h = 0x9E3779B97F4A7C15
    for value in values:
        h = (h ^ (int(value) + 0x9E3779B97F4A7C15 + (h << 6) + (h >> 2))) & _MASK64
    return (h >> 11) / float(1 << 53)


def _per_req(value, req):
    return value[req].item() if isinstance(value, torch.Tensor) else value


def cpu_ratio_verify(out, outcome, cu, input_ids, logits, ratio, steps):
    assert logits.dim() == 3 and logits.stride(2) == 1
    batch, vocab = int(cu.shape[0]), logits.shape[1] * logits.shape[2]
    full = logits.float().reshape(logits.shape[0], vocab)
    ends = cu.tolist()
    starts = [0] + ends[:-1]
    out.fill_(-1)
    for req in range(batch):
        start, drafts = starts[req], ends[req] - starts[req]
        assert drafts == steps
        temp = int(float(ratio.temperatures[req]) * 1000)
        qb, ns = int(ratio.q_row_base[req]), int(ratio.noise_stream_ids[req])
        q_sum = int(float(ratio.q_store.probs[qb].sum()) * 1000) if qb >= 0 else 0
        ks = int(_per_req(ratio.top_ks, req) or 0)
        ps = int(float(_per_req(ratio.top_ps, req) or 1) * 1000)
        base = _unit(ratio.step, ns, qb, q_sum, temp, ks, ps)
        accepted = drafts
        for slot in range(drafts):
            row = start + req + slot
            draft = int(input_ids[row + 1])
            h = _unit(base, slot, draft, float(full[row].sum()))
            out[req, slot] = draft if h < 0.5 else int(h * 1_000_000) % vocab
            if h >= 0.5:
                accepted = slot
                break
        else:
            out[req, drafts] = int(full[start + req + drafts].argmax())
        outcome[0, req], outcome[1, req] = accepted, steps - accepted
        outcome[2, req] = start + req + accepted


def _make_case(m, batch_size, seed=0):
    g = torch.Generator().manual_seed(seed)
    n, idx = batch_size, torch.arange(batch_size)
    full_logits = torch.randn(n * K, VOCAB, generator=g) * 2.0
    input_ids = torch.randint(0, VOCAB, (n * K,), generator=g, dtype=torch.int32)
    store = m.sq.SparseQStore.allocate(n * STEPS, QPAD, "cpu")
    store.probs.copy_(torch.rand(store.probs.shape, generator=g) + 0.1)
    sampled = (idx % 2 == 1) if n > 1 else torch.ones(1, dtype=torch.bool)
    temps = torch.where(sampled, torch.where((idx // 2) % 2 == 1, 1.0, 0.7), 0.0)
    ks = torch.where(idx % 2 == 0, 0, 16).to(torch.int32)
    ps = torch.where(idx % 2 == 0, 1.0, 0.9).to(torch.float32)
    q_base = torch.where(sampled, idx * STEPS, -1).to(torch.int32)
    gr = temps <= 1e-10
    sampling = m.rs.StepSampling(temps, ks, ps, bool(gr.all()), bool(gr.any()), False)
    nd, cu = np.full(n, STEPS, dtype=np.int32), (idx + 1) * STEPS
    tli = torch.arange(n * STEPS, dtype=torch.int32)
    bli = torch.arange(n, dtype=torch.int32)
    metadata = _ns(_META_N, input_ids, STEPS, nd, cu, tli, bli)
    tt, tk, tp = sampling.temperatures, sampling.top_ks, sampling.top_ps
    batch = _ns(_BATCH_N, None, None, n, False, False, tt, tk, tp, False)
    noise = torch.tensor([11 + 7 * r for r in range(n)], dtype=torch.int64)
    rvi, vs = m.rv.RatioVerifyInputs, m.vs.VerifyStep
    spec = m.rv.RatioVerifySpec(False, False)

    def vi(_b, s):
        return vs(rvi(store, q_base, 17, noise, s.temperatures, s.top_ks, s.top_ps))

    return _ns(_CASE_N, batch, metadata, sampling, full_logits, spec, vi)


class _FakeLMHead:
    def __init__(self, case, rank, vocab_shard, num_embeddings=VOCAB):
        self._case, self._rank, self._shard = case, rank, vocab_shard
        self.num_embeddings, self.calls = num_embeddings, 0

    def local_logits(self, hidden):
        self.calls += 1
        assert hidden.shape[0] == self._case.metadata.cu_num_draft_tokens.shape[0] * K
        start = self._rank * self._shard
        return self._case.full_logits[:, start : start + self._shard].clone()


def _ctx(md):
    return SimpleNamespace(spec_decode_metadata=md)


def _cfg(dp=1):
    pc = SimpleNamespace(data_parallel_size=dp)
    return SimpleNamespace(enable_dwdp=False, parallel_config=pc, max_num_seqs=16)


def _r(obj, **kw):
    return SimpleNamespace(**{**vars(obj), **kw})


class _FakeGroup:
    def __init__(self, rank, world, state, *, registered=True, buffer_error=False):
        self.rank_in_group, self.world_size = rank, world
        self.state, self.registered, self.buffer_error = state, registered, buffer_error
        self.send_buffer = None

    def all_to_all_buffer(self, shape, dtype):
        if not self.registered or self.buffer_error:
            raise ValueError("no registered all-to-all buffer")
        buf = self.send_buffer
        if buf is None or tuple(buf.shape) != tuple(shape) or buf.dtype != dtype:
            buf = self.send_buffer = torch.zeros(shape, dtype=dtype)
        return buf

    def all_to_all(self, send, sd=0, gd=-1, use_custom=True, registered=False):
        assert sd == 0 and gd == -1
        r, w = self.rank_in_group, self.world_size
        self.state.registered[r], self.state.sent[r] = registered, send
        rows = send.shape[0] // w
        self.state.a2a[r] = send.view(w, rows, send.shape[1]).detach().clone()
        self.state.barrier.wait(timeout=15)
        return torch.cat([self.state.a2a[i][r] for i in range(w)], dim=-1)

    def all_gather(self, flat, dim=0, use_custom=False):
        assert dim == 0
        self.state.inputs[self.rank_in_group] = flat.detach().clone()
        self.state.barrier.wait(timeout=15)
        return torch.cat(self.state.inputs, dim=0)


def _old_verify(m, case, monkeypatch):
    monkeypatch.setattr(m.rs, "ratio_verify", cpu_ratio_verify)
    ref = m.lk.muse_logits_bf16(case.full_logits, MULT, CAP)
    sampler = m.rs.RejectionSampler()
    sampler._ratio_scratch = SimpleNamespace(work=SimpleNamespace(renorm=None))
    logits = ref.unsqueeze(1).contiguous()
    return sampler._verify_by_ratio(case.metadata, logits, case.sampling, case)


def _run_verify(m, monkeypatch, case, **kw):
    md = kw.setdefault("metadata", case.metadata)
    batch = kw.setdefault("batch", case.batch)
    world = kw.setdefault("world", TP)
    lossless = kw.setdefault("lossless", case)
    repeats = kw.setdefault("repeats", 1)
    sf = kw.get("scratch_factory")
    rows = kw.get("hidden_rows", batch.total_seqs_num * K)
    vsize = kw.get("vocab_size", VOCAB)
    berr = kw.get("buffer_error", False)
    slots = {k: [None] * world for k in ["inputs", "a2a", "sent", "registered"]}
    state = SimpleNamespace(**slots, barrier=threading.Barrier(world))
    groups = [_FakeGroup(r, world, state, buffer_error=berr) for r in range(world)]
    tls = threading.local()
    monkeypatch.setattr(m.vh, "get_tp_group", lambda: groups[tls.rank])
    monkeypatch.setattr(m.vh, "get_forward_context", lambda: _ctx(md))
    monkeypatch.setattr(m.vh, "ratio_verify", cpu_ratio_verify)
    if sf is not None:
        monkeypatch.setattr(m.vh, "ratio_verify_scratch", sf)
    cfg = _cfg(kw.get("dp", 1))

    sp = case.sampling

    def worker(rank):
        tls.rank = rank
        lm = _FakeLMHead(case, rank, vsize // world, vsize)
        mc = SimpleNamespace(output_multiplier=MULT, final_logit_softcapping=CAP)
        head = m.vh.MuseRowA2AVerifyHead(SimpleNamespace(config=mc, lm_head=lm), cfg)
        if sf is None:
            head._ratio_scratch = SimpleNamespace(work=SimpleNamespace(renorm=None))
        hidden = torch.zeros(rows, 8, dtype=torch.bfloat16)
        outs = [
            head.verify_step(batch, md, hidden, sp, lossless) for _ in range(repeats)
        ]
        return outs, head, lm

    with ThreadPoolExecutor(world) as pool:
        results = list(pool.map(worker, range(world)))
    return results, groups, state


def _check_outputs(results, old):
    for outs, _, lm_head in results:
        [output] = outs
        assert output is not None
        assert torch.equal(output.token_ids, old[0])
        assert torch.equal(output.spec_status, old[1])
        assert lm_head.calls == 1


def _outputs_for(m, monkeypatch, case, **kw):
    results, _, _ = _run_verify(m, monkeypatch, case, **kw)
    return [outs[0] for outs, _, _ in results]


def _race(c):
    vi = lambda b, s: c.verify_inputs(b, s)._replace(race=object())
    return SimpleNamespace(verify_inputs=vi)


_GATES = {
    "tp_above_one": lambda c: {"world": 1},
    "one_forward_dp_rank": lambda c: {"dp": 2},
    "vocab_divisible_by_tp": lambda c: {"vocab_size": 31},
    "logprobs": lambda c: {"batch": _r(c.batch, any_logprobs=True)},
    "constr": lambda c: {"batch": _r(c.batch, structured_requests=[object()])},
    "hidden_rows": lambda c: {"hidden_rows": 4 * K - 1},
    "ids": lambda c: {"metadata": _r(c.metadata, input_ids=c.metadata.input_ids[:-1])},
    "drafts": lambda c: {
        "metadata": _r(
            c.metadata, cu_num_draft_tokens=c.metadata.cu_num_draft_tokens[:-1]
        )
    },
    "race": lambda c: {"lossless": _race(c)},
}


def _bf16_order(values):
    bits = values.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.where((bits & 0x8000) != 0, 0x8000 - (bits & 0x7FFF), 0x8000 + bits)


class TestRowA2AVerify:
    @pytest.mark.parametrize("batch_size", BATCHES)
    def test_row_a2a_verify_matches_full_gather_bitwise(
        self, m, monkeypatch, batch_size
    ):
        case = _make_case(m, batch_size, seed=batch_size * 31 + 3)
        old = _old_verify(m, case, monkeypatch)
        assert old[0].shape == (batch_size, K)
        assert old[1].shape == (3, batch_size)
        results, groups, state = _run_verify(m, monkeypatch, case)
        if batch_size == 1:
            assert all(outs[0] is None for outs, _, _ in results)
            return
        _check_outputs(results, old)
        for outs, _, _ in results[1:]:
            assert torch.equal(outs[0].token_ids, results[0][0][0].token_ids)
            assert torch.equal(outs[0].spec_status, results[0][0][0].spec_status)
        ref = m.lk.muse_logits_bf16(case.full_logits, MULT, CAP)
        shard = VOCAB // TP
        for rank, group in enumerate(groups):
            assert state.registered[rank] is True
            assert state.sent[rank] is group.send_buffer
            got = group.send_buffer[: batch_size * K]
            assert torch.equal(got, ref[:, rank * shard : (rank + 1) * shard])
        assert isinstance(m.vh._row_a2a_pack_kernel, emu.Kernel)
        assert isinstance(m.vh._row_a2a_unpack_kernel, emu.Kernel)

    def test_row_a2a_verify_falls_back_without_a_registered_send_buffer(
        self, m, monkeypatch
    ):
        case = _make_case(m, 3, seed=7)
        old = _old_verify(m, case, monkeypatch)
        results, groups, state = _run_verify(m, monkeypatch, case, buffer_error=True)
        _check_outputs(results, old)
        for rank in range(TP):
            assert state.registered[rank] is False
            assert groups[rank].send_buffer is None

    def test_row_a2a_verify_creates_ratio_scratch_once_from_the_draft_q_width(
        self, m, monkeypatch
    ):
        case = _make_case(m, 4, seed=9)
        created, sentinel = [], SimpleNamespace(work=SimpleNamespace(renorm=None))

        def fs(*args):
            created.append(args)
            return sentinel

        results, _, _ = _run_verify(m, monkeypatch, case, repeats=2, scratch_factory=fs)
        for outs, head, _ in results:
            assert outs[0] is not None and outs[1] is not None
            assert head._ratio_scratch is sentinel
            assert len(head._scratch_cache) == 1
        want = (16, STEPS, VOCAB, torch.device("cpu"), (1,), QPAD)
        assert len(created) == TP
        assert all(e == want for e in created)
        bound = object()
        r = SimpleNamespace(model=SimpleNamespace(verify_head=bound))
        m.rn.ModelRunner._bind_verify_head(r)
        assert r.verify_head is bound

    @pytest.mark.parametrize("gate", list(_GATES))
    def test_gate_rejects_unsupported_step(self, m, monkeypatch, gate):
        case = _make_case(m, 4, seed=11)
        kw = _GATES[gate](case)
        assert _outputs_for(m, monkeypatch, case, **kw) == [None] * kw.get("world", TP)
        assert _outputs_for(m, monkeypatch, case)[0] is not None

    def test_gate_batch_size_and_lossless_answer_none(self, m, monkeypatch):
        assert _outputs_for(m, monkeypatch, _make_case(m, 1, seed=12)) == [None] * TP
        assert _outputs_for(m, monkeypatch, _make_case(m, 2, seed=12))[0] is not None
        case = _make_case(m, 4, seed=21)
        assert _outputs_for(m, monkeypatch, case, lossless=None) == [None] * TP

    def test_run_lm_head_without_a_draft_model_computes_logits(self, m, monkeypatch):
        case = _make_case(m, 4, seed=22)
        monkeypatch.setattr(m.rn, "get_forward_context", lambda: _ctx(case.metadata))
        monkeypatch.setattr(m.vh, "get_forward_context", lambda: _ctx(case.metadata))
        hidden = torch.zeros(4 * K, 8, dtype=torch.bfloat16)
        logits = torch.zeros(4 * K, 1, VOCAB, dtype=torch.bfloat16)
        lm_head = _FakeLMHead(case, 0, VOCAB // TP, 31)  # head refuses this width
        cfg_m = SimpleNamespace(
            config=SimpleNamespace(vocab_size=VOCAB), lm_head=lm_head
        )
        head = m.vh.MuseRowA2AVerifyHead(cfg_m, _cfg(1))
        runner = object.__new__(m.rn.ModelRunner)
        runner._served, runner.verify_head = None, head
        runner.model = SimpleNamespace(compute_logits=lambda h: logits)
        runner.config = _cfg(1)
        out = runner.run_lm_head(case.batch, hidden, case.sampling)
        assert out.verified is None and out.logits is logits
        assert lm_head.calls == 0

    def test_muse_logits_bf16_softcap_accuracy(self, m):
        kernel = m.lk
        torch.manual_seed(0)
        raw = torch.randn(7, 13, dtype=torch.float32) * 20.0
        edge = [0.0, 1e-8, -1e-8, 1e-4, -1e-4]
        edge += [0.0625, -0.0625, 1.0, -1.0, 30.0, -30.0, 1e4, -1e4]
        raw[0] = torch.tensor(edge)
        assert kernel.muse_logits_bf16(torch.empty(0, 4), 0.5, 30.0).shape == (0, 4)
        cases = ((0.17677669529663687, 30.0), (0.25, 20.0), (0.5, None), (0.5, 0.0))
        for multiplier, cap in cases:
            ref = m.mo.muse_logits(raw, multiplier, cap).to(torch.bfloat16)
            out = torch.empty_like(ref)
            kernel.muse_logits_bf16(raw, multiplier, cap, out=out)
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
            has_cap = cap is not None and cap > 0
            scale = multiplier / float(cap) if has_cap else multiplier
            cap_value = float(cap) if has_cap else 0.0
            kernel._launch_softcap_kernel(raw, out, scale, cap_value, has_cap, block=16)
            ulp = (_bf16_order(out) - _bf16_order(ref)).abs()
            assert int(ulp.max()) <= 1, (multiplier, cap, int(ulp.max()))
