# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter


def _s(names="", val=lambda *_a, **_k: None, **kw):
    return SimpleNamespace(**dict.fromkeys(names.split(), val), **kw)


@pytest.fixture(scope="module")
def env():
    with pytest.MonkeyPatch.context() as mp, atom_without_aiter() as load:

        def _p(o, n="", v=_s.__defaults__[1], **kw):
            for k, x in {**dict.fromkeys(n.split(), v), **kw}.items():
                mp.setattr(o, k, x)

        m = "model_engine.model_runner model_engine.async_proc"
        m += " spec_decode.post_reply_draft model_ops.eplb"
        mr, ap, prd, eplb = (load(f"atom.{x}") for x in m.split())
        i32, ev = torch.int32, []
        ea, pos, hid = ev.append, torch.tensor([77]), torch.tensor([[3.5, 4.5]])
        samp, idx = torch.tensor([42], dtype=i32), torch.tensor([5], dtype=i32)
        pm = (pos, pos, None, None, True, False)
        cs = _s("wait_stream", wait_event=lambda _: ea("wait"))
        fc = _s("spec_decode_metadata", None, context=_s(positions=pos))
        mon = _s(on_forward_start=lambda: ea("es"), on_forward_end=lambda *_: ea("ee"))
        mgr = _s(live_metadata=1, placements=[_s(monitor=mon)], decode_stats=False)
        mgr.on_forward_pass_end = lambda *_, **__: ea("ep")
        _p(eplb, _MANAGER=mgr)
        _p(mr, "prepare_token_constraints constraint_errors get_kvconnector")
        _p(mr, "sp_is_enabled pcp_is_enabled", lambda: 0)
        _p(mr, "get_tp_group get_pp_group", lambda: _s(world_size=1, is_last_rank=1))
        _p(mr, defers_output=lambda c, _: c.deferred, get_forward_context=lambda: fc)
        _p(mr, get_pcp_world_size=lambda: 1, reset_forward_context=lambda: ea("rst"))
        _p(mr, SpecStatusQueue=lambda *_: _s("send drain receive"))
        _p(mr, CpuGpuBuffer=lambda n, **_: _s(gpu=torch.zeros(n, dtype=i32)))
        _p(prd, record_function=lambda n: (ea(f"prof:{n}"), nullcontext())[1])
        _p(mr.torch.cuda, "Stream", stream=lambda _: nullcontext())
        _p(mr.torch.cuda, current_stream=lambda: cs)
        mp.setenv("ATOM_POST_REPLY_DRAFTER", "1")
        n0 = "next_token_ids state_maintenance_ops required_channel structured_requests"
        b0 = _s("any_logprobs is_dummy_run is_mixed flush_prev", False).__dict__
        b0 |= _s(n0, None, total_tokens_num=1, total_seqs_num=1).__dict__
        b0 |= {"req_ids": [1], "cu_stream_fraction": 1.0, "temperatures": [0.0]}

        def _b(tag="b", pre=0, out=True, ss=0):
            b = _s(tag=tag, num_spec_step=ss, produces_output=lambda: out, **b0)
            b.total_seqs_num_prefill = b.total_tokens_num_prefill = pre
            b.total_seqs_num_decode = b.total_tokens_num_decode = 1 - pre
            return b

        def _run(r, items, primary=True):
            ev.clear()
            rpcs = [x if isinstance(x, tuple) else ("forward", [x]) for x in items]
            out, w = [], ap.AsyncIOProc.__new__(ap.AsyncIOProc)
            po = _s(send=lambda o: (out.append(o), ea("send"))) if primary else None
            kn = "_side_kv_error kv_output all_ranks_barrier"
            w.__dict__.update(_s(kn, None).__dict__, label="w", rank=0, runners=[r])
            w.primary_output, w.get_func = po, iter(rpcs + [("exit", [])]).__next__
            w._serialize_rpc_result = lambda _: [b"ok"]
            w.rpc_output = _s(send_multipart=lambda _: ea("rpc"))
            w._run_generic_rpc = lambda rn, f, a, kw, _: getattr(rn, f)(*a, **kw)
            return (w.busy_loop(), out)[1]

        r1 = "_advance_forward_vars _gate_staging_reuse _mark_staging_h2d_enqueued "
        r2 = "_settle_target_pcp_split _finish_pp_aux _kv_after_forward "
        rs = "eplb_manager _served _settle_outputs step_dp_sync attn_family"
        evn = "_done_event _model_fwd_event forward_done_event"
        rb = _s(f"{r1}{r2}_run_post_forward_state_stores").__dict__
        rb |= _s(f"{rs} _post_reply_draft", None).__dict__
        rb |= _s(evn, _s("record")).__dict__ | {"device": torch.device("cpu")}
        rb |= {"_decode_streams": {1.0: cs}, "exit": lambda: ea("x")}
        rb["attn_metadata_builder"] = _s("commit_speculative_state publish_draft_state")
        rb |= {"run_model": lambda *_: hid, "sampler": lambda *_, **__: samp}
        rb |= {"prepare_model": lambda _: pm, "verify_head": _s(ids_agree=True)}
        rb["run_lm_head"] = lambda *_: (None, torch.zeros((1, 8)))
        rb["_record_forward_vars_event"] = lambda: ea("fv")
        rb["_record_kv_cache_ready"] = lambda b: ea(f"kv:{b.tag}")

        def _wire(m=None, cls=None, **opts):
            fc.spec_decode_metadata = ev.clear()
            m, o, q, step = m or mp, opts.get, [], []
            hd = bool(opts.get("has_drafter", 1))
            d2h = _s("drain", send=lambda t: q.append(t.numpy().copy()) or "ev")
            d2h.receive = lambda: (ea("rx"), q.pop(0) if q else None)[1]
            m.setattr(mr, "D2HQueue", lambda *_: d2h)
            m.setattr(mr, "_kv_config_has_producer", lambda _: bool(o("pd")))
            r = (cls or mr.ModelRunner).__new__(cls or mr.ModelRunner)
            pc = _s(data_parallel_size=2 if o("dp") else 1)
            cfg = _s(max_num_seqs=4, deferred=bool(o("def_out", 1)), parallel_config=pc)
            r.__dict__.update(rb, config=cfg)
            r._kv_pool_memory_provider = _s(shares_blocks=bool(o("sb")))
            tp = r.tokenID_processor = mr.tokenIDProcessor(r, 4, hd, 2)
            tp.input_ids.gpu[:] = torch.tensor([0, 91, 92, 93, 0], dtype=i32)
            tp.prev_rejected_num = tp.prev_bonus_num = np.zeros(1, np.int32)
            tp.prepare_sampled_ids = lambda b, *_a, **_k: (
                setattr(tp, "prev_req_ids", tp.prev_batch and tp.prev_batch.req_ids),
                setattr(tp, "prev_batch", b),
                ({1: (40 + len(step),)}, None) if tp.prev_req_ids else ({}, None),
            )[-1]
            ring = [torch.zeros((2, 2), dtype=i32) for _ in range(2)]
            r.profiler, r._ring, r._seen = o("p"), ring, []
            r._commit_target_step = lambda b, anc: (r._seen.append(anc), idx)[-1]

            def _propose(**kw):
                t0, p0 = int(kw["target_token_ids"][0]), int(kw["target_positions"][0])
                assert (t0, p0) == (91, 77) and torch.is_inference_mode_enabled()
                h, li = kw["target_hidden_states"], kw["last_token_indices"]
                assert h is hid and li is idx
                k, nt, nr = len(step) + 1, kw["next_token_ids"], kw["num_reject_tokens"]
                r._seen.append((int(nt[0]), int(nr[0])))
                step.append(ea(f"p:{k}"))
                ring[k & 1][:1].copy_(torch.tensor([[k * 10 + 1, k * 10 + 2]]))
                return ring[k & 1][:1]

            if hd:
                w = o("draft_w", 3)
                dr = _s("compute_draft_kv", propose=_propose, draft_tokens_per_seq=w)
                dr.draft_kv_duplicates_propose, dr.verify_scheduler = False, o("vs")
                dr.context_kv_only, r.drafter = False, dr
                m.setattr(mr, "Drafter", type(dr))
                tp.bind_drafter(w, hold_for_dp_align=r._dp_draft_lockstep_active())
            return r

        yield _s(mr=mr, ap=ap, ev=ev, mon=mon, fc=fc, b=_b, run=_run, w=_wire)


def test_step_rpc_overlap_eplb_profiler_nonprimary_and_sentinels(env):
    tp = (r := env.w(p=object())).tokenID_processor
    r.profile_twice = lambda: [r.forward(env.b("p0")), r.forward(env.b("p1"))]
    g_rpc = ("forward", [env.ap.RpcPayload("r1", (env.b("g0"),))])
    p0, p1 = env.run(r, [("profile_twice", []), g_rpc])[0]
    assert not p0.draft_token_ids.size and p1.draft_token_ids.tolist() == [[11, 12]]
    e1 = "es p:1 rx rst fv kv:p0 ee ep es wait p:2 rx rst fv kv:p1 ee ep send"
    assert " ".join(env.ev) == f"{e1} es wait p:3 rx rst fv kv:g0 ee ep rpc x"
    tp.prev_batch, tp.prev_req_ids, tp.pre_num_decode_token_per_seq = None, None, 1
    st = torch.tensor([[1], [3], [99]], dtype=torch.int64)
    ver = _s(token_ids=torch.tensor([[19, 42]], dtype=torch.int32), spec_status=st)
    env.fc.spec_decode_metadata, r.run_lm_head = object(), lambda *_: (ver, None)
    s0, s1 = env.run(r, [env.b("s0", ss=1), env.b("s1", ss=1)])
    assert not s0.draft_token_ids.size and s1.draft_token_ids.tolist() == [[41, 42]]
    assert tp.pre_num_decode_token_per_seq == 3 and r._seen[-1] == (42, 3)
    assert tp.draft_token_ids.data_ptr() == r._ring[1].data_ptr()
    assert r._seen[-2].data_ptr() == st[2].data_ptr() and int(r._seen[-2][0]) == 99
    p = "es rx send prof:ATOM::post_reply_draft wait"
    e2 = f"{p} p:4 rst fv kv:s0 ee ep"
    assert " ".join(env.ev) == f"{e2} {p} p:5 rst fv kv:s1 ee ep x"
    r.profiler, r._seen = None, []
    assert not env.run(r, [env.b("t1", ss=1)], primary=False)
    assert " ".join(env.ev) == "es rx wait p:6 rst fv kv:t1 ee ep x"
    assert r._seen[0].data_ptr() == st[2].data_ptr() and int(r._seen[0][0]) == 99
    assert r._seen[1] == (42, 3) and tp.draft_token_ids.tolist() == [[61, 62]]
    assert tp.draft_token_ids.data_ptr() == r._ring[0].data_ptr()
    assert env.w(dp=True, draft_w=1).tokenID_processor._draft_ids_buf.shape == (4, 2)
    tp = (r := env.w(dp=True, draft_w=3)).tokenID_processor
    assert tp.clean() is tp.draft_token_ids is None and env.run(r, [env.b("s0")])
    buf, v0 = tp._draft_ids_buf, tp._draft_ids_buf._version
    assert r.forward(env.b("m0", out=False)) and buf.shape == (4, 3)
    assert tp.draft_token_ids.data_ptr() == buf.data_ptr() and buf._version > v0
    assert r.forward(env.b("m1", out=False)) and buf._version == v0 + 1
    assert tp.draft_token_ids.tolist() == [[11, 12]]
    tp.draft_token_ids = None
    assert r.forward(env.b("m_nil", out=False)) and tp.draft_token_ids is None
    tp.draft_token_ids = torch.tensor([[101, 102]], dtype=torch.int64)
    assert r.forward(env.b("m_i64", out=False)) and tp._draft_ids_buf.shape == (4, 3)
    assert tp._draft_ids_buf.dtype == tp.draft_token_ids.dtype == torch.int64
    assert tp.draft_token_ids.tolist() == [[101, 102]]
    tp._draft_ids_buf[:1, :2].copy_(torch.tensor([[7, 8]], dtype=torch.int64))
    tp0 = env.w(def_out=0).tokenID_processor
    assert tp0.prepare_draft_ids(env.b(), torch.tensor([[7, 8]])).tolist() == [[7, 8]]


def test_served_draft_ids_gates_kv_and_exceptions(env, monkeypatch):
    r, served = env.w(), np.array([[77, 88]], dtype=np.int32)
    r._served = _s(served_draft_ids=lambda bs: served, output_stream=None)
    assert env.run(r, [env.b("mono")])[0].draft_token_ids is served
    assert " ".join(env.ev) == "es rst fv kv:mono ee ep send x"
    r._served = None
    assert env.run(r, [env.b("norm")])
    assert " ".join(env.ev) == "es rx send p:1 rst fv kv:norm ee ep x"
    mr, k_env, reads = env.mr, "ATOM_POST_REPLY_DRAFTER", []
    env_d, orig = mr.envs.environment_variables, mr.envs.environment_variables[k_env]
    with monkeypatch.context() as m:
        for raw, exp in (("true", True), ("false", False)):
            assert (m.setenv(k_env, raw), mr.envs.ATOM_POST_REPLY_DRAFTER)[1] is exp
        m.setenv(k_env, "0")
        m.setitem(env_d, k_env, lambda: reads.append(1) or orig())
        r_off = env.w(m)
        assert r_off.tokenID_processor._draft_ids_buf is None
        env.run(r_off, [env.b("a"), env.b("b")])
    assert reads == [1] and not r_off._post_reply_draft.eligible
    assert " ".join(env.ev[:8]) == "es p:1 rx rst fv kv:a ee ep"
    g1 = ({"has_drafter": 0}, {"def_out": 0, "dp": 1}, {"pd": 1}, {"sb": 1})
    vs, sub = _s("record_ell", ell_nonblocking=dict), type("_S", (mr.ModelRunner,), {})
    for kw in (*g1, {"vs": vs}, {"cls": mr.RapidServeModelRunner}, {"cls": sub}):
        g = env.w(**kw)
        if kw.get("cls") is mr.RapidServeModelRunner:
            g._kv_pool_memory_provider = None
        assert g.forward_step_rpc(env.b("g"), None) and not g._post_reply_draft.eligible
        assert g.tokenID_processor._draft_ids_buf is None is g._post_reply_draft._reply
    with monkeypatch.context() as m:
        m.setattr(mr, "get_kvconnector", lambda: _s())
        env.run(env.w(m), [env.b("d", 0), env.b("p", 1)])
    ec = "es rx send p:1 rst fv kv:d ee ep es wait p:2 rx rst fv kv:p ee ep send x"
    assert " ".join(env.ev) == ec
    k, rr = [1], (n := env.w()).run_model
    n.run_model = lambda i, b: (k and (k.pop(), n.forward(env.b("n"))), rr(i, b))[-1]
    env.run(n, [env.b("outer")])
    en = "es es p:1 rx rst fv kv:n ee ep rx send wait p:2 rst fv kv:outer ee ep x"
    assert " ".join(env.ev) == en
    n.run_model, st = rr, n._post_reply_draft
    for tgt, attr, exp in (
        (mr, "constraint_errors", ["es", "rx"]),
        (env.mon, "on_forward_start", []),
        (n.drafter, "propose", ["es", "rx", "send", "wait", "rst"]),
    ):
        with monkeypatch.context() as m:
            m.setattr(tgt, attr, lambda *_a, **_k: 1 / 0)
            pytest.raises(ZeroDivisionError, env.run, n, [env.b("err")])
        assert (env.ev, st._reply, st._replied, st.draft_inputs) == (exp, None, 0, None)
