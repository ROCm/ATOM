# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter


def test_post_reply_drafter_rpc_gates_eplb_and_lifetime(monkeypatch):
    def _n(*_a, **_k):
        return None

    def _s(names="", val=_n, **kw):
        return SimpleNamespace(**dict.fromkeys(names.split(), val), **kw)

    def _p(obj, names="", val=_n, **kw):
        for k, x in {**dict.fromkeys(names.split(), val), **kw}.items():
            monkeypatch.setattr(obj, k, x)

    b0 = _s("any_logprobs is_dummy_run is_mixed flush_prev", False).__dict__
    b0 |= _s("next_token_ids state_maintenance_ops required_channel", None).__dict__
    b0 |= _s("total_tokens_num total_seqs_num", 1, num_spec_step=0).__dict__
    b0 |= {"req_ids": [1], "cu_stream_fraction": 1.0, "temperatures": [0.0]}
    b0["structured_requests"] = None

    def _b(tag="b", pre=0, out=True):
        d, b = 1 - pre, SimpleNamespace(**b0, tag=tag, produces_output=lambda: out)
        b.total_seqs_num_prefill = b.total_tokens_num_prefill = pre
        b.total_seqs_num_decode = b.total_tokens_num_decode = d
        return b

    def _run(runner, rpcs, primary=True):
        ev.clear()
        out, w = [], ap.AsyncIOProc.__new__(ap.AsyncIOProc)
        w.__dict__ |= _s("_side_kv_error kv_output all_ranks_barrier", None).__dict__
        po = _s(send=lambda o: (out.append(o), ea("send"))) if primary else None
        w.__dict__.update(label="w", rank=0, runners=[runner], primary_output=po)
        w.get_func, w._serialize_rpc_result = iter(rpcs).__next__, lambda _: [b"ok"]
        w.rpc_output = _s(send_multipart=lambda _: ea("rpc"))
        w._run_generic_rpc = lambda rn, f, a, kw, _: getattr(rn, f)(*a, **kw)
        w.busy_loop()
        return out

    with atom_without_aiter() as load:
        m1 = "model_engine.model_runner model_engine.async_proc"
        m2 = "spec_decode.post_reply_draft model_ops.eplb"
        mr, ap, prd, eplb = (load(f"atom.{m}") for m in f"{m1} {m2}".split())
        i32, ev = torch.int32, []
        ea = ev.append
        pos, hid = torch.tensor([77], dtype=torch.int64), torch.tensor([[3.5, 4.5]])
        samp, idx = torch.tensor([42], dtype=i32), torch.tensor([5], dtype=i32)
        pm = (pos, pos, None, None, True, False)
        fc = _s("spec_decode_metadata", None, context=_s(positions=pos))
        cur_s = _s("wait_stream", wait_event=lambda _: ea("wait"))
        _p(mr, "prepare_token_constraints constraint_errors")
        _p(mr, "sp_is_enabled pcp_is_enabled", lambda: 0)
        _p(mr, get_kvconnector=lambda: None, defers_output=lambda c, _: c.deferred)
        _p(mr, get_forward_context=lambda: fc, get_pcp_world_size=lambda: 1)
        _p(mr, "get_tp_group get_pp_group", lambda: _s(world_size=1, is_last_rank=1))
        _p(mr, reset_forward_context=lambda: ea("rst"))
        _p(mr, SpecStatusQueue=lambda *_: _s("send drain receive"))
        _p(mr, CpuGpuBuffer=lambda n, **_: _s(gpu=torch.zeros(n, dtype=i32)))
        _p(prd, record_function=lambda n: (ea("prof"), nullcontext())[1])
        _p(mr.torch.cuda, stream=lambda _: nullcontext(), Stream=lambda *_: None)
        _p(mr.torch.cuda, current_stream=lambda: cur_s)
        r1 = "_advance_forward_vars _gate_staging_reuse _mark_staging_h2d_enqueued"
        r2 = "_settle_target_pcp_split _finish_pp_aux _kv_after_forward"
        rn_s = "eplb_manager _served _settle_outputs step_dp_sync attn_family"
        r_ev = "_done_event _model_fwd_event forward_done_event"
        r_base = _s(f"{r1} {r2} _run_post_forward_state_stores").__dict__
        r_base |= _s(rn_s, None).__dict__ | _s(r_ev, _s("record")).__dict__
        r_base |= {"device": torch.device("cpu"), "_decode_streams": {1.0: cur_s}}
        amb = _s("commit_speculative_state publish_draft_state")
        r_base |= {"attn_metadata_builder": amb, "exit": lambda: ea("x")}
        r_base |= {"_commit_target_step": lambda *_: idx, "run_model": lambda *_: hid}
        r_base |= {"sampler": lambda *_, **__: samp, "prepare_model": lambda _: pm}
        r_base["run_lm_head"] = lambda *_: (None, torch.zeros((1, 8)))
        r_base["_record_forward_vars_event"] = lambda: ea("fv")
        r_base["_record_kv_cache_ready"] = lambda b: ea(f"kv:{b.tag}")

        def _wire(m=monkeypatch, cls=None, **opts):
            o, q, step, hd = opts.get, [], [], bool(opts.get("has_drafter", 1))
            d2h = _s("drain", send=lambda t: q.append(t.numpy().copy()) or "ev")
            d2h.receive = lambda: (ea("rx"), q.pop(0) if q else None)[1]
            m.setattr(mr, "D2HQueue", lambda *_: d2h)
            m.setattr(mr, "_kv_config_has_producer", lambda _: bool(o("pd")))
            r = (cls or mr.ModelRunner).__new__(cls or mr.ModelRunner)
            pc = _s(data_parallel_size=2 if o("dp") else 1)
            cfg = _s(max_num_seqs=4, deferred=bool(o("def_out", 1)), parallel_config=pc)
            pool = None if o("no_pool") else _s(shares_blocks=bool(o("sb")))
            r.__dict__.update(r_base, config=cfg, _kv_pool_memory_provider=pool)
            tp = mr.tokenIDProcessor(r, 4, use_spec=hd, num_spec_tokens=2)
            r.tokenID_processor = tp
            tp.input_ids.gpu[:] = torch.tensor([0, 91, 92, 93, 0], dtype=i32)
            tp.prev_rejected_num = tp.prev_bonus_num = np.zeros(1, np.int32)
            tp.prepare_sampled_ids = lambda b, *_a, **_k: (
                setattr(tp, "prev_req_ids", tp.prev_batch and tp.prev_batch.req_ids),
                setattr(tp, "prev_batch", b),
                ({1: (40 + len(step),)}, None) if tp.prev_req_ids else ({}, None),
            )[-1]
            ring = [torch.zeros((2, 2), dtype=i32) for _ in range(2)]
            r.profiler, r._final_chunk_ready, r._ring = o("p"), o("fcr"), ring

            def _propose(**kw):
                v = (int(kw["target_token_ids"][0]), int(kw["target_positions"][0]))
                v += (int(kw["next_token_ids"][0]), int(kw["num_reject_tokens"][0]))
                assert v == (91, 77, 0 if len(step) in (5, 6, 7) else 42, 0)
                h, li = kw["target_hidden_states"], kw["last_token_indices"]
                assert torch.is_inference_mode_enabled() and h is hid and li is idx
                k = len(step) + 1
                step.append(ea(f"p:{k}"))
                ring[k & 1][:1].copy_(torch.tensor([[k * 10 + 1, k * 10 + 2]]))
                return ring[k & 1][:1]

            if hd:
                dr = _s("compute_draft_kv", propose=_propose, draft_tokens_per_seq=3)
                dr.draft_kv_duplicates_propose, dr.verify_scheduler = False, o("vs")
                dr.context_kv_only, r.drafter = bool(o("ckv")), dr
                m.setattr(mr, "Drafter", type(dr))
                tp.bind_drafter(3, hold_for_dp_align=r._dp_draft_lockstep_active())
            return r

        mon = _s(on_forward_start=lambda: ea("es"), on_forward_end=lambda *_: ea("ee"))
        mgr = _s(live_metadata=1, placements=[_s(monitor=mon)], decode_stats=False)
        mgr.on_forward_pass_end = lambda *_, **__: ea("ep")
        _p(eplb, _MANAGER=mgr)
        monkeypatch.setenv("ATOM_POST_REPLY_DRAFTER", "1")
        r, U = _wire(p=object(), dp=True), prd.PostReplyDraft.UNARMED
        tp, ex = r.tokenID_processor, ("exit", [])
        assert tp._draft_ids_buf.shape == (4, 3)
        r.profile_twice = lambda: [r.forward(_b("p0")), r.forward(_b("p1"))]
        g_rpc = ("forward", [ap.RpcPayload("r1", (_b("g0"),))])
        p0, p1 = _run(r, [("profile_twice", []), g_rpc, ex])[0]
        assert not p0.draft_token_ids.size and p1.draft_token_ids.tolist() == [[11, 12]]
        e1 = "es p:1 rx rst fv kv:p0 ee ep es wait p:2 rx rst fv kv:p1 ee ep send"
        assert " ".join(ev) == f"{e1} es wait p:3 rx rst fv kv:g0 ee ep rpc x"
        tp.prev_batch, tp.prev_req_ids, tp.pre_num_decode_token_per_seq = None, None, 1
        s0, s1 = _run(r, [("forward", [_b("s0")]), ("forward", [_b("s1")]), ex])
        assert not s0.draft_token_ids.size and s1.draft_token_ids.tolist() == [[41, 42]]
        assert tp.pre_num_decode_token_per_seq == 3
        assert tp.draft_token_ids.data_ptr() == r._ring[1].data_ptr()
        e2 = "es rx send prof wait p:4 rst fv kv:s0 ee ep"
        assert " ".join(ev) == f"{e2} es rx send prof wait p:5 rst fv kv:s1 ee ep x"
        buf, v0 = tp._draft_ids_buf, tp._draft_ids_buf._version
        r.forward(_b("m0", out=False))
        assert tp.draft_token_ids.data_ptr() == buf.data_ptr() and buf._version > v0
        r.forward(_b("m1", out=False))
        assert buf._version == v0 + 1 and tp.draft_token_ids.tolist() == [[51, 52]]
        tp.draft_token_ids = None
        assert r.forward(_b("m_nil", out=False)) and tp.draft_token_ids is None
        tp.draft_token_ids = buf[:1, :2]
        assert not _run(r, [("forward", [_b("t1")]), ex], primary=False)
        k_env, env_d = "ATOM_POST_REPLY_DRAFTER", mr.envs.environment_variables
        reads, orig = [], env_d[k_env]
        with monkeypatch.context() as m:
            for raw, exp in (("true", True), ("false", False)):
                m.setenv(k_env, raw)
                assert mr.envs.ATOM_POST_REPLY_DRAFTER is exp
            m.setenv(k_env, "0")
            m.setitem(env_d, k_env, lambda: reads.append(1) or orig())
            r_off = _wire(m)
            assert r_off.tokenID_processor._draft_ids_buf is None
            _run(r_off, [("forward", [_b("a")]), ("forward", [_b("b")]), ex])
        assert reads == [1] and not r_off._post_reply_draft.eligible
        assert " ".join(ev[:8]) == "es p:1 rx rst fv kv:a ee ep"
        rp = _wire(no_pool=True)
        assert rp.forward_step_rpc(_b("w"), None) and rp._post_reply_draft is None
        rp._kv_pool_memory_provider = _s(shares_blocks=True)
        assert rp.forward_step_rpc(_b("w2"), None) and not rp._post_reply_draft.eligible
        sub = type("_Sub", (mr.ModelRunner,), {})
        vs = _s("record_ell", ell_nonblocking=dict)
        g1 = ({"has_drafter": 0}, {"ckv": 1}, {"def_out": 0, "dp": 1}, {"pd": 1})
        g2 = ({"fcr": {}}, {"vs": vs}, {"cls": mr.RapidServeModelRunner}, {"cls": sub})
        for kw in g1 + g2:
            g = _wire(**kw)
            assert g.tokenID_processor._draft_ids_buf is None
            assert g.forward_step_rpc(_b("g"), None)
            assert not g._post_reply_draft.eligible and g._post_reply_draft._reply is U
        _p(mr, get_kvconnector=lambda: _s("publish_prefill_chunks"))
        _run(_wire(), [("forward", [_b("d", 0)]), ("forward", [_b("p", 1)]), ex])
        ec = "es rx send p:1 rst fv kv:d ee ep es wait p:2 rx rst fv kv:p ee ep send x"
        assert " ".join(ev) == ec
        _p(mr, get_kvconnector=lambda: None)
        n, k = _wire(), [1]
        rr = n.run_model
        n.run_model = lambda i, b: (k and (k.pop(), n.forward(_b("n"))), rr(i, b))[-1]
        _run(n, [("forward", [_b("outer")]), ex])
        en = "es es p:1 rx rst fv kv:n ee ep rx send wait p:2 rst fv kv:outer ee ep x"
        assert " ".join(ev) == en
        n.run_model, st = rr, n._post_reply_draft
        for tgt, attr, exp in (
            (mr, "constraint_errors", ["es", "rx"]),
            (mon, "on_forward_start", []),
            (n.drafter, "propose", ["es", "rx", "send", "wait", "rst"]),
        ):
            with monkeypatch.context() as m:
                m.setattr(tgt, attr, lambda *_a, **_k: 1 / 0)
                pytest.raises(ZeroDivisionError, _run, n, [("forward", [_b("err")])])
            assert ev == exp and st._reply is U and st._draft_inputs is None
