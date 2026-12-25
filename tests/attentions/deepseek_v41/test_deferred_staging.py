# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Single-pass deferred staging and settle for DeepSeek-V4.1 speculative decode."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
from atom.utils import CpuGpuBuffer
from atom.utils.h2d import PublicationOwner
from tests.attentions.deepseek_v41 import helpers as h


def _run(mp, heads, rej, *, owed=True, grp=True, dummy=False, svc=None):
    from atom.model_ops.attentions.deepseek_v41 import backend as bm
    from atom.model_ops.attentions.deepseek_v41 import cache as cm
    from atom.model_ops.attentions.deepseek_v41 import metadata as mm
    from atom.model_ops.attentions.deepseek_v41.score_planner import ScorePlanner
    from atom.model_ops.deepseek_v41.score_workspace import ScoreWorkspace

    bs, q, n, ntok = 4, 6, len(heads), 24
    kw = {"kv_dtype": "fp8", "speculative_tokens": 5, "layer_ratios": (1, 2)}
    geo = V41PoolGeometry(2, ((0, 1), (1, 2)), 128, 16, 32, 128, **kw)
    bufs = h.metadata_buffers(bs, ntok, 8, "cpu", geo)
    bufs["positions"].publication_group = "v41_step"
    r_arr, proc = np.asarray(rej, np.int32), NS(spec_status_owed=owed)
    proc.verify_ctx_lens = lambda sh: sh if proc.spec_status_owed else sh - r_arr
    proc.take_deferred_spec_status = lambda: setattr(proc, "spec_status_owed", False)
    ws = ScoreWorkspace(geo, ntok, 8, "cpu", pages=8)
    cache = cm.PagedAttentionCache(geo, 8, bs, "cpu", max_tokens=ntok, workspace=ws)
    mr = NS(forward_vars=bufs, config=NS(enable_tbo=False), tokenID_processor=proc)
    mr.spec_status_deferred, mr.h2d_groups = False, None
    b = bm.DeepseekV41MetadataBuilder.__new__(bm.DeepseekV41MetadataBuilder)
    b.geometry, b.device, b.block_size, b.max_bs = geo, "cpu", 128, bs
    b.max_num_batched_tokens, b.block_table_cols = ntok, 8
    b._prefill_window_fusion = b._decoder_replays = False
    b._prefill_window_staging = b._unsettled = b.engram = None
    b.step_planners, b.score_workspace, b.cache, b.model_runner = (), ws, cache, mr
    dr = NS(service=lambda *a, **k: svc, laid_out=lambda m: 0)
    b.decode_round = dr if svc is not None else None
    pl, cnt, pub_m = ScorePlanner(ws, (1, 2), ntok), [0, 0, 0, 0], set()
    b.add_step_planner(pl)

    def w(fn, i):
        return lambda *a, **k: (cnt.__setitem__(i, cnt[i] + 1), fn(*a, **k))[1]

    with mp.context() as m:
        w_sp = w(mm.stage_positions, 0)
        for mod in (mm, bm):
            m.setattr(mod, "stage_positions", w_sp)
        m.setattr(b, "_build_compress_plans", w(b._build_compress_plans, 1))
        b.step_planners, owner = (w(pl.__call__, 2),), None
        if grp:
            owner = PublicationOwner("cpu")
            ns = b.h2d_group_members()["step_metadata"]
            g = owner.group("step_metadata", tuple(owner.bind(bufs[k], k) for k in ns))
            mr.h2d_groups, rp = {"step_metadata": g}, g.publish

            def _pub(*a, **k):
                cnt[3] += 1
                pub_m.update(mb.name for mb, x in zip(g.members, g.counts) if x)
                return rp(*a, **k)

            m.setattr(g, "publish", _pub)
            owner.begin()
        h.stage_query_layout(b, (q,) * n, bs, ntok)
        bt = NS(is_dummy_run=dummy, is_final_chunk=None, replaying={})
        bt.multimodal_data, bt.num_scheduled_tokens, bt.num_spec_step = {}, (q,) * n, 5
        bt.state_slots_committed = [] if dummy else list(range(n))
        bt.req_ids = (-1,) * n if dummy else tuple(range(n))
        bt.context_lens = tuple(x + q for x in heads)
        bt.block_tables, bt.total_seqs_num = ((0, 1, 2, 3, 4, 5),) * n, n
        bt.total_tokens_num = n * q
        md, pos = b.prepare_decode(bt, bs, ntok, q)
        pre = list(cnt)
        if owed:
            b.take_spec_status(proc)
        if owner is not None:
            owner.finish()
    return md, pos, bufs, cnt, pre, pub_m


def test_deferred_staging_and_contracts(monkeypatch):
    with atom_without_aiter():
        from atom.model_ops.attentions.deepseek_v41 import metadata as mm
        from atom.utils.forward_context import RoundService

        for rej in ([3, 1, 5], [0, 0, 0]):
            final = [x - r for x, r in zip([130, 261, 519], rej)]
            md, pos, bufs, cnt, pre, pub = _run(monkeypatch, [130, 261, 519], rej)
            assert pre == [0, 0, 0, 0] and cnt == [1, 1, 1, 1]
            assert set(md.step.planned) <= pub and pos is md.step.positions
            ref, _, rb, rc, _, _ = _run(monkeypatch, final, [0, 0, 0], owed=False)
            assert rc == cnt and md.max_seqlen_k == ref.max_seqlen_k
            assert md.step.request_positions.tolist() == final
            assert all(torch.equal(b.gpu, rb[k].gpu) for k, b in bufs.items())
        ml, _, _, cl, pl, _ = _run(
            monkeypatch, [130, 261], [2, 0], svc=RoundService.LEAN
        )
        assert (
            pl[0] == 0 and cl == [1, 0, 0, 1] and not (ml.step.plans or ml.step.planned)
        )
        md_d, _, _, cd, pd, _ = _run(monkeypatch, [130, 261], [3, 1], dummy=True)
        assert pd[0] == cd[0] == 1 and md_d.step.request_positions.tolist() == [
            130,
            261,
        ]
        mu, _, bu, cu, pu, _ = _run(monkeypatch, [130, 261], [2, 0], grp=False)
        assert pu[0] == 1 and cu[0] == 2 and cu[3] == 0 and mu.step.planned
        for k, v in mu.step.planned.items():
            assert len(v) > 0 and torch.equal(v, bu[k].gpu[: len(v)])
        r0 = h.PagedRequest(0, 0, 0, 5, 0, (0,))
        r1 = h.PagedRequest(1, 126, 5, 4, 1, (0, 1))
        rs, dev = (1, 2, 4, 8, 128), torch.device("cpu")
        st = h.prepare_step((r0, r1), dev, running_bs=4, running_tokens=12, ratios=rs)
        for r in rs:
            assert torch.equal(st.visible[r], ((st.positions + 1) // r).to(torch.int32))
        owner, ub = PublicationOwner("cpu"), h.metadata_buffers(1, 4, 2, "cpu")
        for k in ("v41_index_visible_1", "plan"):
            ub[k] = CpuGpuBuffer(4, dtype=torch.int32, device="cpu", pin_memory=False)
        ks = ("positions", "cu_seqlens_q", "batch_id_per_q_token", "block_tables")
        ks += ("v41_index_visible_1", "plan")
        grp = owner.group("ub0", tuple(owner.bind(ub[k], f"ub0_{k}") for k in ks))
        owner.begin()
        kw = {"buffers": ub, "buffer_prefix": "ub0_", "ratios": (1,)}
        kw["publication_group"] = grp
        kw["planners"] = (lambda _b, _n: mm.StepPlan({"plan": 2}, {"h": 1}),)
        sp0, bt0 = (mm.RequestSpan(0, 4, 0, 2, 0),), [np.array([0, 1], np.int32)]
        ust = mm.prepare_batch_step(sp0, dev, block_tables=bt0, **kw)
        assert ust.planned["plan"].data_ptr() == ub["plan"].gpu.data_ptr()
        assert grp.counts[grp.indices["ub0_plan"]] == 2
        owner.finish()
        with pytest.raises(ValueError, match="defer_positions requires"):
            mm.prepare_batch_step(sp0, dev, block_tables=bt0, defer_positions=True)
