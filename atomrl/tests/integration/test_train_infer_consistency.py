# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Train/infer consistency (ATOMRL_CONSISTENT=1) helpers.

Run inside the ATOM image: pytest tests/integration/test_train_infer_consistency.py
"""

from __future__ import annotations

import importlib
import logging
import sys
import types

import pytest
import torch

decode_align = pytest.importorskip("atomrl.engine.alignment.decode_align")
qwen3_atom = pytest.importorskip("atomrl.lumen.models.qwen3.qwen3_atom")


@pytest.fixture
def clean_finders():
    """Drop any after-import finder a test installed."""
    before = list(sys.meta_path)
    yield
    sys.meta_path[:] = before


def test_after_import_runs_callback_once(tmp_path, monkeypatch, clean_finders):
    (tmp_path / "atomrl_hook_probe_mod.py").write_text("VALUE = 3\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    name = "atomrl_hook_probe_mod"
    seen: list[types.ModuleType] = []
    decode_align.after_import(name, seen.append)
    try:
        mod = importlib.import_module(name)
        importlib.import_module(name)
    finally:
        sys.modules.pop(name, None)
    assert len(seen) == 1
    assert seen[0] is mod
    assert mod.VALUE == 3


def test_after_import_runs_now_when_already_loaded(monkeypatch, clean_finders):
    name = "atomrl_hook_loaded_mod"
    mod = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, mod)
    seen: list[types.ModuleType] = []
    decode_align.after_import(name, seen.append)
    assert seen == [mod]


def test_after_import_finder_leaves_meta_path_after_firing(
    tmp_path, monkeypatch, clean_finders
):
    (tmp_path / "atomrl_hook_once_mod.py").write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    name = "atomrl_hook_once_mod"
    before = list(sys.meta_path)
    decode_align.after_import(name, lambda module: None)
    assert len(sys.meta_path) == len(before) + 1
    try:
        importlib.import_module(name)
    finally:
        sys.modules.pop(name, None)
    assert sys.meta_path == before


def test_tuned_gemm_patch_delegates_scaled_calls_unchanged():
    """per_Tensor FP8 linear calls ``mm`` with scale_a/scale_b; BF16 padding must not eat them."""
    seen: list[tuple] = []

    class _TunedGemm:
        def mm(
            self,
            inp,
            weights,
            bias=None,
            otype=None,
            scale_a=None,
            scale_b=None,
            scale_c=None,
            out=None,
        ):
            seen.append((scale_a, scale_b, scale_c, out))
            return "raw"

    module = types.SimpleNamespace(TunedGemm=_TunedGemm)
    decode_align._patch_tuned_gemm(module)
    x, w = torch.randn(2, 8), torch.randn(4, 8)
    assert module.TunedGemm().mm(x, w, None, None, scale_a=1, scale_b=2) == "raw"
    assert module.TunedGemm().mm(x, w, otype=None, scale_c=3, out="o") == "raw"
    assert seen == [(1, 2, None, None), (None, None, 3, "o")]


def test_scheduler_retired_ids_are_bounded_and_leave_a_rerun_request(monkeypatch):
    monkeypatch.setattr(decode_align, "_sched_retired", {})
    monkeypatch.setattr(decode_align, "_RETIRE_STAMPS", 3)
    monkeypatch.setattr(decode_align, "_retired", set())

    class _Scheduler:
        def postprocess(self, seqs, fwd_output):
            return seqs

        def preempt(self, seq):
            return True

        def schedule(self, req_ids=()):
            batch = types.SimpleNamespace(
                req_ids=list(req_ids), total_seqs_num=len(req_ids)
            )
            return batch, {}

    decode_align._patch_scheduler(types.SimpleNamespace(Scheduler=_Scheduler))
    sched = _Scheduler()
    sched.postprocess([types.SimpleNamespace(id=7)], None)
    assert sched.preempt(types.SimpleNamespace(id=9))

    stamped = [sched.schedule([1])[0].atomrl_retired for _ in range(3)]
    assert all(set(ids) == {7, 9} for ids in stamped)
    assert not hasattr(sched.schedule([1])[0], "atomrl_retired")
    assert decode_align._sched_retired == {}
    assert decode_align._retired == set()  # the worker's set is not the scheduler's

    sched.preempt(types.SimpleNamespace(id=11))
    first = sched.schedule([11])[0]
    assert first.atomrl_retired == (11,)  # the batch frees the old slot ...
    assert not hasattr(sched.schedule([11])[0], "atomrl_retired")  # ... once


def test_repeated_preemption_takes_one_entry_and_eviction_is_logged(
    monkeypatch, caplog
):
    monkeypatch.setattr(decode_align, "_sched_retired", {})
    monkeypatch.setattr(decode_align, "_RETIRE_MAX", 4)
    monkeypatch.setattr(decode_align, "_warned_retire_evict", False)

    for _ in range(100):  # one request preempted over and over
        decode_align._stamp_retired(1)
    assert list(decode_align._sched_retired) == [1]
    for req in (2, 3, 4):
        decode_align._stamp_retired(req)
    assert len(decode_align._sched_retired) == 4  # full, nothing evicted yet
    assert not caplog.records

    with caplog.at_level(logging.WARNING, logger="atomrl.alignment.decode"):
        decode_align._stamp_retired(5)  # a fifth distinct request evicts the oldest
        decode_align._stamp_retired(6)
    assert 1 not in decode_align._sched_retired and 5 in decode_align._sched_retired
    full = [r for r in caplog.records if "retirement table is full" in r.getMessage()]
    assert len(full) == 1  # logged once

    decode_align.reset_state()
    assert decode_align._warned_retire_evict is False


def test_startup_dir_ships_sitecustomize_or_fails(monkeypatch):
    server = pytest.importorskip("atomrl.engine.inference.atom_ray_server")
    startup = server._alignment_startup_dir()
    import os

    assert os.path.isfile(os.path.join(startup, "sitecustomize.py"))
    monkeypatch.setattr(os.path, "isfile", lambda path: False)
    with pytest.raises(FileNotFoundError, match="sitecustomize.py"):
        server._alignment_startup_dir()


def test_fp8_expert_owners_do_not_keep_modules_alive():
    import gc
    import weakref

    experts = pytest.importorskip("atomrl.moe.batch_invariant_fp8_experts")
    assert isinstance(experts._OWNERS, weakref.WeakSet)
    owner = torch.nn.Linear(1, 1)
    experts._OWNERS.add(owner)
    ref = weakref.ref(owner)
    del owner
    gc.collect()
    assert ref() is None and len(experts._OWNERS) == 0


def test_qk_rmsnorm_rejects_a_strided_head_dim():
    from atomrl.lumen.ops import aligned_bf16

    q = torch.randn(256, 4, dtype=torch.bfloat16).t()  # (4, 256), stride (1, 4)
    k = torch.randn(128, 4, dtype=torch.bfloat16).t()
    w = torch.ones(128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="unit stride"):
        aligned_bf16.qk_rmsnorm(q, k, w, w, 1e-6, 128)


def test_stable_mm_pads_onto_split_k_one_row(monkeypatch):
    split = {5: 4, 6: 2, 7: 1}
    monkeypatch.setattr(
        qwen3_atom,
        "get_GEMM_A16W16_config",
        lambda m, n, k, bias, dtype, otype: {"splitK": split.get(m, 1)},
    )
    monkeypatch.setattr(qwen3_atom, "_stable_m_cache", {})
    calls: list[int] = []

    def raw_mm(gemm, x, weight, bias, otype):
        calls.append(x.shape[0])
        return x @ weight.t()

    torch.manual_seed(0)
    x = torch.randn(1, 5, 16)
    w = torch.randn(4, 16)
    out = qwen3_atom.stable_mm(raw_mm, None, x, w, None, torch.float32)
    assert calls == [7]
    assert out.shape == (1, 5, 4)
    assert torch.equal(out, (x.reshape(5, 16) @ w.t()).reshape(1, 5, 4))

    calls.clear()
    qwen3_atom.stable_mm(raw_mm, None, torch.randn(7, 16), w, None, torch.float32)
    assert calls == [7]


def test_stable_mm_keeps_an_opus_split_k_row(monkeypatch):
    monkeypatch.setattr(
        qwen3_atom,
        "get_GEMM_A16W16_config",
        lambda m, n, k, bias, dtype, otype: {"libtype": "opus", "splitK": 8},
    )
    monkeypatch.setattr(qwen3_atom, "_stable_m_cache", {})
    calls: list[int] = []

    def raw_mm(gemm, x, weight, bias, otype):
        calls.append(x.shape[0])
        return x @ weight.t()

    qwen3_atom.stable_mm(raw_mm, None, torch.randn(3, 16), torch.randn(4, 16))
    assert calls == [3]


def test_stable_mm_warns_and_runs_unpadded_without_a_usable_row(monkeypatch, caplog):
    from atomrl.lumen.ops import aligned_bf16

    monkeypatch.delenv("ATOMRL_ALIGN_GEMM", raising=False)
    aligned_bf16.reset_env_cache()
    monkeypatch.setattr(
        qwen3_atom, "get_GEMM_A16W16_config", lambda *args: {"splitK": 4}
    )
    monkeypatch.setattr(qwen3_atom, "_stable_m_cache", {})
    calls: list[int] = []

    def raw_mm(gemm, x, weight, bias, otype):
        calls.append(x.shape[0])
        return x @ weight.t()

    with caplog.at_level(logging.WARNING, logger=qwen3_atom.logger.name):
        out = qwen3_atom.stable_mm(raw_mm, None, torch.randn(3, 16), torch.randn(4, 16))
    assert calls == [3] and out.shape == (3, 4)
    assert "no OPUS or splitK<=1 tuned row" in caplog.text


def test_fused_route_rejects_non_power_of_two_shapes():
    experts = pytest.importorskip("atomrl.moe.batch_invariant_experts")
    with pytest.raises(ValueError, match="power-of-two"):
        experts.fused_route(torch.randn(2, 60), 8)
    with pytest.raises(ValueError, match="power-of-two"):
        experts.fused_route(torch.randn(2, 64), 6)


def test_fp8_moe_pin_hides_the_1stage_table_from_other_threads(monkeypatch):
    import dataclasses
    import functools
    import threading
    import time
    import types

    fp8 = pytest.importorskip("atomrl.moe.batch_invariant_fp8_experts")
    per_1x128, per_token = "per_1x128", "per_token"

    @dataclasses.dataclass
    class Meta:
        run_1stage: bool
        stage1: object
        ksplit: int

    seen: list[int] = []
    inside = threading.Event()

    def get_2stage_cfgs(token, model_dim, inter_dim, expert, topk, *rest):
        if topk == 1:
            inside.set()
            time.sleep(0.2)
        else:
            seen.append(len(fm.fused_moe_1stage_dict["gfx"]))
        return Meta(False, functools.partial(print, splitk=4), 4)

    fm = types.ModuleType("aiter.fused_moe")
    fm.fused_moe_1stage_dict = {"gfx": {(0, per_1x128): "1stage"}}
    fm.get_2stage_cfgs = get_2stage_cfgs
    aiter = types.ModuleType("aiter")
    aiter.fused_moe = fm
    aiter.QuantType = types.SimpleNamespace(per_1x128=per_1x128)
    monkeypatch.setitem(sys.modules, "aiter", aiter)
    monkeypatch.setitem(sys.modules, "aiter.fused_moe", fm)
    fp8.pin_fp8_moe_dispatch()

    pinned = threading.Thread(
        target=fm.get_2stage_cfgs, args=(1, 8, 8, 4, 1, 0, 0, 0, per_1x128)
    )
    pinned.start()
    assert inside.wait(5)
    fm.get_2stage_cfgs(1, 8, 8, 4, 8, 0, 0, 0, per_token)
    pinned.join()
    assert seen == [1]


def test_reset_state_clears_a_previous_engines_singletons(monkeypatch):
    for name, value in (
        ("_step", (("req",), (1,), (4,), ((0, 1, 3, 4),))),
        ("_plan", {"blocked": True}),
        ("_static", {"rows": 1}),
        ("_prefill_plan", ("key", "plan")),
        ("_num_slots", 3),
        ("_capacity", 4096),
    ):
        monkeypatch.setattr(decode_align, name, value)
    decode_align._slot_of[7] = 0
    decode_align._slot_len[7] = 5
    decode_align._free_slots.append(2)
    decode_align._retired.add(7)
    decode_align._sched_retired[7] = 3
    decode_align._paged_write_skipped.add(7)
    decode_align._flags["ATOMRL_ALIGN_STATIC_DECODE"] = True

    decode_align.reset_state()

    assert decode_align._step is None
    assert decode_align._plan is None
    assert decode_align._static is None
    assert decode_align._prefill_plan is None
    assert decode_align._num_slots == 0
    assert decode_align._capacity == 8192
    assert not (
        decode_align._slot_of
        or decode_align._slot_len
        or decode_align._free_slots
        or decode_align._retired
        or decode_align._sched_retired
        or decode_align._paged_write_skipped
        or decode_align._flags
    )


def test_pool_grow_refuses_a_pool_built_for_another_slot_capacity(monkeypatch):
    module = types.SimpleNamespace()
    like = torch.zeros(4, 2, 8)
    monkeypatch.setattr(decode_align, "_num_slots", 1)
    monkeypatch.setattr(decode_align, "_pool_cap", lambda: 16)
    pool = decode_align._pool_grow(module, like)
    assert pool[0].shape[0] == 8 * 16
    assert decode_align._pool_grow(module, like) is pool
    monkeypatch.setattr(decode_align, "_pool_cap", lambda: 32)
    with pytest.raises(RuntimeError, match="built with 16"):
        decode_align._pool_grow(module, like)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_pool_grow_on_gpu_keeps_every_row_and_never_trips_the_capacity_guard(
    monkeypatch,
):
    """Drive plan -> write -> grow over several steps with real device tensors.

    A step with more than 8 sequences forces ``_pool_grow`` to reallocate. A
    planless ``_pool`` call, as a dummy or capture step makes, must read the
    same slot capacity as the planned writes, and every row written earlier
    must survive the copy.
    """
    decode_align.reset_state()
    cap, hk, d = 64, 2, 8
    monkeypatch.setattr(decode_align, "_capacity", cap)
    module = types.SimpleNamespace()
    expected: dict[tuple[int, int], float] = {}

    def run_step(req_ids, new_tokens, ends):
        spans = decode_align._step_spans(new_tokens, ends)
        monkeypatch.setattr(
            decode_align,
            "_step",
            (tuple(req_ids), tuple(new_tokens), tuple(ends), spans),
        )
        decode_align._plan_step()
        vals = []
        for req, new, end in zip(req_ids, new_tokens, ends):
            for pos in range(end - new, end):
                vals.append(float((req * 13 + pos) % 251))
                expected[(req, pos)] = vals[-1]
        k = (
            torch.tensor(vals, device="cuda")
            .view(-1, 1, 1)
            .expand(-1, hk, d)
            .contiguous()
            .bfloat16()
        )
        decode_align._pool_write(module, k, k.clone())
        plan = decode_align._plan
        decode_align._plan = None
        try:
            decode_align._pool(module, k)
        finally:
            decode_align._plan = plan
        decode_align._finish_step()

    def check_rows():
        k_pool, _ = module._atomrl_pool
        for (req, pos), value in expected.items():
            row = decode_align._slot_of[req] * cap + pos
            assert bool((k_pool[row] == value).all()), (req, pos)

    try:
        run_step([1, 2], [5, 3], [5, 3])
        check_rows()
        assert module._atomrl_pool[0].shape[0] == 8 * cap
        run_step([1, 2], [1, 1], [6, 4])
        check_rows()
        run_step(
            [1, 2, *range(3, 11)], [1, 1, *[2] * 8], [7, 5, *[2] * 8]
        )  # 10 sequences: past 8 slots
        assert module._atomrl_pool[0].shape[0] == 16 * cap
        check_rows()
    finally:
        decode_align.reset_state()


def test_split_keys_env_names_a_non_integer_value(monkeypatch):
    qlen1 = pytest.importorskip("atomrl.engine.alignment.qlen1_kernels")
    monkeypatch.setenv("ATOMRL_ALIGN_SPLIT_KEYS", "1k")
    with pytest.raises(
        ValueError, match="ATOMRL_ALIGN_SPLIT_KEYS='1k' is not an integer"
    ):
        qlen1._env_int("ATOMRL_ALIGN_SPLIT_KEYS", 1024)
    monkeypatch.setenv("ATOMRL_ALIGN_SPLIT_KEYS", "")
    assert qlen1._env_int("ATOMRL_ALIGN_SPLIT_KEYS", 1024) == 1024


def test_aligned_rope_cache_leaves_the_triton_branch(monkeypatch):
    """Prefill RoPE must run ATOM's aiter ``rotary_emb`` branch, not Triton.

    ATOM fixes ``use_triton_attn`` in ``__init__``; its Triton
    ``fused_qk_rope_reshape_and_cache`` rotates q and k with different
    arithmetic from the trainer's aiter RoPE.
    """
    seen: dict[str, object] = {}

    class _Impl:
        use_triton_attn = True

        def rope_cache(self, q, k, v, qkv, position, fwd_ctx):
            seen["triton"] = self.use_triton_attn
            return q, k, v

    monkeypatch.setattr(decode_align, "_plan", None)
    decode_align.patch_attention(types.SimpleNamespace(PagedAttentionImpl=_Impl))

    ctx = types.SimpleNamespace(context=types.SimpleNamespace(is_prefill=True))
    assert _Impl().rope_cache("q", "k", "v", None, None, ctx) == ("q", "k", "v")
    assert seen == {"triton": False}


@pytest.mark.parametrize("identity", [False, True])
@pytest.mark.parametrize("k", [0, 3])
@pytest.mark.parametrize("shards", [1, 2])
def test_aligned_score_rows_matches_training_log_softmax(identity, k, shards):
    """Rollout logprobs use the trainer's float32 ``log_softmax`` gather bit for bit."""
    token_logprobs = pytest.importorskip("atom.model_engine.token_logprobs")
    module = types.SimpleNamespace(_score_rows=token_logprobs._score_rows)
    decode_align._patch_score_rows(module)
    decode_align._patch_score_rows(module)
    assert module._score_rows._atomrl_log_softmax

    torch.manual_seed(0)
    flat = (torch.randn(4 if identity else 6, 998) * 8).to(torch.bfloat16)
    flat[:, 990:] = float("-inf")
    logits = flat.view(len(flat), shards, -1)
    rows = None if identity else torch.tensor([0, 2, 3, 5])
    ids = torch.tensor([4, 0, 989, 17])

    values, candidates, ranks = module._score_rows(logits, rows, ids, k)
    expected = torch.log_softmax((flat if identity else flat[rows]).float(), dim=-1)
    assert torch.equal(values[:, 0], expected.gather(-1, ids[:, None]).squeeze(-1))
    assert torch.equal(values[:, 1:], expected.gather(-1, candidates.long()))

    ref_values, ref_candidates, ref_ranks = token_logprobs._score_rows(
        logits, rows, ids, k
    )
    assert torch.equal(candidates, ref_candidates)
    assert torch.equal(ranks, ref_ranks)
    assert torch.allclose(values, ref_values, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton quant needs a GPU")
@pytest.mark.parametrize("shape", [(256, 256), (384, 128)])
def test_fp8_dense_weight_quant_matches_atom_bit_for_bit(shape):
    utils = pytest.importorskip("atom.quantization.quark.utils")
    from aiter.ops.shuffle import shuffle_weight
    from atomrl.lumen.ops.gemm import fp8_dense

    torch.manual_seed(1)
    w = torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
    q_ref, s_ref = utils.quantize_weight_to_fp8_128x128_blockscale(w, fp8_dense._fp8())
    q, s, t, t_s = fp8_dense._quant_weights([w])
    q_ref_t = q_ref.t().contiguous()
    assert torch.equal(
        q.view(torch.uint8), shuffle_weight(q_ref, layout=(16, 16)).view(torch.uint8)
    )
    assert torch.equal(
        t.view(torch.uint8), shuffle_weight(q_ref_t, layout=(16, 16)).view(torch.uint8)
    )
    assert torch.equal(s, s_ref)
    assert torch.equal(t_s, s_ref.t().contiguous())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton GEMM needs a GPU")
@pytest.mark.parametrize("n,k", [(6144, 4096), (4096, 12288), (1000, 4096)])
def test_rowinv_mm_rows_do_not_depend_on_m(monkeypatch, request, n, k):
    """Decode (M <= 32) and packed training (M ~ 4096) rows match bit for bit."""
    from atomrl.lumen.ops import aligned_bf16

    monkeypatch.setenv("ATOMRL_ALIGN_GEMM", "rowinv")
    aligned_bf16.reset_env_cache()
    # monkeypatch undoes the variable after this test; the cached switch must follow.
    request.addfinalizer(lambda: (monkeypatch.undo(), aligned_bf16.reset_env_cache()))
    torch.manual_seed(0)
    w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.02
    x = torch.randn(4096, k, dtype=torch.bfloat16, device="cuda")
    full = aligned_bf16.rowinv_mm(x, w)
    ref = x[:32].float() @ w.float().t()
    assert (full[:32].float() - ref).abs().max() < 0.05
    for m in (1, 5, 16, 32, 33, 100, 777, 2048):
        assert torch.equal(aligned_bf16.rowinv_mm(x[:m], w), full[:m])
    out = torch.empty(16, n, dtype=torch.bfloat16, device="cuda")
    via_stable = qwen3_atom.stable_mm(
        None, None, x[:16], w, None, torch.bfloat16, out=out
    )
    assert via_stable is out and torch.equal(out, full[:16])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton norm needs a GPU")
def test_qk_rmsnorm_matches_training_autograd():
    """Rollout's q/k norm on qkv views equals the trainer's ``_QKNormFn`` forward."""
    from atomrl.lumen.ops import aligned_bf16

    nq, nk, d = 4, 2, 128
    torch.manual_seed(0)
    qkv = torch.randn(300, (nq + 2 * nk) * d, dtype=torch.bfloat16, device="cuda") * 3
    wq = (torch.rand(d, device="cuda") + 0.5).to(torch.bfloat16)
    wk = (torch.rand(d, device="cuda") + 0.5).to(torch.bfloat16)
    q, k, _ = qkv.split([nq * d, nk * d, nk * d], dim=-1)
    qo, ko = aligned_bf16.qk_rmsnorm(q, k, wq, wk, 1e-6, d)
    for t in (1, 7, 32):
        q_t, k_t = aligned_bf16.qk_rmsnorm(q[:t], k[:t], wq, wk, 1e-6, d)
        assert torch.equal(q_t, qo[:t]) and torch.equal(k_t, ko[:t])

    xs = q.reshape(-1, d).float()
    ref = wq * (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + 1e-6)).to(
        torch.bfloat16
    )
    assert (qo.reshape(-1, d).float() - ref.float()).abs().max() < 0.05

    wq_p, wk_p = wq.clone().requires_grad_(True), wk.clone().requires_grad_(True)
    q_in = q.detach().clone().requires_grad_(True)
    k_in = k.detach().clone().requires_grad_(True)
    q_tr, k_tr = qwen3_atom._QKNormFn.apply(q_in, k_in, wq_p, wk_p, 1e-6, d)
    assert torch.equal(q_tr, qo) and torch.equal(k_tr, ko)
    (q_tr.float().sum() + k_tr.float().pow(2).sum()).backward()
    assert q_in.grad.shape == q.shape and torch.isfinite(q_in.grad).all()
    assert wk_p.grad.shape == wk.shape and torch.isfinite(wk_p.grad).all()


def test_grouped_padding_marks_each_row_and_refuses_no_rows():
    from atomrl.engine.alignment import qlen1_kernels

    hq, rep = 32, 4
    assert qlen1_kernels.grouped_padding([5, 6], hq, rep) == [
        5 * hq,
        6 * hq,
        (2 - 1) * hq + rep,
    ]
    assert qlen1_kernels.grouped_padding(range(1), hq, rep) == [0, rep]
    # Without rows the closing entry would be negative.
    with pytest.raises(ValueError, match="at least one row"):
        qlen1_kernels.grouped_padding([], hq, rep)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_to_device_keeps_its_pinned_buffer_until_the_copy_has_run():
    """The host buffer is dropped on return; its pinned block must not be reused early.

    The stream is kept busy so the copy runs well after ``_to_device`` returned,
    then pinned blocks of the same size are allocated with other contents. A
    block handed out again before the copy ran would overwrite what it uploads.
    """
    dev = torch.device("cuda")
    n = 4096
    busy = torch.randn(2048, 2048, device=dev)
    for trial in range(10):
        values = list(range(trial * n, (trial + 1) * n))
        for _ in range(20):
            busy = busy @ busy.T
            busy = busy / busy.abs().max()
        (view,) = decode_align._to_device([values], torch.int32, dev)
        del values
        reused = [
            torch.full((n,), -1 - j, dtype=torch.int32).pin_memory() for j in range(8)
        ]
        expected = torch.arange(trial * n, (trial + 1) * n, dtype=torch.int32)
        assert torch.equal(view.cpu(), expected), f"trial {trial}"
        del reused


def _prepare(runner, req_ids, ends, retired=()):
    """What ``ModelRunner.prepare_inputs`` does for one decode batch."""
    batch = types.SimpleNamespace(
        req_ids=list(req_ids),
        total_seqs_num=len(req_ids),
        num_scheduled_tokens=[1] * len(req_ids),
        context_lens=list(ends),
        is_dummy_run=False,
    )
    if retired:
        batch.atomrl_retired = tuple(retired)
    decode_align._publish_step(runner, batch)
    decode_align._plan_step()


def test_retired_ids_are_applied_by_the_step_that_receives_them_and_no_later():
    """A preempted request that runs again must keep the slot it gets back.

    The ids ride on the batch that re-schedules it. If they outlived that step
    (no forward ran to clear them), the next step would free the new slot.
    """
    decode_align.reset_state()
    runner = types.SimpleNamespace(config=types.SimpleNamespace(max_model_len=64))
    try:
        _prepare(runner, [5, 6], [4, 4])
        slot6 = decode_align._slot_of[6]
        _prepare(runner, [5, 6], [5, 5], retired=[5])
        assert decode_align._retired == set()
        decode_align._slot_len[5] = 5  # what the step's forward would have stored
        slot5 = decode_align._slot_of[5]
        _prepare(runner, [5, 6], [6, 6])  # a step that carries no retirement
        assert decode_align._slot_of[5] == slot5
        assert decode_align._slot_len[5] == 5
        assert decode_align._slot_of[6] == slot6
    finally:
        decode_align.reset_state()


def test_retired_request_frees_its_slot_for_the_next_request():
    decode_align.reset_state()
    runner = types.SimpleNamespace(config=types.SimpleNamespace(max_model_len=64))
    try:
        _prepare(runner, [1], [3])
        freed = decode_align._slot_of[1]
        _prepare(runner, [2], [3], retired=[1])
        assert 1 not in decode_align._slot_of
        assert decode_align._slot_of[2] == freed
    finally:
        decode_align.reset_state()


def test_scheduler_retired_ids_stay_within_the_cap(monkeypatch):
    monkeypatch.setattr(decode_align, "_sched_retired", {})
    monkeypatch.setattr(decode_align, "_RETIRE_MAX", 3)
    monkeypatch.setattr(decode_align, "_RETIRE_STAMPS", 5)
    for req in (1, 2, 3, 4, 5):
        decode_align._stamp_retired(req)
    assert list(decode_align._sched_retired) == [3, 4, 5]  # the oldest went first
    decode_align._stamp_retired(3)  # retired again: newest, with fresh stamps
    assert list(decode_align._sched_retired) == [4, 5, 3]
    assert decode_align._sched_retired[3] == 5


def test_split_plan_and_static_lists_refuse_a_row_without_keys():
    """The merge divides by the partials' weight sum: no key, no partial, NaN."""
    qlen1 = pytest.importorskip("atomrl.engine.alignment.qlen1_kernels")
    with pytest.raises(ValueError, match="at least one key"):
        qlen1.decode_split_plan(
            [0, 1], [0, 0], [0, qlen1.SPLIT_KEYS + 1], 8192, 4, "cpu"
        )
    with pytest.raises(RuntimeError, match="row 0 has no keys"):
        decode_align._static_lists([0], [0], [0], 2, 2, 100, 1024, 4)


def test_pool_attention_names_the_missing_pool_for_an_empty_plan(monkeypatch):
    monkeypatch.setattr(decode_align, "_plan", {"slots": [], "cap": 16})
    module = types.SimpleNamespace(
        _atomrl_pool=(torch.zeros(4, 1, 1), torch.zeros(4, 1, 1))
    )
    with pytest.raises(RuntimeError, match="before this step's K/V"):
        decode_align._pool_attention(module, None)


def test_after_import_finder_stays_on_meta_path_while_it_asks_pathfinder(
    tmp_path, monkeypatch, clean_finders
):
    """Another thread iterating ``sys.meta_path`` must never see the finder missing."""
    import importlib.machinery

    (tmp_path / "atomrl_hook_guard_mod.py").write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    name = "atomrl_hook_guard_mod"
    decode_align.after_import(name, lambda module: None)
    finder = sys.meta_path[0]
    during = []
    real = importlib.machinery.PathFinder.find_spec

    def spy(fullname, path=None, target=None):
        if fullname == name:
            during.append(finder in sys.meta_path)
        return real(fullname, path, target)

    monkeypatch.setattr(importlib.machinery.PathFinder, "find_spec", staticmethod(spy))
    try:
        importlib.import_module(name)
    finally:
        sys.modules.pop(name, None)
    assert during == [True]


def test_weight_generation_bump_drops_entries_and_forgets_owners():
    from atomrl.lumen.ops.gemm.weight_generation import WeightGeneration

    gen = WeightGeneration("_probe")
    owner = torch.nn.Linear(1, 1)
    owner.__dict__["_probe"] = (gen.value, "weights")
    gen.track(owner)
    gen.bump()
    assert gen.value == 1
    assert "_probe" not in owner.__dict__
    assert len(gen.owners) == 0


def test_weight_generation_tracking_waits_for_a_bump_in_progress():
    """A recompute on the autograd thread may track while the main thread bumps.

    The owner set is paused mid-iteration and another thread tracks a module.
    Without the lock the add lands inside the iteration and the set changes
    size under it; with it the add waits until the bump has finished.
    """
    import threading
    import weakref

    from atomrl.lumen.ops.gemm.weight_generation import WeightGeneration

    gen = WeightGeneration("_probe")
    first, second, late = (torch.nn.Linear(1, 1) for _ in range(3))
    gen.track(first)
    gen.track(second)
    tracked = threading.Event()

    def late_track():
        gen.track(late)
        tracked.set()

    class PausingOwners(weakref.WeakSet):
        def __iter__(self):
            items = super().__iter__()
            yield next(items)
            thread = threading.Thread(target=late_track)
            thread.start()
            thread.join(0.3)  # a locked bump keeps the thread waiting here
            yield from items

    gen.owners = PausingOwners(gen.owners)
    gen.bump()
    assert tracked.wait(5)
    assert list(gen.owners) == [late]
    assert gen.value == 1


def test_both_fp8_weight_caches_use_the_shared_generation_counter():
    from atomrl.lumen.ops.gemm.weight_generation import WeightGeneration

    fp8 = pytest.importorskip("atomrl.lumen.ops.gemm.fp8_dense")
    experts = pytest.importorskip("atomrl.moe.batch_invariant_fp8_experts")
    assert isinstance(fp8._WEIGHTS, WeightGeneration)
    assert isinstance(experts._WEIGHTS, WeightGeneration)
    assert fp8._WEIGHTS is not experts._WEIGHTS
    before = fp8._WEIGHTS.value
    fp8.bump_generation()
    assert fp8._WEIGHTS.value == before + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_add_rmsnorm_backward_sums_the_gradient_it_returns_for_both_inputs():
    """x and residual each get ``dx``; autograd adds both into the shared leaf."""
    torch.manual_seed(0)
    n, dim, eps = 8, 128, 1e-6
    dev, dt = "cuda", torch.bfloat16
    a = torch.randn(n, dim, device=dev, dtype=dt, requires_grad=True)
    weight = torch.rand(dim, device=dev, dtype=dt) + 0.5
    g_out = torch.randn(n, dim, device=dev, dtype=dt)
    g_res = torch.randn(n, dim, device=dev, dtype=dt)

    norm = qwen3_atom.AtomRMSNorm(weight, eps)
    out, res = norm(a * 1.0, a * 1.0)  # both inputs come from ``a``
    ((out * g_out).sum() + (res * g_res).sum()).backward()

    ref = a.detach().float().requires_grad_()
    s = ref + ref
    ref_out = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
    ((ref_out * g_out.float()).sum() + (s * g_res.float()).sum()).backward()
    torch.testing.assert_close(a.grad.float(), ref.grad, rtol=5e-2, atol=5e-2)


class _FakeRotary(torch.nn.Module):
    """The attributes ``_CachedRoPE`` reads from aiter's rotary, caches in float32."""

    def __init__(
        self,
        head_size=8,
        rotary_dim=8,
        max_position_embeddings=16,
        base=10000.0,
        is_neox_style=True,
        dtype=torch.float32,
    ):
        super().__init__()
        self.head_size = head_size
        self.rotary_dim = rotary_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.is_neox_style = is_neox_style
        shape = (max_position_embeddings, 1, 1, rotary_dim // 2)
        self.register_buffer("cos_cache", torch.rand(shape, dtype=dtype), False)
        self.register_buffer("sin_cache", torch.rand(shape, dtype=dtype), False)


def test_cached_rope_never_writes_to_the_shared_rotary_under_concurrent_dtypes():
    """``get_rope`` shares one rotary; casting for a q dtype must not touch it."""
    import threading

    shared = _FakeRotary()
    cos0, sin0 = shared.cos_cache.clone(), shared.sin_cache.clone()
    layers = [qwen3_atom._CachedRoPE(shared) for _ in range(4)]
    dtypes = [torch.bfloat16, torch.float16, torch.float32]
    qs = {dt: torch.zeros(2, 8, dtype=dt) for dt in dtypes}
    results = []

    def work(layer, dt):
        for _ in range(50):
            results.append((dt, layer.on(qs[dt])))

    threads = [
        threading.Thread(target=work, args=(layer, dt))
        for layer in layers
        for dt in dtypes
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == len(threads) * 50  # no thread died
    assert shared.cos_cache.dtype == torch.float32
    assert torch.equal(shared.cos_cache, cos0) and torch.equal(shared.sin_cache, sin0)
    by_dtype = {}
    for dt, rotary in results:
        assert rotary.cos_cache.dtype == dt and rotary.sin_cache.dtype == dt
        by_dtype.setdefault(dt, set()).add(id(rotary))
    # One private copy per dtype shared by all layers; float32 is the shared object.
    assert all(len(ids) == 1 for ids in by_dtype.values())
    assert by_dtype[torch.float32] == {id(shared)}
    assert torch.equal(
        layers[0].on(qs[torch.bfloat16]).cos_cache, cos0.to(torch.bfloat16)
    )


def test_chunk_meta_is_built_once_per_cu_seqlens_tensor(monkeypatch):
    """All layers of a forward share one ``cu_seqlens`` and hit; a new tensor rebuilds."""
    packing = pytest.importorskip("atomrl.engine.training.packing")
    qlen1 = pytest.importorskip("atomrl.engine.alignment.qlen1_kernels")
    calls = []

    def fake_meta(bounds, _bounds, total, device):
        calls.append((tuple(bounds), total))
        return object()

    monkeypatch.setattr(qlen1, "causal_chunk_meta", fake_meta)
    monkeypatch.setattr(packing, "_chunk_meta_cache", None)

    cu = torch.tensor([0, 3, 7], dtype=torch.int32)
    metas = [packing._chunk_meta(cu, 7) for _ in range(28)]  # 28 layers
    assert len(calls) == 1
    assert all(m is metas[0] for m in metas)

    same_values = cu.clone()  # the next forward's tensor
    packing._chunk_meta(same_values, 7)
    assert len(calls) == 2
    assert packing._chunk_meta(same_values, 7) is packing._chunk_meta(same_values, 7)
    assert len(calls) == 2

    packing._chunk_meta(cu, 7)  # the cache key is ``cu`` again
    assert len(calls) == 3
    cu[1] += 1  # same object, written in place
    packing._chunk_meta(cu, 7)
    assert len(calls) == 4
    assert calls[-1][0] == tuple(cu.tolist())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("how", ["same_leaf", "views"])
def test_add_rmsnorm_backward_aliased_grad_accumulation(how):
    """x and residual get separate ``dx`` copies; a third consumer of the leaf still sums."""
    torch.manual_seed(1)
    n, dim, eps = 8, 128, 1e-6
    dev, dt = "cuda", torch.bfloat16
    a = torch.randn(n, dim, device=dev, dtype=dt, requires_grad=True)
    weight = torch.rand(dim, device=dev, dtype=dt) + 0.5
    g_out = torch.randn(n, dim, device=dev, dtype=dt)
    g_res = torch.randn(n, dim, device=dev, dtype=dt)
    g_extra = torch.randn(n, dim, device=dev, dtype=dt)

    norm = qwen3_atom.AtomRMSNorm(weight, eps)
    x, residual = (a, a) if how == "same_leaf" else (a.view_as(a), a.view_as(a))
    out, res = norm(x, residual)
    loss = (out * g_out).sum() + (res * g_res).sum() + (a * g_extra).sum()
    loss.backward()

    ref = a.detach().float().requires_grad_()
    s = ref + ref
    ref_out = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
    ref_loss = (ref_out * g_out.float()).sum() + (s * g_res.float()).sum()
    (ref_loss + (ref * g_extra.float()).sum()).backward()
    torch.testing.assert_close(a.grad.float(), ref.grad, rtol=5e-2, atol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_add_rmsnorm_backward_returns_two_dx_tensors():
    """The two ``dx`` gradients are equal and do not share storage."""
    torch.manual_seed(2)
    n, dim, eps = 4, 64, 1e-6
    dev, dt = "cuda", torch.bfloat16
    x = torch.randn(n, dim, device=dev, dtype=dt, requires_grad=True)
    residual = torch.randn(n, dim, device=dev, dtype=dt, requires_grad=True)
    weight = torch.rand(dim, device=dev, dtype=dt) + 0.5

    class _Capture(qwen3_atom._AddRMSNormFn):
        grads = None

        @staticmethod
        def backward(ctx, grad_out, grad_residual):
            grads = qwen3_atom._AddRMSNormFn.backward(ctx, grad_out, grad_residual)
            _Capture.grads = grads
            return grads

    out, res = _Capture.apply(x, residual, weight, eps)
    (out.sum() + res.sum()).backward()
    dx, dres = _Capture.grads[0], _Capture.grads[1]
    assert dx is not dres
    assert dx.data_ptr() != dres.data_ptr()
    assert torch.equal(dx, dres)


def test_pool_grow_starts_from_zeros_not_allocator_leftovers(monkeypatch):
    """Rows no step wrote read as zeros; ``torch.empty`` would fill them with NaN here."""
    monkeypatch.setattr(decode_align, "_num_slots", 1)
    monkeypatch.setattr(decode_align, "_pool_cap", lambda: 16)
    fill = torch.utils.deterministic.fill_uninitialized_memory
    torch.utils.deterministic.fill_uninitialized_memory = True
    torch.use_deterministic_algorithms(True)
    try:
        like = torch.ones(4, 2, 8)
        k, v = decode_align._pool_grow(types.SimpleNamespace(), like)
        grown = types.SimpleNamespace()
        decode_align._pool_grow(grown, like)
        monkeypatch.setattr(decode_align, "_num_slots", 9)
        k2, v2 = decode_align._pool_grow(grown, like)
    finally:
        torch.use_deterministic_algorithms(False)
        torch.utils.deterministic.fill_uninitialized_memory = fill
    for pool in (k, v, k2, v2):
        assert torch.count_nonzero(pool) == 0
    assert k2.shape[0] == 16 * 16


@pytest.mark.parametrize("new,end", [(-1, 4), (3, 2)])
def test_step_spans_rejects_new_rows_that_are_not_a_tail_of_the_context(new, end):
    with pytest.raises(ValueError, match="tail of the context"):
        decode_align._step_spans([new], [end])
    assert decode_align._step_spans([2, 1], [5, 3]) == [(0, 2, 3, 5), (2, 3, 2, 3)]


def test_rowinv_config_refuses_a_block_k_that_halves_below_the_dot_minimum(
    tmp_path, monkeypatch
):
    aligned_bf16 = pytest.importorskip("atomrl.lumen.ops.aligned_bf16")
    table = tmp_path / "tiles.csv"
    table.write_text(
        "n,k,max_m,block_m,block_n,block_k,num_warps,num_stages\n"
        "0,0,inf,16,16,32,4,2\n"
        "64,192,inf,16,16,48,4,2\n"
    )
    monkeypatch.setenv("ATOMRL_ROWINV_TABLE", str(table))
    assert aligned_bf16._config(8, 64, 192)[2] == 48
    assert aligned_bf16._config(8, 7, 4096)[2] == 32
    # K=100 halves 48 -> 24 -> 12 -> 6 -> 3 -> 1 on the (64, 192) row's tile.
    with pytest.raises(ValueError, match="no BLOCK_K >= 16"):
        aligned_bf16._config(8, 64, 100)
    monkeypatch.delenv("ATOMRL_ROWINV_TABLE")
    shipped = aligned_bf16._load_table(str(aligned_bf16._TABLE_PATH))
    for n, k in shipped:
        if k and k % 32 == 0:
            assert aligned_bf16._config(1, n, k)[2] >= 16


def test_rope_backward_takes_the_cache_with_or_without_singleton_dims():
    q_dim, half, n = 8, 4, 5
    cos4 = torch.rand(16, 1, 1, half)
    sin4 = torch.rand(16, 1, 1, half)
    positions = torch.tensor([3, 0, 7, 7, 15])
    grad_q = torch.randn(n, 2, q_dim)
    grad_k = torch.randn(n, 1, q_dim)

    def run(cos, sin):
        ctx = types.SimpleNamespace(
            rotary=types.SimpleNamespace(cos_cache=cos, sin_cache=sin),
            saved_tensors=(positions,),
        )
        return qwen3_atom._RoPEFn.backward(ctx, grad_q, grad_k)[:2]

    ref = run(cos4, sin4)
    for cos, sin in (
        (cos4.view(16, 1, half), sin4.view(16, 1, half)),
        (cos4.view(16, half), sin4.view(16, half)),
    ):
        for got, want in zip(run(cos, sin), ref):
            assert torch.equal(got, want)


def test_alignment_signature_reports_the_constants_both_sides_must_share(monkeypatch):
    from atomrl.engine.alignment import qlen1_kernels
    from atomrl.lumen.ops import aligned_bf16

    monkeypatch.setenv("ATOMRL_ALIGN_GEMM", "rowinv")
    monkeypatch.delenv("ATOMRL_ALIGN_QK_NORM", raising=False)
    aligned_bf16.reset_env_cache()
    try:
        signature = qlen1_kernels.alignment_signature()
    finally:
        monkeypatch.undo()
        aligned_bf16.reset_env_cache()
    assert f"SPLIT_KEYS={qlen1_kernels.SPLIT_KEYS}" in signature
    assert f"CAUSAL_CHUNK={qlen1_kernels.CAUSAL_CHUNK}" in signature
    assert "ALIGN_GEMM=rowinv" in signature
    assert "ALIGN_QK_NORM=0" in signature


def test_consistency_env_is_read_once_until_reset(monkeypatch):
    from atomrl.engine.training import packing

    monkeypatch.setenv("ATOMRL_CONSISTENT", "1")
    monkeypatch.setenv("ATOMRL_TRAIN_VOCAB_MASK", "151669")
    packing.reset_env_cache()
    try:
        assert packing._consistency_env() == (True, 151669)
        monkeypatch.setenv("ATOMRL_CONSISTENT", "0")
        assert packing._consistency_env() == (True, 151669)  # not re-read
        packing.reset_env_cache()
        assert packing._consistency_env() == (False, 151669)
    finally:
        monkeypatch.undo()
        packing.reset_env_cache()
