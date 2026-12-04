# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MegaMoE on both MiniMax-M3 step kinds under pure TP, on the CPU, AITER
stubbed (`tests/aiter_stub.py`): SP prefill steps run the MoE layers on
SP-prefill MegaMoE (the kernel's ag_rs mode, this rank's rows in and reduced
rows out), TP steps on TP MegaMoE (ar); on an SP step that is also a TBO step
``ATOM_M3_SP_MEGA_MOE_TBO`` picks MegaMoE (exclusive) or SP prefill's own MoE
path, and every MegaMoE launch under TBO runs alone (`tbo_exclusive`)."""

from types import SimpleNamespace as NS

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def load():
    with atom_under_stubs() as load:
        yield load


@pytest.fixture(scope="module")
def sp(load):
    return load("atom.models.minimax_m3.sp_prefill")


@pytest.fixture(scope="module")
def mega(load):
    return load("atom.model_ops.fused_moe.sp_mega_moe")


@pytest.fixture(scope="module")
def ubatching(load):
    return load("atom.utils.tbo.ubatching")


@pytest.fixture
def in_tbo(ubatching, monkeypatch):
    """Run as a TBO micro-batch on fake streams that log their ordering."""
    log = []

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            log.append(f"{self.name} waits {other.name}")

    compute, comm = Stream("compute"), Stream("comm")
    ctx = NS(compute_stream=compute, comm_stream=comm)

    def enter(active=True):
        monkeypatch.setattr(ubatching, "tbo_active", lambda: active)
        monkeypatch.setattr(ubatching, "_get_current_tbo_context", lambda: ctx)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: compute)
        return log

    return enter


def test_tbo_exclusive_runs_alone_between_both_streams(ubatching, in_tbo):
    log = in_tbo()
    assert ubatching.tbo_exclusive(lambda x: log.append("launch") or x, 7) == 7
    assert log == ["compute waits comm", "launch", "comm waits compute"]


def test_tbo_exclusive_outside_tbo_just_runs(ubatching, in_tbo):
    log = in_tbo(active=False)
    assert ubatching.tbo_exclusive(lambda: log.append("launch") or 3) == 3
    assert log == ["launch"]


class _Runtime:
    def __init__(self, max_local_tokens=64):
        self.cfg = NS(rank=0, world_size=4)
        self.max_local_tokens = max_local_tokens
        self.weights = self.launch = None

    def set_weights(self, **weights):
        self.weights = weights

    def forward(self, x, weights, ids, out=None):
        self.launch = (x, weights.clone(), ids.clone())
        out.copy_(2 * x)
        return out


def _experts(top_k=2, num_experts=8, hidden=16):
    return NS(
        top_k=top_k,
        local_num_experts=num_experts,
        hidden_size=hidden,
        w13_weight=torch.zeros(1),
        w13_weight_scale=torch.zeros(1),
        w2_weight=torch.zeros(1),
        w2_weight_scale=torch.zeros(1),
    )


def test_sp_prefill_backend_routes_pad_rows_to_the_shared_expert_only(
    mega, in_tbo, monkeypatch
):
    """This rank's rows in, the launch's rows out; the routing scratch keeps the
    shared expert (the last one, weight 1) in its last column, and the step's
    pad rows reach no routed expert. Under TBO the launch runs alone."""
    log = in_tbo()

    def routes(layer, logits, weights, ids, valid):
        assert valid is None  # a shard of the step: every row runs
        ids[: logits.shape[0], : layer.top_k] = 3
        weights[: logits.shape[0], : layer.top_k] = 0.5

    monkeypatch.setattr(mega, "_topk_routes", routes)
    runtime, experts = _Runtime(), _experts()
    backend = mega.SPPrefillMegaMoE(runtime, experts, 3, group=None)
    assert backend.max_rows == 64
    x = torch.randn(8, 16)
    shared = {"w1_shared": torch.ones(1)}
    out = backend.forward(experts, x, torch.zeros(8, 8), shared, real_rows=5)
    torch.testing.assert_close(out, 2 * x)
    _, weights, ids = runtime.launch
    assert ids[:5, :2].eq(3).all() and ids[5:, :2].eq(-1).all()
    assert weights[5:, :2].eq(0).all()
    assert ids[:, 2].eq(8).all() and weights[:, 2].eq(1).all()
    assert runtime.weights["w1_shared"] is shared["w1_shared"]
    assert log == ["compute waits comm", "comm waits compute"]
    with pytest.raises(ValueError, match="local rows"):
        backend.forward(experts, torch.zeros(65, 16), torch.zeros(65, 8), shared, 65)


def test_sp_prefill_backend_holds_whole_aligned_rows(mega):
    backend = mega.SPPrefillMegaMoE(_Runtime(100), _experts(), 3, group=None)
    assert backend.max_rows == 96


@pytest.mark.parametrize("failed", [None, "tp", "sp"])
def test_tp_close_skips_both_collective_closes_after_a_timeout(mega, failed):
    """close() is collective: after a timeout in either runtime neither runs
    (peers may not have seen it); otherwise both do."""
    closed = []
    tp = object.__new__(mega.TPMegaMoE)
    sp = object.__new__(mega.SPPrefillMegaMoE)
    tp.coverage, tp.sp = {}, sp
    tp.runtime = NS(cfg=NS(rank=1), close=lambda: closed.append("tp"))
    sp.runtime = NS(close=lambda: closed.append("sp"))
    tp.failed, sp.failed = failed == "tp", failed == "sp"
    tp.close()
    assert closed == ([] if failed else ["sp", "tp"])


@pytest.mark.parametrize("value", ["native", "exclusive", "bogus"])
@pytest.mark.parametrize("tbo", [False, True])
def test_mega_step_by_tbo_and_knob(sp, load, in_tbo, monkeypatch, value, tbo):
    """Outside TBO an SP step always runs MegaMoE; on a TBO step only with
    ATOM_M3_SP_MEGA_MOE_TBO=exclusive."""
    in_tbo(active=tbo)
    envs = load("atom.utils.envs")
    monkeypatch.setenv("ATOM_M3_SP_MEGA_MOE_TBO", value)
    assert envs.ATOM_M3_SP_MEGA_MOE_TBO == value
    assert sp._mega_step(NS(mega=None)) is False
    if value == "bogus" and tbo:
        with pytest.raises(ValueError, match="ATOM_M3_SP_MEGA_MOE_TBO"):
            sp._mega_step(NS(mega=object()))
        return
    assert sp._mega_step(NS(mega=object())) is (not tbo or value == "exclusive")


def _shard(t=10, rows=4, rank=2):
    return NS(
        num_tokens=t,
        rows=rows,
        world=4,
        rank=rank,
        padded=rows * 4,
        local_tokens=min(rows, max(0, t - rank * rows)),
        pad=lambda x: torch.cat([x, x.new_zeros(16 - x.shape[0], *x.shape[1:])]),
    )


def test_seq_shard_counts_its_real_rows(sp):
    for rank, real in [(0, 4), (2, 2), (3, 0)]:
        assert sp.SeqShard(10, 4, 4, rank).local_tokens == real


def test_ffn_runs_mega_on_local_rows_and_a_tp_mega_block_partially(sp):
    calls = []

    class Block:
        tp_mega = True

        def sp_mega_forward(self, x, real):
            calls.append(("mega", x.shape[0], real))
            return x

        def _forward(self, x):
            calls.append(("partial", x.shape[0]))
            return x

        def __call__(self, x):
            raise AssertionError("a TP MegaMoE block's forward is all-reduced")

    layer = NS(is_moe_layer=True, block_sparse_moe=Block())
    s = _shard()
    sp._ffn(s, layer, sp.FfnInput(local=torch.zeros(4, 2)))
    out = sp._ffn(s, layer, sp.FfnInput(rows=torch.ones(16, 2)))
    assert calls == [("mega", 4, 2), ("partial", 10)]
    assert out.shape == (16, 2) and out[10:].eq(0).all()


@pytest.mark.parametrize("reduced", [False, True])
def test_ffn_out_phase_skips_the_reduce_scatter_of_reduced_rows(
    sp, monkeypatch, reduced
):
    done = []
    coll = NS(
        reduce_scatter=lambda out, x: done.append("reduce_scatter") or out.copy_(x[:4]),
        all_gather=lambda outs, ins: done.append("all_gather"),
    )
    monkeypatch.setattr(sp, "_run_phase", lambda fn: fn(coll))
    seen = []
    model = NS(norm=NS(forward_cuda=lambda h, r: seen.append(h.clone()) or (h, r + h)))
    partial = torch.full((4 if reduced else 16, 8), 3.0, dtype=torch.bfloat16)
    residual = torch.zeros(4, 8, dtype=torch.bfloat16)
    _, _, r, _ = sp._ffn_out_phase(
        _shard(), model, partial, residual, None, False, reduced=reduced
    )
    assert done == (["all_gather"] if reduced else ["reduce_scatter", "all_gather"])
    assert seen[0].eq(3).all() and r.eq(3).all()


def test_post_attention_phase_keeps_megas_input_local(sp, monkeypatch):
    done = []
    coll = NS(all_gather=lambda outs, ins: done.append("all_gather"))
    monkeypatch.setattr(sp, "_run_phase", lambda fn: fn(coll))
    monkeypatch.setattr(sp, "_o_proj_all_to_all", lambda attn, a, s, c: a + 1)
    layer = NS(
        self_attn=None,
        post_attention_layernorm=NS(forward_cuda=lambda h, r: (2 * h, r + h)),
    )
    inp, r = sp._post_attention_phase(
        _shard(), layer, True, torch.ones(4, 8), torch.zeros(4, 8), mega=True
    )
    assert done == []
    assert inp.local.eq(4).all() and inp.rows is None and inp.fp4 is None
    assert r.eq(2).all()


class _TPRuntime(_Runtime):
    def __init__(self):
        super().__init__(max_local_tokens=16)
        self.bigm_m = 0


@pytest.mark.parametrize("rows", [8, 6])  # a multiple of tp, and padded rows
def test_tp_launch_runs_alone_under_tbo(mega, in_tbo, monkeypatch, rows):
    """Every TP MegaMoE launch of a TBO step goes through `tbo_exclusive`, the
    even-rows launch and the padded one alike: the persistent kernel must not
    share the GPU with the other micro-batch's collectives."""
    log = in_tbo()
    from atom.utils import forward_context

    monkeypatch.setattr(forward_context, "pass_scheduled_tokens_gpu", lambda r: None)
    monkeypatch.setattr(mega, "_topk_routes", lambda *a: None)
    runtime, experts = _TPRuntime(), _experts()
    launches = []
    runtime.forward = lambda x, w, i, out=None: (
        launches.append(log[-1]) or (out.copy_(2 * x) if out is not None else 2 * x)
    )
    backend = mega.TPMegaMoE(runtime, experts, 3, group=None)
    x = torch.randn(rows, 16, dtype=torch.bfloat16)
    out = backend.forward(experts, x, torch.zeros(rows, 8), {})
    torch.testing.assert_close(out, 2 * x)
    # The launch ran after the compute stream waited for comm, and comm then
    # waited for it.
    assert launches == ["compute waits comm"]
    assert log == ["compute waits comm", "comm waits compute"]


def test_sp_forward_runs_every_moe_layer_on_sp_prefill_mega(sp, monkeypatch):
    """`sp_prefill.forward` on a model whose MoE blocks are TP MegaMoE: `_set_up`
    takes the SP-prefill backend from a block's `tp_mega_backend.sp`; the step
    counts its launches (`before_step(sp.rows)`), every MoE layer runs
    `sp_mega_forward` on this rank's rows, and its output skips the
    reduce-scatter (`reduced=True`)."""
    calls = []
    sp_backend = NS(
        max_rows=64, before_step=lambda rows: calls.append(("before_step", rows))
    )

    class Block:
        tp_mega = True
        tp_mega_backend = NS(sp=sp_backend)

        def __init__(self, lid):
            self.lid = lid

        def sp_mega_forward(self, x, real):
            calls.append(("sp_mega_forward", self.lid))
            return x

        def __call__(self, x):
            raise AssertionError("an SP step's MoE takes SP-prefill MegaMoE")

    def layer(lid, moe):
        attn = NS(
            qkv_proj=lambda codes, x_scale: codes,
            attend=lambda positions, qkv: qkv,
        )
        out = torch.nn.Module()
        out.self_attn, out.is_moe_layer = attn, moe
        if moe:
            out.block_sparse_moe = Block(lid)
        else:
            out.mlp = lambda codes, x_scale: codes
        return out

    layers = [layer(0, False), layer(1, True), layer(2, True)]
    model = NS(
        layers=layers,
        start_layer=0,
        end_layer=3,
        aux_hidden_state_layers=(),
        sp_state=sp.SpState(True),
    )
    monkeypatch.setattr(sp, "_flydsl_moe_ok", lambda moe: False)
    monkeypatch.setattr(sp, "_tp", lambda: NS(world_size=4, rank_in_group=0))
    sp._set_up(model, model.sp_state)
    assert model.sp_state.mega is sp_backend
    assert model.sp_state.max_tokens == 64 * 4  # its local rows, every rank
    monkeypatch.setattr(sp, "_mega_step", lambda state: state.mega is not None)

    s = _shard()
    h = torch.zeros(10, 8)
    monkeypatch.setattr(
        sp,
        "_input_phase",
        lambda shard, layer, x: (x, torch.zeros(10, 1), torch.zeros(4, 8)),
    )

    def post_attention(shard, layer, chain, attn_out, residual, mega):
        local = torch.zeros(4, 8)
        rows = None if mega else torch.zeros(16, 8)
        codes = None if mega else torch.zeros(16, 8)
        return (
            sp.FfnInput(
                local=local if mega else None,
                rows=rows,
                codes=codes,
                scales=None if mega else torch.zeros(16, 1),
            ),
            residual,
        )

    monkeypatch.setattr(sp, "_post_attention_phase", post_attention)

    def ffn_out(shard, model, partial, residual, nxt, want_full, reduced=False):
        calls.append(("ffn_out", reduced))
        return h, torch.zeros(10, 1), residual, None

    monkeypatch.setattr(sp, "_ffn_out_phase", ffn_out)
    sp.forward(model, None, h, s)
    assert calls == [
        ("before_step", s.rows),
        ("ffn_out", False),  # the dense layer: TP partial, reduce-scattered
        ("sp_mega_forward", 1),
        ("ffn_out", True),
        ("sp_mega_forward", 2),
        ("ffn_out", True),
    ]
