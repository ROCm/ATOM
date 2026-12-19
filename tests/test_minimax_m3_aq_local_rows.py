# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 AQ launch hook: which decode steps take the extension's ``flydsl_aq1``
and with which arguments (CPU).

``SparseMHAPagedAttentionImpl._fused_qkv_chain`` asks ``_aq1_decode`` (and, on a
TP-local step of the indexer-CP gate, ``_aq_local``) whether the step's QKV chain, its
index scores and, locally, the top-k run as one launch of the extension's AQ module.
The extension is a stand-in here (CI has no plugin package): its support checks are
the ones the extension states (``aq1_supported``: one request;
``aq_local_rows_supported``: up to LOCAL_MAX_REQS requests of ``max_query_len`` rows,
8 rows each when more than one, at most 16 rows), its ``flydsl_aq1`` records what it
was given.

- A 1-request local step and a 1-request CP step pass exactly the arguments they
  passed before the 2-request hook (pinned below).
- A 2-request local step is taken where the extension has ``aq_local_rows_supported``:
  ``max_query_len`` is a request's rows (8), the outputs are sized by the step's rows.
- Two requests of 1 or 4 rows each decline (the extension takes several only at 8).
- An extension without it keeps the one-request check: the 2-request step declines.
- A CP step keeps the one-request check even where the extension has it: a 2-request
  CP step declines.
- A decode-metadata width other than the step's rows a request declines.
A declined step runs production's chain (recorded by the chain stand-in)."""

import sys
import types

import pytest
import torch
from aiter_stub import atom_under_stubs

# AITER, Triton and FlyDSL are stand-ins: nothing is launched here
with atom_under_stubs() as _load:
    am = _load("atom.model_ops.attention_mha")
    mm = _load("atom.models.minimax_m3.model")

H, HD = 6144, 128
NQ, NKV, NIQ = 16, 1, 4  # a TP4 rank under the indexer CP
QL = 8  # DSpark K = 7: 8 rows a request
MAX_SEQ = 1 << 20  # decode graphs are captured at max_model_len
GATE = 262144  # dcp_config.indexer_cp_local_min_ctx
RANK = 1


class _Ext:
    """Stand-in for the extension's AQ module (``minimax_m3.gfx1250.aq``)."""

    def __init__(self, rows_check=True):
        self.launched = []
        self.asked_local = []
        if rows_check:
            self.LOCAL_MAX_REQS = 2
            self.aq_local_rows_supported = self._rows

    def aq1_supported(self, m, niq, batch, max_query_len, heads_score):
        if batch != 1 or m != max_query_len or heads_score != niq:
            return "one request of max_query_len rows"
        if niq * max_query_len > 32 or m > 16:
            return "rows"
        return None

    def _rows(self, m, niq, batch, max_query_len):
        if not 1 <= batch <= self.LOCAL_MAX_REQS or m != batch * max_query_len:
            return "requests"
        if batch > 1 and max_query_len != QL:  # several requests: 8 rows each only
            return "rows a request"
        if m > 16 or niq * max_query_len > 32:
            return "rows"
        return None

    def aq_local_supported(self, niq, rank, topk, max_query_len, pages, ctx_cap):
        self.asked_local.append((niq, rank, topk, max_query_len, pages, ctx_cap))
        if not 0 <= rank < niq or topk != 16 or pages != 1 or max_query_len > 16:
            return "shape"
        if not ctx_cap or -(-ctx_cap // 128) > 2048:
            return "contexts"
        return None

    def flydsl_aq1(self, *args, **kwargs):
        self.launched.append((args, kwargs))


class _Chain:
    """Stand-in for aiter's chain module: records production's launches."""

    def __init__(self):
        self.launched = []

    def mxfp8_qkv_chain_supported(self, *args, **kwargs):
        return True

    def mxfp8_qkv_norm_rope_nvfp4_insert(self, *args, **kwargs):
        self.launched.append(tuple(args[18].shape))


@pytest.fixture
def hook(monkeypatch):
    """Install the stand-ins; returns (extension, chain) for one test."""

    def install(rows_check=True):
        ext, chain = _Ext(rows_check), _Chain()
        monkeypatch.setitem(sys.modules, am.__name__, am)
        monkeypatch.setitem(sys.modules, mm.__name__, mm)
        monkeypatch.setitem(
            sys.modules, "aiter.ops.flydsl.mxfp8_qkv_rope_nvfp4_gfx1250", chain
        )
        monkeypatch.setattr(
            mm, "_minimax_m3_cos_sin_cache", lambda rotary, q: "cos_sin"
        )
        monkeypatch.setattr(am.ext_kernels, "load", lambda name: ext)
        monkeypatch.setattr(am, "get_forward_context", lambda: None)
        monkeypatch.setattr(
            am,
            "get_current_atom_config",
            lambda: types.SimpleNamespace(
                dcp_config=types.SimpleNamespace(indexer_cp_local_min_ctx=GATE)
            ),
        )
        for name in ("ATOM_M3_AQ", "ATOM_M3_AQ_LOCAL", "ATOM_M3_CP_SCORE_FLYDSL"):
            monkeypatch.setattr(am.envs, name, True, raising=False)
        return ext, chain

    return install


def _impl(batch, local, width=QL):
    """A TP4 rank's sparse attention layer and its step's decode metadata."""
    cls = am.SparseMHAPagedAttentionImpl
    n = (NQ + 2 * NKV + NIQ + 1) * HD
    linear = types.SimpleNamespace(
        weight=torch.zeros(n, 4, dtype=torch.float8_e4m3fn),
        weight_scale="w_scale",
        native_a8_group_rows=1,
    )
    linear.weight.is_shuffled = True
    decode_md = types.SimpleNamespace(
        seq_lens=torch.full((batch,), 90000, dtype=torch.int32),
        block_table=torch.zeros(batch, MAX_SEQ // 128, dtype=torch.int32),
        max_query_len=width,
        index_block_table=None,
    )
    sm = types.SimpleNamespace(
        decode=decode_md, prefill=None, index_local=local, max_seq_len=MAX_SEQ
    )
    impl = types.SimpleNamespace(
        fused_qkv_linear=(linear,),
        kv_nvfp4=True,
        index_scale="index_scale",
        index_cache=torch.zeros(2, 128, HD // 2, dtype=torch.uint8),
        skip_index_topk=False,
        num_heads=NQ,
        head_dim=HD,
        num_kv_heads=NKV,
        num_idx_heads=NIQ,
        index_q_size=NIQ * HD,
        index_head_dim=HD,
        rotary_emb=types.SimpleNamespace(rotary_dim=64),
        q_norm=types.SimpleNamespace(weight="q_norm", variance_epsilon=1e-6),
        k_norm=types.SimpleNamespace(weight="k_norm"),
        index_q_norm=types.SimpleNamespace(weight="iq_norm"),
        index_k_norm=types.SimpleNamespace(weight="ik_norm"),
        indexer_cp_group=object(),
        indexer_cp_rank=RANK,
        indexer_cp_world=NIQ,
        topk=16,
        init_blocks=0,
        local_blocks=1,
        scale=HD**-0.5,
        _sparse_metadata=lambda fwd_ctx: sm,
        _nvfp4_emit_kwargs=lambda: {
            "emit_sparse_block_table": True,
            "pages_per_block": 1,
            "block_page_stride": 1,
        },
        _aq_exchange=lambda n, max_seq_len, device: None,  # CP: AQ1's scores
    )
    for name in ("_aq1_decode", "_aq_local"):
        fn = getattr(cls, name)
        setattr(impl, name, lambda *a, _fn=fn: _fn(impl, *a))
    return impl, decode_md


# q, position, the K / V caches and scales, the K/V and index-key slots
REST = ("q", "position", "k_cache", "v_cache", "k_scale", "v_scale", "slots", "islots")


def _step(impl, rows):
    x = torch.zeros(rows, H, dtype=torch.float8_e4m3fn)
    xs = torch.zeros(rows, H // 32, dtype=torch.uint8)
    out = am.SparseMHAPagedAttentionImpl._fused_qkv_chain(impl, x, xs, *REST)
    assert out is not None
    return x, out


def _shape(t):
    return (tuple(t.shape), t.dtype)


def _pinned_positional(impl, x, out, args):
    """The 21 positional arguments, as the 1-request launch has always passed them."""
    q_out, index_q = out
    assert len(args) == 21
    assert args[0] is x and args[1].dtype == torch.float8_e8m0fnu
    lin = impl.fused_qkv_linear[0]
    assert args[2] is lin.weight and args[3] == "w_scale"
    assert args[4:8] == ("q_norm", "k_norm", "iq_norm", "ik_norm")
    assert args[8:12] == ("cos_sin", "position", "slots", "islots")
    assert args[12:16] == ("k_cache", "v_cache", "k_scale", "v_scale")
    assert args[16] is impl.index_cache and args[17] == "index_scale"
    assert args[18] is q_out and args[19] is index_q and args[20] == 1e-6


def test_one_request_local_step_is_pinned(hook):
    ext, chain = hook()
    impl, md = _impl(batch=1, local=True)
    x, out = _step(impl, QL)
    assert chain.launched == [] and len(ext.launched) == 1
    args, kw = ext.launched[0]
    _pinned_positional(impl, x, out, args)
    exchange = kw.pop("exchange")
    assert kw == {
        "num_index_heads": NIQ,
        "block_table": md.block_table,
        "seq_lens": md.seq_lens,
        "max_seq_len": MAX_SEQ,
        "rank": RANK,
        "world": NIQ,
        "max_query_len": QL,  # num_tokens of the one request
        "sm_scale": HD**-0.5,
        "scores": None,
        "local": True,
    }
    assert {k: v for k, v in exchange.items() if not torch.is_tensor(v)} == {
        "topk": 16,
        "init_blocks": 0,
        "local_keep": 1,
        "pages_per_block": 1,
        "ctx_cap": GATE,
    }
    assert _shape(exchange["indices"]) == ((1, QL, 16), torch.int32)
    assert _shape(exchange["sparse_bt"]) == ((QL, 16), torch.int32)
    assert _shape(exchange["sparse_ctx"]) == ((QL,), torch.int32)
    assert ext.asked_local == [(NIQ, RANK, 16, QL, 1, GATE)]


def test_one_request_cp_step_is_pinned(hook):
    ext, chain = hook()
    impl, md = _impl(batch=1, local=False)
    x, out = _step(impl, QL)
    assert chain.launched == [] and len(ext.launched) == 1
    args, kw = ext.launched[0]
    _pinned_positional(impl, x, out, args)
    scores = kw.pop("scores")
    assert kw == {
        "num_index_heads": NIQ,
        "block_table": md.block_table,
        "seq_lens": md.seq_lens,
        "max_seq_len": MAX_SEQ,
        "rank": RANK,
        "world": NIQ,
        "max_query_len": QL,
        "sm_scale": HD**-0.5,
        "exchange": None,
    }  # no `local` keyword on a CP step
    assert _shape(scores) == ((NIQ, QL, MAX_SEQ // 128 // NIQ), torch.float32)
    assert ext.asked_local == []


def test_two_request_local_step_is_taken(hook):
    ext, chain = hook()
    impl, md = _impl(batch=2, local=True)
    _step(impl, 2 * QL)
    assert chain.launched == [] and len(ext.launched) == 1
    _, kw = ext.launched[0]
    assert kw["max_query_len"] == QL and kw["local"] is True
    assert kw["seq_lens"] is md.seq_lens and kw["block_table"] is md.block_table
    ex = kw["exchange"]
    assert _shape(ex["indices"]) == ((1, 2 * QL, 16), torch.int32)
    assert _shape(ex["sparse_bt"]) == ((2 * QL, 16), torch.int32)
    assert _shape(ex["sparse_ctx"]) == ((2 * QL,), torch.int32)
    assert ext.asked_local == [(NIQ, RANK, 16, QL, 1, GATE)]


def test_extension_without_rows_check_keeps_one_request(hook):
    ext, chain = hook(rows_check=False)
    impl, _ = _impl(batch=2, local=True)
    _step(impl, 2 * QL)
    assert ext.launched == [] and chain.launched == [(2 * QL, NQ * HD)]
    # and still takes the one-request local step
    impl, _ = _impl(batch=1, local=True)
    _step(impl, QL)
    assert len(ext.launched) == 1 and ext.launched[0][1]["local"] is True


@pytest.mark.parametrize("width", [1, 4])
def test_two_requests_off_eight_rows_decline(hook, width):
    ext, chain = hook()
    impl, _ = _impl(batch=2, local=True, width=width)
    _step(impl, 2 * width)
    assert ext.launched == [] and chain.launched == [(2 * width, NQ * HD)]


def test_two_request_cp_step_keeps_one_request_check(hook):
    ext, chain = hook()
    impl, _ = _impl(batch=2, local=False)
    _step(impl, 2 * QL)
    assert ext.launched == [] and chain.launched == [(2 * QL, NQ * HD)]
    assert ext.asked_local == []


@pytest.mark.parametrize("batch, width", [(1, 1), (1, 7), (1, 16), (2, 4), (2, 16)])
@pytest.mark.parametrize("local", [True, False])
def test_metadata_width_off_the_step_declines(hook, batch, width, local):
    ext, chain = hook()
    impl, _ = _impl(batch=batch, local=local, width=width)
    _step(impl, batch * QL)
    assert ext.launched == [] and chain.launched == [(batch * QL, NQ * HD)]
