# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_M3_CP_PA_EXCHANGE: which indexer-CP decode steps exchange their candidates in the
attention's launch, with which arguments, and that every other step's launches stay (CPU:
`_sparse_decode` itself; the extension's module, the scorer, the exchange and today's
attention are stand-ins)."""

import sys
import types

import pytest
import torch
from aiter_stub import atom_under_stubs

# AITER, Triton and FlyDSL are stand-ins: nothing is launched here
with atom_under_stubs() as _load:
    am = _load("atom.model_ops.attention_mha")
    base = _load("atom.model_ops.base_attention")
    icp = _load("atom.distributed.indexer_cp")
    cpa = _load("atom.model_ops.minimax_m3.indexer_cp_attention")
    exchange = _load("atom.model_ops.minimax_m3.indexer_candidate_exchange")
    scorer = _load("atom.model_ops.minimax_m3.indexer_context_parallel")
    index_topk = _load("atom.model_ops.minimax_m3.index_topk")
    nvfp4 = _load("atom.model_ops.minimax_m3.sparse_attn_nvfp4")
    _load("atom.model_ops.minimax_m3.sparse_attn")
    ATOM = {k: m for k, m in sys.modules.items() if k.partition(".")[0] == "atom"}

WORLD, RANK, QL, TOPK, HEADS, DIM = 4, 1, 8, 16, 16, 128
MAX_SEQ = 1 << 20  # decode graphs are captured at max_model_len
CUS, XCDS = 256, 8  # MI455X
EMIT = {"emit_sparse_block_table": True, "pages_per_block": 1, "block_page_stride": 1}
TRIPLE = ("indices", "sparse_bt", "sparse_ctx")
TODAY = ["scorer", "exchange", "attention"]
DECLINED = "ATOM_M3_CP_PA_EXCHANGE declined, the exchange launch stays: "
ARMED = "ATOM_M3_CP_PA_EXCHANGE armed: decode graphs of 8 to 128 rows exchange in their"


def _given(local):
    return {k: v for k, v in local.items() if k != "self"}


class _Extension:
    """The extension's module, with its signatures: it logs what it is given."""

    def __init__(self):
        self.log, self.refusal, self.asked, self.loaded = [], None, None, False

    def pa_exchange_supported(
        self, query, key_cache, value_cache, key_scale, value_scale, block_table, seq_lens, max_query_len,
        softmax_scale, scores, mailbox, box_format, split, *, quantized_output=None, output_scale=None,
        init_blocks=0, local_keep=1, topk=16, pages_per_block=1,
    ):  # fmt: skip
        self.asked = _given(locals())
        return self.refusal

    def pa_exchange(
        self, query, key_cache, value_cache, key_scale, value_scale, block_table, seq_lens, max_query_len,
        softmax_scale, scores, mailbox, rank, split, *, output=None, quantized_output=None,
        output_scale=None, init_blocks=0, local_keep=1, maxit=0,
    ):  # fmt: skip
        self.log.append(("fused", _given(locals())))
        if output is not None:
            output.fill_(1)


@pytest.fixture
def step(monkeypatch):
    """``install(...)`` -> (extension, log lines). The extension's log also takes
    production's launches: "scorer", "exchange", "attention" (`_layer`)."""

    def install(
        on=True, reduce=True, xcd_rows=0, there=True, max_rows=320, gfx950=False, most=None,
        qkv_score=True,
    ):  # fmt: skip
        for name, module in ATOM.items():
            monkeypatch.setitem(sys.modules, name, module)
        chip = types.SimpleNamespace(get_num_xcds=lambda: XCDS)
        monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", chip)
        gpu = types.SimpleNamespace(multi_processor_count=CUS)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: gpu)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        # new memory holds something
        monkeypatch.setattr(torch, "empty_like", lambda t: torch.full_like(t, 7))
        ext, lines = _Extension(), []

        def load(name):
            assert name == "minimax_m3.gfx1250.pa_exchange"
            ext.loaded = True
            if not there:
                raise ImportError(f"no extension provides {name}")
            return ext

        monkeypatch.setattr(cpa.ext_kernels, "load", load)
        monkeypatch.setattr(nvfp4, "_gluon_kernel", lambda: gfx950)
        monkeypatch.setattr(cpa, "_logged", set())
        monkeypatch.setattr(cpa.logger, "info", lambda msg, *a: lines.append(msg % a))
        period = types.SimpleNamespace(value=1 << 30)  # a tl.constexpr of it
        monkeypatch.setattr(exchange, "_CALL_PERIOD", period)
        for name, value in (
            ("ATOM_M3_CP_PA_EXCHANGE", on),
            ("ATOM_M3_QKV_SCORE", qkv_score),
            ("ATOM_M3_PA_FUSED_REDUCE", reduce),
            ("ATOM_M3_PA_XCD_ROWS", xcd_rows),
        ):
            monkeypatch.setattr(am.envs, name, value, raising=False)
        monkeypatch.delenv("ATOM_M3_CP_PA_EXCHANGE_ROWS", raising=False)
        if most is not None:  # else the default of `envs`
            monkeypatch.setenv("ATOM_M3_CP_PA_EXCHANGE_ROWS", str(most))

        def scores(index_q, *args, **kwargs):
            ext.log.append(("scorer", {}))
            return torch.zeros(WORLD, index_q.shape[0], 5)

        monkeypatch.setattr(scorer, "indexer_context_scores", scores)
        monkeypatch.setattr(scorer, "indexer_context_scores_fp4", scores)
        ext.mailbox = types.SimpleNamespace(
            BANKS=2, MAX_TOPK=64, fits=lambda heads, rows, topk: rows <= max_rows
        )
        monkeypatch.setattr(icp, "candidate_mailbox", lambda: ext.mailbox)
        monkeypatch.setattr(
            exchange,
            "select_exchanged_candidates",
            lambda *args, **kwargs: ext.log.append(("exchange", {})) or TRIPLE,
        )
        return ext, lines

    return install


def _layer(ext, rank=RANK, topk_cache=None):
    """A sparse layer of an indexer-CP rank on the gfx1250 NVFP4 pool."""
    layer = object.__new__(am.SparseMHAPagedAttentionImpl)
    torch.nn.Module.__init__(layer)
    layer.kv_cache_dtype, layer.index_cache_dtype = "fp8", "v4g_fp4"
    layer.kv_nvfp4, layer.num_kv_heads, layer.scale = True, 1, DIM**-0.5
    layer.indexer_cp_group = object()
    layer.indexer_cp_rank, layer.indexer_cp_world = rank, WORLD
    # distinct pins, so a swapped or dropped one is caught
    layer.topk, layer.init_blocks, layer.local_blocks = TOPK, 1, 2
    layer.index_cache = torch.zeros(3, 128, DIM // 2, dtype=torch.uint8)
    layer.index_scale = torch.zeros(3, 128, 8, dtype=torch.uint8)
    layer.layer_num = layer.sparse_layer_ordinal = 0
    layer.skip_index_topk, layer.index_topk_cache_state = False, topk_cache
    layer._select_kwargs = layer._nvfp4_emit_kwargs = lambda: EMIT

    def attention(q, *args, quantized_output=None, **kwargs):
        ext.log.append(("attention", {"q": q, "page_table": args[8]}))
        return torch.ones_like(q)

    layer._nvfp4_attention = attention
    return layer


def _decode(
    layer, batch=8, pads=0, mxfp8=True, sharded=False, recorded=True, aq=None, fp32=False,
    ql=QL, **metadata,
):  # fmt: skip
    """One step through `_sparse_decode`: (its result, its tensors). ``aq``: what the
    layer's QKV launch left, (scores, selection). ``fp32``: per-token scales."""
    rows = batch * ql + pads
    codes = torch.full((rows, HEADS * DIM), 3, dtype=torch.uint8)
    scales = torch.zeros(rows, HEADS * DIM // 32, dtype=torch.uint8)
    if fp32:
        scales = torch.zeros(rows, 1, dtype=torch.float32)
    given = types.SimpleNamespace(
        q=torch.zeros(rows, HEADS, DIM, dtype=torch.bfloat16),
        index_q=torch.zeros(rows, WORLD, DIM, dtype=torch.bfloat16),
        lens=torch.full((batch,), 90_000, dtype=torch.int32),
        table=torch.zeros(batch, MAX_SEQ // 128, dtype=torch.int32),
        index_table=torch.ones(batch, 9, dtype=torch.int32) if sharded else None,
        k=torch.zeros(3, 1, 128, DIM // 2, dtype=torch.uint8),
        v=torch.zeros(3, 1, 128, DIM // 2, dtype=torch.uint8),
        ks=torch.zeros(3, 1, 128, DIM // 16, dtype=torch.uint8),
        vs=torch.zeros(3, 1, 128, DIM // 16, dtype=torch.uint8),
        codes=codes if mxfp8 else None,
        scales=scales if mxfp8 else None,
    )
    decode = types.SimpleNamespace(
        seq_lens=given.lens,
        block_table=given.table,
        index_block_table=given.index_table,
        max_query_len=ql,
    )
    metadata = {
        "max_seq_len": MAX_SEQ,
        "n_valid_column_per_row": None,
        "index_scorer": None,
        "decode": decode,
        **metadata,
    }
    layer._index_q = given.index_q
    if aq is not None:
        at = (t.data_ptr() for t in (given.index_q, given.table, given.lens))
        layer._aq1_scores = (*at, *aq, False)
    out = layer._sparse_decode(
        given.q, None, None, given.k, given.v, given.ks, given.vs,
        types.SimpleNamespace(
            attn_metadata=types.SimpleNamespace(**metadata), in_hipgraph=recorded
        ),
        quantized_output=given.codes, output_scale=given.scales,
    )  # fmt: skip
    assert layer._index_q is None and out.shape == given.q.shape
    return out, given


def _kinds(ext):
    return [kind for kind, _ in ext.log]


def _same(a, b):
    """The same memory, shape and strides."""
    return (a.data_ptr(), a.shape, a.stride()) == (b.data_ptr(), b.shape, b.stride())


@pytest.mark.parametrize("batch, split", [(1, (8, 1, 8)), (4, (8, 1, 8)), (5, (4, 2, 8)), (8, (4, 2, 8)), (9, (4, 1, 8)), (16, (4, 1, 8))])  # fmt: skip
@pytest.mark.parametrize("mxfp8, pads", [(True, 0), (True, 3), (False, 0), (False, 3)])
@pytest.mark.parametrize("sharded", [False, True])
def test_one_launch_exchanges_and_attends(step, batch, split, mxfp8, pads, sharded):
    ext, lines = step()
    layer, rows = _layer(ext), batch * QL
    for _ in range(3):  # layers: one log line
        out, given = _decode(layer, batch, pads, mxfp8, sharded)
    assert _kinds(ext) == ["scorer", "fused"] * 3
    got = ext.log[-1][1]
    # the check builds the launch: it is asked for this one
    for name in ext.asked.keys() - {"box_format", "topk", "pages_per_block"}:
        assert ext.asked[name] is got[name], name
    for name, tensor in (
        ("query", given.q[:rows]),
        ("key_cache", given.k),
        ("value_cache", given.v),
        ("key_scale", given.ks),
        ("value_scale", given.vs),
        ("block_table", given.table),  # the K/V pages, also of a sharded index
        ("seq_lens", given.lens),
    ):
        assert _same(got.pop(name), tensor), name
    assert got.pop("scores").shape == (WORLD, rows, 5)
    output = got.pop("output")
    assert got == {
        "max_query_len": QL,
        "softmax_scale": DIM**-0.5,
        "mailbox": ext.mailbox,
        "rank": RANK,
        "split": split,
        "quantized_output": given.codes,
        "output_scale": given.scales,
        "init_blocks": 1,
        "local_keep": 2,
        "maxit": 0,  # an unbounded wait: a late peer must not give a wrong top-k
    }
    assert ext.asked["box_format"] == (2, 64, index_topk.SCORE_KEY_BITS, 1 << 30)
    assert ext.asked["topk"] == TOPK and ext.asked["split"] == split
    if mxfp8:  # every row's bytes, padding included, are the launch's
        assert output is None and out.data_ptr() == given.codes.data_ptr()
    else:
        assert _same(output, out[:rows]) and out.dtype == torch.bfloat16
        assert bool((out[:rows] == 1).all()) and not out[rows:].any()
    grid = f"{rows} rows, {split[0]} workgroups a row, {split[1]} wave groups each"
    assert lines == [f"{ARMED} attention (first: {grid})"]


@pytest.mark.parametrize("xcd_rows", [0, 4, 16])
def test_the_split_is_todays(step, monkeypatch, xcd_rows):
    """The launch it replaces, for the same step: `_flydsl_attention`'s call of aiter."""
    ext, _ = step(xcd_rows=xcd_rows, most=192)
    seen = {}

    def plan(**kwargs):
        seen["parts"] = kwargs["plan_partition_cap"]
        assert kwargs["query_length"] == 1 and kwargs["m31"]

    def launch(out, q, *args, **kwargs):
        assert kwargs["plan_free"] and kwargs["cluster_rows"] == 1
        seen["split"] = (seen["parts"], kwargs["page_groups"], kwargs["xcd_rows"])

    for name, functions in (
        ("pa_decode", {"pa_decode": None}),
        ("pa_decode_m31", {"pa_decode_m31": launch}),
    ):
        module = types.SimpleNamespace(**functions)
        monkeypatch.setitem(sys.modules, f"aiter.ops.flydsl.{name}", module)
    module = types.SimpleNamespace(get_recommended_splits=lambda seqs, heads: None)
    monkeypatch.setitem(sys.modules, "aiter.ops.triton.gluon.pa_decode_gluon", module)
    monkeypatch.setattr(base, "_flydsl_prepare_explicit_plan", plan)
    monkeypatch.setattr(base, "_flydsl_plan_scratch", lambda *a, **k: (None,) * 3)
    monkeypatch.setattr(base, "flydsl_row_chunks", lambda rows, heads: [(0, rows)])
    for batch in range(1, 25):  # up to 192 rows: four workgroups a row fit 256 CUs
        _, given = _decode(_layer(ext), batch)
        table = torch.zeros(batch * QL, TOPK, dtype=torch.int32)
        nvfp4._flydsl_attention(
            given.q, given.k, given.ks, given.v, given.vs, table, table[:, 0], 1.0, None, None,
            given.codes, given.scales, quantized_direct=False, rows_per_request=QL,
        )  # fmt: skip
        assert ext.log[-1][1]["split"] == ext.asked["split"] == seen["split"], batch


@pytest.mark.parametrize(
    "qkv_score, batch, taken",
    [(False, 1, False), (False, 4, False), (False, 5, True), (False, 16, True), (False, 17, False)]
    + [(True, 1, True), (True, 4, True), (True, 5, True), (True, 16, True), (True, 17, False)],
)  # fmt: skip
def test_below_40_rows_only_with_the_qkv_score_launch(step, qkv_score, batch, taken):
    """Below 40 rows it was measured behind ATOM_M3_QKV_SCORE's launch only: without that
    switch such a step keeps today's launches, and the extension is not asked."""
    ext, lines = step(qkv_score=qkv_score)
    _decode(_layer(ext), batch)
    assert _kinds(ext) == (["scorer", "fused"] if taken else TODAY)
    assert ext.loaded == taken and len(lines) == 1
    span = "8 to 128" if qkv_score else "40 to 128"
    if taken:
        assert lines[0].startswith(ARMED.replace("8 to 128", span))
    else:
        assert lines == [f"{DECLINED}{batch * QL} rows, it takes {span}"]


@pytest.mark.parametrize("xcd_rows", [0, 4])
@pytest.mark.parametrize("mxfp8, pads", [(True, 0), (False, 3)])
@pytest.mark.parametrize("batch", [25, 30, 31, 32, 33, 40])
def test_two_workgroups_a_row_where_four_do_not_fit(step, batch, mxfp8, pads, xcd_rows):
    """Two rows a cluster, a request's rows on one XCD. From 33 requests on today has two
    workgroups a row too, so the same bytes."""
    ext, lines = step(most=320, xcd_rows=xcd_rows)
    for n in (batch, batch, 24):
        _decode(_layer(ext), n, pads, mxfp8)
    taken, again, fewer = (got["split"] for kind, got in ext.log if kind == "fused")
    assert taken == again == (2, 1, 8, 2) and fewer == (4, 1, xcd_rows or 8)
    today = nvfp4.fused_reduce_split(batch * QL, torch.device("cpu"))
    assert today[0] == (2 if batch > 32 else 4)
    rows = f"{batch * QL} rows"
    first = f"{rows}, 2 workgroups a row, 1 wave groups each"
    armed = ARMED.replace("128", "320")
    clusters = f"{rows} with 2 workgroups a row, 2 rows a cluster"
    assert lines == [
        f"{armed} attention (first: {first})",
        f"ATOM_M3_CP_PA_EXCHANGE armed: {clusters}",
    ]


@pytest.mark.parametrize("cus", [32, 64, 128])
def test_up_to_128_rows_the_split_is_todays_on_any_gpu(step, monkeypatch, cus):
    ext, _ = step(most=320)
    small = types.SimpleNamespace(multi_processor_count=cus)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: small)
    for batch in range(5, 17):
        _decode(_layer(ext), batch)
        parts, _, groups, rows = nvfp4.fused_reduce_split(batch * QL, None)
        want = (parts, groups, 8) + ((rows,) if rows > 1 else ())
        assert ext.log[-1][1]["split"] == want, batch


@pytest.mark.parametrize(
    "most, batch, taken",
    [(None, 16, True), (None, 17, False), (192, 24, True), (192, 25, False)]
    + [(320, 40, True), (320, 41, False), (64, 16, True), (0, 17, False)],
)
def test_the_most_rows_it_takes(step, most, batch, taken):
    """ATOM_M3_CP_PA_EXCHANGE_ROWS: 128 when it is not set, and never fewer."""
    ext, lines = step(most=most, max_rows=512)
    _decode(_layer(ext), batch)
    end = max(128, most or 0)
    assert _kinds(ext) == (["scorer", "fused"] if taken else TODAY)
    if not taken:
        assert lines == [f"{DECLINED}{batch * QL} rows, it takes 8 to {end}"]


NEEDS = (
    "it needs gfx1250's NVFP4 K/V, ATOM_M3_PA_FUSED_REDUCE=1 and no FP32 output scales"
)
DECLINES = {
    # what the step or the deployment has: the reason in the log
    "eager": "an eager step",
    "few rows": "4 rows, it takes 8 to 128",
    "many rows": "136 rows, it takes 8 to 128",
    "skip layers": "layers without an index top-k of their own reuse the selection",
    "gfx950": NEEDS,
    "no fused reduce": NEEDS,
    "FP32 scales": NEEDS,
    "refused": "64 rows in clusters of 1 x 1",  # by the extension's own check
}


@pytest.mark.parametrize("case", DECLINES)
@pytest.mark.parametrize("mxfp8, pads", [(True, 0), (False, 3)])
def test_a_step_it_does_not_take_is_todays(step, case, mxfp8, pads):
    def run(on):
        ext, lines = step(on, reduce=case != "no fused reduce", gfx950=case == "gfx950")
        ext.refusal = DECLINES[case] if case == "refused" else None
        layer = _layer(ext, topk_cache={} if case == "skip layers" else None)
        batch = {"few rows": 1, "many rows": 17}.get(case, 8)
        ql = 4 if case == "few rows" else QL
        fp32 = case == "FP32 scales"  # scales, so an output for them
        out, _ = _decode(
            layer, batch, pads, mxfp8 or fp32, recorded=case != "eager", fp32=fp32, ql=ql
        )  # fmt: skip
        # what ATOM can tell by itself is told before the extension is loaded
        assert ext.loaded == (ext.asked is not None) == (on and case == "refused")
        assert ext.log[-1][1]["page_table"] == TRIPLE[1:]
        return _kinds(ext), out, lines

    (kinds, out, lines), (want, today, silent) = run(True), run(False)
    assert kinds == want == TODAY and torch.equal(out, today)
    assert lines == [DECLINED + DECLINES[case]] and silent == []


@pytest.mark.parametrize("batch", [1, 8])
@pytest.mark.parametrize("error", [ImportError, AttributeError])
def test_what_the_switch_asks_for_must_be_there(step, error, batch):
    """No extension (ImportError), or one whose check does not find the aiter it is
    written for: the warm-up ends with that error, not with today's launches. A step
    the launch does not take never asks."""
    ext, lines = step(there=error is not ImportError)

    def check(*args, **kwargs):
        raise error("another aiter")

    ext.pa_exchange_supported = check
    _decode(_layer(ext), batch=17)
    _decode(_layer(ext), recorded=False)
    assert _kinds(ext) == TODAY * 2 and not ext.loaded and len(lines) == 2
    with pytest.raises(error):
        _decode(_layer(ext), batch=batch)
    assert _kinds(ext) == [*TODAY * 2, "scorer"] and len(lines) == 2


def test_each_kind_of_reason_is_logged_once(step):
    ext, lines = step()
    for why in ("40 rows in clusters of 1", "48 rows in clusters of 1", "a query"):
        ext.refusal = why
        for batch in (17, 18, 5, 6):
            _decode(_layer(ext), batch)
    assert lines == [
        DECLINED + "136 rows, it takes 8 to 128",
        DECLINED + "40 rows in clusters of 1",
        DECLINED + "a query",
    ]


@pytest.mark.parametrize("why", ["no mailbox", "rows past the mailbox"])
def test_the_collective_exchange_is_unchanged(step, monkeypatch, why):
    """Behind `candidate_mailbox` / `fits`, one decision for every rank: not asked."""
    ext, lines = step(max_rows=39)
    if why == "no mailbox":
        ext.mailbox = None
    monkeypatch.setattr(icp, "exchange_candidates", lambda keys: keys)
    for name, result in (
        ("local_candidate_keys", None),
        ("merge_candidate_keys", TRIPLE),
    ):
        monkeypatch.setattr(
            exchange,
            name,
            lambda *a, _r=result, _n=name, **k: ext.log.append((_n, {})) or _r,
        )
    _decode(_layer(ext))
    keys = ["local_candidate_keys", "merge_candidate_keys"]
    assert _kinds(ext) == ["scorer", *keys, "attention"]
    assert ext.asked is None and lines == []


def test_a_tp_local_step_is_unchanged(step, monkeypatch):
    ext, lines = step()
    monkeypatch.setattr(
        index_topk,
        "minimax_m3_index_topk_decode",
        lambda *args, **kwargs: ext.log.append(("local", {})) or TRIPLE,
    )
    _decode(_layer(ext), index_local=True)
    assert _kinds(ext) == ["local", "attention"] and lines == []


def test_a_selection_of_the_qkv_launch_is_used(step):
    """The full AQ exchanged already: its selection, today's attention."""
    ext, lines = step()
    _decode(_layer(ext), aq=(None, (1, TRIPLE)))
    assert _kinds(ext) == ["attention"] and lines == []


def test_scores_of_the_qkv_launch_are_exchanged_in_the_attention(step):
    ext, _ = step()
    scores = torch.ones(WORLD, 8 * QL, 5)
    _decode(_layer(ext), aq=(scores, None))
    assert _kinds(ext) == ["fused"] and ext.log[0][1]["scores"] is scores


def test_off_does_not_ask(step, monkeypatch):
    """Nor does the top-k's call change: launch A's seam hands it to its kernels."""
    ext, lines = step(on=False)
    monkeypatch.setattr(cpa, "ExchangingAttention", None)
    layer, names = _layer(ext), []
    today = layer._cp_index_topk_decode
    layer._cp_index_topk_decode = lambda *a, **k: names.extend(k) or today(*a, **k)
    _decode(layer)
    assert _kinds(ext) == TODAY and lines == []
    assert names == ["index_scorer", "index_block_table"]


def test_every_rank_chooses_alike(step):
    """The choice reads nothing of the rank (it need not: any mix of ranks is right)."""
    for batch in (1, 16, 17):
        taken = []
        for rank in range(WORLD):
            ext, _ = step()
            _decode(_layer(ext, rank), batch)
            taken.append(_kinds(ext))
            if batch < 17:
                assert ext.log[-1][1]["rank"] == rank
        assert taken == [["scorer", "fused"] if batch < 17 else TODAY] * WORLD
