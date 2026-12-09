# SPDX-License-Identifier: MIT
"""MiniMax-M3 decode indexer through aiter's FlyDSL scorer + selector
(``ATOM_M3_DECODE_INDEX_TOPK_FLYDSL``, on by default; gfx1250, FP4 index cache).

The gate is plain Python (a stand-in aiter module). The kernel half needs a
gfx1250 GPU: the decode entry with the flag against the Triton scorer +
``_topk_index_packed_kernel`` -- the scores are the same bits (the FlyDSL
scorer issues the Triton scorer's WMMA pair; its flat plan only moves blocks
between workgroups), so the top-k ids, their order, the page table and the
context lengths must be equal, eagerly and from a captured graph.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch
from conftest import gpu_stack_import

from atom.utils import envs

m = gpu_stack_import("atom.model_ops.minimax_m3.index_topk")

D, PAGE, TOPK = 128, 128, 16
FLAG = "ATOM_M3_DECODE_INDEX_TOPK_FLYDSL"
AITER_OP = "aiter.ops.flydsl.index_score_decode"


# ---------------------------------------------------------------------------
def _gfx() -> str:
    if not torch.cuda.is_available():
        return ""
    return getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]


gfx1250 = pytest.mark.skipif(_gfx() != "gfx1250", reason="needs a gfx1250 GPU")
DEV = "cuda"


def _cache(lens, bound_blocks, seed, mode):
    from atom.model_ops.minimax_m3.index_fp4 import index_fp4_store

    g = torch.Generator(device=DEV).manual_seed(seed)
    nb = [-(-n // PAGE) for n in lens]
    pages = sum(nb) + 1
    payload = torch.empty(pages, PAGE, D // 2, dtype=torch.uint8, device=DEV)
    scale = torch.empty(pages, PAGE, D // 16, dtype=torch.uint8, device=DEV)
    if mode == "ties":
        base = (torch.randn(4 * PAGE, D, device=DEV, generator=g) * 3).to(
            torch.bfloat16
        )
        keys = base.repeat(-(-pages // 4), 1)[: pages * PAGE]
    elif mode == "zero":
        keys = torch.zeros(pages * PAGE, D, device=DEV, dtype=torch.bfloat16)
    else:
        keys = (torch.randn(pages * PAGE, D, device=DEV, generator=g) * 3).to(
            torch.bfloat16
        )
    index_fp4_store(keys, torch.arange(pages * PAGE, device=DEV), payload, scale)
    if mode == "nan":  # NaN E4M3 scales: single rows and whole pages
        at = torch.randint(0, scale.numel(), (64,), device=DEV, generator=g)
        scale.view(-1)[at] = 0x7F
        scale[
            torch.randint(0, pages, (max(1, pages // 8),), device=DEV, generator=g)
        ] = 0xFF
    if mode == "raw":  # every byte pattern, NaN scales included
        payload.random_(0, 256, generator=g)
        scale.random_(0, 256, generator=g)
    perm = torch.randperm(pages, device=DEV, generator=g).to(torch.int32)
    bt = torch.zeros(len(lens), bound_blocks, dtype=torch.int32, device=DEV)
    off = 0
    for b, n in enumerate(nb):
        bt[b, :n] = perm[off : off + n]
        off += n
    return payload, scale, bt, torch.tensor(lens, dtype=torch.int32, device=DEV)


_RAGGED24 = [
    int(x)
    for x in torch.randint(1, 300000, (24,), generator=torch.Generator().manual_seed(1))
]
CASES = [
    # lengths, context bound, query rows a request, index heads, mode
    ([150000] * 14, 300000, 8, 4, "rand"),  # the TP1 decode shape
    ([300001, 1, 5, 129], 400000, 8, 4, "rand"),
    ([1, 2, 7, 8, 9, 127, 128, 129], 4096, 8, 4, "rand"),
    ([1, 2, 7, 8, 9, 127, 128, 129], 4096, 1, 4, "rand"),
    ([1000, 999, 4097, 70000, 3], 131072, 4, 4, "rand"),
    (_RAGGED24, 307200, 8, 4, "rand"),
    ([17000 + 997 * i for i in range(12)], 65536, 8, 4, "ties"),
    ([17000, 3000, 129, 40000, 640, 100000], 131072, 8, 4, "zero"),
    ([17000, 3000, 1290, 40000, 6400, 100000], 131072, 8, 4, "nan"),
    ([17000, 3000, 1290, 40000, 6400, 100000], 131072, 8, 4, "raw"),
    ([20000, 140000, 5, 130, 7000, 99999, 128, 256], 262144, 8, 1, "rand"),
    ([70000, 5000, 129], 131072, 1, 1, "rand"),
    ([70000, 5000, 129, 8191], 131072, 3, 5, "rand"),
    ([64 * PAGE * 16, 64 * PAGE * 16 + 1], 1 << 20, 16, 2, "rand"),
]


def _fake_aiter(monkeypatch, serves=True):
    calls = types.SimpleNamespace(asked=[], ran=[])

    def supported(*a):
        calls.asked.append(a)
        return serves

    def run(*a, **kw):
        calls.ran.append((a, kw))

    mod = types.ModuleType(AITER_OP)
    mod.index_topk_decode_nvfp4_supported = supported
    mod.index_topk_decode_nvfp4 = run
    mod.index_topk_decode_score_plane = lambda h, r, b, dev: torch.empty(h, r, 128)[
        ..., :b
    ]
    monkeypatch.setitem(sys.modules, AITER_OP, mod)
    return calls


def _inputs(batch=3, ql=8, heads=4, blocks=8):
    q = torch.zeros(batch * ql, heads, D, dtype=torch.bfloat16)
    pages = batch * blocks
    payload = torch.zeros(pages, PAGE, D // 2, dtype=torch.uint8)
    scale = torch.zeros(pages, PAGE, D // 16, dtype=torch.uint8)
    bt = torch.arange(pages, dtype=torch.int32).view(batch, blocks)
    seq = torch.tensor([blocks * PAGE, 5, 700][:batch], dtype=torch.int32)
    return q, payload, scale, bt, seq


def test_on_by_default(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert envs.ATOM_M3_DECODE_INDEX_TOPK_FLYDSL
    calls = _fake_aiter(monkeypatch)
    q, payload, scale, *_ = _inputs()
    assert m._flydsl_decode_index_topk(q, payload, scale, 8, 8, TOPK) is not None
    assert len(calls.asked) == 1


def test_off_is_not_even_imported(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    monkeypatch.setitem(sys.modules, AITER_OP, None)
    q, payload, scale, *_ = _inputs()
    assert m._flydsl_decode_index_topk(q, payload, scale, 8, 8, TOPK) is None


@pytest.mark.parametrize("flag", [None, "1"])
def test_the_flag_needs_an_aiter_with_the_op(monkeypatch, flag):
    """No probing: on (by default too) with an aiter without the op, the import
    fails."""
    if flag is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, flag)
    monkeypatch.setitem(sys.modules, AITER_OP, None)
    q, payload, scale, *_ = _inputs()
    with pytest.raises(ImportError):
        m._flydsl_decode_index_topk(q, payload, scale, 8, 8, TOPK)


@pytest.mark.parametrize("serves", [True, False])
@pytest.mark.parametrize("emit", [True, False])
def test_aiter_runs_the_whole_indexer(monkeypatch, serves, emit):
    """Flag on and aiter serving: one call gets the scorer's inputs, aiter's
    score plane, the outputs and the emit geometry, and no Triton kernel or
    selector runs; aiter declining leaves the Triton path as it was (on a
    plane of ATOM's own)."""
    monkeypatch.setenv(FLAG, "1")
    calls = _fake_aiter(monkeypatch, serves=serves)
    launched = []

    class Launch:  # a Triton kernel stand-in: records its launches
        def __getitem__(self, grid):
            return lambda *a, **k: launched.append(grid)

    monkeypatch.setattr(m, "_decode_index_score_transposed_kernel", Launch())
    monkeypatch.setattr(m, "_decode_index_score_tiled_kernel", Launch())
    monkeypatch.setattr(m, "_launch_select", lambda *a, **kw: launched.append("select"))
    monkeypatch.setattr(m, "get_gfx_runtime", lambda: "gfx1250")
    q, payload, scale, bt, seq = _inputs()
    kw = {}
    if emit:
        kw = {
            "emit_sparse_block_table": True,
            "pages_per_block": m.NVFP4_PAGES_PER_BLOCK,
            "block_page_stride": m.NVFP4_PAGES_PER_BLOCK,
        }
    out = m.minimax_m3_index_topk_decode(
        q, payload, bt, seq, 8 * PAGE, TOPK, 1, 2, 4, D**-0.5,
        max_query_len=8, index_kv_scale=scale, **kw,
    )  # fmt: skip
    (asked,) = calls.asked
    assert asked[0] is q and asked[1] is payload and asked[2] is scale
    assert asked[3].shape == (4, 24, 8) and asked[3].stride(1) == 128
    assert asked[4:] == (8, TOPK)
    if not serves:
        assert not calls.ran and launched[-1] == "select"
        return
    assert not launched
    ((args, akw),) = calls.ran
    topk_idx = out[0] if emit else out
    assert args[0] is q and args[1] is payload and args[2] is scale
    assert args[3] is asked[3] and args[4] is bt and args[5] is seq
    assert args[6:] == (D**-0.5, 8, topk_idx, 1, 2)
    if emit:
        assert akw["sparse_bt"] is out[1] and akw["sparse_ctx"] is out[2]
        assert akw["pages_per_block"] == m.NVFP4_PAGES_PER_BLOCK
        assert akw["block_page_stride"] == m.NVFP4_PAGES_PER_BLOCK
    else:
        assert not akw


def _fake_plan_records(monkeypatch, made):
    def plan(batch, blocks, device):
        made.append((batch, blocks))
        return torch.empty(1, 132, dtype=torch.int32)

    monkeypatch.setattr(
        sys.modules[AITER_OP], "index_topk_decode_score_plan", plan, raising=False
    )


def test_shared_plan_first_layer_writes(monkeypatch):
    """A forward's first claiming layer writes the records, the later ones read
    them; a layer number at or below the writer's (a new forward on the same
    metadata), other length or table tensors and another width write their
    own."""
    _fake_aiter(monkeypatch)
    made = []
    _fake_plan_records(monkeypatch, made)
    _, _, _, bt, seq = _inputs()
    holder = types.SimpleNamespace()
    claims = [
        m.DecodeScorePlan(holder, layer).claim(seq, bt, 8) for layer in (0, 1, 7)
    ]
    assert [write for _, write in claims] == [True, False, False]
    assert claims[0][0] is claims[1][0] is claims[2][0]
    again = m.DecodeScorePlan(holder, 0).claim(seq, bt, 8)
    assert again[1] and again[0] is not claims[0][0]
    assert m.DecodeScorePlan(holder, 5).claim(seq.clone(), bt, 8)[1]
    assert m.DecodeScorePlan(holder, 6).claim(seq, bt.clone(), 8)[1]
    assert m.DecodeScorePlan(holder, 7).claim(seq, bt, 7)[1]
    assert m.DecodeScorePlan(holder, 8).claim(seq[:2], bt[:2], 7)[1]
    assert not m.DecodeScorePlan(holder, 9).claim(seq[:2], bt[:2], 7)[1]
    assert made == [(3, 8), (3, 8), (3, 8), (3, 8), (3, 7), (2, 7)]


def test_shared_plan_needs_an_aiter_with_it(monkeypatch):
    _fake_aiter(monkeypatch)  # the op, not the records
    _, _, _, bt, seq = _inputs()
    holder = types.SimpleNamespace()
    assert m.DecodeScorePlan(holder, 0).claim(seq, bt, 8) == (None, False)


def test_shared_plan_reaches_aiter(monkeypatch):
    """Three layers of a forward: aiter's call takes the records, written by the
    first layer only; no plan, no keyword."""
    monkeypatch.setenv(FLAG, "1")
    calls = _fake_aiter(monkeypatch)
    made = []
    _fake_plan_records(monkeypatch, made)
    monkeypatch.setattr(m, "get_gfx_runtime", lambda: "gfx1250")
    q, payload, scale, bt, seq = _inputs()
    holder = types.SimpleNamespace()
    for layer in range(3):
        m.minimax_m3_index_topk_decode(
            q, payload, bt, seq, 8 * PAGE, TOPK, 1, 2, 4, D**-0.5, max_query_len=8,
            index_kv_scale=scale, score_plan=m.DecodeScorePlan(holder, layer),
        )  # fmt: skip
    assert made == [(3, 8)]
    records = holder._m3_index_score_plan[2]
    assert [kw["score_plan_write"] for _, kw in calls.ran] == [True, False, False]
    assert all(kw["score_plan"] is records for _, kw in calls.ran)


# ---------------------------------------------------------------------------
# Kernels. Needs a gfx1250 GPU, triton and an aiter with the op.
# ---------------------------------------------------------------------------
def _decode(monkeypatch, flag, q, payload, scale, bt, seq, bound, ql, heads, **kw):
    monkeypatch.setenv(FLAG, flag)
    if flag == "1":
        served = m._flydsl_decode_index_topk(
            q, payload, scale, -(-bound // PAGE), ql, TOPK
        )
        assert served is not None, "the comparison would be Triton against Triton"
    return m.minimax_m3_index_topk_decode(
        q, payload, bt, seq, bound, TOPK, kw.pop("init", 0), kw.pop("local", 1),
        heads, D**-0.5, max_query_len=ql, index_kv_scale=scale, **kw,
    )  # fmt: skip


EMITS = {
    "none": {},
    "page128": {
        "emit_sparse_block_table": True,
        "pages_per_block": m.NVFP4_PAGES_PER_BLOCK,
        "block_page_stride": m.NVFP4_PAGES_PER_BLOCK,
    },
    "page16": {"emit_sparse_block_table": True, "block_page_stride": 16},
}


# The decode-score cases, and a batch past one wave of requests (the flat
# plan's per-32-request loops).
CASES_X = [*CASES, ([4000 + 997 * i for i in range(44)], 65536, 8, 4, "rand")]


@gfx1250
@pytest.mark.parametrize("case", range(len(CASES_X)))
@pytest.mark.parametrize("init,local", [(0, 1), (1, 2)])
@pytest.mark.parametrize("emit", list(EMITS))
def test_flydsl_indexer_selects_what_triton_selects(
    case, init, local, emit, monkeypatch
):
    lens, bound, ql, heads, mode = CASES_X[case]
    payload, scale, bt, seq = _cache(lens, -(-bound // PAGE), case, mode)
    g = torch.Generator(device=DEV).manual_seed(case + 1)
    q = torch.randn(len(lens) * ql, heads, D, device=DEV, generator=g).to(
        torch.bfloat16
    )
    if mode == "zero":
        q = torch.ones_like(q)
    kw = dict(EMITS[emit], init=init, local=local)
    args = (q, payload, scale, bt, seq, bound, ql, heads)
    ref = _decode(monkeypatch, "0", *args, **dict(kw))
    got = _decode(monkeypatch, "1", *args, **dict(kw))
    torch.cuda.synchronize()
    ref, got = (ref, got) if emit != "none" else ((ref,), (got,))
    for name, x, y in zip(("topk_idx", "sparse_bt", "sparse_ctx"), ref, got):
        assert torch.equal(x, y), name


@gfx1250
def test_flydsl_indexer_replays_from_a_graph(monkeypatch):
    """Captured once, replayed with other (ragged) lengths and contents."""
    bs, bound, ql, heads = 16, 600000, 8, 4
    payload, scale, bt, seq = _cache([590000] * bs, -(-bound // PAGE), 7, "rand")
    q = torch.randn(bs * ql, heads, D, device=DEV).to(torch.bfloat16)
    args = (q, payload, scale, bt, seq, bound, ql, heads)
    kw = EMITS["page128"]
    _decode(monkeypatch, "1", *args, **dict(kw))  # compiles outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = _decode(monkeypatch, "1", *args, **dict(kw))
    ragged = [1, 129, 70000, 590000, 4096, 5, 130000, 999] * 2
    for lens in (ragged, [88000] * bs, [0] * (bs - 1) + [300000], [599000] * bs):
        seq.copy_(torch.tensor(lens, dtype=torch.int32))
        q.normal_()
        graph.replay()
        torch.cuda.synchronize()
        replayed = [t.clone() for t in got]
        ref = _decode(monkeypatch, "0", *args, **dict(kw))
        for name, x, y in zip(("topk_idx", "sparse_bt", "sparse_ctx"), ref, replayed):
            assert torch.equal(x, y), name


@gfx1250
@pytest.mark.parametrize("bs", [8, 16])
def test_shared_plan_layers_select_what_each_layer_selects(monkeypatch, bs):
    """Three layers -- their own queries and index caches, the step's lengths
    and block table -- through the shared scorer plan, eagerly and replayed
    from a graph with other lengths, against each layer on its own; 8 and 16
    requests (64 / 128 rows, a TP1 rank's decode and mixed steps)."""
    bound, ql, heads = 300000, 8, 4
    lens = [150000] * bs
    caches = [_cache(lens, -(-bound // PAGE), seed, "rand") for seed in range(3)]
    bt, seq = caches[0][2], caches[0][3]
    qs = [
        torch.randn(bs * ql, heads, D, device=DEV).to(torch.bfloat16) for _ in caches
    ]
    kw = EMITS["page128"]

    def step(holder):
        outs = []
        for layer, ((payload, scale, _, _), q) in enumerate(zip(caches, qs)):
            plan = None if holder is None else m.DecodeScorePlan(holder, layer)
            args = (q, payload, scale, bt, seq, bound, ql, heads)
            outs.append(_decode(monkeypatch, "1", *args, score_plan=plan, **dict(kw)))
        return outs

    def same(ref, got):
        torch.cuda.synchronize()
        for layer, (a, b) in enumerate(zip(ref, got)):
            for name, x, y in zip(("topk_idx", "sparse_bt", "sparse_ctx"), a, b):
                assert torch.equal(x, y), f"layer {layer} {name}"

    holder = types.SimpleNamespace()
    same(step(None), step(holder))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = step(holder)
    ragged = [1, 129, 70000, 149000, 4096, 5, 130000, 999] * (bs // 8)
    for lens in (ragged, [88000] * bs, [0] * (bs - 1) + [150000], [150000] * bs):
        seq.copy_(torch.tensor(lens, dtype=torch.int32))
        for q in qs:
            q.normal_()
        graph.replay()
        torch.cuda.synchronize()
        replayed = [[t.clone() for t in layer] for layer in got]
        same(step(None), replayed)
