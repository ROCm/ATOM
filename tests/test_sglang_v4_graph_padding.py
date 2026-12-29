# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4 on the SGLang plugin: a graph replayed for fewer requests than it
holds. The rest are padding: they run their tokens on state slot 0, which a live
request may hold, and may write nothing through it.

On CPU, SGLang and AITER are stand-ins. That SGLang's own replay view names the
live requests this way is `plugin/test_sglang_deepseek_v4_graph_padding.py`'s."""

import sys
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from test_sglang_local_logits_head import _SGLangStandIns

DENSE, CSA, HCA = 0, 4, 128
PAGE = 128
GRAPH_BS = 4
SEQ_LEN = 1024
# graph -> (tokens a request, the layer classes of its proxy pool)
GRAPHS = {
    "decode": (1, [DENSE, CSA, HCA]),
    "draft": (1, [DENSE]),
    "target_verify": (4, [DENSE, CSA, HCA]),
    "draft_extend": (4, [DENSE]),
}


class _StandIns(_SGLangStandIns):
    """The SGLang classes ATOM's derive from have to be classes."""

    def exec_module(self, module):
        super().exec_module(module)
        module.AttentionBackend = module.BaseSWAKVPool = object


@pytest.fixture(scope="module")
def load():
    before = set(sys.modules)
    finder = _StandIns()
    sys.meta_path.insert(0, finder)
    try:
        with atom_under_stubs() as load:
            yield load
    finally:
        sys.meta_path.remove(finder)
        for name in set(sys.modules) - before:
            if name.partition(".")[0] == "sglang":
                del sys.modules[name]


@pytest.fixture
def bridge(load):
    return load("atom.plugin.sglang.deepseek_v4_bridge")


def _mode(idle=False, draft_extend=False):
    return SimpleNamespace(
        is_idle=lambda: idle, is_draft_extend=lambda include_v2=False: draft_extend
    )


@pytest.mark.parametrize(
    "view, live",
    [
        ({}, GRAPH_BS),
        ({"num_padding": 1}, 3),
        ({"out_cache_loc": torch.zeros(3 * 2)}, 3),
        ({"num_padding": 2, "out_cache_loc": torch.zeros(3 * 2)}, 2),
        ({"actual_forward_mode": _mode(idle=True)}, 0),
    ],
)
def test_live_requests_of_a_replay_view(bridge, view, live):
    view = SimpleNamespace(batch_size=GRAPH_BS, forward_mode=_mode(), **view)
    assert bridge.graph_live_requests(view, tokens_per_req=2) == live


def _replay_view(load, graph, live_bs):
    """What ``graph`` is replayed on for ``live_bs`` live requests: its buffers
    padded to the graph's batch, a padding request's rows at position 0."""
    q, _ = GRAPHS[graph]
    live, total = live_bs * q, GRAPH_BS * q
    positions = torch.zeros(total, dtype=torch.int64)
    positions[:live] = (SEQ_LEN - q + torch.arange(q)).repeat(live_bs)
    is_live = torch.arange(GRAPH_BS) < live_bs
    seq_lens = torch.where(is_live, SEQ_LEN, q).to(torch.int32)
    padded = {
        "positions": positions,
        "req_pool_indices": torch.arange(GRAPH_BS) * is_live,
        "seq_lens": seq_lens,
        "seq_lens_cpu": seq_lens,
        "out_cache_loc": torch.zeros(total, dtype=torch.int64),
    }
    view = SimpleNamespace(
        batch_size=GRAPH_BS,
        forward_mode=_mode(draft_extend=graph == "draft_extend"),
        spec_info=SimpleNamespace(num_tokens_per_req=q),
        out_cache_loc=torch.zeros(live, dtype=torch.int64),
    )
    if graph == "draft_extend":
        # Its raw `out_cache_loc` alone tells the live requests; the backend pads.
        module = load("atom.plugin.sglang.attention_backend.deepseek_v4_backend")
        backend = module.ATOMDeepseekV4BackendForSgl
        runner = SimpleNamespace(buffers=SimpleNamespace(**padded))
        return backend._build_draft_extend_replay_metadata_view(None, view, runner)
    view.num_padding = GRAPH_BS - live_bs
    view.actual_forward_mode = _mode(idle=not live_bs)
    if graph != "draft":  # The draft's is padded with the rest.
        del padded["out_cache_loc"]
    vars(view).update(padded)
    return view


@pytest.fixture(params=GRAPHS)
def graph(request):
    return request.param


@pytest.fixture
def build(monkeypatch, load, bridge, graph):
    """``build(live_bs)``: the metadata of ``graph`` replayed for that many."""
    utils = load("atom.utils")
    unpinned = partial(utils.CpuGpuBuffer, pin_memory=False)
    monkeypatch.setattr(utils, "CpuGpuBuffer", unpinned)
    # Triton index writers: the proxy pool is on the CPU.
    for module, name in (
        ("atom.model_ops.v4_kernels", "write_v4_paged_prefill_indices"),
        ("atom.model_ops.v4_kernels", "write_v4_paged_decode_indices"),
        ("atom.plugin.vllm.deepseek_v4_ops", "write_v4_decode_hca_compress_tail"),
    ):
        monkeypatch.setattr(load(module), name, lambda **kwargs: None)
    ratios = GRAPHS[graph][1]
    pool = bridge.ATOMDeepSeekV4ProxyKVPool(
        max_num_reqs=GRAPH_BS,
        num_req_slots=GRAPH_BS,
        swa_size=8,
        c4_size=64 if CSA in ratios else 0,
        c128_size=3 if HCA in ratios else 0,
        c4_state_pool_size=0,
        c128_state_pool_size=0,
        page_size=256,
        swa_page_size=256,
        dtype=torch.bfloat16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        indexer_head_dim=8,
        layer_num=len(ratios),
        compression_ratios=ratios,
        device="cpu",
    )
    pool._atom_v4_index_topk = 4
    # Request i's first KV block is i.
    req_to_token = torch.arange(GRAPH_BS * PAGE).reshape(GRAPH_BS, PAGE)
    kind = "decode" if graph in ("decode", "draft") else "verify"
    builder = getattr(bridge, f"build_atom_v4_{kind}_graph_metadata_from_sglang")

    def build(live_bs):
        view = _replay_view(load, graph, live_bs)
        return builder(
            view,
            view.positions,
            proxy_pool=pool,
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        )

    return build


def test_a_graph_s_padding_requests_write_nothing(monkeypatch, load, build, graph):
    """The map a graph's window write reads is -1 on the padding rows and the
    compress plans have no row for them, in the tensors the capture recorded."""
    uploads = []
    buffer = load("atom.utils").CpuGpuBuffer.func
    upload = buffer.copy_to_gpu

    def copy_to_gpu(self, n=None):
        uploads.append(self.gpu.data_ptr())
        return upload(self, n)

    monkeypatch.setattr(buffer, "copy_to_gpu", copy_to_gpu)
    q, _ = GRAPHS[graph]
    requests = torch.arange(GRAPH_BS).repeat_interleave(q)
    recorded = build(GRAPH_BS)
    write_ids = recorded.swa_batch_ids
    # Live requests of a replay, and whether its map differs from the last one's.
    for live_bs, changed in ((4, False), (3, True), (3, False), (0, True), (4, True)):
        uploads.clear()
        replayed = build(live_bs)

        masked = requests.masked_fill(requests >= live_bs, -1)
        assert torch.equal(replayed.swa_batch_ids, masked.int())
        # A graph reads what it recorded by address.
        assert torch.equal(write_ids, replayed.swa_batch_ids)
        assert (write_ids.data_ptr() in uploads) == changed
        for ratio, plan in replayed.compress_plans.items():
            # A row's first two columns: its token and its request, -1 for no row.
            tokens = plan.write_plan_gpu[:, 0]
            assert tokens[tokens >= 0].tolist() == list(range(live_bs * q))
            assert (plan.compress_plan_gpu[:, 1] < live_bs).all()
            then = recorded.compress_plans[ratio]
            assert torch.equal(plan.write_plan_gpu, then.write_plan_gpu)
            assert torch.equal(plan.compress_plan_gpu, then.compress_plan_gpu)

        # A padding row still attends: the FP8 decode attention leaves a row that
        # has no query or no KV unwritten, and old memory becomes its logits.
        assert torch.equal(replayed.batch_id_per_q_token, requests.int())
        if graph in ("decode", "draft"):
            for name in ("swa", "csa", "hca"):
                assert (getattr(replayed, f"kv_indptr_{name}").diff() > 0).all()
