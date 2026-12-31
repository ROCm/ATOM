# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4 on the SGLang plugin: a graph replayed for fewer requests than it
holds. The rest are padding: they run their tokens on state slot 0, which a live
request may hold, and may write nothing through it.

On CPU, SGLang and AITER are stand-ins. That SGLang's own replay view names the
live requests this way is `plugin/test_sglang_deepseek_v4_graph_padding.py`'s."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs, stubbed_external_modules

from atom.model_ops.attentions.pool_layout.v4_pool_geometry import (
    CSA_RATIO,
    DENSE_RATIO,
    HCA_RATIO,
)

BLOCK_SIZE = 128
BATCH_SIZE = 4
SEQ_LEN = 1024
# graph -> (num_tokens_per_req, the compress ratios of its proxy pool's layers)
GRAPHS = {
    "decode": (1, [DENSE_RATIO, CSA_RATIO, HCA_RATIO]),
    "draft": (1, [DENSE_RATIO]),
    "target_verify": (4, [DENSE_RATIO, CSA_RATIO, HCA_RATIO]),
    "draft_extend": (4, [DENSE_RATIO]),
}


@pytest.fixture(scope="module")
def load():
    with stubbed_external_modules(prefixes=("sglang",)), atom_under_stubs() as load:
        yield load


@pytest.fixture
def bridge(load):
    return load("atom.plugin.sglang.deepseek_v4_bridge")


def _forward_mode(is_idle=False, is_draft_extend=False):
    return SimpleNamespace(
        is_idle=lambda: is_idle,
        is_draft_extend=lambda include_v2=False: is_draft_extend,
    )


@pytest.mark.parametrize(
    "fields, live_bs",
    [
        ({}, BATCH_SIZE),
        ({"num_padding": 1}, 3),
        ({"out_cache_loc": torch.zeros(3 * 2)}, 3),
        ({"num_padding": 2, "out_cache_loc": torch.zeros(3 * 2)}, 2),
        ({"actual_forward_mode": _forward_mode(is_idle=True)}, 0),
    ],
)
def test_live_requests_of_a_replay_view(bridge, fields, live_bs):
    view = SimpleNamespace(
        batch_size=BATCH_SIZE, forward_mode=_forward_mode(), out_cache_loc=None
    )
    vars(view).update(fields)
    assert bridge.graph_live_requests(view, tokens_per_req=2) == live_bs


def _replay_view(load, graph, live_bs, batch_size, num_tokens_per_req):
    """What ``graph`` is replayed on for ``live_bs`` live requests: its buffers
    padded to the graph's batch, a padding request's tokens at position 0."""
    live_tokens = live_bs * num_tokens_per_req
    num_tokens = batch_size * num_tokens_per_req
    positions = torch.zeros(num_tokens, dtype=torch.int64)
    start_pos = SEQ_LEN - num_tokens_per_req
    positions[:live_tokens] = torch.arange(start_pos, SEQ_LEN).repeat(live_bs)
    is_live = torch.arange(batch_size) < live_bs
    seq_lens = torch.where(is_live, SEQ_LEN, num_tokens_per_req).to(torch.int32)
    padded = {
        "positions": positions,
        "req_pool_indices": torch.arange(batch_size) * is_live,
        "seq_lens": seq_lens,
        "seq_lens_cpu": seq_lens,
        "out_cache_loc": torch.zeros(num_tokens, dtype=torch.int64),
    }
    view = SimpleNamespace(
        batch_size=batch_size,
        forward_mode=_forward_mode(is_draft_extend=graph == "draft_extend"),
        spec_info=SimpleNamespace(num_tokens_per_req=num_tokens_per_req),
        out_cache_loc=torch.zeros(live_tokens, dtype=torch.int64),
    )
    if graph == "draft_extend":
        # Its raw `out_cache_loc` alone tells the live requests; the backend pads.
        module = load("atom.plugin.sglang.attention_backend.deepseek_v4_backend")
        backend = module.ATOMDeepseekV4BackendForSgl
        runner = SimpleNamespace(buffers=SimpleNamespace(**padded))
        return backend._build_draft_extend_replay_metadata_view(None, view, runner)
    view.num_padding = batch_size - live_bs
    view.actual_forward_mode = _forward_mode(is_idle=not live_bs)
    if graph != "draft":  # The draft's is padded with the rest.
        del padded["out_cache_loc"]
    vars(view).update(padded)
    return view


@pytest.fixture(params=GRAPHS)
def graph(request):
    return request.param


@pytest.fixture
def build(monkeypatch, load, bridge, graph):
    """``build(live_bs)``: the metadata of ``graph`` replayed for that many. The
    pool, and so the buffers, take a graph of twice the requests too."""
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
    graph_tokens_per_req, compress_ratios = GRAPHS[graph]
    num_slots = 2 * BATCH_SIZE
    proxy_pool = bridge.ATOMDeepSeekV4ProxyKVPool(
        max_num_reqs=num_slots,
        num_req_slots=num_slots,
        swa_size=8,
        c4_size=64 if CSA_RATIO in compress_ratios else 0,
        c128_size=3 if HCA_RATIO in compress_ratios else 0,
        c4_state_pool_size=0,
        c128_state_pool_size=0,
        page_size=256,
        swa_page_size=256,
        dtype=torch.bfloat16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        indexer_head_dim=8,
        layer_num=len(compress_ratios),
        compression_ratios=compress_ratios,
        device="cpu",
    )
    proxy_pool._atom_v4_index_topk = 4
    # Request i's first KV block is i.
    req_to_token = torch.arange(num_slots * BLOCK_SIZE).reshape(num_slots, BLOCK_SIZE)
    kind = "decode" if graph in ("decode", "draft") else "verify"
    builder = getattr(bridge, f"build_atom_v4_{kind}_graph_metadata_from_sglang")

    def build(live_bs, batch_size=BATCH_SIZE, num_tokens_per_req=graph_tokens_per_req):
        view = _replay_view(load, graph, live_bs, batch_size, num_tokens_per_req)
        return builder(
            view,
            view.positions,
            proxy_pool=proxy_pool,
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        )

    return build


def test_a_graph_s_padding_requests_write_nothing(monkeypatch, load, build, graph):
    """The map a graph's window write reads is -1 on the padding tokens and the
    compress plans have no row for them, in the tensors the capture recorded."""
    uploads = []
    buffer_class = load("atom.utils").CpuGpuBuffer.func
    upload = buffer_class.copy_to_gpu

    def copy_to_gpu(self, n=None):
        uploads.append(self.gpu.data_ptr())
        return upload(self, n)

    monkeypatch.setattr(buffer_class, "copy_to_gpu", copy_to_gpu)
    num_tokens_per_req, _ = GRAPHS[graph]
    batch_ids = torch.arange(BATCH_SIZE).repeat_interleave(num_tokens_per_req)
    recorded = build(BATCH_SIZE)
    swa_batch_ids = recorded.swa_batch_ids
    # Live requests of a replay, and whether its map differs from the last one's.
    for live_bs, is_changed in (
        (4, False),
        (3, True),
        (3, False),
        (0, True),
        (4, True),
    ):
        uploads.clear()
        replayed = build(live_bs)

        assert torch.equal(replayed.swa_batch_ids, -(batch_ids >= live_bs).int())
        # A graph reads what it recorded by address.
        assert torch.equal(swa_batch_ids, replayed.swa_batch_ids)
        assert (swa_batch_ids.data_ptr() in uploads) == is_changed
        for compress_ratio, plan in replayed.compress_plans.items():
            # A row's first two columns: its token and its request, -1 for no row.
            tokens = plan.write_plan_gpu[:, 0]
            live_tokens = live_bs * num_tokens_per_req
            assert tokens[tokens >= 0].tolist() == list(range(live_tokens))
            assert (plan.compress_plan_gpu[:, 1] < live_bs).all()
            recorded_plan = recorded.compress_plans[compress_ratio]
            assert torch.equal(plan.write_plan_gpu, recorded_plan.write_plan_gpu)
            assert torch.equal(plan.compress_plan_gpu, recorded_plan.compress_plan_gpu)

        # A padding row still attends: the FP8 decode attention leaves a row that
        # has no query or no KV unwritten, and old memory becomes its logits.
        assert torch.equal(replayed.batch_id_per_q_token, batch_ids.int())
        if graph in ("decode", "draft"):
            for name in ("swa", "csa", "hca"):
                assert (getattr(replayed, f"kv_indptr_{name}").diff() > 0).all()


@pytest.mark.parametrize(
    "graph, num_tokens_per_req",
    [("decode", 2), ("target_verify", 4)],
    indirect=["graph"],
)
def test_the_write_map_follows_the_graph(build, num_tokens_per_req):
    """Graphs of other sizes share the buffers. The first two have as many tokens
    and live requests, but not tokens a request; the last two as many live tokens."""
    buffers = set()
    for batch_size, live_bs, tokens_per_req in (
        (4, 3, num_tokens_per_req),
        (8, 3, num_tokens_per_req // 2),
        (4, 4, num_tokens_per_req),
        (2, 2, num_tokens_per_req),
        (4, 2, num_tokens_per_req),
    ):
        swa_batch_ids = build(live_bs, batch_size, tokens_per_req).swa_batch_ids
        per_request = [0] * live_bs + [-1] * (batch_size - live_bs)
        expected = torch.tensor(per_request).repeat_interleave(tokens_per_req)
        assert torch.equal(swa_batch_ids, expected.int())
        buffers.add(swa_batch_ids.data_ptr())
    assert len(buffers) == 1


def test_a_repeated_write_map_is_not_built(monkeypatch, bridge):
    held = SimpleNamespace(gpu=torch.arange(4))
    bufs = SimpleNamespace(swa_batch_ids=held, staged_swa_batch_ids=(4, 3))
    monkeypatch.setattr(bridge, "np", None)
    assert bridge._stage_swa_batch_ids(bufs, 4, 3).data_ptr() == held.gpu.data_ptr()


@pytest.mark.parametrize("kv_fp8", [False, True], ids=["bf16", "fp8"])
def test_a_fused_draft_extend_write_reads_the_write_map(load, kv_fp8):
    """Its metadata names no destination rows today, so `swa_write` does the write;
    with them it is fused, and the padding is masked in the same map."""
    module = load("atom.plugin.sglang.models.deepseek_v4_attention")
    attn = SimpleNamespace(compress_ratio=DENSE_RATIO, kv_fp8=kv_fp8)
    metadata = SimpleNamespace(
        batch_id_per_q_token=torch.arange(BATCH_SIZE),
        swa_batch_ids=torch.tensor([0, 0, 0, -1]),
    )
    assert module._draft_extend_fused_swa_kwargs(attn, metadata) is None
    metadata.swa_dest_rows = {DENSE_RATIO: torch.arange(BATCH_SIZE)}
    kwargs = module._draft_extend_fused_swa_kwargs(attn, metadata)
    assert kwargs["batch_id_per_q_token"] is metadata.swa_batch_ids
