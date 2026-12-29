# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4 on the SGLang plugin: a graph replayed for fewer requests than it
holds. The rest are padding: they run their tokens on state slot 0, which a live
request holds, and may write nothing through it.

The metadata is built on CPU over SGLang's own replay view; the module skips
without SGLang (the bridge imports it)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

pytest.importorskip("sglang", reason="the replay view is SGLang 0.5.23's")

from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    build_replay_fb_view,
)

from atom.model_ops import v4_kernels
from atom.model_ops.attentions.pool_layout.v4_pool_geometry import (
    CSA_RATIO,
    DENSE_RATIO,
    HCA_RATIO,
)
from atom.plugin.sglang import deepseek_v4_bridge as bridge
from atom.plugin.sglang.attention_backend.deepseek_v4_backend import (
    ATOMDeepseekV4BackendForSgl,
)
from atom.plugin.vllm import deepseek_v4_ops

PAGE = bridge.ATOM_DEEPSEEK_V4_BLOCK_SIZE
GRAPH_BS = 4
SEQ_LEN = 1024
# graph -> (tokens a request, the layer classes of its proxy pool)
GRAPHS = {
    "decode": (1, [DENSE_RATIO, CSA_RATIO, HCA_RATIO]),
    "draft": (1, [DENSE_RATIO]),
    "target_verify": (4, [DENSE_RATIO, CSA_RATIO, HCA_RATIO]),
    "draft_extend": (4, [DENSE_RATIO]),
}


def _replay_view(graph, live_bs):
    """The batch SGLang replays ``graph`` on for ``live_bs`` live requests: its
    buffers padded to the graph's batch, a padding request's rows at position 0."""
    q, _ = GRAPHS[graph]
    live, total = live_bs * q, GRAPH_BS * q
    positions = torch.zeros(total, dtype=torch.int64)
    positions[:live] = (SEQ_LEN - q + torch.arange(q)).repeat(live_bs)
    is_live = torch.arange(GRAPH_BS) < live_bs
    seq_lens = torch.where(is_live, SEQ_LEN, q).to(torch.int32)
    buffers = SimpleNamespace(
        input_ids=torch.zeros(total, dtype=torch.int64),
        positions=positions,
        req_pool_indices=torch.arange(GRAPH_BS) * is_live,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        out_cache_loc=torch.zeros(total, dtype=torch.int64),
        mamba_track_indices=None,
    )
    raw_out_cache_loc = torch.zeros(live, dtype=torch.int64)
    spec_info = SimpleNamespace(num_tokens_per_req=q)
    if graph == "draft":
        # `EAGLEDraftCudaGraphRunner.execute`: the batch itself, padded.
        padded = {k: v for k, v in vars(buffers).items() if k != "input_ids"}
        return SimpleNamespace(
            **padded,
            batch_size=GRAPH_BS,
            forward_mode=ForwardMode.DECODE if live_bs else ForwardMode.IDLE,
            num_padding=GRAPH_BS - live_bs,
        )
    if graph == "draft_extend":
        # `EAGLEDraftExtendCudaGraphRunner.execute`'s `fb_view`, whose raw
        # `out_cache_loc` alone tells the live requests, padded by the backend.
        view = SimpleNamespace(
            batch_size=GRAPH_BS,
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            spec_info=spec_info,
            out_cache_loc=raw_out_cache_loc,
        )
        pad = ATOMDeepseekV4BackendForSgl._build_draft_extend_replay_metadata_view
        return pad(None, view, SimpleNamespace(buffers=buffers))
    mode = ForwardMode.DECODE if graph == "decode" else ForwardMode.TARGET_VERIFY
    raw = MagicMock(
        forward_mode=mode if live_bs else ForwardMode.IDLE,
        seq_lens_sum=None,
        out_cache_loc=raw_out_cache_loc,
        spec_info=spec_info,
        lora_ids=None,
    )
    return build_replay_fb_view(
        forward_batch=raw,
        buffers=buffers,
        bs=GRAPH_BS,
        raw_bs=live_bs,
        num_tokens=total,
        global_num_tokens_cpu=None,
        seq_len_fill_value=SEQ_LEN,
        capture_forward_mode=mode,
        is_encoder_decoder=False,
    )


def _metadata_builder(monkeypatch, graph):
    """``build(live_bs)``: the metadata of ``graph`` replayed for that many."""
    # Triton index writers: the proxy pool is on the CPU.
    for module, name in (
        (v4_kernels, "write_v4_paged_prefill_indices"),
        (v4_kernels, "write_v4_paged_decode_indices"),
        (deepseek_v4_ops, "write_v4_decode_hca_compress_tail"),
    ):
        monkeypatch.setattr(module, name, lambda **kwargs: None)
    ratios = GRAPHS[graph][1]
    pool = bridge.ATOMDeepSeekV4ProxyKVPool(
        max_num_reqs=GRAPH_BS,
        num_req_slots=GRAPH_BS,
        swa_size=8,
        c4_size=64 if CSA_RATIO in ratios else 0,
        c128_size=3 if HCA_RATIO in ratios else 0,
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
        view = _replay_view(graph, live_bs)
        return builder(
            view,
            view.positions,
            proxy_pool=pool,
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        )

    return build


@pytest.mark.parametrize("live_bs", [GRAPH_BS, 3, 0], ids=["full", "padded", "idle"])
@pytest.mark.parametrize("graph", GRAPHS)
def test_a_graph_s_padding_requests_write_nothing(monkeypatch, graph, live_bs):
    """The map a graph's window write reads is -1 on the padding rows and the
    compress plans have no row for them, in the tensors the capture recorded."""
    q, _ = GRAPHS[graph]
    build = _metadata_builder(monkeypatch, graph)
    recorded, replayed = build(GRAPH_BS), build(live_bs)
    requests = torch.arange(GRAPH_BS).repeat_interleave(q)
    masked = requests.masked_fill(requests >= live_bs, -1).tolist()
    # A decode's own write is fused and reads the map its index kernels read.
    is_decode = graph in ("decode", "draft")
    field = "batch_id_per_q_token" if is_decode else "swa_batch_ids"

    assert getattr(replayed, field).tolist() == masked
    for plan in replayed.compress_plans.values():
        # A row's first two columns: its token and its request, -1 for no row.
        tokens = plan.write_plan_gpu[:, 0]
        assert tokens[tokens >= 0].tolist() == list(range(live_bs * q))
        assert (plan.compress_plan_gpu[:, 1] < live_bs).all()
    # A graph reads what it recorded by address.
    assert getattr(recorded, field).tolist() == masked
    for ratio, plan in recorded.compress_plans.items():
        now = replayed.compress_plans[ratio]
        assert torch.equal(plan.write_plan_gpu, now.write_plan_gpu)
        assert torch.equal(plan.compress_plan_gpu, now.compress_plan_gpu)

    if is_decode:
        # A padding row attends nothing, so its unwritten indices go unread.
        for name in ("swa", "csa", "hca"):
            lengths = getattr(replayed, f"kv_indptr_{name}").diff()
            assert (lengths[:live_bs] > 0).all() and not lengths[live_bs:].any()
    else:
        # The index writer indexes by this one and tests for no -1.
        assert replayed.batch_id_per_q_token.tolist() == requests.tolist()
