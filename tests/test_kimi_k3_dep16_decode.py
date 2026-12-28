# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One Kimi-K3.1 decode instance over two nodes (each `-tp 8 -dp 2
--data-parallel-size-local 1 --enable-dp-attention --enable-expert-parallel
--all2all-backend none`: 16 TP1 ranks, EP16), pinned on CPU: what ATOM hands a
routed-expert operator installed as `experts.forward_impl`
(plugin_poc's `pp_models/kimi_k3/moe_internode.py`), and what must stay on a node."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs
from torch import nn

from atom.config import KVEventsConfig, ParallelConfig
from atom.model_engine import engine_core_mgr
from atom.model_engine.arg_utils import EngineArgs
from atom.model_ops.fused_moe.expert_layout import determine_expert_map
from atom.utils.arg_parser import FlexibleArgumentParser
from atom.utils.forward_context import ForwardMode
from atom.utils.region_graph import TokenGraph

with atom_under_stubs() as load:
    moe = load("atom.model_ops.moe")
    embed_head = load("atom.model_ops.embed_head")
    dispatch = load("atom.model_ops.module_dispatch_ops")
    k3 = load("atom.models.kimi_k3.model")

COORDINATOR = "192.0.2.1"  # an address for documentation, RFC 5737
NUM_EXPERTS, VOCAB_SIZE = 896, 163840
CAPACITY = 128  # rows a rank of the operator
NUM_DRAFT_TOKENS = 6
SEATS = CAPACITY // (NUM_DRAFT_TOKENS + 1)
HIDDEN, LATENT = 8, 4


@pytest.fixture(autouse=True)
def _no_dp_env(monkeypatch):
    for name in ("SIZE", "SIZE_LOCAL", "RANK", "RANK_LOCAL", "MASTER_IP"):
        monkeypatch.delenv(f"ATOM_DP_{name}", raising=False)
    for name in ("MASTER_PORT", "BASE_PORT", "LM_HEAD_MODE", "DRAFT_ARGMAX"):
        monkeypatch.delenv(f"ATOM_DP_{name}", raising=False)


# ------------------------------------------------------- ranks and experts


@pytest.mark.parametrize("node_rank", [0, 1])
def test_each_node_owns_eight_ranks_and_their_experts(node_rank):
    config = SimpleNamespace(
        parallel_config=ParallelConfig(
            data_parallel_size=2,
            data_parallel_size_local=1,
            data_parallel_rank=node_rank,
            data_parallel_master_ip=COORDINATOR,
            data_parallel_base_port=30100,
        ),
        tensor_parallel_size=8,
        enable_dp_attention=True,
        pipeline_parallel_size=1,
        fake_eplb=False,
        kv_events_config=KVEventsConfig(),
    )
    ranks = engine_core_mgr.layout_engines(config)
    assert ranks == [(8 * node_rank + gpu, gpu) for gpu in range(8)]
    parallel = config.parallel_config
    assert (parallel.data_parallel_size, parallel.data_parallel_size_local) == (16, 8)
    assert config.tensor_parallel_size == 1
    for rank, _ in ranks:
        num_local, expert_map = determine_expert_map(16, rank, NUM_EXPERTS)
        owned = torch.nonzero(expert_map >= 0).flatten().tolist()
        assert num_local == 56 and owned == list(range(56 * rank, 56 * rank + 56))
        # slot s of the rank's tensors holds expert 56 * rank + s
        assert expert_map[owned].tolist() == list(range(56))


def _launch(node_rank):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    return EngineArgs.from_cli_args(
        parser.parse_args(
            [
                *("--model", "Kimi-K3.1-Pro", "-tp", "8", "--enable-dp-attention"),
                *("--enable-expert-parallel", "--all2all-backend", "none"),
                *("--dp-load-balance", "least_requests", "-dp", "2"),
                *("--data-parallel-size-local", "1"),
                *("--data-parallel-rank", str(node_rank)),
                *("--data-parallel-master-ip", COORDINATOR),
                *("--data-parallel-master-port", "29700"),
                *("--data-parallel-base-port", "30100"),
                *("--max-num-seqs", str(SEATS)),
                *("--max-num-batched-tokens", str(CAPACITY)),
                *("--kv_cache_dtype", "fp8", "--index-cache-dtype", "fp8"),
                *("--block-size", "128", "--cudagraph-mode", "FULL"),
            ]
        )
    )._get_engine_kwargs()


@pytest.mark.parametrize("node_rank", [0, 1])
def test_the_launch_line_parses(monkeypatch, node_rank):
    monkeypatch.delenv("ATOM_DSV41_A8W4_ATTN", raising=False)
    kwargs = _launch(node_rank)
    assert kwargs["enable_dp_attention"] and kwargs["enable_expert_parallel"]
    assert kwargs["moe_all2all_backend"] == "none"
    assert kwargs["moe_backend"] == "standard"
    parallel = kwargs["parallel_config"]
    assert parallel.data_parallel_rank == node_rank and parallel.is_multinode_dp


# ----------------------------------------------- the call an operator takes


def test_the_moe_op_calls_the_layers_own_forward_impl(monkeypatch):
    """`moe_forward` looks the layer up and calls its `forward_impl`, so one set
    on the instance serves compiled, eager and captured steps alike."""
    layer = SimpleNamespace(forward_impl=lambda *args: ("operator", *args))
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"experts": layer})
    )
    monkeypatch.setattr(moe, "get_current_atom_config", lambda: config)
    assert moe.moe_forward("rows", "logits", "experts") == (
        "operator",
        "rows",
        "logits",
    )
    parameters = inspect.signature(moe.FusedMoE.forward_impl).parameters
    assert list(parameters)[:3] == ["self", "hidden_states", "router_logits"]
    assert parameters["out"].default is None


def test_without_an_all2all_kernel_the_rows_are_gathered_over_ranks(monkeypatch):
    """The path an operator replaces, and the one a step above it keeps."""
    monkeypatch.setattr(
        moe,
        "get_current_atom_config",
        lambda: SimpleNamespace(enable_dp_attention=True),
    )
    parallel = moe.FusedMoEParallelConfig(
        tp_size=1,
        dp_size=16,
        ep_size=16,
        tp_rank=0,
        dp_rank=9,
        ep_rank=9,
        use_ep=True,
        local_ep_size=8,
        requested_all2all_backend="none",
    )
    assert parallel.selected_all2all_backend is None
    layer = SimpleNamespace(
        dp_size=16,
        moe_parallel_config=parallel,
        quant_method=SimpleNamespace(takes_views=True),
        sp_mega_moe=None,
    )
    layer.gathers_dp_rows = moe.FusedMoE.gathers_dp_rows.fget(layer)
    assert layer.gathers_dp_rows
    # so the caller hands dense rows, which an operator reads from data_ptr()
    assert not moe.FusedMoE.takes_views.fget(layer)


class _Experts:
    takes_views = False

    def __init__(self):
        self.calls = []

    def __call__(self, hidden_states, router_logits, out=None):
        self.calls.append((hidden_states, router_logits, out))
        return hidden_states + 1


class _MLP:
    def __call__(self, hidden_states):
        return hidden_states * 2

    def act_and_down_proj(self, gate_up, out=None):
        return gate_up * 2


def _moe_block(**attributes):
    """KimiSparseMoeBlock at attention TP1, its projections replaced."""
    block = k3.KimiSparseMoeBlock.__new__(k3.KimiSparseMoeBlock)
    nn.Module.__init__(block)
    vars(block).update(
        {
            "prefix": "moe",
            "tp_size": 1,
            "use_latent_moe": True,
            "gate": lambda x: x[:, :2],
            "routed_expert_down_proj": lambda x: x[:, :LATENT],
            "routed_expert_up_proj": lambda x: torch.cat([x, x], dim=-1),
            "routed_expert_norm": None,
            "experts": _Experts(),
            "shared_experts": _MLP(),
            "front_proj": None,
            "alt_stream": object(),
            "_experts_take_views": None,
            "_use_dual_stream": False,
            "_front_via_op": False,
            "_defer_shared_add": True,
            "_dual_stream_token_threshold": 0,
            "_dual_stream_decode_token_threshold": 0,
            **attributes,
        }
    )
    return block


def test_the_block_makes_one_routed_call_on_its_latent_rows():
    x = torch.arange(3.0 * HIDDEN).view(3, HIDDEN)
    block = _moe_block()
    routed, shared = block.forward(x)
    ((rows, logits, out),) = block.experts.calls
    assert torch.equal(rows, x[:, :LATENT]) and torch.equal(logits, x[:, :2])
    assert out is None  # its output is the whole routed sum: no reduction follows
    assert torch.equal(routed, torch.cat([rows + 1, rows + 1], dim=-1))
    assert torch.equal(shared, x * 2)  # unsummed, for the next residual mix


def test_a_zero_row_bound_keeps_the_shared_experts_off_the_side_stream(monkeypatch):
    """An operator that holds every CU until its peers' rows arrive sets the
    bound to 0: the opaque op then never forks, and still merges the front."""
    context = SimpleNamespace(is_prefill=False)
    monkeypatch.setattr(
        dispatch,
        "get_forward_context",
        lambda: SimpleNamespace(context=context, in_hipgraph=False),
    )
    monkeypatch.setattr(dispatch, "plugin_graph_is_piecewise", lambda: False)
    monkeypatch.setattr(dispatch, "graph_records_single_stream", lambda: False)
    x = torch.arange(2.0 * HIDDEN).view(2, HIDDEN).to(torch.bfloat16)
    front = _Front()
    block = _moe_block(_use_dual_stream=True, front_proj=front)
    for rows in (1, 63, CAPACITY):
        assert not dispatch._dual_stream_is_active(block, rows)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"moe": block})
    )
    monkeypatch.setattr(dispatch, "get_current_atom_config", lambda: config)
    _, shared = dispatch.maybe_dual_stream_split_forward(x, "moe")
    ((rows, _, _),) = block.experts.calls
    assert front.calls == 1 and rows.is_contiguous()
    assert torch.equal(shared, x * 2)
    # with the bound ATOM sets from its default threshold it would fork
    vars(block)["_dual_stream_decode_token_threshold"] = 256
    assert dispatch._dual_stream_is_active(block, 63)


class _Front:
    """MergedBF16Linears: one GEMM's columns as (gate_up, router, latent) views."""

    def __init__(self):
        self.merged_weight, self.calls = object(), 0

    def __call__(self, x):
        self.calls += 1
        merged = torch.cat([x, x[:, :2], x[:, :LATENT]], dim=-1)
        return merged.split([HIDDEN, 2, LATENT], dim=-1)


# --------------------------------------------------------- rows of a step


def _decide_group(monkeypatch, ranks):
    """Every rank's `ForwardMode.decide`; a rank is (tokens, requests, prefill)."""
    monkeypatch.setattr(
        TokenGraph, "captured_sizes", staticmethod(lambda phase=None: ())
    )
    modes, tables = [], []
    for me, (tokens, seqs, prefill) in enumerate(ranks):

        def all_gather(out, sent, group=None, me=me):
            for rank, (t, s, p) in enumerate(ranks):
                row = sent.clone()
                row[:5] = torch.tensor([t, s, int(p), 0, 0], dtype=row.dtype)
                out[rank].copy_(sent if rank == me else row)

        monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
        table = np.zeros(16, dtype=np.int32)
        modes.append(
            ForwardMode.decide(
                batch=SimpleNamespace(
                    has_prefill=prefill,
                    total_tokens_num=tokens,
                    total_seqs_num=seqs,
                    final_prefill_requests=lambda: 0,
                ),
                dp_size=16,
                dp_group=object(),
                enforce_eager=False,
                step_needs_eager=False,
                capture_sizes=np.arange(1, SEATS + 1, dtype=np.int32),
                is_block_drafter=True,
                tbo_on=False,
                local_tbo=(False, False, 0, 0),
                max_seqlen_q=NUM_DRAFT_TOKENS + 1,
                running_tokens_per_dp_rank=table,
            )
        )
        tables.append(table.tolist())
    return modes, tables


def _decoding(requests):
    return [(n * (NUM_DRAFT_TOKENS + 1), n, False) for n in requests]


def test_every_rank_reads_the_same_group_rows(monkeypatch):
    # 8 or 9 requests a rank, one with 10, one idle: a decode at the busiest rank's rows
    modes, _ = _decide_group(monkeypatch, _decoding([9, 8] * 7 + [10, 0]))
    assert {(m.running_bs, m.running_tokens) for m in modes} == {(10, 70)}
    assert all(m.running_tokens_are_unified and m.use_cudagraph for m in modes)
    # every seat taken stays within the operator
    modes, _ = _decide_group(monkeypatch, _decoding([SEATS] * 16))
    assert {m.running_tokens for m in modes} == {126}
    # a rank prefills: every rank runs its own rows, an idle one a single padding row,
    # and every rank holds the same table
    step = [(CAPACITY, 1, True), *_decoding([9] * 14), (0, 0, False)]
    modes, tables = _decide_group(monkeypatch, step)
    assert not any(m.running_tokens_are_unified for m in modes)
    assert [m.running_tokens for m in modes] == [CAPACITY] + [63] * 14 + [1]
    assert all(table == tables[0] for table in tables)
    assert tables[0] == [m.running_tokens for m in modes]


# ------------------------------------------------- heads that stay on a rank


def test_the_vocab_heads_stay_rank_local(monkeypatch):
    """The DP-sharded heads all-gather over the DP group on AITER's custom
    kernel, which does not leave a node; K3's vocab divides by 16, so without
    these two switches both of them would run."""
    dp_group = SimpleNamespace(world_size=16, rank_in_group=9)
    monkeypatch.setattr(embed_head, "get_dp_group", lambda: dp_group)
    assert embed_head.dp_shards_vocab(1, VOCAB_SIZE)
    monkeypatch.setenv("ATOM_DP_LM_HEAD_MODE", "default")
    assert not embed_head.dp_shards_vocab(1, VOCAB_SIZE)

    head = SimpleNamespace(
        _can_use_dp_sharded_argmax=lambda context: True,
        _dp_sharded_logits=lambda x, mode: x[:, 0] + 100,
        local_logits=lambda x: x,
        argmax_of_logits=lambda logits, out: out.copy_(logits.argmax(-1)),
    )
    forward = SimpleNamespace(context=None)
    monkeypatch.setattr(embed_head, "get_forward_context", lambda: forward)
    x, argmax = torch.eye(3), embed_head.ParallelLMHead.compute_argmax_token
    out = embed_head.empty_token_ids(x)
    assert argmax(head, x, out=out).tolist() == [101, 100, 100]  # the default
    monkeypatch.setenv("ATOM_DP_DRAFT_ARGMAX", "0")
    assert argmax(head, x, out=out).tolist() == [0, 1, 2]
