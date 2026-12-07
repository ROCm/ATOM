# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A DP step on which this rank scheduled no request.

The rank still forwards its running rows for its peers' collectives, the LM
head included (in a prefill, on one padding row); `postprocess` then cuts the
logits to its zero scheduled rows and samples nothing, handing back only the
previous step's deferred output.

The runner module is imported against AITER/Triton stand-ins on a CPU job, so
the wiring runs there too; nothing here touches a GPU.
"""

import types

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_ops.attentions.token_layout.batch_ids import build_query_layout

mod = None  # bound by `_runner_module` for the whole file


@pytest.fixture(scope="module", autouse=True)
def _runner_module():
    """The real runner module; AITER and Triton are stood in for on a CPU job."""
    global mod
    with atom_without_aiter() as load:
        mod = load("atom.model_engine.model_runner")
        yield mod


@pytest.mark.parametrize("running_bs,running_tokens", [(1, 1), (4, 2), (8, 32)])
def test_query_layout_without_a_request_is_all_padding(running_bs, running_tokens):
    cu = np.full(running_bs + 1, 7, dtype=np.int32)
    batch_ids = np.full(running_tokens, 7, dtype=np.int32)

    build_query_layout(
        np.zeros(0, dtype=np.int32),
        running_bs,
        running_tokens,
        cu_seqlens_q=cu,
        batch_ids=batch_ids,
    )

    # Every request is zero long and every token belongs to none.
    assert cu.tolist() == [0] * (running_bs + 1)
    assert batch_ids.tolist() == [-1] * running_tokens


def test_postprocess_samples_nothing_without_a_request(monkeypatch):
    ctx = types.SimpleNamespace(scheduled_bs=0, is_prefill=False)
    fc = types.SimpleNamespace(context=ctx, spec_decode_metadata=None)
    monkeypatch.setattr(mod, "get_forward_context", lambda: fc)
    monkeypatch.setattr(
        mod, "get_tp_group", lambda: types.SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(mod, "pcp_is_enabled", lambda: False)
    monkeypatch.setattr(mod, "sp_is_enabled", lambda: False)
    runner = object.__new__(mod.ModelRunner)
    runner._return_routed_experts = False
    runner._routed_experts_capturer = None
    runner.structured_output = None
    runner.device = torch.device("cpu")
    runner.sampler = lambda logits, *args, **kwargs: logits.argmax(-1)
    runner._served = None
    runner._settle_outputs = None
    runner.forward_done_event = types.SimpleNamespace(record=lambda stream=None: None)
    sampled = {}
    runner.tokenID_processor = types.SimpleNamespace(
        is_deferred_out=False,
        prev_batch=None,
        zero_spec_counts=torch.zeros(8, dtype=torch.int32),
        prepare_sampled_ids=lambda b, ids, *a, **k: (
            sampled.update(ids=ids) or ({}, {}, None)
        ),
    )
    batch = types.SimpleNamespace(
        total_seqs_num=0,
        total_tokens_num=0,
        req_ids=[],
        return_logprobs=[],
        any_logprobs=False,
        required_channel=None,
        structured_requests=None,
        num_spec_step=0,
    )

    out = runner.postprocess(
        batch=batch,
        # The running rows the LM head emitted; none of them is scheduled.
        lm_head_output=mod.LmHeadOutput(None, torch.zeros(2, 8)),
        temperatures=torch.ones(0),
        top_ks=None,
        top_ps=None,
        all_greedy=True,
        hidden_states=torch.zeros(0, 8),
    )

    assert sampled["ids"].numel() == 0
    assert out.num_rejected.tolist() == []


@pytest.mark.parametrize(
    "lengths,running_bs,expected",
    [
        ((3, 2), 4, [2, 4]),  # padding requests past the scheduled two
        ((), 2, [0]),  # an idle DP rank: one padding row
    ],
)
def test_prefill_head_projects_the_scheduled_requests_last_tokens(
    monkeypatch, lengths, running_bs, expected
):
    """One row per scheduled request, its last token, out of the running
    tokens the head gets; a rank with no request projects one padding row."""
    from atom.distributed import ulysses_sp
    from atom.model_ops import embed_head
    from atom.utils.forward_context import AttentionMetaData

    scheduled = sum(lengths)
    running_tokens = scheduled + 2
    cu = torch.zeros(running_bs + 1, dtype=torch.int32)
    cu[1 : len(lengths) + 1] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)
    cu[len(lengths) + 1 :] = scheduled
    context = types.SimpleNamespace(
        is_prefill=True, is_draft=False, scheduled_bs=len(lengths)
    )
    fc = types.SimpleNamespace(
        context=context, attn_metadata=AttentionMetaData(cu_seqlens_q=cu)
    )
    head = embed_head.ParallelLMHead.__new__(embed_head.ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.tp_size = 1
    head.weight = torch.nn.Parameter(torch.empty(1), requires_grad=False)
    head.bias = None
    monkeypatch.setattr(ulysses_sp, "sp_is_enabled", lambda: False)
    monkeypatch.setattr(embed_head, "sp_is_enabled", lambda: False)
    monkeypatch.setattr(embed_head, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(embed_head, "get_forward_context", lambda: fc)
    monkeypatch.setattr(head, "_can_use_dp_sharded_head", lambda _ctx: False)
    monkeypatch.setattr(head, "local_logits", lambda x: x)
    hidden = torch.arange(running_tokens, dtype=torch.float32).unsqueeze(-1)

    rows = head(hidden)

    assert rows.squeeze(-1).tolist() == expected


@pytest.mark.parametrize("all_greedy", [True, False])
def test_sampler_launches_no_kernel_without_a_row(monkeypatch, all_greedy):
    from atom.model_ops import sampler

    for kernel in (
        "topk_select",
        "softmax",
        "mixed_sample_outer_exponential",
        "fused_mixed_sample",
    ):
        monkeypatch.setattr(
            sampler, kernel, lambda *_, **__: pytest.fail("kernel launched")
        )

    sampled = sampler.Sampler()(torch.zeros(0, 8), torch.ones(0), all_greedy=all_greedy)

    assert sampled.dtype == torch.int32 and sampled.shape == (0,)
