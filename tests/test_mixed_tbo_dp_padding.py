# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Mixed TBO uses local request rows, DP token padding, then parent draft state."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("requires GPU streams for the TBO workers", allow_module_level=True)

pytest.importorskip("aiter")

from atom.model_ops.attentions.deepseek_v4_attn import (
    AttentionMetaData_DSV4,
    DeepseekV4AttentionMetadataBuilder,
    _mixed_carrier,
)
from atom.model_ops.moe import pad_for_all_gather
from atom.utils.forward_context import (
    AttnState,
    Context,
    DPMetadata,
    ForwardContext,
    _forward_context_local,
    get_forward_context,
)
from atom.utils.tbo.ubatch_splitting import split_mixed_token_midpoint
from atom.utils.tbo.ubatch_wrapper import UBatchWrapper


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("query_width", [1, 4])
def test_unequal_dp_rows_keep_token_padding_and_restore_full_draft_state(
    monkeypatch, rank, query_width
):
    layouts = [([32], [query_width]), ([24, 24], [query_width] * 3)]
    splits = [
        split_mixed_token_midpoint(len(p) + len(d), len(p), sum(p), np.asarray(p + d))
        for p, d in layouts
    ]
    # The packed DP exchange supplies TOKEN counts, not a per-ubatch request max.
    per_ubatch = tuple(
        tuple(
            parts[i].token_slice.stop - parts[i].token_slice.start for parts in splits
        )
        for i in range(2)
    )
    maxima = tuple(max(rows) for rows in per_ubatch)
    prefill, decode = layouts[rank]
    device = torch.device("cuda", torch.cuda.current_device())

    def metadata(lengths, slots, state):
        return AttentionMetaData_DSV4(
            cu_seqlens_q=torch.tensor(
                [0, *np.cumsum(lengths)], device=device, dtype=torch.int32
            ),
            state_slot_out=torch.tensor(slots, device=device, dtype=torch.int32),
            max_seqlen_q=max(lengths),
            max_seqlen_k=128,
            has_cached=True,
            total_kv=128,
            state=state,
            swa_dest_rows=None,
        )

    pslots = list(range(10, 10 + len(prefill)))
    dslots = list(range(20, 20 + len(decode)))
    parent = _mixed_carrier(
        metadata(prefill, pslots, AttnState.PREFILL_PREFIX),
        metadata(decode, dslots, AttnState.DECODE),
        len(prefill),
        len(decode),
        sum(prefill),
        sum(decode),
        8,
    )
    published = torch.full((8,), -99, device=device, dtype=torch.int32)
    builder = DeepseekV4AttentionMetadataBuilder.__new__(
        DeepseekV4AttentionMetadataBuilder
    )
    builder.model_runner = SimpleNamespace(
        forward_vars={"v4_meta_state_slot_out": SimpleNamespace(gpu=published)}
    )

    def prefill_child(part):
        # Metadata is built before the worker contexts, as on a serving step.
        rs, ts = part.request_slice, part.token_slice
        rs = slice(rs.start, min(rs.stop, len(prefill)))
        cu = np.asarray([0, *np.cumsum(prefill)])
        lens = np.minimum(cu[rs.start + 1 : rs.stop + 1], ts.stop) - np.maximum(
            cu[rs.start : rs.stop], ts.start
        )
        return metadata(lens, pslots[rs], AttnState.PREFILL_PREFIX)

    first, last = splits[rank]
    parent.ubatches = [
        prefill_child(first),
        _mixed_carrier(
            prefill_child(last),
            parent.decode_attn_metadata,
            last.num_prefill_seqs,
            len(decode),
            last.num_prefill_tokens,
            sum(decode),
            last.running_bs,
        ),
    ]
    tokens = sum(prefill + decode)
    positions = torch.arange(tokens, device=device)
    ctx = ForwardContext(
        attn_metadata=parent,
        context=Context(
            positions=positions,
            is_prefill=True,
            scheduled_bs=len(prefill + decode),
            running_bs=8,
            scheduled_tokens=tokens,
            running_tokens=tokens,
            running_tokens_are_unified=False,
            running_tokens_across_dp=tuple(sum(p + d) for p, d in layouts),
        ),
        dp_metadata=DPMetadata(np.asarray([sum(p + d) for p, d in layouts])),
        ubatch_slices=splits[rank],
        ub_tokens_across_dp=per_ubatch,
    )
    observed = []

    class Model(torch.nn.Module):
        def forward(self, ids, positions):
            child = get_forward_context()
            i = int(child.context.ubatch_token_offset > 0)
            part = splits[rank][i]
            local_rows = part.request_slice.stop - part.request_slice.start
            assert child.context.running_bs == local_rows
            assert child.attn_metadata.state_slot_out.numel() == local_rows
            assert child.spec_decode_metadata is None
            padded, local_tokens = pad_for_all_gather(ids.float()[:, None], fill=0)
            assert padded.shape == (part.running_tokens, 1)
            assert child.context.running_tokens_across_dp == per_ubatch[i]
            assert child.dp_metadata.max_tokens_across_dp == maxima[i]
            observed.append((i, local_rows, padded.shape[0]))
            return padded[:local_tokens]

    wrapper = UBatchWrapper(Model(), builder, dp_gather_scatter=True)
    monkeypatch.setattr(_forward_context_local, "ctx", ctx, raising=False)
    for sentinel in (-99, -123):
        published.fill_(sentinel)
        observed.clear()
        result = wrapper(positions, positions)
        torch.testing.assert_close(result[:, 0], positions.float())
        assert len(observed) == 2
        assert get_forward_context() is ctx
        assert torch.all(published == sentinel)  # no draft publication in workers
        builder.publish_draft_state(get_forward_context().attn_metadata)
        assert published.tolist() == pslots + dslots + [0] * (8 - len(pslots + dslots))


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_aux_capture_uses_live_offsets(monkeypatch, compiled, mixed):
    from atom.spec_decode.drafter import Drafter
    from atom.utils import forward_context as fc

    context = SimpleNamespace(
        is_draft=False, ubatch_token_offset=0, ubatch_token_order=None
    )
    monkeypatch.setattr(
        fc._forward_context_local,
        "ctx",
        SimpleNamespace(context=context),
        raising=False,
    )
    buffer = torch.full((6, 2), -1.0, device="cuda")
    drafter = SimpleNamespace(
        config=SimpleNamespace(enable_mixed_prefill_decode=mixed, enable_tbo=True),
        _aux_buffers=[buffer],
    )
    hook = Drafter._make_aux_hook(drafter, 0, lambda output, module: output)

    def run(x):
        hook(None, (), x)
        return x + 1

    first = torch.ones(2, 2, device="cuda")
    if compiled:
        captured = []

        def backend(graph, args):
            captured.append((graph, args))
            return graph.forward

        torch.compile(run, fullgraph=True, backend=backend)(first)
        graph, args = captured[-1]

        def run(x):
            # The level >= 2 dispatcher reuses captured code without guards.
            return graph.forward(
                *[
                    x if isinstance(arg, torch.Tensor) and arg is first else arg
                    for arg in args
                ]
            )

    else:
        run(first)
    context.ubatch_token_offset = 3
    run(torch.full((2, 2), 2.0, device="cuda"))
    context.ubatch_token_order = torch.tensor([5, 2], device="cuda")
    run(torch.full((2, 2), 3.0, device="cuda"))
    context.is_draft = True
    run(torch.full((2, 2), 99.0, device="cuda"))
    assert buffer[:, 0].tolist() == [1, 1, 3, 2, 2, 3]
