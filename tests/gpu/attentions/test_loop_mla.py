# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A looped layer's second cycle on the GPU: the slots it reads, and its
attention over two KV rows against a plain softmax."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter import get_mla_metadata_info_v1
from aiter.ops.triton.utils.types import e4m3_dtype

from atom.model_ops.attention_mla import MLAAttention
from atom.model_ops.attentions.backends import PERSISTENT_WORK_BUFFERS
from atom.model_ops.attentions.loop_layout import LoopLayout, second_cycle_row_lengths
from atom.model_ops.attentions.loop_mla import _INDPTR, LoopMLAMetadataBuilder
from atom.model_ops.attentions.sparse_mla_head_groups import (
    sparse_prefill_kv_granularity,
)
from atom.model_ops.attentions.window_append import append_window_slots
from atom.utils.forward_context import AttentionMetaData

DEVICE = "cuda"
RANK, ROPE = 512, 64


def _case(lengths, q_len, topk, window, block_size, bank_blocks, pad_rows=0):
    """`q_len` query rows of each request ending at `lengths` tokens (a prefill
    chunk or a verify), a random top-k each, and the slots a second cycle must
    read, by plain Python."""
    rng = np.random.default_rng(0)
    blocks = -(-max(lengths) // block_size)
    # Drawn from the whole bank, so a large one is addressed at its far end.
    table = rng.choice(bank_blocks, size=(len(lengths), blocks), replace=False)
    table[0, 0] = bank_blocks - 1
    bank_rows = bank_blocks * block_size
    positions, requests, selected, expected = [], [], [], []
    for request, length in enumerate(lengths):
        for position in range(length - q_len, length):
            seen = np.arange(position + 1)
            chosen = rng.permutation(seen)[:topk]
            slots = table[request, seen // block_size] * block_size + seen % block_size
            positions.append(position)
            requests.append(request)
            selected.append(slots[chosen])
            expected.append(
                np.concatenate([slots[chosen], bank_rows + slots[-window:]])
            )
    ends = np.array(positions) + 1
    rows = len(ends) + pad_rows
    first = np.zeros(rows + 1, dtype=np.int32)
    second = np.zeros(rows + 1, dtype=np.int32)
    first[1 : len(ends) + 1] = np.cumsum(np.minimum(ends, topk))
    second[1 : len(ends) + 1] = np.cumsum(second_cycle_row_lengths(ends, topk, window))
    first[len(ends) + 1 :] = first[len(ends)]
    second[len(ends) + 1 :] = second[len(ends)]

    def gpu(values, dtype=torch.int32):
        return torch.as_tensor(np.asarray(values), dtype=dtype, device=DEVICE)

    selection = torch.full((rows * topk,), -7, dtype=torch.int32, device=DEVICE)
    packed = gpu(np.concatenate(selected))
    selection[: packed.numel()] = packed
    out = torch.full((rows * (topk + window),), -9, dtype=torch.int32, device=DEVICE)
    append_window_slots(
        selection,
        gpu(first),
        gpu(positions + [0] * pad_rows, torch.int64),
        None if q_len == 1 else gpu(requests + [-1] * pad_rows),
        # Wider than any request, as the runner's is.
        torch.nn.functional.pad(gpu(table), (0, 3)),
        out,
        gpu(second),
        rows=rows,
        topk=topk,
        window=window,
        block_size=block_size,
        bank_rows=bank_rows,
    )
    return SimpleNamespace(
        rows=rows,
        ends=ends,
        out=out,
        indptr=second,
        expected=expected,
        bank_rows=bank_rows,
    )


@pytest.mark.parametrize("q_len", [1, 4])
@pytest.mark.parametrize("block_size", [16, 64])
def test_a_row_reads_its_selection_then_its_window(block_size, q_len):
    # Shorter than, at and past the window; past the top-k.
    case = _case([5, 128, 129, 700, 3001], q_len, 2048, 128, block_size, 1000, 2)

    want = torch.as_tensor(np.concatenate(case.expected), dtype=torch.int32)
    assert case.indptr[-1] == want.numel()
    assert torch.equal(case.out[: want.numel()].cpu(), want)
    # Nothing past the CSR's end, a padding row's included.
    assert (case.out[want.numel() :] == -9).all()


@pytest.mark.parametrize("kv_dtype", ["fp8", "bf16"])
@pytest.mark.parametrize(
    "phase, lengths, q_len, bank_blocks",
    [
        ("decode", [1, 90, 128, 1000, 2048, 5000], 1, 600),
        ("verify", [6, 90, 131, 2050, 5000], 4, 600),
        ("prefill", [300, 2300], 300, 600),
        # Either dtype's second row starts past 4 GiB.
        ("decode", [1, 90, 1000, 5000], 1, 130_000),
    ],
    ids=["decode", "verify", "prefill", "decode_past_4gib"],
)
@pytest.mark.parametrize("heads", [8, 16])
def test_the_second_cycle_attends_to_both_rows_under_one_softmax(
    heads, phase, lengths, q_len, bank_blocks, kv_dtype
):
    topk, window = 2048, 128
    pad_rows = 0 if phase == "prefill" else 3
    case = _case(lengths, q_len, topk, window, 64, bank_blocks, pad_rows)
    dtype = e4m3_dtype if kv_dtype == "fp8" else torch.bfloat16
    q_scale, kv_scale = (0.25, 0.5) if kv_dtype == "fp8" else (1.0, 1.0)
    kernel_heads = max(heads, 16)
    torch.manual_seed(1)
    dim = RANK + ROPE
    q = torch.zeros(case.rows, kernel_heads, dim, device=DEVICE)
    q[:, :heads] = torch.randn(case.rows, heads, dim, device=DEVICE)
    q = (q / q_scale).to(dtype)
    # Random where a row is read; the rest would only dilute the check if read.
    kv = torch.full((2 * case.bank_rows, 1, dim), 9.0, dtype=dtype, device=DEVICE)
    read = torch.as_tensor(np.unique(np.concatenate(case.expected)), device=DEVICE)
    kv[read] = (torch.randn(len(read), 1, dim, device=DEVICE) / kv_scale).to(dtype)

    builder = LoopMLAMetadataBuilder.__new__(LoopMLAMetadataBuilder)
    builder.padded_num_attention_heads = kernel_heads
    builder.dtype_q = builder.dtype_kv = dtype
    builder.index_topk = topk
    builder.loop = LoopLayout(1, 1, 1, window, (0,))
    builder._second_cycle_slots = [case.out]
    work_phase = "prefill" if phase == "prefill" else "decode"
    sizes = get_mla_metadata_info_v1(
        case.rows, 1, kernel_heads, dtype, dtype, is_sparse=True, fast_mode=True
    )
    ones = torch.ones(case.rows, dtype=torch.int32, device=DEVICE)
    per_row = torch.arange(case.rows + 1, dtype=torch.int32, device=DEVICE)
    builder.model_runner = SimpleNamespace(
        forward_vars={
            _INDPTR: SimpleNamespace(
                gpu=torch.as_tensor(case.indptr, device=DEVICE), np=case.indptr
            ),
            "sparse_kv_last_page_lens": SimpleNamespace(gpu=ones),
            "sparse_cu_seqlens_q": SimpleNamespace(gpu=per_row),
        }
        | {
            f"second_cycle_{work_phase}_{name}": torch.empty(
                size, dtype=kind, device=DEVICE
            )
            for name, (size, kind) in zip(PERSISTENT_WORK_BUFFERS, sizes, strict=True)
        }
    )
    step = AttentionMetaData(
        cu_seqlens_q=per_row,
        max_seqlen_q=q_len if phase == "verify" else 1,
        sparse_cu_seqlens_q=per_row,
        sparse_kv_last_page_lens=ones,
    )
    if phase == "prefill":
        builder._finish_second_cycle(
            step,
            phase="prefill",
            rows=case.rows,
            planned_rows=case.rows,
            cu_seqlens_q=per_row,
            plan_prefix="sparse_prefill_",
            kv_granularity=sparse_prefill_kv_granularity(dtype, dtype, topk + window),
        )
    else:
        builder._finish_second_cycle_decode(
            step, case.rows, len(case.ends), step.max_seqlen_q
        )

    layer = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(layer)
    vars(layer).update(
        num_heads=heads,
        head_pad=kernel_heads - heads,
        padded_num_heads=kernel_heads,
        kv_lora_rank=RANK,
        qk_rope_head_dim=ROPE,
        dcp_world_size=1,
        dtype=torch.bfloat16,
        scale=dim**-0.5,
        use_seg_mla=False,
        use_triton_mla=False,
        kv_shuffled=False,
        is_sparse_mla=True,
        kv_cache_dtype=kv_dtype,
        sparse_prefill_head_groups=None,
        dcp_sparse_prefill_nonps=False,
        dcp_sparse_prefill_persistent=False,
        kv_cache_block_size=64,
        _q_scale=torch.tensor([q_scale], device=DEVICE) if q_scale != 1 else None,
        _k_scale=torch.tensor([kv_scale], device=DEVICE) if kv_scale != 1 else None,
    )
    # One TP rank's heads run persistent; asking needs the distributed groups.
    layer.decode_is_persistent = lambda: True
    # What the kernel leaves in the latent, before the v-up and o_proj.
    layer._v_up_proj_and_o_proj = lambda latent: latent
    attend = layer._forward_prefill_mla if phase == "prefill" else layer._forward_decode
    got = attend(q, kv, step.second_cycle[0], q_prepadded=True)

    # The FP8 kernel's own error, 1-2% over one KV row as over two; a BF16 row
    # is where a wrong slot shows.
    bound = 0.03 if kv_dtype == "fp8" else 0.004
    for row, slots in enumerate(case.expected):
        keys = kv[torch.as_tensor(slots, device=DEVICE), 0].float() * kv_scale
        query = q[row, :heads].float() * q_scale
        want = torch.softmax(query @ keys.T * layer.scale, dim=-1) @ keys[:, :RANK]
        error = ((got[row, :heads].float() - want).norm() / want.norm()).item()
        assert error < bound, f"row {row} ({case.ends[row]} tokens): {error}"
