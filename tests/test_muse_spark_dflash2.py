# SPDX-License-Identifier: MIT
from types import SimpleNamespace

import pytest
import torch
from conftest import gpu_stack_import


def test_muse_draft_config():
    from atom.config import SpeculativeConfig

    config = SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        model_type="qwen3",
        dflash_config={
            "target_layer_ids": [1, 16, 30, 44, 59],
            "mask_token_id": 200002,
        },
    )
    SpeculativeConfig.hf_config_override(config)
    assert config.dspark_with_draft
    assert config.dspark_target_layer_ids == [1, 16, 30, 44, 59]
    assert config.dspark_noise_token_id == 200002


def test_draft_block_allocates_an_anchor_and_seven_proposal_rows():
    cls = gpu_stack_import("atom.spec_decode.dspark_proposer").DSparkProposer
    proposer = cls.__new__(cls)
    proposer.device = torch.device("cpu")
    proposer.mtp_k = 7
    proposer.config = SimpleNamespace(max_num_seqs=2)
    proposer.model = SimpleNamespace(block_rows=8, block_attention_is_mla=False)
    proposer._init_draft_block_buffers()
    assert proposer._blk_positions.shape == (2, 8)
    assert proposer._blk_slots.shape == (16,)
    assert proposer._blk_offsets.tolist() == list(range(1, 9))
    assert proposer._blk_cu_seqlens_q.tolist() == [0, 8, 16]
    assert proposer.mtp_k == 7


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_paged_window_and_bidirectional_block():
    attention = gpu_stack_import("atom.model_ops.attentions.dflash2").block_attention
    device = "cuda"
    torch.manual_seed(273)
    lengths, rows, hq, hk, d, page, window = [0, 15, 32, 41], 8, 16, 2, 128, 16, 19
    b = len(lengths)
    opts = {"device": device, "dtype": torch.bfloat16}
    q = torch.randn(b * rows, hq, d, **opts)
    kv = torch.randn(b * rows, 2, hk, d, **opts)
    k, v = kv.unbind(1)
    table = torch.randperm(b * 3, device=device).reshape(b, 3).int()
    kc = torch.randn(b * 3, page, hk, d, **opts)
    vc = torch.randn_like(kc)
    positions = torch.tensor(lengths, device=device)[:, None] + torch.arange(
        rows, device=device
    )
    got = attention(q, k, v, kc, vc, positions.flatten(), table, rows, window)
    reference = []
    for i, length in enumerate(lengths):
        block = slice(i * rows, (i + 1) * rows)
        keys = torch.cat([kc[table[i].long()].flatten(0, 1)[:length], k[block]])
        values = torch.cat([vc[table[i].long()].flatten(0, 1)[:length], v[block]])
        keys, values = [
            t.float().repeat_interleave(hq // hk, 1) for t in (keys, values)
        ]
        scores = torch.einsum("qhd,khd->qhk", q[block].float(), keys) * d**-0.5
        visible = (
            torch.arange(length + rows, device=device)[None, :]
            > positions[i, :, None] - window
        )
        prob = scores.masked_fill(~visible[:, None], -torch.inf).softmax(-1)
        reference.append(torch.einsum("qhk,khd->qhd", prob, values))
    torch.testing.assert_close(
        got.float(), torch.cat(reference), atol=0.012, rtol=0.012
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("side", [0, 1])
def test_two_tap_blocks_do_not_mix_requests(side):
    model = gpu_stack_import("atom.models.muse_spark_dflash2")
    torch.manual_seed(64)
    n, t, h, group = 24, 8, 128, 16
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    x = torch.randn(n, h, **opts)
    base = torch.randn(2, 2, h, **opts)
    delta = torch.randn(n, 2, 2, h // group, **opts)
    conv = SimpleNamespace(rows=t, group=group, base_kernel=base)
    got = model.GroupedConv.apply_side(conv, x, delta.view(n, -1), side)
    previous = x.roll(1, 0)
    previous[::t] = 0
    weights = base[side].float() + delta[:, side].float().repeat_interleave(group, -1)
    ref = weights[:, 0] * x.float() + weights[:, 1] * previous.float()
    torch.testing.assert_close(got.float(), ref, rtol=0.004, atol=0.004)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_selector_starts_at_anchor_and_walks_seven_slots(dtype):
    selector = gpu_stack_import("atom.models.muse_spark_dflash2").CandidateSelector
    torch.manual_seed(94)
    b, n, rank, k, vocab = 3, 7, 8, 4, 32
    hidden = torch.randn(b, n, rank, device="cuda", dtype=dtype)
    anchor = torch.tensor([11, 17, 29], device="cuda")
    ids = torch.randint(vocab, (b, n, k), dtype=torch.int32, device="cuda")
    unary = torch.randn(b, n, k, device="cuda")
    selector_data = SimpleNamespace(
        predecessor_codebook=torch.randn(vocab, rank, device="cuda", dtype=dtype),
        successor_codebook=torch.randn(vocab, rank, device="cuda", dtype=dtype),
        hidden_projection=torch.nn.Identity(),
    )
    got = selector.forward(selector_data, hidden, anchor, ids, unary)
    pred = torch.cat([anchor[:, None, None].expand(-1, 1, k), ids[:, :-1]], 1)
    scores = (
        torch.einsum(
            "bspr,bscr->bspc",
            selector_data.predecessor_codebook[pred] * hidden[:, :, None],
            selector_data.successor_codebook[ids],
        )
        + unary[:, :, None]
    )
    expected = torch.empty_like(got)
    for i in range(b):
        parent = 0
        for step in range(n):
            parent = scores[i, step, parent].argmax().item()
            expected[i, step] = ids[i, step, parent]
    torch.testing.assert_close(got, expected)
