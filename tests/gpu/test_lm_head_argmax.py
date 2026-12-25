# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import pytest
import torch

from atom.model_ops import embed_head
from atom.model_ops.dspark_markov_argmax import _argmax_gather_kernel, argmax_gather
from atom.model_ops.lm_head_argmax import lm_head_argmax_pack


def _reference(logits: torch.Tensor, vocab_start_idx: int) -> torch.Tensor:
    max_val, local_idx = logits.max(dim=-1)
    return torch.stack([max_val.float(), (local_idx + vocab_start_idx).float()], dim=-1)


@pytest.mark.parametrize("rows", [1, 7, 15])
def test_small_batches_match_torch(rows):
    """Batches below the old cutoff execute the fused Triton path."""
    torch.manual_seed(rows)
    logits = torch.randn((rows, 8192), dtype=torch.bfloat16, device="cuda")
    vocab_start_idx = 32000

    actual = lm_head_argmax_pack(logits, vocab_start_idx)
    expected = _reference(logits, vocab_start_idx)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_ties_choose_lowest_global_index():
    logits = torch.tensor(
        [[1.0, 3.0, 3.0, 2.0], [5.0, 5.0, 4.0, 5.0]],
        dtype=torch.float32,
        device="cuda",
    )
    vocab_start_idx = 128

    actual = lm_head_argmax_pack(logits, vocab_start_idx)
    expected = _reference(logits, vocab_start_idx)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_vocab_larger_than_one_block_is_fused():
    block_size = 131072
    logits = torch.zeros((2, block_size + 17), dtype=torch.float32, device="cuda")
    logits[0, 4] = 3.0
    logits[0, block_size + 5] = 4.0
    logits[1, 9] = 5.0
    logits[1, block_size + 1] = 5.0
    vocab_start_idx = 32000

    actual = lm_head_argmax_pack(logits, vocab_start_idx)
    expected = _reference(logits, vocab_start_idx)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _torch_best_of_ranks(gathered: torch.Tensor, tp_size: int) -> torch.Tensor:
    """`ParallelLMHead._best_of_ranks` past its all-gather: argmax over the
    ranks (the first maximum, so the lowest rank on a tie), then that rank's
    id, as int32."""
    gathered = gathered.view(tp_size, -1, 2)
    winner = gathered[:, :, 0].argmax(dim=0)
    return gathered[:, :, 1].gather(0, winner.unsqueeze(0)).squeeze(0).to(torch.int32)


def _gathered(values, ids) -> torch.Tensor:
    """The all-gathered packs [tp_size * num_tokens, 2], rank major, from
    per-rank lists of row values and ids."""
    vals = torch.tensor(values, dtype=torch.float32).reshape(-1)
    idxs = torch.tensor(ids, dtype=torch.float32).reshape(-1)
    return torch.stack([vals, idxs], dim=-1).cuda()


class _GatheredGroup:
    """The TP group as `ParallelLMHead._ids_of_ranks` sees it: its all-gather
    hands back every rank's pack, rank major."""

    def __init__(self, gathered: torch.Tensor):
        self.gathered = gathered

    def all_gather(self, packed, dim, use_custom):
        assert dim == 0 and self.gathered.shape[1:] == packed.shape[1:]
        return self.gathered


def _ids_of_ranks(gathered, tp_size, out, monkeypatch) -> torch.Tensor:
    """`ParallelLMHead._ids_of_ranks` at ``tp_size`` past a simulated
    all-gather of ``gathered``; the eager `_best_of_ranks` fallback fails the
    test, so the ids come from `argmax_gather`."""
    head = embed_head.ParallelLMHead.__new__(embed_head.ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.tp_size = tp_size

    def fallback(packed):
        raise AssertionError("_ids_of_ranks fell back to _best_of_ranks")

    head._best_of_ranks = fallback
    monkeypatch.setattr(embed_head, "get_tp_group", lambda: _GatheredGroup(gathered))
    return head._ids_of_ranks(gathered[: gathered.shape[0] // tp_size], out)


def _compiled(kernel) -> int:
    return sum(len(c[0]) for c in kernel.device_caches.values())


@pytest.mark.parametrize("tp_size", [2, 8])
@pytest.mark.parametrize("num_tokens", [1, 5, 37, 200])
def test_ids_of_ranks_is_the_argmax_of_the_full_logits(
    tp_size, num_tokens, monkeypatch
):
    """Each rank packs its vocab shard, as at TP > 1; the pick over the
    gathered packs is the argmax of the whole row. Few distinct values, so
    most rows tie across ranks and within them."""
    torch.manual_seed(tp_size * 100 + num_tokens)
    shard_size = 64
    logits = torch.randint(
        0, 4, (num_tokens, tp_size * shard_size), device="cuda"
    ).float()
    packs = [
        lm_head_argmax_pack(
            logits[:, rank * shard_size : (rank + 1) * shard_size].contiguous(),
            rank * shard_size,
        )
        for rank in range(tp_size)
    ]
    gathered = torch.cat(packs, dim=0)
    out = torch.full((num_tokens,), -7, dtype=torch.int32, device="cuda")

    picked = _ids_of_ranks(gathered, tp_size, out, monkeypatch)

    assert picked is out
    expected = logits.argmax(dim=-1).to(torch.int32)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        out, _torch_best_of_ranks(gathered, tp_size), atol=0, rtol=0
    )


@pytest.mark.parametrize("tp_size", [2, 8])
def test_ids_of_ranks_ties_go_to_the_lowest_rank(tp_size, monkeypatch):
    last = tp_size - 1
    # Row 0: every rank ties. Row 1: ranks 1 and the last tie above the rest.
    # Row 2: the last rank alone is largest. Row 3: rank 0 alone is largest.
    values = [
        [5.0, 1.0 if rank not in (1, last) else 9.0, 0.0, 0.0 if rank else 3.0]
        for rank in range(tp_size)
    ]
    for rank in range(tp_size):
        values[rank][2] = 8.0 if rank == last else -2.0
    ids = [[rank * 1000 + row for row in range(4)] for rank in range(tp_size)]
    gathered = _gathered(values, ids)
    out = torch.empty(4, dtype=torch.int32, device="cuda")

    _ids_of_ranks(gathered, tp_size, out, monkeypatch)

    assert out.tolist() == [0, 1001, last * 1000 + 2, 3]
    assert out.tolist() == _torch_best_of_ranks(gathered, tp_size).tolist()


@pytest.mark.parametrize("tp_size", [2, 8])
def test_ids_of_ranks_all_minus_inf_rows(tp_size, monkeypatch):
    """A row -inf on every rank takes rank 0's id, as argmax does; a row
    -inf on rank 0 alone takes the largest finite value's."""
    inf = float("inf")
    values = [[-inf, -inf if rank == 0 else float(rank)] for rank in range(tp_size)]
    ids = [[rank * 1000, rank * 1000 + 1] for rank in range(tp_size)]
    gathered = _gathered(values, ids)
    out = torch.empty(2, dtype=torch.int32, device="cuda")

    _ids_of_ranks(gathered, tp_size, out, monkeypatch)

    assert out.tolist() == [0, (tp_size - 1) * 1000 + 1]
    assert out.tolist() == _torch_best_of_ranks(gathered, tp_size).tolist()


def test_ids_of_ranks_ids_up_to_two_to_the_24_are_exact(monkeypatch):
    """The packed fp32 ids carry every id below 2^24 exactly into int32."""
    ids = [[(1 << 24) - 1, 3], [7, (1 << 24) - 2]]
    gathered = _gathered([[2.0, 1.0], [1.0, 2.0]], ids)
    out = torch.empty(2, dtype=torch.int32, device="cuda")

    _ids_of_ranks(gathered, 2, out, monkeypatch)

    assert out.tolist() == [(1 << 24) - 1, (1 << 24) - 2]


def test_argmax_gather_compiles_once_for_every_row_count():
    """The row count is not specialized and the launch shape does not follow
    it: a serving step with a new one compiles nothing."""
    max_tokens = 2048
    out = torch.empty(max_tokens, dtype=torch.int32, device="cuda")
    gathered = torch.zeros(2 * max_tokens, 2, device="cuda")
    argmax_gather(gathered[: 2 * 3].view(2, 3, 2), out[:3])
    compiled = _compiled(_argmax_gather_kernel)
    for num_tokens in (1, 16, 17, 32, 64, 65, 128, 600, max_tokens):
        argmax_gather(
            gathered[: 2 * num_tokens].view(2, num_tokens, 2), out[:num_tokens]
        )
    torch.cuda.synchronize()
    assert _compiled(_argmax_gather_kernel) == compiled
