# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import pytest
import torch
from aiter.ops.triton.utils import fast_launch

from atom.model_ops import embed_head, lm_head_argmax
from atom.model_ops.lm_head_argmax import (
    _argmax_gather_kernel,
    argmax_gather,
    lm_head_argmax_pack,
)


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
    """The TP pick in torch, past the all-gather: argmax over the ranks (the
    first maximum, so the lowest rank on a tie), then that rank's id, as
    int32."""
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
    """The TP group as `ParallelLMHead._best_of_ranks` sees it: its all-gather
    hands back every rank's pack, rank major."""

    def __init__(self, gathered: torch.Tensor):
        self.gathered = gathered

    def all_gather(self, packed, dim, use_custom):
        assert dim == 0 and self.gathered.shape[1:] == packed.shape[1:]
        return self.gathered


def _best_of_ranks(gathered, tp_size, out, monkeypatch) -> torch.Tensor:
    """`ParallelLMHead._best_of_ranks` at ``tp_size`` past a simulated
    all-gather of ``gathered`` (at TP 1, its one pack)."""
    head = embed_head.ParallelLMHead.__new__(embed_head.ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.tp_size = tp_size

    def tp_group():
        assert tp_size > 1, "TP 1 gathers nothing"
        return _GatheredGroup(gathered)

    monkeypatch.setattr(embed_head, "get_tp_group", tp_group)
    return head._best_of_ranks(gathered[: gathered.shape[0] // tp_size], out)


def _compiled(kernel) -> int:
    return sum(len(c[0]) for c in kernel.device_caches.values())


@pytest.mark.parametrize("tp_size", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [1, 5, 37, 200])
def test_best_of_ranks_is_the_argmax_of_the_full_logits(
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

    picked = _best_of_ranks(gathered, tp_size, out, monkeypatch)

    assert picked is out
    expected = logits.argmax(dim=-1).to(torch.int32)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        out, _torch_best_of_ranks(gathered, tp_size), atol=0, rtol=0
    )


@pytest.mark.parametrize("tp_size", [2, 8])
def test_best_of_ranks_ties_go_to_the_lowest_rank(tp_size, monkeypatch):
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

    _best_of_ranks(gathered, tp_size, out, monkeypatch)

    assert out.tolist() == [0, 1001, last * 1000 + 2, 3]
    assert out.tolist() == _torch_best_of_ranks(gathered, tp_size).tolist()


@pytest.mark.parametrize("tp_size", [2, 8])
def test_best_of_ranks_all_minus_inf_rows(tp_size, monkeypatch):
    """A row -inf on every rank takes rank 0's id, as argmax does; a row
    -inf on rank 0 alone takes the largest finite value's."""
    inf = float("inf")
    values = [[-inf, -inf if rank == 0 else float(rank)] for rank in range(tp_size)]
    ids = [[rank * 1000, rank * 1000 + 1] for rank in range(tp_size)]
    gathered = _gathered(values, ids)
    out = torch.empty(2, dtype=torch.int32, device="cuda")

    _best_of_ranks(gathered, tp_size, out, monkeypatch)

    assert out.tolist() == [0, (tp_size - 1) * 1000 + 1]
    assert out.tolist() == _torch_best_of_ranks(gathered, tp_size).tolist()


@pytest.mark.parametrize("tp_size", [1, 2])
def test_best_of_ranks_ids_up_to_two_to_the_24_are_exact(tp_size, monkeypatch):
    """The packed fp32 ids carry every id below 2^24 exactly into int32."""
    ids = [[(1 << 24) - 1, 3], [7, (1 << 24) - 2]][:tp_size]
    values = [[2.0, 1.0], [1.0, 2.0]][:tp_size]
    gathered = _gathered(values, ids)
    out = torch.empty(2, dtype=torch.int32, device="cuda")

    _best_of_ranks(gathered, tp_size, out, monkeypatch)

    expected = [(1 << 24) - 1, 3] if tp_size == 1 else [(1 << 24) - 1, (1 << 24) - 2]
    assert out.tolist() == expected


@pytest.mark.parametrize("tp_size", [1, 2])
def test_best_of_ranks_writes_a_strided_out(tp_size, monkeypatch):
    """`out` is any strided integer column: its neighbours stay as they are."""
    values = [[1.0, 4.0, 2.0], [3.0, 0.0, 2.0]][:tp_size]
    ids = [[10, 11, 12], [20, 21, 22]][:tp_size]
    gathered = _gathered(values, ids)
    block = torch.full((3, 3), -1, dtype=torch.int64, device="cuda")

    _best_of_ranks(gathered, tp_size, block[:, 1], monkeypatch)

    assert block[:, 1].tolist() == ([10, 11, 12] if tp_size == 1 else [20, 11, 12])
    assert (block[:, 0] == -1).all() and (block[:, 2] == -1).all()


def test_argmax_gather_launches_through_fast_launch_and_compiles_once():
    """The row count is not specialized, the launch shape does not follow it
    and the grid is an integer: a serving step with a new row count compiles
    nothing, and a launch whose key it has seen skips Triton's dispatch."""
    max_tokens = 2048
    out = torch.empty(max_tokens, dtype=torch.int32, device="cuda")
    gathered = torch.zeros(2 * max_tokens, 2, device="cuda")
    lm_head_argmax._argmax_gather_launch.clear()
    with fast_launch.recording() as first:
        argmax_gather(gathered[: 2 * 3].view(2, 3, 2), out[:3])
    assert [name for name, _ in first] == ["_argmax_gather_kernel"]
    compiled = _compiled(_argmax_gather_kernel)
    # 1, multiples of 16 and the rest: each a key of its own.
    for num_tokens in (1, 16, 17, 32, 64, 65, 128, 600, max_tokens):
        argmax_gather(
            gathered[: 2 * num_tokens].view(2, num_tokens, 2), out[:num_tokens]
        )
    with fast_launch.recording() as again:
        for num_tokens in (5, 48, 63, 129, 1000):
            argmax_gather(
                gathered[: 2 * num_tokens].view(2, num_tokens, 2), out[:num_tokens]
            )
    torch.cuda.synchronize()
    assert again == []
    assert _compiled(_argmax_gather_kernel) == compiled
