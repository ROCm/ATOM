# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The TP ranks' LM head picks with a row's tiles side by side and one launch
after the all-gather (``ATOM_LM_HEAD_ARGMAX_TILE``,
``ATOM_LM_HEAD_ONE_LAUNCH_WINNER``): the ids `argmax_of_logits` gives without
them, i.e. ``torch.argmax`` over the whole vocabulary.

- CPU, the kernels and the TP group stood in by torch: which launch a row's tiles
  take, what the ranks gather, where the ids land, the start lines;
- on a GPU, or on the CPU under ``TRITON_INTERPRET=1``: the two kernels against
  ``torch.argmax`` and, for drawing rows, against `lm_head_draw_pack`'s picks.
"""

import logging
import os
import types

import pytest
import torch
from aiter_stub import atom_without_aiter
from conftest import gpu_stack_import

TP = 4
MAX_ID = 2147483647


@pytest.fixture
def mods():
    with atom_without_aiter() as load:
        yield types.SimpleNamespace(
            embed_head=load("atom.model_ops.embed_head"),
            lm_head_argmax=load("atom.model_ops.lm_head_argmax"),
        )


def _next_power_of_2(n: int) -> int:
    return 1 << (n - 1).bit_length()


@pytest.fixture
def host_triton(mods, monkeypatch):
    """The two size helpers `triton` answers on the host."""
    triton = types.SimpleNamespace(
        next_power_of_2=_next_power_of_2, cdiv=lambda a, b: -(-a // b)
    )
    monkeypatch.setattr(mods.lm_head_argmax, "triton", triton)
    monkeypatch.setattr(mods.embed_head, "triton", triton)


def _head(mods, rank: int, columns: int, tp: int = TP):
    cls = mods.embed_head.ParallelLMHead
    head = cls.__new__(cls)
    torch.nn.Module.__init__(head)
    head.tp_size = tp
    head.num_embeddings_per_partition = columns
    head.num_embeddings = tp * columns
    head.vocab_start_idx = rank * columns
    return head


def _tile_bests(logits, start, tile):
    """`lm_head_tile_bests` in torch: ``[tiles * N, 2]``, tile major."""
    bests = []
    for at in range(0, logits.shape[1], tile):
        value, idx = logits[:, at : at + tile].float().max(dim=-1)
        first = (logits[:, at : at + tile].float() == value[:, None]).int().argmax(-1)
        assert (first <= idx).all()
        bests.append(torch.stack([value, (first + at + start).float()], dim=-1))
    return torch.cat(bests)


def _winner_ids(gathered, out):
    """`lm_head_winner_ids` in torch."""
    pairs = gathered.view(-1, out.shape[0], 2)
    best = pairs[:, :, 0].max(dim=0).values
    ids = torch.where(pairs[:, :, 0] == best, pairs[:, :, 1].long(), MAX_ID)
    out.copy_(ids.min(dim=0).values)


def _full_logits(rows: int, columns: int, tile: int, tp: int = TP):
    """bf16 logits over the whole vocabulary whose first rows tie within a tile,
    across a rank's tiles, across ranks and throughout."""
    gen = torch.Generator().manual_seed(rows)
    full = torch.randn(rows, tp * columns, generator=gen).to(torch.bfloat16)
    top = full.max().item() + 1
    ties = [
        [5, 3],
        [tile + 2, tile - 1],
        [columns + 1, 3 * columns + 4],
        [tp * columns - 1],  # the last, ragged tile of the last rank
        [columns - 1, columns],  # the seam of two ranks
    ]
    for row, at in enumerate(ties[:rows]):
        full[row, at] = top
    if rows > 6:
        full[5] = float("-inf")
        full[6] = -1.0
        full[6, [columns + 2, 7]] = torch.tensor([0.0, -0.0]).to(torch.bfloat16)
    return full


class _Group:
    """The TP group: every rank's part, in rank order."""

    def __init__(self, parts):
        self.parts, self.sent = parts, []

    def all_gather(self, own, dim, use_custom):
        assert dim == 0
        self.sent.append(own)
        return torch.cat(self.parts)


@pytest.mark.parametrize("rows", [1, 8, 40, 72, 128])
@pytest.mark.parametrize("strided", [False, True])
def test_every_rank_writes_the_whole_vocabularys_argmax(
    mods, host_triton, monkeypatch, rows, strided
):
    """What each rank gathers is its own tiles' bests; the ids land in the
    caller's buffer, also where that is not contiguous."""
    eh, columns, tile = mods.embed_head, 100, 32
    monkeypatch.setenv("ATOM_LM_HEAD_ARGMAX_TILE", str(tile))
    full = _full_logits(rows, columns, tile)
    shards = full.split(columns, dim=1)
    parts = [_tile_bests(s, r * columns, tile) for r, s in enumerate(shards)]
    monkeypatch.setattr(
        eh, "lm_head_tile_bests", lambda x, start: _tile_bests(x, start, tile)
    )
    monkeypatch.setattr(eh, "lm_head_winner_ids", _winner_ids)
    for rank, shard in enumerate(shards):
        group = _Group(parts)
        monkeypatch.setattr(eh, "get_tp_group", lambda group=group: group)
        head = _head(mods, rank, columns)
        head.one_launch_winner = True
        store = torch.full((rows, 2), -1, dtype=torch.int32)
        out = store[:, 0] if strided else torch.empty(rows, dtype=torch.int32)
        got = head.argmax_of_logits(shard, out=out)
        assert got is out
        assert out.tolist() == full.float().argmax(dim=-1).tolist()
        assert not strided or (store[:, 1] == -1).all()
        assert torch.equal(group.sent[0], parts[rank]) and len(group.sent) == 1


def test_a_draw_takes_the_drawing_launch(mods, host_triton, monkeypatch):
    eh, columns, rows = mods.embed_head, 100, 3
    shard = torch.randn(rows, columns).to(torch.bfloat16)
    draw, seen = object(), []

    def draws(logits, start, draw, total):
        seen.append((start, draw, total))
        return _tile_bests(logits, start, 32)

    monkeypatch.setattr(eh, "lm_head_tile_draws", draws)
    monkeypatch.setattr(eh, "lm_head_winner_ids", _winner_ids)
    group = _Group([_tile_bests(shard, 2 * columns, 32)])
    monkeypatch.setattr(eh, "get_tp_group", lambda: group)
    head = _head(mods, 2, columns)
    head.one_launch_winner = True
    out = torch.empty(rows, dtype=torch.int32)
    head.argmax_of_logits(shard, out=out, draw=draw)
    assert seen == [(2 * columns, draw, TP * columns)]
    assert out.tolist() == (shard.float().argmax(dim=-1) + 2 * columns).tolist()


def test_off_every_launch_is_the_one_before(mods, host_triton, monkeypatch):
    """Without the switch: the packed bests, the all-gather, then the argmax and
    gather over the ranks; neither new launch is asked for."""
    eh, columns, rows = mods.embed_head, 100, 8
    full = _full_logits(rows, columns, 32)
    parts = [
        _tile_bests(s, r * columns, columns)
        for r, s in enumerate(full.split(columns, dim=1))
    ]
    monkeypatch.setattr(eh, "lm_head_argmax_pack", lambda logits, start: parts[1])
    monkeypatch.setattr(eh, "lm_head_tile_bests", None)
    monkeypatch.setattr(eh, "lm_head_winner_ids", None)
    monkeypatch.setattr(eh, "get_tp_group", lambda: _Group(parts))
    out = torch.empty(rows, dtype=torch.int32)
    head = _head(mods, 1, columns)
    head.argmax_of_logits(full[:, columns : 2 * columns], out=out)
    assert out.tolist() == full.float().argmax(dim=-1).tolist()


class _Kernel:
    """A `@triton.jit` function's launches: (grid, arguments, constants)."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        return lambda *args, **consts: self.launches.append((grid, args, consts))


@pytest.mark.parametrize(
    "tile, side_by_side, kernel, grid, block, warps",
    [
        ("0", False, "pack", (5,), 65536, 8),
        ("0", True, "pack", (5,), 65536, 8),  # one tile a row: the same launch
        ("8192", False, "pack", (5,), 8192, 8),
        ("8192", True, "tiles", (5, 7), 8192, 8),
        ("5000", True, "tiles", (5, 7), 8192, 8),  # rounded up
        ("1024", True, "tiles", (5, 49), 1024, 4),
        ("1048576", True, "pack", (5,), 65536, 8),  # never past the row
    ],
)
def test_the_launch_a_rows_tiles_take(
    mods, host_triton, monkeypatch, tile, side_by_side, kernel, grid, block, warps
):
    la, columns = mods.lm_head_argmax, 50016
    monkeypatch.setenv("ATOM_LM_HEAD_ARGMAX_TILE", tile)
    pack, tiles = _Kernel(), _Kernel()
    monkeypatch.setattr(la, "_lm_head_argmax_pack_kernel", pack)
    monkeypatch.setattr(la, "_lm_head_tile_bests_kernel", tiles)
    logits = torch.empty(5, columns, dtype=torch.bfloat16)
    got = la._pack(logits, columns, None, 0, side_by_side=side_by_side)
    launched, idle = (pack, tiles) if kernel == "pack" else (tiles, pack)
    ((at, args, consts),) = launched.launches
    assert at == grid and not idle.launches
    assert consts["BLOCK_M"] == block and consts["num_warps"] == warps
    assert consts["M"] == columns and not consts["DRAW"]
    assert args[1] is got and got.shape == (5 * (grid[1] if len(grid) > 1 else 1), 2)


@pytest.mark.parametrize(
    "tile, winner, lines",
    [
        ("0", "0", []),
        (
            "8192",
            "1",
            [
                "ATOM_LM_HEAD_ARGMAX_TILE armed: a row's 50016 logits in 7 tile(s) of 8192, side by side",
                "ATOM_LM_HEAD_ONE_LAUNCH_WINNER armed: the bests of 4 ranks to token ids in one launch",
            ],
        ),
        (
            "16384",
            "0",
            [
                "ATOM_LM_HEAD_ARGMAX_TILE armed: a row's 50016 logits in 4 tile(s) of 16384, one after another"
            ],
        ),
    ],
)
def test_the_start_says_what_is_on(
    mods, host_triton, monkeypatch, caplog, tile, winner, lines
):
    monkeypatch.setenv("ATOM_LM_HEAD_ARGMAX_TILE", tile)
    monkeypatch.setenv("ATOM_LM_HEAD_ONE_LAUNCH_WINNER", winner)
    head = _head(mods, 0, 50016)
    with caplog.at_level(logging.INFO, logger="atom"):
        head._arm_tp_picks()
    assert [r.getMessage() for r in caplog.records] == lines
    assert head.one_launch_winner is (winner == "1")


@pytest.mark.parametrize("tp", [1, 4])
def test_the_constructor_arms_the_switches_at_tp_above_1(
    mods, host_triton, monkeypatch, caplog, tp
):
    """``ParallelLMHead.__init__`` reads both switches where TP > 1, the path a
    server takes; at TP 1 the head keeps the picks of before and logs nothing."""
    eh = mods.embed_head
    group = types.SimpleNamespace(rank_in_group=0, world_size=tp)
    monkeypatch.setattr(eh, "get_tp_group", lambda: group)
    monkeypatch.setattr(eh, "get_dp_group", lambda: types.SimpleNamespace(world_size=1))
    monkeypatch.setenv("ATOM_LM_HEAD_ARGMAX_TILE", "8192")
    monkeypatch.setenv("ATOM_LM_HEAD_ONE_LAUNCH_WINNER", "1")
    with caplog.at_level(logging.INFO, logger="atom"):
        head = eh.ParallelLMHead(tp * 50016, 8)
    armed = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("ATOM_LM_HEAD_")
    ]
    assert head.one_launch_winner is (tp > 1)
    assert len(armed) == (2 if tp > 1 else 0)


# ---- the kernels ----------------------------------------------------------------

DEV = "cuda" if torch.cuda.is_available() else "cpu"
kernels = pytest.mark.skipif(
    DEV == "cpu" and os.environ.get("TRITON_INTERPRET") != "1",
    reason="needs a GPU, or TRITON_INTERPRET=1 to run on the CPU",
)
COLUMNS = 5000  # five tiles of 1024, the last one ragged


def _ids(la, full, monkeypatch, tile, draw=None):
    """The ids of the two launches over ``full``'s ranks."""
    monkeypatch.setenv("ATOM_LM_HEAD_ARGMAX_TILE", str(tile))
    rows, total = full.shape
    columns = total // TP
    bests = []
    for rank in range(TP):
        shard = full[:, rank * columns : (rank + 1) * columns].contiguous()
        if draw is None:
            bests.append(la.lm_head_tile_bests(shard, rank * columns))
        else:
            bests.append(la.lm_head_tile_draws(shard, rank * columns, draw, total))
    out = torch.full((rows,), -1, dtype=torch.int32, device=full.device)
    la.lm_head_winner_ids(torch.cat(bests), out)
    return out.tolist()


@kernels
@pytest.mark.parametrize("rows", [1, 8, 24, 40])
@pytest.mark.parametrize("tile", [1024, 4096, 8192])
def test_the_kernels_pick_torchs_argmax(monkeypatch, rows, tile):
    la = gpu_stack_import("atom.model_ops.lm_head_argmax")
    full = _full_logits(rows, COLUMNS, 1024).to(DEV)
    if DEV == "cpu":
        full = full.float()  # the interpreter's numpy has no bf16
    want = full.float().argmax(dim=-1).tolist()
    assert _ids(la, full, monkeypatch, tile) == want


@pytest.mark.skipif(DEV == "cpu", reason="the GPU's max skips a NaN, numpy's does not")
@pytest.mark.parametrize("tile", [1024, 8192])
def test_a_nan_wins_no_row_as_without_the_switches(monkeypatch, tile):
    la = gpu_stack_import("atom.model_ops.lm_head_argmax")
    full = torch.randn(4, TP * COLUMNS, device=DEV).to(torch.bfloat16)
    full[0, [3, COLUMNS + 9]] = float("nan")
    full[1, :1024] = float("nan")
    full[2, :COLUMNS] = float("nan")
    full[3] = float("nan")
    packed = [
        la.lm_head_argmax_pack(s.contiguous(), r * COLUMNS)
        for r, s in enumerate(full.split(COLUMNS, dim=1))
    ]
    pairs = torch.stack(packed)  # `_best_of_ranks`
    winner = pairs[:, :, 0].argmax(dim=0, keepdim=True)
    want = pairs[:, :, 1].gather(0, winner)[0].int().tolist()
    assert _ids(la, full, monkeypatch, tile) == want


@kernels
@pytest.mark.parametrize("tile", [1024, 4096])
def test_drawing_rows_pick_what_the_row_wide_launch_picks(monkeypatch, tile):
    """Greedy rows and rows of two temperatures in one step: the same ids."""
    la = gpu_stack_import("atom.model_ops.lm_head_argmax")
    rows, rq = 9, 3
    full = _full_logits(rows, COLUMNS, 1024).float().to(DEV)
    draw = types.SimpleNamespace(
        temperatures=torch.tensor([0.0, 0.7, 1.3], device=DEV),
        rq=rq,
        tag=torch.tensor([11], device=DEV),
        seed=5,
        greedy_t=1e-3,
    )
    monkeypatch.setenv("ATOM_LM_HEAD_ARGMAX_TILE", "0")
    packed = [
        la.lm_head_draw_pack(s.contiguous(), r * COLUMNS, draw, full.shape[1])
        for r, s in enumerate(full.split(COLUMNS, dim=1))
    ]
    pairs = torch.stack(packed)
    winner = pairs[:, :, 0].argmax(dim=0, keepdim=True)
    want = pairs[:, :, 1].gather(0, winner)[0].int().tolist()
    assert want[:rq] == full[:rq].argmax(dim=-1).tolist()
    assert want[rq:] != full[rq:].argmax(dim=-1).tolist()
    assert _ids(la, full, monkeypatch, tile, draw) == want
