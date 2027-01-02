# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The indexer CP scorer's length-proportional deal (ATOM_M3_CP_DEAL) without a
GPU: what the host model promises, the device function's own source, run lane by
lane on an integer stand-in, against that model, and the way from the env to the
launch. The scores themselves: tests/test_minimax_m3_cp_score_flydsl.py."""

import contextlib
import importlib.util
import logging
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from tests.aiter_stub import atom_under_stubs

OPS = Path(__file__).resolve().parents[2] / "atom" / "model_ops" / "minimax_m3"
WAVE, WAVES, PAGE, WINDOW, WORLD = 32, 4, 128, 64, 4


class Lanes:
    """32-bit ints of every lane of every workgroup, [workgroups, lanes], with
    FlyDSL's rules: wrap-around, unsigned where an operand is, a Python int taken
    as the other operand's type."""

    def __init__(self, bits, signed=True):
        if isinstance(bits, Lanes):
            bits = bits.bits
        self.bits = np.asarray(bits, dtype=np.int64) & 0xFFFFFFFF
        self.signed = signed

    @property
    def value(self):
        return self.bits - ((self.bits >> 31) << 32) if self.signed else self.bits

    def _pair(self, other):
        if not isinstance(other, Lanes):
            return self, Lanes(other, self.signed), self.signed
        signed = self.signed and other.signed
        return Lanes(self, signed), Lanes(other, signed), signed

    def _arith(self, other, op):
        a, b, signed = self._pair(other)
        return Lanes(op(a.value, b.value), signed)

    def _compare(self, other, op):
        a, b, _ = self._pair(other)
        return Flags(op(a.value, b.value))

    __add__ = __radd__ = lambda s, o: s._arith(o, np.add)
    __sub__ = lambda s, o: s._arith(o, np.subtract)
    __mul__ = __rmul__ = lambda s, o: s._arith(o, np.multiply)
    __and__ = lambda s, o: s._arith(o, np.bitwise_and)
    __floordiv__ = lambda s, o: s._arith(o, np.floor_divide)
    __mod__ = lambda s, o: s._arith(o, np.mod)
    __lt__ = lambda s, o: s._compare(o, np.less)
    __le__ = lambda s, o: s._compare(o, np.less_equal)
    __gt__ = lambda s, o: s._compare(o, np.greater)
    __ge__ = lambda s, o: s._compare(o, np.greater_equal)
    __eq__ = lambda s, o: s._compare(o, np.equal)
    __ne__ = lambda s, o: s._compare(o, np.not_equal)
    __hash__ = None

    def shrui(self, n):
        return Lanes(self.bits >> Lanes(n).bits, self.signed)

    def shuffle_xor(self, offset, width):
        assert width == WAVE
        lanes = np.arange(WAVE) ^ offset
        return Lanes(np.broadcast_to(self.bits, (len(self.bits), WAVE))[:, lanes], self.signed)  # fmt: skip


class Flags:
    def __init__(self, on):
        self.on = np.asarray(on)

    def select(self, a, b):
        assert a.signed == b.signed
        return Lanes(np.where(self.on, a.bits, b.bits), a.signed)


def _readlane(_type, x, lane):
    shape = np.broadcast_shapes(x.bits.shape, lane.bits.shape, (1, WAVE))
    index = np.broadcast_to(lane.bits & (WAVE - 1), shape)
    assert (index == index[:, :1]).all(), "a lane index must be alike in the wave"
    return Lanes(np.take_along_axis(np.broadcast_to(x.bits, shape), index[:, :1], 1))


def _ballot(_type, flags):
    return Lanes((flags.on.astype(np.int64) << np.arange(WAVE)).sum(1, keepdims=True))


def _cttz(x):
    low = x.bits & -x.bits
    return Lanes(np.where(low == 0, 32, np.log2(np.maximum(low, 1)).astype(np.int64)))


def load_deal():
    """(host module, device module on the stand-in, set_grid(batch, programs, wave))."""
    grid = {}
    expr = types.ModuleType("flydsl.expr")
    expr.Int32 = Lanes
    expr.Uint32 = lambda x: Lanes(x, signed=False)
    expr.as_ir_value = lambda x: x
    expr.cttz = _cttz
    expr.range_constexpr = range
    expr.rocdl = SimpleNamespace(readlane=_readlane, ballot=_ballot)
    expr.gpu = SimpleNamespace(
        thread_id=lambda _: Lanes(grid["thread"]), block_id=lambda axis: Lanes(grid[axis])
    )  # fmt: skip
    typing = types.ModuleType("flydsl.expr.typing")
    typing.T = SimpleNamespace(i32=None)
    package = types.ModuleType("flydsl")
    package.expr = expr
    stubs = {"flydsl": package, "flydsl.expr": expr, "flydsl.expr.typing": typing}

    def load(name):
        spec = importlib.util.spec_from_file_location(f"_t_{name}", OPS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, stubs):
            spec.loader.exec_module(module)
        return module

    def set_grid(batch, programs, wave):
        ids = np.arange(batch * programs)[:, None]
        grid.update(x=ids % batch, y=ids // batch)
        grid["thread"] = np.arange(WAVE)[None, :] + wave * WAVE

    return load("indexer_cp_deal"), load("indexer_cp_deal_flydsl"), set_grid


HOST, DEVICE, set_grid = load_deal()


class Lengths:
    """The launch's Int32 pointer to the lengths."""

    def __init__(self, lens):
        self.lens = np.asarray(lens)

    def __getitem__(self, at):
        return Lanes(self.lens[at.value])


def device_shares(lens, programs, rank, world, local, blocks, xcds, wave):
    """[workgroups, 4]: `deal_blocks` of the device module for every workgroup."""
    batch = len(lens)
    set_grid(batch, programs, wave)
    out = DEVICE.deal_blocks(
        Lengths(lens),
        Lanes(batch),
        Lanes(programs),
        lambda n: DEVICE.live_blocks(n, rank, world, Lanes(local), Lanes(blocks)),
        xcds,
    )
    shape = (batch * programs, WAVE)
    out = [np.broadcast_to(x.value, shape) for x in out]
    assert all((x == x[:, :1]).all() for x in out), "alike in every lane"
    return np.stack([x[:, 0] for x in out], 1)


def check_batch(lens, bound, rank=0, world=WORLD, xcds=8, workgroups=1024, waves=(0,)):
    """One batch: every live block dealt once, no workgroup past its window or
    past the even split's longest, no smaller chunk fits, and the device source
    says the same for every workgroup. Returns (longest share, the even split's)."""
    blocks = -(-bound // PAGE)
    local = -(-blocks // world)
    batch = len(lens)
    # `programs_per_request` of the scorer
    programs = max(1, workgroups // batch, -(-local // WINDOW))
    assert HOST.refusal(batch, programs, local) is None
    live = [HOST.live_blocks(n, rank, world, local, blocks) for n in lens]
    for i, n in enumerate(lens):  # the round-robin share, counted
        held = min(-(-n // PAGE), blocks)
        assert live[i] == len(range(rank, held, world))
    shares = HOST.deal_blocks(live, programs, xcds)
    assert len(shares) == batch * programs
    at = [0] * batch
    for request, start, count in sorted(s for s in shares if s[2]):
        assert start == at[request] and 0 < count <= WINDOW
        at[request] = start + count
    assert at == live, "every live block once"
    longest, even = max(s[2] for s in shares), -(-max(live) // programs)
    size = HOST.chunk_blocks(live, programs)
    assert longest <= even <= WINDOW and longest <= size
    if size > 1:
        assert sum(-(-n // (size - 1)) for n in live) > batch * programs
    for wave in waves:
        got = device_shares(lens, programs, rank, world, local, blocks, xcds, wave)
        want = np.array([(r, s, c) for r, s, c in shares])
        busy = want[:, 2] > 0
        assert (got[:, 3] == want[:, 2]).all()
        assert (got[busy][:, [0, 2]] == want[busy][:, :2]).all()
        assert (got[busy][:, 1] == np.asarray(lens)[want[busy][:, 0]]).all()
    return longest, even


def random_batch(rng):
    """1-16 requests of 0 to 1M tokens: evenly drawn, log-uniform or a long one
    among short ones, and at times pad requests (length 0)."""
    n, kind = rng.randint(1, 16), rng.randrange(3)
    if kind == 0:
        lens = [rng.randint(0, 1 << 20) for _ in range(n)]
    else:
        lens = [int(2 ** rng.uniform(0, 20)) for _ in range(n)]
        if kind == 2:
            lens[rng.randrange(n)] = rng.randint(1 << 19, 1 << 20)
    for _ in range(rng.choice((0, 0, 1, n // 2))):
        lens[rng.randrange(n)] = 0
    return lens


@pytest.mark.parametrize("seed", range(4))
def test_random_batches(seed):
    rng = random.Random(seed)
    for _ in range(60):
        lens = random_batch(rng)
        if len(lens) > 1:
            check_batch(lens, 1 << 20, rng.randrange(WORLD), xcds=rng.choice((8, 1)))


@pytest.mark.parametrize(
    "lens,bound",
    [
        ([0] * 16, 1 << 20),  # pads only
        ([1 << 20] * 16, 1 << 20),  # every grid slot at the longest chunk
        ([1 << 20] + [0] * 15, 1 << 20),
        ([1, 127, 128, 129, 512, 513], 4096),
        ([64 * 512] * 16, 1 << 20),  # one block a workgroup, the grid full
        ([64 * 512 + 1] * 16, 1 << 20),
        ([500_000, 300], 1 << 20),
        ([1 << 20] * 5, 1 << 20),  # 1020 workgroups: no multiple of eight XCDs
        ([90_000 + 7_000 * i for i in range(32)], 1 << 18),
    ],
)
@pytest.mark.parametrize("rank", range(WORLD))
@pytest.mark.parametrize("xcds", [8, 1])
def test_edge_batches(lens, bound, rank, xcds):
    check_batch(lens, bound, rank, xcds=xcds, waves=range(WAVES))


def test_one_long_request_takes_the_short_ones_workgroups():
    longest, even = check_batch([1 << 20] + [2_000] * 15, 1 << 20)
    assert (longest, even) == (3, 32)


def test_xcd_runs():
    """Chunks run XCD by XCD, in request order, and nearly evenly over them."""
    shares = HOST.deal_blocks([100, 0, 37, 500], 256, 8)
    used = [sum(1 for s in shares[x::8] if s[2]) for x in range(8)]
    assert used == [80] * 7 + [77]
    runs = [s for x in range(8) for s in shares[x::8] if s[2]]
    assert runs == [s for s in HOST.deal_blocks([100, 0, 37, 500], 256) if s[2]]


def test_refusals():
    assert HOST.refusal(16, 64, 2048) is None
    assert HOST.refusal(2, 512, 2048) is None
    assert "one request" in HOST.refusal(1, 1024, 2048)
    assert "33 requests" in HOST.refusal(33, 32, 512)
    assert HOST.refusal(32, 32, 1024) is None
    assert "2048 blocks" in HOST.refusal(32, 32, 2048)
    assert "16 bits" in HOST.refusal(32, 4096, 2048)


def test_each_kind_of_refusal_is_logged_once(monkeypatch):
    """The counts in a reason change with the batch size: no line of their own."""
    lines = []
    monkeypatch.setattr(HOST, "_declined", set())
    monkeypatch.setattr(HOST.logger, "info", lambda msg, *a: lines.append(msg % a))
    HOST.log_deal.cache_clear()
    for requests in (33, 40, 1, 33, 8, 34, 16):
        HOST.log_deal(HOST.refusal(requests, 64, 2048))
    assert lines == [
        "ATOM_M3_CP_DEAL declined: 33 requests, a wave holds 32",
        "ATOM_M3_CP_DEAL declined: one request: nothing to deal",
        "ATOM_M3_CP_DEAL armed: indexer CP scorer dealt by context length",
    ]


# ---- from the env to the launch --------------------------------------------


class OnGpu(torch.Tensor):
    """A CPU tensor that `indexer_context_scores` takes for a GPU one."""

    is_cuda = property(lambda self: True)


@pytest.fixture
def launched(monkeypatch):
    """score(batch): `indexer_context_scores`'s FP4 launch of that many requests
    under the stand-ins -- its build key, or "triton"."""
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    stream = SimpleNamespace(cuda_stream=0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: stream)
    with atom_under_stubs() as import_module:
        triton = import_module("triton")
        triton.cdiv = lambda a, b: -(-a // b)
        triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
        chip = import_module("aiter.jit.utils.chip_info")
        chip.get_num_xcds = lambda *_: 8
        ops = "atom.model_ops.minimax_m3."
        cp = import_module(ops + "indexer_context_parallel")
        fly = import_module(ops + "indexer_cp_score_flydsl")
        seen = []
        monkeypatch.setattr(cp, "NVFP4_SCALED_DOT", True)
        monkeypatch.setattr(cp, "_transposed_score", lambda: True)
        monkeypatch.setattr(fly, "build", lambda *key: seen.append(key))
        triton_scorer = mock.MagicMock()
        triton_scorer.__getitem__.return_value = lambda *_, **__: seen.append("triton")
        monkeypatch.setattr(cp, "_context_score", triton_scorer)

        def score(batch, bound=1 << 20, ql=8, heads=4):
            def gpu(*shape, dtype):
                return torch.zeros(shape, dtype=dtype).as_subclass(OnGpu)

            cp.indexer_context_scores(
                gpu(batch * ql, heads, 128, dtype=torch.bfloat16),
                gpu(2, 128, 64, dtype=torch.uint8),
                gpu(batch, bound // PAGE, dtype=torch.int32),
                gpu(batch, dtype=torch.int32),
                bound, 1, WORLD, ql, 128**-0.5,
                index_scale=gpu(2, 128, 8, dtype=torch.uint8),
            )  # fmt: skip
            return seen.pop()

        yield score


@pytest.mark.skipif(
    not (OPS / "indexer_cp_score_flydsl.py").exists(),
    reason="the FlyDSL CP scorer (ATOM_M3_CP_SCORE_FLYDSL) is not in this tree yet",
)
def test_env_deals_the_launch(launched, monkeypatch, caplog):
    even = (4, 8, 1, WORLD, 4, 0)
    dealt = (4, 8, 1, WORLD, 4, 8)
    monkeypatch.setenv("ATOM_M3_CP_SCORE_FLYDSL", "1")
    monkeypatch.setattr(logging.getLogger("atom"), "propagate", True)
    with caplog.at_level(logging.INFO, logger="atom"):
        assert launched(8) == even  # off by default
        monkeypatch.setenv("ATOM_M3_CP_DEAL", "0")
        assert launched(8) == even
        assert not caplog.records
        monkeypatch.setenv("ATOM_M3_CP_DEAL", "1")
        assert launched(8) == dealt and launched(16) == dealt
        assert launched(1) == even and launched(1) == even
        monkeypatch.setenv("ATOM_M3_CP_SCORE_FLYDSL", "0")
        assert launched(8) == "triton"
    said = [r.getMessage() for r in caplog.records if "ATOM_M3_CP_DEAL" in r.msg]
    assert [" ".join(m.split()[1:3]) for m in said] == [
        "armed: indexer",
        "declined: one",
        "declined: the",
    ]
