# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_STREAM_GEMM_NF12 without a GPU: every BF16 value comes back from its 12 bits, by
the engine's decoder and by the kernel's arithmetic; the lists of what stays BF16; the
table against the kernel; which path a call takes; what the two forms cost."""

import gc
import importlib
import importlib.util
import itertools
import logging
import math
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

PATH = Path(__file__).parents[1] / "atom/model_ops/stream_gemm/__init__.py"
BF16 = torch.bfloat16
N, K = 160, 512  # a weight of the encoder's tests: 10 fragments, 8 blocks


@pytest.fixture(scope="module")
def weights():
    """`stream_gemm.nf12_weights` of a package whose AITER is a stand-in."""
    guard = types.ModuleType("aiter.jit.utils.torch_guard")
    guard.torch_compile_guard = lambda **_: lambda fn: fn
    names = ["aiter", "aiter.jit", "aiter.jit.utils", guard.__name__]
    saved = {n: sys.modules.get(n) for n in names}
    sys.modules.update({n: types.ModuleType(n) for n in names[:3]})
    sys.modules[guard.__name__] = guard
    spec = importlib.util.spec_from_file_location("stream_gemm_nf12_test", PATH)
    package = importlib.util.module_from_spec(spec)
    package.__path__ = [str(PATH.parent)]
    sys.modules[package.__name__] = package
    try:
        spec.loader.exec_module(package)
        yield importlib.import_module(f"{package.__name__}.nf12_weights")
    finally:
        for name in ("", ".nf12", ".nf12_weights"):
            sys.modules.pop(package.__name__ + name, None)
        for name, old in saved.items():
            sys.modules.pop(name) if old is None else sys.modules.update({name: old})


@pytest.fixture
def sg(weights):
    """The package; what a test held in 12 bits is forgotten after it."""
    package = sys.modules[weights.__package__]
    yield package
    package.twelve_bits.clear()


@pytest.fixture(scope="module")
def nf12(weights):
    return weights.nf12


def _of_bits(bits) -> torch.Tensor:
    bits = np.asarray(bits, dtype=np.uint16).astype(np.int16)
    return torch.from_numpy(bits).view(BF16)


def _bits(weight: torch.Tensor) -> np.ndarray:
    return weight.contiguous().view(torch.int16).numpy().view(np.uint16)


def _weights() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(5)
    normal = torch.randn(N, K, generator=g)
    scale = torch.randint(-60, 60, (N, 1), generator=g).float().exp2()
    everything = np.arange(1 << 16).reshape(-1, K)
    base = 54  # exponents 108 to 123
    exponent = np.random.default_rng(3).integers(2 * base, 2 * base + 16, (N, K))
    edges = np.random.default_rng(4).choice([107, 108, 109, 122, 123, 124], (N, K))
    low = np.random.default_rng(5).integers(0, 128, (N, K))
    zero_word = (2 * base + (low & 1)) << 7 | low  # sign 0, both exponents of step 0
    return {
        "normal": (normal * 0.02).to(BF16),
        "a scale a row": (normal * scale).to(BF16),
        "every bit pattern": _of_bits(np.concatenate([everything, everything[:32]])),
        "one window": _of_bits(exponent << 7 | low | (low & 2) << 14),
        "a window's edges": _of_bits(edges << 7 | low),
        "words of zero": _of_bits(zero_word),
        "zeros": torch.zeros(N, K, dtype=BF16),
        "minus zeros": -torch.zeros(N, K, dtype=BF16),
        "infinite": torch.full((N, K), float("inf"), dtype=BF16),
    }


KERNEL = PATH.with_name("nf12.hip")


def _constants() -> list[np.uint32]:
    """The masks and byte selectors of the kernel's decoder, whose workgroups and lanes
    read where `_kernel_words` does."""
    source = KERNEL.read_text()
    for address in (
        "c0 = (uint32_t)((uint64_t)band * NU / NB) * UNIT",
        "c1 = (uint32_t)((uint64_t)(band + 1) * NU / NB) * UNIT",
        "(uint64_t)B + (uint64_t)(c0 / 4) * SB + ks * (KL * KS)",
        "(uint64_t)nf.list + (uint64_t)(band * S + ks) * nf.cap * 16",
        "p = (q * LW + W) * 64 + lane, t = p / 24",  # a loader copies strips in order
        "t * SB + p % 24 * 16",
        "st = (c0 / 4 + (fr >> 2)) & 3",
        "J0 * 1536 + (fr >> 2) * 384 + (fr & 3) * 16",
        "at + (fk ^ st) * 64",
        "at + 256 + ((fk ^ st) >> 1) * 64 + (fk & 1) * 8",
    ):
        assert address in source
    found = [
        re.search(rf's_mov_b32 %0, (0x\w+)" : "=s"\({name}\)', source)[1]
        for name in ("K78", "s0", "s1")
    ]
    return [np.uint32(int(value, 16)) for value in found]


def _perm(high, low, select):
    """v_perm_b32: byte s of {high, low} for each byte s of ``select``."""
    both = high.astype(np.uint64) << np.uint64(32) | low
    picked = np.zeros_like(low)
    for i in range(4):
        shift = np.uint64((int(select) >> 8 * i & 7) * 8)
        byte = (both >> shift).astype(np.uint32) & np.uint32(255)
        picked |= byte << np.uint32(8 * i)
    return picked


def _kernel_words(encoded, bound, bands, chunks) -> np.ndarray:
    """The four words of every group, uint32 [N, K / 8, 4], as nf12.hip gets them: the
    strips of a band one behind the other in LDS, each lane's addresses and operations
    on that, the 32-bit arithmetic included, and the originals from the list of its
    workgroup, which lies at LDS address 0."""
    k78, s0, s1 = _constants()
    packed = encoded.packed.numpy().view(np.uint32)
    lists = bound.list.numpy().view(np.uint32)
    n, blocks = packed.shape[0] * 4, packed.shape[1]
    out = np.zeros((n, blocks * 8, 4), np.uint32)
    for band, block in itertools.product(range(bands), range(blocks)):
        c0, c1 = (at * (n // 4) // bands * 4 for at in (band, band + 1))
        lds = packed[c0 // 4 : c1 // 4, block].reshape(-1)
        entries = lists[band * chunks + block * chunks // blocks]
        # A lane works on row fr and quarter fk of fragment j, both steps of 32 K.
        j, lane, step = np.mgrid[0 : -(-(c1 - c0) // 16), 0:64, 0:2]
        fr, fk = lane & 15, lane >> 4
        mine = j * 16 + fr < c1 - c0
        j, fr, fk, step = (x[mine] for x in (j, fr, fk, step))
        strip = (c0 // 4 + (fr >> 2)) & 3
        at = j * 1536 + (fr >> 2) * 384 + (fr & 3) * 16
        low_at = at + (fk ^ strip) * 64
        meta_at = at + 256 + ((fk ^ strip) >> 1) * 64 + (fk & 1) * 8
        bases = entries.view(np.uint8).reshape(-1).astype(np.uint32)
        base = bases[j * 16 + fr] * np.uint32(0x01010101)
        m = lds[meta_at // 4 + step]
        low, high = lds[low_at // 4 + step * 2], lds[low_at // 4 + step * 2 + 1]
        bits = m & k78
        first = (m ^ bits) + base
        second = (bits >> np.uint32(4) | bits << np.uint32(28)) + base
        words = [_perm(first, low, s) for s in (s0, s1)]
        words = np.stack(words + [_perm(second, high, s) for s in (s0, s1)], -1)
        original = entries[np.where(m == 0, low, 0) // 16]  # `patch`
        words = np.where(m[:, None] == 0, original, words)
        out[c0 + j * 16 + fr, block * 8 + step * 4 + fk] = words
    return out


@pytest.mark.parametrize("name", _weights())
def test_every_value_comes_back(nf12, name):
    weight = _weights()[name]
    encoded = nf12.encode(weight)
    assert np.array_equal(_bits(nf12.decode(encoded)), _bits(weight))


@pytest.mark.parametrize("chunk_rows", [1, 30, 48, 100])
def test_the_pieces_worked_on_do_not_show(nf12, monkeypatch, chunk_rows):
    weight = _weights()["a scale a row"]
    whole = nf12.encode(weight)
    monkeypatch.setattr(nf12, "CHUNK_BYTES", chunk_rows * 2 * K)
    pieces = nf12.encode(weight)
    assert all(torch.equal(a, b) for a, b in zip(whole, pieces, strict=True))
    assert np.array_equal(_bits(nf12.decode(whole)), _bits(weight))


@pytest.mark.parametrize("bands, chunks", [(3, 1), (4, 1), (2, 2), (5, 4)])
@pytest.mark.parametrize("name", _weights())
def test_the_kernels_arithmetic_gives_every_value(
    nf12, monkeypatch, name, bands, chunks
):
    weight = _weights()[name]
    monkeypatch.setattr(nf12, "ROOM", 1 << 16)  # room for whole weights here
    encoded = nf12.encode(weight)
    bound = nf12.bind(encoded, bands, chunks)
    words = _kernel_words(encoded, bound, bands, chunks)
    assert np.array_equal(words, _bits(weight).view(np.uint32).reshape(words.shape))
    assert np.array_equal(_bits(nf12.decode(encoded)), _bits(weight))  # also bound


@pytest.mark.parametrize("bands, chunks", [(4, 1), (3, 2)])
def test_a_workgroups_list(nf12, bands, chunks):
    """The bases of a band's rows, then the kept groups of its chunk of K, each once."""
    weight = _weights()["normal"].clone()
    weight[::37, ::29] = 0.0  # below the window of its row
    encoded = nf12.encode(weight)
    bound = nf12.bind(encoded, bands, chunks)
    edges = nf12.edges(N, bands).tolist()
    head = -(-max(b - a for a, b in itertools.pairwise(edges)) // 16)
    assert bound.list.shape == (bands * chunks, bound.cap, 4)
    lists, bits = bound.list, _bits(weight).view(np.int32).reshape(N, -1, 4)
    want = set(zip(encoded.row.tolist(), encoded.group.tolist(), strict=True))
    assert want == {tuple(at) for at in _outside(weight, encoded.base).tolist()}
    most = 0
    for band, chunk in itertools.product(range(bands), range(chunks)):
        entries = lists[band * chunks + chunk]
        c0, c1 = edges[band : band + 2]
        bases = entries[:head].contiguous().view(torch.uint8).flatten()
        assert torch.equal(bases[: c1 - c0], encoded.base[c0:c1])
        wide = K // 8 // chunks
        mine = [at for at in want if c0 <= at[0] < c1 and at[1] // wide == chunk]
        listed = {tuple(e) for e in entries[head : head + len(mine)].tolist()}
        assert listed == {tuple(bits[at].tolist()) for at in mine}
        assert not entries[head + len(mine) :].any()
        most = max(most, len(mine))
    assert bound.cap == head + most
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(nf12, "ROOM", bound.cap - 1)
        assert nf12.bind(encoded, bands, chunks) is None


def _outside(weight, base) -> torch.Tensor:
    """``(row, group)`` of the groups with a value outside the window of its row, or
    whose word M is 0."""
    value = weight.view(torch.int16).int().view(weight.size(0), -1, 8) & 0xFFFF
    offset = (value >> 7 & 0xFF) - 2 * base[:, None, None].int()
    outside = ((offset < 0) | (offset > 15)).any(-1)
    zero = ((value >> 15 == 0) & (offset >> 1 == 0)).all(-1)
    return (outside | zero).nonzero()


def test_each_row_has_the_base_that_keeps_the_fewest(nf12):
    scale = torch.randint(-50, 50, (N, 1)).float().exp2()
    weight = ((1 + torch.rand(N, K)) * scale).to(BF16)
    encoded = nf12.encode(weight)
    assert len(encoded.row) == 0 and len(encoded.base.unique()) > 10
    weight = _weights()["a scale a row"]
    kept = len(_outside(weight, nf12.encode(weight).base))
    for base in (-1, 1):
        other = (nf12.bases(weight).int() + base).clamp(0, 120).to(torch.uint8)
        assert len(_outside(weight, other)) >= kept


class OnGpu(torch.Tensor):
    """A CPU tensor that says it is on a GPU."""

    is_cuda = True


def _on_gpu(*size, dtype=BF16) -> torch.Tensor:
    return torch.zeros(size, dtype=dtype).as_subclass(OnGpu)


def _weight(shape=(N, K)) -> torch.Tensor:
    return (torch.randn(shape) * 0.02).to(BF16).as_subclass(OnGpu)


ROWS = (48, 96)  # the buckets of the tests' table
SLICE = 32  # rows of a weight of the table that a slice of the other one looks like


@pytest.fixture
def calls(weights, sg, monkeypatch):
    """The package with kernels for [N, K] and [SLICE, K] at `ROWS`; launches and AITER's
    GEMMs are recorded instead of made: (what ran, its rows, the weight or the
    arguments), and of a launch its kernel, workgroups and threads."""
    made, launches = [], []
    config = weights.Config(S=1, WGS=4, LW=1, DB=4, DA=4, SOFT=0, START=0)
    table = {(m, n, K): config for m in ROWS for n in (N, SLICE)}
    monkeypatch.setattr(weights, "table", lambda: table)
    weights.lookup.cache_clear()

    def launch(function, device, groups, threads, values):
        made.append(("12 bits", values[3].value, values))
        launches.append((function, groups, threads))

    def native(
        A, B, bias=None, otype=None, scale_a=None, scale_b=None, scale_c=None, out=None
    ):
        made.append(("AITER", A.numel() // A.size(-1), B))
        return torch.empty(*A.shape[:-1], B.size(0), dtype=otype or A.dtype)

    monkeypatch.setattr(weights, "_launch", launch)
    monkeypatch.setattr(weights, "_function", lambda key, device: key)
    tuned = SimpleNamespace(_gemm_a16w16=native)
    monkeypatch.setitem(sys.modules, "aiter", SimpleNamespace(tuned_gemm=tuned))
    _switches(monkeypatch)
    monkeypatch.setattr(sg, "_gfx950_256", lambda: True)
    monkeypatch.setattr(sg, "build", lambda keys: None)
    assert sg.install(torch.device("cpu"))
    yield SimpleNamespace(
        made=made, launches=launches, table=table, mm=tuned._gemm_a16w16
    )
    weights.lookup.cache_clear()


def _switches(monkeypatch, **change) -> None:
    """The switches of a decode server, and a runner that takes no weight updates."""
    switches = {
        "ATOM_K31_TAIL": False,
        "ATOM_KIMI_K3_FUSED_LAUNCHES": False,
        "ATOM_STREAM_GEMM_NF12": 0,
        "ATOM_MONO_ENABLE": False,
        "ATOM_DIAG_DIR": "",
        "ATOM_KDA_INPROJ_SPLIT_ROWS": 0,
        "ATOM_DP_LM_HEAD_MODE": "default",
        "ATOM_DP_DRAFT_ARGMAX": False,
    }
    envs = SimpleNamespace(**{**switches, **change})
    monkeypatch.setitem(sys.modules, "atom.utils", SimpleNamespace(envs=envs))
    deployment = SimpleNamespace(_takes_weight_updates=lambda config: config.updates)
    monkeypatch.setitem(sys.modules, "atom.mono.runtime.deployment", deployment)


def _config(rows=96, **change) -> SimpleNamespace:
    config = {
        "max_num_batched_tokens": rows,
        "enable_rapidserve": False,
        "updates": False,
        "sequence_parallel_size": 1,
        "parallel_config": SimpleNamespace(data_parallel_size=16),
        "max_num_seqs": 13,
        "speculative_config": SimpleNamespace(num_speculative_tokens=6),
    }
    return SimpleNamespace(**{**config, **change})


def test_nothing_held_changes_nothing(sg, calls):
    """The switch off: every call goes where it went."""
    weight, x = _weight(), _on_gpu(20, K)
    assert not sg.twelve_bits
    assert calls.mm(x, weight).shape == (20, N)
    ((what, rows, read),) = calls.made
    assert (what, rows) == ("AITER", 20) and read is weight


def test_a_held_weight_is_read_in_12_bits(weights, calls):
    weight = _weight()
    entry = weights.hold("w", weight, False)
    for x in (_on_gpu(20, K), _on_gpu(4, 5, K)):
        assert calls.mm(x, weight).shape == (*x.shape[:-1], N)
        ((what, rows, values),) = calls.made
        assert (what, rows) == ("12 bits", 20)
        assert values[1].value == x.data_ptr()
        assert values[2].value == entry.encoded.packed.data_ptr()
        assert values[4].value == 2 * K  # bytes a row of x
        assert values[5].list == entry.bound.list.data_ptr()
        assert values[5].cap == entry.bound.cap
        calls.made.clear()
    out, nones = _on_gpu(20, N), (None,) * 3
    for more, named in (((), {"out": out}), ((*nones, out), {})):
        result = calls.mm(_on_gpu(20, K), weight, None, BF16, *more, **named)
        assert result.data_ptr() == out.data_ptr() == calls.made[0][2][0].value
        calls.made.clear()
    assert calls.mm(_weight((20, K)), _weight()) is not None
    assert calls.made[0][0] == "AITER"  # another weight of the shape


def test_the_smallest_bucket_that_holds_the_rows(weights, calls):
    taken = {m: weights.lookup(m, N, K) for m in (0, 1, 48, 49, 96, 97)}
    assert taken[1] == taken[48] == (48, N, K) and taken[49] == taken[96] == (96, N, K)
    assert taken[0] is taken[97] is None
    assert weights.lookup(48, N + 16, K) is None


@pytest.mark.parametrize("release", [False, True])
def test_calls_without_a_kernel_read_bf16_values(weights, calls, release):
    """Rows past the table, rows off 16 bytes, another output type, a bias, a scale, an
    output with gaps: AITER's GEMM runs on the weight's own values, decoded where they
    are not in memory."""
    weight = _weight()
    want = _bits(weight.clone())
    weights.hold("w", weight, release)
    assert weights.is_released(weight) == release
    off = _on_gpu(20 * K + 4)[4:].view(20, K)
    x = _on_gpu(20, K)
    for a, more in (
        (_on_gpu(97, K), {}),
        (off, {}),
        (x, {"otype": torch.float32}),
        (x, {"bias": torch.ones(1)}),
        (x, {"scale_b": torch.ones(1)}),
        (x, {"out": _on_gpu(20, N + 8)[:, :N]}),
    ):
        calls.mm(a, weight, **more)
        ((what, rows, read),) = calls.made
        assert (what, rows) == ("AITER", a.size(0))
        assert np.array_equal(_bits(read), want)
        assert (read is weight) == (not release)
        calls.made.clear()


def test_a_slice_is_another_weight(weights, calls):
    """In BF16 while that is in memory, also where the table has kernels for its shape:
    they would read the first rows of the whole. Without memory torch refuses to make
    one, so `misfit` keeps the BF16 of a weight some path slices."""
    weight = _weight()
    weights.hold("w", weight, False)
    part = weight[16 : 16 + SLICE]
    assert weights.lookup(20, *part.shape) and weights.find(part)
    calls.mm(_on_gpu(20, K), part)
    ((what, _, read),) = calls.made
    assert what == "AITER" and read is part
    weight = _weight()
    weights.hold("w", weight, True)
    with pytest.raises(RuntimeError, match="storage"):
        weight[16:48]


def test_an_empty_step_reads_no_weight(weights, calls):
    weight = _weight()
    weights.hold("w", weight, True)
    assert calls.mm(_on_gpu(0, K), weight).shape == (0, N) and calls.made == []


def test_rows_of_a_wider_tensor_are_read_in_place(weights, sg, calls):
    weight, wide = _weight(), _on_gpu(20, K + 64)
    weights.hold("w", weight, True)
    assert sg.mm_strided(wide[:, 64:], weight).shape == (20, N)
    ((what, rows, values),) = calls.made
    assert (what, rows, values[4].value) == ("12 bits", 20, 2 * (K + 64))
    assert values[1].value == wide.data_ptr() + 128
    assert sg._plain_bf16(_on_gpu(20, K), _weight())
    assert not sg._plain_bf16(_on_gpu(20, K), weight)  # no BF16 kernel reads address 0


def test_rows_the_loads_cannot_read_are_not_served(weights, calls):
    """The kernel's loads take 16 aligned bytes a lane, of BF16 rows of K neighbours on
    the GPU. It would read any other rows wrongly, and not say so."""
    weight, wide = _weight(), _on_gpu(20, K + 64)
    weights.hold("w", weight, False)
    assert weights.serve(wide[:, 64:], weight) is not None
    calls.made.clear()
    for x in (
        wide[:, 4 : K + 4],  # each row off 16 bytes
        _on_gpu(20, K + 4)[:, :K],  # every second one
        _on_gpu(20, 2 * K)[:, ::2],  # not neighbours
        _on_gpu(20, K, dtype=torch.float32),
        torch.zeros(20, K, dtype=BF16),
        _on_gpu(2, 10, K),
    ):
        assert weights.serve(x, weight) is None and calls.made == []
    row = _on_gpu(K).as_strided((1, K), (3, 1))  # a single row's stride says nothing
    assert weights.serve(row, weight).shape == (1, N)
    assert calls.made[0][2][4].value == 2 * K


def _split_k(calls, chunks: int) -> None:
    """Give the kernels of the tests' table that split of K."""
    for key, config in calls.table.items():
        calls.table[key] = config._replace(S=chunks, LW=3)


@pytest.mark.parametrize("chunks", [1, 2, 4])
def test_a_launch_is_what_the_kernel_declares(weights, calls, monkeypatch, chunks):
    """Its arguments in their order, the workgroups and threads of the table's row; where
    K is split also tiles and flags, which no BF16 kernel of the stream shares: those
    count their launches there in steps of their own."""
    source = KERNEL.read_text()
    declared = re.search(r"void stream_nf12\((.*?)\) \{", source)[1].split(",")
    names = [argument.split()[-1].lstrip("*") for argument in declared]
    waves = int(re.search(r"\bCW = (\d+)", source)[1])
    assert "amdgpu_flat_work_group_size(64 * (CW + LW), 64 * (CW + LW))" in source
    _split_k(calls, chunks)
    tiles, flags, others = torch.zeros(4), torch.zeros(4), torch.zeros(4)
    asked = []

    def buffers(*key):
        asked.append(key)
        return tiles, others, flags, others

    monkeypatch.setattr(weights, "_buffers", lambda: buffers)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: "the stream")
    weight, x = _weight(), _on_gpu(20, K)
    entry = weights.hold("w", weight, False)
    out = weights.serve(x, weight)
    ((_, _, values),) = calls.made
    given = dict(zip(names, values, strict=True))
    listed = given.pop("nf")
    assert (listed.list, listed.cap) == (entry.bound.list.data_ptr(), entry.bound.cap)
    assert {name: value.value for name, value in given.items()} == {
        "C": out.data_ptr(),
        "A": x.data_ptr(),
        "B": entry.encoded.packed.data_ptr(),
        "M": 20,
        "LDA": 2 * K,
        "ts": None,
        "WS": tiles.data_ptr() if chunks > 1 else None,
        "FLAGS": flags.data_ptr() if chunks > 1 else None,
    }
    assert calls.launches == [((48, N, K), 4, 64 * (waves + 3))]
    if chunks > 1:
        ((stream, _, split),) = asked
        assert stream == "the stream" and split not in (1, 2, 4, 8)  # kernel.hip's
        assert str(chunks) in split
    else:
        assert asked == []


@pytest.mark.parametrize("chunks", [1, 2, 4])
def test_the_lists_are_for_the_split_of_the_kernels(weights, calls, chunks):
    """What `hold` leaves is read right by the workgroups of the shape's kernels."""
    _split_k(calls, chunks)
    weight = _weight()
    weight[::37, ::29] = 0.0  # below the window of its row
    want = _bits(weight.clone())
    entry = weights.hold("w", weight, True)
    assert len(entry.encoded.row) > 0
    words = _kernel_words(entry.encoded, entry.bound, 4 // chunks, chunks)
    assert np.array_equal(words, want.view(np.uint32).reshape(words.shape))


def test_a_weight_is_known_by_its_storage(weights, sg, calls):
    """Aliases of a held weight are it; memory given to a parameter later is not, nor is
    any tensor that comes to lie where a dead one was."""
    parameter = nn.Parameter(torch.randn(N, K).to(BF16), requires_grad=False)
    weights.hold("w", parameter, False)
    for alias in (parameter, parameter.data, parameter.detach(), parameter.view(N, K)):
        assert weights.find(alias).name == "w"
    old = parameter.untyped_storage()._cdata
    parameter.data = torch.zeros(N, K, dtype=BF16)
    del alias
    gc.collect()
    assert sg.twelve_bits[old].storage.expired() and weights.find(parameter) is None
    later = [torch.zeros(N, K, dtype=BF16) for _ in range(500)]
    assert all(t.untyped_storage()._cdata != old for t in later)
    weights.hold("another", _weight(), False)  # forgets the dead
    assert [entry.name for entry in sg.twelve_bits.values()] == ["another"]


@pytest.mark.parametrize("release", [False, True])
def test_compiled_graphs_hand_over_the_same_storage(weights, calls, release):
    """Dynamo makes a weight an input of the graph; the op still finds its 12 bits, also
    when they are all there is."""
    seen = []

    @torch.library.custom_op(f"nf12_test::gemm{int(release)}", mutates_args=())
    def gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        seen.append(weights.find(b))
        return torch.zeros(a.shape[0], b.shape[0], dtype=a.dtype)

    @gemm.register_fake
    def _(a, b):
        return torch.empty(a.shape[0], b.shape[0], dtype=a.dtype)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            weight = torch.randn(N, K).to(BF16)
            self.weight = nn.Parameter(weight, requires_grad=False)

        def forward(self, x):
            return gemm(x + 1, self.weight) * 2

    layer = Layer()
    weights.hold("w", layer.weight, release)
    compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)
    assert compiled(torch.zeros(3, K, dtype=BF16)).shape == (3, N)
    assert [entry.name for entry in seen] == ["w"]


def _linear(shape=(N, K), weight=None) -> nn.Module:
    module = nn.Module()
    weight = (torch.randn(shape) * 0.02).to(BF16) if weight is None else weight
    module.weight = nn.Parameter(weight, requires_grad=False)
    return module


def _tree(**children) -> nn.Module:
    module = nn.Module()
    for name, child in children.items():
        module.add_module(name, child)
    return module


def _models() -> dict[str, nn.Module]:
    """A KDA layer, a sparse attention layer with a MoE block, the LM head, and a draft
    that shares it."""
    kda = _tree(in_proj=_linear(), o_proj=_linear(), f_b_proj=_linear())
    mla = _tree(fused_qkv_a_proj=_linear(), g_proj=_linear(), o_proj=_linear())
    shared = _tree(gate_up_proj=_linear(), down_proj=_linear())
    moe = _tree(experts=nn.Module(), shared_experts=shared, down_proj=_linear())
    layers = [
        _tree(self_attn=kda, mlp=_tree(gate_up_proj=_linear())),
        _tree(self_attn=mla, block_sparse_moe=moe),
    ]
    head = _linear()
    model = _tree(model=_tree(layers=nn.ModuleList(layers)), lm_head=head)
    draft = _tree(fc=_linear(), layers=nn.ModuleList([_tree(qkv_proj=_linear())]))
    draft.add_module("lm_head", head)
    return {"": model, "draft.": draft}


def test_the_weights_only_their_own_gemm_reads(weights):
    assert list(weights.dense_weights(_models())) == [
        "model.layers.0.self_attn.in_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.gate_up_proj",
        "model.layers.1.self_attn.fused_qkv_a_proj",
        "model.layers.1.self_attn.o_proj",
        "lm_head",
        "draft.fc",
        "draft.layers.0.qkv_proj",
    ]


@pytest.mark.parametrize("value", [1, 2])
def test_a_weight_two_parameters_share_is_held_once(
    weights, sg, calls, monkeypatch, value
):
    """Its BF16 memory may be gone when the second one comes."""
    own = _linear()
    alias = _linear(weight=own.weight.data)
    assert own.weight is not alias.weight
    _install(weights, monkeypatch, {"": _tree(o_proj=own, fc=alias)}, value)
    assert [entry.name for entry in sg.twelve_bits.values()] == ["o_proj"]
    assert weights.find(own.weight) is weights.find(alias.weight) is not None


def test_what_stays_bf16_whatever_its_values(weights, calls, monkeypatch):
    def why(value, weight=None, name="o_proj", config=None):
        weight = _weight() if weight is None else weight
        return weights.misfit(name, weight, value == 2, config or _config())

    assert why(1) is None is why(2)
    assert "shape" in why(1, _on_gpu(N + 16, K))
    assert "plain" in why(1, _weight().float())
    for view in (_on_gpu(2 * N, K)[:N], _on_gpu(K, N).T):
        assert "larger buffer" in why(1, view)
    shuffled = _weight()
    shuffled.is_shuffled = True
    assert "plain" in why(1, shuffled)
    mapped = torch.from_numpy(np.zeros((N, K), np.int16)).view(BF16)
    assert not mapped.untyped_storage().resizable()  # as another process's memory
    assert why(1, mapped) is None and "another process" in why(2, mapped)
    for name in ("layers.0.qkv_proj", "in_proj", "lm_head"):
        assert why(1, name=name) is None
    assert "draft" in why(2, name="layers.0.qkv_proj")
    assert why(2, name="in_proj") is None is why(2, name="lm_head")
    _switches(monkeypatch, ATOM_KDA_INPROJ_SPLIT_ROWS=64, ATOM_DP_DRAFT_ARGMAX=True)
    assert "SPLIT_ROWS" in why(2, name="in_proj")
    assert "vocabulary" in why(2, name="lm_head")
    alone = _config(parallel_config=SimpleNamespace(data_parallel_size=1))
    assert why(2, name="lm_head", config=alone) is None


def test_a_step_that_may_sample_more_rows_keeps_the_head_in_bf16(weights, calls):
    """13 requests of 7 rows fit the 96 of the tests' table, 14 do not; other weights
    get any row of a pass."""

    def why(value, name="lm_head", **change):
        return weights.misfit(name, _weight(), value == 2, _config(**change))

    assert why(2) is None
    assert "sample more rows" in why(2, max_num_seqs=14)
    assert why(1, max_num_seqs=14) is None is why(2, "in_proj", max_num_seqs=14)
    assert why(2, max_num_seqs=96, speculative_config=None) is None
    assert "sample" in why(2, max_num_seqs=97, speculative_config=None)


def test_servers_that_write_or_share_their_weights_keep_bf16(weights, monkeypatch):
    def why(value, config=None, **change):
        _switches(monkeypatch, **change)
        return weights.refusal(config or _config(), value == 2)

    assert why(1) is None is why(2)
    assert why(1, _config(129)) is None is why(2, _config(128))
    assert "decode server" in why(2, _config(129))
    assert why(1, ATOM_MONO_ENABLE=True) is None
    assert "mono" in why(2, ATOM_MONO_ENABLE=True)
    assert "checksums" in why(2, ATOM_DIAG_DIR="/tmp/x")
    for config, said in (
        (_config(enable_rapidserve=True), "RapidServe"),
        (_config(updates=True), "update"),
    ):
        assert said in why(1, config) and said in why(2, config)


def _install(weights, monkeypatch, models, value, rows=96, rapid=False) -> None:
    _switches(monkeypatch, ATOM_STREAM_GEMM_NF12=value)
    monkeypatch.setattr(weights, "_build", lambda key, config: None)
    config = _config(rows, enable_rapidserve=rapid)
    weights.install(torch.device("cpu"), models, config)


def test_the_log_says_what_is_served_and_what_is_not(
    weights, sg, calls, monkeypatch, caplog
):
    models = _models()
    noise = torch.randint(-(1 << 15), 1 << 15, (N, K), dtype=torch.int16)
    models["draft."].fc = _linear(weight=noise.view(BF16))
    models[""].lm_head = models["draft."].lm_head = _linear((N, 2 * K))
    with caplog.at_level(logging.INFO, logger="atom"):
        _install(weights, monkeypatch, models, 0)
        assert not caplog.records and not sg.twelve_bits
        _install(weights, monkeypatch, models, 1)
    served, *left = caplog.messages
    assert "6 weights in 12 bits" in served and len(sg.twelve_bits) == 6
    head, fc = left
    assert "1 weights (0.00 GB) stay BF16, no kernel for the shape: lm_head" in head
    assert "too many of its groups do not fit: draft.fc" in fc


def test_kernels_are_built_and_loaded_at_start(weights, sg, calls, monkeypatch):
    """Those of the shapes that are held, before the first weight is: nothing compiles
    in a step or inside a capture."""
    done, hold = [], weights.hold
    _switches(monkeypatch, ATOM_STREAM_GEMM_NF12=1)
    for name, does in (("_build", "built"), ("_function", "loaded")):
        monkeypatch.setattr(weights, name, lambda key, _, d=does: done.append((d, key)))
    monkeypatch.setattr(weights, "hold", lambda *a: done.append("held") or hold(*a))
    model = _tree(o_proj=_linear())
    weights.install(torch.device("cpu"), {"": model}, _config())
    keys = [(rows, N, K) for rows in ROWS]
    assert sorted(done[:2]) == [("built", key) for key in keys]
    assert done[2:] == [*(("loaded", key) for key in keys), "held"]


def test_the_numbers_of_the_log(weights, monkeypatch, caplog):
    entry = SimpleNamespace(
        shape=(49376, 7168),
        nbytes=532_000_000,
        encoded=SimpleNamespace(row=range(29_200)),
    )
    monkeypatch.setattr(weights, "find", lambda weight: entry)
    with caplog.at_level(logging.INFO, logger="atom"):
        weights._report({"w": None, "v": None}, {"w": None, "v": None}, [-1, -2], 3)
    (line,) = caplog.messages
    assert "2 weights in 12 bits, 1.06 GB in place of 1.42 GB of BF16" in line
    assert "(0.35 GB less to read), 0.066 % of their groups kept in BF16" in line
    assert "-1.00 GiB allocated, -2.00 GiB reserved; 3.0 s" in line


@pytest.mark.parametrize("value", [1, 2])
def test_a_server_that_cannot_says_why(weights, sg, calls, monkeypatch, caplog, value):
    models = _models()
    with caplog.at_level(logging.WARNING, logger="atom"):
        _install(weights, monkeypatch, models, value, rapid=True)
        monkeypatch.setattr(weights, "_installed", lambda: False)
        _install(weights, monkeypatch, models, value)
    shared, off = caplog.messages
    assert "stay BF16, RapidServe" in shared and "ATOM_STREAM_GEMM are off" in off
    assert not sg.twelve_bits


@pytest.mark.parametrize("rows, warns", [(96, False), (128, True)])
def test_passes_that_would_decode_are_announced(
    weights, calls, monkeypatch, caplog, rows, warns
):
    with caplog.at_level(logging.WARNING, logger="atom"):
        _install(weights, monkeypatch, _models(), 1, rows)
        assert not caplog.records
        weights.held.clear()
        _install(weights, monkeypatch, _models(), 2, rows)
    said = caplog.messages
    assert len(said) == warns
    assert all("--max-num-batched-tokens 96" in line for line in said)


def test_the_head_does_not_bound_a_pass(weights, calls, monkeypatch, caplog):
    """It gets the rows a step samples from, whatever the pass holds."""
    calls.table |= {(128, N, K): calls.table[(96, N, K)]}
    head = _linear((SLICE, K))
    models = {"": _tree(in_proj=_linear(), lm_head=head)}
    with caplog.at_level(logging.WARNING, logger="atom"):
        _install(weights, monkeypatch, models, 2, 128)
        assert weights.is_released(head.weight) and not caplog.records
        weights.held.clear()
        _install(weights, monkeypatch, {"": _tree(o_proj=_linear((SLICE, K)))}, 2, 128)
    (line,) = caplog.messages
    assert "--max-num-batched-tokens 96" in line


@pytest.mark.parametrize("value", [1, 2])
def test_what_the_forms_cost(weights, sg, calls, monkeypatch, value):
    """1 adds the encoded bytes to the weights', 2 leaves the encoded ones alone."""
    models = _models()
    dense = weights.dense_weights(models)
    bf16 = N * K * 2

    def in_memory():
        return sum(w.untyped_storage().nbytes() for w in dense.values())

    assert in_memory() == len(dense) * bf16
    _install(weights, monkeypatch, models, value)
    whole = {1: len(dense), 2: 1}[value]  # the draft's qkv_proj stays
    assert in_memory() == whole * bf16
    assert len(sg.twelve_bits) == {1: len(dense), 2: len(dense) - 1}[value]
    for entry in sg.twelve_bits.values():
        encoded, bound = entry.encoded, entry.bound
        assert encoded.packed.nbytes == bf16 * 3 // 4
        assert bound.list.nbytes == 4 * bound.cap * 16
        assert entry.nbytes == encoded.packed.nbytes + bound.list.nbytes < bf16


def test_a_wrong_encoding_is_never_served(weights, sg, calls, monkeypatch):
    weight, encode = _weight(), weights.nf12.encode

    def damaged(*args):
        encoded = encode(*args)
        encoded.packed[3, 2, 1, 1] ^= 1
        return encoded

    monkeypatch.setattr(weights.nf12, "encode", damaged)
    with pytest.raises(RuntimeError, match="do not decode"):
        weights.hold("w", weight, True)
    assert not sg.twelve_bits and weight.untyped_storage().nbytes() == N * K * 2


def test_every_row_of_the_table_fits_the_kernel(weights, nf12, sg):
    """The static_asserts of nf12.hip and the sizes of the buffers it shares, row by
    row."""
    table = weights.table()
    assert table
    for (rows, n, k), c in table.items():
        bands, chunks = c.split
        assert rows % 16 == 0 and n % 4 == 0 and k % (64 * chunks) == 0
        assert c.WGS % 256 == 0 and 32 % chunks == 0 and (chunks == 1 or c.WGS == 256)
        blocks = k // chunks // 64
        assert min(c.DB, c.DA) >= 3 and blocks > max(c.DB, c.DA)
        edges = nf12.edges(n, bands)
        fragments = -(-int((edges[1:] - edges[:-1]).max()) // 16)
        assert fragments <= 5 * 4 and rows // 16 <= 8  # PLANS, of four waves
        assert -(-fragments // 4) * (rows // 16) <= 32  # a wave's sums in registers
        loads_b, loads_a = -(-fragments * 3 // 2), rows // 8  # 1 KB each
        lds = nf12.ROOM // 64 + c.DA * loads_a + c.DB * loads_b
        assert lds * 1024 <= 160 * 1024
        assert c.SOFT <= (blocks - 2) // math.lcm(c.DA, c.DB) and c.START in (0, 1)
        if chunks > 1:  # `_buffers`: the partial tiles, 256 bytes of flags a band
            tiles = c.WGS * fragments * (rows // 16) * 1024
            assert tiles <= sg.WORKSPACE_BYTES and bands * 256 <= 128 * 64 * 4
    for shape in {key[1:] for key in table}:
        rows = weights._buckets(*shape)
        assert rows[-1] <= sg.MAX_ROWS
        # One list serves all rows of a shape.
        assert len({table[(m, *shape)].split for m in rows}) == 1


def _starts(k: int, chunks: int, groups: int, block: int) -> list[int]:
    """Where in its chunk of K each workgroup of a die begins, and wraps around."""
    blocks, bands = k // chunks // block, groups // 8 // chunks
    return [i * blocks // bands * block for i in range(bands)]


def test_the_sums_run_in_the_order_of_the_bf16_kernels(weights, sg, monkeypatch):
    """Hence the same bits: the same bands, chunks of K and first blocks for every row
    of the table that ``table.csv`` has too."""
    for name in ("kernel.hip", "nf12.hip"):
        source = PATH.with_name(name).read_text()
        assert re.search(r"\(g >> 3\) / S\)? \* KL / \(WGS / 8 / S\)", source), name
    _switches(monkeypatch)
    both = 0
    for (rows, n, k), c in weights.table().items():
        other = sg.table().get((rows, n, k, sg.PLAIN))
        if other is not None:
            assert (c.S, c.WGS, c.START) == (other.S, other.WGS, 0)
            assert _starts(k, *c[:2], 64) == _starts(k, *other[:3])
            both += 1
    assert both


def test_the_arguments_are_the_kernels(weights, nf12):
    """`_List` mirrors `struct Nf`: same names, order and kinds."""
    body = re.search(r"struct Nf \{(.*?)\};", KERNEL.read_text())[1]
    fields = []
    for declaration in filter(str.strip, body.split(";")):
        words = declaration.replace("const", "").replace("*", " * ").split()
        fields.append((words[-1], "*" in words))
    kinds = [(n, t is weights.ctypes.c_void_p) for n, t in weights._List._fields_]
    assert kinds == fields
    entries = re.search(r"#define LST (\d+)", KERNEL.read_text())[1]
    assert int(entries) == nf12.ROOM


def test_a_kernel_is_built_as_its_row_says(weights, nf12, monkeypatch):
    source = KERNEL.read_text()
    monkeypatch.setattr(weights, "_compile", lambda *arguments: arguments)
    monkeypatch.setattr(weights, "_load", lambda *arguments: arguments)
    assert weights.table()
    for key, config in weights.table().items():
        (path, _, defines), symbol, device = weights._function.__wrapped__(key, 3)
        assert path == KERNEL and device == 3
        assert f"void {symbol.decode()}(" in source
        shape = dict(zip(("MR", "NN", "KK"), key, strict=True))
        assert defines == {**shape, **config._asdict(), "LST": nf12.ROOM}
    assert all(re.search(rf"\b{name}\b", source) for name in defines)


@pytest.mark.parametrize(
    "raw, value", [(None, 0), ("", 0), ("0", 0), ("1", 1), (" 2 ", 2)]
)
def test_the_switch(monkeypatch, raw, value):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_STREAM_GEMM_NF12", raising=False)
    if raw is not None:
        monkeypatch.setenv("ATOM_STREAM_GEMM_NF12", raw)
    assert envs.ATOM_STREAM_GEMM_NF12 == value


def test_the_switch_refuses_what_it_does_not_know(monkeypatch):
    from atom.utils import envs

    for raw in ("true", "3", "-1"):
        monkeypatch.setenv("ATOM_STREAM_GEMM_NF12", raw)
        with pytest.raises(ValueError, match="must be 0, 1 or 2"):
            _ = envs.ATOM_STREAM_GEMM_NF12


def test_the_runner_holds_the_weights_before_it_measures_memory():
    """Behind the BF16 kernels, whose hook reads what is held, and before warm-up, from
    whose peak the KV cache is sized."""
    root = PATH.parents[2]
    runner = (root / "model_engine/model_runner.py").read_text()
    kernels = runner.index("            install(self.device)\n")
    held = runner.index("nf12_weights.install(self.device, models, config)")
    assert kernels < held < runner.index("        self._maybe_warmup()\n")
    models = 'models = {"": self.model}', 'models["draft."] = self.drafter.model'
    assert all(line in runner[kernels:held] for line in models)
