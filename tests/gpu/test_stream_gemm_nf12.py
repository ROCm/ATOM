# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_STREAM_GEMM_NF12 on a GPU: nf12.hip gets every value of a weight back from its 12
bits; its products beside the BF16 kernels' and float64, eager and in a graph; the BF16
memory given back, and decoded for a call without a kernel."""

import logging
from types import SimpleNamespace

import pytest
import torch
from aiter import tuned_gemm
from aiter.tuned_gemm import tgemm
from torch import nn

from atom.model_ops import stream_gemm
from atom.model_ops.stream_gemm import nf12_weights

pytestmark = pytest.mark.arch("gfx950")

BF16, FP32, CUDA = torch.bfloat16, torch.float32, torch.device("cuda")
SHAPES = sorted({key[1:] for key in nf12_weights.table()})
ROWS = (1, 7, 28, 42, 63, 64, 77, 80, 91, 96, 112, 128)


@pytest.fixture(scope="module", autouse=True)
def installed():
    """The hook in front of AITER's GEMM, for this module's tests alone."""
    assert stream_gemm._gfx950_256(), "the kernels are for a GPU of 256 CUs"
    native = tuned_gemm._gemm_a16w16
    assert stream_gemm.install(CUDA)
    yield
    tuned_gemm._gemm_a16w16 = native


@pytest.fixture(autouse=True)
def nothing_held():
    yield
    stream_gemm.twelve_bits.clear()
    torch.cuda.empty_cache()


def _weight(n: int, k: int, seed: int = 1) -> torch.Tensor:
    """Rows of different scales; one group in a thousand or two has a value far below its
    row's window and stays BF16."""
    g = torch.Generator(CUDA).manual_seed(seed)
    scale = torch.randint(-12, -3, (n, 1), device=CUDA, generator=g).float().exp2()
    weight = torch.randn(n, k, device=CUDA, generator=g) * scale
    # Half as many in the output head: its bands are the widest, 320 columns, and hold no
    # more of them than the others'.
    share = 5e-4 if n > 100_000 else 1e-3
    far = torch.rand(n, k // 8, 1, device=CUDA, generator=g) < share
    far = (far & (torch.arange(8, device=CUDA) == 3)).view(n, k)
    return torch.where(far, weight * 2.0**-20, weight).to(BF16)


def _held(n: int, k: int) -> torch.Tensor:
    weight = _weight(n, k)
    entry = nf12_weights.hold("a weight", weight, release=False)
    assert entry is not None and len(entry.encoded.row) > n * k // 8 // 2000
    return weight


def _order(k: int, chunks: int, groups: int, block: int = 64, start: int = 0) -> tuple:
    """What the bits of a product depend on: the split, and where in its chunk of K each
    workgroup of a die begins (``start`` 1: all at 0)."""
    blocks, bands = k // chunks // block, groups // 8 // chunks
    first = [i * blocks // bands * block * (1 - start) for i in range(bands)]
    return chunks, groups, first


def _error(result, reference) -> float:
    return ((result.double() - reference).norm() / reference.norm()).item()


@pytest.mark.parametrize("n, k", SHAPES)
def test_the_kernel_gets_every_value(n, k):
    """Rows of the identity: the product is the weight's columns themselves."""
    weight = _held(n, k)
    for m in nf12_weights._buckets(n, k):
        # Every column at the largest bucket, the first and the last ones at the others.
        most = m == nf12_weights._buckets(n, k)[-1]
        for first in range(0, k, m) if most else (0, k - m):
            column = torch.arange(first, min(first + m, k), device=CUDA)
            x = torch.zeros(len(column), k, dtype=BF16, device=CUDA)
            x[torch.arange(len(column), device=CUDA), column] = 1.0
            assert torch.equal(nf12_weights.serve(x, weight), weight[:, column].T)


@pytest.mark.parametrize("n, k", SHAPES)
def test_products_beside_the_bf16_kernels(n, k):
    """The BF16 stream kernel's bits where that splits the product alike, no larger error
    than AITER's elsewhere; the same from a graph."""
    weight = _held(n, k)
    copy = weight.clone()  # not held: BF16
    exact = copy.double().T
    alike = 0
    for num_tokens in ROWS:
        key = nf12_weights.lookup(num_tokens, n, k)
        if key is None:  # the output head's kernels end at 96
            assert n in (163840, 20480) and num_tokens > 96
            continue
        config = nf12_weights.table()[key]
        order = _order(k, config.S, config.WGS, start=config.START)
        x = torch.randn(num_tokens, k, device=CUDA).to(BF16)
        out = tgemm.mm(x, weight, None, otype=BF16)
        assert torch.equal(out, nf12_weights.serve(x, weight))
        in_bf16 = tgemm.mm(x, copy, None, otype=BF16)
        other = stream_gemm.lookup(num_tokens, n, k)
        if other and _order(k, *other[:3]) == order:
            assert torch.equal(out, in_bf16)
            alike += 1
        reference = x.double() @ exact
        assert _error(out, reference) <= 1.1 * _error(in_bf16, reference)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            again = tgemm.mm(x, weight, None, otype=BF16)
        for _ in range(3):
            graph.replay()
        assert torch.equal(out, again)
    assert alike or not any(key[1:3] == (n, k) for key in stream_gemm.table())


@pytest.mark.parametrize("n, k", SHAPES)
def test_rows_of_a_wider_tensor(n, k):
    weight = _held(n, k)
    wide = torch.randn(63, k + 96, device=CUDA).to(BF16)
    out = stream_gemm.mm_strided(wide[:, 96:], weight)
    assert torch.equal(out, nf12_weights.serve(wide[:, 96:].contiguous(), weight))


@pytest.mark.parametrize("n, k", SHAPES)
def test_without_the_bf16_memory(n, k):
    """The memory goes back to the driver and the GEMM stays; a call without a kernel gets
    the weight's own values."""
    # From the host, for a segment of its own as a model's weight has: as made on the GPU
    # it lies in that of a larger temporary, whose rest the 12 bits would then take.
    values = _weight(n, k).cpu()
    torch.cuda.empty_cache()
    weight = values.to(CUDA)
    bf16 = weight.nbytes
    x = torch.randn(63, k, device=CUDA).to(BF16)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    entry = nf12_weights.hold("a weight", weight, release=True)
    torch.cuda.empty_cache()
    after = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    less = bf16 - entry.nbytes
    assert before[0] - after[0] == pytest.approx(less, abs=8 << 20)
    assert before[1] - after[1] >= less - (28 << 20)  # a segment for the lists
    assert weight.data_ptr() == 0 and weight.shape == (n, k)
    out = tgemm.mm(x, weight, None, otype=BF16)
    assert torch.equal(nf12_weights.bf16(weight).cpu(), values)
    # AITER's GEMM, with FP32 output: from a decoded copy, then from the values.
    decoded = tgemm.mm(x, weight, None, otype=FP32)
    values = values.to(CUDA)
    assert torch.equal(decoded, tgemm.mm(x, values, None, otype=FP32))
    nf12_weights.hold("its values", values, release=False)
    assert torch.equal(out, tgemm.mm(x, values, None, otype=BF16))


def test_the_weights_of_a_model(monkeypatch, caplog):
    """`install` holds what fits, says so, and leaves a weight whose groups do not."""
    n, k = min(SHAPES, key=lambda shape: shape[0] * shape[1])
    noise = torch.randint(-(1 << 15), 1 << 15, (n, k), dtype=torch.int16, device=CUDA)
    model = nn.Module()
    for name, weight in (
        ("in_proj", _weight(n, k)),
        ("o_proj", _weight(n, k, seed=2)),
        ("fc", noise.view(BF16)),
    ):
        layer = nn.Module()
        layer.weight = nn.Parameter(weight, requires_grad=False)
        model.add_module(name, layer)
    monkeypatch.setenv("ATOM_STREAM_GEMM_NF12", "2")
    monkeypatch.setattr(nf12_weights, "refusal", lambda config, release: None)
    config = SimpleNamespace(
        max_num_batched_tokens=stream_gemm.MAX_ROWS,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        sequence_parallel_size=1,
    )
    with caplog.at_level(logging.INFO, logger="atom"):
        nf12_weights.install(CUDA, {"": model}, config)
    served, left = [m for m in caplog.messages if "NF12" in m]
    assert "2 weights in 12 bits" in served and "do not fit: fc" in left
    assert nf12_weights.is_released(model.in_proj.weight)
    assert nf12_weights.is_released(model.o_proj.weight)
    assert not nf12_weights.is_released(model.fc.weight)
