# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("sglang")
from aiter.jit.utils import chip_info

from atom.plugin.sglang.runtime import long_prefix_attention as long_prefix
from atom.plugin.sglang.runtime.context import bind_current_forward_batch


@pytest.mark.parametrize(
    ("mode", "size", "prefix", "expected"),
    [
        ("EXTEND", 1, [8192], True),
        ("EXTEND", 1, (8191,), False),
        ("EXTEND", 2, [8192, 8192], False),
        ("EXTEND", 1, None, False),
        ("DECODE", 1, [8192], False),
    ],
)
def test_mark_long_prefix_batch(mode, size, prefix, expected):
    batch = SimpleNamespace(
        forward_mode=getattr(long_prefix.ForwardMode, mode),
        batch_size=size,
        extend_prefix_lens_cpu=prefix,
    )
    long_prefix.mark_long_prefix_batch(batch)
    assert batch._atom_v41_long_prefix is expected


@pytest.mark.parametrize("xcds", [None, 4])
def test_install_and_cpu_fallback(monkeypatch, xcds):
    backend = long_prefix.paged_2src
    original = Mock(_atom_v41_long_prefix=False)
    monkeypatch.setattr(backend, "_sparse_attn_v4_paged_2src_triton", original)
    monkeypatch.setattr(backend, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(backend, "_cu_count", lambda: 80)

    def xcd_count(default):
        assert default == 0
        return default if xcds is None else xcds

    monkeypatch.setattr(chip_info, "get_num_xcds", xcd_count, raising=False)
    long_prefix.install_long_prefix_attention()
    attend = backend._sparse_attn_v4_paged_2src_triton
    if xcds is None:
        assert attend is original
        return
    assert attend is not original
    long_prefix.install_long_prefix_attention()
    assert backend._sparse_attn_v4_paged_2src_triton is attend
    q = torch.empty((), device="cpu", dtype=torch.bfloat16).expand(3073, 16, 512)
    out = object()
    args = (q, None, None, None, None, None, None, None, 1.0)
    with bind_current_forward_batch(SimpleNamespace(_atom_v41_long_prefix=True)):
        assert attend(*args, out=out) is original.return_value
    original.assert_called_once_with(*args, out=out)


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm"
)
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_long_prefix_kernel_matches_dense_attention(index_dtype):
    backend = long_prefix.paged_2src
    if backend.get_gfx_runtime() != "gfx942" or backend._cu_count() != 80:
        pytest.skip("requires the MI308X launch configuration")
    generator = torch.Generator().manual_seed(1218)

    def activations(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.float32).bfloat16()

    pool = activations(73, 512)
    ring = activations(131, 512)
    sink = torch.randn(16, generator=generator, dtype=torch.float32)
    prefix = [torch.arange(512) % len(pool) for _ in range(2)]
    prefix += [torch.tensor([], dtype=torch.long), torch.tensor([1, -1, 3])]
    window = [torch.arange(128) % len(ring) for _ in range(2)]
    window += [torch.tensor([], dtype=torch.long), torch.tensor([len(ring), 7])]
    prefix[1][0] = 2**32 + 1 if index_dtype == torch.int64 else 2**31 - 1
    window[1][-1] = -1
    q = activations(len(prefix), 16, 512)
    scale = 512**-0.5
    reference = []
    for row, p, w in zip(q, prefix, window):
        keys = torch.cat(
            [pool[p[(p >= 0) & (p < len(pool))]], ring[w[(w >= 0) & (w < len(ring))]]]
        ).float()
        logits = (row.float() @ keys.T) * scale
        probs = torch.cat((logits, sink[:, None]), dim=1).softmax(1)[:, :-1]
        reference.append(probs @ keys)
    expected = torch.stack(reference)

    def csr(rows):
        offsets = torch.tensor([0] + [len(r) for r in rows]).cumsum(dim=0)
        return tuple(
            v.to(device="cuda", dtype=index_dtype) for v in (torch.cat(rows), offsets)
        )

    indices, offsets = csr(prefix)
    slots, starts = csr(window)
    values, cache, bias = pool.cuda(), ring.cuda(), sink.cuda()
    for in_place in (False, True):
        query = q.cuda()
        out = query if in_place else torch.empty_like(query)
        long_prefix._launch(
            (query, values, indices, offsets, cache, slots, starts, bias, scale), out
        )
        actual = out.cpu().float()
        torch.testing.assert_close(actual[2], expected[2], atol=0, rtol=0)
        relative_error = (actual - expected).norm(dim=-1) / expected.norm(
            dim=-1
        ).clamp_min(1e-6)
        assert relative_error.max() < 0.012
