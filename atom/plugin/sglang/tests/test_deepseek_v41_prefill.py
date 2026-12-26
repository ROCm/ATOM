# SPDX-License-Identifier: MIT
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def _mi308x():
    if not torch.version.hip or not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return (
        props.gcnArchName.split(":")[0] == "gfx942"
        and props.multi_processor_count == 80
    )


pytestmark = pytest.mark.skipif(not _mi308x(), reason="requires an MI308X")


def _csr(rows):
    offsets = [0]
    slots = []
    for row in rows:
        slots.extend(row)
        offsets.append(len(slots))
    return tuple(
        torch.tensor(x, dtype=torch.int32, device="cuda") for x in (slots, offsets)
    )


def test_sparse_prefill_matches_fp32_with_strided_kv_and_inplace_query():
    from atom.plugin.sglang.attention_backend.deepseek_v41_prefill_kernel import (
        _sparse_attn_prefill_two_source_kernel,
    )

    prefix = [[], [-1, 53], list(range(16)), [8, 8, 1] * 7, [], list(range(33))]
    window = [[], [-1], [0, 1], [22, 2, 22], list(range(17)), list(range(33, 0, -1))]
    generator = torch.Generator().manual_seed(7281)
    q = torch.randn(len(prefix), 16, 512, generator=generator).bfloat16()
    # Keep the physical row strides different from the logical feature width.
    pool = torch.randn(53, 544, generator=generator).bfloat16().cuda()[:, :512]
    ring = torch.randn(43, 528, generator=generator).bfloat16().cuda()[:, :512]
    sink = torch.randn(16, generator=generator)
    scale = 512**-0.5
    refs = []
    pool_cpu, ring_cpu = pool.cpu().float(), ring.cpu().float()
    for row, p, w in zip(q, prefix, window):
        keys = torch.cat(
            (
                pool_cpu[[k for k in p if 0 <= k < len(pool)]],
                ring_cpu[[k for k in w if 0 <= k < len(ring)]],
            )
        )
        scores = row.float() @ keys.T * scale
        weights = torch.cat((scores, sink[:, None]), dim=1).softmax(dim=1)[:, :-1]
        refs.append(weights @ keys)
    slots, offsets = _csr(prefix)
    indices, starts = _csr(window)
    result = q.cuda()
    _sparse_attn_prefill_two_source_kernel[(len(q),)](
        result,
        pool,
        slots,
        offsets,
        ring,
        indices,
        starts,
        sink.cuda(),
        result,
        len(pool),
        len(ring),
        pool.stride(0),
        ring.stride(0),
        scale * 1.4426950408889634,
        True,
        num_warps=2,
        num_stages=1,
        waves_per_eu=2,
    )
    expected = torch.stack(refs)
    actual = result.cpu().float()
    assert torch.equal(actual[:2], expected[:2])
    error = (actual - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-8)
    assert error.max() < 0.012


def test_sparse_prefill_selects_only_eager_extend(monkeypatch):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    from atom.models.deepseek_v41 import attention
    from atom.plugin.sglang.attention_backend import deepseek_v41_prefill as dispatch
    from atom.plugin.sglang.attention_backend import (
        deepseek_v41_prefill_kernel as kernels,
    )
    from atom.plugin.sglang.runtime.context import bind_current_forward_batch

    fallback = Mock()
    monkeypatch.setattr(
        attention, "sparse_attn_v4_paged_2src", lambda *a, **kw: fallback(*a, **kw)
    )
    launched = Mock()

    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kw: launched(grid)

    monkeypatch.setattr(kernels, "_sparse_attn_prefill_two_source_kernel", Kernel())
    dispatch.install_mi308x_prefill()
    fn = attention.sparse_attn_v4_paged_2src
    dispatch.install_mi308x_prefill()
    assert attention.sparse_attn_v4_paged_2src is fn
    q = torch.empty((8192, 16, 512), dtype=torch.bfloat16, device="cuda")
    cache = q[:1, 0, :]
    sink = torch.zeros(16, device="cuda")
    slots = torch.empty(8192 * 17, dtype=torch.int32, device="cuda")
    ptr = torch.zeros(8193, dtype=torch.int32, device="cuda")

    def call(rows, **extra):
        x = q[:rows]
        offsets = ptr[: rows + 1]
        return fn(
            x,
            cache,
            slots,
            offsets,
            cache,
            slots,
            offsets,
            sink,
            512**-0.5,
            out=x,
            **extra,
        )

    with bind_current_forward_batch(SimpleNamespace(forward_mode=ForwardMode.EXTEND)):
        for n in (4096, 8192):
            assert call(n).data_ptr() == q.data_ptr()
            launched.assert_called_with((n,))
        assert call(192) is fallback.return_value
        assert call(4096, prefix="diagnostic") is fallback.return_value
        assert fallback.call_args.kwargs["prefix"] == "diagnostic"
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert call(4096) is fallback.return_value
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with bind_current_forward_batch(
        SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
    ):
        assert call(4096) is fallback.return_value
    assert call(4096) is fallback.return_value
    assert launched.call_count == 2 and fallback.call_count == 5
