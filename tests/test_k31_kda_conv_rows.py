# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The K3.1 prefill kernel over a drafting deployment's conv pool, and the steps that
keep the stock kernels.

The kernel walks `[slots, 3, channels]` by the tensor's strides. A deployment
with a drafter keeps `num_spec` more rows a slot, and a P/D prefill is such a
deployment: before `_k31_conv_rows` that sent every one of its KDA layers to the
stock kernels, without a word."""

import contextlib
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

SLOTS, CHANNELS, KERNEL = 5, 12, 4
kimi = None


@pytest.fixture(scope="module", autouse=True)
def imported_modules():
    global kimi
    with atom_without_aiter() as load:
        kimi = load("atom.models.kimi_k3.model")
        yield
    kimi = None


def kernel_writes(conv_state, slot, rows):
    """`conv1d_fast._new_state`: row r of `slot` at `slot * stride(0) + r * stride(1)`
    past the tensor's first element, channel stride 1."""
    assert conv_state.stride(2) == 1
    flat = torch.as_strided(
        conv_state,
        (conv_state.untyped_storage().nbytes() // conv_state.element_size(),),
        (1,),
        0,
    )
    base = conv_state.storage_offset()
    for r, row in enumerate(rows):
        at = base + slot * conv_state.stride(0) + r * conv_state.stride(1)
        flat[at : at + CHANNELS] = row


@pytest.mark.parametrize("num_spec", [0, 3, 6])
def test_the_kernel_updates_the_committed_rows_and_no_others(num_spec):
    pool = torch.randn(SLOTS, KERNEL - 1 + num_spec, CHANNELS)
    before, weight = pool.clone(), torch.ones(CHANNELS, KERNEL)
    view = kimi._k31_conv_rows(pool, weight)
    assert view.shape == (SLOTS, KERNEL - 1, CHANNELS)
    new = torch.arange(3 * CHANNELS, dtype=pool.dtype).view(3, CHANNELS)
    kernel_writes(view, slot=2, rows=new)
    # Where a resumed prefill, a checkpoint and a decode read it: rows [0, 3).
    assert torch.equal(pool[2, :3], new)
    assert torch.equal(pool[2, 3:], before[2, 3:])
    others = [0, 1, 3, 4]
    assert torch.equal(pool[others], before[others])


@pytest.mark.parametrize("kernel, width", [(5, 4), (4, 2), (3, 2)])
def test_a_conv_the_kernel_does_not_cover_keeps_the_stock_path(kernel, width):
    pool, weight = torch.zeros(SLOTS, width, CHANNELS), torch.ones(CHANNELS, kernel)
    assert kimi._k31_conv_rows(pool, weight) is None


class StockPath(Exception):
    pass


@pytest.mark.parametrize(
    "checkpoints, served",
    [
        (None, True),
        ({}, True),
        ({"kda_tokens": None}, False),
        ({"kda_split": None}, False),
    ],
    ids=["none", "end-only", "heads", "split"],
)
@pytest.mark.parametrize("host_bounds", [False, True])
def test_a_checkpoint_inside_a_prompt_keeps_the_stock_kernels(
    monkeypatch, checkpoints, served, host_bounds
):
    """The kernel carries every prompt from end to end. A state inside one comes from a
    second run of the head or from a cut recurrence (`_kda_route`), which it has not."""
    heads, dim, rows = 2, 4, 5
    width = heads * dim
    kernel, written = [], []

    def kda(*args):
        kernel.append(args)
        return torch.zeros(rows, heads, dim)

    def stock(*args):
        raise StockPath

    monkeypatch.setattr(kimi._k31_kern, "kda", kda)
    monkeypatch.setattr(kimi, "rearrange", lambda x, *_, **__: x)
    monkeypatch.setattr(
        kimi, "write_state_checkpoints", lambda *a, **_: written.append(a)
    )
    fused = torch.zeros(rows, 4 * width + heads + dim)
    layer = object.__new__(kimi.KimiKDAAttention)
    layer.__dict__.update(
        layer_num=0,
        head_dim=dim,
        num_local_heads=heads,
        local_proj_size=width,
        fuse_f_a_quant=False,
        conv_weight=torch.ones(3 * width, KERNEL),
        A_log=None,
        dt_bias=None,
        _kda_gate_lower_bound=0.0,
        o_norm=SimpleNamespace(quant_type=None, weight=None, variance_epsilon=1e-6),
        o_proj=lambda x: x,
        _run_in_proj=lambda x, _: (fused[:, : 4 * width], fused[:, 4 * width :], None),
        _f_b_of_view=lambda _: torch.zeros(rows, width),
        _conv=stock,
    )
    bounds = torch.tensor([0, rows])
    if checkpoints is not None:
        names = ("rows", "slots", "offs", "is_end", "runtime", "h_rows")
        checkpoints = dict.fromkeys(names) | checkpoints
    metadata = SimpleNamespace(
        num_actual_tokens=rows,
        num_prefills=1,
        num_decodes=0,
        non_spec_state_indices_tensor=torch.tensor([2]),
        non_spec_state_indices_in_tensor=torch.tensor([1]),
        non_spec_query_start_loc=bounds.clone(),
        non_spec_query_start_loc_cpu=bounds if host_bounds else None,
        has_initial_state=torch.tensor([True]),
        ssm_checkpoints=checkpoints,
        ssm_conv_state_len=KERNEL - 1,
    )
    cache = SimpleNamespace(
        k_cache=torch.zeros(SLOTS, KERNEL - 1, 3 * width),
        v_cache=torch.zeros(SLOTS, heads, dim, dim),
    )
    monkeypatch.setattr(
        kimi,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata=SimpleNamespace(kda_metadata=metadata),
            kv_cache_data={"layer_0": cache},
        ),
    )

    with contextlib.nullcontext() if served else pytest.raises(StockPath):
        layer._forward_impl(torch.zeros(rows, 16))

    assert len(kernel) == served and len(written) == (
        served and checkpoints is not None
    )
    if served:
        args = kernel[0]
        assert args[6] is cache.v_cache and args[7] is metadata.non_spec_query_start_loc
        assert torch.equal(args[8], bounds) and (args[8] is bounds) is host_bounds
        assert [int(slots) for slots in args[9:11]] == [2, 1]  # written, read
