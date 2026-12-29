# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_MINIMAX_M3_LAST_LAYER_RING_ROWS on gfx1250, at one rank's heads (TP 1): what the draft's rings and the LM head
read of a prefill's last layer has the same bits whether the layer runs every row or only those.

The rows are the draft builder's own (`DraftWindowStateBuilder.read_rows`): the attention and the caches over them, the
final norm's residual output against what the drafter's hook adds up, and the op in a token graph recorded on a dummy
step and replayed on live ones.
"""

from types import SimpleNamespace

import pytest
import test_dspark_ctx_ring_rows_gpu as ring_gpu
import test_minimax_m3_last_layer_rows_gpu as logit_gpu
import torch

from atom.model_ops import layernorm
from atom.model_ops.minimax_m3 import last_rows
from atom.models.minimax_m3 import model as mm
from atom.utils import region_graph

pytestmark = pytest.mark.arch("gfx1250")
flags, toy = logit_gpu.flags, logit_gpu.toy  # fixtures

# (tokens cached by an earlier step, tokens of this one): requests read whole, one of them a single token, around a
# prompt longer than a ring, of whose first rows only those sharing a tile with the request in front are read
REQUESTS = ((2100, 30), (3000, 9000), (384, 128), (5000, 1))
PAD = 57
ROWS = sum(new for _, new in REQUESTS) + PAD


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("ATOM_MINIMAX_M3_LAST_LAYER_RING_ROWS", "1")


def read_rows(requests, pad):
    """The draft builder's `ReadRows` of a prefill of ``requests``."""
    builder = ring_gpu.state_builder()
    chunks = [(r, c, c + n) for r, (c, n) in enumerate(requests)]
    ring_gpu.stage(builder, chunks, pad)
    return builder.read_rows


def bits(t):
    return t.view(torch.uint8)


@torch.inference_mode()
def test_the_read_rows_attend_with_the_bits_of_every_row(monkeypatch, flags):
    batch = len(REQUESTS)
    every, last, table, qkv = logit_gpu.rigs(monkeypatch, REQUESTS, batch, 1 << 16)
    read = read_rows(REQUESTS, PAD)
    kept = read.index[: read.rows]
    assert read.rows < len(read.index) <= ROWS / 2 and len(read.seq_lens) == batch + 1
    x = qkv(ROWS)
    for mxfp8 in (False, True):
        step = REQUESTS, table, batch, PAD
        _, positions = logit_gpu.make_step(monkeypatch, every.cache, *step)
        want = logit_gpu.attend(every, positions, x, mxfp8)

        ctx, positions = logit_gpu.make_step(monkeypatch, last.cache, *step)
        ctx.attn_metadata.read_rows = read
        rows = last_rows.read_rows(ctx, logit_gpu.NKV)
        got = last.impl.forward_rows(
            *logit_gpu.split(x), positions, x.clone(), None, rows, mxfp8_out=mxfp8
        )
        torch.cuda.synchronize()

        for a, b in zip(last.pools, every.pools):
            assert torch.equal(a, b)
        (all_ids, all_lens), (some_ids, some_lens) = (
            every.selected.pop(),
            last.selected.pop(),
        )
        some_ids, all_ids = some_ids[:, : read.rows], all_ids[:, kept]
        assert torch.equal(some_ids.sort().values, all_ids.sort().values)
        nkv = logit_gpu.NKV
        some_lens, all_lens = some_lens.view(-1, nkv), all_lens.view(-1, nkv)
        assert torch.equal(some_lens[: read.rows], all_lens[kept])
        for a, b in zip(*((t,) if not mxfp8 else t for t in (got, want))):
            assert torch.equal(bits(a[: read.rows]), bits(b[kept])) and bits(b).any()


@torch.inference_mode()
def test_a_tie_of_two_blocks_goes_as_among_every_row(monkeypatch, flags):
    """Blocks of the same keys, at a context and a step size whose selector settles ties otherwise than the one for as
    few rows as a ring's."""
    cached, new = 140_000, 16_384
    every, last, table, qkv = logit_gpu.rigs(
        monkeypatch, [(0, cached + new)], 1, cached + new + logit_gpu.PAGE
    )
    g = torch.Generator(device="cuda").manual_seed(5)
    for plane in every.pools:  # any codes, every scale 1
        plane.random_(0, 256, generator=g)
    cache = every.cache["layer_0"]
    for scale in (every.impl.index_scale, cache.k_scale, cache.v_scale):
        scale.view(torch.uint8).fill_(0x38)
    keys = every.impl.index_cache
    same = torch.randint(0, 40, (len(keys),), generator=g, device="cuda")
    keys.copy_(keys[same].clone())
    for a, b in zip(last.pools, every.pools):
        a.copy_(b)

    step, x = (((cached, new),), table, 1), qkv(new)
    _, positions = logit_gpu.make_step(monkeypatch, every.cache, *step)
    want = logit_gpu.attend(every, positions, x, True)
    ctx, positions = logit_gpu.make_step(monkeypatch, last.cache, *step)
    ctx.attn_metadata.read_rows = read = read_rows(step[0], 0)
    rows, kept = last_rows.read_rows(ctx, logit_gpu.NKV), read.index[: read.rows]
    got = last.impl.forward_rows(
        *logit_gpu.split(x), positions, x.clone(), None, rows, mxfp8_out=True
    )
    (some_ids, _), (all_ids, _) = last.selected.pop(), every.selected.pop()
    some_ids, all_ids = some_ids[:, : read.rows], all_ids[:, kept]
    assert torch.equal(some_ids.sort().values, all_ids.sort().values)
    for a, b in zip(got, want):
        assert torch.equal(bits(a[: read.rows]), bits(b[kept]))


@pytest.mark.parametrize("fly", ["0", "1"])
@pytest.mark.parametrize("rows", [8, 512, 4608])
@torch.inference_mode()
def test_the_final_norms_residual_is_the_hooks_sum(monkeypatch, rows, fly):
    """The decode, small and large rows of the kernels behind `MiniMaxM3Model._final_norm`."""
    monkeypatch.setenv("ATOM_MINIMAX_M3_FLY_NORM", fly)
    monkeypatch.setattr(layernorm, "get_tensor_model_parallel_world_size", lambda: 1)
    norm = layernorm.GemmaRMSNorm(6144, eps=1e-6).cuda()
    norm.weight.data = (torch.randn(6144, device="cuda") * 0.3).bfloat16()
    model = SimpleNamespace(norm=norm, norm_input_reduced=False)
    x = torch.randn(2, rows, 6144, device="cuda")
    x *= 2.0 ** torch.randint(-6, 10, (2, rows, 1), device="cuda")
    x, residual = x.bfloat16()
    summed = x + residual
    _, stream = mm.MiniMaxM3Model._final_norm(model, x, residual)
    assert torch.equal(stream, summed)


@pytest.mark.parametrize("direct", ["0", "1"])
@torch.inference_mode()
def test_a_recorded_token_graph_fills_the_tap(monkeypatch, toy, direct):
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_DIRECT_OUTPUT", direct)
    hidden = logit_gpu.HIDDEN
    toy.tapped = True
    toy.take_tap(torch.empty(ROWS, hidden, dtype=torch.bfloat16, device="cuda"))
    table = torch.zeros(4, 512, dtype=torch.int32, device="cuda")
    x = torch.randn(ROWS, hidden, device="cuda").bfloat16()
    positions = torch.zeros(ROWS, dtype=torch.int64, device="cuda")
    ctx, _ = logit_gpu.make_step(monkeypatch, {}, [(0, ROWS)], table, 1)
    ctx.context.is_dummy_run = True
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        logit_gpu._forward(positions, x)
        pool = torch.cuda.graph_pool_handle()
        segments, _ = region_graph._record_segments(
            logit_gpu._forward, positions, x, pool=pool
        )
    torch.cuda.current_stream().wait_stream(stream)

    # a step that ends prompts, one that ends none, and one of a ring's rows: every row
    for requests, finals in (
        (REQUESTS, 4),
        (((0, 9000),), 0),
        (((700, 4000),), 1),
        (REQUESTS, 1),
    ):
        pad = ROWS - sum(new for _, new in requests)
        ctx, _ = logit_gpu.make_step(
            monkeypatch, {}, requests, table, len(requests), pad
        )
        ctx.attn_metadata.read_rows = read = read_rows(requests, pad)
        sync = SimpleNamespace(max_final_requests_across_dp=finals)
        ctx.context.forward_mode = SimpleNamespace(sync=sync)
        x.copy_(torch.randn_like(x))
        toy.tap.fill_(torch.nan)
        if read is None:  # the toy attention takes a step on every row as it is
            assert requests == ((700, 4000),)
            kept = torch.arange(ROWS, device="cuda")
        else:
            kept = read.index[: read.rows]
        got = segments.replay().clone()
        h, residual = x * 2, x + 1
        assert torch.equal(toy.tap[kept], ((h * 5 + residual) + residual)[kept])
        assert int(toy.tap.isnan().all(-1).sum()) == ROWS - len(kept)
        if finals:
            head = torch.tensor([n for _, n in requests], device="cuda").cumsum(0) - 1
            assert torch.equal(got[head], logit_gpu._expected(x)[head])
