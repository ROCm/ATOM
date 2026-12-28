# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""index_stream.prefill_topk_fp4 on the GPU: its ids against an exact top-K of the
logits in fp64, for requests from one row to thousands and from one key to 60,000 in
one launch. Pages and keys no row may see hold values that would win."""

import pytest
import torch

from atom.model_ops import stream_gemm
from atom.model_ops.index_stream import prefill_topk_fp4 as fp4

pytestmark = pytest.mark.arch("gfx950")

TOPK = 2048
LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Keys before a request's rows, and its rows: prompts shorter than K and just longer,
# a single row, blocks of rows that end within a request.
REQUESTS = ((0, 1), (0, 2300), (3500, 200), (20000, 9), (1000, 1), (60000, 700))
HUGE = 147  # the scale 2^20 of what no row may see


def values_of(codes, scales):
    """`[.., 128]` fp64 of 4-bit codes and `[.., 4]` E8M0 scales."""
    levels = torch.tensor(LEVELS, dtype=torch.float64, device=codes.device)
    scale = torch.exp2(scales.double() - 127).masked_fill(scales == 255, torch.nan)
    value = torch.cat((levels, -levels))[codes.long()]
    return value * scale.repeat_interleave(32, dim=-1)


def packed(codes):
    return (codes[..., 0::2] | codes[..., 1::2] << 4).to(torch.uint8)


class Step:
    """Random rows and keys in the layouts of the gfx950 index, and their fp64 values."""

    def __init__(self, block, requests=REQUESTS, seed=0):
        self.block, self.requests = block, requests
        cuda = {"device": "cuda"}
        rng = torch.Generator("cuda").manual_seed(seed)
        ints = lambda low, high, *shape: torch.randint(
            low, high, shape, generator=rng, dtype=torch.uint8, **cuda
        )
        rows = sum(count for _, count in requests)
        contexts = [before + count for before, count in requests]
        codes, scales = ints(0, 16, rows, 32, 128), ints(124, 128, rows, 32, 4)
        self.query = values_of(codes, scales)
        self.q = packed(codes)
        self.q_scale = scales.view(rows, 32, 2, 2).permute(0, 3, 1, 2).contiguous()
        weights = torch.randn(rows, 32, generator=rng, **cuda)
        self.weights = weights.to(torch.bfloat16)
        blocks = [-(-context // block) for context in contexts]
        groups, width = block // 64, max(blocks) + 3
        order = torch.randperm(sum(blocks) + 4, generator=rng, **cuda).int()
        self.kv_cache = ints(0, 256, len(order) * groups, 4, 64, 16)
        self.kv_scale = torch.full((len(order) * groups, 2, 32, 4), HUGE, **cuda)
        self.kv_scale = self.kv_scale.to(torch.uint8)
        # Behind a request's last block its table names blocks of others.
        self.tables = order[ints(0, 255, len(requests), width).long() % len(order)]
        self.keys, first = [], 0
        for table, context, count in zip(self.tables, contexts, blocks):
            table[:count] = order[first : first + count]
            first += count
            codes = ints(0, 16, count * block, 128)
            scales = ints(124, 128, count * block, 4)
            scales[context:] = HUGE
            at = table[:count, None].long() * groups + torch.arange(groups, **cuda)
            lanes = packed(codes).view(-1, 64, 4, 16).transpose(1, 2)
            self.kv_cache[at.flatten()] = lanes
            planes = scales.view(-1, 2, 32, 2, 2).permute(0, 4, 2, 3, 1)
            self.kv_scale[at.flatten()] = planes.reshape(-1, 2, 32, 4)
            self.keys.append(values_of(codes, scales)[:context])
        ends = [torch.arange(b + 1, b + n + 1, **cuda) for b, n in requests]
        self.row_ends = torch.cat(ends).int()
        self.rows = tuple(count for _, count in requests)
        starts = torch.tensor([0, *self.rows], **cuda)
        self.starts = starts.cumsum(0).int()
        self.contexts = tuple(contexts)

    def ids(self):
        rows = sum(self.rows)
        elements = fp4.workspace_elements(rows, len(self.rows))
        ids = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
        workspace = torch.full((elements,), torch.nan, device="cuda")
        call = (self.q, self.q_scale, self.kv_cache, self.kv_scale, self.weights)
        call += (self.tables, self.starts, self.row_ends, ids, workspace)
        said = {"block_rows": self.block, "request_rows": self.rows}
        said["request_keys"] = self.contexts
        assert fp4.topk_refusal(*call, **said) is None
        return ids, int(fp4.topk_prefill_fp4(*call, **said))

    def check(self, ids, tolerance=2e-6):
        """Every row has as many ids as it can, each once, and none whose logit lies
        below its K-th best by more than `tolerance` of its largest."""
        first = 0
        for keys, count in zip(self.keys, self.rows):
            for lo in range(first, first + count, 256):
                span = slice(lo, min(lo + 256, first + count))
                logits = torch.zeros(span.stop - lo, len(keys), dtype=torch.float64)
                logits = logits.to("cuda")
                for head in range(32):
                    dots = (self.query[span, head] @ keys.T).clamp_(min=0)
                    logits += dots * self.weights[span, head, None].double()
                self.check_rows(ids[span].long(), logits, span, tolerance)
            first += count

    def check_rows(self, ids, logits, span, tolerance):
        ends = self.row_ends[span, None].long()
        want = ends.clamp(max=TOPK)
        place = torch.arange(TOPK, device="cuda")
        assert torch.equal(ids >= 0, place < want)
        assert (ids < ends).all() and (ids[place >= want] == -1).all()
        ordered = ids.sort(dim=1).values
        assert (ordered[:, 1:] > ordered[:, :-1])[ordered[:, 1:] >= 0].all()
        unseen = torch.arange(logits.shape[1], device="cuda") >= ends
        logits = logits.masked_fill(unseen, -torch.inf)
        best = logits.topk(min(TOPK, logits.shape[1]), dim=1).values.gather(1, want - 1)
        chosen = logits.gather(1, ids.clamp(min=0)).masked_fill(ids < 0, torch.inf)
        largest = logits.masked_fill(unseen, 0).abs().amax(dim=1, keepdim=True)
        assert (chosen >= best - tolerance * largest).all()


@pytest.mark.parametrize("block", [64, 128])
def test_the_best_keys_of_every_row(block):
    step = Step(block)
    ids, twice = step.ids()
    step.check(ids)
    assert twice <= len(ids) // 100


def test_rows_whose_threshold_says_nothing_are_scored_again():
    """All logits of a row without weights are equal: its list runs over."""
    step = Step(128, ((40000, 40), (500, 20)), seed=1)
    step.weights[::4] = 0
    ids, twice = step.ids()
    step.check(ids)
    assert twice >= 10


def test_a_scale_that_is_none_harms_its_row_or_key_only():
    step = Step(128, ((30000, 64), (9000, 33)), seed=2)
    bad = (5, 70)
    for row in bad:
        step.q_scale[row, 1, 7, 0] = 255
    group = int(step.tables[0, 11]) * 2
    step.kv_scale[group, 0, 3, 1] = 255  # dims 0-31 of the group's key 35
    lost = 11 * 128 + 35
    ids, _ = step.ids()
    assert not (ids[:64][torch.arange(64) != 5] == lost).any()
    for row in bad:
        end = int(step.row_ends[row])
        assert ((ids[row] >= 0) & (ids[row] < end)).all()
        assert len(ids[row].unique()) == TOPK
        step.weights[row], step.query[row] = 0, 0
    step.keys[0][lost] = 0
    step.check(ids)


def test_the_first_step_loads_nothing(monkeypatch):
    """`install` leaves no kernel to be built or loaded in traffic."""
    loaded, load = [], stream_gemm._load
    monkeypatch.setattr(
        stream_gemm, "_load", lambda *a: loaded.append(a[1]) or load(*a)
    )
    fp4._function.cache_clear()
    fp4.install(torch.device("cuda", 0))
    assert len(loaded) == len(fp4._KERNELS)
    Step(128, ((9000, 20),)).ids()
    assert len(loaded) == len(fp4._KERNELS)
