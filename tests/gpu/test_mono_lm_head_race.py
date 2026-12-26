# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Emulate TP on one gfx950. Split a single request at stage waits. Mixed
requests overlap in one resident grid, with a separate anchor launch before
standalone verification for the nine-slot case."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import pytest
import torch
from flydsl.expr.typing import Int32, Int64

from atom.model_ops.spec_sampling.targets import RACE_REF_SHARD
from atom.model_ops.spec_sampling.verify import race_launch, race_plan, race_stages
from atom.mono.device.ops import kernel_symbol
from atom.mono.device.pointers import scalar_load
from atom.mono.device.sync import Mailbox
from atom.mono.lm_head import common, ratio, ratio_plan, ratio_race
from atom.mono.lm_head.ratio_hand_offs import Buffers
from atom.mono.lm_head.ratio_launch import RatioHeadBuild
from atom.mono.plan.layout import PeerLayout, Writers
from atom.mono.runtime.code_objects import compiled_ctas_per_cu, used_scratch_bytes
from atom.mono.runtime.compile import compile_only
from atom.mono.runtime.uncached import uncached_bytes
from gpu import test_race_verify_tp as reference

TP = 8
SLOTS = reference.SLOTS_PER_REQ
CTAS_PER_SLOT = ratio_plan.RACE_STRIPES // race_plan.WAVES_PER_CTA
_STREAM = fx.Stream(None)
_RENORM = ("px", "qx", "row_max", "inv_z_f", "floor_key", "argmax", "draft_token")
_POINTERS = (
    "peers",
    "race_logits",
    "race_stats",
    "noise_stream_ids",
    *(f"{name}_ptr" for name in _RENORM),
    "output_token_ids",
    "verify_outcome",
)
_LAYOUT = PeerLayout(
    ratio_plan.peer_regions(SLOTS, 0, 0, TP, ratio_plan.RaceMode.FUSED),
    {Writers.SELF: 1, Writers.GROUP: TP},
)
_LG = common.layout_bytes(_LAYOUT)
_BYTES = _LG + SLOTS * RACE_REF_SHARD * 2


@flyc.kernel(name=kernel_symbol("test_dense_race"), known_block_size=[256, 1, 1])
def _stage(table: Int64, step: Int32, phase: Int32):
    key = RatioHeadBuild(
        num_tokens=SLOTS,
        max_num_tokens=SLOTS,
        tp_size=TP,
        hidden=5120,
        vocab_shard_size=RACE_REF_SHARD,
        ratio=ratio_plan.RatioVerifyBuild(
            SLOTS, 1024, False, False, False, True, race=ratio_plan.RaceMode.FUSED
        ),
    )
    rank = fx.block_idx.y
    t = fx.block_idx.x
    tid = fx.thread_idx.x
    got = {
        name: scalar_load(table + Int64(i * 8), Int64)
        for i, name in enumerate(_POINTERS)
    }
    sym = scalar_load(got["peers"] + Int64(rank) * 8, Int64)
    got["sym"] = sym
    got["step"] = step
    got["race_logits"] = got["race_logits"] + Int64(rank) * (
        reference.STEPS * RACE_REF_SHARD * 4
    )
    kernel = {"args": got}
    buffers = Buffers(sym, _LAYOUT, _LG, {"lg": (0, 0)}, Int32(0))
    ctx = {
        "key": key,
        "lane": tid % 64,
        "wave": tid // 64,
        "t": t,
        "first": rank * RACE_REF_SHARD,
        "rank": rank,
        "buffers": buffers,
        "mailbox": Mailbox.of_launch(Int32(1)),
    }
    if phase == 0:
        ratio_race.scan_slot(
            ctx,
            got,
            Int32(0),
            t // CTAS_PER_SLOT,
            Int32(0),
            fx.Float32(1.0),
            CTAS_PER_SLOT,
        )
    if (phase == 1) & (tid < 64):
        race_stages.publish_slot(ratio_race.race_context(ctx), kernel, t)
    if (phase == 2) & (tid < 64):
        race_stages.decide_request(ratio_race.race_context(ctx), kernel, Int32(0))


@flyc.jit
def _run(table: Int64, step: Int32, stream: fx.Stream = _STREAM):
    _stage(table, step, Int32(0)).launch(
        grid=(SLOTS * CTAS_PER_SLOT, TP, 1), block=(256,), stream=stream
    )
    _stage(table, step, Int32(1)).launch(
        grid=(SLOTS, TP, 1), block=(256,), stream=stream
    )
    _stage(table, step, Int32(2)).launch(grid=(1, 1, 1), block=(256,), stream=stream)


@pytest.mark.arch("gfx950")
def test_single_round_dense_verdict_matches_triton():
    x = reference._inputs(1, 123, TP * RACE_REF_SHARD)
    x["outcome"][2] = x["outcome"][0]  # The head's first slot is zero.
    x["streams"][0] += 1 << 40
    peers = uncached_bytes(
        TP * _BYTES, torch.device("cuda", torch.cuda.current_device())
    ).view(TP, _BYTES)
    bases = torch.tensor(
        [p.data_ptr() for p in peers], dtype=torch.int64, device="cuda"
    )
    q = x["draft_logits"].view(reference.STEPS, TP, -1).transpose(0, 1).contiguous()
    out = torch.empty_like(x["out"], device="cuda")
    status = torch.empty_like(x["outcome"], device="cuda")
    args = [
        bases,
        q.cuda(),
        x["row_stats"].cuda(),
        x["streams"].cuda(),
        *(x["renorm"][n].cuda() for n in _RENORM),
        out,
        status,
    ]
    table = torch.tensor([v.data_ptr() for v in args], device="cuda", dtype=torch.int64)
    steps = (7001, 7002, 7003, 7004)
    want = reference._emulated([(step, x) for step in steps], 1, TP, True, None)
    assert len({tuple(ranks[0][0].flatten().tolist()) for ranks in want}) > 1
    for step, ranks in zip(steps, want, strict=True):
        peers.zero_()
        off, size = _LAYOUT["renormed"]
        peers[:, off : off + size].view(torch.int32).fill_(1)
        peers[:, _LG:].view(torch.bfloat16).view(TP, SLOTS, -1).copy_(
            x["logits"].view(SLOTS, TP, -1).transpose(0, 1)
        )
        out.fill_(-2)
        status.fill_(-2)
        _run(table.data_ptr(), step, stream=torch.cuda.current_stream())
        for got, expected in zip((out, status), ranks[0], strict=True):
            torch.testing.assert_close(got.cpu(), expected, atol=0, rtol=0)


def _write_anchor(status, slots, rates):
    key = RatioHeadBuild(
        num_tokens=2 * slots,
        max_num_tokens=2 * slots,
        tp_size=TP,
        hidden=5120,
        vocab_shard_size=RACE_REF_SHARD,
        ratio=ratio_plan.RatioVerifyBuild(
            slots,
            1024,
            False,
            False,
            False,
            True,
            synthetic_rates=rates,
            race=ratio_plan.RaceMode.ANCHOR,
        ),
    )

    @flyc.kernel(
        name=kernel_symbol(
            "test_ratio_anchor", slots_per_req=slots, forced=rates is not None
        ),
        known_block_size=[256, 1, 1],
    )
    def anchor(outcome: Int64):
        args = {"verify_outcome": outcome + Int64(fx.block_idx.x) * (2 * 3 * 4)}
        ratio._anchor({"key": key, "tid": fx.thread_idx.x}, {"args": args}, Int32(1))

    @flyc.jit
    def run(outcome: Int64, stream: fx.Stream = _STREAM):
        anchor(outcome).launch(grid=(TP,), block=(256,), stream=stream)

    status[:, 0, 1] = -7
    status[:, 2, 1] = -7
    run(status.data_ptr(), stream=torch.cuda.current_stream())
    assert (status[:, 0, 1] == 0).all()
    assert (status[:, 2, 1] == slots).all()


def _entry(rates, standalone, slots, tp_size):
    # A single grid of at most 144 CTAs fits one device. Both requests participate
    # in the mapping, but only the second one has a dense sampled row.
    if standalone:
        key = race_launch.Build(
            tp_size,
            RACE_REF_SHARD,
            race_launch.Rule(slots, True, () if rates else None),
            2 * slots,
        )
        layout = None
        lg = race_plan.peer_bytes(tp_size)
    else:
        key = RatioHeadBuild(
            num_tokens=2 * slots,
            max_num_tokens=2 * slots,
            tp_size=tp_size,
            hidden=5120,
            vocab_shard_size=RACE_REF_SHARD,
            ratio=ratio_plan.RatioVerifyBuild(
                slots,
                1024,
                False,
                False,
                False,
                True,
                synthetic_rates=rates,
                race=ratio_plan.RaceMode.FUSED,
            ),
        )
        layout = PeerLayout(
            key.peer_regions(), {Writers.SELF: 1, Writers.GROUP: tp_size}
        )
        lg = common.layout_bytes(layout)
    size = lg + key.num_tokens * RACE_REF_SHARD * 2
    names = (*_POINTERS, "temperatures", "race_row_base", "target", "bonus", "rates")

    @flyc.kernel(
        name=kernel_symbol(
            "test_dense_entry",
            tp_size=tp_size,
            slots_per_req=slots,
            forced=rates is not None,
            standalone=standalone,
        ),
        known_block_size=[256, 1, 1],
    )
    def entry(table: Int64, step: Int32):
        rank = fx.block_idx.y
        tid = fx.thread_idx.x
        got = {
            name: scalar_load(table + Int64(i * 8), Int64)
            for i, name in enumerate(names)
        }
        sym = scalar_load(got["peers"] + Int64(rank) * 8, Int64)
        got["sym"] = sym
        got["step"] = step
        got["race_logits"] = got["race_logits"] + Int64(rank) * (
            2 * (slots - 1) * RACE_REF_SHARD * 4
        )
        got["output_token_ids"] = got["output_token_ids"] + Int64(rank) * (
            key.num_tokens * 4
        )
        got["verify_outcome"] = got["verify_outcome"] + Int64(rank) * (2 * 3 * 4)
        if fx.const_expr(standalone):
            got["rank"] = rank
            got["start"] = Int32(0)
            got["batch_size"] = Int32(2)
            got["out_stride"] = Int32(slots)
            got["logits"] = sym + Int64(lg)
            got["row_bytes"] = Int64(2 * RACE_REF_SHARD)
            got["logits_launch_counts"] = Int64(0)
            got["logits_copy_stride_bytes"] = Int64(0)
            race_launch.verify_slot(key, {"args": got}, Int32(1), 1, 64)
        else:
            ctx = {
                "key": key,
                "lane": tid % 64,
                "wave": tid // 64,
                "t": fx.block_idx.x,
                "first": rank * RACE_REF_SHARD,
                "rank": rank,
                "buffers": Buffers(sym, layout, lg, {"lg": (0, 0)}, Int32(0)),
                "mailbox": Mailbox.of_launch(Int32(1)),
            }
            ratio_race.dense_verdict(ctx, {"args": got}, 1)

    @flyc.jit
    def run(table: Int64, step: Int32, stream: fx.Stream = _STREAM):
        entry(table, step).launch(
            grid=(key.num_tokens, tp_size, 1), block=(256,), stream=stream
        )

    return run, size, layout, lg


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize("rates", [None, (1.0, 1.0, 0.0, 0.0, 0.0)])
@pytest.mark.parametrize(
    "standalone,slots,tp_size",
    [
        (False, SLOTS, TP),
        (True, SLOTS, 2),
        (True, SLOTS, 4),
        (True, SLOTS, TP),
        (True, 9, TP),
    ],
)
def test_dense_entry_mixed_requests(rates, standalone, slots, tp_size):
    if rates:
        rates = rates + (0.0,) * (slots - 1 - len(rates))
    run, size, layout, lg = _entry(rates, standalone, slots, tp_size)
    with compile_only():
        run(0, 0)
    assert used_scratch_bytes(run) == 0
    num_compute_units = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    assert 2 * slots * tp_size <= num_compute_units * compiled_ctas_per_cu(run)
    x = reference._inputs(2, 123, tp_size * RACE_REF_SHARD, steps=slots - 1)
    x["outcome"][2] = x["outcome"][0] + torch.arange(2) * slots
    x["race_row_base"][1] = 0
    if rates:
        x["temps"][0] = 0
    else:
        x["race_row_base"][0] = -1
    step = 7003
    (want,) = reference._emulated([(step, x)], 2, tp_size, True, rates)
    peers = uncached_bytes(
        tp_size * size, torch.device("cuda", torch.cuda.current_device())
    ).view(tp_size, size)
    peers.zero_()
    if not standalone:
        off, length = layout["renormed"]
        peers[:, off : off + length].view(torch.int32).fill_(1)
    peers[:, lg:].view(torch.bfloat16).view(tp_size, 2 * slots, -1).copy_(
        x["logits"].view(2 * slots, tp_size, -1).transpose(0, 1)
    )
    out = x["out"].cuda().repeat(tp_size, 1, 1)
    status = x["outcome"].cuda().repeat(tp_size, 1, 1)
    args = [
        torch.tensor([p.data_ptr() for p in peers], dtype=torch.int64, device="cuda"),
        x["draft_logits"]
        .view(2 * (slots - 1), tp_size, -1)
        .transpose(0, 1)
        .contiguous()
        .cuda(),
        x["row_stats"].cuda(),
        x["streams"].cuda(),
        *(x["renorm"][name].cuda() for name in _RENORM),
        out,
        status,
        x["temps"].cuda(),
        x["race_row_base"].cuda(),
        x["target"].cuda(),
        x["bonus"].cuda(),
        torch.tensor(rates or (), device="cuda", dtype=torch.float32),
    ]
    table = torch.tensor([a.data_ptr() for a in args], device="cuda", dtype=torch.int64)
    if standalone and slots == 9:
        _write_anchor(status, slots, rates)
    run(table.data_ptr(), step, stream=torch.cuda.current_stream())
    for rank, (tokens, verdict) in enumerate(want):
        assert torch.equal(out[rank].cpu(), tokens)
        assert torch.equal(status[rank].cpu(), verdict)
        assert torch.equal(tokens[0], x["out"][0])
        if rates:
            assert verdict[0, 1] == 2
