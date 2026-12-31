# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Resident standalone dense Race verification on the drafter's TP group."""

from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Int32, Int64

from atom.model_ops.spec_sampling.peer_buffer import (
    begin_peer_launch,
    finish_peer_launch,
)
from atom.model_ops.spec_sampling.verify import race_stages as race
from atom.model_ops.spec_sampling.verify.layout import BF16
from atom.model_ops.spec_sampling.verify.race_plan import (
    RACE_STRIPES,
    RACE_WORDS,
    WAVES_PER_CTA,
    launch_grid,
    rank_offset,
    scannable_shard,
)
from atom.mono.device import target
from atom.mono.device.ops import (
    kernel_symbol,
    launcher,
    ld_f32,
    ld_i32,
    traced,
    uniform,
    uniform_f32,
)
from atom.mono.device.ranks import rank_bases
from atom.mono.device.sync import Addr, Mailbox
from atom.mono.plan.trace import Space
from atom.mono.runtime.abi import KernelAbi, kernarg_fields, python_signature
from atom.mono.runtime.code_objects import (
    compile_gated,
    compiled_ctas_per_cu,
    compute_units,
)
from atom.mono.runtime.consensus import MonoUnsupported

NUM_INDEX_ENTRY_WORDS = 2  # int64 target and bonus row indices
STREAM = fx.Stream(None)
ABI = KernelAbi(
    (
        "sym",
        "peers",
        "rank",
        "step",
        "launch_counts",
        "logits",
        "target",
        "bonus",
        "logits_launch_counts",
        "logits_copy_stride_bytes",
        "logit_shard_stride_bytes",
        "row_bytes",
        "out_stride",
        "start",
        "batch_size",
        "race_row_base",
        "temperatures",
        "race_logits",
        "race_stats",
        "noise_stream_ids",
        "rates",
        "px_ptr",
        "qx_ptr",
        "row_max_ptr",
        "inv_z_f_ptr",
        "floor_key_ptr",
        "argmax_ptr",
        "draft_token_ptr",
        "output_token_ids",
        "verify_outcome",
    )
)


class Rule(NamedTuple):
    slots_per_req: int
    block_verification: bool
    synthetic_rates: tuple | None


class Build(NamedTuple):
    tp_size: int
    vocab_shard_size: int
    ratio: Rule
    num_tokens: int
    num_logit_shards: int = 1


def _flag(buffers, region, base):
    tp_size, parity = buffers
    if region == "race_part_ready":
        return Addr(region, Space.PEER, base)
    offset = rank_offset(tp_size, parity)
    return Addr(region, Space.PEER, base, offset, ranks=tp_size)


def prepare(
    work,
    ctas_per_slot,
    block_verification,
    forced_acceptance,
    num_logit_shards=1,
):
    slots_per_req = work.num_spec_steps + 1
    kernel = build(
        work.tp_size,
        work.vocab_shard_size,
        slots_per_req,
        ctas_per_slot,
        block_verification,
        forced_acceptance,
        num_logit_shards=num_logit_shards,
    )
    compile_gated(kernel, ABI)
    device = torch.device(work.device)
    device_index = device.index
    if device_index is None and device.type == "cuda":
        device_index = torch.cuda.current_device()
    num_compute_units = compute_units(device_index)
    resident = compiled_ctas_per_cu(kernel) * num_compute_units
    grid = launch_grid(slots_per_req, ctas_per_slot)
    if resident < grid:
        raise MonoUnsupported(f"dense Race needs {grid} resident CTAs, got {resident}")
    return kernel


@traced
def verify_slot(key, kernel, tag, ctas_per_slot, wave_size):
    """Verify one grid slot, including the empty-chunk rendezvous."""
    got = kernel["args"]
    tp_size, vocab_shard_size = key.tp_size, key.vocab_shard_size
    slots_per_req, rank = key.ratio.slots_per_req, got["rank"]
    tid = fx.thread_idx.x
    t = fx.block_idx.x
    wave = tid // wave_size
    buffers = (tp_size, tag & 1)
    offset = got["start"] * slots_per_req
    ctx = {
        "key": key,
        "lane": tid % wave_size,
        "wave": wave,
        "t": t,
        "rank": rank,
        "first": rank * vocab_shard_size,
        "mailbox": Mailbox.of_launch(tag),
        "buffers": buffers,
        "race_flag": _flag,
        "offset": offset,
        "standalone": True,
    }
    slot = t // ctas_per_slot + offset
    request = slot // slots_per_req
    pos = slot % slots_per_req
    if request < got["batch_size"]:
        base = uniform(ld_i32(got["race_row_base"], request))
        temp = uniform_f32(ld_f32(got["temperatures"], request))
        if race.raced(base, temp):
            idx = fx.min(pos, Int32(slots_per_req - 2)) + request * (slots_per_req - 1)
            row = uniform(
                (pos == slots_per_req - 1).select(
                    ld_i32(got["bonus"], NUM_INDEX_ENTRY_WORDS * request),
                    ld_i32(got["target"], NUM_INDEX_ENTRY_WORDS * idx),
                )
            )
            p_row = got["logits"] + Int64(row) * got["row_bytes"]
            if got["logits_launch_counts"] != 0:
                p_row = (
                    p_row
                    + Int64(uniform(ld_i32(got["logits_launch_counts"], 0)) & 1)
                    * got["logits_copy_stride_bytes"]
                )
            race.scan_slot(ctx, got, request, slot, base, temp, ctas_per_slot, p_row)
            race.finish_slot(ctx, kernel, request, slot, ctas_per_slot)
        else:
            # Even an empty chunk must rendezvous before its predecessor's
            # half can be reused. Slot zero has no real writer here.
            if (t == 0) & (wave == 0):
                bases = rank_bases(got["peers"], tp_size)
                if tid == 0:
                    for i in range_constexpr(tp_size):
                        Mailbox.of_launch(tag).put(
                            _flag(buffers, "race_ready", bases[i]),
                            rank * RACE_WORDS,
                            Int32(0),
                        )
                Mailbox.of_launch(tag).poll(
                    [
                        (
                            _flag(buffers, "race_ready", got["sym"]),
                            (tid % tp_size) * RACE_WORDS,
                            1,
                        )
                    ]
                )


def build(
    tp_size,
    vocab_shard_size,
    slots_per_req,
    ctas_per_slot,
    block_verification,
    forced_acceptance,
    num_logit_shards=1,
):
    wave_size = target.wave_size()
    threads = wave_size * WAVES_PER_CTA
    assert num_logit_shards >= 1 and vocab_shard_size % num_logit_shards == 0
    assert scannable_shard(vocab_shard_size), vocab_shard_size
    assert scannable_shard(vocab_shard_size // num_logit_shards), vocab_shard_size
    grid = launch_grid(slots_per_req, ctas_per_slot)
    assert ctas_per_slot > 0 and RACE_STRIPES % (ctas_per_slot * WAVES_PER_CTA) == 0
    key = Build(
        tp_size,
        vocab_shard_size,
        Rule(slots_per_req, block_verification, () if forced_acceptance else None),
        grid // ctas_per_slot,
        num_logit_shards,
    )
    sym_kw = {
        "tp_size": tp_size,
        "vocab_shard_size": vocab_shard_size,
        "slots_per_req": slots_per_req,
        "ctas_per_slot": ctas_per_slot,
        "block_verification": block_verification,
        "forced_acceptance": forced_acceptance,
        "logit_format": BF16.name,
        "index_entry_words": NUM_INDEX_ENTRY_WORDS,
    }
    if num_logit_shards != 1:
        sym_kw["num_logit_shards"] = num_logit_shards
    name = kernel_symbol("race_verify", **sym_kw)

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def standalone(
        sym: Int64,
        peers: Int64,
        rank: Int32,
        step: Int32,
        launch_counts: Int64,
        logits: Int64,
        target: Int64,
        bonus: Int64,
        logits_launch_counts: Int64,
        logits_copy_stride_bytes: Int64,
        logit_shard_stride_bytes: Int64,
        row_bytes: Int64,
        out_stride: Int32,
        start: Int32,
        batch_size: Int32,
        race_row_base: Int64,
        temperatures: Int64,
        race_logits: Int64,
        race_stats: Int64,
        noise_stream_ids: Int64,
        rates: Int64,
        px_ptr: Int64,
        qx_ptr: Int64,
        row_max_ptr: Int64,
        inv_z_f_ptr: Int64,
        floor_key_ptr: Int64,
        argmax_ptr: Int64,
        draft_token_ptr: Int64,
        output_token_ids: Int64,
        verify_outcome: Int64,
    ):
        got = locals()
        kernel = {
            "args": got,
            "arg_fields": kernarg_fields(python_signature(standalone)),
        }
        tag = begin_peer_launch(launch_counts)
        verify_slot(key, kernel, tag, ctas_per_slot, wave_size)
        finish_peer_launch(launch_counts, tag, grid, fx.thread_idx.x)

    @launcher(name)
    def launch(
        sym: Int64,
        peers: Int64,
        rank: Int32,
        step: Int32,
        launch_counts: Int64,
        logits: Int64,
        target: Int64,
        bonus: Int64,
        logits_launch_counts: Int64,
        logits_copy_stride_bytes: Int64,
        logit_shard_stride_bytes: Int64,
        row_bytes: Int64,
        out_stride: Int32,
        start: Int32,
        batch_size: Int32,
        race_row_base: Int64,
        temperatures: Int64,
        race_logits: Int64,
        race_stats: Int64,
        noise_stream_ids: Int64,
        rates: Int64,
        px_ptr: Int64,
        qx_ptr: Int64,
        row_max_ptr: Int64,
        inv_z_f_ptr: Int64,
        floor_key_ptr: Int64,
        argmax_ptr: Int64,
        draft_token_ptr: Int64,
        output_token_ids: Int64,
        verify_outcome: Int64,
        stream: fx.Stream = STREAM,
    ):
        standalone(
            sym,
            peers,
            rank,
            step,
            launch_counts,
            logits,
            target,
            bonus,
            logits_launch_counts,
            logits_copy_stride_bytes,
            logit_shard_stride_bytes,
            row_bytes,
            out_stride,
            start,
            batch_size,
            race_row_base,
            temperatures,
            race_logits,
            race_stats,
            noise_stream_ids,
            rates,
            px_ptr,
            qx_ptr,
            row_max_ptr,
            inv_z_f_ptr,
            floor_key_ptr,
            argmax_ptr,
            draft_token_ptr,
            output_token_ids,
            verify_outcome,
        ).launch(grid=(grid,), block=(threads,), stream=stream)

    ABI.check(standalone, launch)
    return launch
