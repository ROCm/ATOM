# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Host-side bindings for dense Race verification.

The standalone launch reads the chain's anchors and renormalized rows.
The fused head supplies the same values on device. Both execute race_stages.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from atom.model_ops.spec_sampling.draft.race_sample import RaceStore
from atom.model_ops.spec_sampling.peer_buffer import open_sample_peers
from atom.model_ops.spec_sampling.verify import race_launch
from atom.model_ops.spec_sampling.verify.chain_speculative_sampling_from_renorm import (
    step_as_int32,
)
from atom.model_ops.spec_sampling.verify.race_plan import (
    MAX_RANKS,
    SLOTS,
    cta_counts,
    geometry,
    peer_bytes,
    scannable_shard,
)


class RaceVerifyWork:
    """Persistent peer records and warmed standalone launchers for one drafter."""

    def __init__(
        self,
        max_slots: int,
        num_spec_steps: int,
        vocab_shard_size: int,
        device,
        tp_rank: int,
        tp_size: int,
    ):
        slots_per_req = num_spec_steps + 1
        assert 2 <= slots_per_req <= SLOTS and max_slots >= slots_per_req
        assert scannable_shard(vocab_shard_size)
        assert tp_size in (1, 2, 4, MAX_RANKS) and 0 <= tp_rank < tp_size
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.num_spec_steps = num_spec_steps
        self.max_slots = max_slots
        self.vocab_shard_size = vocab_shard_size
        self.device = device
        self.launchers = {}
        self.warmed = False
        self.peers = None
        self.rates = torch.empty(num_spec_steps, dtype=torch.float32, device=device)
        self.rates_of = None

    def open_peers(self, group) -> None:
        """Collective allocation. Each rank owns its mappings and launch count."""
        tp_rank, tp_size = self.tp_rank, self.tp_size
        # One local stripe array, two alternating rank arrays. A generation's
        # first request is also the rendezvous when no request raced.
        size = peer_bytes(tp_size)
        self.peers = open_sample_peers(self, size, group, tp_rank, tp_size, self.device)

    def prepare(
        self,
        ctas_per_slot,
        block_verification,
        forced_acceptance,
        num_logit_shards=1,
    ):
        key = (
            (ctas_per_slot, block_verification, forced_acceptance)
            if num_logit_shards == 1
            else (
                ctas_per_slot,
                block_verification,
                forced_acceptance,
                num_logit_shards,
            )
        )
        if key not in self.launchers:
            if self.warmed:
                raise ValueError(f"Race specialization was not prepared at bind: {key}")
            self.launchers[key] = race_launch.prepare(self, *key)
        return self.launchers[key]


class HeadLogits(NamedTuple):
    """Two local bf16 copies (2, max_num_tokens, vocab_shard_size) and the head's
    device launch count. The low bit selects the completed copy."""

    copies: torch.Tensor
    launches: torch.Tensor


class RaceVerify(NamedTuple):
    """Bound once per drafter. Only staged verifies with raced rows use it."""

    store: RaceStore
    row_base: torch.Tensor
    work: RaceVerifyWork

    def fixup(self, logits, target, bonus, renorm, ratio, out, outcome):
        batch_size = out.shape[0]
        race_verify_fixup(
            out,
            outcome,
            logits,
            target,
            bonus,
            renorm,
            self.store,
            self.row_base[:batch_size],
            ratio.temperatures,
            ratio.noise_stream_ids,
            ratio.step,
            ratio.block,
            ratio.synthetic_rates,
            self.work,
        )


def race_verify_fixup(
    out: torch.Tensor,  # (batch_size, num_spec_steps + 1) int32, the chain's
    verify_outcome: torch.Tensor,  # (3, batch_size) int32, the chain's
    logits: torch.Tensor | HeadLogits,
    target_index: torch.Tensor,  # (batch_size * num_spec_steps,) int64 row ids
    bonus_index: torch.Tensor,  # (batch_size,) int64: each request's bonus logits row
    renorm,  # RenormedProbs or the head's RenormedRows
    race_store,  # draft.race_sample.RaceStore of this rank
    race_row_base: torch.Tensor,  # (batch_size,) int32, -1: not raced
    temperatures: torch.Tensor,
    noise_stream_ids: torch.Tensor,
    step: int,
    block_verification: bool,
    synthetic_rates,
    work: RaceVerifyWork,
) -> None:
    """Verify the raced rows only. Mailbox indices are local to a chunk,
    tensor indices and Philox stream IDs stay global across chunks."""
    batch_size, slots_per_req = out.shape
    peers = work.peers
    assert peers is not None
    tp_rank, tp_size = work.tp_rank, work.tp_size
    assert (
        slots_per_req == work.num_spec_steps + 1
        and batch_size * slots_per_req <= work.max_slots
    )
    assert out.stride(1) == 1 and verify_outcome.is_contiguous()
    if target_index.dtype != torch.int64 or bonus_index.dtype != torch.int64:
        raise ValueError("Race requires int64 target and bonus indices")
    assert target_index.is_contiguous() and bonus_index.is_contiguous()
    vocab_shard_size = work.vocab_shard_size
    num_logit_shards = 1
    logit_shard_stride_bytes = 0
    if isinstance(logits, HeadLogits):
        copies, launches = logits
        assert (
            copies.shape[0] == 2
            and copies.shape[1] >= batch_size * slots_per_req
            and copies.shape[2] == vocab_shard_size
        )
        local = copies[0]
        logits_launch_counts = launches.data_ptr()
        logits_copy_stride_bytes = copies.stride(0) * copies.element_size()
    elif logits.shape[1] == 1:
        assert logits.shape[2] == tp_size * vocab_shard_size
        local = logits[:, 0, tp_rank * vocab_shard_size :]
        logits_launch_counts = logits_copy_stride_bytes = 0
    else:
        assert tp_size == 1, f"multi-shard target logits require tp_size=1, got {tp_size}"
        num_logit_shards = int(logits.shape[1])
        assert num_logit_shards * int(logits.shape[2]) == vocab_shard_size
        local = logits[:, 0, :]
        logit_shard_stride_bytes = logits.stride(1) * logits.element_size()
        logits_launch_counts = logits_copy_stride_bytes = 0
    assert local.stride(1) == 1
    if local.dtype != torch.bfloat16:
        raise ValueError("Race requires bf16 target logits")
    forced_acceptance = synthetic_rates is not None
    if forced_acceptance and tuple(synthetic_rates) != work.rates_of:
        assert len(synthetic_rates) == slots_per_req - 1
        work.rates.copy_(
            torch.tensor(synthetic_rates, dtype=torch.float32), non_blocking=True
        )
        work.rates_of = tuple(synthetic_rates)
    requests_per_launch, ctas_per_slot = geometry(batch_size, slots_per_req)
    kernel = (
        work.prepare(ctas_per_slot, block_verification, forced_acceptance)
        if num_logit_shards == 1
        else work.prepare(
            ctas_per_slot,
            block_verification,
            forced_acceptance,
            num_logit_shards=num_logit_shards,
        )
    )
    ptr = torch.Tensor.data_ptr
    args = {
        "sym": ptr(peers.bytes),
        "peers": ptr(peers.peer_bases),
        "rank": tp_rank,
        "launch_counts": ptr(peers.launch_counts),
        "step": step_as_int32(step),
        "logits": ptr(local),
        "target": ptr(target_index),
        "bonus": ptr(bonus_index),
        "logits_launch_counts": logits_launch_counts,
        "logits_copy_stride_bytes": logits_copy_stride_bytes,
        "logit_shard_stride_bytes": logit_shard_stride_bytes,
        "row_bytes": local.stride(0) * local.element_size(),
        "out_stride": out.stride(0),
        "batch_size": batch_size,
        "race_row_base": ptr(race_row_base),
        "temperatures": ptr(temperatures),
        "race_logits": ptr(race_store.logits),
        "race_stats": ptr(race_store.row_stats),
        "noise_stream_ids": ptr(noise_stream_ids),
        "rates": ptr(work.rates),
        "output_token_ids": ptr(out),
        "verify_outcome": ptr(verify_outcome),
        "px_ptr": ptr(renorm.px),
        "qx_ptr": ptr(renorm.qx),
        "row_max_ptr": ptr(renorm.row_max),
        "inv_z_f_ptr": ptr(renorm.inv_z_f),
        "floor_key_ptr": ptr(renorm.floor_key),
        "argmax_ptr": ptr(renorm.argmax),
        "draft_token_ptr": ptr(renorm.draft_token),
    }
    stream = torch.cuda.current_stream()
    for start in range(0, batch_size, requests_per_launch):
        args["start"] = start
        _run_compiled(kernel, *race_launch.ABI.pack(args), stream)


def race_verify_warmup(
    work: RaceVerifyWork,
    block_verification: bool,
    forced_acceptance: bool,
    logit_shard_counts: tuple[int, ...] = (1,),
) -> None:
    """Compile the bound acceptance rule for each reachable bf16 launch."""
    slots_per_req = work.num_spec_steps + 1
    for num_logit_shards in logit_shard_counts:
        for ctas_per_slot in cta_counts(work.max_slots, slots_per_req):
            work.prepare(
                ctas_per_slot,
                block_verification,
                forced_acceptance,
                num_logit_shards=num_logit_shards,
            )
    work.warmed = True


class RenormedRows(NamedTuple):
    """The renorm fields the race verify reads (the fused head owns these views)."""

    row_max: torch.Tensor
    inv_z_f: torch.Tensor
    floor_key: torch.Tensor
    px: torch.Tensor
    qx: torch.Tensor
    argmax: torch.Tensor
    draft_token: torch.Tensor
