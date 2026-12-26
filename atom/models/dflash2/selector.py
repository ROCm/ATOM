# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM-owned DFlash2 selector state and sparse-q publication.

The kernels couple request-stable Philox counters to ATOM's lossless verifier
and graph-resident sparse-q store. They are serving-runtime state transitions,
not checkpoint math delegated to AIter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from atom.model_ops.spec_sampling.draft.race_sample import exp_var
from atom.model_ops.tile_argmax import argmax_lowest_id

# A separate Philox key from target verification's accept/residual streams.
# Counter identity is (noise stream id, draw-counter position, token id).
DFLASH2_DRAW_SEED = 0x5FA5_2002_5EED_0001
_NOISE_STREAM_COUNTER_STRIDE = 0x100000001B3
_DRAW_POSITION_COUNTER_STRIDE = 1 << 20
# Fixed gfx950 defaults for published K=16/32 profiles. Draw-only and fused
# lattice/publication launches are separate tuning decisions; runtime autotune
# is inappropriate because both mutate replayed graph state. These values are
# validated defaults, not an optimality claim.
_SELECTOR_DRAW_NUM_WARPS = 1
_SELECTOR_PATH_NUM_WARPS = 1


@triton.jit
def _race_key(mass, seed, noise_base, ids, mask):
    """Philox exponential-race key owned by the DFlash2 selector: ``mass / E``,
    E the race draft's `exp_var` of the id's whole Philox word (Exp(1) in log2
    units, so a constant multiple of Exp(1) that leaves the argmax's law
    unchanged), which keeps the race's far tail exact."""
    return tl.where(mask, mass / exp_var(tl.randint(seed, noise_base + ids)), -1.0)


def selector_edge_scores(
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden_projection: torch.Tensor,
    anchor_token_ids: torch.Tensor,
) -> torch.Tensor:
    """Build ``[B, L, K, K]`` transition scores for the selector lattice."""
    top_k = candidate_ids.shape[-1]
    successors = successor_codebook[candidate_ids]
    predecessor_ids = torch.cat(
        (
            anchor_token_ids[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    )
    predecessors = predecessor_codebook[predecessor_ids]
    return unary_logits[:, :, None] + torch.einsum(
        "blpr,blcr->blpc",
        predecessors * hidden_projection[:, :, None],
        successors,
    )


class CandidatePath(NamedTuple):
    token_ids: torch.Tensor
    candidate_slots: torch.Tensor


def dflash2_philox_counters(
    noise_stream_ids: torch.Tensor,
    draw_counter_positions: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor:
    """Philox counters keyed by noise stream id, draw position, and token id."""
    if (
        noise_stream_ids.ndim != 1
        or draw_counter_positions.ndim != 1
        or token_ids.ndim != 2
        or draw_counter_positions.shape[0] != noise_stream_ids.shape[0]
        or token_ids.shape[0] != noise_stream_ids.shape[0]
    ):
        raise ValueError(
            "DFlash2 Philox inputs must be [B], [B], and [B,K], got "
            f"{tuple(noise_stream_ids.shape)}, {tuple(draw_counter_positions.shape)}, "
            f"{tuple(token_ids.shape)}"
        )
    return (
        noise_stream_ids.to(torch.int64)[:, None] * _NOISE_STREAM_COUNTER_STRIDE
        + draw_counter_positions.to(torch.int64)[:, None]
        * _DRAW_POSITION_COUNTER_STRIDE
        + token_ids.to(torch.int64)
    )


@triton.jit
def _dflash2_philox_select_kernel(
    probabilities,
    candidate_ids,
    noise_stream_ids,
    draw_counter_positions,
    out,
    probability_stride,
    id_stride,
    out_stride,
    draw_position_row_stride,
    top_k: tl.constexpr,
    block_k: tl.constexpr,
    draw_seed: tl.constexpr,
    noise_stream_stride: tl.constexpr,
    draw_position_stride: tl.constexpr,
):
    row = tl.program_id(0)
    slots = tl.arange(0, block_k)
    mask = slots < top_k
    ids = tl.load(candidate_ids + row * id_stride + slots, mask=mask, other=0)
    mass = tl.load(
        probabilities + row * probability_stride + slots, mask=mask, other=0.0
    )
    noise_stream = tl.load(noise_stream_ids + row).to(tl.int64)
    draw_position = tl.load(draw_counter_positions + row * draw_position_row_stride).to(
        tl.int64
    )
    noise_base = (
        noise_stream * noise_stream_stride + draw_position * draw_position_stride
    )
    key = _race_key(mass, draw_seed, noise_base, ids, mask)
    best, winner = argmax_lowest_id(key, ids, mask, 2147483647)
    winner_slot = tl.min(
        tl.where(mask & (ids == winner) & (key == best), slots, block_k), axis=0
    )
    winner_slot = tl.where(winner_slot == block_k, 0, winner_slot)
    tl.store(out + row * out_stride, winner_slot.to(tl.int32))


def _dflash2_philox_select(
    probabilities: torch.Tensor,
    candidate_ids: torch.Tensor,
    noise_stream_ids: torch.Tensor,
    draw_counter_positions: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Select one candidate per row by ATOM's Philox exponential race."""
    if not probabilities.is_cuda:
        raise RuntimeError("DFlash2 Philox selection requires a CUDA/ROCm tensor")
    rows, top_k = probabilities.shape
    _dflash2_philox_select_kernel[(rows,)](
        probabilities,
        candidate_ids,
        noise_stream_ids,
        draw_counter_positions,
        out,
        probabilities.stride(0),
        candidate_ids.stride(0),
        out.stride(0),
        draw_counter_positions.stride(0),
        top_k=top_k,
        block_k=triton.next_power_of_2(top_k),
        draw_seed=DFLASH2_DRAW_SEED,
        noise_stream_stride=_NOISE_STREAM_COUNTER_STRIDE,
        draw_position_stride=_DRAW_POSITION_COUNTER_STRIDE,
        num_warps=_SELECTOR_DRAW_NUM_WARPS,
    )


@triton.jit
def _dflash2_path_kernel(
    edge_scores,
    candidate_ids,
    temperatures,
    noise_stream_ids,
    draw_counter_positions,
    q_row_base,
    token_ids,
    candidate_slots,
    ids_copy,
    edge_logits,
    probabilities,
    q_ids,
    q_probs,
    q_meta,
    edge_stride_0,
    edge_stride_1,
    edge_stride_2,
    edge_stride_3,
    id_stride_0,
    id_stride_1,
    draw_position_stride_0,
    draw_position_stride_1,
    token_stride_0,
    slot_stride_0,
    copy_stride_0,
    copy_stride_1,
    logit_stride_0,
    logit_stride_1,
    prob_stride_0,
    prob_stride_1,
    q_ids_stride_0,
    q_probs_stride_0,
    q_meta_stride_0,
    q_sink_base,
    length: tl.constexpr,
    top_k: tl.constexpr,
    block_k: tl.constexpr,
    sampled_mode: tl.constexpr,
    publish: tl.constexpr,
    draw_seed: tl.constexpr,
    noise_stream_stride: tl.constexpr,
    draw_position_stride: tl.constexpr,
):
    """One request's whole lattice walk: per step, the row of the edge scores
    the previous slot selects, then the greedy argmax or the sampled draw and,
    with ``publish``, the step's sorted sparse q. Matches the per-step torch
    path of `DFlash2SamplingBinding.sample_and_publish` and greedy
    `select_candidate_path`, with the softmax in-kernel."""
    row = tl.program_id(0)
    slots = tl.arange(0, block_k)
    mask = slots < top_k
    if sampled_mode:
        temperature = tl.load(temperatures + row)
        noise_stream = tl.load(noise_stream_ids + row).to(tl.int64)
        if publish:
            q_base = tl.load(q_row_base + row).to(tl.int64)
            sampled = q_base >= 0
    previous = 0
    for step in tl.static_range(length):
        ids = tl.load(
            candidate_ids + row * id_stride_0 + step * id_stride_1 + slots,
            mask=mask,
            other=0,
        )
        logits = tl.load(
            edge_scores
            + row * edge_stride_0
            + step * edge_stride_1
            + previous * edge_stride_2
            + slots * edge_stride_3,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        _, greedy_slot = argmax_lowest_id(logits, slots, mask, block_k)
        chosen = greedy_slot
        if sampled_mode:
            tl.store(
                ids_copy + row * copy_stride_0 + step * copy_stride_1 + slots,
                ids,
                mask=mask,
            )
            tl.store(
                edge_logits + row * logit_stride_0 + step * logit_stride_1 + slots,
                logits,
                mask=mask,
            )
            scaled = tl.where(mask, logits / temperature, float("-inf"))
            weights = tl.where(mask, tl.exp(scaled - tl.max(scaled, axis=0)), 0.0)
            mass = weights / tl.sum(weights, axis=0)
            tl.store(
                probabilities + row * prob_stride_0 + step * prob_stride_1 + slots,
                mass,
                mask=mask,
            )
            draw_position = tl.load(
                draw_counter_positions
                + row * draw_position_stride_0
                + step * draw_position_stride_1
            ).to(tl.int64)
            noise_base = (
                noise_stream * noise_stream_stride
                + draw_position * draw_position_stride
            )
            key = _race_key(mass, draw_seed, noise_base, ids, mask)
            best, winner = argmax_lowest_id(key, ids, mask, 2147483647)
            chosen = tl.min(
                tl.where(
                    mask & (ids == winner) & (key == best),
                    slots,
                    block_k,
                ),
                axis=0,
            )
            chosen = tl.where(chosen == block_k, 0, chosen)
            if publish:
                chosen = tl.where(sampled, chosen, greedy_slot)
        token = tl.sum(tl.where(slots == chosen, ids, 0), axis=0)
        tl.store(candidate_slots + row * slot_stride_0 + step, chosen)
        tl.store(token_ids + row * token_stride_0 + step, token)
        if publish:
            # Ascending-id rank of every slot (ties by slot, so always a
            # permutation): the slot's place in the sorted q row.
            earlier = (ids[None, :] < ids[:, None]) | (
                (ids[None, :] == ids[:, None]) & (slots[None, :] < slots[:, None])
            )
            rank = tl.sum((earlier & mask[None, :]).to(tl.int32), axis=1)
            emitted = tl.min(tl.where(mask & (ids == token), rank, block_k), axis=0)
            q_row = tl.where(
                sampled, q_base + step, q_sink_base + row * length + step
            ).to(tl.int64)
            tl.store(q_ids + q_row * q_ids_stride_0 + rank, ids.to(tl.int32), mask=mask)
            tl.store(q_probs + q_row * q_probs_stride_0 + rank, mass, mask=mask)
            tl.store(q_meta + q_row * q_meta_stride_0, tl.where(sampled, top_k, 0))
            tl.store(q_meta + q_row * q_meta_stride_0 + 1, emitted)
        previous = chosen


def _dflash2_path(
    candidate_ids: torch.Tensor,
    edge_scores: torch.Tensor,
    token_ids: torch.Tensor,
    candidate_slots: torch.Tensor,
    binding: DFlash2SamplingBinding | None = None,
) -> None:
    """Launch `_dflash2_path_kernel`: greedy without ``binding``, else the
    binding's sampled walk and, when bound, its sparse-q publication."""
    batch, length, top_k = candidate_ids.shape
    if candidate_ids.stride(2) != 1 or token_ids.stride(1) != 1:
        raise ValueError("DFlash2 path needs unit-stride candidates and outputs")
    if candidate_slots.stride(1) != 1:
        raise ValueError("DFlash2 path needs unit-stride candidate slots")
    sampled_mode = binding is not None
    publish = sampled_mode and binding.q_store is not None
    dummy = token_ids
    if sampled_mode:
        temperatures, noise_stream_ids, draw_counter_positions = (
            binding.temperatures,
            binding.noise_stream_ids,
            binding.draw_counter_positions,
        )
        ids_copy, edge_logits, probabilities = (
            binding.candidate_ids,
            binding.edge_logits,
            binding.probabilities,
        )
    else:
        temperatures = noise_stream_ids = draw_counter_positions = dummy
        ids_copy = edge_logits = probabilities = dummy
    if publish:
        q_ids, q_probs, q_meta = binding.q_store
        q_row_base = binding.q_row_base
        q_sink_base = binding.q_sink_base
    else:
        q_ids = q_probs = q_meta = q_row_base = dummy
        q_sink_base = 0
    _dflash2_path_kernel[(batch,)](
        edge_scores,
        candidate_ids,
        temperatures,
        noise_stream_ids,
        draw_counter_positions,
        q_row_base,
        token_ids,
        candidate_slots,
        ids_copy,
        edge_logits,
        probabilities,
        q_ids,
        q_probs,
        q_meta,
        *edge_scores.stride(),
        candidate_ids.stride(0),
        candidate_ids.stride(1),
        draw_counter_positions.stride(0),
        draw_counter_positions.stride(-1),
        token_ids.stride(0),
        candidate_slots.stride(0),
        ids_copy.stride(0),
        ids_copy.stride(-2) if sampled_mode else 0,
        edge_logits.stride(0),
        edge_logits.stride(-2) if sampled_mode else 0,
        probabilities.stride(0),
        probabilities.stride(-2) if sampled_mode else 0,
        q_ids.stride(0),
        q_probs.stride(0),
        q_meta.stride(0),
        q_sink_base,
        length=length,
        top_k=top_k,
        block_k=triton.next_power_of_2(top_k),
        sampled_mode=sampled_mode,
        publish=publish,
        draw_seed=DFLASH2_DRAW_SEED,
        noise_stream_stride=_NOISE_STREAM_COUNTER_STRIDE,
        draw_position_stride=_DRAW_POSITION_COUNTER_STRIDE,
        num_warps=_SELECTOR_PATH_NUM_WARPS,
    )


@dataclass
class DFlash2SamplingBinding:
    """Runtime state and preallocated sparse-support publication buffers."""

    temperatures: torch.Tensor
    noise_stream_ids: torch.Tensor
    draw_counter_positions: torch.Tensor
    candidate_ids: torch.Tensor
    edge_logits: torch.Tensor
    probabilities: torch.Tensor
    token_ids: torch.Tensor
    candidate_slots: torch.Tensor
    rows: torch.Tensor
    previous_slots: torch.Tensor
    draw_position_offsets: torch.Tensor
    q_store: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    q_row_base: torch.Tensor | None = None
    q_sink_base: int = 0

    @classmethod
    def allocate(
        cls,
        *,
        batch: int,
        length: int,
        top_k: int,
        device: torch.device | str,
    ) -> DFlash2SamplingBinding:
        return cls(
            temperatures=torch.empty(batch, dtype=torch.float32, device=device),
            noise_stream_ids=torch.empty(batch, dtype=torch.int64, device=device),
            draw_counter_positions=torch.empty(
                batch, length, dtype=torch.int64, device=device
            ),
            candidate_ids=torch.empty(
                batch, length, top_k, dtype=torch.long, device=device
            ),
            edge_logits=torch.empty(
                batch, length, top_k, dtype=torch.float32, device=device
            ),
            probabilities=torch.empty(
                batch, length, top_k, dtype=torch.float32, device=device
            ),
            token_ids=torch.empty(batch, length, dtype=torch.int32, device=device),
            candidate_slots=torch.empty(
                batch, length, dtype=torch.int32, device=device
            ),
            rows=torch.arange(batch, dtype=torch.long, device=device),
            previous_slots=torch.empty(batch, dtype=torch.long, device=device),
            draw_position_offsets=torch.arange(
                1, length + 1, dtype=torch.int64, device=device
            ),
        )

    def bind_sparse_q(self, store, q_row_base: torch.Tensor) -> None:
        """Bind persistent sparse-q destinations before graph capture."""
        if store.ids.shape[1] != self.candidate_ids.shape[2]:
            raise ValueError(
                f"DFlash2 sparse q width must be {self.candidate_ids.shape[2]}, "
                f"got {store.ids.shape[1]}"
            )
        batch, length = self.token_ids.shape
        sink_rows = batch * length
        if store.ids.shape[0] < sink_rows:
            raise ValueError("DFlash2 sparse q store has no graph-safe sink rows")
        self.q_store = store
        self.q_row_base = q_row_base
        self.q_sink_base = store.ids.shape[0] - sink_rows

    def sample_and_publish(
        self, candidate_ids: torch.Tensor, edge_scores: torch.Tensor
    ) -> CandidatePath:
        batch, length, top_k = candidate_ids.shape
        if self.temperatures.shape[0] < batch:
            raise ValueError(
                f"DFlash2 temperatures need at least B={batch}, got "
                f"{tuple(self.temperatures.shape)}"
            )
        if (
            self.noise_stream_ids.shape[0] < batch
            or self.draw_counter_positions.shape[0] < batch
        ):
            raise ValueError(
                "DFlash2 noise stream ids/draw-counter positions need [max_B] and "
                f"[max_B,L], got {tuple(self.noise_stream_ids.shape)} and "
                f"{tuple(self.draw_counter_positions.shape)}"
            )
        if self.candidate_ids.shape[0] < batch or self.candidate_ids.shape[1:] != (
            length,
            top_k,
        ):
            raise ValueError(
                f"DFlash2 candidate storage is {tuple(self.candidate_ids.shape)}, "
                f"got {tuple(candidate_ids.shape)}"
            )
        rows = self.rows[:batch]
        previous_slots = self.previous_slots[:batch]
        token_ids = self.token_ids[:batch, :length]
        candidate_slots = self.candidate_slots[:batch, :length]
        if candidate_ids.is_cuda:
            _dflash2_path(candidate_ids, edge_scores, token_ids, candidate_slots, self)
            return CandidatePath(token_ids, candidate_slots)
        temperatures = self.temperatures[:batch]
        self.candidate_ids[:batch].copy_(candidate_ids)
        previous_slots.zero_()
        sampled_rows = (
            torch.ones(batch, dtype=torch.bool, device=candidate_ids.device)
            if self.q_row_base is None
            else self.q_row_base[:batch] >= 0
        )
        for step in range(length):
            logits = edge_scores[rows, step, previous_slots].float()
            self.edge_logits[:batch, step].copy_(logits)
            torch.softmax(
                logits / temperatures[:, None],
                dim=-1,
                out=self.probabilities[:batch, step],
            )
            _dflash2_philox_select(
                self.probabilities[:batch, step],
                candidate_ids[:, step],
                self.noise_stream_ids[:batch],
                self.draw_counter_positions[:batch, step],
                candidate_slots[:, step],
            )
            chosen = candidate_slots[:, step].long()
            chosen = torch.where(sampled_rows, chosen, logits.argmax(dim=-1))
            candidate_slots[:, step].copy_(chosen)
            token_ids[:, step].copy_(candidate_ids[rows, step, chosen])
            previous_slots.copy_(chosen)
            if self.q_store is not None:
                ids, probs, meta = self.q_store
                sorted_ids, order = torch.sort(candidate_ids[:, step], dim=-1)
                sorted_probs = torch.gather(
                    self.probabilities[:batch, step], dim=-1, index=order
                )
                emitted = token_ids[:, step, None].to(sorted_ids.dtype)
                sorted_slot = (sorted_ids == emitted).to(torch.int32).argmax(dim=-1)
                sink = self.q_sink_base + rows * length + step
                q_rows = torch.where(
                    sampled_rows, self.q_row_base[:batch] + step, sink
                ).long()
                ids.index_copy_(0, q_rows, sorted_ids.to(torch.int32))
                probs.index_copy_(0, q_rows, sorted_probs)
                stored_n = torch.where(
                    sampled_rows,
                    torch.full_like(previous_slots, top_k),
                    torch.zeros_like(previous_slots),
                ).to(torch.int32)
                meta.index_copy_(
                    0,
                    q_rows,
                    torch.stack((stored_n, sorted_slot.to(torch.int32)), dim=-1),
                )
        return CandidatePath(token_ids, candidate_slots)


def select_candidate_path(
    candidate_ids: torch.Tensor,
    edge_scores: torch.Tensor,
    *,
    greedy: bool,
    uniforms: torch.Tensor | None = None,
    temperature: float | torch.Tensor = 1.0,
) -> CandidatePath:
    """Trace one coherent path, indexing each row by the prior chosen slot."""
    batch, length, top_k = candidate_ids.shape
    if edge_scores.shape != (batch, length, top_k, top_k):
        raise ValueError(
            "edge_scores must have shape "
            f"{(batch, length, top_k, top_k)}, got {tuple(edge_scores.shape)}"
        )
    if greedy and edge_scores.is_cuda:
        token_ids = candidate_ids.new_empty((batch, length))
        slots = candidate_ids.new_empty((batch, length))
        _dflash2_path(candidate_ids, edge_scores, token_ids, slots)
        return CandidatePath(token_ids, slots)
    if not greedy and uniforms is None:
        uniforms = torch.rand(
            batch, length, device=edge_scores.device, dtype=torch.float32
        )
    token_ids = candidate_ids.new_empty((batch, length))
    slots = candidate_ids.new_empty((batch, length))
    previous = torch.zeros(batch, dtype=torch.long, device=candidate_ids.device)
    rows = torch.arange(batch, device=candidate_ids.device)
    for step in range(length):
        logits = edge_scores[rows, step, previous].float()
        if greedy:
            chosen = logits.argmax(dim=-1)
        else:
            if isinstance(temperature, (float, int)) or temperature.ndim == 0:
                step_temperature = temperature
            elif temperature.shape == (batch,):
                step_temperature = temperature[:, None]
            elif temperature.shape in ((batch, 1), (batch, length)):
                step_temperature = temperature[:, min(step, temperature.shape[1] - 1)]
                step_temperature = step_temperature[:, None]
            else:
                raise ValueError(
                    "temperature must be scalar, [B], [B, 1], or [B, L], got "
                    f"{tuple(temperature.shape)} for B={batch}, L={length}"
                )
            probabilities = torch.softmax(logits / step_temperature, dim=-1)
            chosen = torch.searchsorted(
                probabilities.cumsum(dim=-1),
                uniforms[:, step, None].contiguous(),
                right=False,
            ).squeeze(-1)
            chosen.clamp_max_(top_k - 1)
        slots[:, step] = chosen
        token_ids[:, step] = candidate_ids[rows, step, chosen]
        previous = chosen
    return CandidatePath(token_ids, slots)
