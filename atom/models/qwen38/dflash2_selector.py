# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Runtime-neutral DFlash2 selector lattice and path primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from atom.model_ops.spec_sampling.softmax_tiles import race_key
from atom.model_ops.tile_argmax import argmax_lowest_id

# A separate Philox key from target verification's accept/residual streams.
# Counter identity is (request stream, absolute proposal position, token id).
DFLASH2_DRAW_SEED = 0x5FA5_2002_5EED_0001
_REQUEST_COUNTER_STRIDE = 0x100000001B3
_POSITION_COUNTER_STRIDE = 1 << 20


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
    seeds: torch.Tensor,
    positions: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor:
    """Philox counters keyed by stable request stream, position, and token id."""
    if (
        seeds.ndim != 1
        or positions.ndim != 1
        or token_ids.ndim != 2
        or positions.shape[0] != seeds.shape[0]
        or token_ids.shape[0] != seeds.shape[0]
    ):
        raise ValueError(
            "DFlash2 Philox inputs must be [B], [B], and [B,K], got "
            f"{tuple(seeds.shape)}, {tuple(positions.shape)}, "
            f"{tuple(token_ids.shape)}"
        )
    return (
        seeds.to(torch.int64)[:, None] * _REQUEST_COUNTER_STRIDE
        + positions.to(torch.int64)[:, None] * _POSITION_COUNTER_STRIDE
        + token_ids.to(torch.int64)
    )


@triton.jit
def _dflash2_philox_select_kernel(
    probabilities,
    candidate_ids,
    seeds,
    positions,
    out,
    probability_stride,
    id_stride,
    out_stride,
    position_row_stride,
    top_k: tl.constexpr,
    block_k: tl.constexpr,
    draw_seed: tl.constexpr,
    request_stride: tl.constexpr,
    position_stride: tl.constexpr,
):
    row = tl.program_id(0)
    slots = tl.arange(0, block_k)
    mask = slots < top_k
    ids = tl.load(candidate_ids + row * id_stride + slots, mask=mask, other=0)
    mass = tl.load(
        probabilities + row * probability_stride + slots, mask=mask, other=0.0
    )
    request = tl.load(seeds + row).to(tl.int64)
    position = tl.load(positions + row * position_row_stride).to(tl.int64)
    noise_base = request * request_stride + position * position_stride
    key = race_key(mass, draw_seed, noise_base, ids, mask)
    _, winner = argmax_lowest_id(key, ids, mask, 2147483647)
    winner_slot = tl.sum(tl.where(mask & (ids == winner), slots, 0), axis=0)
    tl.store(out + row * out_stride, winner_slot.to(tl.int32))


def _dflash2_philox_select(
    probabilities: torch.Tensor,
    candidate_ids: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Select one candidate per row by ATOM's Philox exponential race."""
    if not probabilities.is_cuda:
        raise RuntimeError("DFlash2 Philox selection requires a CUDA/ROCm tensor")
    rows, top_k = probabilities.shape
    _dflash2_philox_select_kernel[(rows,)](
        probabilities,
        candidate_ids,
        seeds,
        positions,
        out,
        probabilities.stride(0),
        candidate_ids.stride(0),
        out.stride(0),
        positions.stride(0),
        top_k=top_k,
        block_k=triton.next_power_of_2(top_k),
        draw_seed=DFLASH2_DRAW_SEED,
        request_stride=_REQUEST_COUNTER_STRIDE,
        position_stride=_POSITION_COUNTER_STRIDE,
        num_warps=1,
    )


@dataclass
class DFlash2SamplingBinding:
    """Runtime state and preallocated sparse-support publication buffers."""

    temperatures: torch.Tensor
    seeds: torch.Tensor
    positions: torch.Tensor
    candidate_ids: torch.Tensor
    edge_logits: torch.Tensor
    probabilities: torch.Tensor
    token_ids: torch.Tensor
    candidate_slots: torch.Tensor
    rows: torch.Tensor
    previous_slots: torch.Tensor
    position_offsets: torch.Tensor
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
            seeds=torch.empty(batch, dtype=torch.int64, device=device),
            positions=torch.empty(batch, length, dtype=torch.int64, device=device),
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
            position_offsets=torch.arange(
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
        if self.seeds.shape[0] < batch or self.positions.shape[0] < batch:
            raise ValueError(
                "DFlash2 seeds/positions need [max_B] and [max_B,L], got "
                f"{tuple(self.seeds.shape)} and {tuple(self.positions.shape)}"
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
                self.seeds[:batch],
                self.positions[:batch, step],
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
