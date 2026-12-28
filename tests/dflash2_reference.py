# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The tests' reference for the native DFlash2 selector and the vocab top-k,
apart from ATOM's kernels: the Philox counters, the lattice walk (greedy and
sampled, with the sparse-q publication) and the top-k ordering. The product
paths take CUDA/ROCm tensors only; a CPU test installs these in their place
with `install_cpu_references`. torch only, so a CPU test can import it."""

import torch

# The selector's counter layout (`atom.models.dflash2.selector`), written out
# here rather than imported, so a change to the kernels' keying fails the
# GPU draws compared against it.
NOISE_STREAM_COUNTER_STRIDE = 0x100000001B3
DRAW_POSITION_COUNTER_STRIDE = 1 << 20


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
        noise_stream_ids.to(torch.int64)[:, None] * NOISE_STREAM_COUNTER_STRIDE
        + draw_counter_positions.to(torch.int64)[:, None] * DRAW_POSITION_COUNTER_STRIDE
        + token_ids.to(torch.int64)
    )


def select_candidate_path(
    candidate_ids: torch.Tensor,
    edge_scores: torch.Tensor,
    *,
    selector,
    greedy: bool = True,
    uniforms: torch.Tensor | None = None,
    temperature: float | torch.Tensor = 1.0,
):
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
    return selector.CandidatePath(token_ids, slots)


def sample_and_publish(
    binding, candidate_ids: torch.Tensor, edge_scores: torch.Tensor, *, selector
):
    """`DFlash2SamplingBinding.sample_and_publish` step by step in torch: each
    draw through the module's `_dflash2_philox_select` (a test patches it with
    a CPU stand-in), the sparse q published where the row is sampled."""
    batch, length, top_k = candidate_ids.shape
    rows = torch.arange(batch, dtype=torch.long, device=candidate_ids.device)
    previous_slots = torch.zeros(batch, dtype=torch.long, device=candidate_ids.device)
    token_ids = binding.token_ids[:batch, :length]
    candidate_slots = binding.candidate_slots[:batch, :length]
    temperatures = binding.temperatures[:batch]
    binding.candidate_ids[:batch].copy_(candidate_ids)
    sampled_rows = (
        torch.ones(batch, dtype=torch.bool, device=candidate_ids.device)
        if binding.q_row_base is None
        else binding.q_row_base[:batch] >= 0
    )
    for step in range(length):
        logits = edge_scores[rows, step, previous_slots].float()
        binding.edge_logits[:batch, step].copy_(logits)
        torch.softmax(
            logits / temperatures[:, None],
            dim=-1,
            out=binding.probabilities[:batch, step],
        )
        selector._dflash2_philox_select(
            binding.probabilities[:batch, step],
            candidate_ids[:, step],
            binding.noise_stream_ids[:batch],
            binding.draw_counter_positions[:batch, step],
            candidate_slots[:, step],
        )
        chosen = candidate_slots[:, step].long()
        chosen = torch.where(sampled_rows, chosen, logits.argmax(dim=-1))
        candidate_slots[:, step].copy_(chosen)
        token_ids[:, step].copy_(candidate_ids[rows, step, chosen])
        previous_slots.copy_(chosen)
        if binding.q_store is not None:
            ids, probs, meta = binding.q_store
            sorted_ids, order = torch.sort(candidate_ids[:, step], dim=-1)
            sorted_probs = torch.gather(
                binding.probabilities[:batch, step], dim=-1, index=order
            )
            emitted = token_ids[:, step, None].to(sorted_ids.dtype)
            sorted_slot = (sorted_ids == emitted).to(torch.int32).argmax(dim=-1)
            sink = binding.q_sink_base + rows * length + step
            q_rows = torch.where(
                sampled_rows, binding.q_row_base[:batch] + step, sink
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
    return selector.CandidatePath(token_ids, candidate_slots)


def cpu_topk(values: torch.Tensor, ids: torch.Tensor, top_k: int):
    """Ordering of the vocab top-k kernels: non-NaN logit descending, then
    global id ascending; NaNs sort strictly below ``-inf``."""
    order = torch.argsort(ids.expand_as(values), dim=-1, stable=True)
    values = values.float()
    values = torch.where(values == 0, values.new_zeros(()), values)
    values = torch.gather(values, -1, order)
    ids = torch.gather(ids.expand_as(values), -1, order)
    nan = torch.isnan(values)
    by_value = torch.argsort(
        values.masked_fill(nan, -torch.inf), dim=-1, descending=True, stable=True
    )
    values, ids, nan = (torch.gather(t, -1, by_value) for t in (values, ids, nan))
    by_nan = torch.argsort(nan.to(torch.int8), dim=-1, stable=True)
    return (
        torch.gather(ids, -1, by_nan)[..., :top_k],
        torch.gather(values, -1, by_nan)[..., :top_k],
    )


def local_topk(
    logits: torch.Tensor,
    top_k: int,
    vocab_start: int,
    num_embeddings: int,
    pairs: bool,
):
    """`vocab_topk.local_topk` on CPU tensors."""
    _, width = logits.shape
    ids = torch.arange(
        vocab_start, vocab_start + width, dtype=torch.int64, device=logits.device
    )
    values = logits.float().masked_fill(ids >= num_embeddings, torch.nan)
    selected_ids, selected = cpu_topk(values, ids, top_k)
    if not pairs:
        return selected_ids, selected
    return torch.stack(
        (selected, selected_ids.to(torch.int32).view(torch.float32)), dim=-1
    )


def merge_gathered_topk(gathered: torch.Tensor, world: int, top_k: int):
    """`vocab_topk.merge_gathered_topk` on CPU tensors."""
    rows = gathered.shape[0] // world
    sources = gathered.view(world, rows, top_k, 2).permute(1, 0, 2, 3)
    values = sources[..., 0].reshape(rows, world * top_k)
    ids = (
        sources[..., 1]
        .contiguous()
        .view(torch.int32)
        .to(torch.int64)
        .reshape(rows, world * top_k)
    )
    return cpu_topk(values, ids, top_k)


def install_cpu_references(monkeypatch, selector, model=None) -> None:
    """Stand the CPU selector in for the product's CUDA-only one, on the
    `selector` module a test loaded (and its `model`, which imports the path
    selector by name)."""

    def path(candidate_ids, edge_scores, **kwargs):
        return select_candidate_path(
            candidate_ids, edge_scores, selector=selector, **kwargs
        )

    def publish(binding, candidate_ids, edge_scores):
        return sample_and_publish(
            binding, candidate_ids, edge_scores, selector=selector
        )

    monkeypatch.setattr(selector, "select_candidate_path", path)
    if model is not None:
        monkeypatch.setattr(model, "select_candidate_path", path)
    monkeypatch.setattr(selector.DFlash2SamplingBinding, "sample_and_publish", publish)
