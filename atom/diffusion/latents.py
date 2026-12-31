# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Latent-space helpers the pipelines share."""

import torch


def denormalize_latents(
    latents: torch.Tensor,
    *,
    mean: list[float] | torch.Tensor,
    std: list[float] | torch.Tensor,
    name: str = "vae",
) -> torch.Tensor:
    """``z * std + mean`` over the channel axis (dim 1). Returns a new tensor."""
    mean_t = torch.as_tensor(mean, device=latents.device, dtype=latents.dtype)
    std_t = torch.as_tensor(std, device=latents.device, dtype=latents.dtype)
    if mean_t.ndim != 1 or std_t.ndim != 1:
        raise ValueError(f"{name} latents_mean/std must be 1-D")
    if mean_t.shape != std_t.shape:
        raise ValueError(
            f"{name} mean/std shape mismatch: {tuple(mean_t.shape)} vs "
            f"{tuple(std_t.shape)}"
        )
    if latents.ndim < 2:
        raise ValueError(f"{name} latents need a channel dimension")
    if int(latents.shape[1]) != int(mean_t.shape[0]):
        raise ValueError(
            f"{name} channel mismatch: latents.shape[1]="
            f"{int(latents.shape[1])} vs {int(mean_t.shape[0])} stats"
        )
    view = [1] * latents.ndim
    view[1] = int(mean_t.shape[0])
    return latents * std_t.view(*view) + mean_t.view(*view)
