# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""MAGI-2 sampler: distilled Euler steps, no classifier-free guidance."""

from collections.abc import Callable

import torch

from atom.diffusion.models.magi2.dit import Magi2DiT

NUM_STEPS = 16
VIDEO_SHIFT = 7.0
AUDIO_SHIFT = 3.0


def timesteps(steps: int, shift: float) -> list[float]:
    """``steps + 1`` shifted timesteps from 1 (noise) down to 0 (clean)."""
    linear = [1 - i / steps for i in range(steps + 1)]
    return [shift * s / (1 + (shift - 1) * s) for s in linear]


@torch.no_grad()
def denoise(
    dit: Magi2DiT,
    video: torch.Tensor,
    audio: torch.Tensor,
    text: torch.Tensor,
    *,
    grid: tuple[int, int, int],
    fps: float,
    steps: int = NUM_STEPS,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Noise rows to clean latent rows, FP32.

    Every rank must pass the same noise: each embeds its own shard of it and
    steps the whole latent.
    """
    layout = dit.layout(grid, audio=len(audio), text=len(text))
    rope = dit.rope_cache(layout, fps=fps, device=video.device)
    video_t = timesteps(steps, VIDEO_SHIFT)
    audio_t = timesteps(steps, AUDIO_SHIFT)
    video, audio = video.float(), audio.float()
    for i in range(steps):
        video_v, audio_v = dit(
            video,
            audio,
            text,
            video_t=video_t[i],
            audio_t=audio_t[i],
            layout=layout,
            rope=rope,
        )
        video = video - video_v * (video_t[i] - video_t[i + 1])
        audio = audio - audio_v * (audio_t[i] - audio_t[i + 1])
        if progress is not None:
            progress(i + 1, steps)
    return video, audio
