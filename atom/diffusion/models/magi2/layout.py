# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""MAGI-2 token sequence: sizes, rank shards, RoPE positions.

A text-to-video sequence is ``[video][audio][text][padding]``. Rows are already
grouped by modality, so per-modality weights apply to contiguous row ranges and
nothing has to be permuted. Padding only makes the length divisible by the world
size; it is dropped before attention and counts as text elsewhere.
"""

import math
from dataclasses import dataclass

import torch

VIDEO_STRIDE = (4, 16, 16)
AUDIO_SAMPLE_RATE = 44100
AUDIO_HOP = 1024
TIME_SCALE = 5.0
"""RoPE time positions advance this much per second, for video and audio."""


def latent_frames(frames: int, *, tail: int = 1) -> int:
    """Latent frames holding ``frames`` pixel frames.

    The first latent frame holds one pixel frame and the others four each;
    ``tail`` trailing pixel frames are not generated.
    """
    return math.ceil((frames - 1 - tail) / VIDEO_STRIDE[0]) + 1


def audio_latents(seconds: float) -> int:
    return math.ceil(seconds * AUDIO_SAMPLE_RATE / AUDIO_HOP)


@dataclass(frozen=True)
class SequenceLayout:
    """Row ranges of one sequence, and one rank's shard of it."""

    grid: tuple[int, int, int]
    """Latent frames, height, width."""
    audio: int
    text: int
    world: int = 1
    rank: int = 0

    @property
    def video(self) -> int:
        t, h, w = self.grid
        return t * h * w

    @property
    def used(self) -> int:
        """Rows that carry a token; the rest is padding."""
        return self.video + self.audio + self.text

    @property
    def total(self) -> int:
        return math.ceil(self.used / self.world) * self.world

    @property
    def local(self) -> int:
        return self.total // self.world

    @property
    def row_start(self) -> int:
        return self.rank * self.local

    def clip(self, start: int, stop: int) -> tuple[int, int]:
        """A global row range as local rows; empty when it is on other ranks."""
        lo = min(max(start - self.row_start, 0), self.local)
        hi = min(max(stop - self.row_start, 0), self.local)
        return lo, hi

    @property
    def modality_ranges(self) -> tuple[tuple[int, int], ...]:
        """Local rows of video, audio and text (padding included in text)."""
        audio_start = self.video
        text_start = audio_start + self.audio
        return (
            self.clip(0, audio_start),
            self.clip(audio_start, text_start),
            self.clip(text_start, self.total),
        )


def rope_positions(
    layout: SequenceLayout, *, fps: float, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """FP32 ``[total, 4]`` positions over (order, time, height, width).

    Video and audio share a clock: both span the clip's duration, so a sound
    and the frame it belongs to get the same time position.
    """
    t, h, w = layout.grid
    # The model was trained with 44100 / 1024 rounded to three decimals here.
    audio_rate = 43.066
    seconds = max((1 + (t - 1) * VIDEO_STRIDE[0]) / fps, layout.audio / audio_rate)
    pos = torch.zeros(layout.total, 4, dtype=torch.float32, device=device)

    def arange(n: int) -> torch.Tensor:
        return torch.arange(n, dtype=torch.float32, device=device)

    # The first latent frame is one pixel frame at time 0; the others split the
    # remaining duration evenly and sit at their centres.
    frame_time = torch.zeros(t, dtype=torch.float32, device=device)
    if t > 1:
        chunk = (seconds - 1 / fps) / (t - 1)
        frame_time[1:] = (1 / fps + chunk * (arange(t - 1) + 0.5)) * TIME_SCALE
    video = pos[: layout.video].view(t, h, w, 4)
    video[..., 1] = frame_time.view(t, 1, 1)
    video[..., 2] = (arange(h) - (h - 1) / 2).view(1, h, 1)
    video[..., 3] = (arange(w) - (w - 1) / 2).view(1, 1, w)

    audio = pos[layout.video : layout.video + layout.audio]
    audio[:, 0] = 1
    if layout.audio:
        audio[:, 1] = (arange(layout.audio) + 0.5) * (
            seconds / layout.audio * TIME_SCALE
        )

    pos[layout.video + layout.audio : layout.used, 0] = 2 + arange(layout.text)
    return pos


def rope_cos_sin(positions: torch.Tensor, *, bands: int, theta: float) -> torch.Tensor:
    """FP32 ``[rows, 8 * bands]`` cache: cosines, then sines, axis-major."""
    index = torch.arange(bands, dtype=torch.float32, device=positions.device)
    inv_freq = theta ** (-index / bands)
    angles = (positions.unsqueeze(-1) * inv_freq).flatten(1)
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


def time_features(t: float, *, dim: int, device: torch.device | str) -> torch.Tensor:
    """FP32 ``[dim]`` sinusoidal features of a timestep in [0, 1]."""
    half = dim // 2
    index = torch.arange(half, dtype=torch.float32, device=device)
    angles = t * 1000.0 * torch.exp(-math.log(10000.0) * index / half)
    return torch.cat((angles.cos(), angles.sin()))
