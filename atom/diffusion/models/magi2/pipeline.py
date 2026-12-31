# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MAGI-2 text-to-video-and-audio pipeline.

The model root holds one directory per download::

    base/                   DiT shards and audio_latent_stats.safetensors
    text_encoder/           Qwen3.5-27B
    turbo_vae/              video decoder
    ear_vae/                audio decoder
    model_index.json        {"_class_name": "Magi2Pipeline"}, written by hand
"""

import math
import os
from typing import ClassVar

import torch

from atom.diffusion.config import DiffusionConfig
from atom.diffusion.models.magi2.decoders import AudioDecoder, VideoDecoder
from atom.diffusion.models.magi2.denoise import denoise
from atom.diffusion.models.magi2.layout import (
    AUDIO_SAMPLE_RATE,
    VIDEO_STRIDE,
    audio_latents,
    latent_frames,
)
from atom.diffusion.models.magi2.text_encoder import Magi2TextEncoder
from atom.diffusion.models.magi2.weights import build_dit
from atom.diffusion.mux import write_video_with_audio
from atom.diffusion.pipeline import (
    ComponentPlacement,
    ComposedPipeline,
    DiffusionBatch,
    PipelineStage,
    StageParallelism,
)

TASK = "t2va"
DEFAULT_SEED = 42
DEFAULT_TARGET = {"height": 720, "width": 1280, "duration_seconds": 10.0, "fps": 25}
WARMUP_TEXT_ROWS = 128


def _target(batch: DiffusionBatch) -> dict:
    return {**DEFAULT_TARGET, **(batch.job.target or {})}


def _grid(target: dict) -> tuple[int, int, int]:
    _, stride_h, stride_w = VIDEO_STRIDE
    return (
        latent_frames(round(target["duration_seconds"] * target["fps"])),
        target["height"] // stride_h,
        target["width"] // stride_w,
    )


# The longest clip this pipeline has been run at.
MAX_VIDEO_ROWS = math.prod(_grid(DEFAULT_TARGET))


def _latent_grid(target: dict) -> tuple[int, int, int]:
    """Latent ``(frames, height, width)``; ValueError for a size not served."""
    height, width = int(target["height"]), int(target["width"])
    fps, seconds = target["fps"], float(target["duration_seconds"])
    _, stride_h, stride_w = VIDEO_STRIDE
    if height < 1 or width < 1 or height % stride_h or width % stride_w:
        raise ValueError(f"{width}x{height} is not a multiple of {stride_w}x{stride_h}")
    if fps < 1 or fps != int(fps):
        raise ValueError(f"fps must be a positive integer, got {fps}")
    if not 0 < seconds * fps < float("inf"):
        raise ValueError(f"duration_seconds must be positive, got {seconds}")
    grid = _grid(
        {"height": height, "width": width, "duration_seconds": seconds, "fps": fps}
    )
    rows = math.prod(grid)
    if not 0 < rows <= MAX_VIDEO_ROWS:
        raise ValueError(
            f"{seconds} s of {width}x{height} at {fps} fps is {rows} latent rows; "
            f"the limit is {MAX_VIDEO_ROWS}, reached by {DEFAULT_TARGET}"
        )
    return grid


class _Stage(PipelineStage):
    def __init__(self, pipeline: ComposedPipeline) -> None:
        self.pipeline = pipeline


class ValidationStage(PipelineStage):
    """Refuses a request on every rank, before the first collective.

    A rank that raises alone leaves the others waiting for it.
    """

    parallelism = StageParallelism.REPLICATED

    def forward(self, batch: DiffusionBatch, config: DiffusionConfig):
        job = batch.job
        if job.task not in ("", TASK):
            raise ValueError(f"task {job.task!r} is not supported; use {TASK!r}")
        if job.conditions:
            raise ValueError("reference images, videos and audio are not supported")
        if not job.prompt.strip():
            raise ValueError("prompt must be non-empty")
        _latent_grid(_target(batch))
        return batch


class TextEncodingStage(_Stage):
    parallelism = StageParallelism.MAIN_RANK_BROADCAST
    produces = ("text",)

    def forward(self, batch: DiffusionBatch, config: DiffusionConfig):
        encoder = self.pipeline.component("text_encoder")
        with encoder.resident_on(self.pipeline.device) as active:
            batch.set("text", active.encode(batch.job.prompt).cpu())
        return batch


class DenoiseStage(_Stage):
    parallelism = StageParallelism.REPLICATED
    requires = ("text",)
    produces = ("video_latent", "audio_latent")

    def forward(self, batch: DiffusionBatch, config: DiffusionConfig):
        text = batch.require("text")
        job, target, device = batch.job, _target(batch), self.pipeline.device
        dit = self.pipeline.component("transformer")
        grid = _latent_grid(target)

        # Drawn on the CPU so every rank, and every world size, gets the same.
        seed = job.seed if job.seed is not None else config.seed
        generator = torch.Generator().manual_seed(
            DEFAULT_SEED if seed is None else int(seed)
        )
        video = torch.randn(
            math.prod(grid), dit.arch.video_channels, generator=generator
        )
        audio = torch.randn(
            audio_latents(float(target["duration_seconds"])),
            dit.arch.audio_channels,
            generator=generator,
        )

        video, audio = denoise(
            dit,
            video.to(device),
            audio.to(device),
            text.to(device),
            grid=grid,
            fps=target["fps"],
            steps=job.num_inference_steps,
            progress=batch.report_progress,
        )
        batch.set("video_latent", video.view(*grid, -1).permute(3, 0, 1, 2))
        batch.set("audio_latent", audio)
        return batch


class DecodeStage(_Stage):
    """Every rank decodes some video windows; audio is rank 0's."""

    parallelism = StageParallelism.REPLICATED
    requires = ("video_latent", "audio_latent")
    produces = ("frames", "audio")

    def forward(self, batch: DiffusionBatch, config: DiffusionConfig):
        pipeline = self.pipeline
        # The denoise loop's cached blocks do not fit the decoder's sizes.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        frames = pipeline.component("video_vae").decode(
            batch.require("video_latent"), pipeline.ulysses
        )
        audio = None
        if pipeline.ulysses.is_main:
            # The model does not generate the clip's last frame; hold the one
            # before it.
            frames = torch.cat((frames, frames[:, -1:]), dim=1)
            audio = pipeline.component("audio_vae").decode(
                batch.require("audio_latent")
            )
        batch.set("frames", frames)
        batch.set("audio", audio)
        return batch


class PresentationStage(PipelineStage):
    parallelism = StageParallelism.MAIN_RANK_ONLY
    requires = ("frames", "audio")

    def forward(self, batch: DiffusionBatch, config: DiffusionConfig):
        target = _target(batch)
        os.makedirs(config.output_dir, exist_ok=True)
        path = os.path.join(config.output_dir, f"{batch.job.job_id}.mp4")
        frames, audio = batch.require("frames"), batch.require("audio")
        frames = frames[:, : round(target["duration_seconds"] * target["fps"])]
        samples = round(target["duration_seconds"] * AUDIO_SAMPLE_RATE)
        write_video_with_audio(
            path,
            frames,
            audio[:, :samples],
            fps=int(target["fps"]),
            sample_rate=AUDIO_SAMPLE_RATE,
        )
        batch.job.output_path = path
        return batch


class Magi2Pipeline(ComposedPipeline):
    pipeline_name = "Magi2Pipeline"
    default_inference_steps = 16
    required_components = ("transformer", "video_vae", "audio_vae", "text_encoder")
    # 50 GB, used once per request.
    host_staged_components = ("text_encoder",)
    component_placement: ClassVar[dict[str, ComponentPlacement]] = {
        "audio_vae": ComponentPlacement.MAIN_RANK,
        "text_encoder": ComponentPlacement.MAIN_RANK,
    }

    @property
    def device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    def build_stages(self) -> list[PipelineStage]:
        return [
            ValidationStage(),
            TextEncodingStage(self),
            DenoiseStage(self),
            DecodeStage(self),
            PresentationStage(),
        ]

    def load_components(self) -> None:
        def path(*parts: str) -> str:
            return os.path.join(self.model_root, *parts)

        self.register_component(
            "transformer",
            build_dit(path("base"), device=self.device, ulysses=self.ulysses),
        )
        self.register_component(
            "video_vae",
            VideoDecoder.from_pretrained(path("turbo_vae"), device=self.device),
        )
        if not self.ulysses.is_main:
            return
        self.register_component(
            "audio_vae",
            AudioDecoder.from_pretrained(
                path("ear_vae", "pretrained_weight", "ear_vae_44k.pyt"),
                path("base", "audio_latent_stats.safetensors"),
                device=self.device,
            ),
        )
        encoder = Magi2TextEncoder.from_pretrained(path("text_encoder"))
        encoder.prime_host_cache()
        self.register_component("text_encoder", encoder)

    def warmup(self, device: object) -> bool:
        """One step at the default size, and every decoder, on zeros."""
        dit = self.component("transformer")
        grid = _latent_grid(DEFAULT_TARGET)
        audio_rows = audio_latents(DEFAULT_TARGET["duration_seconds"])
        video, audio = denoise(
            dit,
            torch.zeros(math.prod(grid), dit.arch.video_channels, device=device),
            torch.zeros(audio_rows, dit.arch.audio_channels, device=device),
            torch.zeros(WARMUP_TEXT_ROWS, dit.arch.text_dim, device=device),
            grid=grid,
            fps=DEFAULT_TARGET["fps"],
            steps=1,
        )
        torch.cuda.empty_cache()
        self.component("video_vae").decode(
            video.view(*grid, -1).permute(3, 0, 1, 2), self.ulysses
        )
        if self.ulysses.is_main:
            self.component("audio_vae").decode(audio)
            with self.component("text_encoder").resident_on(device) as active:
                active.encode("warmup")
        return True
