# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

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
from dataclasses import dataclass, fields
from typing import ClassVar

import torch

from atom.diffusion.config import DiffusionConfig
from atom.diffusion.models.magi2.decoders import AudioDecoder, VideoDecoder
from atom.diffusion.models.magi2.denoise import NUM_STEPS, denoise
from atom.diffusion.models.magi2.layout import (
    AUDIO_SAMPLE_RATE,
    VIDEO_STRIDE,
    audio_latents,
    latent_frames,
)
from atom.diffusion.models.magi2.text_encoder import Magi2TextEncoder
from atom.diffusion.models.magi2.weights import AUDIO_STATS_FILE, build_dit
from atom.diffusion.mux import write_video_with_audio
from atom.diffusion.pipeline import (
    ComponentPlacement,
    ComposedPipeline,
    DiffusionBatch,
    PipelineStage,
    StageParallelism,
)
from atom.diffusion.request import DiffusionJob

TASK = "t2va"
DEFAULT_SEED = 42
WARMUP_TEXT_ROWS = 128


@dataclass(frozen=True)
class Clip:
    """The clip a request asks for. The defaults are the largest one MAGI-2 makes."""

    height: int = 720
    width: int = 1280
    duration_seconds: float = 10.0
    fps: int = 25

    @classmethod
    def of(cls, job: DiffusionJob) -> "Clip":
        """From the request's target; ValueError for a clip that is not served."""
        target = job.target or {}
        unknown = sorted(target.keys() - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown target fields {unknown}")
        wrong = {k: v for k, v in target.items() if type(v) not in (int, float)}
        if wrong:
            raise ValueError(f"target fields must be numbers, got {wrong}")
        clip = cls(**target)
        clip.validate()
        return clip

    def validate(self) -> None:
        for name in ("height", "width", "fps"):
            value = getattr(self, name)
            if value < 1 or not float(value).is_integer():
                raise ValueError(f"{name} must be a positive integer, got {value}")
        _, stride_h, stride_w = VIDEO_STRIDE
        if self.height % stride_h or self.width % stride_w:
            raise ValueError(
                f"{self.width}x{self.height} is not a multiple of {stride_w}x{stride_h}"
            )
        largest = Clip()
        # Also false for NaN. Bounds the audio, which the video rows do not.
        if not 0 < self.duration_seconds <= largest.duration_seconds:
            raise ValueError(
                f"duration_seconds must be positive and at most the limit of "
                f"{largest.duration_seconds}, got {self.duration_seconds}"
            )
        if self.frames < 1:
            raise ValueError(
                f"duration_seconds {self.duration_seconds} is less than one frame "
                f"at {self.fps} fps"
            )
        # The whole clip bounds the DiT, one frame the video decoder.
        for what, first in (("clip", 0), ("frame", 1)):
            rows, limit = math.prod(self.grid[first:]), math.prod(largest.grid[first:])
            if rows > limit:
                raise ValueError(
                    f"{self} is {rows} latent rows per {what}; the limit is {limit}"
                )

    @property
    def frames(self) -> int:
        return round(self.duration_seconds * self.fps)

    @property
    def grid(self) -> tuple[int, int, int]:
        """Latent frames, height, width."""
        _, stride_h, stride_w = VIDEO_STRIDE
        return (
            latent_frames(self.frames),
            int(self.height) // stride_h,
            int(self.width) // stride_w,
        )

    @property
    def audio_rows(self) -> int:
        return audio_latents(self.duration_seconds)


def _to_channels_first(rows: torch.Tensor, clip: Clip) -> torch.Tensor:
    """Latent rows as the video decoder's ``[channels, frames, height, width]``."""
    return rows.view(*clip.grid, -1).permute(3, 0, 1, 2)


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
        Clip.of(job)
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
        job, clip, device = batch.job, Clip.of(batch.job), self.pipeline.device
        dit = self.pipeline.component("transformer")

        # Drawn on the CPU so every rank, and every world size, gets the same.
        seed = job.seed if job.seed is not None else config.seed
        generator = torch.Generator().manual_seed(
            DEFAULT_SEED if seed is None else int(seed)
        )
        video = torch.randn(
            math.prod(clip.grid), dit.arch.video_channels, generator=generator
        )
        audio = torch.randn(
            clip.audio_rows, dit.arch.audio_channels, generator=generator
        )

        video, audio = denoise(
            dit,
            video.to(device),
            audio.to(device),
            text.to(device),
            grid=clip.grid,
            fps=clip.fps,
            steps=job.num_inference_steps,
            progress=batch.report_progress,
        )
        batch.set("video_latent", _to_channels_first(video, clip))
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
        clip = Clip.of(batch.job)
        os.makedirs(config.output_dir, exist_ok=True)
        path = os.path.join(config.output_dir, f"{batch.job.job_id}.mp4")
        frames, audio = batch.require("frames"), batch.require("audio")
        samples = round(clip.duration_seconds * AUDIO_SAMPLE_RATE)
        write_video_with_audio(
            path,
            frames[:, : clip.frames],
            audio[:, :samples],
            fps=int(clip.fps),
            sample_rate=AUDIO_SAMPLE_RATE,
        )
        batch.job.output_path = path
        return batch


class Magi2Pipeline(ComposedPipeline):
    pipeline_name = "Magi2Pipeline"
    default_inference_steps = NUM_STEPS
    moe_quants = ("mxfp8",)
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
            build_dit(
                path("base"),
                device=self.device,
                ulysses=self.ulysses,
                moe_quant=self.config.moe_quant,
            ),
        )
        self.register_component(
            "video_vae",
            VideoDecoder.from_pretrained(path("turbo_vae"), device=self.device),
        )
        if self.holds("audio_vae"):
            self.register_component(
                "audio_vae",
                AudioDecoder.from_pretrained(
                    path("ear_vae", "pretrained_weight", "ear_vae_44k.pyt"),
                    path("base", AUDIO_STATS_FILE),
                    device=self.device,
                ),
            )
        if self.holds("text_encoder"):
            encoder = Magi2TextEncoder.from_pretrained(path("text_encoder"))
            encoder.prime_host_cache()
            self.register_component("text_encoder", encoder)

    def warmup(self, device: object) -> bool:
        """One step at the largest size, and every decoder, on zeros."""
        dit, clip = self.component("transformer"), Clip()
        video, audio = denoise(
            dit,
            torch.zeros(math.prod(clip.grid), dit.arch.video_channels, device=device),
            torch.zeros(clip.audio_rows, dit.arch.audio_channels, device=device),
            torch.zeros(WARMUP_TEXT_ROWS, dit.arch.text_dim, device=device),
            grid=clip.grid,
            fps=clip.fps,
            steps=1,
        )
        torch.cuda.empty_cache()
        self.component("video_vae").decode(
            _to_channels_first(video, clip), self.ulysses
        )
        if self.holds("audio_vae"):
            self.component("audio_vae").decode(audio)
        if self.holds("text_encoder"):
            with self.component("text_encoder").resident_on(device) as active:
                active.encode("warmup")
        return True
