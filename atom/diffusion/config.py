# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

"""Configuration for the ATOM diffusion subsystem."""

from dataclasses import dataclass
from enum import Enum, auto


class PerformanceMode(Enum):
    """Component placement policy.

    Only ``SPEED`` is implemented: everything is resident except a pipeline's
    ``host_staged_components``. The supported models fit that way, and omitting
    offload and FSDP is what keeps this subsystem small.
    """

    SPEED = auto()


@dataclass
class DiffusionConfig:
    """Top-level configuration for a diffusion pipeline replica.

    One replica owns ``num_gpus`` devices and serves one model variant. Variants
    that are separate checkpoint partitions (e.g. MiniMax-H3 ``fl2va`` vs
    ``ref2va``) are separate replicas, not two branches of one load.
    """

    model_path: str
    pipeline_class: str
    """Dotted path to the ``ComposedPipeline`` subclass to instantiate."""
    model_variant: str | None = None
    num_gpus: int = 1
    ulysses_degree: int = 1

    num_inference_steps: int | None = None
    """Steps of a job that does not set its own; None: the pipeline class's
    ``default_inference_steps``, filled in here."""
    performance_mode: PerformanceMode = PerformanceMode.SPEED

    max_queued_jobs: int = 32
    """Admission cap. Beyond this the scheduler rejects rather than queues, so
    callers get backpressure instead of an unbounded wait on a minutes-long
    job."""
    max_concurrent_jobs: int = 1
    """In-flight generations per replica. The resident DiT plus activations
    dominate the GPU, so anything above 1 mostly trades latency for nothing."""

    warmup: bool = True
    """Run one throwaway denoise step at load, before reporting ready.

    The first DiT forward on a fresh process is ~11 s of aiter kernel JIT,
    allocator growth and GEMM selection against 563 ms for every later step.
    Free during a multi-minute load; 11 s of latency inside a request."""

    seed: int | None = None
    output_dir: str = "outputs"

    log_level: str | None = None
    """The workers' atom log level (``ATOM_LOG_LEVEL`` as their interpreter
    starts); None: the one they inherit."""
    moe_quant: str | None = None
    """Precision of the MoE experts, quantized at load; None: the checkpoint's.
    Only a pipeline that lists it in ``moe_quants`` takes it."""
    attention_backend: str | None = None
    """The workers' packed attention backend
    (``atom.diffusion.attention.resolve_attention_backend``); None: the one
    they inherit."""

    def __post_init__(self) -> None:
        if self.num_gpus < 1:
            raise ValueError(f"num_gpus must be >= 1, got {self.num_gpus}")
        if self.ulysses_degree < 1:
            raise ValueError(f"ulysses_degree must be >= 1, got {self.ulysses_degree}")
        # Ulysses splits one request's sequence across the group; the group
        # must tile the device set exactly.
        if self.ulysses_degree != self.num_gpus:
            raise ValueError(
                f"ulysses_degree must equal num_gpus: "
                f"{self.ulysses_degree} != {self.num_gpus}"
            )

        if self.max_concurrent_jobs < 1:
            raise ValueError(
                f"max_concurrent_jobs must be >= 1, got {self.max_concurrent_jobs}"
            )
        if self.max_queued_jobs < self.max_concurrent_jobs:
            raise ValueError(
                f"max_queued_jobs ({self.max_queued_jobs}) must be >= "
                f"max_concurrent_jobs ({self.max_concurrent_jobs})"
            )
        if self.moe_quant is not None:
            from atom.diffusion.registry import resolve_pipeline_class

            supported = resolve_pipeline_class(self.pipeline_class).moe_quants
            if self.moe_quant not in supported:
                raise ValueError(
                    f"{self.pipeline_class} takes moe_quant in {supported}, "
                    f"not {self.moe_quant!r}"
                )
        if self.num_inference_steps is None:
            from atom.diffusion.registry import resolve_pipeline_class

            pipeline = resolve_pipeline_class(self.pipeline_class)
            self.num_inference_steps = pipeline.default_inference_steps
        if self.num_inference_steps < 1:
            raise ValueError(
                f"num_inference_steps must be >= 1, got {self.num_inference_steps}"
            )
