# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Start the MAGI-2 pipeline in a torchrun job, without the server."""

import os

import torch
import torch.distributed as dist

from atom.diffusion.config import DiffusionConfig
from atom.diffusion.engine.pipeline_runner import PipelineRunner
from atom.diffusion.models.magi2.pipeline import Magi2Pipeline
from atom.diffusion.ulysses import UlyssesGroup


def start(output_dir: str) -> tuple[PipelineRunner, int, int]:
    """The loaded pipeline's runner, this rank and the world size."""
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    world = dist.get_world_size()
    cls = Magi2Pipeline
    config = DiffusionConfig(
        model_path=os.environ["MAGI2_ROOT"],
        pipeline_class=f"{cls.__module__}.{cls.__qualname__}",
        num_gpus=world,
        ulysses_degree=world,
        num_inference_steps=cls.default_inference_steps,
        output_dir=output_dir,
    )
    pipeline = cls(config, UlyssesGroup())
    pipeline.load_components()
    dist.barrier()
    runner = PipelineRunner(config, pipeline, device=torch.device("cuda", rank))
    runner.place_components()
    return runner, rank, world
