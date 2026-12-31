# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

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
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    cls = Magi2Pipeline
    config = DiffusionConfig(
        model_path=os.environ["MAGI2_ROOT"],
        pipeline_class=f"{cls.__module__}.{cls.__qualname__}",
        num_gpus=world,
        ulysses_degree=world,
        output_dir=output_dir,
        moe_quant=os.environ.get("MAGI2_MOE_QUANT") or None,
    )
    pipeline = cls(config, UlyssesGroup())
    pipeline.load_components()
    dist.barrier()
    runner = PipelineRunner(config, pipeline, device=device)
    runner.place_components()
    return runner, rank, world
