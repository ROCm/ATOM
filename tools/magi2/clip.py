# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Load the weights once and make one 720p clip per seed.

clip.py PROMPT_FILE SECONDS OUT_DIR SEED [SEED ...]
"""

import logging
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

from atom.diffusion.config import DiffusionConfig
from atom.diffusion.engine.pipeline_runner import PipelineRunner
from atom.diffusion.models.magi2.pipeline import Magi2Pipeline
from atom.diffusion.request import DiffusionJob
from atom.diffusion.ulysses import UlyssesGroup

prompt_file, seconds, out_dir, *seeds = sys.argv[1:]
prompt = Path(prompt_file).read_text(encoding="utf-8").strip()
logging.basicConfig(level=logging.WARNING)
rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl")
world = dist.get_world_size()
say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
cfg = DiffusionConfig(
    model_path=os.environ["MAGI2_ROOT"],
    pipeline_class="x.y",
    num_gpus=world,
    ulysses_degree=world,
    num_inference_steps=16,
    output_dir=out_dir,
)
pipe = Magi2Pipeline(cfg, UlyssesGroup())
t = time.time()
pipe.load_components()
dist.barrier()
say(f"loaded in {time.time()-t:.0f}s")
runner = PipelineRunner(cfg, pipe, device=torch.device("cuda", rank))
runner.place_components()
for seed in seeds:
    job = DiffusionJob(
        prompt=prompt,
        num_inference_steps=16,
        seed=int(seed),
        job_id=f"clip-{seed}",
        target={"duration_seconds": float(seconds)},
    )
    dist.barrier()
    t = time.time()
    batch = runner.run_job(job)
    x = batch.require("video_latent")
    say(
        f"seed {seed}: {time.time()-t:.1f}s finite={bool(x.isfinite().all())} file {job.output_path}"
    )
dist.destroy_process_group()
