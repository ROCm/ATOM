# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Load the weights once and make one 720p clip per seed.

torchrun --nproc-per-node 8 clip.py PROMPT_FILE SECONDS OUT_DIR SEED [SEED ...]
"""

import logging
import sys
import time
from pathlib import Path

import torch.distributed as dist
from common import start

from atom.diffusion.request import DiffusionJob

prompt_file, seconds, out_dir, *seeds = sys.argv[1:]
prompt = Path(prompt_file).read_text(encoding="utf-8").strip()
logging.basicConfig(level=logging.WARNING)
runner, rank, _ = start(out_dir)
for seed in seeds:
    job = DiffusionJob(
        prompt=prompt,
        num_inference_steps=runner.config.num_inference_steps,
        seed=int(seed),
        job_id=f"clip-{seed}",
        target={"duration_seconds": float(seconds)},
    )
    dist.barrier()
    begin = time.time()
    runner.run_job(job)
    if rank == 0:
        print(
            f"seed {seed}: {time.time() - begin:.1f} s, {job.output_path}", flush=True
        )
dist.destroy_process_group()
