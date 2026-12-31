# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""MAGI-2 gives the same answer on any number of GPUs."""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from atom.diffusion.models.magi2.arch import Magi2Arch
from atom.diffusion.models.magi2.denoise import denoise
from atom.diffusion.models.magi2.dit import Magi2DiT, RoutedExperts
from atom.diffusion.models.magi2.weights import AUDIO_STATS_FILE, load_weights

# A short stack keeps the random checkpoint near 30 GB.
ARCH = Magi2Arch(num_layers=3, multimodal_layers=(0, 2))
GRID = (5, 12, 20)


@torch.no_grad()
def _write_checkpoint(path):
    from safetensors.torch import save_file

    torch.manual_seed(0)
    with torch.device("cuda"):
        model = Magi2DiT(ARCH)
    for name, p in model.named_parameters():
        if "norm" in name:
            p.uniform_(0.5, 1.5)
        elif p.ndim == 1:
            p.normal_(0, 0.1)
        else:
            p.normal_(0, p.shape[-1] ** -0.5)
    for m in model.modules():
        if isinstance(m, RoutedExperts):
            m.router.weight.normal_(0, 1)
    state = {k: v.cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(path / "model.safetensors"))
    # Released in the same directory, and not a DiT weight.
    save_file({"mean": torch.zeros(64)}, str(path / AUDIO_STATS_FILE))


def _worker(rank, world, path, name, scale):
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group(
            "nccl",
            init_method=f"file://{path}/store_{name}",
            rank=rank,
            world_size=world,
        )
    with torch.device("cuda"):
        model = Magi2DiT(ARCH)
    load_weights(model, str(path))
    generator = torch.Generator().manual_seed(1)
    # 99 text rows leave padding at every world size above 1.
    noise = [
        torch.randn(rows, width, generator=generator).cuda()
        for rows, width in ((5 * 12 * 20, 48), (20, 64), (99, 5120))
    ]
    noise[0] *= scale
    out = denoise(model, *noise, grid=GRID, fps=25.0, steps=2)
    if rank == 0:
        torch.save([x.cpu() for x in out], path / f"{name}.pt")
    if world > 1:
        dist.destroy_process_group()


@pytest.mark.arch("gfx950")
@pytest.mark.multi_gpu(2)
def test_same_result_on_any_world_size(tmp_path):
    worlds = [w for w in (1, 2, 4, 8) if w <= torch.cuda.device_count()]
    _write_checkpoint(tmp_path)
    torch.cuda.empty_cache()
    runs = {f"world{w}": (w, 1.0) for w in worlds}
    # Random weights amplify rounding, so the yardstick is what a change of one
    # part in a million to the input does on a single GPU.
    runs["control"] = (1, 1 + 1e-6)
    for name, (world, scale) in runs.items():
        mp.spawn(_worker, args=(world, tmp_path, name, scale), nprocs=world)
    out = {name: torch.load(tmp_path / f"{name}.pt") for name in runs}
    want = out.pop("world1")
    error = {
        name: max(((g - w).norm() / w.norm()).item() for g, w in zip(got, want))
        for name, got in out.items()
    }
    limit = 2 * error.pop("control")
    assert limit < 0.5
    assert all(e < limit for e in error.values()), (error, limit)
