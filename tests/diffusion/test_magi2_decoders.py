# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MAGI-2 decoders with their released weights, on small latents."""

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from atom.diffusion.models.magi2.decoders import AudioDecoder, VideoDecoder
from atom.diffusion.ulysses import UlyssesGroup

ROOT = os.environ.get("MAGI2_ROOT", "")
pytestmark = pytest.mark.skipif(not ROOT, reason="needs the released weights")


def _latent(frames):
    generator = torch.Generator().manual_seed(0)
    return torch.randn(48, frames, 4, 6, generator=generator)


def _decode(rank, world, path, frames):
    torch.set_num_threads(4)
    if world > 1:
        dist.init_process_group(
            "gloo", init_method=f"file://{path}/store", rank=rank, world_size=world
        )
    decoder = VideoDecoder.from_pretrained(f"{ROOT}/turbo_vae", device="cpu")
    out = decoder.decode(_latent(frames), UlyssesGroup())
    assert (out is None) == (rank > 0)
    if rank == 0:
        torch.save(out, path / f"{world}.pt")
    if world > 1:
        dist.destroy_process_group()


@pytest.mark.parametrize("frames", [5, 16])
def test_video(tmp_path, frames):
    _decode(0, 1, tmp_path, frames)
    want = torch.load(tmp_path / "1.pt")
    assert want.shape == (3, 4 * frames - 3, 64, 96)
    mp.spawn(_decode, args=(2, tmp_path, frames), nprocs=2)
    assert torch.equal(torch.load(tmp_path / "2.pt"), want)


def test_audio():
    decoder = AudioDecoder.from_pretrained(
        f"{ROOT}/ear_vae/pretrained_weight/ear_vae_44k.pyt",
        f"{ROOT}/base/audio_latent_stats.safetensors",
        device="cpu",
    )
    wave = decoder.decode(torch.randn(20, 64))
    assert wave.shape == (2, 20 * 1024)
    assert wave.isfinite().all() and wave.std() > 1e-3
