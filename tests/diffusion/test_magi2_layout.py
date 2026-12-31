# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MAGI-2 parts that need no GPU: layout, RoPE, schedule, parameters."""

import itertools
import json
import os
import struct
from glob import glob
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from atom.diffusion.models.magi2.arch import Magi2Arch
from atom.diffusion.models.magi2.denoise import timesteps
from atom.diffusion.models.magi2.dit import Magi2DiT
from atom.diffusion.models.magi2.layout import (
    SequenceLayout,
    audio_latents,
    latent_frames,
    rope_cos_sin,
    rope_positions,
)
from atom.diffusion.ulysses import UlyssesGroup


def test_ten_second_720p_sizes():
    grid = (latent_frames(250), 720 // 16, 1280 // 16)
    layout = SequenceLayout(grid=grid, audio=audio_latents(10.0), text=100)
    assert grid == (63, 45, 80)
    assert (layout.video, layout.audio) == (226800, 431)


@pytest.mark.parametrize("world", [1, 2, 4, 8])
def test_shards_tile_the_sequence(world):
    sizes = [0, 0, 0]
    for rank in range(world):
        layout = SequenceLayout((3, 4, 5), audio=7, text=11, world=world, rank=rank)
        ranges = layout.modality_ranges
        assert ranges[0][0] == 0 and ranges[-1][1] == layout.local
        assert all(a[1] == b[0] for a, b in itertools.pairwise(ranges))
        sizes = [n + stop - start for n, (start, stop) in zip(sizes, ranges)]
    assert sizes == [60, 7, 11 + layout.total - layout.used]
    assert layout.total % world == 0


def test_rope_positions():
    layout = SequenceLayout((3, 2, 4), audio=5, text=3, world=8)
    pos = rope_positions(layout, fps=25.0)
    video = pos[: layout.video].view(3, 2, 4, 4)
    assert torch.equal(video[0, ..., 1], torch.zeros(2, 4))
    # 9 pixel frames: 1 + 4 + 4, so the centres are 3 and 7 frames in.
    seconds = video[1:, 0, 0, 1] / 5
    clip = max(9 / 25, 5 * 1024 / 44100)
    chunk = (clip - 1 / 25) / 2
    torch.testing.assert_close(
        seconds, torch.tensor([1 / 25 + chunk / 2, 1 / 25 + chunk * 1.5])
    )
    assert video[0, 0, :, 3].tolist() == [-1.5, -0.5, 0.5, 1.5]
    audio = pos[layout.video : layout.video + 5]
    assert audio[:, 0].tolist() == [1] * 5
    torch.testing.assert_close(audio[2, 1], torch.tensor(clip / 2 * 5))
    assert pos[layout.video + 5 : layout.used, 0].tolist() == [2, 3, 4]
    assert not pos[layout.used :].any()

    cache = rope_cos_sin(pos, bands=12, theta=10000.0)
    assert cache.shape == (layout.total, 96)
    torch.testing.assert_close(cache[:, 12], pos[:, 1].cos())
    torch.testing.assert_close(cache[:, 48 + 12], pos[:, 1].sin())


def test_timesteps():
    t = timesteps(16, 7.0)
    assert (len(t), t[0], t[-1]) == (17, 1.0, 0.0)
    assert t[8] == pytest.approx(7 * 0.5 / 4)
    assert t == sorted(t, reverse=True)


def _scatter_worker(rank, world, path):
    dist.init_process_group(
        "gloo", init_method=f"file://{path}", rank=rank, world_size=world
    )
    group = UlyssesGroup()
    full = [torch.randn(6 * world, heads, 4) for heads in (8, 2, 2)]
    for x in full:
        dist.broadcast(x, 0)
    local = [x.chunk(world)[rank] for x in full]
    for got, x, own in zip(group.scatter_heads_many(*local), full, local):
        assert torch.equal(got, x.chunk(world, dim=1)[rank])
        assert torch.equal(group.gather_heads(got.contiguous()), own)
    dist.destroy_process_group()


def test_scatter_heads_many(tmp_path):
    mp.spawn(_scatter_worker, args=(2, tmp_path / "store"), nprocs=2)


def _checkpoint_header(path):
    tensors = {}
    for shard in glob(os.path.join(path, "model-*.safetensors")):
        with open(shard, "rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        header.pop("__metadata__", None)
        tensors.update({k: (v["dtype"], v["shape"]) for k, v in header.items()})
    return tensors


@pytest.mark.skipif("MAGI2_ROOT" not in os.environ, reason="needs the checkpoint")
@pytest.mark.parametrize("world", [1, 8])
def test_parameters_match_the_checkpoint(world):
    names = {torch.float32: "F32", torch.bfloat16: "BF16"}
    group = SimpleNamespace(world_size=world, rank=0)
    with torch.device("meta"):
        model = Magi2DiT(Magi2Arch(), group)
    ours = {}
    for name, p in model.state_dict().items():
        shape = list(p.shape)
        if ".moe_mlp." in name:
            shape[0] *= world
        ours[name] = (names[p.dtype], shape)
    assert ours == _checkpoint_header(os.path.join(os.environ["MAGI2_ROOT"], "base"))
