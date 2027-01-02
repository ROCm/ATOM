# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""MAGI-2 decoders: narrow networks with random weights."""

import json

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

from atom.diffusion.models.magi2.decoders import AudioDecoder, VideoDecoder
from atom.diffusion.ulysses import UlyssesGroup

# Lists run from pixel to latent, as in the released config.
CONFIG = {
    "decoder_causal": False,
    "decoder_is_dw_conv": [False] * 4,
    "decoder_block_out_channels": [8, 8, 8, 16],
    "decoder_layers_per_block": [1] * 5,
    "decoder_spatio_temporal_scaling": [True, True, True, False],
    "decoder_spatio_only": [True, False, False, False],
    "out_channels": 3,
    "patch_size": 2,
    "patch_size_t": 1,
    "latent_channels": 48,
    "step_size": 5,
    "first_chunk_size": 5,
    "temporal_compression_ratio": 4,
    "spatial_compression_ratio": 16,
}


@pytest.fixture(scope="module")
def video_vae(tmp_path_factory):
    path = tmp_path_factory.mktemp("video_vae")
    torch.manual_seed(0)
    (path / "config.json").write_text(json.dumps(CONFIG))
    save_file(VideoDecoder(CONFIG).state_dict(), path / "model.safetensors")
    return path


def _decode(rank, world, path, out, frames):
    torch.set_num_threads(4)
    if world > 1:
        dist.init_process_group(
            "gloo", init_method=f"file://{out}/store", rank=rank, world_size=world
        )
    decoder = VideoDecoder.from_pretrained(str(path), device="cpu")
    latent = torch.randn(48, frames, 4, 6, generator=torch.Generator().manual_seed(0))
    video = decoder.decode(latent, UlyssesGroup())
    assert (video is None) == (rank > 0)
    if rank == 0:
        torch.save(video, out / f"{world}.pt")
    if world > 1:
        dist.destroy_process_group()


@pytest.mark.parametrize("frames", [1, 5, 16])
def test_ranks_decode_what_one_gpu_decodes(video_vae, tmp_path, frames):
    _decode(0, 1, video_vae, tmp_path, frames)
    want = torch.load(tmp_path / "1.pt")
    assert want.shape == (3, 4 * frames - 3, 64, 96)
    assert want.std() > 1e-3
    mp.spawn(_decode, args=(2, video_vae, tmp_path, frames), nprocs=2)
    assert torch.equal(torch.load(tmp_path / "2.pt"), want)


def test_video_layout_the_code_does_not_implement_is_refused():
    with pytest.raises(ValueError, match="causal"):
        VideoDecoder({**CONFIG, "decoder_causal": True})
    with pytest.raises(ValueError, match="first window"):
        VideoDecoder({**CONFIG, "first_chunk_size": 4})


@torch.no_grad()
def test_audio_reads_a_weight_normalised_checkpoint(tmp_path):
    torch.manual_seed(0)
    model = AudioDecoder(channels=8)
    for name, p in model.named_parameters():
        if name.endswith(("alpha", "beta")):
            p.zero_()
        elif name.endswith("gamma"):
            p.fill_(1)
    model.mean.normal_()
    model.std.uniform_(0.5, 1.5)
    state = {"encoder.weight": torch.zeros(1), "rope.inv_freq": torch.zeros(1)}
    stats = {"mean": model.mean, "std": model.std}
    for name, value in model.state_dict().items():
        if name in stats:
            continue
        if value.ndim == 3:
            state[name + "_g"] = value.flatten(1).norm(dim=1).view(-1, 1, 1)
            state[name + "_v"] = 3 * value
        else:
            state[name] = value
    torch.save(state, tmp_path / "vae.pyt")
    paths = str(tmp_path / "vae.pyt"), str(tmp_path / "stats.safetensors")
    save_file(stats, paths[1])
    loaded = AudioDecoder.from_pretrained(*paths, device="cpu")
    latent = torch.randn(20, 64)
    wave = loaded.decode(latent)
    assert wave.shape == (2, 20 * 1024)
    assert wave.std() > 0
    torch.testing.assert_close(wave, model.decode(latent), rtol=1e-3, atol=1e-5)

    save_file({"mean": model.mean}, paths[1])
    with pytest.raises(RuntimeError, match="std"):
        AudioDecoder.from_pretrained(*paths, device="cpu")
