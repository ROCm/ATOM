# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
#
# The networks follow Turbo-VAED (https://github.com/hustvl/Turbo-VAED,
# Apache-2.0) and EAR_VAE (https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE,
# Apache-2.0), itself built on stable-audio-tools (MIT).

"""Latents to pixels and waveform: TurboVAED video, EAR-VAE audio."""

import json
import os

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from atom.diffusion.latents import denormalize_latents
from atom.diffusion.ulysses import UlyssesGroup

# Channel statistics of the Wan2.2 VAE latents the DiT works in, eight channels a
# row. The released video decoder's config does not carry them.
VIDEO_MEAN = (
    (-0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557),
    (-0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825),
    (-0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502),
    (-0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230),
    (-0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748),
    (0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667),
)
VIDEO_STD = (
    (0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013),
    (0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978),
    (0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659),
    (0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093),
    (0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887),
    (0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744),
)

# --- video ----------------------------------------------------------------


def _channel_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    scale = torch.rsqrt(x.float().pow(2).mean(1, keepdim=True) + eps)
    return (x * scale).to(x.dtype)


class _Conv3d(nn.Module):
    """3-D convolution that repeats the edge frames in time."""

    def __init__(self, inputs: int, outputs: int, kernel=(3, 3, 3)) -> None:
        super().__init__()
        self.time_pad = kernel[0] // 2
        padding = (0, kernel[1] // 2, kernel[2] // 2)
        self.conv = nn.Conv3d(inputs, outputs, kernel, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.time_pad:
            pad = (0, 0, 0, 0, self.time_pad, self.time_pad)
            x = F.pad(x, pad, mode="replicate")
        return self.conv(x)


class _ResBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int, *, relu: bool = False) -> None:
        super().__init__()
        self.act = F.relu if relu else F.silu
        self.conv1 = _Conv3d(inputs, outputs)
        self.conv2 = _Conv3d(outputs, outputs)
        self.conv_shortcut = (
            _Conv3d(inputs, outputs, (1, 1, 1)) if inputs != outputs else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(_channel_norm(x)))
        h = self.conv2(F.silu(_channel_norm(h)))
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(_channel_norm(x, eps=1e-6))
        return x + h


class _Upsample(nn.Module):
    """Doubles height and width, and time too unless ``spatial_only``."""

    def __init__(self, channels: int, *, spatial_only: bool) -> None:
        super().__init__()
        # Index 1 is the checkpoint's name; index 0 has no weights.
        self.resample = nn.Sequential(
            nn.Identity(), nn.Conv2d(channels, channels, 3, padding=1)
        )
        self.time_conv = (
            None if spatial_only else _Conv3d(channels, 2 * channels, (3, 1, 1))
        )

    def forward(self, x: torch.Tensor, *, first: bool) -> torch.Tensor:
        if self.time_conv is not None:
            even, odd = self.time_conv(x).chunk(2, dim=1)
            x = torch.stack((even, odd), dim=3).flatten(2, 3)
            if first:
                # The clip's first latent frame holds a single pixel frame.
                x = x[:, :, 1:]
        batch, _, frames = x.shape[:3]
        x = x.transpose(1, 2).flatten(0, 1)
        x = self.resample(x.repeat_interleave(2, -1).repeat_interleave(2, -2))
        return x.unflatten(0, (batch, frames)).transpose(1, 2)


class _Stage(nn.Module):
    def __init__(
        self, inputs: int, outputs: int, layers: int, *, up: bool, spatial_only: bool
    ) -> None:
        super().__init__()
        self.conv_in = _ResBlock(inputs, outputs) if inputs != outputs else None
        self.upsamplers = (
            nn.ModuleList([_Upsample(outputs, spatial_only=spatial_only)])
            if up
            else None
        )
        self.resnets = nn.ModuleList(
            _ResBlock(outputs, outputs, relu=up) for _ in range(layers)
        )

    def forward(self, x: torch.Tensor, *, first: bool) -> torch.Tensor:
        if self.conv_in is not None:
            x = self.conv_in(x)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x, first=first)
        for block in self.resnets:
            x = block(x)
        return x


class _VideoNet(nn.Module):
    """Built from the checkpoint's config, which lists stages from pixel to latent."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        if (
            config["decoder_causal"]
            or any(config["decoder_is_dw_conv"])
            or config["patch_size_t"] != 1
        ):
            raise ValueError(
                "causal, depthwise and time-patched video decoders are not supported"
            )
        widths = config["decoder_block_out_channels"][::-1]
        middle, *layers = config["decoder_layers_per_block"][::-1]
        ups = config["decoder_spatio_temporal_scaling"][::-1]
        spatial = config["decoder_spatio_only"][::-1]
        self.colors, self.patch = config["out_channels"], config["patch_size"]
        self.conv_in = _Conv3d(config["latent_channels"], widths[0])
        self.mid_block = nn.Module()
        self.mid_block.resnets = nn.ModuleList(
            _ResBlock(widths[0], widths[0]) for _ in range(middle)
        )
        self.up_blocks = nn.ModuleList(
            _Stage(inputs, outputs, count, up=up, spatial_only=only)
            for inputs, outputs, count, up, only in zip(
                (widths[0], *widths), widths, layers, ups, spatial
            )
        )
        self.conv_out = _Conv3d(widths[-1], self.colors * self.patch**2)

    def forward(self, x: torch.Tensor, *, first: bool) -> torch.Tensor:
        x = self.conv_in(x)
        for block in self.mid_block.resnets:
            x = block(x)
        for stage in self.up_blocks:
            x = stage(x, first=first)
        x = self.conv_out(F.silu(_channel_norm(x)))
        # Channels are (rgb, x offset, y offset) of each patch.
        x = x.unflatten(1, (self.colors, self.patch, self.patch))
        x = x.permute(0, 1, 4, 5, 3, 6, 2)
        return x.flatten(5, 6).flatten(3, 4)


class VideoDecoder(nn.Module):
    """TurboVAED decoder over overlapping windows in time.

    Windows are independent, so ranks decode them in parallel.
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.decoder = _VideoNet(config)
        # Latent frames each window contributes; it reads one more on each side.
        self.window = config["step_size"]
        if config["first_chunk_size"] != self.window:
            raise ValueError("the first window must be as long as the others")
        self.time_scale = config["temporal_compression_ratio"]
        self.space_scale = config["spatial_compression_ratio"]

    @classmethod
    def from_pretrained(cls, path: str, *, device: torch.device | str):
        from safetensors.torch import load_file

        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
        with torch.device(device):
            model = cls(config)
        state = load_file(os.path.join(path, "model.safetensors"))
        model.load_state_dict(state)
        return model.to(torch.bfloat16).eval().requires_grad_(False)

    def _window(self, z: torch.Tensor, index: int) -> torch.Tensor:
        """Pixel frames of window ``index``, without the context's frames."""
        start = index * self.window
        stop = start + self.window
        left, right = int(index > 0), int(stop < z.shape[2])
        x = self.decoder(z[:, :, start - left : stop + right], first=index == 0)
        return x[:, :, left * self.time_scale : x.shape[2] - right * self.time_scale]

    @torch.no_grad()
    def decode(
        self, latent: torch.Tensor, ulysses: UlyssesGroup | None = None
    ) -> torch.Tensor | None:
        """``[48, T, h, w]`` -> ``[3, 4T-3, 16h, 16w]`` in [0, 1], on rank 0.

        Collective: every rank passes the same latent. Others return None.
        """
        ulysses = ulysses or UlyssesGroup()
        world, rank = ulysses.world_size, ulysses.rank
        z = denormalize_latents(
            latent[None].float(),
            mean=torch.tensor(VIDEO_MEAN).flatten(),
            std=torch.tensor(VIDEO_STD).flatten(),
            name="video_vae",
        )
        frames = z.shape[2]
        windows = -(-frames // self.window)
        # A short last window repeats the last latent frame.
        extra = windows * self.window - frames
        z = torch.cat((z, z[:, :, -1:].expand(-1, -1, extra, -1, -1)), dim=2)
        z = z.to(torch.bfloat16)

        length = self.window * self.time_scale
        height, width = (size * self.space_scale for size in z.shape[3:])
        shape = (1, self.decoder.colors, length, height, width)
        parts = []
        for base in range(0, windows, world):
            index = base + rank
            mine = z.new_zeros(shape)
            if index < windows:
                x = self._window(z, index)
                # The first window is a few frames short; align at the end.
                mine[:, :, length - x.shape[2] :] = x
            if world == 1:
                parts.append(mine)
                continue
            got = [torch.empty_like(mine) for _ in range(world)] if rank == 0 else None
            dst = 0 if ulysses.group is None else dist.get_global_rank(ulysses.group, 0)
            dist.gather(mine, got, dst=dst, group=ulysses.group)
            if rank == 0:
                parts += got[: windows - base]
        if rank != 0:
            return None
        video = torch.cat(parts, dim=2)[0]
        stop = video.shape[1] - extra * self.time_scale
        video = video[:, self.time_scale - 1 : stop].float()
        return video.add_(1).div_(2).clamp_(0, 1)


# --- audio ----------------------------------------------------------------


class _Snake(nn.Module):
    """``x + sin^2(a x) / b`` with per-channel log-scale ``a`` and ``b``."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(channels))
        self.beta = nn.Parameter(torch.empty(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.alpha.exp()[:, None], self.beta.exp()[:, None]
        return x + (x * a).sin().pow(2) / (b + 1e-9)


class _Residual(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        pad = 3 * dilation
        self.layers = nn.Sequential(
            _Snake(channels),
            nn.Conv1d(channels, channels, 7, dilation=dilation, padding=pad),
            _Snake(channels),
            nn.Conv1d(channels, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class _AudioStage(nn.Module):
    def __init__(self, inputs: int, outputs: int, stride: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            _Snake(inputs),
            nn.ConvTranspose1d(
                inputs, outputs, 2 * stride, stride=stride, padding=stride // 2
            ),
            *(_Residual(outputs, dilation) for dilation in (1, 3, 9)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class _LayerNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(dim))
        self.beta = nn.Parameter(torch.empty(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, x.shape[-1:], self.gamma, self.beta)


class _GatedLinear(nn.Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.proj = nn.Linear(inputs, 2 * outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.silu(gate)


class _AudioBlock(nn.Module):
    HEAD_DIM = 32

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.pre_norm = _LayerNorm(dim)
        self.self_attn = nn.Module()
        self.self_attn.to_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.self_attn.to_out = nn.Linear(dim, dim, bias=False)
        self.ff_norm = _LayerNorm(dim)
        self.ff = nn.Module()
        self.ff.ff = nn.Sequential(
            _GatedLinear(dim, 4 * dim), nn.Identity(), nn.Linear(4 * dim, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.self_attn.to_qkv(self.pre_norm(x))
        q, k, v = (
            t.unflatten(-1, (-1, self.HEAD_DIM)).transpose(1, 2)
            for t in qkv.chunk(3, dim=-1)
        )
        h = F.scaled_dot_product_attention(_audio_rope(q), _audio_rope(k), v)
        x = x + self.self_attn.to_out(h.transpose(1, 2).flatten(2))
        return x + self.ff.ff(self.ff_norm(x))


def _audio_rope(x: torch.Tensor) -> torch.Tensor:
    """RoPE over the whole head, ``[..., rows, dim]``."""
    rows, dim = x.shape[-2:]
    index = torch.arange(0, dim, 2, device=x.device, dtype=torch.float32)
    position = torch.arange(rows, device=x.device, dtype=torch.float32)
    angles = position[:, None] * 10000.0 ** (-index / dim)
    a, b = x.chunk(2, dim=-1)
    cos, sin = angles.cos(), angles.sin()
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


def _fold_weight_norm(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Replace each ``weight_g``/``weight_v`` pair by the weight it stands for."""
    out = {}
    for name, value in state.items():
        if name.endswith(".weight_v"):
            base = name.removesuffix("_v")
            norm = value.flatten(1).norm(dim=1).view(-1, 1, 1)
            out[base] = value * (state[base + "_g"] / norm)
        elif not name.endswith(".weight_g"):
            out[name] = value
    return out


class AudioDecoder(nn.Module):
    """EAR-VAE decoder: 64-channel latents to 44.1 kHz stereo."""

    WIDTHS = (16, 8, 4, 2, 1, 1)
    STRIDES = (8, 4, 4, 4, 2)

    def __init__(self, channels: int) -> None:
        super().__init__()
        widths = [channels * width for width in self.WIDTHS]
        self.transformers = nn.Module()
        self.transformers.layers = nn.ModuleList(_AudioBlock(64) for _ in range(2))
        self.decoder = nn.Module()
        self.decoder.layers = nn.Sequential(
            nn.Conv1d(64, widths[0], 7, padding=3),
            *map(_AudioStage, widths, widths[1:], self.STRIDES),
            _Snake(channels),
            nn.Conv1d(channels, 2, 7, padding=3, bias=False),
        )
        self.register_buffer("mean", torch.empty(64), persistent=False)
        self.register_buffer("std", torch.empty(64), persistent=False)

    @classmethod
    def from_pretrained(cls, path: str, stats: str, *, device: torch.device | str):
        """``path`` is the EAR-VAE file, ``stats`` the DiT's latent statistics."""
        from safetensors.torch import load_file

        state = torch.load(path, map_location="cpu", weights_only=True)
        # The encoder is unused, and RoPE frequencies are computed.
        state = {
            name: value
            for name, value in _fold_weight_norm(state).items()
            if not name.startswith("encoder.") and not name.endswith("inv_freq")
        }
        # The file has no config; its first layer gives the width.
        model = cls(state["decoder.layers.0.weight"].shape[0] // cls.WIDTHS[0])
        model.load_state_dict(state)
        for name, value in load_file(stats).items():
            getattr(model, name).copy_(value)
        return model.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """``[A, 64]`` -> ``[2, 1024 * A]`` waveform."""
        x = denormalize_latents(
            latent.float(), mean=self.mean, std=self.std, name="audio_vae"
        )[None]
        for block in self.transformers.layers:
            x = block(x)
        return self.decoder.layers(x.transpose(1, 2))[0]
