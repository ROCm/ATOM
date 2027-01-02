# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Architecture of the MAGI-2 audio-video DiT."""

from dataclasses import dataclass

MODALITIES = 3
"""Per-modality weights are stacked in this order: video, audio, text."""


@dataclass(frozen=True)
class Magi2Arch:
    """Shape of the DiT.

    Loading takes the sizes from the checkpoint's config. The defaults are the
    released model, for tests; what the config does not state is only here.
    """

    num_layers: int = 40
    # First and last two layers: per-modality attention weights and a dense MLP.
    multimodal_layers: tuple[int, ...] = (0, 1, 38, 39)
    hidden_size: int = 6144
    num_streams: int = 4

    num_heads: int = 64
    num_kv_heads: int = 8
    head_dim: int = 128
    dense_intermediate: int = 16384

    moe_heads: int = 16
    experts_per_head: int = 256
    experts_per_token: int = 8
    moe_head_dim: int = 512
    moe_intermediate: int = 2048
    shared_intermediate: int = 2048
    route_scale: float = 5.16
    activation_limit: float = 7.0

    video_channels: int = 48
    audio_channels: int = 64
    text_dim: int = 5120
    time_dim: int = 64

    rope_bands: int = 12
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    sinkhorn_iters: int = 20
    sinkhorn_eps: float = 1e-12

    @classmethod
    def from_config(cls, config: dict) -> "Magi2Arch":
        """From the ``config.json`` next to the DiT shards."""
        moe = config["moe_config"]
        layers, multimodal = config["num_layers"], tuple(config["mm_layers"])
        if sorted((*multimodal, *moe["moe_layers"])) != list(range(layers)):
            raise ValueError("every layer must be in one of mm_layers and moe_layers")
        shared = moe["shared_expert_intermediate_size"]
        if moe["modality_specific_expert_intermediate_size"] != shared:
            raise ValueError("shared and per-modality MLPs must have the same width")
        moe_heads, routed = moe["num_heads"], moe["split_merge_intermediate_size"]
        if routed % moe_heads:
            raise ValueError(f"{routed} routed channels for {moe_heads} MoE heads")
        return cls(
            num_layers=layers,
            multimodal_layers=multimodal,
            hidden_size=config["hidden_size"],
            num_streams=config["mhc_config"]["num_stream"],
            num_heads=config["num_heads_q"],
            num_kv_heads=config["num_heads_kv"],
            head_dim=config["head_dim"],
            dense_intermediate=config["intermediate_size"],
            moe_heads=moe_heads,
            experts_per_head=moe["num_experts"],
            experts_per_token=moe["top_k"],
            moe_head_dim=routed // moe_heads,
            moe_intermediate=moe["expert_intermediate_size"],
            shared_intermediate=shared,
            route_scale=moe["route_scale"],
            video_channels=config["video_in_channels"],
            audio_channels=config["audio_in_channels"],
            text_dim=config["text_in_channels"],
        )

    @property
    def embed_size(self) -> int:
        """Width of the token embedding: every residual stream, flattened."""
        return self.num_streams * self.hidden_size

    @property
    def rope_dim(self) -> int:
        """Rotated head dims: cos and sin halves over (order, t, h, w)."""
        return 2 * 4 * self.rope_bands

    def validate_world_size(self, world: int) -> None:
        for name in ("num_heads", "num_kv_heads", "moe_heads"):
            if getattr(self, name) % world:
                raise ValueError(
                    f"{name} ({getattr(self, name)}) must be divisible by the "
                    f"world size ({world})"
                )
