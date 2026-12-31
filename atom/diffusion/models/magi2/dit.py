# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""MAGI-2 audio-video DiT on aiter kernels.

Parameter names are the checkpoint's, so loading is a name lookup.

Parallelism is one sequence shard per rank. Attention and the routed experts
trade rows for heads with an all-to-all, so a rank attends over the whole
sequence with ``num_heads / world`` heads and holds the experts of
``moe_heads / world`` MoE heads. Everything else runs on local rows.

Precision: weights stored in FP32 (norms, gates, router, mHC, adapters) run in
FP32, the rest and the residual streams in BF16.
"""

import torch
from torch import nn
from torch.nn import functional as F

from atom.diffusion.attention import (
    dense_attention_with_lse,
    resolve_attention_backend,
)
from atom.diffusion.models.magi2.arch import MODALITIES, Magi2Arch
from atom.diffusion.models.magi2.layout import (
    SequenceLayout,
    rope_cos_sin,
    rope_positions,
    time_features,
)
from atom.diffusion.ulysses import UlyssesGroup

_BF16 = torch.bfloat16
_FP32 = torch.float32

# Cap on fused_moe's intermediate: moe_intermediate BF16 values per row and
# chosen expert, 7 GiB for a whole 10 s 720p sequence. Without ROCm/aiter#10041
# the kernels address it with a 32-bit byte offset: measured on gfx950, output is
# right at 2 GiB and wrong, without an error, at 4 GiB. The cap can go once the
# minimum aiter includes that change.
MOE_INTERMEDIATE_BYTES = 2 << 30

Ranges = tuple[tuple[int, int], ...]


def _param(*shape: int, dtype: torch.dtype) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)


class ModalityLinear(nn.Module):
    """Linear whose weight stacks one matrix per modality along the output."""

    def __init__(
        self, inputs: int, outputs: int, *, modalities: int = 1, dtype=_BF16
    ) -> None:
        super().__init__()
        self.outputs = outputs
        self.modalities = modalities
        self.weight = _param(modalities * outputs, inputs, dtype=dtype)

    def forward(self, x: torch.Tensor, ranges: Ranges) -> torch.Tensor:
        x = x.to(self.weight.dtype)
        if self.modalities == 1:
            return F.linear(x, self.weight)
        out = x.new_empty(x.shape[0], self.outputs)
        for (start, stop), weight in zip(ranges, self.weight.split(self.outputs)):
            if stop > start:
                out[start:stop] = F.linear(x[start:stop], weight)
        return out


class ModalityRMSNorm(nn.Module):
    """RMSNorm with one FP32 gain vector per modality."""

    def __init__(self, size: int, *, modalities: int, eps: float) -> None:
        super().__init__()
        self.size = size
        self.eps = eps
        self.weight = _param(modalities * size, dtype=_FP32)

    def forward(self, x: torch.Tensor, ranges: Ranges) -> torch.Tensor:
        """Returns FP32."""
        out = F.rms_norm(x.to(_FP32), (self.size,), eps=self.eps)
        gains = self.weight.split(self.size)
        if len(gains) == 1:
            return out.mul_(gains[0])
        for (start, stop), gain in zip(ranges, gains):
            out[start:stop].mul_(gain)
        return out


def _swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    from aiter.ops.activation import swiglu_and_mul

    out = gate_up.new_empty(*gate_up.shape[:-1], gate_up.shape[-1] // 2)
    swiglu_and_mul(out, gate_up)
    return out


class Attention(nn.Module):
    """Gated attention with a learned per-head sink threshold on the LSE."""

    def __init__(self, arch: Magi2Arch, *, modalities: int) -> None:
        super().__init__()
        self.arch = arch
        qkv = (arch.num_heads + 2 * arch.num_kv_heads) * arch.head_dim
        hidden = arch.hidden_size

        def linear(inputs: int, outputs: int, dtype=_BF16) -> ModalityLinear:
            return ModalityLinear(inputs, outputs, modalities=modalities, dtype=dtype)

        def norm(size: int) -> ModalityRMSNorm:
            return ModalityRMSNorm(size, modalities=modalities, eps=arch.norm_eps)

        self.pre_norm = norm(hidden)
        self.linear_qkv = linear(hidden, qkv)
        self.linear_g = linear(hidden, arch.num_heads, _FP32)
        self.q_norm = norm(arch.head_dim)
        self.k_norm = norm(arch.head_dim)
        self.sinks = _param(arch.num_heads, dtype=_FP32)
        self.linear_proj = linear(arch.num_heads * arch.head_dim, hidden)

    def _norm_rope_(
        self, q: torch.Tensor, k: torch.Tensor, rope: torch.Tensor, ranges: Ranges
    ) -> None:
        """QK norm and RoPE, in place.

        aiter's kernel takes two tensors with equal head counts. Under GQA q
        and k do not match, so each is passed as its own two halves.
        """
        from aiter.ops.triton.rope.fused_qk_norm_rope_cached import (
            fused_qk_norm_rope_cached,
        )

        q_gains = self.q_norm.weight.split(self.arch.head_dim)
        k_gains = self.k_norm.weight.split(self.arch.head_dim)
        if len(q_gains) == 1:
            ranges = ((0, q.shape[0]),)
        for (start, stop), q_gain, k_gain in zip(ranges, q_gains, k_gains):
            if stop == start:
                continue
            for x, gain in ((q, q_gain), (k, k_gain)):
                first, second = x[start:stop].chunk(2, dim=1)
                fused_qk_norm_rope_cached(
                    first, second, gain, gain, rope[start:stop], eps=self.arch.norm_eps
                )

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope: torch.Tensor,
        layout: SequenceLayout,
        ulysses: UlyssesGroup,
    ) -> torch.Tensor:
        a = self.arch
        rows, ranges = x.shape[0], layout.modality_ranges
        x = self.pre_norm(x, ranges)
        gate = self.linear_g(x, ranges).sigmoid()

        qkv = self.linear_qkv(x, ranges).view(rows, -1, a.head_dim)
        q, k, v = qkv.split((a.num_heads, a.num_kv_heads, a.num_kv_heads), dim=1)
        self._norm_rope_(q, k, rope, ranges)

        q, k, v = ulysses.scatter_heads_many(q, k, v)
        used = layout.used
        attended, lse = dense_attention_with_lse(
            q[:used], k[:used], v[:used], softmax_scale=a.head_dim**-0.5
        )
        # A query whose keys all score low is damped towards zero.
        sinks = self.sinks.chunk(ulysses.world_size)[ulysses.rank]
        attended.mul_(torch.sigmoid(lse - sinks).unsqueeze(-1))
        if used < layout.total:
            attended = F.pad(attended, (0, 0, 0, 0, 0, layout.total - used))

        out = ulysses.gather_heads(attended)
        out = out * gate.to(_BF16).unsqueeze(-1)
        return self.linear_proj(out.reshape(rows, -1), ranges)


class DenseMLP(nn.Module):
    def __init__(self, arch: Magi2Arch) -> None:
        super().__init__()
        hidden, inter = arch.hidden_size, arch.dense_intermediate
        self.pre_norm = ModalityRMSNorm(
            hidden, modalities=MODALITIES, eps=arch.norm_eps
        )
        self.gate_up_proj = ModalityLinear(hidden, 2 * inter, modalities=MODALITIES)
        self.down_proj = ModalityLinear(inter, hidden, modalities=MODALITIES)

    def forward(
        self, x: torch.Tensor, *, layout: SequenceLayout, ulysses: UlyssesGroup
    ) -> torch.Tensor:
        ranges = layout.modality_ranges
        x = self.gate_up_proj(self.pre_norm(x, ranges), ranges)
        return self.down_proj(_swiglu(x), ranges)


class Router(nn.Module):
    def __init__(self, experts: int, dim: int) -> None:
        super().__init__()
        self.weight = _param(experts, dim, dtype=_FP32)
        self.expert_bias = _param(experts, dtype=_FP32)


class RoutedExperts(nn.Module):
    """The experts of this rank's MoE heads.

    A MoE head routes its own slice of the hidden state among its own experts.
    aiter sees one expert pool: head ``h`` owns ids from ``h * experts_per_head``.

    ``quant="mxfp8"`` keeps the experts in FP8 with one power-of-two scale per 32
    weights; rows go in and come out in BF16 and the router stays FP32.
    """

    def __init__(
        self, arch: Magi2Arch, *, heads: int, quant: str | None = None
    ) -> None:
        super().__init__()
        if quant not in (None, "mxfp8"):
            raise ValueError(f"MAGI-2 experts take 'mxfp8' or None, not {quant!r}")
        self.arch = arch
        self.heads = heads
        self.quant = quant
        experts = heads * arch.experts_per_head
        dim, inter = arch.moe_head_dim, arch.moe_intermediate
        dtype = _BF16 if quant is None else torch.float8_e4m3fn
        self.W_gate_up = _param(experts, 2 * inter, dim, dtype=dtype)
        self.W_down = _param(experts, dim, inter, dtype=dtype)
        if quant:
            # Made by load_quantized; the checkpoint holds no scales.
            self.register_buffer("W_gate_up_scale", None, persistent=False)
            self.register_buffer("W_down_scale", None, persistent=False)
        self.router = Router(experts, dim)

    @torch.no_grad()
    def load_quantized(self, name: str, weight: torch.Tensor) -> None:
        """Quantize the BF16 ``W_gate_up`` or ``W_down`` into the kernel's layout."""
        from aiter import dtypes
        from aiter.ops.quant import per_1x32_f8_scale_f8_quant
        from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4
        from aiter.utility import fp4_utils

        target = getattr(self, name)
        if weight.shape != target.shape:
            raise ValueError(f"{name}: shape {weight.shape} != {target.shape}")
        values, scales = [], []
        # In parts, so the FP32 copies the quantizer makes stay small.
        for part in weight.split(64):
            value, scale = per_1x32_f8_scale_f8_quant(
                part.to(target.device),
                quant_dtype=dtypes.fp8,
                scale_type=dtypes.fp8_e8m0,
            )
            values.append(value.view(part.shape))
            scales.append(scale)
        scale = torch.cat(scales)
        gate_up = name == "W_gate_up"
        # Gate and up are interleaved in the kernel; W_down has no such pair.
        target.copy_(shuffle_weight_a16w4(torch.cat(values), 16, gate_up))
        if gate_up:
            self.W_gate_up_scale = shuffle_scale_a16w4(scale, len(target), True)
        else:
            self.W_down_scale = fp4_utils.e8m0_shuffle(scale)

    @torch.no_grad()
    def prepare_weights(self) -> None:
        """Put loaded expert weights in the kernel's layout. Call once."""
        if getattr(self.W_gate_up, "is_shuffled", False):
            raise RuntimeError("expert weights are already shuffled")
        if self.quant:
            if self.W_gate_up_scale is None or self.W_down_scale is None:
                raise RuntimeError("load_quantized() both expert tensors first")
            self.W_gate_up.is_shuffled = self.W_down.is_shuffled = True
            return

        from atom.model_ops.utils import shuffle_weights

        shuffle_weights(self.W_gate_up, self.W_down)

    def _route(self, x: torch.Tensor, head: int) -> tuple[torch.Tensor, torch.Tensor]:
        """FP32 weights and pool-wide INT32 expert ids, both ``[rows, k]``."""
        from atom.model_ops.topK import rocm_aiter_biased_grouped_topk_impl

        a = self.arch
        pool = slice(head * a.experts_per_head, (head + 1) * a.experts_per_head)
        logits = F.linear(x.to(_FP32), self.router.weight[pool])
        # Applies the sigmoid, picks by score + bias, and weighs by score.
        weights, ids = rocm_aiter_biased_grouped_topk_impl(
            logits,
            self.router.expert_bias[pool],
            num_expert_group=1,
            topk_group=1,
            need_renorm=True,
            topk=a.experts_per_token,
            routed_scaling_factor=a.route_scale,
        )
        return weights, ids.add_(pool.start)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``[rows, heads, dim]`` -> same shape."""
        if not getattr(self.W_gate_up, "is_shuffled", False):
            raise RuntimeError("call prepare_weights() after loading")

        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe

        a, out = self.arch, torch.empty_like(x)
        quant = {"quant_type": QuantType.No}
        if self.quant:
            quant = {
                "quant_type": QuantType.per_1x32,
                "w1_scale": self.W_gate_up_scale,
                "w2_scale": self.W_down_scale,
                "gate_mode": "interleave",
                # Left open, aiter may choose it by the row count.
                "quant_dtype_a": torch.float8_e4m3fn,
            }
        row_bytes = a.experts_per_token * a.moe_intermediate * x.element_size()
        chunk = MOE_INTERMEDIATE_BYTES // row_bytes
        for head in range(self.heads):
            for start in range(0, x.shape[0], chunk):
                rows = slice(start, start + chunk)
                part = x[rows, head].contiguous()
                weights, ids = self._route(part, head)
                out[rows, head] = fused_moe(
                    part,
                    self.W_gate_up,
                    self.W_down,
                    weights,
                    ids,
                    activation=ActivationType.Swiglu,
                    # aiter also picks its kernel by this being finite.
                    swiglu_limit=a.activation_limit,
                    **quant,
                )
        return out


class MoEMLP(nn.Module):
    """Routed experts plus a shared MLP plus a per-modality MLP."""

    def __init__(
        self, arch: Magi2Arch, *, world: int, moe_quant: str | None = None
    ) -> None:
        super().__init__()
        self.arch = arch
        hidden, inter = arch.hidden_size, arch.shared_intermediate
        routed = arch.moe_heads * arch.moe_head_dim
        self.pre_norm = ModalityRMSNorm(
            hidden, modalities=MODALITIES, eps=arch.norm_eps
        )
        self.split_linear = ModalityLinear(hidden, routed)
        self.merge_linear = ModalityLinear(routed, hidden)
        self.moe_mlp = RoutedExperts(
            arch, heads=arch.moe_heads // world, quant=moe_quant
        )
        self.shared_gate_up_proj = ModalityLinear(hidden, 2 * inter)
        self.shared_down_proj = ModalityLinear(inter, hidden)
        self.modality_gate_up_proj = ModalityLinear(
            hidden, 2 * inter, modalities=MODALITIES
        )
        self.modality_down_proj = ModalityLinear(inter, hidden, modalities=MODALITIES)

    def forward(
        self, x: torch.Tensor, *, layout: SequenceLayout, ulysses: UlyssesGroup
    ) -> torch.Tensor:
        a, ranges = self.arch, layout.modality_ranges
        x = self.pre_norm(x, ranges).to(_BF16)

        heads = self.split_linear(x, ranges).view(-1, a.moe_heads, a.moe_head_dim)
        heads = ulysses.gather_heads(self.moe_mlp(ulysses.scatter_heads(heads)))
        out = self.merge_linear(heads.reshape(x.shape[0], -1), ranges)

        shared = _swiglu(self.shared_gate_up_proj(x, ranges))
        out += self.shared_down_proj(shared, ranges)
        own = _swiglu(self.modality_gate_up_proj(x, ranges))
        out += self.modality_down_proj(own, ranges)
        return out


class HyperConnection(nn.Module):
    """Mixes the residual streams around one branch (mHC)."""

    class _Proj(nn.Module):
        def __init__(self, outputs: int, inputs: int) -> None:
            super().__init__()
            self.weight = _param(outputs, inputs, dtype=_FP32)

    def __init__(self, arch: Magi2Arch, *, modalities: int) -> None:
        super().__init__()
        self.arch = arch
        n = arch.num_streams
        self.outputs = 2 * n + n * n
        self.proj = self._Proj(modalities * self.outputs, arch.embed_size)
        self.bias = _param(self.outputs, dtype=_FP32)

    def forward(self, streams: torch.Tensor, branch, ranges: Ranges) -> torch.Tensor:
        """``[rows, streams, hidden]`` -> same shape, with ``branch`` applied."""
        from aiter.ops.mhc import mhc_post, mhc_pre

        a, rows = self.arch, streams.shape[0]
        weights = self.proj.weight.split(self.outputs)
        if len(weights) == 1:
            ranges = ((0, rows),)
        parts = [
            mhc_pre(
                streams[start:stop],
                weight,
                self.bias.new_ones(3),
                self.bias,
                rms_eps=a.norm_eps,
                hc_pre_eps=0.0,
                hc_sinkhorn_eps=a.sinkhorn_eps,
                hc_post_mult_value=2.0,
                sinkhorn_repeat=a.sinkhorn_iters,
            )
            for (start, stop), weight in zip(ranges, weights)
            if stop > start
        ]
        post, mix, x = (torch.cat(p) if len(p) > 1 else p[0] for p in zip(*parts))
        # aiter ends Sinkhorn on a column step and MAGI-2 on a row step. aiter
        # indexes the mix [in, out] and MAGI-2 [out, in].
        mix = mix / mix.sum(-1, keepdim=True)
        mix = mix.transpose(1, 2).contiguous()

        out = torch.empty_like(streams)
        mhc_post(out, branch(x), streams, post, mix)
        return out


class Layer(nn.Module):
    def __init__(
        self,
        arch: Magi2Arch,
        index: int,
        *,
        world: int,
        moe_quant: str | None = None,
    ) -> None:
        super().__init__()
        multimodal = index in arch.multimodal_layers
        modalities = MODALITIES if multimodal else 1
        self.attention = Attention(arch, modalities=modalities)
        self.mhc_attn = HyperConnection(arch, modalities=modalities)
        self.mlp = (
            DenseMLP(arch)
            if multimodal
            else MoEMLP(arch, world=world, moe_quant=moe_quant)
        )
        self.mhc_mlp = HyperConnection(arch, modalities=modalities)

    def forward(
        self,
        streams: torch.Tensor,
        *,
        rope: torch.Tensor,
        layout: SequenceLayout,
        ulysses: UlyssesGroup,
    ) -> torch.Tensor:
        ranges = layout.modality_ranges
        streams = self.mhc_attn(
            streams,
            lambda x: self.attention(x, rope=rope, layout=layout, ulysses=ulysses),
            ranges,
        )
        return self.mhc_mlp(
            streams, lambda x: self.mlp(x, layout=layout, ulysses=ulysses), ranges
        )


class Block(nn.Module):
    def __init__(
        self, arch: Magi2Arch, *, world: int, moe_quant: str | None = None
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            Layer(arch, i, world=world, moe_quant=moe_quant)
            for i in range(arch.num_layers)
        )


class PreAdapter(nn.Module):
    """Latents and text features to token embeddings."""

    def __init__(self, arch: Magi2Arch) -> None:
        super().__init__()

        def linear(inputs: int) -> nn.Linear:
            return nn.Linear(inputs, arch.embed_size, dtype=_FP32)

        self.video_embedder = linear(arch.video_channels)
        self.audio_embedder = linear(arch.audio_channels)
        self.text_embedder = linear(arch.text_dim)


class PostAdapter(nn.Module):
    """Token embeddings to video and audio velocities."""

    def __init__(self, arch: Magi2Arch) -> None:
        super().__init__()

        def linear(outputs: int) -> nn.Linear:
            return nn.Linear(arch.embed_size, outputs, bias=False, dtype=_FP32)

        self.final_linear_video = linear(arch.video_channels)
        self.final_linear_audio = linear(arch.audio_channels)


class Magi2DiT(nn.Module):
    """Predicts video and audio velocities for one denoise step."""

    def __init__(
        self,
        arch: Magi2Arch | None = None,
        ulysses: UlyssesGroup | None = None,
        moe_quant: str | None = None,
    ) -> None:
        super().__init__()
        resolve_attention_backend(lse=True)
        self.arch = arch or Magi2Arch()
        self.ulysses = ulysses or UlyssesGroup()
        self.arch.validate_world_size(self.ulysses.world_size)
        self.pre_adapter = PreAdapter(self.arch)
        self.block = Block(
            self.arch, world=self.ulysses.world_size, moe_quant=moe_quant
        )
        self.post_adapter = PostAdapter(self.arch)

    def layout(
        self, grid: tuple[int, int, int], *, audio: int, text: int
    ) -> SequenceLayout:
        return SequenceLayout(
            grid=grid,
            audio=audio,
            text=text,
            world=self.ulysses.world_size,
            rank=self.ulysses.rank,
        )

    def rope_cache(
        self, layout: SequenceLayout, *, fps: float, device: torch.device | str
    ) -> torch.Tensor:
        """This rank's RoPE rows. Constant over the denoise loop."""
        positions = rope_positions(layout, fps=fps, device=device)
        local = positions[layout.row_start : layout.row_start + layout.local]
        return rope_cos_sin(
            local, bands=self.arch.rope_bands, theta=self.arch.rope_theta
        )

    def _embed(
        self,
        sources: tuple[torch.Tensor, ...],
        times: tuple[float, ...],
        layout: SequenceLayout,
    ) -> torch.Tensor:
        a, pre = self.arch, self.pre_adapter
        embedders = (pre.video_embedder, pre.audio_embedder, pre.text_embedder)
        out = torch.zeros(
            layout.local, a.embed_size, dtype=_BF16, device=sources[0].device
        )
        offset = 0
        for source, t, embed in zip(sources, times, embedders):
            count = source.shape[0]
            start, stop = layout.clip(offset, offset + count)
            if stop > start:
                first = start + layout.row_start - offset
                out[start:stop] = embed(source[first : first + stop - start].to(_FP32))
                # The time features replace the first channels.
                out[start:stop, : a.time_dim] = time_features(
                    t, dim=a.time_dim, device=out.device
                ).to(_BF16)
            offset += count
        return out

    @torch.no_grad()
    def forward(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        text: torch.Tensor,
        *,
        video_t: float,
        audio_t: float,
        layout: SequenceLayout,
        rope: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Global latent rows in, global FP32 velocity rows out, on every rank."""
        a = self.arch
        if (len(video), len(audio), len(text)) != (
            layout.video,
            layout.audio,
            layout.text,
        ):
            raise ValueError("input rows do not match the layout")
        streams = self._embed((video, audio, text), (video_t, audio_t, 0.0), layout)
        streams = streams.view(layout.local, a.num_streams, a.hidden_size)
        for layer in self.block.layers:
            streams = layer(streams, rope=rope, layout=layout, ulysses=self.ulysses)

        (v0, v1), (a0, a1), _ = layout.modality_ranges
        flat = streams.flatten(1)
        channels = a.video_channels
        out = flat.new_zeros(layout.local, channels + a.audio_channels, dtype=_FP32)
        post = self.post_adapter

        def norm(x: torch.Tensor) -> torch.Tensor:
            return F.rms_norm(x.to(_FP32), (a.embed_size,), eps=a.norm_eps)

        if v1 > v0:
            out[v0:v1, :channels] = post.final_linear_video(norm(flat[v0:v1]))
        if a1 > a0:
            out[a0:a1, channels:] = post.final_linear_audio(norm(flat[a0:a1]))
        out = self.ulysses.gather_rows(out)
        return (
            out[: layout.video, :channels],
            out[layout.video : layout.video + layout.audio, channels:],
        )
