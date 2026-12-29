# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import einops
import torch
from megatron.core.transformer.transformer_config import TransformerConfig
from torch import nn
from torch.nn import Linear

from atomrl.lumen.kernels.dsv4.quant.precision_aligned_ops import linear_bf16_fp32
from atomrl.lumen.ops.dsv4.cp_utils import all_gather_cp, get_freqs_cis_for_cp
from atomrl.lumen.ops.dsv4.fp8_fake_quant import (
    INDEXER_KEY_AMAX_FLOOR,
    fake_quant_kv_latent,
    fake_quant_per_vector,
)
from atomrl.lumen.ops.dsv4.rope import apply_rotary_emb, wrapped_precompute_freqs_cis
from atomrl.lumen.ops.dsv4.utils import rotate_activation


class RMSNorm(nn.Module):
    """
    Kept in pure PyTorch with FP32 weights to match SGLang's compressor norm.

    Args:
        dim: Dimension of the input tensor.
        eps: Epsilon for numerical stability. Defaults to ``1e-6``.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor):
        dtype = x.dtype
        x = x.float()
        var = x.square().mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (self.weight * x).to(dtype)


def _overlap_transform(
    tensor: torch.Tensor, *, compress_ratio: int, head_dim: int, value=0
) -> torch.Tensor:
    """Overlap-transform for compress_ratio=4: for each token group of size ``ratio``,
    split into (first_half, second_half) halves along ``head_dim`` and re-arrange
    them across a doubled ratio axis (`2 * ratio`), shifting the first half by one
    group so that adjacent groups overlap by ``ratio`` positions.
    """
    b, s, _, _ = tensor.size()
    new_tensor = tensor.new_full((b, s, 2 * compress_ratio, head_dim), value)
    new_tensor[:, :, compress_ratio:] = tensor[:, :, :, head_dim:]
    new_tensor[:, 1:, :compress_ratio] = tensor[:, :-1, :, :head_dim]
    return new_tensor


class DeepSeekV4Compressor(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        head_dim: int,
        compress_ratio: int,
        rotate: bool,
        cp_group: torch.distributed.ProcessGroup | None = None,
    ):
        super().__init__()

        dim = config.hidden_size
        rope_head_dim = config.qk_pos_emb_head_dim
        norm_eps = config.layernorm_epsilon

        assert head_dim in {128, 512}
        assert rope_head_dim == 64
        assert compress_ratio in {4, 128}
        assert norm_eps == 1e-6

        self.config = config
        self.dim = dim
        self.head_dim = head_dim
        self.rope_head_dim = rope_head_dim
        self.compress_ratio = compress_ratio
        self.overlap = compress_ratio == 4
        self.rotate = rotate
        coff = 1 + self.overlap
        self.use_fp8_qat = getattr(config, "lumen_dsv4_linear_fp8", False)

        self.cp_group = cp_group
        self.cp_size = cp_group.size() if cp_group is not None else 1
        self.cp_rank = cp_group.rank() if cp_group is not None else 0

        self.ape = nn.Parameter(
            torch.zeros(compress_ratio, coff * self.head_dim, dtype=torch.float32)
        )
        self.wkv = Linear(
            self.dim, coff * self.head_dim, bias=False, dtype=torch.bfloat16
        )
        self.wgate = Linear(
            self.dim, coff * self.head_dim, bias=False, dtype=torch.bfloat16
        )
        self.norm = RMSNorm(self.head_dim, norm_eps)

        self.ape._keep_fp32 = True

        base = config.dsv4_compress_rope_theta
        assert rope_head_dim == 64
        assert base == 160000

    def overlap_transform_raw(self, tensor: torch.Tensor, value=0):
        """Raw overlap transform without CP handling."""
        return _overlap_transform(
            tensor,
            compress_ratio=self.compress_ratio,
            head_dim=self.head_dim,
            value=value,
        )

    def overlap_transform_with_cp(self, tensor: torch.Tensor, value=0) -> torch.Tensor:
        """
        Overlap transform with CP support.

        Args:
            tensor: [bsz, G_local, ratio, coff*d]
            value: Fill value for overlap transform (0 for kv, -inf for score)

        Returns:
            [bsz, G_local, ratio, coff*d]
        """
        if self.cp_size == 1:
            return self.overlap_transform_raw(tensor, value)

        tensor = all_gather_cp(tensor, dim=1, cp_group=self.cp_group)

        tensor = self.overlap_transform_raw(tensor, value)

        G_local = tensor.shape[1] // self.cp_size
        start = self.cp_rank * G_local
        return tensor[:, start : start + G_local, :, :]

    def forward_raw(self, x: torch.Tensor) -> torch.Tensor:
        ape = self.ape if self.ape.dtype == torch.float32 else self.ape.float()
        assert self.wkv.weight.dtype == torch.bfloat16
        assert self.wgate.weight.dtype == torch.bfloat16

        _, seqlen_local, _ = x.size()
        ratio, overlap, _ = self.compress_ratio, self.overlap, self.head_dim
        dtype = x.dtype

        assert (seqlen_local >= ratio) and (
            seqlen_local % ratio == 0
        ), f"{seqlen_local=} {ratio=}"
        if self.cp_size > 1:
            assert seqlen_local % (ratio * 2) == 0

        kv = linear_bf16_fp32(x, self.wkv.weight)
        score = linear_bf16_fp32(x, self.wgate.weight)

        kv = kv.unflatten(1, (-1, ratio))
        score = score.unflatten(1, (-1, ratio)) + ape

        if overlap:
            kv = self.overlap_transform_with_cp(kv, 0)
            score = self.overlap_transform_with_cp(score, float("-inf"))

        freqs_cis = self._freqs_cis(seqlen_local * self.cp_size, x.device)
        freqs_cis = get_freqs_cis_for_cp(
            freqs_cis, seqlen_local, self.cp_size, self.cp_group, stride=ratio
        )
        return self._pool(kv, score, freqs_cis, dtype)

    def forward_packed(self, x: torch.Tensor, layout) -> torch.Tensor:
        """``x [1, s, dim]`` holding the samples of ``layout``; returns their rows ``[1, R, d]``."""
        rows = layout.rows(self.compress_ratio)
        if rows.num_rows == 0:
            return x.new_zeros((1, 0, self.head_dim))
        ape = self.ape if self.ape.dtype == torch.float32 else self.ape.float()
        x = x[:, rows.keep]
        kv = linear_bf16_fp32(x, self.wkv.weight).unflatten(
            1, (-1, self.compress_ratio)
        )
        score = (
            linear_bf16_fp32(x, self.wgate.weight).unflatten(
                1, (-1, self.compress_ratio)
            )
            + ape
        )
        if self.overlap:
            kv = self.overlap_transform_raw(kv, 0)
            score = self.overlap_transform_raw(score, float("-inf"))
            # A sample's first block has no previous block of its own.
            kv[:, rows.first, : self.compress_ratio] = 0
            score[:, rows.first, : self.compress_ratio] = float("-inf")
        freqs_cis = self._freqs_cis(layout.seqlen, x.device)[rows.positions]
        return self._pool(kv, score, freqs_cis, x.dtype)

    def _freqs_cis(self, seqlen: int, device):
        return wrapped_precompute_freqs_cis(
            self.config,
            self.rope_head_dim,
            self.config.dsv4_compress_rope_theta,
            False,
            seqlen,
            device,
        )

    def _pool(self, kv, score, freqs_cis, dtype):
        score_softmax = score.softmax(dim=2)
        kv = (kv * score_softmax).sum(dim=2)

        kv = self.norm(kv.to(dtype))

        apply_rotary_emb(kv[..., -self.rope_head_dim :], freqs_cis)

        if self.rotate:
            # Indexer keys: rounded per vector before the rotation.
            if self.use_fp8_qat:
                kv = fake_quant_per_vector(
                    kv, amax_floor=INDEXER_KEY_AMAX_FLOOR, flush_negative=True
                )
            kv = rotate_activation(kv)
        elif self.use_fp8_qat:
            # Only the NoPE channels are rounded, so this commutes with the RoPE above.
            kv = fake_quant_kv_latent(
                kv, self.rope_head_dim, amax_floor=None, flush_negative=True
            )

        return kv

    def forward(self, x: torch.Tensor, layout=None) -> torch.Tensor:
        """
        Args:
            x: [seqlen, batch, dim] SBHD layout (Megatron standard)
            layout: ``DSV4PackedLayout`` of packed samples (batch 1), compressed one by one
        Returns:
            k: [seqlen // compress_ratio, batch, head_dim] SBHD layout; with ``layout``,
            the rows of all samples
        """
        x_bshd = einops.rearrange(x, "s b d -> b s d")
        k_bshd = (
            self.forward_raw(x_bshd)
            if layout is None
            else self.forward_packed(x_bshd, layout)
        )
        k = einops.rearrange(k_bshd, "b sc d -> sc b d")
        return k
