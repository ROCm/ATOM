# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The native DFlash2 draft's decoder layer and its grouped two-tap
convolution around attention and the MLP."""

from __future__ import annotations

import torch
from aiter.ops.triton.conv.block_local_dynamic_conv1d import (
    block_local_dynamic_conv1d as dflash2_grouped_conv,
)
from torch import nn

from atom.model_ops.layernorm import RMSNorm
from atom.model_ops.linear import ReplicatedLinear
from atom.model_ops.utils import atom_parameter
from atom.models.dflash2.attention import DFlash2Attention
from atom.models.dspark_draft import DSparkGQADecoderLayer, linear_out
from atom.models.qwen3 import Qwen3MLP


def convolve_dflash2_side(
    conv: nn.Module, hidden_states: torch.Tensor, delta: torch.Tensor, side: int
) -> torch.Tensor:
    """One side of a DFlash2 grouped convolution, ``conv.base_kernel[side]``
    plus ``delta``, in AIter's one-launch block-local op: the native module's
    and the vLLM plugin's ``_convolve``."""
    return dflash2_grouped_conv(
        hidden_states,
        delta,
        conv.base_kernel[side],
        conv.block_size,
        conv.group_size,
    )


class DFlash2GroupedConv(nn.Module):
    """Checkpoint-compatible dynamic two-tap convolution."""

    def __init__(
        self,
        hidden_size: int,
        *,
        taps: int,
        group_size: int,
        block_size: int,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if taps != 2:
            raise ValueError(f"DFlash2 convolution kernel size must be 2, got {taps}")
        if hidden_size % group_size:
            raise ValueError(
                f"conv_group_size={group_size} must divide hidden_size={hidden_size}"
            )
        self.block_size = block_size
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = atom_parameter(torch.empty(2, taps, hidden_size))
        self.kernel_projection = ReplicatedLinear(
            hidden_size,
            2 * taps * self.num_groups,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kernel_projection",
        )

    _convolve = convolve_dflash2_side

    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = linear_out(self.kernel_projection(hidden_states)).view(
            hidden_states.shape[0], 2, 2, self.num_groups
        )
        return self._convolve(hidden_states, coefficients[:, 0], 0), coefficients[:, 1]

    def finish(
        self, hidden_states: torch.Tensor, coefficients: torch.Tensor
    ) -> torch.Tensor:
        return self._convolve(hidden_states, coefficients, 1)


class DFlash2DecoderLayer(DSparkGQADecoderLayer):
    def __init__(
        self,
        config,
        layer_num: int,
        quant_config=None,
        prefix: str = "",
        block_size=None,
    ) -> None:
        nn.Module.__init__(self)
        self.self_attn = self.build_attention(
            config,
            layer_num,
            quant_config,
            prefix=f"{prefix}.self_attn",
            block_size=block_size,
        )
        self.mlp = Qwen3MLP(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        conv = config.dflash_config
        args = {
            "hidden_size": int(config.hidden_size),
            "taps": int(conv["conv_kernel_size"]),
            "group_size": int(conv["conv_group_size"]),
            "block_size": int(block_size or conv["block_size"]),
            "quant_config": quant_config,
        }
        self.attention_conv = DFlash2GroupedConv(
            **args, prefix=f"{prefix}.attention_conv"
        )
        self.mlp_conv = DFlash2GroupedConv(**args, prefix=f"{prefix}.mlp_conv")

    @classmethod
    def build_attention(
        cls, config, layer_num: int, quant_config, *, prefix: str, block_size
    ) -> nn.Module:
        """The layer's attention, the one part a DFlash2 variant replaces
        (`KimiDFlash2DecoderLayer`'s MLA)."""
        return DFlash2Attention(
            config,
            layer_num,
            quant_config,
            prefix=prefix,
            block_size=block_size,
        )

    def forward(self, positions, hidden_states, residual=None):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states = self.attention_conv.finish(hidden_states, coefficients)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.mlp_conv.finish(hidden_states, coefficients)
        return hidden_states, residual
