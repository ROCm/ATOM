# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Target-specific hidden-state materialization adapters for DFlash2."""

import torch
from aiter.dist.communication_op import tensor_model_parallel_all_reduce
from torch import nn


def qwen38_target_post_layer_hidden(output, block: nn.Module) -> torch.Tensor:
    """Materialize HF ``hidden_states[layer_id + 1]`` for Qwen3.5 layers."""
    if (
        hasattr(block, "mlp_hyper_connection")
        or getattr(block, "ple", None) is not None
    ):
        raise TypeError(
            "DFlash2 does not guess Qwen3.8 Flash-Next PLE/hyper-connection "
            "state; its exact target is the production Qwen3.5 ABI"
        )
    if not isinstance(output, tuple) or len(output) != 2:
        raise TypeError(
            f"Qwen3.5 target layer must return (mlp_output, residual), got {type(output)}"
        )
    mlp_output, residual = output
    if getattr(block, "fuse_allreduce_norm", False):
        mlp_output = tensor_model_parallel_all_reduce(mlp_output)
    return residual + mlp_output


def minimax_m31_target_post_layer_hidden(output, block: nn.Module) -> torch.Tensor:
    """Materialize MiniMax's exact post-layer residual stream.

    ``MiniMaxM3DecoderLayer.aux_hidden_state`` owns the TP semantics: it
    all-reduces the layer's TP-partial output and adds the carried residual.
    Keeping this adapter as a delegation prevents DFlash from duplicating or
    drifting from the target layer ABI.
    """
    extract = getattr(block, "aux_hidden_state", None)
    if not callable(extract):
        raise TypeError(
            "MiniMax-M3.1 DFlash2 target layers must expose "
            "MiniMaxM3DecoderLayer.aux_hidden_state"
        )
    hidden = extract(output)
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 2:
        raise TypeError(
            "MiniMax-M3.1 DFlash2 target tap must be a rank-2 tensor, got "
            f"{type(hidden).__name__} with shape "
            f"{getattr(hidden, 'shape', None)}"
        )
    return hidden


def glm53_target_post_layer_hidden(output, block: nn.Module) -> torch.Tensor:
    """Delegate GLM-5.3's DeepSeek-style residual materialization to its layer."""
    extract = getattr(block, "aux_hidden_state", None)
    if not callable(extract):
        raise TypeError(
            "GLM-5.3 DFlash2 target layers must expose "
            "DeepseekV2DecoderLayer.aux_hidden_state"
        )
    hidden = extract(output)
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 2:
        raise TypeError(
            "GLM-5.3 DFlash2 target tap must be a rank-2 tensor, got "
            f"{type(hidden).__name__} with shape "
            f"{getattr(hidden, 'shape', None)}"
        )
    return hidden


def kimi_k31_target_attn_res_hidden(output, block: nn.Module) -> torch.Tensor:
    raise TypeError(
        "the Kimi-K3.1 DFlash2 tap reads the next target layer's attn-residual "
        "mixture; bind it to the target stack with kimi_k31_attn_res_extract"
    )


def kimi_k31_attn_res_extract(target_layers, layer_ids):
    """The extract for taps on a Kimi-K3 target's attn-residual stream.

    The target carries a bank of block snapshots plus a running prefix; the
    stream a layer hands on is the mixture the NEXT layer's attn-residual
    forms over them (`KimiDecoderLayer.aggregate_hidden_state`), which is
    what SGLang captures for a target with an attn-residual bank.
    """
    successors: dict[int, nn.Module] = {}
    for layer_id in layer_ids:
        if not 0 <= layer_id < len(target_layers) - 1:
            raise ValueError(
                f"Kimi DFlash2 tap on target layer {layer_id} needs a successor "
                f"in a {len(target_layers)}-layer stack"
            )
        layer = target_layers[layer_id]
        if not hasattr(layer, "check_aggregate_source"):
            raise TypeError(
                "Kimi DFlash2 needs a Kimi-K3 target; target layer "
                f"{layer_id} is {type(layer).__name__}"
            )
        layer.check_aggregate_source(target_layers[layer_id + 1])
        successors[layer_id] = target_layers[layer_id + 1]

    def extract(output, block: nn.Module) -> torch.Tensor:
        return block.aggregate_hidden_state(output, successors[block.layer_idx])

    return extract


def glm53_flash_target_post_layer_hidden(output, block: nn.Module) -> torch.Tensor:
    """Contract GLM-5.3-Flash's completed mHC residual to one H4096 stream.

    Decoder boundaries carry ``[tokens, hc_mult, hidden]``. The public DFlash2
    checkpoint was trained on the HyperHead representation: the unweighted
    stream mean, before the target's final RMSNorm. Attention kind is
    irrelevant because both KDA and MLA layers return this same completed
    post-FFN boundary.
    """
    hc_mult = int(getattr(block, "hc_mult", 0) or 0)
    if hc_mult == 0:
        hc = getattr(block, "hc", None)
        hc_mult = int(getattr(hc, "hc_mult", 0) or 0)
    if (
        not isinstance(output, torch.Tensor)
        or output.ndim != 3
        or hc_mult != 4
        or output.shape[-2] != hc_mult
        or output.shape[-1] != 4096
    ):
        raise TypeError(
            "GLM-5.3-Flash DFlash2 target layer must return the completed "
            f"mHC residual [T,4,H], got {type(output).__name__} with shape "
            f"{getattr(output, 'shape', None)} and hc_mult={hc_mult}"
        )
    if output.dtype is not torch.bfloat16:
        raise TypeError(
            "GLM-5.3-Flash DFlash2 target mHC residual must be bfloat16, "
            f"got {output.dtype}"
        )
    parameter = next(block.parameters(), None)
    if parameter is not None and output.device != parameter.device:
        raise TypeError(
            "GLM-5.3-Flash DFlash2 target mHC residual device must match "
            f"the decoder layer: got {output.device}, expected {parameter.device}"
        )
    hidden = output.mean(dim=-2)
    if hidden.dtype is not output.dtype or hidden.device != output.device:
        raise RuntimeError(
            "GLM-5.3-Flash DFlash2 mHC contraction changed dtype or device"
        )
    return hidden
