# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2-DP: Kimi-K3's latent-MoE projections on a TP 1 rank as fused gfx1250
launches (``kernels.stages.k2_dp_gfx1250``), inside the production MoE layer.

K3's decode instance D runs DP attention and EP MoE (MegaMoE): every rank holds
the whole router and both latent projections and multiplies its own rows. The
production path does that with three BF16 GEMMs that gfx1250 has no tuned
kernel for; here the router and the latent down-projection are one launch over
one read of the MLP-side AttnRes output, and the latent up-projection another.
Everything else in the layer -- top-k, MegaMoE's dispatch / experts / combine,
the routed norm, the shared experts on their side stream -- stays the
production path's, and so do the tensors handed between them.

Opt-in (``ATOM_KIMI_MONO_DP=1``). ``install_k2_dp`` binds every MoE layer's
weights once, after the model loads; a layer it cannot bind, a deployment it
does not serve, or a step wider than ``MAX_ROWS`` keeps the production GEMMs.
The kernels are rank-local (no collective), so a rank's choice commits no peer.
"""

from __future__ import annotations

import logging

import torch

from atom.utils import envs

logger = logging.getLogger("atom")

HIDDEN = 7168
LATENT = 3584
EXPERTS = 896


class K2DpUnsupported(Exception):
    """Why a deployment or a layer keeps the production projections."""


def _need(ok: bool, why: str) -> None:
    if not ok:
        raise K2DpUnsupported(why)


def deployment_refusal(atom_config) -> str | None:
    """Why this deployment cannot run K2-DP, or None. The kernels read a rank's
    whole router and latent projections: TP 1 (DP attention or a single rank),
    on gfx1250's 256 CUs."""
    if not envs.ATOM_KIMI_MONO_DP:
        return "switched off (ATOM_KIMI_MONO_DP=0)"
    if atom_config.tensor_parallel_size != 1:
        return f"TP {atom_config.tensor_parallel_size} (K2-DP reads unsharded weights)"
    if atom_config.pipeline_parallel_size != 1:
        return "PP > 1"
    try:
        from aiter.jit.utils.chip_info import get_gfx
    except ImportError as error:
        return f"aiter unavailable: {error}"
    gfx = get_gfx()
    if gfx != "gfx1250":
        return f"arch {gfx} (the kernels are gfx1250's)"
    if torch.cuda.is_available():
        cus = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        if cus != 256:
            return f"{cus} CUs (the launches are laid out for 256)"
    return None


def _plain_bf16(module, name: str, shape: tuple[int, int]) -> torch.Tensor:
    """A linear's weight as the kernels read it: bf16, row-major, unshuffled,
    exactly ``shape``."""
    weight = getattr(module, "weight", None)
    _need(weight is not None, f"{name}: no weight")
    _need(
        weight.dtype == torch.bfloat16,
        f"{name} is {weight.dtype}: the kernels read bf16 (keep it out of the "
        "online quant)",
    )
    _need(not getattr(weight, "is_shuffled", False), f"{name} is preshuffled")
    _need(not getattr(module, "is_output_padded", False), f"{name} is output padded")
    _need(tuple(weight.shape) == shape, f"{name} is {tuple(weight.shape)}, not {shape}")
    _need(weight.is_contiguous(), f"{name} is not contiguous")
    return weight.data


class K2DpLayer:
    """One MoE layer's K2-DP: its weights, as the kernels read them, and the
    two launches. ``serves(x)`` says whether a step of ``x``'s rows takes them."""

    def __init__(self, moe, layer: str, kernels) -> None:
        _need(getattr(moe, "use_latent_moe", False), f"{layer}: not a latent MoE")
        _need(moe.tp_size == 1, f"{layer}: TP {moe.tp_size}")
        self.router = _plain_bf16(moe.gate, f"{layer} gate", (EXPERTS, HIDDEN))
        self.down = _plain_bf16(
            moe.routed_expert_down_proj,
            f"{layer} routed_expert_down_proj",
            (LATENT, HIDDEN),
        )
        self.up = _plain_bf16(
            moe.routed_expert_up_proj,
            f"{layer} routed_expert_up_proj",
            (HIDDEN, LATENT),
        )
        norm = moe.routed_expert_norm
        _need(norm is not None, f"{layer}: no routed expert norm")
        _need(
            not getattr(moe, "fuse_routed_norm_quant", False)
            and not getattr(moe, "fuse_routed_triton_mxfp4_quant", False),
            f"{layer}: the routed norm folds a quant (its up-projection is quantized)",
        )
        self.norm = norm
        self.kernels = kernels
        self.device = self.router.device

    def serves(self, x: torch.Tensor) -> bool:
        rows = x.shape[0]
        return (
            0 < rows <= self.kernels.max_rows
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.device == self.device
        )

    def front(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(gate(x), routed_expert_down_proj(x))``, bf16 ``[rows, 896]`` and
        ``[rows, 3584]``, in one launch."""
        rows = x.shape[0]
        logits = x.new_empty(rows, EXPERTS)
        latent = x.new_empty(rows, LATENT)
        self.kernels.front.launcher(
            x.data_ptr(),
            self.router.data_ptr(),
            self.down.data_ptr(),
            logits.data_ptr(),
            latent.data_ptr(),
            rows,
            stream=torch.cuda.current_stream(),
        )
        return logits, latent

    def norm_and_up(self, routed: torch.Tensor) -> torch.Tensor:
        """``routed_expert_up_proj(routed_expert_norm(routed))``: the
        production norm, then the up-projection's launch."""
        normed = self.norm(routed)
        if isinstance(normed, tuple) or not self.serves(normed):
            raise RuntimeError(
                f"K2-DP: the routed norm handed back {type(normed).__name__}, "
                "not the contiguous bf16 rows the up-projection reads"
            )
        rows = normed.shape[0]
        out = normed.new_empty(rows, HIDDEN)
        self.kernels.up.launcher(
            normed.data_ptr(),
            self.up.data_ptr(),
            out.data_ptr(),
            rows,
            stream=torch.cuda.current_stream(),
        )
        return out


class K2DpKernels:
    """The two launches every layer shares (one build each: the step's rows are
    an argument), compiled once at install."""

    def __init__(self) -> None:
        from atom.models.kimi_k3.mono.kernels.stages import k2_dp_gfx1250 as k2dp
        from atom.mono.runtime.compile import compile_kernels, launcher_resources

        self.max_rows = k2dp.MAX_ROWS
        self.front = k2dp.build_dp_front()
        self.up = k2dp.build_dp_up()
        compile_kernels(
            [(self.front.launcher, self.front.abi), (self.up.launcher, self.up.abi)]
        )
        for kernel in (self.front, self.up):
            for resource in launcher_resources(kernel.launcher):
                if resource["scratch"] or resource["vgpr_spill"]:
                    raise K2DpUnsupported(f"{kernel.name} spills: {resource}")


def _moe_layers(model):
    inner = getattr(getattr(model, "language_model", model), "model", None)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise K2DpUnsupported("model has no layer stack")
    for index, layer in enumerate(layers):
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is not None and hasattr(moe, "k2_dp"):
            yield index, moe


def install_k2_dp(model, atom_config) -> int:
    """Bind K2-DP on every MoE layer of ``model`` it serves; the number bound.
    Refusals are logged once and leave the production path."""
    why = deployment_refusal(atom_config)
    if why is not None:
        if envs.ATOM_KIMI_MONO_DP:
            logger.info("Kimi-K3 K2-DP off: %s", why)
        return 0
    try:
        kernels = K2DpKernels()
        layers = list(_moe_layers(model))
    except (K2DpUnsupported, ImportError) as error:
        logger.warning("Kimi-K3 K2-DP off: %s", error)
        return 0
    bound = 0
    for index, moe in layers:
        try:
            moe.k2_dp = K2DpLayer(moe, f"layer {index}", kernels)
            bound += 1
        except K2DpUnsupported as error:
            logger.warning(
                "Kimi-K3 K2-DP: layer %d keeps the production path (%s)", index, error
            )
    logger.info(
        "Kimi-K3 K2-DP armed on %d of %d MoE layers (rows <= %d a step)",
        bound,
        len(layers),
        kernels.max_rows,
    )
    return bound
