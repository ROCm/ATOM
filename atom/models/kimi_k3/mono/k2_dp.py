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

The KDA layers' gate (K1-DP's first step): a ReplaySSM verify runs ``f_b_proj``
inside the fused conv + ReplaySSM kernel (aiter's ``kda_replayssm_conv``, which
takes a bf16 ``f_b_proj`` weight), so f_a's quant and the f_b_proj GEMM drop
out of the step. The FP8 weight the online quant left is dequantized once:
every FP8 value times its power-of-two E8M0 scale is a bf16 value, exactly.

Opt-in (``ATOM_KIMI_MONO_DP=1``; ``ATOM_KIMI_MONO_DP_PARTS`` picks ``k2`` and
``gate``, both by default). ``install_k2_dp`` binds every layer's weights once,
after the model loads; a layer it cannot bind, a deployment it does not serve,
or a step wider than ``MAX_ROWS`` keeps the production path. Everything here
is rank-local (no collective), so a rank's choice commits no peer.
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
    """One MoE layer's K2-DP: its weights, as the kernels read them, and the two
    launches. The MoE block asks ``serves`` / ``serves_rows`` / ``serves_up``
    per call and keeps its production modules for whatever is not served
    (``KimiSparseMoeBlock.k2_dp_front`` / ``k2_dp_norm_up``)."""

    def __init__(self, moe, layer: str, kernels) -> None:
        _need(getattr(moe, "use_latent_moe", False), f"{layer}: not a latent MoE")
        _need(moe.tp_size == 1, f"{layer}: TP {moe.tp_size}")
        self.w_router = _plain_bf16(moe.gate, f"{layer} gate", (EXPERTS, HIDDEN))
        self.w_down = _plain_bf16(
            moe.routed_expert_down_proj,
            f"{layer} routed_expert_down_proj",
            (LATENT, HIDDEN),
        )
        self.w_up = _plain_bf16(
            moe.routed_expert_up_proj,
            f"{layer} routed_expert_up_proj",
            (HIDDEN, LATENT),
        )
        _need(moe.routed_expert_norm is not None, f"{layer}: no routed expert norm")
        _need(
            not getattr(moe, "fuse_routed_norm_quant", False)
            and not getattr(moe, "fuse_routed_triton_mxfp4_quant", False),
            f"{layer}: the routed norm folds a quant (its up-projection is quantized)",
        )
        self.kernels = kernels
        self.device = self.w_router.device

    def serves_rows(self, rows: int) -> bool:
        return 0 < rows <= self.kernels.max_rows

    def _reads(self, x, width: int) -> bool:
        """Whether a launch reads ``x`` as it is: contiguous bf16 rows of
        ``width`` on this rank's device, as many as the buffers hold."""
        return (
            isinstance(x, torch.Tensor)
            and x.dim() == 2
            and x.shape[1] == width
            and self.serves_rows(x.shape[0])
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.device == self.device
        )

    def serves(self, x) -> bool:
        """Whether the front launch takes this MLP-side AttnRes output."""
        return self._reads(x, HIDDEN)

    def serves_up(self, normed) -> bool:
        """Whether the up launch takes this routed-norm output (a quant-folding
        norm hands back a tuple, which it does not)."""
        return self._reads(normed, LATENT)

    def front(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(gate(x), routed_expert_down_proj(x))``, bf16 ``[rows, 896]`` and
        ``[rows, 3584]``, in one launch."""
        rows = x.shape[0]
        logits = x.new_empty(rows, EXPERTS)
        latent = x.new_empty(rows, LATENT)
        self.kernels.front.launcher(
            x.data_ptr(),
            self.w_router.data_ptr(),
            self.w_down.data_ptr(),
            logits.data_ptr(),
            latent.data_ptr(),
            rows,
            stream=torch.cuda.current_stream(),
        )
        return logits, latent

    def up(self, normed: torch.Tensor) -> torch.Tensor:
        """``routed_expert_up_proj(normed)``, bf16 ``[rows, 7168]``, in one
        launch."""
        rows = normed.shape[0]
        out = normed.new_empty(rows, HIDDEN)
        self.kernels.up.launcher(
            normed.data_ptr(),
            self.w_up.data_ptr(),
            out.data_ptr(),
            rows,
            stream=torch.cuda.current_stream(),
        )
        return out


KDA_HEADS = 96
HEAD_DIM = 128


def _f_b_bf16(f_b_proj, name: str) -> torch.Tensor:
    """f_b_proj's weight as plain bf16 ``[KDA_HEADS * HEAD_DIM, HEAD_DIM]``: the
    module's own where it is bf16, else its online per_1x128 FP8 (E8M0 128 x 128
    block scales, AITER's 16 x 16 preshuffle) dequantized, which is exact."""
    rows, cols = KDA_HEADS * HEAD_DIM, HEAD_DIM
    weight = getattr(f_b_proj, "weight", None)
    _need(weight is not None, f"{name}: no weight")
    if weight.dtype == torch.bfloat16:
        return _plain_bf16(f_b_proj, name, (rows, cols))
    _need(weight.dtype == torch.float8_e4m3fn, f"{name} is {weight.dtype}")
    scale = getattr(f_b_proj, "weight_scale", None)
    _need(
        scale is not None
        and scale.dtype == torch.float8_e8m0fnu
        and tuple(scale.shape) == (rows // 128, cols // 128),
        f"{name}: not 128 x 128 E8M0 block scales",
    )
    _need(not getattr(f_b_proj, "is_output_padded", False), f"{name} is output padded")
    from atom.models.kimi_k3.mono.layouts import unshuffle_weight

    plain = (
        unshuffle_weight(weight.data)
        if getattr(weight, "is_shuffled", False)
        else weight.data
    )
    _need(tuple(plain.shape) == (rows, cols), f"{name} is {tuple(plain.shape)}")
    factor = scale.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
    return (plain.float() * factor).to(torch.bfloat16).contiguous()


def _gate_kernel_takes_f_b() -> bool:
    """Whether the installed aiter's fused conv + ReplaySSM kernel computes the
    gate from ``f_a`` and a bf16 ``f_b_weight`` itself."""
    import inspect

    try:
        from aiter.ops.triton.attention.kda_replayssm_conv import (
            replayssm_kda_conv_gluon,
        )
    except ImportError:
        return False
    return "f_b_weight" in inspect.signature(replayssm_kda_conv_gluon).parameters


def _bind_gate(attn, name: str) -> None:
    """The KDA layer's fused gate: its bf16 f_b_proj weight and the gate-shaped
    stub the kernel's support check reads in place of a gate."""
    _need(
        (attn.num_local_heads, attn.head_dim) == (KDA_HEADS, HEAD_DIM),
        f"{name}: {attn.num_local_heads} heads of {attn.head_dim}",
    )
    w_f_b = _f_b_bf16(attn.f_b_proj, f"{name} f_b_proj")
    attn.k1_dp_f_b = w_f_b
    attn.k1_dp_gate_stub = w_f_b.new_empty(1, 1, KDA_HEADS, HEAD_DIM)


def _kda_layers(model):
    inner = getattr(getattr(model, "language_model", model), "model", None)
    for index, layer in enumerate(getattr(inner, "layers", None) or ()):
        attn = getattr(layer, "self_attn", None)
        if attn is not None and hasattr(attn, "k1_dp_f_b"):
            yield index, attn


def install_k1_dp_gate(model) -> int:
    """The fused gate on every KDA layer it serves; the number bound."""
    if not _gate_kernel_takes_f_b():
        logger.warning(
            "Kimi-K3 K1-DP gate off: aiter's fused verify kernel takes no f_b"
        )
        return 0
    layers = list(_kda_layers(model))
    bound = 0
    for index, attn in layers:
        try:
            _bind_gate(attn, f"layer {index}")
            bound += 1
        except K2DpUnsupported as error:
            logger.warning(
                "Kimi-K3 K1-DP gate: layer %d keeps f_b_proj (%s)", index, error
            )
    logger.info(
        "Kimi-K3 K1-DP gate in the fused verify kernel on %d of %d KDA layers",
        bound,
        len(layers),
    )
    return bound


class K2DpKernels:
    """The two launches every layer shares (one build each: the step's rows are
    an argument), compiled once at install."""

    def __init__(self, group_rows: int | None = None) -> None:
        from atom.models.kimi_k3.mono.kernels.stages import k2_dp_gfx1250 as k2dp
        from atom.mono.runtime.compile import compile_kernels, launcher_resources

        self.max_rows = k2dp.MAX_ROWS
        self.front = k2dp.build_dp_front(group_rows)
        self.up = k2dp.build_dp_up(group_rows)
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
    parts = envs.ATOM_KIMI_MONO_DP_PARTS
    if "gate" in parts:
        install_k1_dp_gate(model)
    if "k2" not in parts:
        return 0
    try:
        kernels = K2DpKernels()
        layers = list(_moe_layers(model))
    except (K2DpUnsupported, ImportError) as error:
        logger.warning("Kimi-K3 K2-DP off: %s", error)
        return 0
    # The K2-DP ops find a block by its prefix, as the dual-stream op does; a
    # block registers itself only when it runs dual-stream.
    blocks = atom_config.compilation_config.static_forward_context
    bound = 0
    for index, moe in layers:
        try:
            k2_dp = K2DpLayer(moe, f"layer {index}", kernels)
            registered = blocks.setdefault(moe.prefix, moe)
            _need(
                registered is moe, f"layer {index}: {moe.prefix} names another module"
            )
            moe.k2_dp = k2_dp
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
