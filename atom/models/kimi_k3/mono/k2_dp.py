# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2-DP: Kimi-K3's latent-MoE projections on a TP 1 rank as fused gfx1250
launches (``kernels.stages.k2_dp_gfx1250``), inside the production MoE layer.

K3's decode instance D runs DP attention and EP MoE (MegaMoE): every rank holds
the whole router and both latent projections and multiplies its own rows. The
production path does that with three BF16 GEMMs; here the router and the latent
down-projection are one launch over one read of the MLP-side AttnRes output,
and the latent up-projection another. Everything else in the layer -- top-k,
MegaMoE's dispatch / experts / combine, the routed norm, the shared experts on
their side stream -- stays the production path's, and so do the tensors handed
between them.

Which launch serves a step depends on its width (``WIDTH_POLICY``): the
launches walk a step's rows in groups of 64, 80, 96 or 112, so they win where one or two
groups hold the step and production's kernels are weak, and lose where
production has a kernel tuned for the width (aiter's K3 tables are tuned at M
64, 128 and 256: a 136-row step runs the 256-row kernel).

The KDA layers' gate (K1-DP's first step): a ReplaySSM verify runs ``f_b_proj``
inside the fused conv + ReplaySSM kernel (aiter's ``kda_replayssm_conv``, which
takes a bf16 ``f_b_proj`` weight), so f_a's quant and the f_b_proj GEMM drop
out of the step. The FP8 weight the online quant left is dequantized once:
every FP8 value times its power-of-two E8M0 scale is a bf16 value, exactly.

Opt-in (``ATOM_KIMI_MONO_DP=1``; ``ATOM_KIMI_MONO_DP_PARTS`` picks ``k2`` and
``gate``, both by default). ``install_k2_dp`` binds every layer's weights once,
after the model loads; a layer it cannot bind, a deployment it does not serve,
or a step width the policy leaves to production keeps the production path.
Everything here is rank-local (no collective), so a rank's choice commits no
peer.
"""

from __future__ import annotations

import logging

import torch

from atom.utils import envs

logger = logging.getLogger("atom")

HIDDEN = 7168
LATENT = 3584
EXPERTS = 896
# The kernels' (``kernels.stages.k2_dp_gfx1250``, which needs FlyDSL): the
# widest step their buffers take and the group rows they build for.
MAX_ROWS = 512
GROUP_ROWS_CHOICES = (32, 48, 64, 80, 96, 112, 128)

# The K2-DP build (its group rows) that serves each step width, else None for
# production: (widest step, the front's, the up's). Steps past the last entry
# keep production. Measured on gfx1250 (256 CUs, rocm/fw-bringup
# gfx1250-atom-k3-20261126) with tools/kimi_k3_k2_dp_bench.py, 8 layers cycled,
# against production's tgemm.mm on aiter's K3 tables (speed-ups over it):
# 81-112 rows (c192 at k=4: ~16-22 requests x 5 verify rows) were measured on the
# 12-03 image (gfx1250-atom-k3-20261203), same tool: a 96-row group (two weight
# slabs ahead) and a 112-row group read the weights once where the 64-row build
# read them twice (front 17.2-17.7 us, up past production's 10.2-10.3 us). The
# 112- and 128-row groups stream half-width slabs, four ahead (12-09).
WIDTH_POLICY = (
    # c64 (7-35 rows a rank, one GPU): front 8.0-8.3 us at 7-28 rows (64-row
    # groups 9.1-9.3, production 10.8-12.9); up: production's small-M kernels
    # tie (6.0-6.1 vs 5.7-6.5)
    (32, 32, None),
    (48, 48, 48),  # 35 rows: front 9.0 us (production 16.1), up 6.5 (8.2)
    (64, 64, 64),  # front 1.59-1.92x, up 1.19-1.42x
    (80, 80, 80),  # front 1.70-1.74x, up 1.30-1.32x
    (96, 96, 96),  # front 1.60-1.61x (12.2 us at 96), up 1.22-1.28x (8.4 us)
    (112, 112, 112),  # front 1.36-1.38x (13.9 us at 112), up 1.09-1.10x (9.4 us)
    (128, 128, None),  # front 1.26-1.29x (15.3 us at 128); up 10.2 us ~ production
    (160, 80, 80),  # front 1.29-1.35x, up 1.08-1.10x
)


def width_plan(rows: int, forced: int | None = None) -> tuple[int | None, int | None]:
    """``(front, up)``: the group rows of the K2-DP build serving a ``rows``-row
    step's front and up launches, None where production serves it. ``forced``
    (``ATOM_KIMI_MONO_DP_GROUP_ROWS``) serves every width up to the buffers'
    with that one build, for A/B runs."""
    if rows <= 0:
        return None, None
    if forced is not None:
        return (forced, forced) if rows <= MAX_ROWS else (None, None)
    for widest, front, up in WIDTH_POLICY:
        if rows <= widest:
            return front, up
    return None, None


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
    launches. The MoE block asks ``serves`` / ``serves_up_rows`` / ``serves_up``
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

    def serves_up_rows(self, rows: int) -> bool:
        """Whether a ``rows``-row step's up-projection is K2-DP's."""
        return self.kernels.serves_step(rows) and self.kernels.up_for(rows) is not None

    def _reads(self, x, width: int) -> bool:
        """Whether a launch reads ``x`` as it is: contiguous bf16 rows of
        ``width`` on this rank's device."""
        return (
            isinstance(x, torch.Tensor)
            and x.dim() == 2
            and x.shape[1] == width
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.device == self.device
        )

    def serves(self, x) -> bool:
        """Whether the front launch takes this MLP-side AttnRes output."""
        return (
            self._reads(x, HIDDEN)
            and self.kernels.serves_step(x.shape[0])
            and self.kernels.front_for(x.shape[0]) is not None
        )

    def serves_up(self, normed) -> bool:
        """Whether the up launch takes this routed-norm output (a quant-folding
        norm hands back a tuple, which it does not)."""
        return self._reads(normed, LATENT) and self.serves_up_rows(normed.shape[0])

    def front(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(gate(x), routed_expert_down_proj(x))``, bf16 ``[rows, 896]`` and
        ``[rows, 3584]``, in one launch."""
        rows = x.shape[0]
        logits = x.new_empty(rows, EXPERTS)
        latent = x.new_empty(rows, LATENT)
        self.kernels.front_for(rows).launcher(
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
        self.kernels.up_for(rows).launcher(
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


def _step_context():
    """The running forward's context (None outside a forward)."""
    from atom.utils.forward_context import get_forward_context

    return get_forward_context().context


class K2DpKernels:
    """The launches every layer shares, compiled once at install: a front and
    an up build for each group size ``width_plan`` uses (the step's rows are
    an argument). ``group_rows`` (else ``ATOM_KIMI_MONO_DP_GROUP_ROWS``, 0 for
    the width policy) forces one build for every width."""

    def __init__(
        self,
        group_rows: int | None = None,
        capture_rows: frozenset[int] | None = None,
    ) -> None:
        from atom.models.kimi_k3.mono.kernels.stages import k2_dp_gfx1250 as k2dp

        # The steps K2-DP serves: None every width (the benches); else the
        # decode graphs' widths alone, at their eager warm-up and in the graph.
        # An eager call of a FlyDSL launcher traces the kernel again on the
        # host (~29 ms a call), so an eager prefill or mixed step on K2-DP
        # spent seconds on the host (c64, DP16: median TTFT 4.7 s).
        self.capture_rows = capture_rows
        from atom.mono.runtime.compile import compile_kernels, launcher_resources

        if group_rows is None:
            group_rows = envs.ATOM_KIMI_MONO_DP_GROUP_ROWS or None
        if group_rows is not None and group_rows not in GROUP_ROWS_CHOICES:
            raise K2DpUnsupported(
                f"group rows {group_rows}: not one of {GROUP_ROWS_CHOICES}"
            )
        self.forced = group_rows
        sizes = (
            {group_rows}
            if group_rows is not None
            else {size for _, *plan in WIDTH_POLICY for size in plan if size}
        )
        self.builds = {
            size: (k2dp.build_dp_front(size), k2dp.build_dp_up(size))
            for size in sorted(sizes)
        }
        kernels = [kernel for build in self.builds.values() for kernel in build]
        compile_kernels([(kernel.launcher, kernel.abi) for kernel in kernels])
        for kernel in kernels:
            for resource in launcher_resources(kernel.launcher):
                if resource["scratch"] or resource["vgpr_spill"]:
                    raise K2DpUnsupported(f"{kernel.name} spills: {resource}")

    def serves_step(self, rows: int) -> bool:
        """Whether a ``rows``-row step is one K2-DP takes: any, or with
        ``capture_rows`` a DP-uniform step at a captured width."""
        if self.capture_rows is None:
            return True
        if rows not in self.capture_rows:
            return False
        context = _step_context()
        return (
            context is not None
            and bool(getattr(context, "running_tokens_are_unified", False))
            and int(context.running_tokens) == rows
        )

    def front_for(self, rows: int):
        """The front build serving a ``rows``-row step, or None."""
        size = width_plan(rows, self.forced)[0]
        return None if size is None else self.builds[size][0]

    def up_for(self, rows: int):
        """The up build serving a ``rows``-row step, or None."""
        size = width_plan(rows, self.forced)[1]
        return None if size is None else self.builds[size][1]

    def describe(self) -> str:
        if self.forced is not None:
            return f"{self.forced}-row groups at every step of <= {MAX_ROWS} rows"
        return "per width: " + ", ".join(
            f"<= {widest} rows front {front or 'prod'} up {up or 'prod'}"
            for widest, front, up in WIDTH_POLICY
        )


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
    spec = getattr(atom_config, "speculative_config", None)
    verify_rows = 1 + (int(spec.num_speculative_tokens or 0) if spec else 0)
    compilation = getattr(atom_config, "compilation_config", None)
    sizes = getattr(compilation, "cudagraph_capture_sizes", None) or []
    capture_rows = frozenset(int(bs) * verify_rows for bs in sizes)
    try:
        kernels = K2DpKernels(capture_rows=capture_rows)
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
        "Kimi-K3 K2-DP armed on %d of %d MoE layers (%s)",
        bound,
        len(layers),
        kernels.describe(),
    )
    return bound
