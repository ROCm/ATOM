# SPDX-License-Identifier: MIT
"""The delayed mHC seam, including the sublayer's input RMSNorm.

V4's single `aiter.mhc_pre` cannot serve this model: the collapse applies the
pre-mix carried from the PREVIOUS sublayer while the one computed here is
carried to the next. HIP Mega-MHC and the Triton implementation cover that seam --
the owed post, the gate projection, Sinkhorn, the collapse with the carried
pre-mix and the sublayer's input RMSNorm. HIP uses one compute kernel on gfx950
and gfx1250. On gfx942, seams with a post pass the FP32 weight to mega_mhc,
which runs AITER's ASM seam and RMSNorm wherever
mhc_fused_post_pre_delayed_asm_supported holds (H=5120); seams without a post
stay on Triton. ATOM_DSV41_MHC_BACKEND=triton forces Triton everywhere.
Where the ASM seam runs, up to ATOM_SEAM_MAX_ROWS rows, ATOM's gfx942 seam
(`mhc_seam_gfx942.seam_gates_norm`) runs its three launches as two, bit for
bit: the ASM seam kernel, then one ATOM launch for the gates and the
RMSNorm; ATOM_DSV41_MHC_ATOM_SEAM=0 keeps mega_mhc (`use_atom_seam`).

The norm is the sublayer's own. Attention can request HIP's fused MXFP8
output alongside BF16 for its other readers, and FFN for its shared expert.
On gfx942's ASM seam an attention input with no BF16 reader can instead leave
as per-token FP8 for a per-channel FP8 `wqkv_a` (`token_quant`): aiter's
rmsnorm_quant in place of the RMSNorm and the GEMM's own quantize launch.
Its consumers (wqkv_a's group32 GEMM, the bounded-replay row gather) read
row-major (T, H/32) E8M0 scales. gfx950 writes those; gfx1250 writes its
m32k4 GEMM A-scale layout unless asked for `scale_row_major`, which ATOM
always requests there (a plain `mega_mhc` parameter on aiter main).
"""

from functools import cache

import torch
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.mega_mhc import mega_mhc, mega_mhc_shuffle_fn
from aiter.ops.mhc import mhc_fused_post_pre_delayed_asm_supported
from aiter.ops.triton.fusions.mhc_fused_post_pre_delayed_rmsnorm import (
    mhc_fused_post_pre_delayed_rmsnorm,
)

from atom.model_ops.deepseek_v41.mhc_seam_gfx942 import seam_gates_norm
from atom.utils import envs

# Archs with HIP Mega-MHC kernels.
_HIP_ARCHS = ("gfx950", "gfx1250")
# Rows up to which gfx942 seams run `seam_gates_norm` (measured faster from 1
# to 384 rows, the verify widths up to c64; prefill chunks keep mega_mhc).
ATOM_SEAM_MAX_ROWS = 384


@cache
def _row_major_scale_options():
    """The mega_mhc options that give fused MXFP8 row-major (T, H/32) scales,
    or None on other archs: gfx950 always writes them, gfx1250 through
    `scale_row_major` (m32k4 otherwise)."""
    arch = get_gfx_runtime()
    if arch == "gfx950":
        return {}
    if arch == "gfx1250":
        # scale_row_major is a plain mega_mhc parameter on aiter main.
        return {"scale_row_major": True}
    return None


@cache
def use_asm_seam(hc_mult: int, hidden: int) -> bool:
    """Whether a seam with a post passes the FP32 weight to mega_mhc for AITER's
    gfx942 ASM seam: wherever AITER supports it, unless
    ATOM_DSV41_MHC_BACKEND=triton."""
    return envs.ATOM_DSV41_MHC_BACKEND != "triton" and (
        mhc_fused_post_pre_delayed_asm_supported(hidden, hc_mult)
    )


@cache
def use_atom_seam(hc_mult: int, hidden: int) -> bool:
    """Whether gfx942's ASM seam (`use_asm_seam`) runs as ATOM's two-launch
    seam (`seam_gates_norm`, bit for bit mega_mhc's three launches) for up to
    ATOM_SEAM_MAX_ROWS rows, unless ATOM_DSV41_MHC_ATOM_SEAM=0."""
    return bool(
        envs.ATOM_DSV41_MHC_ATOM_SEAM
        and use_asm_seam(hc_mult, hidden)
        and hc_mult == 4
        and hidden == 5120
    )


def token_quant_supported(hc_mult: int, hidden: int) -> bool:
    """Whether a seam with a post can leave per-token FP8 (`token_quant`): the
    gfx942 ASM seam, where aiter's mega_mhc takes out_dtype="fp8_per_token"."""
    return (
        envs.ATOM_DSV41_SEAM_TOKEN_QUANT
        and "fp8_per_token" in _mega_mhc_out_dtypes()
        and use_asm_seam(hc_mult, hidden)
    )


def _mega_mhc_out_dtypes():
    """The output formats this aiter's mega_mhc takes (older aiter: no list)."""
    import aiter.ops.mega_mhc as module

    return getattr(module, "MEGA_MHC_OUT_DTYPES", ("bf16", "mxfp8"))


def _token_quant_dtype():
    """The per-token pair's FP8 values: aiter's platform FP8 (fnuz on gfx942)."""
    from aiter import dtypes

    return dtypes.fp8


def fuse_quant_supported() -> bool:
    """Whether HIP's fused MXFP8 output can have row-major (T, H/32) scales."""
    return _row_major_scale_options() is not None


def pack_mhc_fn(fn):
    """Select the backend and pack once after checkpoint loading, like V4."""
    backend = envs.ATOM_DSV41_MHC_BACKEND
    if backend not in ("auto", "hip", "triton"):
        raise ValueError("ATOM_DSV41_MHC_BACKEND must be auto, hip or triton")
    if backend == "triton":
        return None
    supported = (
        fn.is_cuda
        and fn.dtype == torch.float32
        and fn.ndim == 2
        and fn.shape[0] == 24
        and fn.shape[1] in (4 * 4096, 4 * 5120, 4 * 6144, 4 * 7168)
        and fn.is_contiguous()
        and get_gfx_runtime() in _HIP_ARCHS
    )
    if not supported:
        if backend == "hip":
            raise ValueError(
                "HIP Mega-MHC requires gfx950 or gfx1250, contiguous FP32 fn, "
                "hc_mult=4 and H in {4096, 5120, 6144, 7168}"
            )
        return None
    return mega_mhc_shuffle_fn(fn)


def pre_delayed(
    residual,
    pre_mix,
    hc_fn,
    hc_scale,
    hc_base,
    norm_weight,
    *,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    post_mult,
    norm_eps,
    w_preshuffle_bf16=False,
    fuse_quant=False,
    token_quant=False,
    sublayer_output=None,
    post_mix=None,
    combination=None,
):
    """One sublayer seam: optional post, the delayed pre, the input RMSNorm.

    Returns `(residual, normed_input, next_pre_mix, post_mix, combination)`.
    `residual` is the caller's own tensor when no post was requested.
    `hc_fn` is a HIP BF16 hi/lo pack when `w_preshuffle_bf16=True`,
    or the original FP32 weight otherwise (Triton, or gfx942's ASM seam for
    seams with a post, see `use_asm_seam`).
    With `fuse_quant`, `normed_input` is `(bf16, fp8, e8m0_scale)` with
    row-major scales; it needs the HIP backend and `fuse_quant_supported()`.
    With `token_quant` (`token_quant_supported`) and a post, it is
    `(None, fp8, fp32 [.., 1] per-token scale)`: no BF16 norm is written. A
    seam without a post ignores `token_quant` and returns the BF16 norm.
    """
    token_quant = (
        token_quant
        and sublayer_output is not None
        and not w_preshuffle_bf16
        and token_quant_supported(residual.shape[-2], residual.shape[-1])
    )
    outputs = v41_mhc_pre_delayed(
        residual,
        pre_mix,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        post_mult=post_mult,
        norm_eps=norm_eps,
        w_preshuffle_bf16=w_preshuffle_bf16,
        fuse_quant=fuse_quant,
        token_quant=token_quant,
        sublayer_output=sublayer_output,
        post_mix=post_mix,
        combination=combination,
    )
    if token_quant:
        # [residual, quant, pre, post, comb, scale]: the quant in the norm's
        # place, grouped with its scale as the norm's reader takes them.
        outputs, scale = tuple(outputs[:-1]), outputs[-1]
        return (outputs[0], (None, outputs[1], scale), *outputs[2:])
    # Keep the guarded op's outputs flat and preserve the no-post input alias
    # outside it. Only the attention-facing wrapper groups the norm outputs.
    if fuse_quant:
        outputs, quant, scale = outputs[:-2], outputs[-2], outputs[-1]
    outputs = (residual, *outputs) if sublayer_output is None else tuple(outputs)
    if fuse_quant:
        outputs = (outputs[0], (outputs[1], quant, scale), *outputs[2:])
    return outputs


def _pre_delayed_fake(
    residual,
    pre_mix,
    hc_fn,
    hc_scale,
    hc_base,
    norm_weight,
    *,
    sublayer_output=None,
    fuse_quant=False,
    token_quant=False,
    **kwargs,
):
    *outer, hc, hidden = residual.shape
    outputs = [
        residual.new_empty(
            (*outer, hidden), dtype=_token_quant_dtype() if token_quant else None
        ),
        residual.new_empty((*outer, hc), dtype=torch.float32),
        residual.new_empty((*outer, hc), dtype=torch.float32),
        residual.new_empty((*outer, hc, hc), dtype=torch.float32),
    ]
    if fuse_quant:
        outputs.extend(
            [
                residual.new_empty((*outer, hidden), dtype=torch.float8_e4m3fn),
                residual.new_empty((*outer, hidden // 32), dtype=torch.float8_e8m0fnu),
            ]
        )
    if token_quant:
        outputs.append(residual.new_empty((*outer, 1), dtype=torch.float32))
    return (
        outputs if sublayer_output is None else [torch.empty_like(residual), *outputs]
    )


@torch_compile_guard(mutates_args=[], gen_fake=_pre_delayed_fake)
def v41_mhc_pre_delayed(
    residual: torch.Tensor,
    pre_mix: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    post_mult: float,
    norm_eps: float,
    w_preshuffle_bf16: bool = False,
    fuse_quant: bool = False,
    token_quant: bool = False,
    sublayer_output: torch.Tensor | None = None,
    post_mix: torch.Tensor | None = None,
    combination: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """The seam as one guarded op, so Dynamo treats the launches as opaque."""
    *outer, hc_mult, hidden = residual.shape
    rows = residual.numel() // (hc_mult * hidden)
    with_post = sublayer_output is not None
    kernel = mhc_fused_post_pre_delayed_rmsnorm
    options = {}
    if fuse_quant and not w_preshuffle_bf16:
        raise ValueError("Fused mHC quantization requires the HIP backend")
    if token_quant and (
        fuse_quant
        or w_preshuffle_bf16
        or not with_post
        or not use_asm_seam(hc_mult, hidden)
    ):
        raise ValueError("Per-token seam quantization requires gfx942's ASM seam")
    if fuse_quant and not fuse_quant_supported():
        raise ValueError(
            "Fused mHC quantization requires row-major scales: gfx950 or gfx1250"
        )
    # mega_mhc for a packed BF16 fn (HIP, gfx950/gfx1250), or for a raw FP32 fn
    # on gfx942 where it runs AITER's ASM seam and RMSNorm. fuse_quant implies
    # w_preshuffle_bf16, so the ASM branch always resolves to BF16.
    if (
        with_post
        and not w_preshuffle_bf16
        and 0 < rows <= ATOM_SEAM_MAX_ROWS
        and use_atom_seam(hc_mult, hidden)
    ):
        # gfx942: ATOM's two-launch seam, bit for bit mega_mhc's three.
        kernel = seam_gates_norm
        options["out_dtype"] = "fp8_per_token" if token_quant else "bf16"
    elif w_preshuffle_bf16 or (with_post and use_asm_seam(hc_mult, hidden)):
        kernel = mega_mhc
        options["out_dtype"] = (
            "mxfp8" if fuse_quant else "fp8_per_token" if token_quant else "bf16"
        )
        if w_preshuffle_bf16:
            options["w_preshuffle_bf16"] = True
            if fuse_quant:
                options.update(_row_major_scale_options())
    new_residual, post, comb, normed, pre = kernel(
        residual.view(rows, hc_mult, hidden),
        hc_fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_eps,
        hc_eps,
        post_mult,
        sinkhorn_iters,
        pre_mix.reshape(rows, hc_mult),
        sublayer_out=sublayer_output.reshape(rows, hidden) if with_post else None,
        post_layer_mix=post_mix.reshape(rows, hc_mult) if with_post else None,
        comb_res_mix=(
            combination.reshape(rows, hc_mult, hc_mult) if with_post else None
        ),
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        **options,
    )
    if fuse_quant:
        normed, quant, scale = normed
    elif token_quant:
        normed, token_scale = normed
    outputs = [
        normed.view(*outer, hidden),
        pre.view(*outer, hc_mult),
        post.view(*outer, hc_mult),
        comb.view(*outer, hc_mult, hc_mult),
    ]
    if fuse_quant:
        outputs.extend(
            [
                quant.view(*outer, hidden),
                scale.view(torch.float8_e8m0fnu).view(*outer, hidden // 32),
            ]
        )
    if token_quant:
        outputs.append(token_scale.view(*outer, 1))
    return outputs if not with_post else [new_residual.view_as(residual), *outputs]
