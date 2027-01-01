# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K3.1-Pro prefill: HIP kernels for the small launches around MLA and the dense layers (gfx950).

``ATOM_K31_SMALL`` = comma list, empty (off) by default:

q     K-up GEMM + q RoPE + FP8 quantization + KV cache write in one launch (``mla.hip`` ``mla_q``); bit-identical
v     V-up GEMM (``mla.hip`` ``mla_v``); bit-identical
situ  SiTUv2 gate of the dense MLP and the shared experts (``situ.hip``); bit-identical
sort  MX scales of the A4W4 MoE GEMMs in sorted order (``scale_sort.hip``, for AITER's ``mxfp4_moe_sort_hip``); identical
nope  DSA query quantization: ATOM's own Triton kernel with 16 heads a program instead of 4; bit-identical
vg    V-up of sparse MLA's fp8 output (ATOM_K31_KERN ofp8) with the DSA output gate (vgate) in the epilogue
      (``mla.hip`` ``mla_v`` built with PREQ), in place of the plain V-up and sigmoid_mul; bit-identical to them

q and v take BF16 weights too (ATOM_MLA_ABSORB_BF16: no weight scale; ``mla.hip`` built with BF16), in place of
batched_gemm_bf16 and the rope / cache kernel, or of batched_gemm_bf16 alone; with vg the BF16 V-up applies the gate
(vgate) as well, in place of sigmoid_mul. Same arithmetic; the GEMM's fp32 sums may round differently.

Every entry returns None / False for a call it does not serve; the caller then runs the stock kernels.
"""

import ctypes
import functools
import logging
from pathlib import Path

import torch
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.model_ops.stream_gemm import _compile, _launch, _load
from atom.utils import envs

logger = logging.getLogger("atom")

HEADS, LORA, ROPE, HEAD = 96, 512, 64, 128  # K3.1-Pro MLA
MIN_ROWS = 128  # below, the stock kernels are as fast
_WAVES = 8
_MLA = Path(__file__).with_name("mla.hip")
_SITU = Path(__file__).with_name("situ.hip")
_SORT = Path(__file__).with_name("scale_sort.hip")
_SITU_CHUNK, _SITU_WAVES = 1024, 4  # columns a step of situ.hip
_SITU_MIN = 5 << 20  # outputs; fewer do not pay for loading the tables (3 us)
_SITU_BETAS = (4.0, 25.0)  # K3.1's; the table of another pair is made at its first call
_SORT_COLS, _SORT_WAVES = 3584, 4  # the routed experts' input width
_NAMES = frozenset({"q", "v", "situ", "sort", "nope", "vg"})
_FP8 = torch.float8_e4m3fn
_VG_MIN_ROWS = 4096  # below, the plain V-up + sigmoid_mul is as fast (in-model, 3,072 rows: 91 vs 94 us a layer)


ON: frozenset[str] = frozenset()  # what `install` enabled; fixed before warmup


_declined: set[str] = set()


def _serves(name: str, rows: int) -> bool:
    return name in ON and rows >= MIN_ROWS


def _decline(name: str, *tensors: torch.Tensor) -> None:
    """Say once that an enabled kernel left a large enough call to the stock one: a
    silent fallback looks like a kernel without a gain."""
    if name not in _declined:
        _declined.add(name)
        shapes = ", ".join(f"{tuple(t.shape)} {t.dtype}" for t in tensors)
        logger.warning("ATOM_K31_SMALL %s: stock kernel for %s", name, shapes)


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    if name.startswith("situ"):
        path = _compile(_SITU, "k31_situ", {"NW": _SITU_WAVES})
        symbol = b"situ_table" if name == "situ_table" else b"situ_mul"
        return _load(path, symbol, device)
    if name == "sort":
        defines = {"C": _SORT_COLS // 32, "NW": _SORT_WAVES}
        return _load(_compile(_SORT, "k31_scale_sort", defines), b"scale_sort", device)
    bf16 = name.endswith("_bf16")
    if name.startswith("q"):
        defines = {"NW": _WAVES, "KGROUPS": 1, "IDENTITY": int(name in ("q", "q_bf16"))}
        defines["BF16"] = int(bf16)
        return _load(_compile(_MLA, f"k31_mla_{name}", defines), b"mla_q", device)
    defines = {"NW": _WAVES, "KGROUPS": 4, "VGPR": 256, "BF16": int(bf16)}
    if name == "vg":
        defines["PREQ"] = 1
    if name == "vg_bf16":
        defines["GATE"] = 1
    return _load(_compile(_MLA, f"k31_mla_{name}", defines), b"mla_v", device)


def install(device: torch.device, names: str | None = None) -> None:
    """Enable the kernels of ``ATOM_K31_SMALL`` (or ``names``), built and loaded here,
    before the first pass needs them."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    global ON
    names = envs.ATOM_K31_SMALL if names is None else names
    wanted = frozenset(filter(None, names.replace(" ", "").split(",")))
    if unknown := wanted - _NAMES:
        raise ValueError(f"ATOM_K31_SMALL: unknown {sorted(unknown)}")
    if wanted and get_gfx_runtime() != "gfx950":
        logger.warning("ATOM_K31_SMALL needs a gfx950: left off")
        wanted = frozenset()
    for name in wanted - {"nope"}:
        _function(name, device.index or 0)
        if name in ("q", "v", "vg"):
            _function(f"{name}_bf16", device.index or 0)
    if "situ" in wanted:
        _situ_table(*_SITU_BETAS, device.index or 0)
    ON = wanted
    if "sort" in ON:
        _hook_scale_sort()
    logger.info("ATOM_K31_SMALL: %s", ", ".join(sorted(ON)) or "none")


def _ptr(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def _long(v: int) -> ctypes.c_long:
    return ctypes.c_long(v)


def _value(scale: torch.Tensor) -> float:
    """A static scale, read once: a device tensor costs one synchronization."""
    if not hasattr(scale, "k31_value"):
        scale.k31_value = float(scale)
    return scale.k31_value


def _aligned(t: torch.Tensor) -> bool:
    """Rows of ``t`` start on 16 bytes and are dense."""
    size = t.element_size()
    return (
        t.is_cuda
        and t.stride(-1) == 1
        and t.data_ptr() % 16 == 0
        and all(s * size % 16 == 0 for s in t.stride()[:-1])
    )


def _rows_per_group(t: int) -> int:
    """Rows a workgroup: more than 4 groups a head from 1,024 rows, whole tiles for every wave."""
    tiles = _WAVES * 16
    return min(max(-(-t // (8 * tiles)) * tiles, tiles), 4 * tiles)


def _weight_ok(w: torch.Tensor, scale: torch.Tensor | None, n: int, k: int) -> bool:
    """FP8 weights with one f32 scale, or BF16 ones without a scale."""
    if scale is None:
        dtype_ok = w.dtype == torch.bfloat16
    else:
        dtype_ok = (
            w.dtype == _FP8 and scale.numel() == 1 and scale.dtype == torch.float32
        )
    return (
        dtype_ok
        and w.shape == (HEADS, n, k)
        and w.is_contiguous()
        and _aligned(w)
    )


def _scale_ptr(scale: torch.Tensor | None) -> ctypes.c_void_p:
    return ctypes.c_void_p(0) if scale is None else _ptr(scale)  # BF16: not read


def mla_q(layer, x, x_scale, k_nope, k_rope, positions, kv_cache, metadata):
    """``_q_proj_and_k_up_proj`` + ``_write_q_out`` of an ``MLAAttention`` layer: returns ``q_out`` [T, 96, 576] fp8
    with this pass's KV cache rows written, or None."""
    t, rope, slots = x.shape[0], layer.rotary_emb, metadata.slot_mapping
    if not _serves("q", t):
        return None
    if (
        metadata.dtype_q != _FP8
        or layer.num_heads != HEADS
        or (layer.qk_nope_head_dim, layer.qk_rope_head_dim) != (HEAD, ROPE)
        or layer.kv_lora_rank != LORA
        or layer.dcp_world_size > 1
        or layer.qrep_enabled
        or layer.use_seg_mla
        or layer.kv_shuffled
        or layer._fused_q_head_pad
        or not rope.is_neox_style
        or not _weight_ok(layer.W_K, layer.W_K_scale, LORA, HEAD)
    ):
        return _decline("q", x, layer.W_K, kv_cache)
    cos, sin = (c.view(c.shape[0], -1) for c in (rope.cos_cache, rope.sin_cache))
    k_nope, k_rope = k_nope.reshape(t, -1), k_rope.reshape(t, -1)
    rows = (k_nope, k_rope, cos, sin)
    if (
        any(r.dtype != torch.bfloat16 or r.dim() != 2 or not _aligned(r) for r in rows)
        or (k_nope.shape[1], k_rope.shape[1]) != (LORA, ROPE)
        or cos.shape != sin.shape
        or cos.shape[1] != ROPE // 2
        or cos.stride(0) != sin.stride(0)
        or kv_cache.dtype != _FP8
        or kv_cache.numel() == 0
        or not kv_cache.is_contiguous()
        or kv_cache.data_ptr() % 16
        or kv_cache.shape[-1] != LORA + ROPE
        or any(p.dtype != torch.int64 or p.numel() != t for p in (positions, slots))
        or not (positions.is_contiguous() and slots.is_contiguous())
        or any(s.numel() != 1 for s in (layer._q_scale, layer._k_scale))
    ):
        return _decline("q", *rows, kv_cache, positions, slots)
    q = layer.q_proj(x, x_scale)
    assert q.dtype == torch.bfloat16 and q.is_contiguous() and q.data_ptr() % 16 == 0
    out = torch.empty((t, HEADS, LORA + ROPE), dtype=_FP8, device=q.device)
    rows_a_group = _rows_per_group(t)
    head = (HEAD + ROPE) * 2
    values = [_ptr(q), _long(HEADS * head), _long(head), _ptr(layer.W_K)]
    values += [_ptr(k_nope), _long(k_nope.stride(0) * 2)]
    values += [_ptr(k_rope), _long(k_rope.stride(0) * 2), _ptr(kv_cache)]
    values += [_ptr(out), _long(HEADS * (LORA + ROPE)), _ptr(slots), _ptr(positions)]
    values += [_ptr(cos), _ptr(sin), _long(cos.stride(0) * 2), _long(cos.shape[0])]
    values += [_scale_ptr(layer.W_K_scale)]
    values += [ctypes.c_float(_value(s)) for s in (layer._q_scale, layer._k_scale)]
    values += [ctypes.c_int(t), ctypes.c_int(rows_a_group)]
    groups = HEADS * -(-t // rows_a_group)
    from atom.model_ops.rotary_embedding import NoPositionalRotaryEmbedding

    # K3.1-Pro has no positional encoding: that kernel reads neither positions nor
    # cos / sin.
    name = "q" if isinstance(rope, NoPositionalRotaryEmbedding) else "q_rope"
    if layer.W_K_scale is None:
        name += "_bf16"
    function = _function(name, q.device.index or 0)
    _launch(function, q.device, groups, 64 * _WAVES, values)
    return out


def mla_v(x, weight, scale, out, gate=None) -> bool:
    """V-up GEMM: ``out[t, h] = quant(x[h, t]) @ weight[h]^T``, x [96, T, 512] bf16 by stride, out [T, 96, 128] bf16;
    BF16 weights (``scale`` None): ``x[h, t] @ weight[h]^T``, and with ``gate`` [T, 96, 128] bf16 (only under vg)
    times sigmoid(gate) as sigmoid_mul does it."""
    t = x.shape[1]
    if not _serves("v", t) or (gate is not None and not _serves("vg", t)):
        return False
    if (
        x.shape != (HEADS, t, LORA)
        or x.dtype != torch.bfloat16
        or not _aligned(x)
        or not _weight_ok(weight, scale, HEAD, LORA)
        or out.shape != (t, HEADS, HEAD)
        or out.dtype != torch.bfloat16
        or not _aligned(out)
        or (
            gate is not None
            and (
                scale is not None
                or gate.shape != out.shape
                or gate.dtype != torch.bfloat16
                or not _aligned(gate)
            )
        )
    ):
        _decline("v", x, weight, out, *([] if gate is None else [gate]))
        return False
    rows_a_group = 2 * _rows_per_group(t)
    values = [_ptr(x), _long(x.stride(1) * 2), _long(x.stride(0) * 2), _ptr(weight)]
    values += [_ptr(out), _long(out.stride(0) * 2), _long(out.stride(1) * 2)]
    values += [_scale_ptr(scale), ctypes.c_int(t), ctypes.c_int(rows_a_group)]
    name = "v" if scale is not None else "v_bf16" if gate is None else "vg_bf16"
    if gate is not None:
        values += [_ptr(gate), _long(gate.stride(0) * 2), _long(gate.stride(1) * 2)]
    groups = HEADS * -(-t // rows_a_group)
    function = _function(name, x.device.index or 0)
    _launch(function, x.device, groups, 64 * _WAVES, values)
    return True


def vg_on() -> bool:
    return "vg" in ON


def mla_vg(x, weight, scale, out, x_scale, gate) -> bool:
    """``mla_v`` on sparse MLA's fp8 output: ``out[t, h] = bf16(V-up) * sigmoid(gate[t, h])``
    from x [96, T, 512] fp8 by stride and its group scales x_scale [T, 96, 4] f32; the
    bits of the plain V-up followed by sigmoid_mul."""
    t = x.shape[1]
    if not _serves("vg", t) or t < _VG_MIN_ROWS:
        return False
    if (
        x.shape != (HEADS, t, LORA)
        or x.dtype != _FP8
        or not _aligned(x)
        or not _weight_ok(weight, scale, HEAD, LORA)
        or out.shape != (t, HEADS, HEAD)
        or out.dtype != torch.bfloat16
        or not _aligned(out)
        or gate is None
        or gate.shape != out.shape
        or gate.dtype != torch.bfloat16
        or not _aligned(gate)
        or x_scale.shape != (t, HEADS, 4)
        or x_scale.dtype != torch.float32
        or x_scale.stride()[1:] != (4, 1)
    ):
        _decline("vg", x, weight, out)
        return False
    # 8 workgroups a head, 768 in all: three whole rounds of the 256 CUs (one a CU: 128 KB LDS); measured
    # 384 / 210 / 129 / 106 us at 16K / 8K / 4K / 3K rows against 393-566 / 210-300 / 129-164 / 106-133 for other sizes
    tiles = _WAVES * 16
    rows_a_group = -(-t // (8 * tiles)) * tiles
    values = [_ptr(x), _long(x.stride(1)), _long(x.stride(0)), _ptr(weight)]
    values += [_ptr(out), _long(out.stride(0) * 2), _long(out.stride(1) * 2)]
    values += [_ptr(scale), ctypes.c_int(t), ctypes.c_int(rows_a_group)]
    values += [_ptr(x_scale), _long(x_scale.stride(0)), _ptr(gate)]
    values += [_long(gate.stride(0) * 2), _long(gate.stride(1) * 2)]
    groups = HEADS * -(-t // rows_a_group)
    _launch(_function("vg", x.device.index or 0), x.device, groups, 64 * _WAVES, values)
    return True


def situ_serves(x, beta: float, linear_beta: float | None) -> bool:
    """Whether ``situ_and_mul`` takes this call; nothing that depends on the row count,
    which torch.compile must not see decided."""
    return (
        "situ" in ON
        and x.dtype == torch.bfloat16
        and x.shape[1] % (2 * _SITU_CHUNK) == 0
        and linear_beta is not None
        and beta > 0
        and linear_beta > 0
    )


_situ_tables: dict[tuple[float, float, int], torch.Tensor] = {}


def _situ_table(beta: float, linear_beta: float, device: int) -> torch.Tensor | None:
    """Both factors of SiTUv2 at every bf16 value (``situ.hip``), made once on the
    GPU; None inside a graph capture, which must not record that launch."""
    key = (beta, linear_beta, device)
    if key not in _situ_tables:
        if torch.cuda.is_current_stream_capturing():
            return None
        where = torch.device("cuda", device)
        table = torch.empty(4 * 4096, dtype=torch.float32, device=where)
        args = (beta, 1.0 / beta, linear_beta, 1.0 / linear_beta)
        values = [_ptr(table), *(ctypes.c_float(v) for v in args)]
        _launch(_function("situ_table", device), where, table.numel() // 64, 64, values)
        torch.cuda.synchronize(where)  # other streams read it too
        _situ_tables[key] = table
    return _situ_tables[key]


def _situ_fake(x, beta: float, linear_beta: float):
    return torch.empty(x.size(0), x.size(1) // 2, dtype=x.dtype, device=x.device)


@torch_compile_guard(gen_fake=_situ_fake, mutates_args=[])
def situ_and_mul(x: torch.Tensor, beta: float, linear_beta: float) -> torch.Tensor:
    """SiTUv2 of ``x`` [T, 2 D] bf16; the Triton kernel for few rows."""
    t, d = x.shape[0], x.shape[1] // 2
    out = _situ_fake(x, beta, linear_beta)
    if t == 0:
        return out
    table = None
    if t * d >= _SITU_MIN and _serves("situ", t) and _aligned(x) and _aligned(out):
        table = _situ_table(beta, linear_beta, x.device.index or 0)
    if table is None:
        from atom.model_ops.kimi_k3.activations import situ_and_mul_triton

        return situ_and_mul_triton(x, beta, linear_beta)
    waves = min(t * (d // _SITU_CHUNK), 256 * _SITU_WAVES)
    values = [_ptr(x), _long(x.stride(0) * 2), _ptr(out), _long(out.stride(0) * 2)]
    values += [_ptr(table), ctypes.c_int(t), ctypes.c_int(d)]
    function = _function("situ", x.device.index or 0)
    groups = -(-waves // _SITU_WAVES)
    _launch(function, x.device, groups, 64 * _SITU_WAVES, values)
    return out


def _hook_scale_sort() -> None:
    """Put ``scale_sort`` in front of AITER's ``mxfp4_moe_sort_hip``, which
    ``mxfp4_moe_sort_fwd`` looks up in its module at every call."""
    from aiter.ops import quant

    stock = quant.mxfp4_moe_sort_hip
    if getattr(stock, "serves_k31_small", False):
        return

    @functools.wraps(stock)
    def mxfp4_moe_sort_hip(out, scale, ids, num_valid, tokens, cols):
        if not scale_sort(out, scale, ids, num_valid, tokens, cols):
            stock(out, scale, ids, num_valid, tokens, cols)

    mxfp4_moe_sort_hip.serves_k31_small = True
    quant.mxfp4_moe_sort_hip = mxfp4_moe_sort_hip


def scale_sort(out, scale, ids, num_valid, tokens: int, cols: int) -> bool:
    if not _serves("sort", tokens):
        return False
    if (
        cols != _SORT_COLS
        or scale.numel() != tokens * (cols // 32)
        or scale.element_size() != 1
        or not (scale.is_contiguous() and out.is_contiguous() and ids.is_contiguous())
        or ids.dtype != torch.int32
        or num_valid.dtype != torch.int32
        or scale.data_ptr() % 16
        or out.numel() < -(-ids.numel() // 32) * cols
    ):
        _decline("sort", scale, ids, out)
        return False
    tiles = -(-ids.numel() // 32)
    values = [_ptr(t) for t in (out, scale, ids, num_valid)] + [ctypes.c_int(tokens)]
    function = _function("sort", scale.device.index or 0)
    groups = -(-tiles // _SORT_WAVES)
    _launch(function, scale.device, groups, 64 * _SORT_WAVES, values)
    return True


def nope_program(rows: int, heads: int) -> tuple[int, int]:
    """Heads and warps a program of ``_indexer_nope_quant_and_cache``."""
    return (16, 2) if _serves("nope", rows) and heads % 16 == 0 else (4, 4)
