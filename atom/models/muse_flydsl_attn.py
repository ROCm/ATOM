# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse gfx950 FP8 attention: public aiter unified-attention router adapter.

Route the Muse target layers (prefill/extend, sliding-window verify q_len 8,
full-attention verify q_len 8, mixed batches) through the **public** aiter
router ``aiter.ops.unified_attention.unified_attention(..., backend="flydsl")``.
The router validates the Muse D64 call, picks runtime split-KV segments / the
balanced verify path and owns the workspace; ATOM passes the gate epilogue
(``output_gate`` + ``output_gate_norm_eps``) for the kernel to fuse and sets
``_gate_done`` on success.

Backend selection (no environment variable):

* ``"auto"`` (default) -- covered target paths (prefill/extend, SW verify q8,
  full verify q8, mixed) **require** the router's FlyDSL backend; a decline or
  missing router raises :class:`FlydslDeclined` (no Triton/Gluon fallback).
  Full-attention uniform q8 verify goes through the public router with no
  explicit split segments, so the router dispatches it to the FlyDSL balanced
  verify path automatically.  Pure decode / draft stay on the legacy dev arm.
* ``"flydsl"`` -- strict: every non-pure-decode/prefill/extend/mixed call goes
  through the router with ``backend="flydsl"``; an unavailable router, an
  ineligible call or a decline raises :class:`FlydslDeclined`.  (Pure decode
  is still declined.)
* ``"legacy"`` -- explicit development comparison arm: the legacy
  Triton/Gluon path (ATOM fork + balanced verify), never a production default.
  Aliases ``"triton"`` and ``"gluon"`` map here.  The legacy arm never passes
  the gate to the Triton driver (``_gate_done`` stays False; the output gate
  is applied afterwards by the FlyDSL epilogue ``muse_k1::attn_out_gate``).

The switch lives in :data:`MUSE_ATTN_BACKEND_DEFAULT`, in the
``muse_attn_backend`` argument of ``MuseFixedFp8Attention`` and in
``Config.muse_attn_backend`` (``--muse-attn-backend``).

Public router ABI called by this adapter::

    aiter.ops.unified_attention.unified_attention(
        q, k, v, out,
        cu_seqlens_q, max_seqlen_q, seqused_k, max_seqlen_k,
        softmax_scale, causal, window_size, block_table,
        softcap, q_descale, k_descale, v_descale,
        q_scales=None, alibi_slopes=None, output_scale=None, qq_bias=None,
        sinks=None, shuffled_kv_cache=None, skip_reduce=False, backend=None,
        equal_seqlen_q=False, attn_work=None,
        force_fp8_pv_on_fp4_kv_cache=False, output_gate=None,
        output_rows=None, bidirectional_query_block=False,
        output_gate_norm_eps=None, segments=None, partials=None,
    ) -> torch.Tensor

ATOM passes ``backend="flydsl"`` and leaves ``segments``/``partials`` unset so
the router selects split-KV segments and its persistent workspace.  On
decline the router raises ``RuntimeError`` with ``backend="flydsl"``; the
adapter's pre-check declines first for unsupported Muse shapes and wraps a
router ``RuntimeError`` into :class:`FlydslDeclined` (preserving its message).

Graph capture / split-KV workspace: for a uniform q8 batch with split-KV
segments > 1 the router's grow-only persistent fp32 partial workspace is keyed
by (device, current CUDA stream, num_heads) and allocated outside capture.  If
growth is needed while the current stream is capturing the router declines the
call (returns None or, on newer routers, raises RuntimeError); ATOM's
``run_flydsl_attention`` reports either as :class:`FlydslDeclined`.  ATOM's
capture loops in ``atom/model_engine/model_runner.py`` run an eager warmup
forward on the capture stream inside ``with graph_capture()`` before recording
each graph (``req_graph.record`` / prefill ``record_req``), so the same-stream
workspace is allocated before capture begins.  A cold capture that skipped its
same-stream warmup makes the router decline; the call site raises
:class:`FlydslDeclined` (fail-loud, no Triton/Gluon fallback).

Provenance: the development-arm post-gate epilogue (``muse_k1::attn_out_gate``
-> ``muse_k1_extra.attn_out_gate_flydsl``) and the development-arm balanced
verify's local ``_head_rms_gate`` (``muse_balanced_attn.py`` ->
``muse_triton._head_rms_gate``) come from ATOM's in-repo modules.  The FlyDSL
path does not depend on aiter's Triton/Gluon gate hooks.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
import math
import numbers

import torch

logger = logging.getLogger("atom")

# Default backend when neither the caller nor the model config overrides it.
MUSE_ATTN_BACKEND_DEFAULT = "auto"

_FLYDSL_MODULE = "aiter.ops.unified_attention"
_FLYDSL_ENTRY = "unified_attention"

_BACKEND_ALIASES = {
    "auto": "auto",
    "flydsl": "flydsl",
    "legacy": "legacy",
    "triton": "legacy",
    "gluon": "legacy",
}

# Muse gfx950 target geometry: GQA 8 with TP4 (32Q/4KV) or TP8 (16Q/2KV),
# head dim 64, rank-5 shuffled KV with vector width 16.  The kernel page is
# 16 tokens in the baseline recipe (--block-size 64, ATOM_USE_UNIFIED_ATTN=0
# -> AiterBackend.attn_block_size returns 16, block_ratio=4 expands
# block_tables into kernel pages) and 64 when ATOM_USE_UNIFIED_ATTN=1
# (block_ratio=1).  Layouts:
#   K [blocks, kv_heads, head_dim // 16, page, 16]
#   V [blocks, kv_heads, page // 16, head_dim, 16]
_MUSE_KV_HEADS = (4, 2)
_MUSE_GQA = 8
_MUSE_HEAD_DIM = 64
_MUSE_X = 16
_MUSE_PAGES = (16, 64)
_MUSE_MAX_WINDOW = 2048

# Argument names of the public router ABI this adapter calls by keyword.
_FLYDSL_REQUIRED = frozenset(
    {
        "q",
        "k",
        "v",
        "out",
        "cu_seqlens_q",
        "max_seqlen_q",
        "seqused_k",
        "max_seqlen_k",
        "softmax_scale",
        "causal",
        "window_size",
        "block_table",
        "softcap",
        "q_descale",
        "k_descale",
        "v_descale",
        "sinks",
        "shuffled_kv_cache",
        "backend",
    }
)
_FLYDSL_GATE_KWARGS = frozenset({"output_gate", "output_gate_norm_eps"})


class FlydslDeclined(RuntimeError):
    """``muse_attn_backend="flydsl"`` / a covered path could not be served."""


def normalize_attn_backend(backend=None) -> str:
    """Validate a backend name; ``None`` uses :data:`MUSE_ATTN_BACKEND_DEFAULT`."""
    if backend is None:
        backend = MUSE_ATTN_BACKEND_DEFAULT
    key = str(backend).lower()
    try:
        return _BACKEND_ALIASES[key]
    except KeyError:
        raise ValueError(
            f"unknown Muse attention backend {backend!r}; "
            "expected 'auto', 'flydsl' or 'legacy'"
        ) from None


def load_flydsl_entry():
    """The public aiter unified-attention router, or None when unavailable."""
    try:
        module = importlib.import_module(_FLYDSL_MODULE)
    except ImportError:
        return None
    fn = getattr(module, _FLYDSL_ENTRY, None)
    return fn if callable(fn) else None


def _read_explicit_params(fn) -> frozenset:
    """Names of the callable's explicit parameters (``*args`` / ``**kwargs``
    are not counted: an entry that hides its interface behind ``**kwargs``
    cannot be trusted to implement the Muse gate epilogue)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        code = getattr(fn, "__code__", None)
        if code is None:
            return frozenset()
        count = code.co_argcount + code.co_kwonlyargcount
        return frozenset(code.co_varnames[:count])
    return frozenset(
        name
        for name, param in sig.parameters.items()
        if param.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    )


@functools.lru_cache(maxsize=64)
def _cached_explicit_params(fn) -> frozenset:
    return _read_explicit_params(fn)


def _explicit_params(fn) -> frozenset:
    try:
        return _cached_explicit_params(fn)
    except TypeError:  # unhashable callable
        return _read_explicit_params(fn)


def flydsl_supports(fn, with_gate: bool = False) -> bool:
    """Whether ``fn`` carries the public router ABI ATOM calls (and the gate
    epilogue kwargs when ``with_gate``)."""
    if fn is None:
        return False
    params = _explicit_params(fn)
    if not _FLYDSL_REQUIRED <= params:
        return False
    return not (with_gate and not _FLYDSL_GATE_KWARGS <= params)


def _row_major_5d(tensor, shape) -> bool:
    if tensor.dim() != 5 or tuple(tensor.shape[1:]) != shape:
        return False
    expected = 1
    for dim in range(4, -1, -1):
        if tensor.stride(dim) != expected:
            return False
        expected *= tensor.shape[dim]
    return True


def _muse_kv_page(k, v):
    """The kernel page size when k/v are a Muse rank-5 shuffled cache, else None.

    Accepted pages: 16 (baseline recipe: scheduler block 64 = 4 kernel pages)
    and 64 (ATOM_USE_UNIFIED_ATTN=1); kv_heads 4 (TP4) or 2 (TP8).  The block
    table width is in these pages."""
    if k.dim() != 5 or v.dim() != 5 or k.shape[0] != v.shape[0]:
        return None
    kv_heads = int(k.shape[1])
    if kv_heads not in _MUSE_KV_HEADS:
        return None
    page = int(k.shape[3])
    if page not in _MUSE_PAGES:
        return None
    k_shape = (
        kv_heads,
        _MUSE_HEAD_DIM // _MUSE_X,
        page,
        _MUSE_X,
    )
    v_shape = (
        kv_heads,
        page // _MUSE_X,
        _MUSE_HEAD_DIM,
        _MUSE_X,
    )
    if not _row_major_5d(k, k_shape) or not _row_major_5d(v, v_shape):
        return None
    return page


def flydsl_decline_reason(
    fn,
    *,
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    window_size,
    block_table,
    softcap=0.0,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    sinks=None,
    gate=None,
    gate_norm_eps=None,
    is_prefill=False,
):
    """None when the public router can take this call, else a short reason."""
    if fn is None:
        return "aiter public unified_attention router is unavailable"
    if not flydsl_supports(fn, with_gate=gate is not None):
        return (
            "aiter public router lacks the Muse ABI (backend=flydsl, shuffled "
            "rank-5 KV, q_descale=None and output_gate/output_gate_norm_eps)"
        )
    if q.dim() != 3 or q.shape[-1] != _MUSE_HEAD_DIM:
        return "q must be [tokens, 32/16, 64]"
    if tuple(out.shape) != tuple(q.shape) or out.dtype != torch.bfloat16:
        return "out must be bf16 with q's shape"
    if (
        q.dtype != torch.float8_e4m3fn
        or k.dtype != torch.float8_e4m3fn
        or v.dtype != torch.float8_e4m3fn
    ):
        return "q/k/v must be float8_e4m3fn"
    page = _muse_kv_page(k, v)
    if page is None:
        return (
            "KV cache must be the Muse rank-5 shuffled layout "
            f"(page {'/'.join(map(str, _MUSE_PAGES))}, x {_MUSE_X})"
        )
    kv_heads = int(k.shape[1])
    q_heads = int(q.shape[1])
    if q_heads != kv_heads * _MUSE_GQA:
        return (
            f"q must be [tokens, {kv_heads * _MUSE_GQA}, 64] "
            f"for {kv_heads} KV heads (GQA {_MUSE_GQA})"
        )
    if sinks is not None:
        return "sinks are not supported by the Muse FlyDSL path"
    if softmax_scale is None:
        return "softmax_scale is required"
    if softcap != 0:
        return "softcap is not supported by the Muse FlyDSL path"
    try:
        window = tuple(window_size) if window_size is not None else None
    except TypeError:
        window = None
    if window not in ((-1, -1), (_MUSE_MAX_WINDOW - 1, 0)):
        return (
            f"window_size {window_size!r} unsupported "
            "(full (-1, -1) or sliding window 2048 as (2047, 0))"
        )
    if isinstance(max_seqlen_q, bool) or not isinstance(max_seqlen_q, numbers.Integral):
        return f"max_seqlen_q {max_seqlen_q!r} invalid"
    max_seqlen_q = int(max_seqlen_q)
    if max_seqlen_q < 1:
        return f"max_seqlen_q {max_seqlen_q!r} invalid"
    if max_seqlen_q == 1 and not is_prefill:
        return "pure decode (max_seqlen_q == 1) stays on the development " "legacy arm"
    if isinstance(max_seqlen_k, bool) or not isinstance(max_seqlen_k, numbers.Integral):
        return f"max_seqlen_k {max_seqlen_k!r} invalid"
    if int(max_seqlen_k) <= 0:
        return f"max_seqlen_k {max_seqlen_k!r} invalid"
    for name, tensor in (("q", q), ("out", out)):
        if (
            tensor.stride(0) != q_heads * _MUSE_HEAD_DIM
            or tensor.stride(1) != _MUSE_HEAD_DIM
            or tensor.stride(2) != 1
        ):
            return (
                f"{name} must be contiguous [tokens, {q_heads}, 64] "
                f"(stride {q_heads * 64}/64/1)"
            )
    if block_table is None or block_table.dim() != 2:
        return "block_table must be a 2-D tensor"
    if block_table.shape[1] < 1:
        return "block_table has no columns"
    if (
        block_table.dtype != torch.int32
        or block_table.stride(0) != block_table.shape[1]
        or block_table.stride(1) != 1
    ):
        return "block_table must be int32, row-contiguous with unit last-dim stride"
    if seqused_k.dim() != 1 or seqused_k.stride(0) != 1:
        return "seqused_k must be 1-D with unit stride"
    num_seqs = int(seqused_k.shape[0])
    if (
        cu_seqlens_q.dim() != 1
        or cu_seqlens_q.stride(0) != 1
        or cu_seqlens_q.shape[0] != num_seqs + 1
    ):
        return "cu_seqlens_q must be contiguous with num_seqs + 1 entries"
    if cu_seqlens_q.dtype != torch.int32 or seqused_k.dtype != torch.int32:
        return "cu_seqlens_q / seqused_k must be int32"
    if block_table.shape[0] < num_seqs:
        return "block_table has fewer rows than sequences"
    if block_table.shape[1] * page < int(max_seqlen_k):
        return (
            f"block_table has {block_table.shape[1]} pages of {page} tokens "
            f"({block_table.shape[1] * page} tokens), fewer than max_seqlen_k "
            f"{int(max_seqlen_k)}"
        )
    if q_descale is not None and (
        q_descale.dtype != torch.float32 or q_descale.numel() != 1
    ):
        return "q_descale must be None or a one-element float32 tensor"
    for name, descale in (("k_descale", k_descale), ("v_descale", v_descale)):
        if descale is None:
            return f"{name} is required (one-element float32 unit scale)"
        if descale.dtype != torch.float32 or descale.numel() != 1:
            return f"{name} must be a one-element float32 tensor"
    if gate is not None:
        if gate.dim() != 2 or tuple(gate.shape) != (
            int(q.shape[0]),
            q_heads * _MUSE_HEAD_DIM,
        ):
            return f"output_gate must be [tokens, {q_heads * _MUSE_HEAD_DIM}]"
        if (
            gate.dtype != torch.bfloat16
            or gate.stride(1) != 1
            or int(gate.stride(0)) < int(gate.shape[1])
        ):
            return (
                "output_gate must be bf16 with unit last-dim stride and "
                "row stride >= width"
            )
        if gate_norm_eps is None:
            return "output_gate needs a positive output_gate_norm_eps"
        eps = float(gate_norm_eps)
        if not math.isfinite(eps) or eps <= 0.0:
            return "output_gate needs a positive output_gate_norm_eps"
    return None


def run_flydsl_attention(
    fn,
    *,
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    window_size,
    block_table,
    softcap=0.0,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    sinks=None,
    gate=None,
    gate_norm_eps=None,
    is_prefill=False,
):
    """Call the public router (backend="flydsl"); return ``out`` or ``None``.

    ``segments``/``partials`` are deliberately not passed: the public router
    selects runtime split-KV segments and its workspace for the call.  The
    workspace is stream-keyed and requires a same-stream eager warmup forward
    before graph capture (ATOM's capture loops do this inside
    ``graph_capture()``).  A cold-capture workspace miss makes the router decline
    (return None, or raise RuntimeError on newer routers); None is returned here
    for the call site to raise :class:`FlydslDeclined`, and a router RuntimeError
    is wrapped into :class:`FlydslDeclined` below."""
    reason = flydsl_decline_reason(
        fn,
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        seqused_k=seqused_k,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        window_size=window_size,
        block_table=block_table,
        softcap=softcap,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        sinks=sinks,
        gate=gate,
        gate_norm_eps=gate_norm_eps,
        is_prefill=is_prefill,
    )
    if reason is not None:
        return None
    kwargs = {
        "q": q,
        "k": k,
        "v": v,
        "out": out,
        "cu_seqlens_q": cu_seqlens_q,
        "max_seqlen_q": int(max_seqlen_q),
        "seqused_k": seqused_k,
        "max_seqlen_k": int(max_seqlen_k),
        "softmax_scale": softmax_scale,
        "causal": True,
        "window_size": tuple(window_size),
        "block_table": block_table,
        "softcap": softcap,
        "q_descale": q_descale,
        "k_descale": k_descale,
        "v_descale": v_descale,
        "sinks": sinks,
        "shuffled_kv_cache": True,
        "backend": "flydsl",
    }
    if gate is not None:
        kwargs["output_gate"] = gate
        kwargs["output_gate_norm_eps"] = float(gate_norm_eps)
    try:
        result = fn(**kwargs)
    except FlydslDeclined:
        raise
    except RuntimeError as exc:
        raise FlydslDeclined(
            f"public unified_attention router declined the Muse call: {exc}"
        ) from exc
    return out if result is not None else None


def routes_to_flydsl(impl) -> bool:
    """Whether a Muse attention impl is configured and ready for the FlyDSL
    router (the public router carries the Muse gate ABI)."""
    backend = normalize_attn_backend(getattr(impl, "attn_backend", None))
    if backend == "legacy":
        return False
    entry = getattr(impl, "_flydsl_entry", None)
    if entry is None:
        entry = load_flydsl_entry()
    return entry is not None and flydsl_supports(entry, with_gate=True)


def log_attention_backend(impls, logger=None) -> None:
    """Log the once-per-model attention backend marker.

    QA greps for ``FlyDSL Muse attention: backend=flydsl on 62/62 layers``
    (the layer count follows the model).  ``backend`` is ``flydsl`` when every
    Muse FP8 attention layer is ready for the FlyDSL router, ``legacy`` when
    none is, and ``mixed`` otherwise."""
    impls = [impl for impl in impls if hasattr(impl, "attn_backend")]
    if not impls:
        return
    total = len(impls)
    fly = sum(1 for impl in impls if routes_to_flydsl(impl))
    if fly == total:
        label = "backend=flydsl"
    elif fly == 0:
        label = "backend=legacy"
    else:
        label = "backend=mixed"
    (logger or logging.getLogger("atom")).info(
        "FlyDSL Muse attention: %s on %d/%d layers", label, fly, total
    )


def log_attention_routes(impls, logger=None) -> None:
    """Log the route declaration marker.

    With the FlyDSL router wired in ``full_verify_q8=flydsl``: auto/flydsl
    full-attention q8 verify goes through the public router (whose balanced
    path owns the full-verify dispatch).  Pure decode / draft remain
    ``dev_legacy``.  ``fallback=0`` states that covered paths have no
    Triton/Gluon runtime fallback."""
    impls = [impl for impl in impls if hasattr(impl, "attn_backend")]
    if not impls:
        return
    backends = [
        normalize_attn_backend(getattr(impl, "attn_backend", None)) for impl in impls
    ]
    ready = all(routes_to_flydsl(impl) for impl in impls)
    covered = "flydsl" if ready else "dev_legacy"
    if ready and all(b in ("auto", "flydsl") for b in backends):
        full_verify = "flydsl"
    else:
        full_verify = "dev_legacy"
    (logger or logging.getLogger("atom")).info(
        "FlyDSL Muse attention routes: prefill=%s sw_verify_q8=%s mixed=%s "
        "full_verify_q8=%s pure_decode_q1=dev_legacy draft_d128=dev_legacy "
        "fallback=0",
        covered,
        covered,
        covered,
        full_verify,
    )
