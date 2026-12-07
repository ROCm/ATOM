# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Batched online per-block FP8 quantization of MoE experts (``ATOMRL_WS_BATCHED_QUANT``).

vLLM 0.34's ``Fp8PerBlockOnlineMoEMethod.process_weights_after_loading`` quantizes with one
eager ``per_block_cast_to_fp8`` call per expert and weight (``w13``, ``w2``): 128 experts x 2
x 48 layers is 12,288 calls, about 0.83 s per sync however small the shard is (the cost is
launch overhead, not bytes). ``batched_per_block_cast`` calls the same function once on
all experts of a layer stacked as one matrix; the output is byte-identical.

``install()`` replaces that one method for the duration of a checkpoint load. It only does so
when the method's source is the one this was written against (``_VLLM_SOURCE_SHA256``); on
any other vLLM it leaves vLLM alone and says so.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import os
import textwrap

import torch

logger = logging.getLogger(__name__)

# sha256 of the dedented source of vLLM v0.34.0's Fp8PerBlockOnlineMoEMethod.
# process_weights_after_loading, which ``_process_weights_after_loading`` below mirrors.
_VLLM_SOURCE_SHA256 = "0b1e64c9cee07cb0ac899926adf8243314ef9194fa66e9095fa2a2a9bbcb3f9a"

# Temporaries are float32 copies of the weights; experts go through in chunks of at most
# this many elements (default 256M: 1 GiB of float32).
_CHUNK_ELEMS = int(
    os.environ.get("ATOMRL_WS_BATCHED_QUANT_CHUNK_ELEMS", str(256 << 20))
)


def enabled() -> bool:
    return os.environ.get("ATOMRL_WS_BATCHED_QUANT", "1") == "1"


def batched_per_block_cast(
    cast,
    w: torch.Tensor,
    block_size: list[int],
    out_q: torch.Tensor,
    out_s: torch.Tensor,
) -> bool:
    """Quantize ``w`` (experts, rows, cols) into ``out_q`` and ``out_s`` (experts, rows /
    bm, cols / bn) with vLLM's own 2-D ``cast`` (``per_block_cast_to_fp8``), run on the
    experts stacked as one (experts x rows, cols) matrix. When rows are a multiple of the
    block no block spans two experts, so each expert's bytes and scales are the ones a
    per-expert call gives. Returns False, having written nothing, if they are not."""
    e, m, n = w.shape
    bm, bn = block_size
    if m % bm or n % bn:
        return False
    step = max(1, _CHUNK_ELEMS // (m * n))
    for i in range(0, e, step):
        chunk = w[i : i + step]
        k = chunk.shape[0]
        q, sf = cast(chunk.reshape(k * m, n), block_size=block_size, use_ue8m0=False)
        out_q[i : i + k] = q.view(k, m, n)
        out_s[i : i + k] = sf.view(k, m // bm, n // bn)
    return True


def _process_weights_after_loading(self, layer) -> None:
    """vLLM v0.34.0's method with the per-expert loop batched."""
    from vllm.platforms import current_platform
    from vllm.utils.deep_gemm import per_block_cast_to_fp8

    if getattr(layer, "_already_called_process_weights_after_loading", False):
        return

    w13_weight, w2_weight = self.get_weights_for_quantization(layer)
    self._zero_padding(layer, w13_weight, w2_weight)

    fp8_dtype = current_platform.fp8_dtype()
    w13 = torch.empty_like(w13_weight, dtype=fp8_dtype)
    w2 = torch.empty_like(w2_weight, dtype=fp8_dtype)

    block_size = self.weight_block_size
    assert block_size is not None
    block_n, block_k = block_size

    num_experts = layer.local_num_experts
    _, w13_out, w13_in = w13_weight.shape
    _, w2_out, w2_in = w2_weight.shape

    w13_scale = torch.ones(
        num_experts,
        (w13_out + block_n - 1) // block_n,
        (w13_in + block_k - 1) // block_k,
        dtype=torch.float32,
        device=w13.device,
    )
    w2_scale = torch.ones(
        num_experts,
        (w2_out + block_n - 1) // block_n,
        (w2_in + block_k - 1) // block_k,
        dtype=torch.float32,
        device=w2.device,
    )

    for weight, out, scale in ((w13_weight, w13, w13_scale), (w2_weight, w2, w2_scale)):
        if batched_per_block_cast(
            per_block_cast_to_fp8, weight, block_size, out, scale
        ):
            continue
        for expert in range(num_experts):  # shapes off the block: vLLM's own path
            out[expert], scale[expert] = per_block_cast_to_fp8(
                weight[expert], block_size=block_size, use_ue8m0=False
            )

    layer.weight_block_size = block_size

    layer.w13_input_scale = None
    layer.w2_input_scale = None

    self._setup_kernel(
        layer,
        w13,
        w2,
        w13_scale,
        w2_scale,
        w13_input_scale=None,
        w2_input_scale=None,
    )
    self.release_requantization_source_weights(layer)

    layer._already_called_process_weights_after_loading = True


def _source_sha256(fn) -> str:
    return hashlib.sha256(textwrap.dedent(inspect.getsource(fn)).encode()).hexdigest()


class Installed:
    """Handle for ``install()``: ``undo()`` restores vLLM's method."""

    def __init__(self, cls=None, original=None) -> None:
        self.cls, self.original = cls, original

    def undo(self) -> None:
        if self.cls is not None:
            self.cls.process_weights_after_loading = self.original
            self.cls = None


def install() -> Installed:
    """Swap in the batched method; a no-op handle if vLLM's differs from the one mirrored."""
    try:
        from vllm.model_executor.layers.quantization.online.fp8 import (
            Fp8PerBlockOnlineMoEMethod as cls,
        )
    except ImportError:
        return Installed()
    original = cls.process_weights_after_loading
    if original is _process_weights_after_loading:
        return Installed()
    try:
        sha = _source_sha256(original)
    except (OSError, TypeError):
        sha = None
    if sha != _VLLM_SOURCE_SHA256:
        logger.warning(
            "weight sync: vLLM's Fp8PerBlockOnlineMoEMethod.process_weights_after_loading "
            "differs from the version batched quantization mirrors; leaving it alone"
        )
        return Installed()
    cls.process_weights_after_loading = _process_weights_after_loading
    return Installed(cls, original)
