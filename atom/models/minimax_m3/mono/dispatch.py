# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Which MiniMax-M3 forwards take the mono path.

The configuration is checked once; a step is then routed to mono only when it is
a decode of 1..MONO_MAX_ROWS tokens (a cudagraph's pad rows counted; a speculative
verify's q tokens of a request count as q).
The attention linears may be the checkpoint's native MXFP8 1x32 (no online quantization) or the ptpc-FP8
requantization: ``weights.SparseMoeLayer`` decides per model, the runner builds the matching K1 / K4
(``attn_mxfp8``), and a model mixing the two is refused there.
Every per-step input is TP-uniform: the kernels all-reduce in-kernel, so ranks
that disagreed would wait on each other forever (a per-rank flag such as
``is_dummy_run`` must never gate this).
"""

import logging

import torch

from atom.models.minimax_m3.mono.check import (
    forward_checked,
    forward_probed,
    trace_logits,
)
from atom.models.minimax_m3.mono.config import (
    MAX_CONTEXT,
    MAX_TOKENS,
    SUPPORTED_TP,
    Dims,
)
from atom.models.minimax_m3.mono.runner import MonoDecodeRunner
from atom.mono.runtime.deployment import common_refusals, first_refusal
from atom.mono.runtime.route import LazyRunner
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")

# The largest decode step (rows, pad rows included) routed to mono; the kernels
# serve up to MAX_TOKENS. On MI355X TP4 at ctx 240K the regular per-layer path
# was measured faster at 16 rows (DSpark k=7 B=2 and plain decode B=16) and on
# par at 12 rows (DSpark k=3 B=3, one run: mono 0.033 ms ahead); 13-15 rows were
# not measured, so the crossover is taken between 12 and 16.
MONO_MAX_ROWS = 12
assert MONO_MAX_ROWS <= MAX_TOKENS


def _uses_dspark(atom_config) -> bool:
    spec = atom_config.speculative_config
    profile = None if spec is None else spec.block_drafter_profile
    return profile is not None and profile.lossless_flavor == "dspark"


def _uses_dflash(atom_config) -> bool:
    spec = atom_config.speculative_config
    profile = None if spec is None else spec.block_drafter_profile
    return profile is not None and profile.lossless_flavor == "dflash2"


def _dspark_mode_supported(atom_config) -> bool:
    if not _uses_dspark(atom_config):
        return True
    dspark = getattr(atom_config, "dspark", None)
    return dspark is not None and not (dspark.confidence_schedule or dspark.ragged)


def _config_refusal(atom_config) -> str | None:
    """Why this deployment cannot use mono, or None."""
    checks = common_refusals(
        atom_config, Dims, SUPPORTED_TP, refuse_prefill_tbo=False
    ) + [
        # fp8 K/V + fp8 index, or NVFP4 K/V + NVFP4 index (single-buffer pages), not mixed
        (
            atom_config.kv_cache_dtype in ("fp8", "nvfp4"),
            f"kv cache {atom_config.kv_cache_dtype}",
        ),
        (
            (atom_config.index_cache_dtype or atom_config.kv_cache_dtype)
            == atom_config.kv_cache_dtype,
            f"index cache {atom_config.index_cache_dtype} with kv cache {atom_config.kv_cache_dtype}",
        ),
        (
            atom_config.kv_cache_block_size == 128,
            f"block size {atom_config.kv_cache_block_size}",
        ),
        (
            atom_config.max_model_len <= MAX_CONTEXT,
            f"max_model_len {atom_config.max_model_len} > {MAX_CONTEXT}",
        ),
        (
            _dspark_mode_supported(atom_config),
            "DSpark confidence schedule / ragged",
        ),
        (
            not _uses_dflash(atom_config),
            "DFlash2 is not validated with MiniMax-M3 mono decode",
        ),
    ]
    return first_refusal(checks)


class MonoDecode:
    """Routes supported decode steps of one ``MiniMaxM3SparseForCausalLM``."""

    def __init__(self, causal_lm, atom_config) -> None:
        self._lm = causal_lm
        self._uses_dspark = _uses_dspark(atom_config)
        self._drafter = None
        # created on its first eligible step (``LazyRunner``)
        self._mono = LazyRunner(
            lambda: MonoDecodeRunner(
                causal_lm,
                drafter=self._drafter,
                require_aux=self._uses_dspark,
            ),
            "MiniMax-M3 mono decode",
        )
        if not envs.ATOM_MONO_ENABLE:
            self._mono.enabled = False
            return
        why = _config_refusal(atom_config)
        if why is not None:
            logger.info("MiniMax-M3 mono decode off: %s", why)
            self._mono.enabled = False

    def bind_drafter(self, drafter) -> None:
        if not self._uses_dspark:
            return
        if self._mono.runner is not None:
            raise RuntimeError("cannot bind a DSpark drafter after Mono starts")
        self._drafter = drafter

    def supports(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors,
        inputs_embeds,
    ) -> bool:
        if input_ids is None or not self._mono.enabled:
            return False
        n = input_ids.numel()  # a cudagraph's pad rows included
        if intermediate_tensors is not None or inputs_embeds is not None:
            return False
        if not 1 <= n <= MONO_MAX_ROWS:
            return False
        # the kernels read every token's position and slot as an int64's low word
        if positions.dtype != torch.int64:
            return False
        fwd = get_forward_context()
        if (
            fwd.context is None
            or fwd.context.is_prefill
            or fwd.ubatch_slices is not None
        ):
            return False
        md = fwd.attn_metadata
        sparse_md = getattr(md, "sparse_attention_metadata", None)
        if sparse_md is None or sparse_md.decode is None or sparse_md.num_prefills:
            return False
        decode = sparse_md.decode
        # q query tokens per request (speculative verify: q > 1), expanded to a
        # row per token by token_rows
        q = decode.max_query_len
        if n % q:
            return False
        bt = decode.block_table
        if bt.dtype != torch.int32 or decode.seq_lens.dtype != torch.int32:
            return False
        # a row per request, the batch's pad rows included (``row_live`` keeps
        # them out), and rows bt.shape[1] apart
        if (
            bt.shape[0] < n // q
            or decode.seq_lens.shape[0] < n // q
            or bt.stride(0) != bt.shape[1]
        ):
            return False
        slots = sparse_md.slot_mapping
        if slots.dtype != torch.int64 or slots.numel() < n:
            return False
        # which rows are a request's, -1 on the graph's pad rows (``row_live``)
        ids = md.batch_id_per_q_token
        if ids is None or ids.dtype != torch.int32 or ids.numel() < n:
            return False
        # the runner and its n-token kernel, both collective: n is TP-uniform
        return self._mono.ready(n)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        sums = None
        if envs.ATOM_MONO_CHECK:
            out = forward_checked(self._mono.runner, input_ids, positions)
        elif envs.ATOM_MONO_TRACE:
            sums = {}
            out = forward_probed(self._mono.runner, input_ids, positions, sums)
        else:
            out = self._mono.runner.forward(input_ids, positions)
        if envs.ATOM_MONO_TRACE:
            trace_logits(
                self._lm, self._mono.runner.rank, input_ids, positions, out,
                envs.ATOM_MONO_TRACE, sums,
            )  # fmt: skip
        return out


def install_mono_decode(
    model: torch.nn.Module, _atom_config, drafter, *, metadata_builder=None
):
    """Bind MiniMax's in-model Mono router after drafter hooks are armed."""
    if drafter is not None:
        model.bind_mono_drafter(drafter)
    return model
