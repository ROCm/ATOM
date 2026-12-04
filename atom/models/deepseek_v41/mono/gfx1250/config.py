# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The one deployment the single-launch step is written for, and why a deployment cannot run it.

TP4 or TP8, DSpark with a block of 5 (a verify of 6 rows a request), BF16 or FP4 KV cache (FP4: the main pool's compressed rows
E2M1 + E4M3 group-16 scales, the window rings MXFP8, each in its own data / scale planes), FP8 or FP4 (natural layout)
index cache, up to 8 requests (48 target rows, 40 draft rows), the 40 target layers and 3 draft stages of
DeepSeek-V4.1-Flash.
"""

from atom.mono.runtime.deployment import common_refusals, first_refusal

from atom.models.deepseek_v41.mono.gfx1250.kernels.dims import TP  # the one place the TP is set (it follows the serving config)

SUPPORTED_TP = (4, 8)  # the TPs the step kernel is built and measured for
SPEC_TOKENS = 5
ROWS_PER_REQ = SPEC_TOKENS + 1  # a request's verify rows: the anchor and its 5 drafts
MAX_REQUESTS = 8
MAX_ROWS = MAX_REQUESTS * ROWS_PER_REQ
NL, NDR = 40, 3  # target layers, draft stages


def _rebuilds_after_sync() -> bool:
    """Whether a rollout weight sync rebuilds the step's derived weights: ``rollout.install_rollout_hooks`` rides on
    the weight updater's ``_relayout_rewritten_experts`` step, and every tensor this step reads as a weight is the
    parameter itself or a ``StepTables.reg`` derivation (asserted at bind: ``StepTables._check_weights``)."""
    from atom.rollout.weight_updater import WeightUpdaterMixin

    return callable(getattr(WeightUpdaterMixin, "_relayout_rewritten_experts", None))


def config_refusal(atom_config, dims) -> str | None:
    """Why this deployment cannot run the single-launch step, or None."""
    spec = atom_config.speculative_config
    method = None if spec is None else spec.method
    # the shared refusals but their arch check (gfx950 only: the per-layer kernels' wave64 code) and, when a sync
    # rebuilds this step's derived weights, the rollout-weight-update one (its copies are rebuilt, not stale)
    drop = ("arch ", "rollout weight updates") if _rebuilds_after_sync() else ("arch ",)
    shared = [
        c
        for c in common_refusals(atom_config, dims, SUPPORTED_TP)
        if not (isinstance(c[1], str) and c[1].startswith(drop))
    ]
    checks = shared + [
        (
            atom_config.kv_cache_dtype in ("bf16", "fp4"),
            f"kv cache {atom_config.kv_cache_dtype}",
        ),
        (
            atom_config.index_cache_dtype == "fp8"
            or (
                atom_config.index_cache_dtype == "fp4"
                and getattr(atom_config, "index_cache_layout", None) == "natural"
            ),
            f"index cache {atom_config.index_cache_dtype}"
            f" ({getattr(atom_config, 'index_cache_layout', None)})",
        ),
        (method == "dspark", f"speculative method {method}"),
        (
            spec is None or spec.num_speculative_tokens == SPEC_TOKENS,
            "DSpark block size",
        ),
        # a request's verify is all 6 rows: the confidence schedule and ragged verify give it fewer
        (not atom_config.dspark.confidence_schedule, "DSpark confidence schedule"),
        (not atom_config.dspark.ragged, "DSpark ragged verify"),
    ]
    return first_refusal(checks)
