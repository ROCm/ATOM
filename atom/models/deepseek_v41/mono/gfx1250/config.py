# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The one deployment the single-launch step is written for, and why a deployment cannot run it.

TP4 or TP8, DSpark with a block of 5 (a verify of 6 rows a request), BF16 or FP4 KV cache (FP4: the main pool's compressed rows
E2M1 + E4M3 group-16 scales, the window rings MXFP8, each in its own data / scale planes), FP8 or FP4 (natural layout)
index cache, up to 8 requests (48 target rows, 40 draft rows), the 40 target layers and 3 draft stages of
DeepSeek-V4.1-Flash.
"""

import os

from atom.models.deepseek_v41.mono.gfx1250 import device_query as _query
from atom.models.deepseek_v41.mono.gfx1250.kernels import dims as _dims
from atom.mono.runtime.deployment import common_refusals, first_refusal

from atom.models.deepseek_v41.mono.gfx1250.kernels.dims import TP  # the one place the TP is set (it follows the serving config)

SUPPORTED_TP = (4, 8)  # the TPs the step kernel is built and measured for
SPEC_TOKENS = 5
ROWS_PER_REQ = SPEC_TOKENS + 1  # a request's verify rows: the anchor and its 5 drafts
MAX_REQUESTS = 8
MAX_ROWS = MAX_REQUESTS * ROWS_PER_REQ
NL, NDR = 40, 3  # target layers, draft stages


def device_refusal() -> str | None:
    """Why the process's environment cannot run the single-launch step, from what is known before anything is built, or
    None (no GPU: nothing to refuse here). What the built code objects ask of the device -- their ISA and wave width, and
    the CTAs it keeps resident -- is ``admission_refusal``; that is also what refuses an A0 (its ISA is not the code
    object's)."""
    import torch

    if not torch.cuda.is_available():
        return None
    # a CU mask in this process's environment: the launch's 16-CTA clusters do not dispatch on a masked device (measured on
    # g21: HSA_CU_MASK = 192 CUs hangs even a kernel with no handoff), and HSA / torch / the occupancy query all still
    # report the unmasked device (measured on a B0) -- a refusal of the environment, not a switch
    mask = os.environ.get("HSA_CU_MASK", "").strip()
    if mask:
        return f"HSA_CU_MASK={mask} (a masked device does not dispatch the step's clusters of {_dims.CL})"
    return None


def admission_refusal(
    binaries, props, blocks_per_cu=_query.blocks_per_cu
) -> str | None:
    """Why the device cannot run the step's built code objects, or None. The step is ``CTAS`` persistent CTAs that wait
    for each other (``device.handoff``, a device-wide counter): a device that cannot keep all of them resident makes
    every handoff run out its poll (``POLL_TICKS``) and the results are wrong, so such a device takes the production
    path instead. ``binaries``: ``(elf, symbol, grid, threads, dyn_smem, cluster)`` for each kernel; ``props`` the
    device's. Asked of the code object and the runtime: the code object's ISA against the device's, its wave width
    against the device's, and the CTAs of the loaded kernel the device keeps resident (HIP occupancy a CU, whole
    clusters of CUs)."""
    device_isa = str(props.gcnArchName).split(":")[0]
    for elf, symbol, grid, threads, dyn_smem, cluster in binaries:
        isa, wave = _query.code_object_target(elf)
        if isa is not None and isa != device_isa:
            return f"code object built for {isa}, device is {device_isa}"
        if wave is not None and wave != props.warp_size:
            return f"code object is wave{wave}, device wave size {props.warp_size}"
        try:
            per_cu = blocks_per_cu(elf, symbol, threads, dyn_smem)
        except (RuntimeError, OSError) as e:
            return f"the runtime cannot load {symbol} on this device: {e}"
        resident = (int(props.multi_processor_count) // cluster) * cluster * per_cu
        if resident < grid:
            return (
                f"device holds {resident} of the step's {grid} CTAs ({props.multi_processor_count} CUs, {per_cu} CTA a CU "
                f"at {dyn_smem} B dynamic LDS, whole clusters of {cluster}): a device-wide handoff would wait for CTAs "
                "that cannot be resident"
            )
    return None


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
    why = first_refusal(checks)
    # the device last: the deployment's own refusals name the configuration, this one the hardware it is asked to run on
    return why if why is not None else device_refusal()
