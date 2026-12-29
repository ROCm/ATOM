# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The one deployment the single-launch step is written for, and why a deployment cannot run it.

TP4 (and TP8 where the manifest has objects for it), DSpark with a block of 5 (a verify of 6 rows a request), 1 to 16 requests (6 to 96 rows a step, 16 widths), the 40
target layers and 3 draft stages of DeepSeek-V4.1-Flash. The KV cache is FP4 (the main pool's compressed rows E2M1 +
E4M3 group-16 scales, the window rings MXFP8) or BF16, and the index cache is FP4 in the natural layout. The step is a
set of prebuilt code objects (``prebuilt/index.json``, which holds the manifest: constants and digests come from it),
so a deployment is served only if the objects exist for its KV / index format pair; everything else is refused here with
one reason and takes the native path.
"""

from atom.models.deepseek_v41.mono.gfx1250 import abi as _abi
from atom.models.deepseek_v41.mono.gfx1250 import device_query as _query
from atom.mono.runtime.build_gate import elf_refusal
from atom.mono.runtime.consensus import MonoUnsupported
from atom.mono.runtime.deployment import (
    common_refusals,
    cu_mask_variables,
    first_refusal,
)
from atom.utils import envs

# the TPs the step is written for; a deployment is served only if the manifest has objects and constants for its TP
# (``abi.tp_refusal``: "no prebuilt objects for TP 8" when it has none)
SUPPORTED_TP = (4, 8)
# the (KV cache, index cache) dtype pairs the prebuilt objects cover; any other pair has no objects
SUPPORTED_FORMAT_PAIRS = (("fp4", "fp4"), ("bf16", "fp4"))
SPEC_TOKENS = 5
ROWS_PER_REQ = SPEC_TOKENS + 1  # a request's verify rows: the anchor and its 5 drafts
try:  # the manifest's request capacity
    MAX_REQUESTS = _abi.dims.MAX_REQ
except (
    MonoUnsupported
):  # no constants for this deployment: no step is served (``config_refusal`` says why)
    MAX_REQUESTS = 0
MAX_ROWS = MAX_REQUESTS * ROWS_PER_REQ
NL, NDR = 40, 3  # target layers, draft stages


def cu_mask_refusal() -> str | None:
    """Why this process's environment masks CUs the step needs, or None. The launch's 16-CTA clusters do not dispatch on a
    masked device (HSA_CU_MASK = 192 CUs hangs even a kernel with no handoff), and HSA / torch / the occupancy query all
    still report the unmasked device: a refusal of the environment, not a switch."""
    for name, value in cu_mask_variables():
        if value.strip():
            return f"{name}={value.strip()} (a masked device does not dispatch the step's clusters of {_abi.dims.CL})"
    return None


def device_refusal() -> str | None:
    """Why the process's environment cannot run the single-launch step, from what is known before any object is loaded, or
    None (no GPU: nothing to refuse here). What the prebuilt code objects ask of the device -- their ISA and wave width, and
    the CTAs it keeps resident -- is ``admission_refusal``; that is also what refuses an A0 (its ISA is not the code
    object's)."""
    import torch

    if not torch.cuda.is_available():
        return None
    return cu_mask_refusal()


def admission_refusal(
    binaries, props, blocks_per_cu=_query.blocks_per_cu
) -> str | None:
    """Why the device cannot run the step's prebuilt code objects, or None. The step is ``CTAS`` persistent CTAs that wait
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


def step_objects_refusal(manifest, tp: int, kv_fp4: bool, props) -> str | None:
    """Why this device cannot run the prebuilt objects of one deployment, or None: an object it loads that addresses
    scratch (``build_gate.elf_refusal``: the target and draft of every width, and the TP's preparation objects), then
    ``admission_refusal`` of the target and draft objects, whose CTAs wait for each other.
    """
    elfs, step = [], []
    for entry in manifest.objects:
        key, launch = entry["build_key"], entry["launch"]
        is_step = key["part"] in ("target", "draft")
        if key["tp"] != tp or (is_step and key["kv_fp4"] != kv_fp4):
            continue
        elf = manifest.code_object(entry)
        elfs.append(elf)
        if is_step:
            step.append(
                (
                    elf,
                    _query.entry_symbol(elf),
                    launch["grid"][0],
                    launch["block"][0],
                    launch["smem_dynamic"],
                    launch["cluster"][0],
                )
            )
    return elf_refusal(elfs) or admission_refusal(step, props)


def format_pair_refusal(kv_dtype, index_dtype, index_layout="natural") -> str | None:
    """Why the prebuilt objects do not cover this KV / index cache format pair, or None. FP4 index cache is served in
    the natural layout only."""
    if index_dtype == "fp4" and index_layout != "natural":
        return f"index cache fp4 ({index_layout} layout): the prebuilt objects are for the natural layout"
    if (kv_dtype, index_dtype) not in SUPPORTED_FORMAT_PAIRS:
        have = ", ".join(f"kv {k} + index {i}" for k, i in SUPPORTED_FORMAT_PAIRS)
        return f"kv cache {kv_dtype} + index cache {index_dtype}: no prebuilt objects for this format pair (have {have})"
    return None


def _shared_checks(atom_config, dims) -> list[tuple[bool, str]]:
    """The conditions every mono model needs, but their arch check (gfx950 only: the per-layer kernels' wave64 code)."""
    checks = common_refusals(
        atom_config,
        dims,
        SUPPORTED_TP,
        # TP8 runs over two 4-GPU hosts; TP4 is one host's, and is not run over more
        fabric_peer_buffers=int(atom_config.tensor_parallel_size) == 8,
    )
    return [
        c for c in checks if not (isinstance(c[1], str) and c[1].startswith("arch "))
    ]


def _step_checks(atom_config) -> list[tuple[bool, str]]:
    """What the step itself asks of the cache formats and the draft."""
    spec = atom_config.speculative_config
    method = None if spec is None else spec.method
    pair_why = format_pair_refusal(
        atom_config.kv_cache_dtype,
        atom_config.index_cache_dtype,
        atom_config.index_cache_layout,
    )
    return [
        (pair_why is None, pair_why),
        (method == "dspark", f"speculative method {method}"),
        (
            spec is None or spec.num_speculative_tokens == SPEC_TOKENS,
            "DSpark block size",
        ),
        # a request's verify is all 6 rows: the confidence schedule and ragged verify give it fewer
        (not atom_config.dspark.confidence_schedule, "DSpark confidence schedule"),
        (not atom_config.dspark.ragged, "DSpark ragged verify"),
    ]


def engram_refusal(atom_config) -> str | None:
    """Why the step's own Engram lookup would have nothing to read, or None."""
    if atom_config.load_dummy:
        return "dummy weights (no Engram tables to look up)"
    if not (envs.ATOM_ENGRAM_UVA and envs.ATOM_ENGRAM_OVERLAP):
        # the lookup reads the history snapshot of the device staging
        return "ATOM_ENGRAM_UVA=0 or ATOM_ENGRAM_OVERLAP=0 (no Engram staging on the device)"
    return None


def config_refusal(atom_config, dims) -> str | None:
    """Why this deployment cannot run the single-launch step, or None."""
    tp_why = _abi.tp_refusal(int(atom_config.tensor_parallel_size))
    checks = (
        [(tp_why is None, tp_why)]
        + _shared_checks(atom_config, dims)
        + [(_abi.available(), f"prebuilt step objects: {_abi.unavailable_reason()}")]
        + _step_checks(atom_config)
    )
    why = first_refusal(checks)
    if why is None:
        try:  # the TP has objects, but maybe none in this KV format (TP8 has none for FP4)
            _abi.format_widths(atom_config.kv_cache_dtype == "fp4")
        except MonoUnsupported as no_widths:
            return str(no_widths)
    # the device last: the deployment's own refusals name the configuration, this one the hardware it is asked to run on
    return why if why is not None else device_refusal()


def keeps_gtt_over_nodes(atom_config) -> bool:
    """Whether a TP group over nodes may run the single-launch step, which a queue eviction can hang: its workers then keep
    host memory no eviction follows from (``registry.gtt_over_nodes``). Asked on each host before its workers start, so
    without the device: a group refused at load for what only the device or another host tells keeps GTT too.
    """
    from aiter.jit.utils.chip_info import get_gfx_runtime

    from atom.models.deepseek_v41.mono.gfx1250 import xnack
    from atom.models.deepseek_v41.mono.kernels.dims import Dims

    return (
        envs.ATOM_MONO_ENABLE
        and get_gfx_runtime() == "gfx1250"
        and _abi.has_format(
            int(atom_config.tensor_parallel_size), atom_config.kv_cache_dtype == "fp4"
        )
        # the step refuses an armed lossless draft (``gfx1250.refusal``); no drafter exists yet, so the switch stands in for
        # it, and a group whose drafter then does not arm runs the step on userptr
        and not envs.ATOM_SPEC_LOSSLESS_SAMPLING
        and engram_refusal(atom_config) is None
        and cu_mask_refusal() is None
        and not xnack.driver_retries_faults()
        and first_refusal(_shared_checks(atom_config, Dims) + _step_checks(atom_config))
        is None
    )
