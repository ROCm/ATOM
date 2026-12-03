# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The one deployment the single-launch step is written for, and why a deployment cannot run it.

TP4, DSpark with a block of 5 (a verify of 6 rows a request), BF16 KV cache, FP8 index cache, up to 8 requests (48
target rows, 40 draft rows), the 40 target layers and 3 draft stages of DeepSeek-V4.1-Flash.
"""

import os
from pathlib import Path

from atom.models.deepseek_v41.mono.gfx1250.kernels import dims as _dims
from atom.models.deepseek_v41.mono.gfx1250.kernels import layout as _layout
from atom.mono.runtime.deployment import common_refusals, first_refusal

TP = 4
SUPPORTED_TP = (TP,)
SPEC_TOKENS = 5
ROWS_PER_REQ = SPEC_TOKENS + 1  # a request's verify rows: the anchor and its 5 drafts
MAX_REQUESTS = 8
MAX_ROWS = MAX_REQUESTS * ROWS_PER_REQ
NL, NDR = 40, 3  # target layers, draft stages


ARCH = "gfx1250"
WARP = 32  # the kernels' wave32 code (lane masks, DPP row shuffles)
_PCI = Path("/sys/bus/pci/devices")
_KFD = Path("/sys/class/kfd/kfd/topology/nodes")


def _compute_partition(props, pci_root=_PCI) -> str | None:
    """The compute partition the GPU's driver reports ("SPX" = the whole GPU one device), or None when it does not
    say (no sysfs entry: a container without the PCI tree, or a driver without partitions).
    """
    try:
        bdf = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        return (
            Path(pci_root) / bdf / "current_compute_partition"
        ).read_text().strip() or None
    except (AttributeError, OSError, ValueError, TypeError):
        return None


def _asic_revision(props, kfd_root=_KFD) -> int | None:
    """The GPU's ASIC revision (HSA_CAP_ASIC_REVISION, bits 25..22 of its KFD node's ``capability``: 0 = A0, 1 = B0), or
    None when the KFD topology does not say (no KFD tree, no node matching the device's PCI domain and location id).
    """
    try:
        loc = (int(props.pci_bus_id) << 8) | (
            int(props.pci_device_id) << 3
        )  # location_id = bus << 8 | device << 3 | fn
        for node in sorted(Path(kfd_root).glob("*")):
            try:
                kv = dict(
                    ln.split()
                    for ln in (node / "properties").read_text().splitlines()
                    if len(ln.split()) == 2
                )
                if int(kv["location_id"]) == loc and int(kv["domain"]) == int(
                    props.pci_domain_id
                ):
                    return (int(kv["capability"]) >> 22) & 0xF
            except (OSError, KeyError, ValueError):
                continue
    except (AttributeError, OSError, ValueError, TypeError):
        pass
    return None


def resident_ctas(props) -> int:
    """How many of the step's CTAs the device can hold at once: the launch is ``CTAS`` CTAs in clusters of ``CL``, one
    CTA's dynamic LDS is at least ``RKEEP`` (the residual streams kept between the fronts: ``step.build`` adds the stage
    scratch on top, so this count is an upper bound), and every handoff waits for all ``CTAS`` of them.
    """
    lds = int(getattr(props, "shared_memory_per_multiprocessor", 0) or 0)
    # (an LDS figure below one CTA's, or none: the runtime's per-block default or no answer, not the CU's size -- the step
    # was laid out for one CTA a CU and launches with the CU's whole LDS, so that is what is assumed then)
    per_cu = max(1, lds // _layout.RKEEP)
    return (int(props.multi_processor_count) // _dims.CL) * _dims.CL * per_cu


def device_refusal(props=None, pci_root=_PCI, kfd_root=_KFD) -> str | None:
    """Why the device this process runs on cannot hold the single-launch step, or None. The step is ``CTAS`` persistent
    CTAs that wait for each other (``device.handoff``, a device-wide counter): a device that cannot keep all of them
    resident makes every handoff run out its poll (``POLL_TICKS``) and the results are wrong, so such a device takes the
    production path instead. ``props``: ``torch.cuda.get_device_properties`` of the current device (None: that one; no
    GPU: no refusal here)."""
    if props is None:
        import torch

        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = str(props.gcnArchName).split(":")[0]
    # "gfx1250-strict" is how a runtime names an A0 (ASIC revision 0) part; it is let through here so that the resource
    # checks below (CU count, resident CTAs) are what refuse an A0, with their numbers, not a bare arch string
    if arch not in (ARCH, ARCH + "-strict"):
        return f"device arch {arch} ({ARCH} only)"
    # an A0 part (ASIC revision 0) is refused whatever its CU count: the step's B0 code has not been run on one (an A0 that
    # reports 256 CUs would pass the resource checks below); a KFD tree that does not say leaves it to those checks
    if _asic_revision(props, kfd_root) == 0:
        return "device is gfx1250 A0 (ASIC revision 0): single-launch step is built and validated for B0 only"
    # a CU mask in this process's environment: the launch's 16-CTA clusters do not dispatch on a masked device (measured on
    # g21: HSA_CU_MASK = 192 CUs hangs even a kernel with no handoff) -- a refusal of the environment, not a switch
    mask = os.environ.get("HSA_CU_MASK", "").strip()
    if mask:
        return f"HSA_CU_MASK={mask} (a masked device does not dispatch the step's clusters of {_dims.CL})"
    if getattr(props, "warp_size", WARP) != WARP:
        return f"device warp size {props.warp_size} (the kernels are wave{WARP} code)"
    resident = resident_ctas(props)
    if resident < _dims.CTAS:
        return (
            f"device holds {resident} of the step's {_dims.CTAS} CTAs ({props.multi_processor_count} CUs, "
            f"{int(getattr(props, 'shared_memory_per_multiprocessor', 0) or 0)} B LDS a CU, >= {_layout.RKEEP} B a CTA, "
            f"clusters of {_dims.CL}): a device-wide handoff would wait for CTAs that cannot be resident"
        )
    partition = _compute_partition(props, pci_root)
    if partition is not None and partition != "SPX":
        return f"compute partition {partition} (the step takes the whole GPU: SPX)"
    return None


def config_refusal(atom_config, dims) -> str | None:
    """Why this deployment cannot run the single-launch step, or None."""
    spec = atom_config.speculative_config
    method = None if spec is None else spec.method
    # the shared refusals but their arch check (gfx950 only: the per-layer kernels' wave64 code)
    shared = [
        c
        for c in common_refusals(atom_config, dims, SUPPORTED_TP)
        if not (isinstance(c[1], str) and c[1].startswith("arch "))
    ]
    checks = shared + [
        (
            atom_config.kv_cache_dtype == "bf16",
            f"kv cache {atom_config.kv_cache_dtype}",
        ),
        (
            atom_config.index_cache_dtype == "fp8",
            f"index cache {atom_config.index_cache_dtype}",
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
