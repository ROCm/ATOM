# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek V4.1 decode as one kernel launch a step on gfx1250 (TP4 and TP8): the 40 target layers, the DSpark draft's three
stages and the step tail in a single persistent kernel.

Switched like the gfx950 mono decode: on (``ATOM_MONO_ENABLE``, default 1) on a gfx1250 device for the deployment it is
written for (``config.config_refusal``)."""

import logging

import torch

from atom.models.deepseek_v41.mono.gfx1250 import abi, xnack
from atom.models.deepseek_v41.mono.gfx1250.config import (
    config_refusal,
    engram_refusal,
    step_objects_refusal,
)
from atom.models.deepseek_v41.mono.kernels.dims import Dims
from atom.mono.runtime import prebuilt_co
from atom.mono.runtime.consensus import MonoUnsupported, tp_uniform_local_validation
from atom.plugin.prepare import is_sglang, is_vllm
from atom.utils import envs

logger = logging.getLogger("atom")


def enabled() -> bool:
    """``ATOM_MONO_ENABLE`` on a gfx1250 device."""
    if not envs.ATOM_MONO_ENABLE or not torch.cuda.is_available():
        return False
    return (
        torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(
            ":"
        )[0]
        == "gfx1250"
    )


def refusal(atom_config, drafter=None) -> str | None:
    """Why this deployment cannot run the single-launch step, or None."""
    why = config_refusal(atom_config, Dims)
    # Over nodes the switch decides, whether or not the draft armed: the workers'
    # host memory was chosen by it before a drafter existed
    # (``config.keeps_gtt_over_nodes``).
    lossless = (drafter is not None and drafter.lossless is not None) or (
        envs.ATOM_SPEC_LOSSLESS_SAMPLING and atom_config.is_multinode_tp
    )
    if why is None and lossless:
        # The step drafts and verifies inside the kernel, without the q the
        # ratio verify of a step it does not serve would read.
        return "lossless speculative sampling (the kernel's draft publishes no q)"
    return why if why is not None else engram_refusal(atom_config)


def host_refusal(atom_config) -> str | None:
    """Why this host cannot run the deployment's prebuilt objects (its xnack
    mode, its device: ``config.admission_refusal``), or None. Asked once
    ``refusal`` has passed: the manifest is readable."""
    off = xnack.xnack_off_codegen()
    manifest = prebuilt_co.load_manifest(abi.PREBUILT_DIR)
    if not any(
        entry["build_key"].get("xnack_off_codegen") == off for entry in manifest.objects
    ):
        return xnack.REQUIRES
    try:
        return step_objects_refusal(
            manifest,
            int(atom_config.tensor_parallel_size),
            atom_config.kv_cache_dtype == "fp4",
            torch.cuda.get_device_properties(torch.cuda.current_device()),
        )
    except MonoUnsupported as why:  # an object that is missing or damaged
        return str(why)


def single_step_planned(atom_config, drafter=None) -> bool:
    """Whether this deployment runs the single-launch step: everything that can
    refuse it without a KV cache (the deployment, the manifest, the CU mask, the
    host's xnack mode, what its device keeps resident), agreed over the TP ranks (collective). The metadata
    builder takes the answer once, before it lays out the Engram staging, and
    ``install_single_step`` reads it there; a refusal after it is an error
    (``dispatch.refused_after_planning``)."""
    if not enabled():
        return False
    why = refusal(atom_config, drafter) or host_refusal(atom_config)
    if is_vllm() or is_sglang():
        # refused with every rank (``common_refusals``), and a plugin's host need
        # not have set up the TP group the agreement below runs over
        logger.info("V4.1 single-launch step off: %s", why)
        return False
    from aiter.dist.parallel_state import get_tp_group

    group = get_tp_group()
    try:
        tp_uniform_local_validation(
            None if why is None else MonoUnsupported(why),
            group=group.cpu_group,
            world_size=group.world_size,
            context="deployment",
        )
    except MonoUnsupported as refused:
        logger.info("V4.1 single-launch step off: %s", refused)
        return False
    return True
