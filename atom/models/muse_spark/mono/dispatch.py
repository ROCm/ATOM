# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which Muse-Spark-Open forwards take the mono path.

The host runtime is plain Python source under ``atom/models/muse_spark/mono/``; only
its prebuilt GPU code objects (``_muse_mono_rt.abi3.so``) ship as a binary.
This module gates the install on ``ATOM_MONO_ENABLE`` and the platform, then
delegates to ``_dispatch``.
"""

import logging
import platform

from atom.utils import envs

logger = logging.getLogger("atom")


def install_mono_decode(model, atom_config, drafter, *, metadata_builder=None):
    """Install the Muse mono decode wrapper; otherwise return ``model``."""
    if not envs.ATOM_MONO_ENABLE:
        logger.info("Muse mono decode off: ATOM_MONO_ENABLE=0")
        return model
    if platform.machine() != "x86_64":
        logger.info("Muse mono decode off: prebuilt runtime requires x86_64")
        return model
    from atom.models.muse_spark.mono._dispatch import install_mono_decode as _install

    return _install(model, atom_config, drafter, metadata_builder=metadata_builder)
