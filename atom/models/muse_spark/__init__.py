# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse-Spark-Open: the model (``model``), its kernel/attention modules, and the
fused per-layer decode path (``mono``).

Code that patches module globals (plugins, tests) must patch
``atom.models.muse_spark.model``: the classes resolve their globals there, not
on this package.

The names below resolve on first access, so importing a GPU-free submodule
(``math_ops``, ``mono.config``) does not import the model and AITER.
"""

import importlib

__all__ = [
    "MuseRMSNorm",
    "MuseResidualGate",
    "MuseRouter",
    "MuseSparkAttention",
    "MuseSparkDecoderLayer",
    "MuseSparkForConditionalGeneration",
    "MuseSparkLMHead",
    "MuseSparkMoE",
    "MuseSparkTextModel",
]


def __getattr__(name):
    if name in __all__:
        return getattr(importlib.import_module(f"{__name__}.model"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
