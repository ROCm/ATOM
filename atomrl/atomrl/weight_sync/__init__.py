# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Weight sync from Megatron trainers to rollout engines over ``mori.pull``.

``derive`` probes each framework's loaders and joins the two sides into copies;
``build`` turns them into a cached plan; ``adapters`` hold the per-framework code;
``session`` and ``runtime`` run a sync.
"""
