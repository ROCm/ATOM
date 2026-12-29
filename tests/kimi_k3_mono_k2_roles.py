# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2's CTA roles (``kernels.layer`` / ``stages.moe``, FlyDSL modules),
restated for the MLA post stage's placement tests in
tests/models/test_kimi_k3_mono_mla_post.py and cross-checked against the
kernel modules in tests/compile_only/models/test_kimi_k3_mono_mla_post.py."""

from atom.mono.plan.execution import BLOCKS

NA, O0, OTASKS, E0 = 56, 56, 448, 160
G_TASKS, R_TASKS, L_TASKS = 96, 28, 56


def o_tasks(bid):
    """CTA bid's o_proj task count (``layer_stages.o_slot``)."""
    slot = (bid + BLOCKS - O0) % BLOCKS
    return sum(slot + BLOCKS * j < OTASKS for j in range(2))
