# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2's MLA post stage (``ATOM_MONO_MLA_POST``) against the FlyDSL kernel
modules: the CTA roles its placement assumes. The plain-Python parts are in
tests/models/test_kimi_k3_mono_mla_post.py."""

from kimi_k3_mono_k2_roles import E0, G_TASKS, L_TASKS, O0, OTASKS, R_TASKS, o_tasks

from atom.models.kimi_k3.mono.kernels import layer as k2
from atom.models.kimi_k3.mono.kernels import layer_stages as k2s
from atom.models.kimi_k3.mono.kernels.stages import moe as k2b
from atom.mono.plan.execution import BLOCKS


def test_placement_constants_match_k2():
    assert (k2s.O0, k2s.OTASKS, k2.E0) == (O0, OTASKS, E0)
    assert (k2b.G_TASKS, k2b.R_TASKS, k2b.L_TASKS) == (G_TASKS, R_TASKS, L_TASKS)
    for b in range(BLOCKS):
        slot = k2s.o_slot(b)
        assert sum(slot + BLOCKS * j < OTASKS for j in range(2)) == o_tasks(b)
