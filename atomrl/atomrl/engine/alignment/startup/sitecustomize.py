# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Interpreter-start hook for ATOM rollout processes.

Put this directory on PYTHONPATH. Python then imports this module at startup in
the Ray actor and in every EngineCore it spawns. Every run gets the FP8 MoE
weight-sync patch; consistency runs (ATOMRL_CONSISTENT=1) also install the
alignment patches before ATOM imports its attention and scheduler modules.
"""

import os

from atomrl.engine.inference import atom_fp8_moe_sync

atom_fp8_moe_sync.install()

if os.environ.get("ATOMRL_CONSISTENT", "0") == "1":
    from atomrl.engine.alignment import decode_align

    decode_align.install()
