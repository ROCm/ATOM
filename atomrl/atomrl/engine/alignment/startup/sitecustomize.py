# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Interpreter-start hook for ATOM rollout processes in consistency runs.

Put this directory on PYTHONPATH. Python then imports this module at startup in
the Ray actor and in every EngineCore it spawns, which installs the alignment
patches before ATOM imports its attention and scheduler modules.
"""

from atomrl.engine.alignment import decode_align

decode_align.install()
