# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Train-inference logprob alignment for ATOM rollout (ATOMRL_CONSISTENT=1).

``decode_align`` patches ATOM and aiter at import time in the rollout
processes; the replica manager puts ``startup/`` on PYTHONPATH only for
consistency runs. ``qlen1_kernels`` holds the q_len=1 attention both the
rollout and the packed trainer run.
"""
