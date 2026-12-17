# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The ``mailbox`` DCP merge backend (aiter's FlyDSL ``dcp_lse_combine``) is a
configurable backend. When a merge takes it, when it falls back to all-to-all,
and that it merges what all-to-all merges are checked in
tests/compile_only/test_dcp_mailbox_merge.py and, where a step runs on a GPU,
tests/gpu/test_dcp_mailbox_merge.py: `atom.model_ops.dcp_ops` imports Triton."""

from atom.config import DCPConfig


def test_mailbox_is_a_comm_backend():
    assert DCPConfig(comm_backend="mailbox").comm_backend == "mailbox"
