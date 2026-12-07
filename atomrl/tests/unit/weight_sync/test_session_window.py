# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Session leaves the stage-2 window to the readers unless the framework sets one."""

from atomrl.weight_sync.session import Session


def test_session_window_defaults_to_the_readers_choice():
    s = Session(dispatcher=None, n_replicas=1, plan_path="plan.pt")
    assert s.window is None


def test_session_window_is_passed_on_when_set():
    assert Session(None, 1, plan_path="p", window=2).window == 2
    assert Session(None, 1, plan_path="p", window=0).window == 0
