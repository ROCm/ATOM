# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from atom.model_engine.per_request_state import register_state_provider
from atom.spec_decode import draft_window as _window

# A draft keeping its window as per-request state holds state of its own, which
# a prefill from a fresh slot rebuilds: the ring holds only trailing positions.
register_state_provider(
    lambda config: _window.draft_window(config) is not None,
    rebuild=_window.state_rebuild,
)
