# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""AtomRL Insight: RL observability and performance analysis.

AtomRL execution code imports only :mod:`atomrl.insight.api`. The ``core``
package is plugin-independent, ``plugins`` holds every backend-specific
implementation, and ``integration`` is the only Insight code that imports
AtomRL. ``api`` and ``core`` use the standard library only.
"""
