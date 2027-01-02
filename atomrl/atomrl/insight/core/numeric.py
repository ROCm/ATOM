# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The one rule for what counts as a numeric observation."""

from __future__ import annotations

import math
from typing import Any


def number(value: Any) -> bool:
    """Finite numeric observations, excluding booleans."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )
