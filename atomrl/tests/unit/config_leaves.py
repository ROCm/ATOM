# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The leaves of a parsed YAML config by dotted path, for tests that compare
two example configs leaf by leaf."""

from __future__ import annotations


def leaves(node, prefix: str = "") -> dict[str, object]:
    if not isinstance(node, dict):
        return {prefix[:-1]: node}
    out: dict[str, object] = {}
    for key, value in node.items():
        out.update(leaves(value, f"{prefix}{key}."))
    return out
