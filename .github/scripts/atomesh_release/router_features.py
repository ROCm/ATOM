#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The cargo features of the atomesh wheel's build.

The wheel is the router: every default feature of atom/mesh but `python`, the
token bridge to a Python-owned engine, whose pyo3 links libpython into the
executable. Without it the executable runs beside any Python, or none.

    cargo build --no-default-features --features "$(router_features.py Cargo.toml)"

The list is read from the manifest, so a feature added to the defaults is in
the wheel without anything here changing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import tomllib

BRIDGE_FEATURE = "python"


class FeatureError(ValueError):
    """The manifest cannot be built as the router alone."""


def router_features(cargo_toml: Path) -> list[str]:
    features = tomllib.loads(cargo_toml.read_text(encoding="utf-8")).get("features", {})
    default = features.get("default", [])
    if BRIDGE_FEATURE not in features or BRIDGE_FEATURE not in default:
        raise FeatureError(
            f"{cargo_toml}: no default `{BRIDGE_FEATURE}` feature to leave out. "
            "This commit predates the router-only build; its executable links "
            "libpython and cannot be the atomesh wheel"
        )
    return [feature for feature in default if feature != BRIDGE_FEATURE]


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 1:
        print("usage: router_features.py <atom/mesh/Cargo.toml>", file=sys.stderr)
        return 2
    try:
        print(",".join(router_features(Path(arguments[0]))))
    except FeatureError as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
