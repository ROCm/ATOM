#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The version, tag and kind of an atomesh wheel build.

atomesh is released beside ATOM, under tags of its own: `atomesh-v<version>`.

  release   the version in atom/mesh/Cargo.toml, `0.2.0`
  dev       that version's `.dev<the commit's minute, UTC>`,
            `0.2.0.dev202612070701`: one commit has one version, a later
            commit a later one, and every one of them sorts before `0.2.0`
  none      a dev version; nothing is published

Both are public PEP 440 versions, with no local segment (`+g<sha>`), so the
same files can go to a package index. The commit is in the wheel's metadata
and in `atomesh --version` instead.

A published version is never published again: a release whose tag exists is
refused, and so is a dev build of a version that is already released, which
would sort before it (bump Cargo.toml after a release).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import tomllib

TAG_PREFIX = "atomesh-v"
RELEASE_TYPES = ("none", "dev", "release")
_BASE_VERSION = re.compile(r"\d+\.\d+\.\d+")


class VersionError(ValueError):
    """The build cannot be given a version."""


@dataclass(frozen=True)
class Release:
    version: str
    tag: str
    prerelease: bool
    publish: bool


def cargo_version(cargo_toml: Path) -> str:
    """The crate's version, which must be a plain X.Y.Z."""
    version = tomllib.loads(cargo_toml.read_text(encoding="utf-8"))["package"][
        "version"
    ]
    if not _BASE_VERSION.fullmatch(version):
        raise VersionError(
            f"{cargo_toml}: version {version!r} is not X.Y.Z; a pre-release is "
            "named by the build, not by Cargo.toml"
        )
    return version


def dev_number(commit_epoch: int) -> str:
    """The commit's time to the minute, in UTC."""
    return time.strftime("%Y%m%d%H%M", time.gmtime(commit_epoch))


def resolve(
    release_type: str, base: str, commit_epoch: int, existing_tags: set[str]
) -> Release:
    if release_type not in RELEASE_TYPES:
        raise VersionError(
            f"release_type {release_type!r} is not one of {RELEASE_TYPES}"
        )
    released = f"{TAG_PREFIX}{base}" in existing_tags
    if release_type == "release":
        version = base
    else:
        version = f"{base}.dev{dev_number(commit_epoch)}"
    tag = f"{TAG_PREFIX}{version}"
    if release_type == "release" and released:
        raise VersionError(
            f"{tag} is already released. Bump the version in "
            "atom/mesh/Cargo.toml; a published wheel is never replaced"
        )
    if release_type == "dev":
        if released:
            raise VersionError(
                f"{base} is already released ({TAG_PREFIX}{base}), and {version} "
                "sorts before it. Bump the version in atom/mesh/Cargo.toml"
            )
        if tag in existing_tags:
            raise VersionError(
                f"{tag} is already published; this commit has this one version"
            )
    return Release(
        version=version,
        tag=tag,
        prerelease=release_type != "release",
        publish=release_type != "none",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--release-type", required=True, choices=RELEASE_TYPES)
    parser.add_argument("--cargo-toml", required=True, type=Path)
    parser.add_argument(
        "--commit-epoch",
        required=True,
        type=int,
        help="the built commit's committer time (git log -1 --format=%%ct)",
    )
    parser.add_argument(
        "--tags-file",
        required=True,
        type=Path,
        help="the repository's atomesh-v* tags, one a line",
    )
    args = parser.parse_args(argv)
    tags = set(args.tags_file.read_text(encoding="utf-8").split())
    try:
        release = resolve(
            args.release_type, cargo_version(args.cargo_toml), args.commit_epoch, tags
        )
    except VersionError as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1
    # The lines a workflow step appends to $GITHUB_OUTPUT.
    print(f"version={release.version}")
    print(f"tag={release.tag}")
    print(f"prerelease={str(release.prerelease).lower()}")
    print(f"publish={str(release.publish).lower()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
