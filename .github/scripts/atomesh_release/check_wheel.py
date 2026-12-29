#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What an atomesh wheel has to be before it is published.

It is installed into other projects' images (vLLM's, SGLang's), where it must
change nothing but itself and run beside whatever Python is there. So it holds
one executable and its licenses, names no dependency, is tagged py3-none, and
the executable asks the system for nothing beyond the C runtime -- no
libpython -- and glibc symbols no newer than its manylinux tag.

    check_wheel.py --version 0.2.0 dist/atomesh-*.whl

prints `<sha256>  <wheel>` for each wheel that passes, as `sha256sum` would,
and every way a wheel fails.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from email.parser import Parser
from pathlib import Path

# The C runtime, which every manylinux system has. libstdc++ is not here: the
# executable does not need it, and a build that starts to is worth a look.
C_RUNTIME = frozenset(
    {
        "libc.so.6",
        "libm.so.6",
        "libgcc_s.so.1",
        "libpthread.so.0",
        "libdl.so.2",
        "librt.so.1",
        "ld-linux-x86-64.so.2",
    }
)
_WHEEL_NAME = re.compile(
    r"atomesh-(?P<version>[^-]+)-py3-none-manylinux_(?P<glibc>\d+_\d+)_x86_64\.whl"
)


@dataclass(frozen=True)
class ElfFacts:
    needed: frozenset[str]
    run_paths: tuple[str, ...]
    glibc: tuple[int, ...]  # the newest glibc symbol version it asks for


def elf_facts(executable: Path) -> ElfFacts:
    """What the dynamic linker is asked for, read with binutils' readelf."""
    text = subprocess.run(
        ["readelf", "--dynamic", "--version-info", "--wide", str(executable)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    versions = [
        tuple(int(part) for part in version.split("."))
        for version in re.findall(r"Name: GLIBC_([0-9.]+)", text)
    ]
    return ElfFacts(
        needed=frozenset(
            re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", text)
        ),
        run_paths=tuple(
            re.findall(
                r"\((?:RPATH|RUNPATH)\)\s+Library r(?:un)?path: \[([^\]]*)\]", text
            )
        ),
        glibc=max(versions, default=(0,)),
    )


def problems(wheel: Path, version: str, commit: str | None = None) -> list[str]:
    """Every way `wheel` is not a publishable atomesh wheel of `version`."""
    name = _WHEEL_NAME.fullmatch(wheel.name)
    if name is None:
        return ["not named atomesh-<version>-py3-none-manylinux_<glibc>_x86_64.whl"]
    found = []
    if name["version"] != version:
        found.append(f"is version {name['version']}, not {version}")
    tag = f"py3-none-manylinux_{name['glibc']}_x86_64"
    dist_info = f"atomesh-{name['version']}.dist-info"
    executable = f"atomesh-{name['version']}.data/scripts/atomesh"

    with zipfile.ZipFile(wheel) as archive:
        files = {info.filename for info in archive.infolist() if not info.is_dir()}
        expected = {
            executable,
            f"{dist_info}/METADATA",
            f"{dist_info}/WHEEL",
            f"{dist_info}/RECORD",
            f"{dist_info}/licenses/LICENSE",
            f"{dist_info}/licenses/NOTICE",
        }
        for missing in sorted(expected - files):
            found.append(f"lacks {missing}")
        # maturin adds the build's bill of materials, and nothing else belongs.
        for extra in sorted(files - expected):
            if not extra.startswith(f"{dist_info}/sboms/"):
                found.append(f"carries {extra}, which installing would write")
        if not expected <= files:
            return found

        metadata = Parser().parsestr(archive.read(f"{dist_info}/METADATA").decode())
        if metadata["Name"] != "atomesh" or metadata["Version"] != name["version"]:
            found.append(f"METADATA names {metadata['Name']} {metadata['Version']}")
        for field in ("Requires-Dist", "Provides-Extra"):
            for value in metadata.get_all(field, []):
                found.append(
                    f"METADATA has {field}: {value}; installing it could change "
                    "another package"
                )
        if commit and not any(
            commit in url for url in metadata.get_all("Project-URL", [])
        ):
            found.append(f"METADATA does not name the commit {commit}")

        tags = re.findall(
            r"^Tag: (.+)$", archive.read(f"{dist_info}/WHEEL").decode(), re.MULTILINE
        )
        if tags != [tag]:
            found.append(f"WHEEL is tagged {tags}, not [{tag!r}]")

        with tempfile.TemporaryDirectory() as scratch:
            facts = elf_facts(Path(archive.extract(executable, scratch)))

    for library in sorted(facts.needed - C_RUNTIME):
        if library.startswith("libpython"):
            found.append(
                f"the executable links {library}: it was built with the `python` "
                "feature and runs only beside that one CPython"
            )
        else:
            found.append(f"the executable needs {library}")
    for path in facts.run_paths:
        found.append(f"the executable has a run path, {path!r}")
    allowed = tuple(int(part) for part in name["glibc"].split("_"))
    if facts.glibc > allowed:
        newest = ".".join(str(part) for part in facts.glibc)
        found.append(f"the executable needs GLIBC_{newest}, newer than its tag")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True)
    parser.add_argument("--commit", help="the commit METADATA must name")
    parser.add_argument("wheels", nargs="+", type=Path)
    args = parser.parse_args(argv)
    failed = False
    for wheel in args.wheels:
        found = problems(wheel, args.version, args.commit)
        for problem in found:
            print(f"::error::{wheel.name}: {problem}", file=sys.stderr)
        failed = failed or bool(found)
        if not found:
            print(f"{hashlib.sha256(wheel.read_bytes()).hexdigest()}  {wheel.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
