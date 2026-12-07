# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every Python (.py), shell (.sh), YAML (.yaml, .yml) and shebang script (no extension,
first line #!) a branch adds begins with the three-line header CLAUDE.md names, after its
shebang; no other file is read (Markdown carries none in this repository). The added files are git's
own list (-z), against HEAD's merge base with <base ref>; a branch that adds none passes,
and a git that cannot name that base or that list fails the check (a shallow clone has
no merge base).

    python3 _headers.py <repository top> <base ref>    exit 0 when every one has it
"""

import os
import pathlib
import subprocess
import sys

HEADER = [
    "# SPDX-License-Identifier: MIT",
    "# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.",
    "# Copyright (c) 2026 ATOM Project Contributors",
]
COMMENTED = {".py", ".sh", ".yaml", ".yml"}


def git(top, *args):
    """git's stdout for `args` in `top`; CalledProcessError when git fails."""
    argv = ["git", "-C", str(top), *args]
    return subprocess.run(argv, capture_output=True, check=True).stdout


def added(top, base_ref):
    """The paths HEAD adds since its merge base with `base_ref`, as git lists them."""
    base = git(top, "merge-base", "HEAD", base_ref).decode().strip()
    out = git(top, "diff", "-z", "--name-only", "--diff-filter=A", base, "HEAD")
    return [os.fsdecode(name) for name in out.split(b"\0") if name]


def lacks_header(path):
    """True when `path` is Python, shell, YAML or a shebang script and does not begin
    with HEADER."""
    head = path.read_bytes()[:4096].decode(errors="replace").splitlines()
    shebang = bool(head) and head[0].startswith("#!")
    if path.suffix not in COMMENTED and not (path.suffix == "" and shebang):
        return False
    return head[int(shebang) : int(shebang) + 3] != HEADER


def main(argv):
    if len(argv) != 2:
        print("usage: _headers.py <repository top> <base ref>", file=sys.stderr)
        return 2
    top, base_ref = pathlib.Path(argv[0]), argv[1]
    try:
        names = added(top, base_ref)
    except subprocess.CalledProcessError as exc:
        err = exc.stderr.decode(errors="replace").strip()
        print(f"git {exc.cmd[3]} failed (exit {exc.returncode}): {err}")
        return 1
    bad = [name for name in names if lacks_header(top / name)]
    for name in bad:
        print(f"{name}: no MIT header")
    print(f"{len(names)} added")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
