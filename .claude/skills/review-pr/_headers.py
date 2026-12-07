# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every Python, shell, YAML and shebang script a branch adds (since HEAD's merge base
with <base ref>, renames not detected) begins, after its shebang, with the three-line
header CLAUDE.md names. Files are read as HEAD's blobs; a symbolic link or a submodule is
no file. A git that cannot name the base fails the check (selftest.sh runs it).

    python3 _headers.py <repository top> <base ref>    exit 0 when every one has it
"""

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _panel
import _scope

HEADER = [
    "# SPDX-License-Identifier: MIT",
    "# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.",
    "# Copyright (c) 2026 ATOM Project Contributors",
]
COMMENTED = {".py", ".sh", ".yaml", ".yml"}


def added(top, base_ref):
    """The paths HEAD adds since its merge base with `base_ref`: added (A), or of another
    type there (T: a link made a file; main() drops the reverse, which is no blob)."""
    base = _panel.git(top, "merge-base", "HEAD", base_ref).decode().strip()
    out = _panel.git(
        top,
        "diff-tree",
        "-r",
        "-z",
        "--name-only",
        "--no-renames",
        "--no-relative",
        "--diff-filter=AT",
        base,
        "HEAD",
    )
    return [os.fsdecode(name) for name in out.split(b"\0") if name]


def lacks_header(name, data):
    """True when the file `name`, whose bytes are `data`, is Python, shell, YAML or a
    shebang script and does not begin with HEADER."""
    head = data[:4096].decode(errors="replace").splitlines()
    shebang = bool(head) and head[0].startswith("#!")
    suffix = pathlib.PurePosixPath(name).suffix
    if suffix not in COMMENTED and not (suffix == "" and shebang):
        return False
    return head[int(shebang) : int(shebang) + 3] != HEADER


def main(argv):
    if len(argv) != 2:
        print("usage: _headers.py <repository top> <base ref>", file=sys.stderr)
        return 2
    top, base_ref = pathlib.Path(argv[0]), argv[1]
    try:
        files = {}
        for name in added(top, base_ref):
            data = _scope.blob(top, "HEAD", name)
            if data is not None:
                files[name] = data
    except (_panel.GitError, _scope.ScopeError) as exc:
        print(exc)
        return 1
    bad = [name for name, data in files.items() if lacks_header(name, data)]
    for name in bad:
        print(f"{name}: no MIT header")
    print(f"{len(files)} added")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
