# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every Python (.py), shell (.sh), YAML (.yaml, .yml) and shebang script (no extension,
first line #!) a branch adds begins with the three-line header CLAUDE.md names, after its
shebang; no other file is read (Markdown carries none in this repository). The added
files are git's own list (diff-tree -z, A and T: a path made a file from a link or a
submodule is a file added; a file made a link or a submodule is none, read or counted),
against HEAD's merge base with <base ref>, with no rename
or copy detection (`--no-renames`: a file moved and edited is added), under _panel.git's
neutral config; each is read as HEAD's blob, never the worktree's copy, and a symbolic
link or a submodule is no file to read. A branch that adds none passes, and a git that
cannot name that base or that list fails the check (a shallow clone has no merge base).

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
    """The paths HEAD adds since its merge base with `base_ref`, as git's plumbing lists
    them: added (A), or of another type there (T: a link or submodule made a file, whose
    blob lacks_header reads; the reverse is no file to read)."""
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
    """True when the file `name`, whose bytes are `data` (None: no regular file), is
    Python, shell, YAML or a shebang script and does not begin with HEADER."""
    if data is None:
        return False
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
        # Only a path HEAD holds as a regular file is a file added; a link or a
        # submodule git lists as T there is none, read or counted.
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
