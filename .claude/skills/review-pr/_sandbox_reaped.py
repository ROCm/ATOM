# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Whether every agent sandbox a phase started is gone: the check run_one.sh makes after
each phase (_sandbox.sh sandbox_reaped), before it reads a byte the agents wrote.

Each sandbox described itself in an info file (bwrap --info-fd: its pid 1 and its pid
namespace). A sandbox is gone when its pid 1 is (ENOENT or ESRCH), or when that pid now
belongs to another pid namespace. A file that does not exist, or that bwrap never wrote
to, describes a sandbox that did not start. Any other answer -- EACCES, an unreadable or
malformed file -- says nothing about whether it runs, so it counts as running.

    python3 _sandbox_reaped.py <info file>...   exit 0 when all are gone, else 1
"""

import errno
import json
import os
import sys

GONE = (errno.ENOENT, errno.ESRCH)


def read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def running(paths, readlink=os.readlink, read=read_text):
    """The info files (each with why) whose sandbox may still run; [] when all are gone.
    `readlink` and `read` (path -> text) answer for /proc and for the files."""
    alive = []
    for path in paths:
        try:
            text = read(path)
        except FileNotFoundError:
            continue
        except OSError as exc:
            alive.append(f"{path} ({exc.strerror})")
            continue
        if not text.strip():
            continue
        try:
            info = json.loads(text)
            pid, ns = int(info["child-pid"]), int(info["pid-namespace"])
        except (ValueError, KeyError, TypeError):
            alive.append(f"{path} (not bwrap's info)")
            continue
        try:
            seen = readlink(f"/proc/{pid}/ns/pid")
        except OSError as exc:
            if exc.errno not in GONE:
                alive.append(f"{path} ({exc.strerror})")
            continue
        if seen == f"pid:[{ns}]":
            alive.append(path)
    return alive


def main(argv):
    alive = running(argv)
    if alive:
        print("sandbox still running or unknown: " + ", ".join(alive), file=sys.stderr)
    return 1 if alive else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
