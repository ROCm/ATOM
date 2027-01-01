# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Standalone shell supervisor run by Python inside the Linux task container."""

import ctypes
import os
import select
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

PR_SET_CHILD_SUBREAPER = 36


def reap_children(children):
    # Orphans, including children that started new sessions, are reparented
    # here. Discover each new generation after its parents die. Only ECHILD
    # confirms completion, since /proc can omit children during a concurrent exit.
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid:
            continue
        for child in children.read_text().split():
            with suppress(ProcessLookupError):
                os.kill(int(child), signal.SIGKILL)
        time.sleep(0.01)
    raise RuntimeError("task processes still running")


def read_until_exit(proc, deadline, limit, output):
    # The shell can finish while a background child still owns the pipe.
    # Conversely, closing stdout does not mean the shell has finished.
    while proc.poll() is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        if not select.select([proc.stdout], [], [], min(remaining, 0.05))[0]:
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            return proc.wait(timeout=max(0, deadline - time.monotonic()))
        output.extend(chunk[: limit - len(output)])
    return proc.returncode


def main(deadline, command, limit):
    children = Path(f"/proc/self/task/{os.getpid()}/children")
    # PR_SET_CHILD_SUBREAPER applies only to this command's descendants.
    if (
        not children.is_file()
        or ctypes.CDLL(None).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0
    ):
        raise RuntimeError("Linux child subreaper support required")

    output = bytearray()
    if time.monotonic() >= deadline:
        sys.stdout.buffer.write(b"\ntimeout")
        return
    proc = subprocess.Popen(
        ["bash", "-c", command],
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        code = read_until_exit(proc, deadline, limit, output)
        status = str(code if code >= 0 else 128 - code)
    except (TimeoutError, subprocess.TimeoutExpired):
        status = "timeout"
    finally:
        with proc.stdout:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=3)
            reap_children(children)
            # The shell may have exited before the last buffered bytes were read.
            os.set_blocking(proc.stdout.fileno(), False)
            output.extend(proc.stdout.read(limit - len(output)) or b"")
    # Only publish a result after cleanup. Real shell exit codes, including
    # 124 and 137, must never be mistaken for a timeout.
    sys.stdout.buffer.write(output + b"\n" + status.encode())


if __name__ == "__main__":
    main(float(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
