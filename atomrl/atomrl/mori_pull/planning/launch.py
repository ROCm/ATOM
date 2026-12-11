# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""torchrun launcher for the offline probes."""

from __future__ import annotations

import socket
import subprocess


def free_port() -> int:
    """A TCP port nothing listens on now, so concurrent builds don't share a store."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def torchrun(nproc: int, args: list[str], attempts: int = 5) -> None:
    """``torchrun --nproc-per-node nproc --master-port <free> args``, output passed through.

    free_port() can race with other processes on a busy node (a training run starting
    vLLM next to the build): retried with a new port when the store fails to bind.
    """
    for attempt in range(attempts):
        cmd = [
            "torchrun",
            "--nproc-per-node",
            str(nproc),
            "--master-port",
            str(free_port()),
            *args,
        ]
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        bind_failed = False
        for line in proc.stdout:
            print(line, end="", flush=True)
            bind_failed |= "EADDRINUSE" in line
        if proc.wait() == 0:
            return
        if not bind_failed or attempt == attempts - 1:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
        print(
            f"torchrun store port taken, retrying ({attempt + 1}/{attempts - 1})",
            flush=True,
        )
