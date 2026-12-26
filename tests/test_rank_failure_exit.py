# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A rank that fails alone ends its process.

`AsyncIOProcManager.monitor_procs` stops the launch once a rank's process has
ended, and learns of a rank's failure no other way. A rank whose runner fails
to build, or whose call raises, used to leave the failure to the interpreter's
exit, which first runs the runner's teardown: `destroy_dist_env()` waits there
for the other ranks, and they are not tearing down. The process stayed, the
other ranks waited for it in their next collective, and the server neither
came up nor stopped.
"""

import os
import selectors
import signal
import subprocess
import sys
import textwrap
import time

import pytest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

# What the rank's process does, argv[1] of `_CHILD`. A rank that fails alone:
# its runner's constructor raises, or its first call does (with the process's
# output going nowhere, for the last one).
ALONE = ("build", "call", "call, its output unwritable")
# A rank that is told to exit, and whose teardown has run by the time the
# exception is raised: SIGTERM in the middle of the build or of a call, which
# then raises as code does whose model the teardown has freed; and the `exit`
# call, whose teardown raises a close error at its end.
TOLD_TO_EXIT = ("SIGTERM in the build", "SIGTERM in a call", "exit call")
# The line the child prints once SIGTERM can be sent to it.
INTERRUPTIBLE = "interruptible"

# `AsyncIOProc` as a rank's process runs it, around a runner that registers
# its exit handler in its constructor as `ModelRunner` does. Its teardown
# waits for the other ranks as `ModelRunner.exit` does: they never come where
# the rank fails alone, and are there where every rank was told to exit.
_CHILD = textwrap.dedent("""
    import os, sys, threading, time, types
    from unittest import mock
    sys.path.insert(0, {tests_dir!r})
    from aiter_stub import stubbed_aiter
    with stubbed_aiter():
        from atom.model_engine import async_proc

    failure = sys.argv[1]

    def interrupted(runner):
        print({interruptible!r}, flush=True)
        while runner.still_running:  # until SIGTERM's handler has torn it down
            time.sleep(0.01)
        raise OSError(5, "Input/output error")

    class Runner:
        label = "Runner"

        def __init__(self, rank, config):
            async_proc.init_exit_handler(self)
            if failure == "build":
                raise OSError(5, "Input/output error")
            if failure == "SIGTERM in the build":
                interrupted(self)

        def step(self):
            if failure == "SIGTERM in a call":
                interrupted(self)
            raise OSError(5, "Input/output error")

        def exit(self):
            if not self.still_running:
                return
            self.still_running = False
            if failure in {alone!r}:
                threading.Event().wait()
            if failure == "exit call":
                raise RuntimeError("close failed")

    def get_func(worker):
        return ("exit" if failure == "exit call" else "step"), ()

    config = types.SimpleNamespace(
        master_addr="127.0.0.1", port=0, mono_poll_sleep_units=None
    )
    stand_ins = dict(
        MessageQueue=mock.Mock(),
        PushSender=mock.Mock(),
        numa_bind_to_node=mock.Mock(),
        cap_worker_threads=mock.Mock(),
        local_device_index=mock.Mock(return_value=0),
        worker_process_name=mock.Mock(return_value="rank"),
        set_process_title=mock.Mock(),
        setup_model_runner_process=mock.Mock(),
        quick_reduce_int4=mock.Mock(return_value=False),
        fly_ar_pull_default=mock.Mock(return_value=False),
        resolve_obj_by_qualname=mock.Mock(return_value=Runner),
    )
    with (
        mock.patch.multiple(async_proc, **stand_ins),
        mock.patch.object(async_proc.AsyncIOProc, "get_func", get_func),
    ):
        print("ready", flush=True)
        if failure.endswith("its output unwritable"):
            # A pipe whose reader has gone, as a `| tee` that died leaves it.
            read_end, write_end = os.pipe()
            os.close(read_end)
            os.dup2(write_end, 1)
            os.dup2(write_end, 2)
        async_proc.AsyncIOProc(
            "rank", None, 0, "Runner", 1, None, None, config, rpc_output_addr=""
        )
    """)


def _output_through(proc, line: str, timeout: float, output: bytes = b"") -> bytes:
    """`output`, read on from the child's pipe until it holds `line`."""
    deadline = time.monotonic() + timeout
    with selectors.DefaultSelector() as sel:
        sel.register(proc.stdout, selectors.EVENT_READ)
        while f"{line}\n".encode() not in output:
            assert sel.select(max(deadline - time.monotonic(), 0)), (
                f"no {line!r} line from the rank within {timeout}s:\n"
                f"{output.decode(errors='replace')}"
            )
            read = os.read(proc.stdout.fileno(), 1 << 16)
            assert read, (
                f"the rank ended before its {line!r} line:\n"
                f"{output.decode(errors='replace')}"
            )
            output += read
    return output


def _rank_process(
    failure: str, timeout: float = 10, start_timeout: float = 300
) -> tuple[int, str]:
    """The exit code and the output of a rank's process that does what
    `failure` says. It has `timeout` to end, counted from its "ready" line
    (from the SIGTERM sent to it, where `failure` has one), so a slow torch
    import is not taken for the hang."""
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _CHILD.format(
                tests_dir=TESTS_DIR, interruptible=INTERRUPTIBLE, alone=ALONE
            ),
            failure,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        output = _output_through(proc, "ready", start_timeout)
        if failure.startswith("SIGTERM"):
            output = _output_through(proc, INTERRUPTIBLE, timeout, output)
            proc.send_signal(signal.SIGTERM)
        try:
            rest, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            pytest.fail(f"the rank's process had not ended {timeout}s after it failed")
        return proc.returncode, (output + rest).decode(errors="replace")
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.parametrize("failure", ALONE)
def test_a_rank_that_fails_alone_ends_its_process(failure):
    exitcode, output = _rank_process(failure)
    assert exitcode == 1
    if failure.endswith("its output unwritable"):
        return  # the report went nowhere; the process still had to end
    # The failure is in the log, with the rank that had it.
    assert "AsyncIOProc(rank): failed, exiting without teardown" in output
    assert "Input/output error" in output


@pytest.mark.parametrize("failure", TOLD_TO_EXIT)
def test_a_rank_told_to_exit_is_not_one_that_failed_alone(failure):
    """A shutdown runs the teardown inside the build or the call it reaches,
    and what was running may then raise: the exception is raised as it always
    was, and the log does not call the rank one that failed."""
    exitcode, output = _rank_process(failure)
    assert exitcode == 1
    assert "Traceback" in output
    assert ("close failed" if failure == "exit call" else "Input/output error") in (
        output
    )
    assert "exiting without teardown" not in output
