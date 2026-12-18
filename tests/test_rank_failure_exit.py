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
import subprocess
import sys
import textwrap

import pytest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

# `AsyncIOProc` as a rank's process runs it, around a runner whose teardown
# waits for the other ranks as `ModelRunner.exit` does, and they never come.
# argv[1]: "build" (the runner's constructor raises), "call" (its first call
# raises), "told to exit" (the call raises after the teardown has run, as it
# does where SIGTERM lands in the middle of a call).
_CHILD = textwrap.dedent("""
    import sys, threading, types
    from unittest import mock
    sys.path.insert(0, {tests_dir!r})
    from aiter_stub import stubbed_aiter
    with stubbed_aiter():
        from atom.model_engine import async_proc
    from atom.utils import init_exit_handler

    failure = sys.argv[1]

    class Runner:
        label = "Runner"

        def __init__(self, rank, config):
            init_exit_handler(self)
            if failure == "build":
                raise OSError(5, "Input/output error")

        def step(self):
            raise OSError(5, "Input/output error")

        def exit(self):
            if self.still_running:
                self.still_running = False
                threading.Event().wait()

    def get_func(worker):
        if failure == "told to exit":
            worker.still_running = False
            for runner in worker.runners:
                runner.still_running = False
        return "step", ()

    config = types.SimpleNamespace(
        master_addr="127.0.0.1", port=0, mono_poll_sleep_units=None
    )
    stand_ins = dict(
        MessageQueue=mock.Mock(),
        PushSender=mock.Mock(),
        numa_bind_to_node=mock.Mock(),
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
        async_proc.AsyncIOProc(
            "rank", None, 0, "Runner", 1, None, None, config, rpc_output_addr=""
        )
    """)


def _rank_process(
    failure: str, timeout: float = 10, start_timeout: float = 300
) -> tuple[int, str]:
    """The exit code and the output of a rank's process that fails as
    `failure` says; it has `timeout` from its "ready" line to end, so a slow
    torch import is not taken for the hang."""
    proc = subprocess.Popen(
        [sys.executable, "-c", _CHILD.format(tests_dir=TESTS_DIR), failure],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout, selectors.EVENT_READ)
            started = sel.select(start_timeout)
        assert started, f"the rank did not start within {start_timeout}s"
        try:
            output, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            pytest.fail(f"the rank's process had not ended {timeout}s after it failed")
        return proc.returncode, output
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.parametrize("failure", ["build", "call"])
def test_a_rank_that_fails_alone_ends_its_process(failure):
    exitcode, output = _rank_process(failure)
    assert exitcode == 1
    # The failure is in the log, with the rank that had it.
    assert "AsyncIOProc(rank): failed on this rank alone" in output
    assert "Input/output error" in output


def test_a_rank_told_to_exit_is_not_one_that_failed_alone():
    """SIGTERM runs the teardown inside whatever call it interrupts, and that
    call may then raise: a shutdown, which the log must not call a failure."""
    exitcode, output = _rank_process("told to exit")
    assert exitcode == 1
    assert "Input/output error" in output
    assert "failed on this rank alone" not in output
