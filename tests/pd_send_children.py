# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Send processes `test_pd_send_process.py` spawns in place of `child_main`."""

import os
import time

BOUND, DONE, FATAL, STOP = "bound", "done", "fatal", "stop"
MARKER = "PD_SEND_TEST_MARKER"


def silent(spec, from_stage, to_stage):
    time.sleep(600)


def bound_then_exit(spec, from_stage, to_stage):
    to_stage.send((BOUND, "engine"))
    os._exit(3)


def bound_then_fatal(spec, from_stage, to_stage):
    to_stage.send((BOUND, "engine"))
    to_stage.send((FATAL, "write listener exited: OSError('gone')"))
    time.sleep(600)


def bound_then_done(spec, from_stage, to_stage):
    to_stage.send((BOUND, "engine"))
    to_stage.send((DONE, ["xfer-a"]))
    while from_stage.recv()[0] != STOP:
        pass


def echo(spec, from_stage, to_stage):
    to_stage.send((BOUND, "engine"))
    while True:
        message = from_stage.recv()
        to_stage.send(("echo", message))
        if message[0] == STOP:
            return


def _block(spec, *_):
    with open(os.environ[MARKER], "w") as f:
        f.write(str(os.getpid()))
    time.sleep(600)


def blocked_in_setup(spec, from_stage, to_stage):
    """The real `child_main`, held where it would map the stage's pool."""
    import torch

    from atom.kv_transfer.disaggregation.mooncake import send_process

    torch.cuda.set_device = lambda device: None
    send_process._open_views = _block
    send_process.child_main(spec, from_stage, to_stage)


def stage_with_blocked_child(spec):
    """A stage whose send process never binds."""
    from atom.kv_transfer.disaggregation.mooncake import send_process

    send_process.child_main = blocked_in_setup
    send_process.StageLink(spec)


# ---- the real send process on a CPU host ----

GATE = "PD_SEND_TEST_GATE"


def _gated_transfer(self, request_data):
    """A transfer that holds until the test lets it go: it marks
    ``started-<request>`` in the gate directory, waits for ``go-<request>``,
    marks ``wrote-<request>`` and reports a written transfer."""
    import pathlib

    gate = pathlib.Path(os.environ[GATE])
    name = request_data["request_id"]
    (gate / f"started-{name}").touch()
    deadline = time.monotonic() + 60
    while not (gate / f"go-{name}").exists():
        if time.monotonic() > deadline:
            raise RuntimeError(f"{name} was never let go")
        time.sleep(0.01)
    (gate / f"wrote-{name}").touch()
    self._notify_transfer_result(request_data, success=True)


class _Engine:
    """A Mooncake TransferEngine that registers memory and posts nothing."""

    def initialize(self, *args):
        return 0

    def get_rpc_port(self):
        return 17003

    def batch_register_memory(self, ptrs, sizes):
        return 0


def served_on_cpu(spec, from_stage, to_stage):
    """The real `child_main`, its connector and its write listener on a host
    without a GPU: the stage's pool as host memory, a stub engine, no warm-up
    gathers and `_gated_transfer` for each transfer."""
    import sys

    import torch
    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc
    import atom.kv_transfer.disaggregation.mooncake as package

    sys.modules[mc.__name__] = mc  # the stub is gone; keep this import
    package.mooncake_connector = mc
    from atom.kv_transfer.disaggregation.mooncake import send_process

    torch.cuda.set_device = lambda device: None
    mc.TransferEngine = _Engine
    blocks = spec.state["num_blocks"]
    send_process._open_views = lambda spec, opened: {
        region: torch.zeros(blocks * size, dtype=torch.uint8)
        for region, size in enumerate(spec.state["_per_block_bytes_list"])
    }
    send_process._open_slot_regions = lambda spec, opened: []
    send_process._completed_event = lambda device: None
    make = send_process._connector_class

    def connector_class():
        cls = make()
        cls._warm_gathers = lambda self: None
        cls._execute_transfer = _gated_transfer
        return cls

    send_process._connector_class = connector_class
    send_process.child_main(spec, from_stage, to_stage)
