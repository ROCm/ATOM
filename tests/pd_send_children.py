# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Send processes `test_pd_send_process.py` spawns in place of `child_main`."""

import os
import threading
import time

BOUND, DONE, FATAL, STOP = "bound", "done", "fatal", "stop"
UNREAD = "unread"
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


def bound_then_unread_done_then_fatal(spec, from_stage, to_stage):
    """An unread prefix and a release, then a fault once the stage hands over
    anything."""
    to_stage.send((BOUND, "engine"))
    to_stage.send((UNREAD, [("xfer-a", 3)]))
    to_stage.send((DONE, ["xfer-a"]))
    from_stage.recv()
    to_stage.send((FATAL, "write listener exited: OSError('gone')"))
    time.sleep(600)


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


class _Releases:
    """A served connector reporting, for each transfer of a SAVED the stage hands
    over, its unread prefix and then its release, as stage 0's listener does once
    every decode rank asked and released; an empty SAVED ends its listener."""

    engine_id = "engine"
    _listener_error = None

    @classmethod
    def create(cls, state, views, done, slots=(), num_slots=0, unread=None):
        self = cls()
        self._done, self._report_unread = done, unread
        return self

    def serve(self):
        self._stopped = threading.Event()
        listener = threading.Thread(target=self._stopped.wait, daemon=True)
        listener.start()
        return listener

    def cache_saved_prefills(self, entries):
        if not entries:
            self._stopped.set()
        for transfer_id, blocks in entries.items():
            self._report_unread(transfer_id, blocks)
            self._done(transfer_id)


def releasing(spec, from_stage, to_stage):
    """The real `child_main`, serving `_Releases`."""
    import torch

    from atom.kv_transfer.disaggregation.mooncake import send_process

    torch.cuda.set_device = lambda device: None
    send_process._open_views = lambda spec, opened=None: {}
    send_process._open_slot_regions = lambda spec, opened: []
    send_process._connector_class = lambda: _Releases
    send_process.child_main(spec, from_stage, to_stage)


def releasing_to_a_full_head(spec, from_stage, to_stage):
    """`releasing`, every push refused as by a head whose pipe is full."""
    from atom.kv_transfer.disaggregation.mooncake import send_process

    send_process.PPKVStatusPusher.try_send = lambda self, output: False
    releasing(spec, from_stage, to_stage)
