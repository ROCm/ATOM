# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Send processes the send-process tests spawn in place of `child_main`."""

import os
import sys
import threading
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


class Gone(BaseException):
    """What ends a notifier's loop: not a failed send, which costs one message."""


class _NotifierFails:
    """A served connector: its listener stays up, its notifier's loop dies, naming
    the GIL switch interval and the ATOM_PD_SEND_CHILD_ENV value it runs with."""

    engine_id = "engine"
    _listener_error = None

    @classmethod
    def create(cls, state, views, done, slots=(), num_slots=0):
        return cls()

    def serve(self):
        from atom.kv_transfer.disaggregation.mooncake.send_process import Notifier

        def gone(addr, parts, repeat=1):
            child_env = os.environ.get("ATOM_TEST_PD_SEND_CHILD")
            raise Gone(
                f"switch interval {sys.getswitchinterval()}, child env {child_env}"
            )

        self._notifier = Notifier(gone)
        self._notifier.put("tcp://decode:1", [b"write_ack"])
        listener = threading.Thread(target=time.sleep, args=(600,), daemon=True)
        listener.start()
        return listener


def with_a_failing_notifier(spec, from_stage, to_stage):
    """The real `child_main`, serving `_NotifierFails`."""
    import torch

    from atom.kv_transfer.disaggregation.mooncake import send_process

    torch.cuda.set_device = lambda device: None
    send_process._open_views = lambda spec, opened=None: {}
    send_process._open_slot_regions = lambda spec, opened: []
    send_process._connector_class = lambda: _NotifierFails
    send_process.child_main(spec, from_stage, to_stage)


class _NotifiesOverZmq:
    """A served connector whose notifier sends one write-done on a DEALER set up as
    `MooncakeConnector._send_on_socket` sets it, to `state["addr"]`, still unheard."""

    engine_id = "engine"
    _listener_error = None

    @classmethod
    def create(cls, state, views, done, slots=(), num_slots=0):
        self = cls()
        self.addr = state["addr"]
        return self

    def serve(self):
        import zmq

        from atom.kv_transfer.disaggregation.mooncake.send_process import Notifier

        self.zmq_context = zmq.Context()

        def send(addr, parts, repeat=1):
            sock = self.zmq_context.socket(zmq.DEALER)
            sock.setsockopt(zmq.LINGER, 5000)
            sock.setsockopt(zmq.SNDHWM, 0)
            sock.connect(addr)
            sock.send_multipart(parts)

        self._notifier = Notifier(send)
        self._notifier.put(self.addr, [b"write_done"])
        listener = threading.Thread(target=time.sleep, args=(600,), daemon=True)
        listener.start()
        return listener


def notifying_over_zmq(spec, from_stage, to_stage):
    """The real `child_main`, serving `_NotifiesOverZmq`."""
    import torch

    from atom.kv_transfer.disaggregation.mooncake import send_process

    torch.cuda.set_device = lambda device: None
    send_process._open_views = lambda spec, opened=None: {}
    send_process._open_slot_regions = lambda spec, opened: []
    send_process._connector_class = lambda: _NotifiesOverZmq
    send_process.child_main(spec, from_stage, to_stage)
