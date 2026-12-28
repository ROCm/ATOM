# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`ATOM_LOG_THREAD`: lines are written by a thread of the handler's own."""

import io
import logging
import os
import subprocess
import sys
import threading

import pytest

from atom.utils import ThreadedConsoleHandler


class _Gate(io.StringIO):
    """A stream whose writes wait until `open` is set."""

    def __init__(self):
        super().__init__()
        self.open = threading.Event()

    def write(self, text):
        assert self.open.wait(10)
        return super().write(text)


@pytest.fixture
def log():
    handler, stream = ThreadedConsoleHandler(), _Gate()
    handler.setStream(stream)
    logger = logging.getLogger("test_log_thread")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    yield logger, handler, stream
    logger.removeHandler(handler)
    stream.open.set()
    handler.drain()


def test_a_line_is_made_when_logged_and_written_in_order(log):
    logger, handler, stream = log
    ids = [1]
    logger.info("first %s", ids)  # returns although the stream takes nothing
    ids.append(2)
    try:
        raise ValueError("boom")
    except ValueError:
        logger.exception("second %d", len(ids))
    assert stream.getvalue() == ""
    stream.open.set()
    handler.drain()
    lines = stream.getvalue().splitlines()
    assert lines[:2] == ["first [1]", "second 2"]
    assert lines[2].startswith("Traceback") and lines[-1] == "ValueError: boom"
    logger.info("third")  # after a drain another thread takes over
    handler.drain()
    assert stream.getvalue().splitlines()[-1] == "third"


def test_a_line_that_cannot_be_made_does_not_stop_the_caller(log, capsys):
    _, handler, stream = log
    stream.open.set()
    for args in (("one", 2), (1, 2)):
        handler.handle(logging.makeLogRecord({"msg": "%d of %d", "args": args}))
    handler.drain()
    assert stream.getvalue() == "1 of 2\n"
    assert "Logging error" in capsys.readouterr().err


@pytest.mark.parametrize("flag,name", [("1", "atom-log"), ("0", None), ("", None)])
def test_the_switch_and_the_last_lines_of_a_process(flag, name):
    code = (
        "import threading\n"
        "from atom.utils import logger\n"
        "for i in range(200): logger.info('line %d', i)\n"
        "print([t.name for t in threading.enumerate() if t.name == 'atom-log'])\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "ATOM_LOG_THREAD": flag},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == str([name] if name else [])
    lines = [line for line in done.stderr.splitlines() if "] line " in line]
    assert [line.split("] ")[1] for line in lines] == [f"line {i}" for i in range(200)]
