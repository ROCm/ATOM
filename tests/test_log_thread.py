# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`ATOM_LOG_THREAD`: a thread of the console handler's own writes the log."""

import logging
import multiprocessing
import os
import re
import signal
import subprocess
import sys
import threading
import time

import pytest

from atom.utils.log_thread import ThreadedConsoleHandler


class _Stream:
    """A write waits until `open` is set."""

    def __init__(self):
        self.text, self.writing, self.open = "", threading.Event(), threading.Event()

    def write(self, text):
        self.writing.set()
        assert self.open.wait(10)
        self.text += text


@pytest.fixture
def log(request):
    stream = _Stream()
    logger = logging.getLogger(request.node.name)
    logger.setLevel("INFO")
    logger.addHandler(ThreadedConsoleHandler(logging.StreamHandler(stream)))
    yield logger, logger.handlers[0], stream
    stream.open.set()


def test_a_line_does_not_wait_and_stays_as_it_was_logged(log):
    logger, handler, stream = log
    ids = [1]
    logger.info("first %s", ids)
    ids.append(2)
    logger.info("second")
    assert stream.text == ""
    stream.open.set()
    handler.flush()
    assert stream.text == "first [1]\nsecond\n"


def test_a_warning_is_written_when_its_call_returns(log):
    logger, _, stream = log
    threading.Timer(0.1, stream.open.set).start()
    logger.warning("os._exit() may follow")
    assert stream.text == "os._exit() may follow\n"


def test_a_warning_waits_for_a_hung_disk_only_so_long(log):
    logger, handler, stream = log
    assert handler.WAIT_S == 5
    handler.WAIT_S = 1
    other = threading.Thread(target=logger.warning, args=("nobody reads the pipe",))
    other.start()
    assert stream.writing.wait(10)
    start = time.monotonic()
    logger.info("meanwhile")  # the one that waits does not hold this one up
    assert time.monotonic() - start < 0.5 and other.is_alive()
    other.join(4)
    assert not other.is_alive() and not stream.text


@pytest.mark.parametrize("last", ["a warning", "the exit"])
def test_lines_past_the_limit_are_dropped_and_counted(log, last):
    logger, handler, stream = log
    assert handler.MAX_LINES == 10_000
    handler.MAX_LINES, handler.WAIT_S = 2, 0.1
    logger.info("being written")
    assert stream.writing.wait(10)
    for i in range(5):
        logger.info(i)
    if last == "a warning":
        logger.warning(last)  # never dropped
    stream.open.set()
    handler._at_exit()
    lines = stream.text.splitlines()
    assert lines[:3] == ["being written", "0", "1"] and "3 log lines" in lines[3]
    assert lines[4:] == [last] * (last == "a warning")


def test_a_warning_logged_on_the_writer_does_not_wait_for_it(log):
    logger, handler, stream = log
    stream.flush = lambda: stream.text == "line\n" and logger.warning("from __del__")
    stream.open.set()
    start = time.monotonic()
    logger.info("line")
    handler.flush()
    handler.flush()
    assert stream.text == "line\nfrom __del__\n" and time.monotonic() - start < 4


def test_a_child_forked_during_a_write_writes_its_own_line(log):
    logger, _, stream = log
    logger.info("parent")
    assert stream.writing.wait(10)
    threading.Timer(0.1, stream.open.set).start()
    pid = os.fork()
    if pid == 0:
        signal.alarm(4)  # ends a child that waits, for its line or to fork again
        logger.warning("child")
        if os.fork() == 0:
            os._exit(0)
        os._exit(stream.text != "parent\nchild\n")
    assert os.waitpid(pid, 0)[1] == 0
    logger.warning("parent again")
    assert stream.text == "parent\nparent again\n"


def test_no_line_overtakes_a_queued_one_at_exit(log):
    logger, handler, stream = log
    logger.info("zero")
    assert stream.writing.wait(10)
    join = handler._writer.join

    def other_threads_log_meanwhile():
        logger.info("first")
        stream.open.set()
        join()
        logger.info("second")

    drain = handler._drain

    def then_another_line():
        drain()
        if not handler._stopped:
            logger.info("between")

    handler._writer.join = other_threads_log_meanwhile
    handler._drain = then_another_line
    stream.flush = lambda: stream.text[-6:] == "first\n" and logger.warning("__del__")
    start = time.monotonic()
    handler._at_exit()
    logger.warning("third")
    assert stream.text == "zero\nfirst\nsecond\n__del__\nbetween\nthird\n"
    assert time.monotonic() - start < 4


def test_a_line_another_thread_is_queueing_at_exit_is_written(log):
    logger, handler, stream = log
    logger.info("zero")
    assert stream.writing.wait(10)
    queueing, enqueue = threading.Event(), handler.enqueue

    def slowly(record):
        queueing.set()
        stream.open.set()
        time.sleep(0.3)  # meanwhile the exit ends the writer
        enqueue(record)

    handler.enqueue = slowly
    other = threading.Thread(target=logger.info, args=("late",))
    other.start()
    assert queueing.wait(10)
    handler._at_exit()
    other.join()
    assert stream.text == "zero\nlate\n"


def _child(path):
    logger = logging.getLogger("child")
    logger.setLevel("INFO")
    logger.addHandler(ThreadedConsoleHandler(logging.FileHandler(path)))
    for i in range(99):
        logger.info(i)


@pytest.mark.parametrize("start", ["fork", "spawn"])
def test_a_multiprocessing_child_loses_no_line_when_it_ends(tmp_path, start):
    path = tmp_path / "log"
    process = multiprocessing.get_context(start).Process(target=_child, args=(path,))
    process.start()
    process.join()
    assert path.read_text().split() == [*map(str, range(99))]


@pytest.mark.parametrize("app_prints", [False, True])
@pytest.mark.parametrize(
    ("flag", "kind"), [("1", "ThreadedConsoleHandler"), ("", "StreamHandler")]
)
def test_the_switch_and_the_last_lines_of_a_process(flag, kind, app_prints):
    code = (
        "import atexit, logging\n"
        "atexit.register(lambda: logger.info('exit hook'))\n"  # after the handler's
        "from atom.utils import logger\n"
        + "logging.basicConfig()\n" * app_prints
        + "logger.info(type(logger.handlers[0]).__name__)\n"
        "for i in range(99): logger.info(i)\n"
    )
    out = subprocess.check_output(
        [sys.executable, "-c", code],
        env={
            **os.environ,
            "ATOM_LOG_THREAD": flag,
            "ATOM_LOG_LEVEL": "INFO",
            "ATOM_LOG_MORE": "0",
        },
        stderr=subprocess.STDOUT,
        text=True,
    )
    prefix = "INFO:atom:" if app_prints else "[atom "
    lines = [
        re.split("] |atom:", line)[1] for line in out.splitlines() if "atom" in line
    ]
    assert lines == [kind, *map(str, range(99)), "exit hook"]
    assert all(line.startswith(prefix) for line in out.splitlines() if "atom" in line)
