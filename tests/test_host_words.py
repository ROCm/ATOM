# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`StoredWord` as a publication's completion: which epochs a launch's number covers,
and which record the event. `Told`: a launch's values are there once every word has its
number, and stay when the words are another launch's."""

import threading

import numpy as np
import pytest
import torch

from atom.utils import host_words
from atom.utils.host_words import StoredWord, Teller, Told


class Event:
    def __init__(self):
        self.log = []

    def record(self, stream=None):
        self.log.append("record")

    def synchronize(self):
        self.log.append("wait")

    def query(self):
        return False


def _word():
    return StoredWord(Event(), torch.zeros(1, dtype=torch.int64))


def test_an_epoch_without_a_promise_takes_the_event():
    done = _word()
    done.record("stream")
    assert not done.query()
    done.synchronize()
    assert done.event.log == ["record", "wait"]


def test_a_promised_launch_stands_in_for_the_event():
    done = _word()
    word, number = done.promise()
    done.record("stream")
    assert not done.query() and number == 1
    threading.Timer(0.02, lambda: word.fill_(number)).start()
    done.synchronize()
    assert done.query() and done.event.log == []
    # the next epoch promises nothing: the old number does not stand for it
    done.record("stream")
    assert not done.query() and done.event.log == ["record"]


def test_an_upload_behind_the_promised_launch_takes_the_event():
    done = _word()
    word, number = done.promise()
    done.recall()
    done.record("stream")
    word.fill_(number)
    assert not done.query() and done.event.log == ["record"]


def test_a_numbers_launch_covers_the_ones_before_it():
    done = _word()
    done.promise()
    word, number = done.promise()
    done.record()
    word.fill_(number - 1)
    assert not done.query()
    word.fill_(number)
    assert done.query()


def test_a_launch_that_never_stored_its_number_is_an_error():
    done, waits = _word(), []

    class Stream:
        def query(self):
            waits.append(True)
            return len(waits) > 1  # at work for a while, then done

    done.promise()
    done.record(Stream())
    with pytest.raises(RuntimeError, match="has not stored"):
        done.synchronize()
    assert len(waits) == 2


@pytest.mark.parametrize("behind", [False, True])
def test_a_publication_waits_for_the_launch_behind_its_last_upload(behind):
    """An epoch whose tail promised the word ends without an event and the next one
    begins with that number; an upload behind the tail takes the event again."""
    from tests.test_h2d_publication import setup

    owner, a, b, *_ = setup()
    done = owner.completion = _word()
    owner.begin()
    assert done.event.log == ["wait"]
    a.copy_to_gpu()
    word, number = done.promise()
    if behind:
        b.copy_to_gpu()
    owner.finish()
    assert done.event.log == ["wait"] + ["record"] * behind
    assert not done.query()
    word.fill_(number)
    assert done.query() is not behind  # the event has not come
    owner.begin()
    assert done.event.log == ["wait"] + ["record", "wait"] * behind
    a.copy_to_gpu()
    owner.finish()  # no tail in this epoch: the old number does not stand for it
    assert done.event.log[-1] == "record" and not done.query()


def _words(tag, values):
    return torch.tensor([(tag << 18) | (v + 1) for v in values], dtype=torch.int32)


def test_told_values_are_there_with_the_last_word_of_their_launch():
    teller = Teller(8, lambda n, dtype: torch.zeros(n, dtype=torch.int32))
    room = teller.rooms.pop(0)
    told = Told(teller, room, 5, [(2, 1), (1, 3)])
    want = [3, 1, host_words.MAX_VALUE, 7, -1]
    room[:5] = _words(5, want)
    room[4] = _words(4, want)[4]  # the launch before this one's
    assert not told.query()
    threading.Timer(0.02, lambda: room.__setitem__(4, _words(5, want)[4])).start()
    told.synchronize()
    assert [v.tolist() for v in told.values] == [[[3], [1]], [[want[2], 7, -1]]]
    assert len(teller.rooms) == 4  # the words are free again, the values stay
    room.zero_()
    told.synchronize()
    assert told.query() and told.values[0].tolist() == [[3], [1]]


def test_a_queue_hands_out_what_was_told_in_turn():
    from atom.model_engine.output_transfer import D2HQueue

    teller = Teller(8, lambda n, dtype: torch.zeros(n, dtype=torch.int32))
    queue = D2HQueue(8, None)
    rooms = [teller.rooms.pop(0) for _ in range(2)]
    for tag, room in enumerate(rooms, 1):
        queue.expect(Told(teller, room, tag, [(1, 2)]))
        room[:2] = _words(tag, (tag, 10 + tag))
    assert queue.peek().tolist() == [[1, 11]]
    assert [queue.receive().tolist() for _ in rooms] == [[[1, 11]], [[2, 12]]]
    assert queue.receive() is None and not queue._free
    assert isinstance(teller.rooms[0].numpy(), np.ndarray)
