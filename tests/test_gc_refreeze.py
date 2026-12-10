# SPDX-License-Identifier: MIT
# `maybe_refreeze_gc_heap` (ATOM_GC_REFREEZE_S): off by default, never before the
# startup freeze, and once armed it takes long-lived serving state out of gen 2.
import array
import gc

import pytest

from atom.utils import gc_utils


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(
        gc_utils, "_refreeze", {"interval": None, "next": 0.0, "armed": False}
    )
    yield
    gc.unfreeze()


def _gen2_ids():
    gc.collect()
    return {id(o) for o in gc.get_objects(2)}


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_GC_REFREEZE_S", raising=False)
    gc_utils._refreeze["armed"] = True
    keep = [array.array("i", [i]) for i in range(100)]
    gc_utils.maybe_refreeze_gc_heap()
    assert id(keep[0]) in _gen2_ids()


def test_not_before_the_startup_freeze(monkeypatch):
    monkeypatch.setenv("ATOM_GC_REFREEZE_S", "0.000001")
    keep = [array.array("i", [i]) for i in range(100)]
    gc_utils.maybe_refreeze_gc_heap()
    gc_utils.maybe_refreeze_gc_heap()
    assert id(keep[0]) in _gen2_ids()


def test_armed_refreeze_takes_survivors_out_of_gen2(monkeypatch):
    monkeypatch.setenv("ATOM_GC_REFREEZE_S", "0.000001")
    monkeypatch.setenv("ATOM_GC_FREEZE", "1")
    gc_utils.freeze_gc_heap("test")  # arms it
    keep = [array.array("i", [i]) for i in range(100)]
    gc_utils.maybe_refreeze_gc_heap()  # reads the interval, first deadline
    gc_utils.maybe_refreeze_gc_heap()
    ids = _gen2_ids()
    assert not any(id(a) in ids for a in keep)


def test_new_cycles_are_still_collected(monkeypatch):
    monkeypatch.setenv("ATOM_GC_REFREEZE_S", "0.000001")
    monkeypatch.setenv("ATOM_GC_FREEZE", "1")
    gc_utils.freeze_gc_heap("test")
    gc_utils.maybe_refreeze_gc_heap()
    a = []
    a.append(a)
    del a
    gc_utils.maybe_refreeze_gc_heap()  # collects the young gens before freezing
    assert gc.collect() == 0  # the cycle went in the refreeze's young pass
