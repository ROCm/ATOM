# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""TP ranks as threads on one GPU, for tests of the vocab-sharded DSpark ops:
the cross-rank data paths are the real ones without a process group."""

import threading

import torch


class ThreadGroup:
    """``all_gather(dim=0)`` across threads, one thread per rank. One rank
    runs at a time (each holds the group's lock but while it waits in a
    collective), so kernel launches never interleave across ranks."""

    def __init__(self, world_size):
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size)
        self._parts = [None] * world_size
        self._local = threading.local()
        self._lock = threading.Lock()

    @property
    def rank_in_group(self):
        return self._local.rank

    def run(self, fn):
        errors = []

        def body(rank):
            self._local.rank = rank
            self._lock.acquire()
            try:
                fn(rank)
            except BaseException as e:  # noqa: BLE001 -- re-raised below
                errors.append(e)
                self._barrier.abort()
            finally:
                self._lock.release()

        threads = [
            threading.Thread(target=body, args=(r,)) for r in range(self.world_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]

    def all_gather(self, t, use_custom=False, dim=0):
        assert dim == 0
        torch.cuda.synchronize()
        self._parts[self.rank_in_group] = t.clone()
        self._wait()
        out = torch.cat(self._parts, dim=0)
        self._wait()
        return out

    def _wait(self):
        self._lock.release()
        try:
            self._barrier.wait()
        finally:
            self._lock.acquire()
