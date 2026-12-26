# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A worker thread's own OpenMP team.

torch gives every thread that runs an ATen op an OpenMP team of the process's
intra-op size -- torch's own default, which follows the machine's core count
and the CPUs the process may run on, unless ``OMP_NUM_THREADS`` or
``torch.set_num_threads`` says otherwise -- on that thread's first parallel
op: any CPU op over more than ATen's grain size (32768 elements) forks it. A
helper thread that only moves bytes or hashes tokens gains nothing from a
team, and pays for one: its idle workers busy-wait between parallel regions
(GNU libgomp's default spin, LLVM's ``KMP_BLOCKTIME``), one core each, in
every TP rank at once.
"""

from __future__ import annotations

import ctypes

import torch


def one_omp_thread() -> None:
    """Give the calling thread a one-thread OpenMP team (a pool's
    ``initializer``): ``omp_set_num_threads`` sets the calling thread's count
    only, so no other thread's team changes.

    PyTorch can load its shared libraries with ``RTLD_LOCAL``. In that case
    ``CDLL(None)`` cannot see ``omp_set_num_threads`` even though torch's own
    OpenMP runtime is already loaded. Looking the symbol up from ``torch._C``
    searches that extension's dependency graph and selects the same runtime
    torch uses instead of loading a second OpenMP implementation.
    """
    # torch sets a thread's OpenMP count to the process default on that
    # thread's first ATen call; run it now, or it overwrites the 1 set below.
    torch.get_num_threads()
    set_num_threads = ctypes.CDLL(torch._C.__file__).omp_set_num_threads
    set_num_threads.argtypes = [ctypes.c_int]
    set_num_threads.restype = None
    set_num_threads(1)
