# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Pin the two DSv4.1 Engram table files (layers 1 and 14, ~101.7 GB each) in the page cache for the whole run: mmap each
file read-only MAP_SHARED and mlock it (faults every page in once, then the kernel cannot evict it). The Miles training
actors map the same files (np.memmap in miles_plugins/models/deepseek_v41/engram.py), so their lookups hit these resident
pages. It changes nothing in Miles (the old-policy forward of the first steps no longer re-reads the tables from NVMe).
Needs RLIMIT_MEMLOCK >= the files' size (docker --ulimit memlock=-1:-1). Refuses to lock when MemAvailable would drop below
MIN_LEFT_GIB after locking. Runs until killed (the container's timeout). Usage: engram_lock.py LOG FILE [FILE...]
"""

import ctypes
import os
import sys
import time
from pathlib import Path

MIN_LEFT_GIB = int(os.environ.get("MIN_LEFT_GIB", "1500"))
log = open(sys.argv[1], "a")  # noqa: SIM115 - held open for the life of the process


def p(*a):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *a, file=log, flush=True)


libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
]
libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]


def meminfo():
    lines = Path("/proc/meminfo").read_text().splitlines()
    return {x.split(":")[0]: int(x.split()[1]) * 1024 for x in lines}


mem = meminfo()
files = sys.argv[2:]
sizes = [os.stat(f).st_size for f in files]
left = (mem["MemAvailable"] - sum(sizes)) / 2**30
p(
    f'start files={len(files)} total={sum(sizes)/1e9:.1f} GB MemAvailable={mem["MemAvailable"]/2**30:.0f} GiB left_after={left:.0f} GiB min_left={MIN_LEFT_GIB}'
)
if left < MIN_LEFT_GIB:
    p("REFUSED: not enough memory left after locking")
    sys.exit(3)
MAP_FAILED = ctypes.c_void_p(-1).value
for f, size in zip(files, sizes):
    fd = os.open(f, os.O_RDONLY)
    addr = libc.mmap(None, size, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
    if addr in (None, MAP_FAILED):
        p("mmap failed", f, os.strerror(ctypes.get_errno()))
        sys.exit(4)
    t = time.time()
    if libc.mlock(addr, size) != 0:
        p("MLOCK FAILED", f, os.strerror(ctypes.get_errno()))
        sys.exit(5)
    p(f"locked {f} {size/1e9:.1f} GB in {time.time()-t:.1f} s")
mem = meminfo()
p(
    f'ALL LOCKED Mlocked={mem["Mlocked"]/2**30:.1f} GiB MemAvailable={mem["MemAvailable"]/2**30:.0f} GiB'
)
while True:
    time.sleep(3600)
