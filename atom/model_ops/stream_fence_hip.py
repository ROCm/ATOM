# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""HIP fork/join fence that inspects its own queue on an early pass (mode 3).

Same fence as the Triton one (a post kernel bumps a counter, the waiting stream
spins until it sees it), written in HIP so the waiting kernel can read the AQL
packets around its own dispatch packet. When it finds the post not yet done,
the barrier-AND just before it in the ring has been passed although the post
precedes that barrier's producer marker. At that moment it records:

- the three packets before its own (the barrier, read back from the ring);
- the value of each of the barrier's dependency signals, right then and again
  once the post has arrived;
- the read/write dispatch ids of its own queue and of the posting queue, and
  the ring position of the post packet.

A dependency signal that still reads 1 while the kernel after the barrier runs
means the packet processor retired a barrier-AND whose dependency had not been
met. A signal that already reads 0 means the barrier saw a value the producer
had not written yet in program order (the marker completed before the kernels
ahead of it, or the barrier names another signal).

On MI350X an AQL queue is served by the command processor of every XCC, and
only one of them (the master) advances the queue's read index. The waiting
kernel therefore runs WAIT_WGS workgroups, one per XCC, and each records the
XCC it ran on, its start time, whether it started before the post, and where
the queue read index stood relative to its own packet. Per dispatch this says
which XCCs passed the barrier early; the early workgroup also samples the read
index (and the dependency) while it spins, which says whether the master XCC
was still holding the barrier.

The kernels are built with hipcc when the fence is reserved and launched with
hipModuleLaunchKernel, which stream capture records like any kernel launch.
"""

import ctypes
import os
import shutil
import subprocess
import tempfile

import torch

NEV = 32  # events kept per process
EVW = 128  # u64 words per event
EV0 = 256  # first event word in the log
LOG_WORDS = EV0 + NEV * EVW
DLOG_WORDS = 256
# Event words 0..63 as before; per workgroup w (< 16): [64 + w] start time,
# [80 + w] 1 | early << 1 | xcc << 4 | (read index - own packet + 128) << 8;
# [96] early XCC mask, [97] post time, [98] post XCC, [99] workgroups;
# owner's spin samples (read index - own packet, time, dep value): [100..102]
# about 20 us in, [103..105] the last one before the post; [106] owner XCC,
# [107] owner's read index - own packet at detect; shader clock (s_memtime):
# [108] at the owner's start, [109] at the ~20 us sample, [110] that sample's
# realtime, [111] when the post arrived.
WAIT_WGS = max(1, min(16, int(os.environ.get("ATOM_K31_WAIT_WGS", "8") or 8)))
# Per-XCC statistics, same offsets in the device log and its pinned host mirror.
# XS: workgroups by [kind][early][xcc]; RS: read index minus own packet by
# [kind][early][bucket <=-3,-2,-1,0,1,2,>=3,unknown]; PC: early dispatches by
# [kind][number of XCCs that were early].
XS, RS, PC = 64, 96, 128
# CK: effective shader clock, s_memtime over s_memrealtime, by bucket (MHz
# <400,<800,<1200,<1600,<1800,<2000,<2200,>=2200): [0..7] a 5 us window in
# one in 1024 waits that did not start early, [8..15] start to ~20 us of every
# workgroup that started early.
CK = 224
CK_EDGES = (400, 800, 1200, 1600, 1800, 2000, 2200)

_SRC = r"""
#include <hip/hip_runtime.h>
#include <stdint.h>

#define AGT __HIP_MEMORY_SCOPE_AGENT
#define SYS __HIP_MEMORY_SCOPE_SYSTEM
#define NEV @NEV@
#define EVW @EVW@
#define EV0 @EV0@
#define XS @XS@
#define RS @RS@
#define PC @PC@
#define CK @CK@
// device-log scratch for the dispatch in flight, per kind
#define ARR 32   // workgroups arrived
#define MASK 34  // XCCs that started early
#define EVI 36   // event index + 1 claimed by the first early workgroup
#define WGT 160  // [kind*16 + wg] start time
#define WGW 192  // [kind*16 + wg] 1 | early << 1 | xcc << 4 | (rel + 128) << 8

// Host memory (rings, signals, the log) is read and written at system scope so
// that no GPU cache sits between this kernel and what the CPU or the command
// processor sees.
__device__ static inline uint64_t ld_sys(const void* p) {
  return __hip_atomic_load((uint64_t*)p, __ATOMIC_RELAXED, SYS);
}
__device__ static inline void st_sys(uint64_t* p, uint64_t v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, SYS);
}
// The packet and queue pointers come from the constant address space; laundering
// them through a register stops the compiler from carrying that address space
// into the system-scope atomics below (which it cannot emit there).
__device__ static inline uint64_t opaque(uint64_t x) {
  __asm__ volatile("" : "+s"(x));
  return x;
}
__device__ static inline bool sig_ok(uint64_t h) {
  return h != 0 && (h & 63) == 0 && h < (1ull << 47);
}
// HW_REG_XCC_ID (gfx940+): bits [3:0] are the XCC this wave runs on.
__device__ static inline uint64_t xcc_id() {
  return __builtin_amdgcn_s_getreg((3 << 11) | (0 << 6) | 20) & 0xf;
}
// Read index of queue q minus the ring position of packet `me` (1000: unknown).
__device__ static int64_t rd_rel(const char* q, uint64_t me) {
  if (!q) return 1000;
  const uint64_t qbase = ld_sys(q + 8), qsize = ld_sys(q + 24) & 0xffffffffull;
  if (!qsize || me < qbase || me >= qbase + qsize * 64) return 1000;
  const uint64_t pos = (me - qbase) / 64;
  int64_t r = (int64_t)((ld_sys(q + 128) % qsize + qsize - pos) % qsize);
  if (r > (int64_t)(qsize / 2)) r -= (int64_t)qsize;
  return r;
}
__device__ static inline int rd_bucket(int64_t r) {
  return r == 1000 ? 7 : r <= -3 ? 0 : r >= 3 ? 6 : (int)r + 3;
}
// Shader clock in MHz from s_memtime ticks over 100 MHz realtime ticks.
__device__ static inline int mhz_bucket(uint64_t dc, uint64_t dt) {
  const uint64_t m = dt ? dc * 100 / dt : 0;
  return m < 400 ? 0 : m < 800 ? 1 : m < 1200 ? 2 : m < 1600 ? 3
       : m < 1800 ? 4 : m < 2000 ? 5 : m < 2200 ? 6 : 7;
}

// Dependencies of a consumed packet (its header type is INVALID by now).
// barrier-AND/OR: bytes 2..7 are reserved (zero), dep_signal[5] at words 1..5;
// AMD barrier-value: amd_format 2 at byte 2, the signal at word 1.
__device__ static int deps_of(const uint64_t* w, uint64_t* deps) {
  const uint64_t r = w[0] >> 16;
  if ((r & 0xffffffffffffull) == 0) {
    for (int d = 0; d < 5; ++d) deps[d] = w[1 + d];
    return 5;
  }
  if ((r & 0xff) == 2) {
    deps[0] = w[1];
    return 1;
  }
  return 0;
}

// amd_queue_t: base_address @8, size (packets) @24, write_dispatch_id @56,
// read_dispatch_id @128.
extern "C" __global__ void k31_post(uint64_t* cnt, uint64_t* info, uint64_t* dlog,
                                    uint64_t kind) {
  if (threadIdx.x != 0) return;
  const uint64_t q = (uint64_t)__builtin_amdgcn_queue_ptr();
  info[0] = q;
  info[1] = (uint64_t)__builtin_amdgcn_dispatch_ptr();
  info[2] = __builtin_amdgcn_s_memrealtime();
  info[3] = xcc_id();
  dlog[24 + kind] = q;
  __hip_atomic_fetch_add(cnt, (uint64_t)1, __ATOMIC_RELEASE, AGT);
}

// Keep a queue busy for `ticks` of the 100 MHz realtime clock.
extern "C" __global__ void k31_delay(uint64_t ticks) {
  if (threadIdx.x != 0) return;
  const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
  while (__builtin_amdgcn_s_memrealtime() - t0 < ticks) __builtin_amdgcn_s_sleep(1);
}

__device__ static void wait_finish(uint64_t* seen, uint64_t* info, uint64_t* dlog,
                                   uint64_t* hlog, uint64_t kind, uint64_t target) {
  // Arrive; the last workgroup of the dispatch does the per-dispatch accounting.
  const uint64_t a =
      __hip_atomic_fetch_add(dlog + ARR + kind, (uint64_t)1, __ATOMIC_ACQ_REL, AGT) + 1;
  if (a < gridDim.x) return;
  __hip_atomic_store(dlog + ARR + kind, (uint64_t)0, __ATOMIC_RELAXED, AGT);
  const uint64_t mask = __hip_atomic_exchange(dlog + MASK + kind, (uint64_t)0, __ATOMIC_ACQ_REL, AGT);
  const uint64_t evi = __hip_atomic_exchange(dlog + EVI + kind, (uint64_t)0, __ATOMIC_ACQ_REL, AGT);
  uint64_t* head = dlog + 8 * kind;
  const uint64_t waits = __hip_atomic_fetch_add(head, (uint64_t)1, __ATOMIC_RELAXED, AGT) + 1;
  st_sys(hlog + 8 * kind, waits);
  if (mask) {
    st_sys(hlog + 8 * kind + 1,
           __hip_atomic_fetch_add(head + 1, (uint64_t)1, __ATOMIC_RELAXED, AGT) + 1);
    __hip_atomic_fetch_add(dlog + PC + 16 * kind + __builtin_popcountll(mask), (uint64_t)1,
                           __ATOMIC_RELAXED, AGT);
  }
  if (mask || (waits & 255) == 1) {
    for (int i = XS; i < PC + 32; ++i)
      st_sys(hlog + i, __hip_atomic_load(dlog + i, __ATOMIC_RELAXED, AGT));
    for (int i = CK; i < CK + 16; ++i)
      st_sys(hlog + i, __hip_atomic_load(dlog + i, __ATOMIC_RELAXED, AGT));
  }
  if (evi && evi != ~0ull && evi <= NEV) {
    uint64_t* ev = hlog + EV0 + (evi - 1) * EVW;
    for (uint32_t w = 0; w < gridDim.x && w < 16; ++w) {
      st_sys(ev + 64 + w, dlog[WGT + 16 * kind + w]);
      st_sys(ev + 80 + w, dlog[WGW + 16 * kind + w]);
    }
    st_sys(ev + 96, mask);
    st_sys(ev + 97, info[2]);
    st_sys(ev + 98, info[3]);
    st_sys(ev + 99, gridDim.x);
    __hip_atomic_store(ev + 63, (uint64_t)1, __ATOMIC_RELEASE, SYS);  // complete
    st_sys(hlog + 16, __hip_atomic_load(dlog + 16, __ATOMIC_RELAXED, AGT));
  }
  __hip_atomic_store(seen, target, __ATOMIC_RELEASE, AGT);
}

extern "C" __global__ void k31_wait(uint64_t* cnt, uint64_t* seen, uint64_t* info,
                                    uint64_t* dlog, uint64_t* hlog, uint64_t tag) {
  if (threadIdx.x != 0) return;
  const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
  const uint64_t c0 = __builtin_amdgcn_s_memtime();
  const uint64_t xcc = xcc_id();
  const uint64_t kind = tag & 1;
  const uint64_t target = __hip_atomic_load(seen, __ATOMIC_ACQUIRE, AGT) + 1;
  const uint64_t cur0 = __hip_atomic_load(cnt, __ATOMIC_ACQUIRE, AGT);
  const uint64_t me = opaque((uint64_t)__builtin_amdgcn_dispatch_ptr());
  const char* q = (const char*)opaque((uint64_t)__builtin_amdgcn_queue_ptr());
  const int64_t rel0 = rd_rel(q, me);
  const bool early = cur0 < target;
  const uint32_t wg = blockIdx.x & 15;
  __hip_atomic_fetch_add(dlog + XS + 16 * kind + 8 * early + (xcc & 7), (uint64_t)1,
                         __ATOMIC_RELAXED, AGT);
  __hip_atomic_fetch_add(dlog + RS + 16 * kind + 8 * early + rd_bucket(rel0), (uint64_t)1,
                         __ATOMIC_RELAXED, AGT);
  dlog[WGT + 16 * kind + wg] = t0;
  dlog[WGW + 16 * kind + wg] =
      1 | ((uint64_t)early << 1) | (xcc << 4) | ((uint64_t)((rel0 + 128) & 0xffff) << 8);
  if (!early) {
    if (wg == 0 && (target & 1023) == 512) {
      while (__builtin_amdgcn_s_memrealtime() - t0 < 500) {
      }
      const uint64_t c = __builtin_amdgcn_s_memtime();
      const uint64_t t = __builtin_amdgcn_s_memrealtime();
      __hip_atomic_fetch_add(dlog + CK + mhz_bucket(c - c0, t - t0), (uint64_t)1,
                             __ATOMIC_RELAXED, AGT);
    }
    wait_finish(seen, info, dlog, hlog, kind, target);
    return;
  }
  // Early: this workgroup runs although the other stream has not posted.
  __hip_atomic_fetch_or(dlog + MASK + kind, (uint64_t)1 << xcc, __ATOMIC_RELAXED, AGT);
  uint64_t* head = dlog + 8 * kind;
  uint64_t* ev = nullptr;
  uint64_t claim = 0;
  if (__hip_atomic_compare_exchange_strong(dlog + EVI + kind, &claim, ~0ull, __ATOMIC_ACQ_REL,
                                           __ATOMIC_RELAXED, AGT)) {
    const uint64_t n = __hip_atomic_fetch_add(dlog + 16, (uint64_t)1, __ATOMIC_RELAXED, AGT);
    if (n < NEV) {
      ev = hlog + EV0 + n * EVW;
      __hip_atomic_store(dlog + EVI + kind, n + 1, __ATOMIC_RELEASE, AGT);
    }
  }
  const char* pq = (const char*)dlog[24 + kind];
  uint64_t deps[5] = {0, 0, 0, 0, 0};
  int nd = 0;
  if (ev) {
    st_sys(ev + 106, xcc);
    st_sys(ev + 107, (uint64_t)rel0);
    uint64_t qbase = 0, qsize = 0, flags = 0;
    if (q) {
      qbase = ld_sys(q + 8);
      qsize = ld_sys(q + 24) & 0xffffffffull;
    }
    const bool qok = qsize && me >= qbase && me < qbase + qsize * 64;
    if (qok) flags |= 1;
    for (int k = 1; k <= 3; ++k) {
      uint64_t p;
      if (qok) {
        p = qbase + ((me - qbase) / 64 + qsize - k) % qsize * 64;
      } else if ((me & 4095) >= (uint64_t)k * 64) {
        p = me - k * 64;  // same page as our own packet, so mapped
      } else {
        continue;
      }
      flags |= 1ull << k;
      uint64_t w[8];
      for (int i = 0; i < 8; ++i) {
        w[i] = ld_sys((const uint64_t*)p + i);
        st_sys(ev + 16 + (k - 1) * 8 + i, w[i]);
      }
      if (k == 1) nd = deps_of(w, deps);
    }
    for (int d = 0; d < 5; ++d) {
      const bool ok = d < nd && sig_ok(deps[d]);
      // memory's value, then what an L2-coherent (agent scope) read returns
      st_sys(ev + 40 + d, ok ? ld_sys((const char*)deps[d] + 8) : ~0ull);
      st_sys(ev + 50 + d, ok ? __hip_atomic_load((uint64_t*)((const char*)deps[d] + 8),
                                                 __ATOMIC_RELAXED, AGT)
                             : ~0ull);
    }
    if (q) {
      st_sys(ev + 8, ld_sys(q + 128));
      st_sys(ev + 9, ld_sys(q + 56));
    }
    if (pq) {
      st_sys(ev + 10, (uint64_t)pq);
      st_sys(ev + 11, ld_sys(pq + 128));
      st_sys(ev + 12, ld_sys(pq + 56));
      st_sys(ev + 57, ld_sys(pq + 8));
      st_sys(ev + 58, ld_sys(pq + 24) & 0xffffffffull);
    }
    st_sys(ev + 4, me);
    st_sys(ev + 5, (uint64_t)q);
    st_sys(ev + 6, qbase);
    st_sys(ev + 7, qsize);
    st_sys(ev + 15, flags);
  }
  // While spinning, the event owner samples the queue read index and the
  // dependency: ~20 us in, and the last sample before the post arrives.
  uint64_t spins = 0;
  const char* dep0 = nd && sig_ok(deps[0]) ? (const char*)deps[0] + 8 : nullptr;
  while (__hip_atomic_load(cnt, __ATOMIC_ACQUIRE, AGT) < target) {
    ++spins;
    __builtin_amdgcn_s_sleep(2);
    if (spins == 40) {
      const uint64_t c = __builtin_amdgcn_s_memtime();
      const uint64_t t = __builtin_amdgcn_s_memrealtime();
      __hip_atomic_fetch_add(dlog + CK + 8 + mhz_bucket(c - c0, t - t0), (uint64_t)1,
                             __ATOMIC_RELAXED, AGT);
      if (ev) {
        st_sys(ev + 108, c0);
        st_sys(ev + 109, c);
        st_sys(ev + 110, t);
      }
    }
    if (ev && (spins == 40 || (spins & 7) == 0)) {
      const int64_t r = rd_rel(q, me);
      const uint64_t t = __builtin_amdgcn_s_memrealtime();
      const uint64_t dv = dep0 ? ld_sys(dep0) : ~0ull;
      const int o = spins == 40 ? 100 : 103;
      st_sys(ev + o, (uint64_t)r);
      st_sys(ev + o + 1, t);
      st_sys(ev + o + 2, dv);
    }
  }
  const uint64_t t1 = __builtin_amdgcn_s_memrealtime();
  const uint64_t c1 = __builtin_amdgcn_s_memtime();
  const uint64_t mx = __hip_atomic_fetch_max(head + 2, spins, __ATOMIC_RELAXED, AGT);
  const uint64_t tot = __hip_atomic_fetch_add(head + 3, spins, __ATOMIC_RELAXED, AGT) + spins;
  st_sys(hlog + 8 * kind + 2, mx > spins ? mx : spins);
  st_sys(hlog + 8 * kind + 3, tot);
  if (ev) {
    for (int d = 0; d < 5; ++d)
      st_sys(ev + 45 + d, d < nd && sig_ok(deps[d]) ? ld_sys((const char*)deps[d] + 8) : ~0ull);
    st_sys(ev + 13, pq ? ld_sys(pq + 128) : 0);
    const uint64_t post = info[1];
    st_sys(ev + 14, post);
    // Which packet after the post on the posting queue completes a dependency of
    // our barrier: the marker the barrier was made to wait for.
    if (pq && post && nd) {
      const uint64_t pbase = ld_sys(pq + 8), psize = ld_sys(pq + 24) & 0xffffffffull;
      if (psize && post >= pbase && post < pbase + psize * 64) {
        const uint64_t ppos = (post - pbase) / 64;
        for (uint64_t k = 1; k <= 16; ++k) {
          const char* pk = (const char*)(pbase + (ppos + k) % psize * 64);
          const uint64_t comp = ld_sys(pk + 56);
          int hit = -1;
          for (int d = 0; d < nd; ++d)
            if (comp && comp == deps[d]) hit = d;
          if (hit >= 0) {
            st_sys(ev + 59, k);
            st_sys(ev + 60, (uint64_t)hit);
            st_sys(ev + 61, ld_sys(pk));
            break;
          }
        }
      }
    }
    st_sys(ev + 0, tag);
    st_sys(ev + 1, cur0);
    st_sys(ev + 2, target);
    st_sys(ev + 3, spins);
    st_sys(ev + 55, t0);
    st_sys(ev + 56, t1);
    st_sys(ev + 111, c1);
  }
  wait_finish(seen, info, dlog, hlog, kind, target);
}
"""
_SRC = (
    _SRC.replace("@NEV@", str(NEV))
    .replace("@EVW@", str(EVW))
    .replace("@EV0@", str(EV0))
    .replace("@XS@", str(XS))
    .replace("@RS@", str(RS))
    .replace("@PC@", str(PC))
    .replace("@CK@", str(CK))
)


def _hip_lib() -> ctypes.CDLL:
    """The HIP runtime torch already loaded (same handles and context)."""
    with open("/proc/self/maps") as f:
        for line in f:
            if "libamdhip64.so" in line:
                return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL("libamdhip64.so")


class Kernels:
    """k31_post / k31_wait built for the current device."""

    def __init__(self, device: torch.device):
        arch = torch.cuda.get_device_properties(device).gcnArchName
        hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
        with tempfile.TemporaryDirectory(prefix="k31fence") as d:
            src, out = os.path.join(d, "fence.hip"), os.path.join(d, "fence.hsaco")
            with open(src, "w") as f:
                f.write(_SRC)
            r = subprocess.run(
                [hipcc, "--genco", f"--offload-arch={arch}", "-O3", "-o", out, src],
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            if r.returncode:
                raise RuntimeError(
                    f"stream_fence_hip: hipcc failed:\n{r.stderr[-4000:]}"
                )
            with open(out, "rb") as f:
                self._image = f.read()
        self._hip = _hip_lib()
        self._hip.hipModuleLaunchKernel.argtypes = (
            [ctypes.c_void_p]
            + [ctypes.c_uint] * 7
            + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        )
        with torch.cuda.device(device):
            self._mod = ctypes.c_void_p()
            self._check(
                self._hip.hipModuleLoadData(ctypes.byref(self._mod), self._image),
                "hipModuleLoadData",
            )
            self._post = self._func(b"k31_post")
            self._wait = self._func(b"k31_wait")
            self._delay = self._func(b"k31_delay")

    def _check(self, err: int, what: str) -> None:
        if err != 0:
            raise RuntimeError(f"stream_fence_hip: {what} failed with hipError {err}")

    def _func(self, name: bytes) -> ctypes.c_void_p:
        f = ctypes.c_void_p()
        self._check(
            self._hip.hipModuleGetFunction(ctypes.byref(f), self._mod, name),
            "hipModuleGetFunction",
        )
        return f

    def device_ptr(self, host: torch.Tensor) -> int:
        """Device address of a pinned host tensor."""
        p = ctypes.c_void_p()
        self._check(
            self._hip.hipHostGetDevicePointer(
                ctypes.byref(p), ctypes.c_void_p(host.data_ptr()), 0
            ),
            "hipHostGetDevicePointer",
        )
        return p.value

    def _launch(self, func: ctypes.c_void_p, args: list, grid: int = 1) -> None:
        params = (ctypes.c_void_p * len(args))(
            *[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args]
        )
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._check(
            self._hip.hipModuleLaunchKernel(
                func, grid, 1, 1, 64, 1, 1, 0, stream, params, None
            ),
            "hipModuleLaunchKernel",
        )

    def post(self, cnt: int, info: int, dlog: int, kind: int) -> None:
        self._launch(
            self._post,
            [
                ctypes.c_uint64(cnt),
                ctypes.c_uint64(info),
                ctypes.c_uint64(dlog),
                ctypes.c_uint64(kind),
            ],
        )

    def delay(self, us: int) -> None:
        """Busy the current stream for `us` microseconds."""
        self._launch(self._delay, [ctypes.c_uint64(us * 100)])

    def wait(self, cnt: int, seen: int, info: int, dlog: int, hlog: int, tag: int):
        self._launch(
            self._wait,
            [
                ctypes.c_uint64(cnt),
                ctypes.c_uint64(seen),
                ctypes.c_uint64(info),
                ctypes.c_uint64(dlog),
                ctypes.c_uint64(hlog),
                ctypes.c_uint64(tag),
            ],
            grid=WAIT_WGS,
        )


_M64 = (1 << 64) - 1


def _pkt(w: list[int]) -> str:
    """One consumed packet: kind and the fields that matter for ordering."""
    r = (w[0] >> 16) & 0xFFFFFFFFFFFF
    hdr = w[0] & 0xFFFF
    if r == 0:
        deps = [hex(x) for x in w[1:6] if x]
        return f"barrier(h={hdr:#x}) deps={deps} comp={w[7]:#x}"
    if r & 0xFF == 2:
        return f"barrier-value(h={hdr:#x}) sig={w[1]:#x} val={w[2]} comp={w[7]:#x}"
    return f"dispatch(h={hdr:#x}) kobj={w[4]:#x} comp={w[7]:#x}"


def describe(ev: list[int]) -> str:
    """Decode one event read from the pinned log (signed int64 words)."""
    e = [x & _M64 for x in ev]
    if not e[63]:
        return "incomplete"
    flags = e[15]
    out = [
        (
            f"slot{e[0] // 2}/{'join' if e[0] & 1 else 'fork'} seen={e[1]} need={e[2]}"
            f" spins={e[3]} waited_us={(e[56] - e[55]) / 100:.1f}"
        )
    ]
    qsize = e[7]
    if flags & 1:
        pos = (e[4] - e[6]) // 64
        out.append(
            f"own queue {e[5]:#x} size={qsize} my_pos={pos}"
            f" read={e[8]} write={e[9]} (read%size={e[8] % qsize})"
        )
    else:
        out.append(f"own queue_ptr {e[5]:#x} does not hold my packet {e[4]:#x}")
    for k in range(3):
        if flags & (2 << k):
            out.append(f"pkt-{k + 1}: " + _pkt(e[16 + 8 * k : 24 + 8 * k]))
    now = [("-" if v == _M64 else v) for v in e[40:45]]
    l2 = [("-" if v == _M64 else v) for v in e[50:55]]
    after = [("-" if v == _M64 else v) for v in e[45:50]]
    out.append(
        f"pkt-1 dep values at detect: memory={now} L2={l2}; after the post={after}"
    )
    if e[59]:
        out.append(
            f"dep[{e[60]}] is the completion signal of the packet {e[59]} after the"
            f" post on the posting queue (word0 {e[61]:#x})"
        )
    else:
        out.append("no packet within 16 after the post completes a dep of pkt-1")
    if e[99]:
        t_post, wgs = e[97], []
        for w in range(min(e[99], 16)):
            word = e[80 + w]
            if not word & 1:
                wgs.append("-")
                continue
            rel = ((word >> 8) & 0xFFFF) - 128
            dt = (e[64 + w] - t_post) / 100 if t_post else float("nan")
            wgs.append(
                f"x{(word >> 4) & 0xF}{'E' if word & 2 else ''}:rd{rel:+d}:{dt:+.1f}us"
            )
        out.append(
            f"xcc: early_mask={e[96]:#x} post_xcc={e[98]} owner_xcc={e[106]}"
            f" wgs(xcc[E=early]:rd-own:start-post)=[{' '.join(wgs)}]"
        )

        def _s(r, t, d):
            if not t:
                return "none"
            rel = r - (1 << 64) if r >= 1 << 63 else r
            dv = "-" if d == _M64 else d
            return (
                f"rd{rel:+d} dep={dv} at {(t - t_post) / 100 if t_post else 0:+.1f}us"
            )

        out.append(
            f"owner spin samples: ~20us {_s(e[100], e[101], e[102])};"
            f" last before post {_s(e[103], e[104], e[105])}"
        )
    if e[109] and e[110] > e[55]:
        late = e[56] - e[110]
        out.append(
            f"sclk_mhz: start->~20us {(e[109] - e[108]) * 100 / (e[110] - e[55]):.0f},"
            f" ~20us->post {(e[111] - e[109]) * 100 / late if late > 0 else 0:.0f}"
        )
    if e[10]:
        pbase, psize, post = e[57], e[58], e[14]
        line = (
            f"posting queue {e[10]:#x} read={e[11]} write={e[12]} at detect,"
            f" read={e[13]} after"
        )
        if psize and pbase <= post < pbase + psize * 64:
            ppos = (post - pbase) // 64
            ahead = (ppos - e[11] % psize) % psize
            line += f"; post packet at pos {ppos}, {ahead} packets past the read index at detect"
        else:
            line += f"; post packet {post:#x} not in that ring"
        out.append(line)
    return " | ".join(out)
