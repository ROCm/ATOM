// SPDX-License-Identifier: MIT
// Device kernels for k31_hwprobe (diagnostic only, built with hipcc --genco).
#include <hip/hip_runtime.h>
#include <stdint.h>

#define SYS __HIP_MEMORY_SCOPE_SYSTEM

// HW_REG_XCC_ID (gfx940+): bits [3:0] are the XCC this wave runs on.
__device__ static inline uint64_t xcc_id() {
  return __builtin_amdgcn_s_getreg((3 << 11) | (0 << 6) | 20) & 0xf;
}

// One record per workgroup: {valid | xcc << 8 | wg << 16, realtime, dep value, queue read index}.
// Launched right after the barrier under test; a workgroup that reads the dependency
// still at 1 started before the host released it, i.e. its XCC passed the barrier early.
extern "C" __global__ void k_mark(uint64_t* rec, const uint64_t* sval, const uint64_t* qrd) {
  if (threadIdx.x != 0) return;
  const uint64_t t = __builtin_amdgcn_s_memrealtime();
  const uint64_t v = __hip_atomic_load(sval, __ATOMIC_RELAXED, SYS);
  const uint64_t r = __hip_atomic_load(qrd, __ATOMIC_RELAXED, SYS);
  uint64_t* o = rec + 4 * blockIdx.x;
  __hip_atomic_store(o + 1, t, __ATOMIC_RELAXED, SYS);
  __hip_atomic_store(o + 2, v, __ATOMIC_RELAXED, SYS);
  __hip_atomic_store(o + 3, r, __ATOMIC_RELAXED, SYS);
  // Relaxed: a release here would write back the whole L2. The host reads the other
  // words only after the dispatch's completion signal.
  __hip_atomic_store(o, 1ull | (xcc_id() << 8) | ((uint64_t)blockIdx.x << 16), __ATOMIC_RELAXED,
                     SYS);
}

// Latency of single uncached loads from host memory, in 10 ns realtime ticks.
extern "C" __global__ void k_lat(uint64_t* out, const uint64_t* buf, uint32_t n,
                                 uint32_t stride_words, uint32_t span_mask, uint32_t start) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  uint64_t idx = start & span_mask, acc = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
    const uint64_t v = __hip_atomic_load(buf + idx, __ATOMIC_RELAXED, SYS);
    __asm__ volatile("s_waitcnt vmcnt(0)" : : "v"(v) : "memory");
    const uint64_t t1 = __builtin_amdgcn_s_memrealtime();
    acc += v;
    __hip_atomic_store(out + i, t1 - t0, __ATOMIC_RELAXED, SYS);
    idx = (idx + stride_words) & span_mask;
  }
  __hip_atomic_store(out + n, acc, __ATOMIC_RELAXED, SYS);
}

// Keep the GPU busy (FMA) for `ticks` of the 100 MHz realtime clock.
extern "C" __global__ void k_burn(uint64_t ticks, float* sink) {
  const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
  float a = threadIdx.x * 1e-3f;
  const float b = 0.99991f;
  do {
#pragma unroll 64
    for (int j = 0; j < 256; ++j) a = fmaf(a, b, 0.5f);
  } while (__builtin_amdgcn_s_memrealtime() - t0 < ticks);
  if (a == 12345.f) sink[0] = a;
}
