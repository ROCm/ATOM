// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// The all-gather of the draft context fc's column shards: every rank's [m, n] bf16 columns -> [m, ranks * n] on every
// rank, bytes unchanged (any bf16, NaN payloads too).
//
// A word (u64) = three bf16 of the shard << 16 | the call's 16-bit tag. Ordering, by the AMDGPU memory model (LLVM
// AMDGPUUsage, "Memory Model GFX12.5"): the awaited 64-bit word carries the data and its tag, written by a monotonic
// atomic store and read by monotonic atomic loads of that one location, system scope: its coherence is all this needs,
// no word is a flag for other memory, hence no fence and no release / acquire. The gathered rows are plain stores,
// read by later launches only.
// Inbox [2 copies][ranks][words]: a rank ends call c only after every peer's call-c words came, so a peer is at most
// one call ahead and writes the other copy; a word awaited holds the tag of two calls ago or this one's.
#include <hip/hip_runtime.h>

typedef unsigned long long u64;
constexpr int BLOCK = 256;

__global__ __launch_bounds__(BLOCK) void ctx_fc_gather_kernel(const unsigned short* x, long ldx, int m, int n,
                                                              unsigned short* out, long ldo, u64* in0, u64* in1,
                                                              u64* in2, u64* in3, int rank, int ranks, unsigned* ctl,
                                                              unsigned bound) {
  // ctl [0] poll expiries, [1 + CTA] that CTA's calls: every CTA counts its own, they all run in every launch
  const unsigned call = ctl[1 + blockIdx.x] + 1, tag = call & 0xffffu;
  u64* const inbox[4] = {in0, in1, in2, in3};
  const int rw = n / 3, words = m * rw;
  const long copy = (long)(call & 1u) * ranks * words;
  for (int t = blockIdx.x * BLOCK + threadIdx.x; t < ranks * words; t += gridDim.x * BLOCK) {
    const int q = t / words, w = t % words, r = w / rw, c = (w % rw) * 3;
    unsigned short v[3];
    const unsigned short* s = x + r * ldx + c;
    for (int i = 0; i < 3; ++i) v[i] = s[i];
    if (q != rank) {
      __hip_atomic_store(inbox[q] + copy + (long)rank * words + w,
                         (u64)v[0] << 16 | (u64)v[1] << 32 | (u64)v[2] << 48 | tag, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
      const u64* p = inbox[rank] + copy + (long)q * words + w;
      u64 y;
      unsigned it = 0;
      while (((unsigned)(y = __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) & 0xffffu) != tag)
        if (++it > bound) {
          __hip_atomic_fetch_add(ctl, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          break;
        }
      for (int i = 0; i < 3; ++i) v[i] = (unsigned short)(y >> (16 * (i + 1)));
    }
    unsigned short* d = out + r * ldo + (long)q * n + c;
    for (int i = 0; i < 3; ++i) d[i] = v[i];
  }
  __syncthreads();
  if (threadIdx.x == 0) ctl[1 + blockIdx.x] = call;
}

// inbox0..3: every rank's 2 * ranks * m * n / 3 u64, zeroed once; ctl 1 + ncta u32, zeroed once. n % 3 == 0.
extern "C" int ctx_fc_gather_launch(const void* x, long ldx, int m, int n, void* out, long ldo, void* in0, void* in1,
                                    void* in2, void* in3, int rank, int ranks, void* ctl, unsigned bound, int ncta,
                                    void* stream) {
  if (n % 3 || m < 1 || ranks < 1 || ranks > 4 || rank < 0 || rank >= ranks || ncta < 1) return -1;
  hipLaunchKernelGGL(ctx_fc_gather_kernel, dim3(ncta), dim3(BLOCK), 0, (hipStream_t)stream, (const unsigned short*)x,
                     ldx, m, n, (unsigned short*)out, ldo, (u64*)in0, (u64*)in1, (u64*)in2, (u64*)in3, rank, ranks,
                     (unsigned*)ctl, bound);
  return hipGetLastError() == hipSuccess ? 0 : -5;
}
