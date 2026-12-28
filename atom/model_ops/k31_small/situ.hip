// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// SiTUv2 gate of K3.1-Pro's dense layers in prefill (gfx950): y = beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb),
// x = [g | u] bf16 [T, 2 D], y bf16 [T, D], D a multiple of 512 STEP.
//
// Both factors are functions of one bf16 value, so they are read from tables in LDS: with the three exponentials and
// divisions of the Triton kernel the VALUs, not the memory, set the time.  The tables hold that kernel's own fp32 factors
// (situ_table evaluates its expressions), so the result is bit-identical to it.  A table has 4,096 entries a sign: the bf16
// magnitudes from 2^-24 (entry 0: both factors are 0 there and below) to 256 (saturated from there on, infinity included).
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef int i32x4 __attribute__((ext_vector_type(4)));
typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(3))) float lds_f32;
typedef __attribute__((address_space(3))) i32x4 lds_i32x4;
#define D_ __device__ __forceinline__
#ifndef NW
#define NW 4
#endif
#ifndef STEP
#define STEP 2
#endif
constexpr int FIRST = (127 - 24) << 7, ENTRIES = 4096, TABLE = 2 * ENTRIES * 4;  // bytes a table

D_ float lo(int v) { return __builtin_bit_cast(float, v << 16); }
D_ float hi(int v) { return __builtin_bit_cast(float, (int)(v & 0xffff0000)); }
D_ float sigmoid(float x) { return 1.0f / (1.0f + __builtin_exp2f(-x * 1.4426950408889634f)); }

extern "C" __global__ void __launch_bounds__(64)
situ_table(float* __restrict__ out, float beta, float inv_beta, float lb, float inv_lb) {
  const int i = blockIdx.x * 64 + threadIdx.x, sign = i / ENTRIES % 2;
  const float x = __builtin_bit_cast(float, ((i % ENTRIES + FIRST) | sign << 15) << 16);
  out[i] = i < 2 * ENTRIES ? beta * (2.0f * sigmoid(2.0f * x * inv_beta) - 1.0f) * sigmoid(x) : lb * (2.0f * sigmoid(2.0f * x * inv_lb) - 1.0f);
}

static __shared__ __attribute__((aligned(1024))) char lds[2 * TABLE];

// byte offsets of the entries of both halves of a dword
D_ unsigned entries(int x) {
  u16x2 m = __builtin_bit_cast(u16x2, x & 0x7fff7fff);
  m = __builtin_elementwise_sub_sat(m, (u16x2)((unsigned short)FIRST));
  m = __builtin_elementwise_min(m, (u16x2)((unsigned short)(ENTRIES - 1)));
  m = m << (u16x2)((unsigned short)2);
  return __builtin_bit_cast(unsigned, m) | ((unsigned)x >> 1 & 0x40004000u);
}
D_ float at(int table, unsigned offset) { return *(const lds_f32*)((uint32_t)(uintptr_t)lds + table * TABLE + offset); }
D_ int situ2(int g, int u) {
  const unsigned a = entries(g), b = entries(u);
  float l = at(0, a & 0xffff) * at(1, b & 0xffff), h = at(0, a >> 16) * at(1, b >> 16);
  // A NaN has the magnitude bits of the last entry: keep it a NaN.
  if (__builtin_isunordered(lo(g), lo(u))) l = __builtin_nanf("");
  if (__builtin_isunordered(hi(g), hi(u))) h = __builtin_nanf("");
  return __builtin_bit_cast(int, (bf16x2){(__bf16)l, (__bf16)h});
}

extern "C" __global__ void __launch_bounds__(NW * 64)
situ_mul(const char* __restrict__ x, long xs, char* __restrict__ y, long ys, const char* __restrict__ table, int T, int D) {
  const int lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(blockIdx.x * NW + (threadIdx.x >> 6)), waves = gridDim.x * NW;
  {
    constexpr int PER = 2 * TABLE / (NW * 1024);
    i32x4 v[PER];
#pragma unroll
    for (int i = 0; i < PER; i++) v[i] = *(const i32x4*)(table + i * NW * 1024 + threadIdx.x * 16);
#pragma unroll
    for (int i = 0; i < PER; i++) *(lds_i32x4*)((uint32_t)(uintptr_t)lds + i * NW * 1024 + threadIdx.x * 16) = v[i];
  }
  const int chunks = D / (512 * STEP), all = T * chunks;
  // The waves move through memory side by side, a chunk each: neighbours then share HBM pages (10 % faster than a range each).
  const int first = wave, end = all, step = waves;
  const int step_rows = step / chunks, step_c = step % chunks;
  const char *g = x + lane * 16, *u = g + (long)D * 2;
  char* o = y + lane * 16;
  int row = first / chunks, c = first % chunks;
  i32x4 gn[STEP], un[STEP];
  auto load = [&]() {
    const long from = row * xs + (long)c * (STEP * 1024);
#pragma unroll
    for (int i = 0; i < STEP; i++) gn[i] = *(const i32x4*)(g + from + i * 1024);
#pragma unroll
    for (int i = 0; i < STEP; i++) un[i] = *(const i32x4*)(u + from + i * 1024);
  };
  if (first < end) load();
  __syncthreads();
  for (int it = first; it < end; it += step) {
    i32x4 ga[STEP], ua[STEP];
#pragma unroll
    for (int i = 0; i < STEP; i++) { ga[i] = gn[i]; ua[i] = un[i]; }
    char* to = o + row * ys + (long)c * (STEP * 1024);
    row += step_rows;
    c += step_c;
    if (c >= chunks) { c -= chunks; row++; }
    if (it + step < end) load();
#pragma unroll
    for (int i = 0; i < STEP; i++) {
      i32x4 v;
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = situ2(ga[i][j], ua[i][j]);
      *(i32x4*)(to + i * 1024) = v;
    }
  }
}
