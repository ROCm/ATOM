// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// AITER's mxfp4_moe_sort_kernel for wide batches (gfx950, topk 1): the C = cols / 32 MX scale bytes of every sorted row,
// in the tile order of the A4W4 MoE GEMMs.  Byte (row x, column y) goes to
//   (x / 32) 32 C + (y / 8) 256 + (y % 4) 64 + (x % 16) 4 + (y % 8) / 4 * 2 + (x % 32) / 16.
// One wave a tile of 32 rows: lane L = 16 c + x % 16 builds the dword (columns 8 b + c and + 4 of rows x and x + 16) of each
// 256-byte block b, so a store instruction covers one block; the stock kernel stores single bytes at this size.
// Rows without a token inside a tile that has some are written as zeros; tiles without any are left alone.
#include <hip/hip_runtime.h>
#include <stdint.h>
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
#ifndef C
#define C 112
#endif
#ifndef NW
#define NW 4
#endif
static_assert(C % 16 == 0, "rows are read 16 bytes at a time");

extern "C" __global__ void __launch_bounds__(NW * 64)
scale_sort(char* __restrict__ out, const char* __restrict__ scale, const int* __restrict__ ids, const int* __restrict__ num_valid, int tokens) {
  const int lane = threadIdx.x & 63, tile = __builtin_amdgcn_readfirstlane(blockIdx.x * NW + (threadIdx.x >> 6)), valid = *num_valid, c = lane >> 4;
  if (tile * 32 >= valid) return;
  const int r = tile * 32 + (lane & 15);
  int ta = r < valid ? ids[r] & 0xffffff : tokens, tb = r + 16 < valid ? ids[r + 16] & 0xffffff : tokens;
  const unsigned ma = ta < tokens ? ~0u : 0u, mb = tb < tokens ? ~0u : 0u;
  ta = ta < tokens ? ta : 0;
  tb = tb < tokens ? tb : 0;
  u32x4 a[C / 16], b[C / 16];
#pragma unroll
  for (int i = 0; i < C / 16; i++) a[i] = *(const u32x4*)(scale + (long)ta * C + i * 16);
#pragma unroll
  for (int i = 0; i < C / 16; i++) b[i] = *(const u32x4*)(scale + (long)tb * C + i * 16);
  const unsigned lo = 0x0c0c0400u + c * 0x101u, hi = 0x04000c0cu + c * 0x1010000u;  // v_perm_b32: bytes c of two dwords, zeros
  char* o = out + (long)tile * 32 * C + lane * 4;
#pragma unroll
  for (int y = 0; y < C / 8; y++) {
    const unsigned a0 = a[y >> 1][(y & 1) * 2] & ma, a1 = a[y >> 1][(y & 1) * 2 + 1] & ma, b0 = b[y >> 1][(y & 1) * 2] & mb, b1 = b[y >> 1][(y & 1) * 2 + 1] & mb;
    *(unsigned*)(o + y * 256) = __builtin_amdgcn_perm(b0, a0, lo) | __builtin_amdgcn_perm(b1, a1, hi);
  }
}
