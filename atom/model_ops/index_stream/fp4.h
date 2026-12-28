// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// What the top-k kernels of an FP4 index share: the vectors of their linear term, MXFP6 values that an MFMA multiplies with MXFP4 keys.
#pragma once
#include "common.h"
typedef int v6i __attribute__((ext_vector_type(6)));  // 32 values of E2M3
// 32 values to E2M3 under a scale, u[i] and v[i] as numbers 2 i and 2 i + 1. In assembly, since the instruction writes its result in several passes and LLVM does not know: its builtin put the result
// on top of the scale (measured: wrong but for the first two values). "&" keeps it off every source.
D_ v6i to_e2m3(v16f u, v16f v, float scale) { v6i c; asm("v_cvt_scalef32_2xpk16_fp6_f32 %0, %1, %2, %3\n\ts_nop 1" : "=&v"(c) : "v"(u), "v"(v), "v"(scale)); return c; }
