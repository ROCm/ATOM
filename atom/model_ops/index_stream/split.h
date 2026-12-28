// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// How the 256 workgroups of index_decode share the keys. Also compiled on the host by tests/index_stream_split.cpp.
// A run is a contiguous piece of one request's steps (128 keys each). With runs of at most T steps request b needs ceil(steps_b / T) workgroups; the
// shortest T whose sum fits GROUPS makes the longest run, hence the launch, as short as whole steps allow, however uneven the requests are.
#pragma once
#include <stdint.h>
#ifdef SPLIT_HOST
#include <math.h>
#define SPLIT_ static inline
#define SPLIT_CEIL ceilf
#else
#define SPLIT_ __device__ __forceinline__
#define SPLIT_CEIL __builtin_ceilf
#endif
constexpr uint32_t STEP_KEYS = 128, GROUPS = 256, CANDIDATES = 64;

SPLIT_ uint32_t steps_for(uint32_t length) { return (length + STEP_KEYS - 1) / STEP_KEYS; }
// Candidate c (a lane) tries T = shortest + c * increment. ceil(x / T) <= x / T + 1, so T = total / (GROUPS - B) always fits: the last candidate reaches it.
SPLIT_ uint32_t shortest_run(uint32_t total) { return (total + GROUPS - 1) / GROUPS; }
SPLIT_ uint32_t run_increment(uint32_t total, uint32_t requests) {
  const uint32_t lo = shortest_run(total), hi = (total + GROUPS - requests - 1) / (GROUPS - requests);
  return hi > lo ? (hi - lo + CANDIDATES - 2) / (CANDIDATES - 1) : 1;
}
// What one candidate knows after looking at requests 0 .. b: workgroups used, and which request (and its first workgroup) workgroup g would serve.
struct Candidate { float inverse; int used, request, first; };
// ceil(steps / T) as ceil((steps - 1/2) / T): exact while steps < 2^21, and 0 for 0 steps
SPLIT_ int runs_of(float steps, float inverse) { return (int)SPLIT_CEIL((steps - 0.5f) * inverse); }
SPLIT_ void consider(Candidate& c, float steps, int b, int g) {
  const int end = c.used + runs_of(steps, c.inverse);
  const bool mine = g >= c.used && g < end;
  c.request = mine ? b : c.request; c.first = mine ? c.used : c.first; c.used = end;
}
// Run i of `runs` over `steps` steps starts here; runs differ by at most one step. i * steps < 2^24.
SPLIT_ uint32_t run_start(uint32_t steps, uint32_t runs, uint32_t i) { return ((i * steps) & 0xffffff) / (runs & 0xffff); }
