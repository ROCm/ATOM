// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// Loads, conversions and waits of front.hip (gfx950).
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

#include <utility>
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef __bf16 v8b __attribute__((ext_vector_type(8)));
typedef __bf16 v2b __attribute__((ext_vector_type(2)));
#define D_ __device__ __forceinline__

template <int I, int E, class F> D_ void sfor(F&& f) {
  if constexpr (I < E) { f(std::integral_constant<int, I>{}); sfor<I + 1, E>(f); }
}
D_ uint32_t rfl(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
D_ v4i mkrsrc(uint64_t a, uint32_t bytes) {
  v4i r; r.x = rfl((uint32_t)a); r.y = rfl((uint32_t)(a >> 32) & 0xffff); r.z = rfl(bytes); r.w = (7 << 12) | (4 << 15); return r;
}
#ifndef ONCE
#define ONCE true
#endif
constexpr uint32_t OOR = 0x7ffffff0u;  // past num_records: reads zero without a memory access
// LDS DMA, 16 bytes a lane, lane i to m + 16 i. The compiler does not see it: every read of what it brings sits behind arrived().
// once: read by this CU alone (weights), so the caches need not keep it.
template <bool once = false> D_ void dma(uint32_t m, uint32_t vo, v4i rs, uint32_t so) {
  if constexpr (once) asm volatile("s_mov_b32 m0, %0\n\ts_nop 0\n\tbuffer_load_dwordx4 %1, %2, %3 offen sc0 nt lds" ::"s"(rfl(m)), "v"(vo), "s"(rs), "s"(rfl(so)) : "memory");
  else asm volatile("s_mov_b32 m0, %0\n\ts_nop 0\n\tbuffer_load_dwordx4 %1, %2, %3 offen sc0 lds" ::"s"(rfl(m)), "v"(vo), "s"(rs), "s"(rfl(so)) : "memory");
}
D_ void arrived() { asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory"); }  // every wave's DMA, for all of them
D_ void sched() { __builtin_amdgcn_sched_barrier(0); }  // nothing is scheduled across: keeps registers local
D_ v8b rd(uint32_t a) { return *(const __attribute__((address_space(3))) v8b*)(a); }
D_ v4i get(const char* p) { return *(const v4i*)p; }
D_ v4f mfma(v8b a, v8b b, v4f c) { return __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, c, 0, 0, 0); }

D_ float lo(int v) { return __builtin_bit_cast(float, v << 16); }
D_ float hi(int v) { return __builtin_bit_cast(float, (int)(v & 0xffff0000)); }
D_ float bf(float x) { return (float)(__bf16)x; }  // rounded to BF16
D_ int pack_fp8(float a, float b, float c, float d) {
  int v = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
  return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, v, true);
}
D_ float sat(float x) { return __builtin_amdgcn_fmed3f(x, -448.0f, 448.0f); }
D_ v2i fp8x8(v4i x, float inv) {  // 8 BF16 values -> 8 FP8, statically scaled
  return (v2i){pack_fp8(sat(lo(x.x) * inv), sat(hi(x.x) * inv), sat(lo(x.y) * inv), sat(hi(x.y) * inv)),
               pack_fp8(sat(lo(x.z) * inv), sat(hi(x.z) * inv), sat(lo(x.w) * inv), sat(hi(x.w) * inv))};
}
D_ __amdgpu_buffer_rsrc_t buf(const void* p) { return __builtin_amdgcn_make_buffer_rsrc((void*)p, 0, -1, (7 << 12) | (4 << 15)); }
// Each lane polls its flag at `at` in this XCD's L2 (nt: past the L1) until the flags of all of them hold launch `gen` or a later one.
D_ void await(__amdgpu_buffer_rsrc_t r, uint32_t at, uint32_t gen) {
  for (uint32_t n = 0;; n++) {
    asm volatile("" ::: "memory"); const uint32_t v = __builtin_amdgcn_raw_buffer_load_b32(r, at, 0, 2);  // the asm: else the load, not volatile, leaves the loop
    if (!__builtin_amdgcn_ballot_w64((int32_t)(v - gen) < 0)) return;
    if (n > 8000000u) __builtin_trap();  // seconds: a bug, stop loudly
  }
}
D_ bool arrived_within(__amdgpu_buffer_rsrc_t r, uint32_t at, uint32_t gen, uint32_t looks) {  // the same for `looks` looks at most; whether they did
  for (uint32_t n = 0; n < looks; n++) {
    asm volatile("" ::: "memory"); const uint32_t v = __builtin_amdgcn_raw_buffer_load_b32(r, at, 0, 2);
    if (!__builtin_amdgcn_ballot_w64((int32_t)(v - gen) < 0)) return true;
  }
  return false;
}
template <int C> D_ float ror(float v) { return __builtin_amdgcn_update_dpp(v, v, C, 0xf, 0xf, true); }  // C: 0x120 + lanes to rotate by, in each 16
template <class F> D_ float reduce16(float v, F f) { v = f(v, ror<0x128>(v)); v = f(v, ror<0x124>(v)); v = f(v, ror<0x122>(v)); return f(v, ror<0x121>(v)); }
template <class F> D_ float reduce32(float v, F f) {  // over the 32 lanes a lane belongs to
  v = reduce16(v, f); return f(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 16 << 10 | 0x1f)));
}
D_ float wave_sum(float v) {
  v = reduce32(v, [](float a, float b) { return a + b; }); const int i = __builtin_bit_cast(int, v);
  return __builtin_bit_cast(float, __builtin_amdgcn_readlane(i, 0)) + __builtin_bit_cast(float, __builtin_amdgcn_readlane(i, 32));
}
D_ float at16(v4i x, int i) { const int w = x[i >> 1]; return i & 1 ? hi(w) : lo(w); }  // value i of 8 BF16
// STAMP=1 (benches only): 100 MHz timestamps of a workgroup's wave 0, stamp(i) into slot i of 8, written to `ts` by stamps() at its end.
#ifndef STAMP
#define STAMP 0
#endif
#if STAMP
D_ uint64_t rt() { uint64_t t; asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(t)); return t; }
#define TS_ARG , uint64_t* ts
#define STAMPS uint64_t tm[8] = {}; auto stamp = [&](int i) { __atomic_signal_fence(__ATOMIC_SEQ_CST); tm[i] = rt(); };
#define STAMP_OUT(g) { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); stamp(7); if (wave == 0 && lane == 0) sfor<0, 8>([&](auto i) { ts[(g) * 8 + i] = tm[i]; }); }
#else
#define TS_ARG
#define STAMPS auto stamp = [](int) {};
#define STAMP_OUT(g)
#endif
