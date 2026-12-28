// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// What the FP8 index scorers share: LDS DMA, the 32x32x64 MFMA and the fold of its 32 heads into one logit a row and key.
// Measured on MI355X: while an MFMA runs, the waves of a SIMD share ONE vector instruction every 4 cycles, and an MFMA takes 14 cycles of
// that slot, so a row of 32 heads against 32 keys costs 4 x (32 for relu and multiply-add + 2.5 for the sum over lanes) + 28 = 166 cycles where its two
// MFMAs need 128. Hence: nothing else in the hot loop may be a vector instruction, no packed FP32 (it waits for the MFMA to end), and the order is
// fixed by volatile assembly, since the compiler otherwise puts MFMAs back to back and fills the wait for their results with s_nop.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <utility>
#ifndef STORE
#define STORE ""  // cache policy of the logits
#endif
#ifndef KEYPOL
#define KEYPOL "" // cache policy of the keys
#endif
// Wait states ahead of a buffer operation in assembly. A vector instruction that writes a scalar register needs 5 before the operation reads it, and LLVM, which
// reloads spilled scalars with v_readlane, counts none for assembly. Measured on MI355X: without them a store right behind the reload goes through the OLD
// descriptor (old value read in 56 to 85 % of loads at 0-2 wait states for the scalar offset, in over 99 % for the descriptor's address, in none at 5).
// "s_nop 4\n\t" for a kernel whose build spills scalars; a disassembly check tells (0 costs nothing and is right as long as none is reloaded next to its use).
#ifndef SGPR_GAP
#define SGPR_GAP ""
#endif
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v16i __attribute__((ext_vector_type(16)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v16f __attribute__((ext_vector_type(16)));
#define D_ __device__ __forceinline__
#define LDSP __attribute__((address_space(3)))
// A lane offset past any descriptor below: loads return 0 and stores are dropped, but vmcnt counts them. Measured on MI355X: the range check is
// lane offset >= num_records - scalar offset (the ISA guide, 9.1.5.1, leaves the scalar offset out). Nothing may be added to OOB: it would wrap.
constexpr uint32_t OOB = 0xfffffff0u;
template <int I> using ic = std::integral_constant<int, I>;
template <int I, int E, class F> D_ void sfor(F&& f) { if constexpr (I < E) { f(ic<I>{}); sfor<I + 1, E>(f); } }
template <int N> D_ void vmwait() { static_assert(N >= 0 && N < 64, "vmcnt"); asm volatile("s_waitcnt vmcnt(%0)" ::"i"(N) : "memory"); }
D_ uint32_t rfl(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
D_ uint64_t rt() { uint64_t t; asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(t)); return t; }
D_ v4i mkrsrc(uint64_t a, uint32_t bytes) { v4i r; r.x = rfl((uint32_t)a); r.y = rfl((uint32_t)(a >> 32) & 0xffff); r.z = rfl(bytes); r.w = (7 << 12) | (4 << 15); return r; }
D_ void bar() { asm volatile("s_barrier" ::: "memory"); }
D_ void lgkm0() { asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); }
// LLVM takes the result of an inline assembly load for ready at once: it would copy or use it ahead of the wait, and give its registers to something
// else if no use follows, which the load then overwrites. So every such value goes through landed() after a wait, on every path (volatile assembly
// keeps its order), whether it is needed there or not.
template <class T> D_ void landed(T& v) { asm volatile("" : "+v"(v)); }
template <class T> D_ void landed_s(T& v) { asm volatile("" : "+s"(v)); }
// Scalar loads past num_records return 0 instead of reading on.
D_ v16i sload16(v4i rs, uint32_t so) { v16i v; asm volatile("s_buffer_load_dwordx16 %0, %1, %2" : "=&s"(v) : "s"(rs), "s"(rfl(so)) : "memory"); return v; }
D_ v2i sload2(v4i rs, uint32_t so) { v2i v; asm volatile("s_buffer_load_dwordx2 %0, %1, %2" : "=&s"(v) : "s"(rs), "s"(rfl(so)) : "memory"); return v; }
// LLVM does not see the next three as memory operations: every vmcnt wait on them is counted by hand.
D_ void dma16(uint32_t m, uint32_t vo, v4i rs, uint32_t so) { asm volatile(SGPR_GAP "s_mov_b32 m0, %0\n\ts_nop 0\n\tbuffer_load_dwordx4 %1, %2, %3 offen " KEYPOL " lds" :: "s"(m), "v"(vo), "s"(rs), "s"(so) : "memory"); }
D_ void dma4(uint32_t m, uint32_t vo, v4i rs, uint32_t so) { asm volatile(SGPR_GAP "s_mov_b32 m0, %0\n\ts_nop 0\n\tbuffer_load_dword %1, %2, %3 offen " KEYPOL " lds" :: "s"(m), "v"(vo), "s"(rs), "s"(so) : "memory"); }
D_ void put(v4i rs, uint32_t vo, float v) { asm volatile(SGPR_GAP "buffer_store_dword %0, %1, %2, 0 offen " STORE :: "v"(v), "v"(vo), "s"(rs) : "memory"); }
D_ v4i get16(const void* p, uint32_t off) { v4i v; asm volatile("global_load_dwordx4 %0, %1, %2" : "=v"(v) : "v"(off), "s"(p) : "memory"); return v; }
D_ v8i cat(v4i a, v4i b) { return (v8i){a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}; }
// Lane layout of the 32x32x64 MFMA: lane n + 32 h holds key (or head) n; of its 128 bytes the 16-byte chunks h and 2 + h go to the first MFMA of a
// row, 4 + h and 6 + h to the second. Output i of the lane is head 8 (i / 4) + 4 h + i % 4 against key n.
struct Row { v8i a, b; float w[16]; };
// A row comes through LDS: 8 KB for the 4 waves that hold it, one KB a DMA of one wave. KB 0-3: 8 heads each, chunk c of head k at c ^ (k & 7), so that
// the 8 lanes LDS serves at a time hit different banks. KB 4-7: the 16 bytes of weights each lane wants, once a lane for the same reason.
constexpr int ROW_KB = 8;
D_ void request_row_kb(uint32_t kb, uint32_t to, v4i rq, uint32_t q, v4i rw, uint32_t w, uint32_t lane, uint32_t h) {  // one vmcnt operation
  const bool heads = kb < 4;
  if (heads) dma16(rfl(to + kb * 1024), (lane >> 3) * 128 + 16 * ((lane & 7) ^ ((lane >> 3) & 7)), rq, rfl(q + kb * 1024));
  else dma16(rfl(to + kb * 1024), h * 16, rw, rfl(w + (kb - 4) * 32));
}
D_ void take_row(Row& r, uint32_t at, uint32_t lane) {
  const uint32_t n = lane & 31, h = lane >> 5; v4i q[4];
  sfor<0, 4>([&](auto j) { q[j] = *(const LDSP v4i*)(at + n * 128 + 16 * ((2 * j + h) ^ (n & 7))); });
  r.a = cat(q[0], q[1]); r.b = cat(q[2], q[3]);
  sfor<0, 4>([&](auto k) { const v4f x = *(const LDSP v4f*)(at + (4 + k) * 1024 + lane * 16); sfor<0, 4>([&](auto i) { r.w[4 * k + i] = x[0 + i]; }); });
}
struct RowLoads { v4i q[4], w[4]; };  // a row on its way to the registers without LDS: eight vmcnt operations
D_ void load_row(RowLoads& l, const char* q, const char* w, uint32_t n, uint32_t h) {
  sfor<0, 4>([&](auto k) { l.q[k] = get16(q, n * 128 + h * 16 + 32 * k); }); sfor<0, 4>([&](auto k) { l.w[k] = get16(w, h * 16 + 32 * k); });
}
D_ void row_landed(Row& r, RowLoads& l) {
  sfor<0, 4>([&](auto k) { landed(l.q[k]); landed(l.w[k]); }); r.a = cat(l.q[0], l.q[1]); r.b = cat(l.q[2], l.q[3]);
  sfor<0, 4>([&](auto k) { const v4f x = __builtin_bit_cast(v4f, l.w[k]); sfor<0, 4>([&](auto i) { r.w[4 * k + i] = x[0 + i]; }); });
}
// ---- the hot loop's pieces, volatile assembly so that they issue in the order written. LLVM does not look inside for hazards, they are counted here:
// the last register of an MFMA is readable 20 wait states after its issue.
struct Tile { v8i a, b; float s; };
D_ void mf1(v16f& acc, v8i q, v8i k) { asm volatile("v_mfma_f32_32x32x64_f8f6f4 %0, %1, %2, 0" : "=v"(acc) : "v"(q), "v"(k)); }     // key bytes 0-63, from zero
D_ void mf2(v16f& acc, v8i q, v8i k) { asm volatile("v_mfma_f32_32x32x64_f8f6f4 %0, %1, %2, %0" : "+v"(acc) : "v"(q), "v"(k)); }   // key bytes 64-127, on top
// A tile's keys from LDS: four 16-byte chunks and the scale. Ready after an lgkmcnt wait and landed(TileLoads).
struct TileLoads { v4i c[4]; float s; };
D_ v4i lds16(uint32_t a, uint32_t o) { v4i v; asm volatile("ds_read_b128 %0, %1 offset:%2" : "=v"(v) : "v"(a), "i"(o) : "memory"); return v; }
D_ float lds4(uint32_t a, uint32_t o) { float v; asm volatile("ds_read_b32 %0, %1 offset:%2" : "=v"(v) : "v"(a), "i"(o) : "memory"); return v; }
D_ void tile_landed(Tile& k, TileLoads& l) { sfor<0, 4>([&](auto j) { landed(l.c[j]); }); landed(l.s); k.a = cat(l.c[0], l.c[1]); k.b = cat(l.c[2], l.c[3]); k.s = l.s; }
// The 16 heads a lane holds of a row in two chains, c0 heads 0-7 and c1 heads 8-15; in halves, so that the next row's second MFMA goes between them.
#define HEAD(OP, T, X, S, W) "v_max_f32_e32 " T ", 0, " X "\n\t" OP " " S ", " T ", " W "\n\t"
#define FOLD(OP) HEAD(OP, "%2", "%4", "%0", "%12") HEAD(OP, "%3", "%5", "%1", "%13") HEAD("v_fmac_f32_e32", "%2", "%6", "%0", "%14") HEAD("v_fmac_f32_e32", "%3", "%7", "%1", "%15") \
  HEAD("v_fmac_f32_e32", "%2", "%8", "%0", "%16") HEAD("v_fmac_f32_e32", "%3", "%9", "%1", "%17") HEAD("v_fmac_f32_e32", "%2", "%10", "%0", "%18") HEAD("v_fmac_f32_e32", "%3", "%11", "%1", "%19")
#define EIGHT(x, i) "v"((x)[i]), "v"((x)[i + 8]), "v"((x)[i + 1]), "v"((x)[i + 9]), "v"((x)[i + 2]), "v"((x)[i + 10]), "v"((x)[i + 3]), "v"((x)[i + 11])
D_ void fold1(const v16f acc, const Row& r, float& c0, float& c1) { float t0, t1; asm volatile(FOLD("v_mul_f32_e32") : "=&v"(c0), "=&v"(c1), "=&v"(t0), "=&v"(t1) : EIGHT(acc, 0), EIGHT(r.w, 0)); }
D_ float fold2(const v16f acc, const Row& r, float c0, float c1) {
  float t0, t1; asm volatile(FOLD("v_fmac_f32_e32") "v_add_f32_e32 %0, %0, %1" : "+&v"(c0), "+&v"(c1), "=&v"(t0), "=&v"(t1) : EIGHT(acc, 4), EIGHT(r.w, 4)); return c0;
}
template <int N> D_ void nops() { asm volatile("s_nop %0" ::"i"(N - 1)); }
// Lanes 0-31 hold one half of the heads, 32-63 the other: lanes 0-31 leave with row x's logit, 32-63 with row y's.
D_ float tail(float x, float y, float sc) {
  asm volatile("s_nop 1\n\tv_permlane32_swap_b32 %0, %1\n\ts_nop 0\n\tv_add_f32_e32 %0, %0, %1\n\tv_mul_f32_e32 %0, %2, %0" : "+&v"(x), "+&v"(y) : "v"(sc));
  return x;
}
