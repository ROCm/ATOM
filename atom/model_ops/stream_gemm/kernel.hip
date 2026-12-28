// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// BF16 stream GEMM for decode rows on gfx950:  C[M, N] = A[M, K] @ B[N, K]^T, fp32 accumulate, one rounding to BF16.
//
// A decode GEMM reads its weight once, so its time is the weight's trip from HBM plus whatever the kernel adds. What this one does about the second part:
//  * WGS workgroups, one a CU, each with a band of columns (N cut in units of 4, so no CU gets more than 4 columns above the mean) over one of S equal
//    chunks of K. A CU moves about 65-85 KB/us in all, rows of A included: S is what keeps M * K / S small beside the weight.
//  * LW loader waves stream the band into an LDS ring of DB blocks (KBLK k elements each); their vmcnt sees weight loads only. CW compute waves own 16 rows
//    each and stream them through a private ring of DA blocks. One barrier a block. An MFMA's operands leave LDS while the MFMAs of the step before run.
//  * the 32 CUs of an XCD start at different K blocks and wrap, so they do not ask the L2 for the same rows of A at once.
//  * S > 1: the S workgroups of a band have ids 8 apart, which is one XCD (workgroups go round robin over the 8 XCDs). They meet on an atomic counter in
//    that XCD's L2; each then sums 1 / S of the 16x16 fragments over the S partials in chunk order. Deterministic.
//
// NORM and TOPK fold neighbouring launches in: fused.h.  GATE=1 (B is Kimi-K3.1's g_proj, N = 96 heads x 128): C = sigmoid(A B^T) * V with V = the attention
// output O [M, 96, 512] through W_V [96, 128, 512], a second product over the same columns. Its blocks of W_V lead B's through the weight ring, the rows of O
// those of A, so it runs while B's first blocks are on their way; its partial sums are halves of the tile the S chunks exchange.
//
// Compile-time: MR rows (multiple of 16), NN, KK, S, WGS, KBLK, CW = MR / 16, LW, DB, DA.  STAMP=1 writes four 100 MHz timestamps a workgroup to ts.
#include <hip/hip_runtime.h>

#include <utility>
#ifndef STAMP
#define STAMP 0
#endif
#ifndef SITU
#define SITU 0  // 1: B is [gate | up] (N even) and C [M, N / 2] = beta tanh(gate / beta) sigmoid(gate) * lb tanh(up / lb), act = {beta, 1 / beta, lb, 1 / lb}
#endif
#ifndef NORM
#define NORM 0  // these two: fused.h
#endif
#ifndef TOPK
#define TOPK 0
#endif
#ifndef GATE
#define GATE 0
#endif
#ifndef RGROUPS
#define RGROUPS 64
#endif
#ifndef DL
#define DL DB  // TOPK: blocks a loader beside the router keeps on the way, of the ring's DB
#endif
typedef int v4i __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef __bf16 v8b __attribute__((ext_vector_type(8)));
typedef __bf16 v4b __attribute__((ext_vector_type(4)));
#define D_ __device__ __forceinline__
constexpr int CPR = KBLK / 8, RPL = 64 / CPR;  // 16-byte chunks of a row in a block; rows one 1 KB DMA covers
constexpr int KL = KK / S / KBLK, UNIT = 4, NB = WGS / S, HALVES = SITU ? 2 : 1, OC = NN / HALVES;  // OC columns of C
#if TOPK
constexpr int RB = RGROUPS / S, LC = NN - 896, LB = NB - RB, BC = ((LC / UNIT + LB - 1) / LB) * UNIT;  // bands of the router, of the rest; widest band
static_assert(HALVES == 1 && S > 1 && RGROUPS % (8 * S) == 0 && 896 % (RB * UNIT) == 0 && 896 / RB <= BC, "router bands: eight abreast");
#else
constexpr int BC = ((OC / UNIT + NB - 1) / NB) * UNIT;  // widest band (of each half)
#endif
constexpr int HF = (BC + 15) / 16, HR = HALVES == 1 ? BC : HF * 16;  // fragments a half, LDS rows a half
constexpr int BF = HALVES * HF, BR = HALVES * HR, BL = (BR + RPL - 1) / RPL, BSZ = BL * 1024;
constexpr int PH = SITU || GATE ? 2 : 1;  // sums behind a column of C
constexpr int KV = 512, VL = GATE ? KV / S / KBLK : 0;  // GATE: K of W_V, its blocks a workgroup
constexpr int WR = MR / CW, AF = WR / 16, AL = WR / RPL, ASZ = AL * 1024, STEPS = KBLK / 32;
constexpr int LDSB = DB * BSZ + CW * DA * ASZ;
static_assert(32 % S == 0 && (S == 1 || WGS == 256) && WGS % 256 == 0, "S chunks of a band must share an XCD and be resident together");
static_assert(NN % UNIT == 0 && KK % (S * KBLK) == 0 && WR % 16 == 0 && LDSB <= 160 * 1024 && DB >= 2 && DA >= 2 && KL >= DB && KL >= DA, "shape");
constexpr int GAIN = NORM ? (KK / S * 2 + 1023) / 1024 * 1024 : 0;  // NORM: the gain of this chunk of K, behind the rings
static_assert(LDSB + GAIN <= 160 * 1024 && (!NORM || (S > 1 && AF == 1)) , "fused parts");
static_assert(!GATE || (NN == 96 * 128 && BC == 96 && AF == 1 && !(SITU || NORM || TOPK) && KV % (S * KBLK) == 0 && VL < DB), "gate");
static __shared__ char lds[LDSB + GAIN] __attribute__((aligned(1024)));

template <int I, int E, class F> D_ void sfor(F&& f) {
  if constexpr (I < E) { f(std::integral_constant<int, I>{}); sfor<I + 1, E>(f); }
}
template <int N> D_ void vmwait() {
  static_assert(N >= 0 && N < 64, "vmcnt");
  asm volatile("s_waitcnt vmcnt(%0)" ::"i"(N) : "memory");
}
D_ uint32_t rfl(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
D_ uint64_t rt() { uint64_t t; asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(t)); return t; }
D_ v4i mkrsrc(uint64_t a, uint32_t bytes) {
  v4i r; r.x = rfl((uint32_t)a); r.y = rfl((uint32_t)(a >> 32) & 0xffff); r.z = rfl(bytes); r.w = (7 << 12) | (4 << 15); return r;
}
// LDS DMA, 16 bytes a lane, lane i to m0 + 16 i. The compiler does not see it: every read of the ring sits behind a counted vmcnt wait and a barrier.
template <int WEIGHT> D_ void dma(uint32_t m, uint32_t vo, v4i rs, uint32_t so) {
  if constexpr (WEIGHT) asm volatile("s_mov_b32 m0, %0\n\ts_nop 0\n\tbuffer_load_dwordx4 %1, %2, %3 offen sc0 nt lds" ::"s"(rfl(m)), "v"(vo), "s"(rs), "s"(rfl(so)) : "memory");
  else asm volatile("s_mov_b32 m0, %0\n\ts_nop 0\n\tbuffer_load_dwordx4 %1, %2, %3 offen sc0 lds" ::"s"(rfl(m)), "v"(vo), "s"(rs), "s"(rfl(so)) : "memory");
}
// Atomics are done in this XCD's L2 and never sit in a CU's L1.
D_ uint32_t l2add(uint32_t* p, uint32_t v) {
  uint32_t o; asm volatile("global_atomic_add %0, %1, %2, off sc0\n\ts_waitcnt vmcnt(0)" : "=v"(o) : "v"(p), "v"(v) : "memory"); return o;
}
D_ void sched() { __builtin_amdgcn_sched_barrier(0); }
D_ void bar() { asm volatile("s_barrier" ::: "memory"); }
// Chunk c of row r sits at c ^ swz(r) of its row in LDS, so the 16 rows of a fragment hit different banks.
D_ uint32_t swz(uint32_t r) { return CPR == 8 ? (r >> 1) & 7 : r & 15; }
D_ v8b rd(uint32_t a) { return *(const __attribute__((address_space(3))) v8b*)(a); }

#define FUSED (NORM || TOPK || GATE)
#if FUSED
#include "fused.h"
#define EXT_ARG , Ext x
#else
#define EXT_ARG
#endif

// The declared size is what gives a wave its registers: for an unknown one the compiler assumes 1024 threads and stops at 128 VGPRs (wide bands spill).
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(64 * (CW + LW), 64 * (CW + LW)))) void stream_gemm(char* C, const char* A, const char* B, uint32_t M, uint64_t* ts, char* WS, uint32_t* SEM, uint32_t LDA, float4 act EXT_ARG) {
#if STAMP
  uint64_t t0 = rt(), t1 = 0, t2 = 0, th = 0;
#endif
  uint32_t lane = threadIdx.x & 63, wv = rfl(threadIdx.x >> 6), g = rfl(blockIdx.x), L0 = rfl((uint32_t)(uintptr_t)&lds[0]);
#if GATE  // four bands share three heads: on one XCD, which then reads those heads' rows of O once
  uint32_t ks = (g >> 3) % S, j = (g >> 3) / S, band = ((j >> 2) * 8 + (g & 7)) * 4 + (j & 3);
#else
  uint32_t ks = (g >> 3) % S, band = (g >> 3) / S * 8 + (g & 7);
#endif
#if TOPK
  const bool router = g < RG;  // = band < RB
  auto edge = [&](uint32_t b) { return NR + b * (LC / UNIT) / LB * UNIT; };
  uint32_t c0 = router ? band * (NR / RB) : edge(band - RB), c1 = router ? c0 + NR / RB : edge(band - RB + 1), nc = c1 - c0;
#else
  uint32_t c0 = (uint32_t)((uint64_t)band * (OC / UNIT) / NB) * UNIT, c1 = (uint32_t)((uint64_t)(band + 1) * (OC / UNIT) / NB) * UNIT, nc = c1 - c0;
#endif
  constexpr uint32_t BS = KK * 2, OOR = 0x7ffffff0u, KB = KBLK * 2;  // OOR: past num_records, reads zero without a memory access
  uint32_t k0 = rfl((GATE ? band >> 3 : (g >> 3) / S) * KL / (WGS / 8 / S)) * KB;  // GATE: g_proj's sums in the order of a launch of its own
  auto adv = [&](uint32_t so) { so += KB; return so == BS / S ? 0u : so; };
#if !FUSED
  uint32_t goal = 0;  // the band's arrival count once this launch's S chunks are in: from a ticket, so nothing is ever reset
  if constexpr (S > 1) if (wv == 0 && lane == 0) goal = l2add(SEM + band * 32, 1) / S * S + S;
#endif

  if (wv >= CW) {  // ------------------------------------------------ loader waves
    v4i rb = mkrsrc((uint64_t)B + (uint64_t)c0 * BS + ks * (BS / S), (nc + (HALVES - 1) * OC) * BS);
    auto body = [&](auto lw, auto depth) {
      constexpr int G = decltype(depth)::value;  // blocks in the ring or on the way
      constexpr int W = decltype(lw)::value, Q = (BL - W + LW - 1) / LW;  // this wave's loads a block
      uint32_t vo[Q];
#if FUSED
      static_assert((G - 1) * Q <= 63, "a wave counts 63 loads on the way; what more would do is not documented");
#endif
      sfor<0, Q>([&](auto q) { uint32_t r = (q * LW + W) * RPL + lane / CPR, c = lane % CPR, h = r / HR, i = r % HR; vo[q] = i < nc ? (i + h * OC) * BS + ((c ^ swz(r)) * 16) : OOR; });
      auto issue = [&](uint32_t slot, uint32_t so) { sfor<0, Q>([&](auto q) { dma<1>(L0 + slot * BSZ + (q * LW + W) * 1024, vo[q], rb, so); }); };
#if NORM
      if constexpr (W == 0) { v4i rg = mkrsrc((uint64_t)x.nw + ks * (KK / S * 2), KK / S * 2); sfor<0, GAIN / 1024>([&](auto q) { dma<0>(L0 + LDSB + q * 1024, lane * 16 + q * 1024, rg, 0); }); }
#endif
      uint32_t so = k0, slot = G - 1;
#if GATE
      uint32_t vv[Q]; v4i rv = mkrsrc((uint64_t)x.wv + (uint64_t)c0 * KV * 2 + ks * (KV * 2 / S), nc * KV * 2);
      sfor<0, Q>([&](auto q) { uint32_t r = (q * LW + W) * RPL + lane / CPR, c = lane % CPR; vv[q] = r < nc ? r * KV * 2 + ((c ^ swz(r)) * 16) : OOR; });
      sfor<0, VL>([&](auto i) { sfor<0, Q>([&](auto q) { dma<1>(L0 + i * BSZ + (q * LW + W) * 1024, vv[q], rv, i * KB); }); });
#endif
      sfor<VL, G - 1>([&](auto i) { issue(i, so); so = adv(so); });
      vmwait<(G - 2) * Q>();
      for (int it = 0; it < VL + KL - (G - 1); it++) {
        bar(); issue(slot, so); slot = slot + 1 == DB ? 0 : slot + 1; so = adv(so);
        vmwait<(G - 2) * Q>();
      }
      sfor<0, G - 1>([&](auto i) { bar(); if constexpr (i + 1 < G - 1) vmwait<(G - 3 - i) * Q>(); });
    };
#if TOPK
    // Of a full HBM a CU gets the share it has requests on the way: the router's go deeper, so that its logits are done while the others still stream.
    sfor<0, LW>([&](auto lw) { if (wv == CW + lw) { if (DL == DB || router) body(lw, std::integral_constant<int, DB>{}); else body(lw, std::integral_constant<int, DL>{}); } });
#else
    sfor<0, LW>([&](auto lw) { if (wv == CW + lw) body(lw, std::integral_constant<int, DB>{}); });
#endif
#if !FUSED
    if constexpr (S > 1) { bar(); bar(); }
#endif
    return;
  }
  // ---------------------------------------------------------------------------------- compute waves
  uint32_t m0 = wv * WR, AB = L0 + DB * BSZ + wv * DA * ASZ, vo[AL];
  v4i ra = mkrsrc((uint64_t)A + ks * (BS / S), M * LDA);
  sfor<0, AL>([&](auto q) { uint32_t r = q * RPL + lane / CPR, c = lane % CPR; vo[q] = m0 + r < M ? (m0 + r) * LDA + ((c ^ swz(r)) * 16) : OOR; });
  auto issue = [&](uint32_t slot, uint32_t so) { sfor<0, AL>([&](auto q) { dma<0>(AB + slot * ASZ + q * 1024, vo[q], ra, so); }); };
  uint32_t so = k0;
#if !GATE
  sfor<0, DA - 1>([&](auto i) { issue(i, so); so = adv(so); });
#endif
#if TOPK
  Ahead extra{}; if (router) extra = ahead(x, wv % PW, lane);
#endif
#if FUSED
  const uint32_t band_line = band * 256 + wv * 32, launches = S > 1 ? __builtin_amdgcn_raw_buffer_load_b32(buf(x.flags), band_line + ks * 4, 0, NT) : 0;
#endif
  v4f acc[AF * HF * PH];  // [row fragment][gate, up][column fragment]; GATE: the V-up's behind B's
  sfor<0, AF * HF * PH>([&](auto i) { acc[i] = (v4f)(0.f); });
  uint32_t fr = lane & 15, fk = lane >> 4, pa[STEPS];
  sfor<0, STEPS>([&](auto s) { pa[s] = fr * (KBLK * 2) + (((s * 4 + fk) ^ swz(fr)) * 16); });
  struct Ops {
    v8b b[BF], a[AF];
#if NORM
    v8b w;
#endif
  } op, nx;
#if NORM
  uint32_t ko = k0;  // K offset of the block being read, bytes
  float sq = 0.f;    // over this lane's 8 columns a step of row fr
  auto gain = [&](Ops& o) {
    v8b r;
    sfor<0, 4>([&](auto e) {
      constexpr int i = decltype(e)::value * 2; v2b a, w; a.x = o.a[0][i]; a.y = o.a[0][i + 1]; w.x = o.w[i]; w.y = o.w[i + 1];
      sq = __builtin_amdgcn_fdot2_f32_bf16(a, a, sq, false);
      v2b t = __builtin_convertvector(__builtin_convertvector(a, v2f) * __builtin_convertvector(w, v2f), v2b); r[i] = t.x; r[i + 1] = t.y;
    });
    o.a[0] = r; sched();
  };
#define GAIN_OF(o) gain(o);
#else
#define GAIN_OF(o)
#endif
  auto rdop = [&](Ops& o, uint32_t bs, uint32_t as, auto s) {  // swz() repeats every 16 rows: one offset serves all fragments
    uint32_t bb = L0 + bs * BSZ + pa[s], ab = AB + as * ASZ + pa[s];
    sfor<0, AF>([&](auto i) { o.a[i] = rd(ab + i * 16 * KBLK * 2); });
#if NORM
    o.w = rd(L0 + LDSB + ko + (s * 4 + fk) * 16);
#endif
    sfor<0, BF>([&](auto j) { o.b[j] = rd(bb + j * 16 * KBLK * 2); });
    sched();
  };
  auto mul = [&](const Ops& o) {
    sfor<0, AF>([&](auto i) { sfor<0, BF>([&](auto j) { acc[i * BF + j] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(o.b[j], o.a[i], acc[i * BF + j], 0, 0, 0); }); });
    sched();
  };
  std::integral_constant<int, 0> first;
  uint32_t bs = 0, as = 0, ws = 0;
#if GATE
  // The V-up. A band of 96 columns lies in one head or two: NF of its fragments in the first. A pass multiplies a block of W_V with one head's rows of O.
  auto lead = [&](auto nf) {
    constexpr int NF = decltype(nf)::value, HD = NF < HF ? 2 : 1, VP = HD * VL;
    v4i ro = mkrsrc((uint64_t)x.o + (uint64_t)(c0 / 128) * KV * 2 + ks * (KV * 2 / S), M * x.ldo - (c0 / 128) * KV * 2 - ks * (KV * 2 / S));
    uint32_t vp[AL]; sfor<0, AL>([&](auto q) { uint32_t r = q * RPL + lane / CPR, c = lane % CPR; vp[q] = m0 + r < M ? (m0 + r) * x.ldo + ((c ^ swz(r)) * 16) : OOR; });
    auto load = [&](auto n) {  // block n of the ring of rows
      constexpr int i = decltype(n)::value;
      if constexpr (i < VP) sfor<0, AL>([&](auto q) { dma<0>(AB + i % DA * ASZ + q * 1024, vp[q], ro, i % HD * KV * 2 + i / HD * KB); });
      else { issue(i % DA, so); so = adv(so); }
    };
    sfor<0, DA - 1>(load);
    vmwait<(DA - 2) * AL>(); bar();
    load(std::integral_constant<int, DA - 1>{});
    sfor<0, VP>([&](auto p) {
      constexpr int hd = p % HD, v = p / HD, J0 = hd ? NF : 0, J1 = hd ? HF : NF;
      auto rdv = [&](Ops& o, auto s) { o.a[0] = rd(AB + p % DA * ASZ + pa[s]); sfor<J0, J1>([&](auto j) { o.b[j] = rd(L0 + v * BSZ + pa[s] + j * 16 * KBLK * 2); }); sched(); };
      auto mulv = [&](const Ops& o) { sfor<J0, J1>([&](auto j) { acc[HF + j] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(o.b[j], o.a[0], acc[HF + j], 0, 0, 0); }); sched(); };
      rdv(op, first);
      sfor<1, STEPS>([&](auto s) { rdv(nx, s); mulv(op); op = nx; });
      asm volatile("s_waitcnt vmcnt(%0) lgkmcnt(0)" ::"i"((DA - 2) * AL) : "memory");  // the next rows are in, this pass's operands in registers
      if constexpr (hd == HD - 1) bar();
      load(std::integral_constant<int, p + DA>{});
      mulv(op);
    });
    as = ws = VP % DA;
  };
  const uint32_t left = 8 - c0 / 16 % 8;  // fragments to the end of the first head
  if (left == 2) lead(std::integral_constant<int, 2>{}); else if (left == 4) lead(std::integral_constant<int, 4>{}); else lead(std::integral_constant<int, HF>{});
  bs = VL % DB;
  rdop(op, bs, as, first);
#else
  vmwait<(DA - 2) * AL>(); bar();
  rdop(op, 0, 0, first); GAIN_OF(op)
  issue(DA - 1, so); so = adv(so);  // every slot of A is in flight now
#endif
  // The rest of one block; with `more`: its reads are in registers, so meet the loader (its slot is free), refill A, read the next block's first step.
  auto block = [&](auto wait, auto refill, auto more) {
    sfor<1, STEPS>([&](auto s) { rdop(nx, bs, as, s); mul(op); GAIN_OF(nx) op = nx; });
    if constexpr (more) {
      asm volatile("s_waitcnt vmcnt(%0) lgkmcnt(0)" ::"i"(decltype(wait)::value) : "memory"); bar();
      if constexpr (refill) { issue(ws, so); ws = ws + 1 == DA ? 0 : ws + 1; so = adv(so); }
      bs = bs + 1 == DB ? 0 : bs + 1; as = as + 1 == DA ? 0 : as + 1;
#if NORM
      ko = adv(ko);
#endif
      rdop(nx, bs, as, first); mul(op); GAIN_OF(nx) op = nx;
    } else mul(op);
  };
  for (int it = 0; it < KL - DA; it++) block(std::integral_constant<int, (DA - 2) * AL>{}, std::true_type{}, std::true_type{});
  sfor<0, DA - 1>([&](auto i) { block(std::integral_constant<int, (DA - 2 - i) * AL>{}, std::false_type{}, std::true_type{}); });
  block(first, std::false_type{}, std::false_type{});
#if STAMP
  t1 = rt();
#endif
  // ---------------------------------------------------------------------------------- epilogue
  // lane holds C[m0 + 16 i + lane % 16][c0 + 16 j + 4 (lane / 16) .. + 3] of fragment f = i * BF + j
  auto store = [&](uint32_t f, v4f v) {
    v4b o = __builtin_convertvector(v, v4b); uint32_t m = m0 + f / HF * 16 + fr, n = f % HF * 16 + fk * 4;
#if TOPK
    if (n < nc && m < M) {
      if (router) {
        v2u l = __builtin_bit_cast(v2u, o), e; e.x = l.x == EMPTY ? EMPTY - 1 : l.x; e.y = l.y == EMPTY ? EMPTY - 1 : l.y;
        __builtin_amdgcn_raw_buffer_store_b64(e, buf(x.mail), (m * NR + c0 + n) * 2, 0, THROUGH); *(v2u*)(x.logits + ((uint64_t)m * NR + c0 + n) * 2) = l;
      } else *(v4b*)(C + ((uint64_t)m * LC + c0 - NR + n) * 2) = o;
    }
#else
    if (n < nc && m < M) *(v4b*)(C + ((uint64_t)m * OC + c0 + n) * 2) = o;
#endif
  };
  // Fragments of C: f = i * HF + j. put() takes the finished sums of one: with SITU the gate fragment and the up fragment under it, with GATE the V-up's under g_proj's.
  auto put = [&](uint32_t f, v4f g, v4f u) {
#if SITU
    // the formula of model_ops/kimi_k3/activations.py, on the unrounded sums (two launches had to round gate and up to BF16 in between)
    auto sig = [](float x) { return __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(x * -1.44269504088896340736f)); };
    v4f o;
    sfor<0, 4>([&](auto e) { constexpr int i = decltype(e)::value; o[i] = act.x * (2.f * sig(2.f * g[i] * act.y) - 1.f) * sig(g[i]) * (act.z * (2.f * sig(2.f * u[i] * act.w) - 1.f)); });
    store(f, o);
#elif GATE
    // both rounded to BF16 before, one rounding after, AITER's sigmoid (fused_sigmoid_mul): as in three launches
    v4f o;
    sfor<0, 4>([&](auto e) { constexpr int i = decltype(e)::value; o[i] = (float)(__bf16)u[i] * (1.f / (1.f + __builtin_amdgcn_exp2f(-((float)(__bf16)g[i] * 1.44269504089f)))); });
    store(f, o);
#else
    store(f, g);
#endif
  };
  constexpr int F = AF * HF;  // fragments of C a wave
  if constexpr (S == 1) sfor<0, F>([&](auto f) { put(f, acc[f / HF * HF * PH + f % HF], acc[f / HF * HF * PH + (PH - 1) * HF + f % HF]); });
  else {
    constexpr int R = (F + S - 1) / S, TILE = CW * F * PH * 1024 + NORM * 2048;  // a workgroup's partial tile, 1 KB a fragment and half; NORM: its squares
    char* w = WS + (uint64_t)band * S * TILE;
    auto at = [&](uint32_t j, uint32_t f, int h) { return (v4f*)(w + (uint64_t)j * TILE + ((wv * F + f) * PH + h) * 1024 + lane * 16); };
#if FUSED
    // The fragments this workgroup sums itself stay in registers, and none past its columns is stored: what is written here goes to memory at the launch's end.
    v4f own[R][PH]; sfor<0, R * PH>([&](auto q) { own[q / PH][q % PH] = (v4f)(0.f); });
    sfor<0, F * PH>([&](auto q) {
      constexpr int f = q / PH, h = q % PH; const v4f& v = acc[f / HF * HF * PH + h * HF + f % HF];
      if (f % S == ks) own[f / S][h] = v; else if (f % HF * 16 < nc) *at(ks, f, h) = v;
    });
#else
    sfor<0, F * PH>([&](auto q) { constexpr int f = q / PH, h = q % PH; *at(ks, f, h) = acc[f / HF * HF * PH + h * HF + f % HF]; });
#endif
#if NORM
    auto sq_at = [&](uint32_t j) { return (float*)(w + (uint64_t)(j + 1) * TILE - 2048 + wv * 256 + fr * 16); };  // a row's four lanes side by side
    sq_at(ks)[fk] = sq;
#endif
#if FUSED
    // Wave wv of each chunk needs the partials of wave wv alone: they meet on flags in their XCD's L2, a launch number each. An atomic counter took 1 us more.
    __atomic_signal_fence(__ATOMIC_SEQ_CST); vmwait<0>();  // this wave's partials are in the L2
    const uint32_t gen = rfl(launches) + 1; if (lane == 0) __builtin_amdgcn_raw_buffer_store_b32(gen, buf(x.flags), band_line + ks * 4, 0, 0);
    await(buf(x.flags), band_line + (lane & (S - 1)) * 4, gen);
#else
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); bar();  // this workgroup's partials are in the L2
    if (wv == 0 && lane == 0) {
      uint32_t v = l2add(SEM + band * 32 + 16, 1) + 1;
      for (uint32_t n = 0; (int32_t)(v - goal) < 0; n++) { v = l2add(SEM + band * 32 + 16, 0); if (n > 4000000u) __builtin_trap(); }  // seconds: a bug, stop loudly
    }
    bar();
#endif
#if STAMP
    t2 = rt();
#endif
    v4f in[R][PH][S];
#if FUSED
    sfor<0, R * PH * S>([&](auto q) {
      constexpr int r = q / (PH * S), h = q / S % PH, j = q % S; uint32_t f = ks + r * S;
      if (f < F && f % HF * 16 < nc) { if (j == ks) in[r][h][j] = own[r][h]; else in[r][h][j] = *(const v4f*)at(j, f, h); } else in[r][h][j] = (v4f)(0.f);
    });
#else
    sfor<0, R * PH * S>([&](auto q) { constexpr int r = q / (PH * S), h = q / S % PH, j = q % S; uint32_t f = ks + r * S; in[r][h][j] = *(const v4f*)at(j, f < F ? f : 0, h); });
#endif
#if NORM
    v4f qs[S]; sfor<0, S>([&](auto j) { qs[j] = *(const v4f*)sq_at(j); });
#endif
    sched();
#if NORM
    float rms = 0.f; sfor<0, S>([&](auto j) { rms += (qs[j].x + qs[j].y) + (qs[j].z + qs[j].w); });
    rms = __builtin_amdgcn_rsqf(rms / KK + x.neps);  // of row fr
#endif
    sfor<0, R>([&](auto r) {
      v4f sum[PH];
      sfor<0, PH>([&](auto h) { sum[h] = in[r][h][0]; sfor<1, S>([&](auto j) { sum[h] += in[r][h][j]; }); });
#if NORM
      sfor<0, PH>([&](auto h) { sum[h] *= rms; });
#endif
      uint32_t f = ks + r * S; if (f < F) put(f, sum[0], sum[PH - 1]);
    });
  }
#if TOPK
#if STAMP
  uint64_t tl = rt(), tm = 0;
#endif
  if (router) {
    const uint32_t mine = g + RG * (wv / PW);
    if (mine >= M || wv >= (MR + RG - 1) / RG * PW) {
#if STAMP
      if (wv == 0 && lane == 0) ts[g * 8 + 7] = 0;
#endif
      return;  // the waves of a row meet: no other may be left
    }
#if STAMP
    uint64_t* seen = &th;
#else
    uint64_t* seen = nullptr;
#endif
    top16(x, extra, mine, wv % PW, lane, L0 + wv / PW * PICK, seen);
#if STAMP
    tm = rt();
#endif
  }
#endif
#if STAMP
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  uint64_t t3 = rt(); uint32_t xc; asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(xc));
  if (wv == 0 && lane == 0) {
#if FUSED
    // eight a workgroup: start | logits in | - | loop done | partials in | outputs issued | picked | end
    uint64_t* o = ts + g * 8; o[0] = t0 << 3 | (xc & 7); o[1] = th; o[2] = 0; o[3] = t1; o[4] = t2; o[7] = t3;
#if TOPK
    o[5] = tl; o[6] = tm;
#else
    o[5] = o[6] = t3;
#endif
#else
    ts[g * 4 + 0] = t0 << 3 | (xc & 7); ts[g * 4 + 1] = t1; ts[g * 4 + 2] = t2; ts[g * 4 + 3] = t3;
#endif
  }
#endif
}
