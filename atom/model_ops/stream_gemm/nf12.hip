// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// Stream GEMM for decode rows on gfx950 with the BF16 weight in 12 bits a value (nf12.py):  C[M, N] = A[M, K] @ B[N, K]^T, the sums and bits of kernel.hip.
//
// A workgroup owns a band of columns and one of S chunks of K. LW loader waves stream the packed band into an LDS ring of DB blocks of 64 K and the rows of A into one of DA.
// Four compute waves, one a SIMD, share the band's column fragments out and take all rows each: a weight is decoded once, by the wave that multiplies it.
//
// What the compute loop is built on (measured, one wave a SIMD, clocks): a 16x16x32 matrix instruction takes 16 and hides behind it, for free, one scalar instruction and then either two vector
// ones or one LDS read and one vector one. A read behind a vector instruction costs 8 more, a third vector one 4, a branch 15 (not taken) to 25; a 4 byte read costs the LDS as much as a
// 16 byte one. So: no branches, no address arithmetic (a turn of the loop is one of the rings, addresses are immediates), and plan() deals reads and decoding out over the matrix instructions.
//
// Decoding: 8 values are M (sign and exponent offset / 2 of each) and L0, L1 (their low bytes); the exponent base is one a row of B. M = 0: a group that does not fit; L0 is then the LDS
// address of its BF16 original. All originals of a workgroup (a few hundred at most) lie in LDS from the start, behind the bases of its rows.
#include <hip/hip_runtime.h>
#include <utility>
typedef int v4i __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef unsigned v4u __attribute__((ext_vector_type(4)));
typedef unsigned v2u __attribute__((ext_vector_type(2)));
typedef __bf16 v8b __attribute__((ext_vector_type(8)));
typedef __bf16 v4b __attribute__((ext_vector_type(4)));
#define D_ __device__ __forceinline__
#ifndef S
#define S 1
#endif
#ifndef WGS
#define WGS 256
#endif
#ifndef LST
#define LST 512  // room for a workgroup's bases and originals, 16 bytes each: ROOM of nf12.py
#endif
#ifndef START
#define START 0  // where the bands of a die begin in K. 0: spread over it, as in kernel.hip, whose bits these are then; 1: at 0, so that a die reads the rows of A from memory a block at a time; other rounding
#endif
#ifndef SOFT
#define SOFT 0  // turns of the loop at the start with PACE idle slots behind every matrix instruction: when all matrix units start at full speed, the memory delivers a third less for the first 18 us
#endif
#ifndef PACE
#define PACE 4
#endif
#ifndef STAMP
#define STAMP 0  // 1: four 100 MHz time stamps a workgroup to ts: start, first block there, loop done, stored
#endif
constexpr int KBLK = 64, UNIT = 4, CW = 4, NB = WGS / S, KL = KK / S / KBLK, NU = NN / UNIT, BC = (NU + NB - 1) / NB * UNIT;  // BC: the widest band
constexpr int HF = (BC + 15) / 16, AF = MR / 16, AL = MR / 8;                    // fragments of columns, of rows; 1 KB loads of a block of A
constexpr int BL = (HF * 3 + 1) / 2, BSZ = BL * 1024, ASZ = AL * 1024, LSZ = LST * 16;     // a block of B: 384 bytes for each 4 columns, in loads of 1 KB
constexpr int AT = LSZ, BT = AT + DA * ASZ, LDSB = BT + DB * BSZ;                // LDS: list | ring of A | ring of B
static_assert(NN % UNIT == 0 && KK % (S * KBLK) == 0 && MR % 16 == 0 && LDSB <= 160 * 1024 && DB >= 3 && DA >= 3 && KL > DB && KL > DA && WGS % 256 == 0 && 32 % S == 0 && (S == 1 || WGS == 256), "shape");
static_assert((HF + CW - 1) / CW * AF <= 32, "a wave's sums and operands do not fit its registers: the compiler spills them, and patch()'s exec mask makes what comes back wrong");
static __shared__ char lds[LDSB] __attribute__((aligned(1024)));
constexpr int gcd(int a, int b) { return b ? gcd(b, a % b) : a; }
constexpr int TURN = DA * DB / gcd(DA, DB);  // blocks until both rings are back at slot 0

template <int I, int E, class F> D_ void sfor(F&& f) { if constexpr (I < E) { f(std::integral_constant<int, I>{}); sfor<I + 1, E>(f); } }
template <int N> D_ void vmwait() { static_assert(N >= 0 && N < 64, "vmcnt"); asm volatile("s_waitcnt vmcnt(%0)" ::"i"(N) : "memory"); }
template <int N> D_ void lgwait() { asm volatile("s_waitcnt lgkmcnt(%0)" ::"i"(N < 14 ? N : 14) : "memory"); }  // the counter ends at 15
D_ uint32_t rfl(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
D_ uint64_t rt() { uint64_t t; asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(t)); return t; }
D_ v4i mkrsrc(uint64_t a, uint32_t bytes) { v4i r; r.x = rfl((uint32_t)a); r.y = rfl((uint32_t)(a >> 32) & 0xffff); r.z = rfl(bytes); r.w = (7 << 12) | (4 << 15); return r; }
// LDS DMA, 16 bytes a lane, lane i to m0 + 16 i. The compiler does not see it: every read of a ring sits behind a counted vmcnt wait of the loader and a barrier.
template <int WEIGHT> D_ void dma(uint32_t m, uint32_t vo, v4i rs, uint32_t so) {
  if constexpr (WEIGHT) asm volatile("s_mov_b32 m0, %0\n\ts_nop 0\n\tbuffer_load_dwordx4 %1, %2, %3 offen sc0 nt lds" ::"s"(rfl(m)), "v"(vo), "s"(rs), "s"(rfl(so)) : "memory");
  else asm volatile("s_mov_b32 m0, %0\n\ts_nop 0\n\tbuffer_load_dwordx4 %1, %2, %3 offen sc0 lds" ::"s"(rfl(m)), "v"(vo), "s"(rs), "s"(rfl(so)) : "memory");
}
D_ void sched() { __builtin_amdgcn_sched_barrier(0); }
D_ void bar() { asm volatile("s_barrier" ::: "memory"); }
D_ uint32_t swz(uint32_t r) { return (r >> 1) & 7; }
template <class V> D_ V lrd(uint32_t a) { return *(const __attribute__((address_space(3))) V*)(a); }
template <class V> D_ void touch(const V& v) { asm volatile("" ::"v"(v)); }  // where the compiler puts its wait for v
D_ uint32_t perm(uint32_t hi, uint32_t lo, uint32_t sel) { return __builtin_amdgcn_perm(hi, lo, sel); }
template <class V> D_ V hide(V v) { asm("" : "+v"(v)); return v; }  // what the compiler is not to see through
// In place: the builtin lets the sum wander from register to register, which takes room and waits. What the hazard recognizer would do for it is in the plan: a patch and its place stand between
// the last vector instruction that writes an operand and the matrix instruction, and the loop ends with a pause before a sum is read.
D_ void mfma(v4f& c, v4u b, v8b a) { asm volatile("v_mfma_f32_16x16x32_bf16 %0, %1, %2, %0" : "+v"(c) : "v"(b), "v"(a)); }
// The lanes of `k` take their operand from LDS instead. No branch: it is there for every fragment, and mostly for no lane.
D_ void patch(v4u& r, uint32_t at, uint64_t k) { asm volatile("s_mov_b64 exec, %1\n\tds_read_b128 %0, %2\n\ts_mov_b64 exec, -1" : "+v"(r) : "s"(k), "v"(at) : "memory"); }

// The compute loop. A round multiplies one block of 64 K: T = 2 AF BW matrix instructions, a step of 32 K, then the other, column by column. They are spread over V places (V = T where they
// have room for the rest of the work), and in each place stands, behind the matrix instruction, what plan() put there. In the first the waves meet: the next block has arrived. It is read and,
// from place `turn` on, decoded in this round; the rest of its decoding stands before `turn` in the next one.
constexpr int DOPS = 17, VMAX = 96;    // decode operations of a fragment, both steps
constexpr int OLD = 1, NEW = 2;        // a round's work on its own block, on the next one
// By BW - 1 and AF - 1, from a search with the issue rules above and 130 clocks for a read: places, places between a read of A and its use, between a read of B and its decoding, and how many
// operations the decoding may be ahead of an even pace.
constexpr signed char PLANS[5][8][4] = {
  {{23, 12, 8, 99}, {31, 16, 12, 99}, {24, 12, 6, 99}, {32, 16, 10, 99}, {30, 12, 10, 99}, {38, 16, 14, 99}, {42, 18, 14, 6}, {38, 16, 12, 6}},
  {{33, 12, 14, 99}, {29, 10, 8, 6}, {37, 16, 14, 99}, {37, 14, 14, 99}, {40, 20, 14, 99}, {33, 12, 10, 99}, {39, 14, 14, 99}, {39, 16, 14, 99}},
  {{37, 12, 12, 6}, {40, 20, 12, 6}, {42, 12, 14, 6}, {43, 12, 12, 6}, {42, 12, 12, 2}, {42, 10, 10, 2}, {44, 12, 10, 6}, {48, 12, 14, 6}},
  {{38, 10, 10, 2}, {38, 12, 10, 2}, {32, 12, 8, 2}, {38, 12, 12, 99}, {52, 20, 12, 6}, {52, 10, 12, 2}, {56, 10, 14, 2}, {66, 8, 12, 2}},
  {{46, 14, 12, 6}, {40, 20, 8, 6}, {35, 18, 6, 6}, {40, 8, 10, 2}, {60, 12, 14, 6}, {62, 8, 14, 6}, {72, 8, 14, 2}, {80, 8, 14, 2}}};
struct Plan {
  int v, t, turn; bool ok;
  signed char mul[VMAX], pos[VMAX];        // the matrix instruction of a place or -1; the place of an instruction
  signed char nread[VMAX], read[VMAX][4];  // 0 .. 2 BW - 1: of B; then the rows of A, AF for this block's second step, AF for the next one's first
  signed char nfix[VMAX], fix[VMAX][4];    // patches 2 j + step
  short d0[VMAX], d1[VMAX];                // decode operations d0 .. d1 - 1 of the block
};
constexpr int imin(int a, int b) { return a < b ? a : b; }
constexpr int imax(int a, int b) { return a > b ? a : b; }
constexpr int after(int x) { return x / 2 * DOPS + (x % 2 ? DOPS : 11); }  // operations before patch x
constexpr Plan plan(int bw) {
  Plan p{}; const signed char* c = PLANS[bw - 1][AF - 1]; const int ns = AF * bw, t = 2 * ns, v = c[0], ahead = c[1], soon = c[2], slack = c[3], nx = 2 * bw, np = bw * DOPS; int ready[5] = {};
  p.v = v; p.t = t; p.ok = v >= t && v <= VMAX;
  for (int q = 0; q < v; q++) p.mul[q] = -1;
  for (int m = 0; m < t; m++) { p.pos[m] = m * v / t; p.mul[p.pos[m]] = m; }
  auto put = [&](int lo, int hi, int r) {  // the first of the places lo .. hi - 1 with the fewest reads
    lo = imin(v - 1, imax(1, lo)); hi = imin(v, imax(lo + 1, hi)); int best = lo; for (int q = lo; q < hi; q++) if (p.nread[q] < p.nread[best]) best = q;
    if (p.nread[best] < 4) p.read[best][p.nread[best]++] = r; else p.ok = false;
    return best;
  };
  for (int i = 0; i < AF; i++) put(p.pos[ns + i] - ahead, p.pos[ns + i], 2 * bw + i);
  for (int i = 0; i < AF; i++) put(v + p.pos[i] - ahead, v + p.pos[i], 2 * bw + AF + i);
  for (int j = 0; j < 2 * bw; j++) ready[j / 2] = imax(ready[j / 2], put(1 + j / 2 * v / bw, v, j));
  p.turn = imin(v - 1, ready[0] + soon); int d = 0, x = 0;
  for (int e = 0; e < v; e++) {
    const int q = (p.turn + e) % v, left = v - e; int n = 0;
    if (q) {
      int room = 0, xl = nx - x; for (int f = e; f < v; f++) { const int g = (p.turn + f) % v; if (!g) continue; if (p.nread[g]) room += imax(0, 2 - p.nread[g]); else if (xl) xl--; else room += 2; }
      const int more = np - d > room ? (np - d - room + left - 1) / left : 0;
      if (x < nx && d >= after(x) && !p.nread[q]) { p.fix[q][p.nfix[q]++] = x++; n = more; } else n = imax(0, 2 - p.nread[q]) + more;
      n = imin(n, imax(0, ((e + 1) * np + v - 1) / v + slack - d));
      while (n > 0 && (d + n - 1) / DOPS < bw && ready[(d + n - 1) / DOPS] > p.turn + e) n--;  // its reads stand first
    }
    n = left == 1 ? np - d : imin(n, np - d);
    p.d0[q] = d; d += n; p.d1[q] = d;
    if (left == 1) while (x < nx) if (p.nfix[q] < 4) p.fix[q][p.nfix[q]++] = x++; else { p.ok = false; break; }
  }
  // Everything stands before its use: a patch two places before its first matrix instruction, a read of B before its decoding.
  for (int q = 0; q < v; q++) {
    for (int i = 0; i < p.nfix[q]; i++) { const int y = p.fix[q][i], m = y % 2 * ns + y / 2 * AF; if (q < p.turn ? q > p.pos[m] - 2 : m == 0 && q > v - 2) p.ok = false; }
    for (int i = 0; i < p.nread[q]; i++) { const int r = p.read[q][i]; if (r < 2 * bw) for (int g = p.turn; g < q; g++) if (p.d1[g] > r / 2 * DOPS) p.ok = false; }
  }
  return p;
}
template <int BW> struct Of { static constexpr Plan p = plan(BW); static_assert(p.ok, "no plan"); };
constexpr int lds_reads(const Plan& p, int bw, int part, int q0, int q1) {  // that `part` of a round issues in the places q0 .. q1 - 1
  int n = 0;
  for (int q = q0; q < q1; q++) {
    for (int i = 0; i < p.nread[q]; i++) { const int r = p.read[q][i]; if ((r >= 2 * bw && r < 2 * bw + AF ? OLD : NEW) & part) n++; }
    if ((q < p.turn ? OLD : NEW) & part) n += p.nfix[q];
  }
  return n;
}
// Reads issued since the patch of matrix instruction m's fragment, as seen in the place before m's; for m = T, the first one of the next round.
constexpr int since_patch(const Plan& p, int bw, int before, int now, int m) {
  const int ns = p.t / 2, x = m % p.t / ns + m % ns / AF * 2, w = (m == p.t ? p.v : p.pos[m]) - 1; int q = 0, i = 0;
  for (int a = 0; a < p.v; a++) for (int b = 0; b < p.nfix[a]; b++) if (p.fix[a][b] == x) { q = a; i = b; }
  const int n = p.nfix[q] - 1 - i;
  return m == p.t || q < p.turn ? n + lds_reads(p, bw, now, q + 1, w) : n + lds_reads(p, bw, before, q + 1, p.v) + lds_reads(p, bw, now, 0, w);
}
constexpr int since_ring(const Plan& p, int bw, int before) {  // reads of the round before after its last one from a slot that is given back now
  int q = -1; for (int a = 0; a < p.v; a++) for (int b = 0; b < p.nread[a]; b++) if (p.read[a][b] < 2 * bw || (p.read[a][b] < 2 * bw + AF && before & OLD)) q = a;
  return lds_reads(p, bw, before, q + 1, p.v);
}
constexpr int since_last_patch(const Plan& p, int bw, int now) {
  int q = 0; for (int a = 0; a < p.v; a++) if (p.nfix[a]) q = a;
  return lds_reads(p, bw, now, q + 1, p.v);
}

// Barrier b (from -1 on) says: block b + 1 of A and of B is in LDS. Block b of B and block b - 1 of A are done with then, so the loaders send for blocks b + DB and b - 1 + DA.
constexpr int LISTERS = DB * ((BL + LW - 1) / LW) + DA * ((AL + LW - 1) / LW) + LST / 64 <= 63 ? 1 : LW;  // the waves that load the list: the first one, where it may have that many loads on the way
template <int W> struct Loads {
  static constexpr int QB = (BL - W + LW - 1) / LW, SHIFT = (LW - BL % LW) % LW, QA = (AL - (W + SHIFT) % LW + LW - 1) / LW;  // a wave's loads of a block; the waves with fewer of B get more of A
  static_assert(DB * QB + DA * QA + (W < LISTERS ? (LST / 64 + LISTERS - 1) / LISTERS : 0) <= 63, "a wave counts 63 loads on the way; what more would do is not documented");
  static constexpr int row(int q) { return q * LW + (W + SHIFT) % LW; }
  static constexpr int batch(int t) { return (t + DB < KL ? QB : 0) + (t >= 1 && t - 1 + DA < KL ? QA : 0); }  // sent for at barrier t
  static constexpr int after(int b) {  // loads sent for after the last that barrier b waits for
    const int tb = b + 1 - DB, ta = b + 2 - DA, t = tb > ta ? tb : ta; int n = 0;
    if (t < 0) for (int i = b + 2; i < DB || i < DA; i++) n += (i < DB ? QB : 0) + (i < DA ? QA : 0);
    for (int i = t < 0 ? 0 : t + 1; i < b; i++) n += batch(i);
    return n;
  }
};

D_ __amdgpu_buffer_rsrc_t buf(const void* p) { return __builtin_amdgcn_make_buffer_rsrc((void*)p, 0, -1, (7 << 12) | (4 << 15)); }
constexpr int NT = 2;  // a load that misses the L1 and is served by the L2
D_ void await(__amdgpu_buffer_rsrc_t r, uint32_t at, uint32_t gen) {  // each lane polls its flag until those of all lanes hold launch `gen`
  for (uint32_t n = 0;; n++) {
    asm volatile("" ::: "memory"); const uint32_t v = __builtin_amdgcn_raw_buffer_load_b32(r, at, 0, NT);  // the asm: else the load, not volatile, leaves the loop
    if (!__builtin_amdgcn_ballot_w64((int32_t)(v - gen) < 0)) return;
    if (n > 8000000u) __builtin_trap();  // seconds: a bug, stop loudly
  }
}
struct Nf { const char* list; uint32_t cap; };  // list [bands * S, cap, 16 bytes]: a band's bases, a byte a column, then its chunk's originals; cap <= LST

// FLAGS (S > 1): 256 bytes a band, zero before the first launch, WS: the partial tiles; one launch at a time on them.
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(64 * (CW + LW), 64 * (CW + LW)))) void stream_nf12(char* C, const char* A, const char* B, uint32_t M, uint32_t LDA, Nf nf, uint64_t* ts, char* WS, char* FLAGS) {
#if STAMP
  const uint64_t t0 = rt(); uint64_t t1 = 0, t2 = 0, t3 = 0;
#endif
  const uint32_t lane = threadIdx.x & 63, wv = rfl(threadIdx.x >> 6), g = rfl(blockIdx.x), L0 = rfl((uint32_t)(uintptr_t)&lds[0]);
  const uint32_t ks = (g >> 3) % S, band = (g >> 3) / S * 8 + (g & 7), c0 = (uint32_t)((uint64_t)band * NU / NB) * UNIT, c1 = (uint32_t)((uint64_t)(band + 1) * NU / NB) * UNIT, nc = c1 - c0, hf = (nc + 15) / 16;
  constexpr uint32_t OOR = 0x7ffffff0u, SB = KK * 6, KS = 384, KB = KBLK * 2;  // OOR: past num_records, reads zero without a memory access. SB: bytes of a strip of 4 columns, KS of its block
  const uint32_t k0 = START ? 0 : rfl((g >> 3) / S * KL / (WGS / 8 / S)); auto adv = [&](uint32_t k) { return k + 1 == KL ? 0u : k + 1; };

  if (wv >= CW) {  // ------------------------------------------------ loader waves: each its part of both rings, one after the other
    // A CU keeps some 130 lines on the way, whichever way they go. The rows of A come from the L2 and leave the queue sooner; dealt out evenly among the weights they never have it for themselves.
    sfor<0, LW>([&](auto lw) { if (wv == CW + lw) {
      constexpr int W = decltype(lw)::value; using L = Loads<W>;
      v4i rb = mkrsrc((uint64_t)B + (uint64_t)(c0 / 4) * SB + ks * (KL * KS), nc / 4 * SB), ra = mkrsrc((uint64_t)A + ks * (KK / S * 2), M * LDA);
      if constexpr (W < LISTERS) { v4i rl = mkrsrc((uint64_t)nf.list + (uint64_t)(band * S + ks) * nf.cap * 16, nf.cap * 16); for (uint32_t i = W * 64; i < rfl(nf.cap); i += LISTERS * 64) dma<1>(L0 + i * 16, i * 16 + lane * 16, rl, 0); }
      uint32_t vb[L::QB], va[L::QA];
      sfor<0, L::QB>([&](auto q) { const uint32_t p = (q * LW + W) * 64 + lane, t = p / 24; vb[q] = t * 4 < nc ? t * SB + p % 24 * 16 : OOR; });                   // strips of 4 columns, 24 lanes each
      sfor<0, L::QA>([&](auto q) { const uint32_t r = L::row(q) * 8 + lane / 8; va[q] = r < M ? r * LDA + ((lane % 8 ^ swz(r)) * 16) : OOR; });  // 8 rows
      uint32_t kb = k0, ka = k0, sb = 0, sa = 0;  // the next block and slot of each ring
      auto issue = [&](auto b_, auto a_) {
        constexpr int QB = decltype(b_)::value ? L::QB : 0, QA = decltype(a_)::value ? L::QA : 0, Q = QB + QA;
        sfor<0, Q>([&](auto n) {
          constexpr int x = n * QA / Q, y = (n + 1) * QA / Q;  // rows of A among the first n, n + 1
          if constexpr (y > x) dma<0>(L0 + AT + sa * ASZ + L::row(x) * 1024, va[x], ra, ka * KB);
          else dma<1>(L0 + BT + sb * BSZ + ((n - x) * LW + W) * 1024, vb[n - x], rb, kb * KS);
        });
        if constexpr (QB) { kb = adv(kb); sb = sb + 1 == DB ? 0 : sb + 1; }
        if constexpr (QA) { ka = adv(ka); sa = sa + 1 == DA ? 0 : sa + 1; }
      };
      sfor<0, imax(DA, DB)>([&](auto i) { issue(std::integral_constant<bool, (i < DB)>{}, std::integral_constant<bool, (i < DA)>{}); });
      auto meet = [&](auto b) {
        vmwait<L::after(b)>();
        bar(); issue(std::integral_constant<bool, (b >= 0 && b + DB < KL)>{}, std::integral_constant<bool, (b >= 1 && b - 1 + DA < KL)>{});
      };
      constexpr int B0 = imax(DB, DA) - 1, B1 = imax(B0, KL - imax(DB, DA - 1));  // from B0 on every round is like the next, up to B1
      sfor<-1, B0>(meet);
      for (int it = B0; it < B1; it++) meet(std::integral_constant<int, B0>{});
      sfor<B1, KL - 1>(meet);
    } });
    return;
  }
  // ---------------------------------------------------------------------------------- compute waves
  auto work = [&](auto bw) {
    constexpr int BW = decltype(bw)::value, NS = AF * BW, T = 2 * NS;
    if constexpr (BW == 0) { sfor<0, KL>([&](auto) { bar(); }); return; } else { const uint32_t J0 = hf / CW * wv + min(wv, hf % CW);  // this wave's column fragments: J0 .. J0 + BW - 1
    using P = Of<BW>;
    const uint32_t fr = lane & 15, fk = lane >> 4, st = (c0 / 4 + (fr >> 2)) & 3;  // st: of this lane's row, the order of its strip (nf12.py, _places); 16 lanes that read at once hit all 64 banks
    // Addresses are a lane's own part and an immediate of 16 bits; one base for each 60 KB of the ring of B.
    constexpr int SEG = 60 * 1024, SEGS = (DB * BSZ - 1) / SEG + 1;
    uint32_t pa[2], pl[SEGS], pm[SEGS]; uint64_t bb[BW];
    sfor<0, 2>([&](auto s) { pa[s] = L0 + AT + fr * KB + (((s * 4 + fk) ^ swz(fr)) * 16); });
    sfor<0, SEGS>([&](auto e) {
      const uint32_t at = L0 + BT + e * SEG + J0 * 1536 + (fr >> 2) * 384 + (fr & 3) * 16;
      pl[e] = hide(at + (fk ^ st) * 64); pm[e] = hide(at + 256 + ((fk ^ st) >> 1) * 64 + (fk & 1) * 8);
    });
    v4f acc[NS]; sfor<0, NS>([&](auto i) { acc[i] = (v4f)(0.f); asm volatile("" : "+v"(acc[i])); });  // [column fragment][row fragment]; the asm: zeroed here, not just before its first use
    uint32_t K78, s0, s1; asm("s_mov_b32 %0, 0x78787878" : "=s"(K78)); asm("s_mov_b32 %0, 0x05010400" : "=s"(s0)); asm("s_mov_b32 %0, 0x07030602" : "=s"(s1));
    struct Block { v4u low[BW]; v2u m[BW]; uint32_t n0, n1, q0, q1, a0, a1; uint64_t b01, k[2][BW]; v4u b[2][BW]; v8b a[2][AF]; };  // as read; half decoded; the operands of both steps
    auto bases = [&] { sfor<0, BW>([&](auto j) { const uint32_t b = lrd<unsigned char>(L0 + (J0 + j) * 16 + fr) * 0x01010101u; bb[j] = (uint64_t)b << 32 | b; }); };
    auto decode = [&](Block& o, auto i) {
      constexpr int j = i / DOPS, d = i % DOPS;
      if constexpr (d == 0) { touch(o.low[j]); touch(o.m[j]); o.k[0][j] = __builtin_amdgcn_uicmp(o.m[j].x, 0u, 32); }
      if constexpr (d == 1) o.n0 = hide(o.m[j].x & K78);
      if constexpr (d == 2) o.n1 = hide(o.m[j].y & K78);
      if constexpr (d == 3) o.q0 = __builtin_amdgcn_alignbit(o.n0, o.n0, 4);
      if constexpr (d == 4) o.q1 = __builtin_amdgcn_alignbit(o.n1, o.n1, 4);
      if constexpr (d == 5) o.b01 = ((uint64_t)o.q1 << 32 | o.q0) + bb[j];
      if constexpr (d == 6) o.a0 = (o.m[j].x ^ o.n0) + (uint32_t)bb[j];
      if constexpr (d == 7) o.b[0][j].x = perm(o.a0, o.low[j].x, s0);
      if constexpr (d == 8) o.b[0][j].y = perm(o.a0, o.low[j].x, s1);
      if constexpr (d == 9) o.b[0][j].z = perm((uint32_t)o.b01, o.low[j].y, s0);
      if constexpr (d == 10) o.b[0][j].w = perm((uint32_t)o.b01, o.low[j].y, s1);
      if constexpr (d == 11) o.k[1][j] = __builtin_amdgcn_uicmp(o.m[j].y, 0u, 32);
      if constexpr (d == 12) o.a1 = (o.m[j].y ^ o.n1) + (uint32_t)bb[j];
      if constexpr (d == 13) o.b[1][j].x = perm(o.a1, o.low[j].z, s0);
      if constexpr (d == 14) o.b[1][j].y = perm(o.a1, o.low[j].z, s1);
      if constexpr (d == 15) o.b[1][j].z = perm((uint32_t)(o.b01 >> 32), o.low[j].w, s0);
      if constexpr (d == 16) o.b[1][j].w = perm((uint32_t)(o.b01 >> 32), o.low[j].w, s1);
      sched();
    };
    // The round of block b, which is `o`; `n` is block b + 1. BEFORE, NOW: the parts the round before had and this one has. Slots: sa of b in A, na and nb of b + 1 in A and B.
    auto round = [&](auto before, auto now, auto sa, auto na, auto nb, Block& o, Block& n, auto soft) {
      constexpr int BEFORE = decltype(before)::value, NOW = decltype(now)::value; constexpr bool own = NOW & OLD, next = NOW & NEW;
      sfor<0, P::p.v>([&](auto q) {
        constexpr int now_ = P::p.mul[q], next_ = q + 1 == P::p.v ? T : P::p.mul[q + 1];  // the matrix instructions of this place and of the one behind it
        if constexpr (own && now_ >= 0) {
          constexpr int s = now_ / NS, j = now_ % NS / AF, i = now_ % AF; mfma(acc[now_ % NS], o.b[s][j], o.a[s][i]);
          if constexpr (decltype(soft)::value) asm volatile("s_nop %0" ::"i"(PACE - 1));
          sched();
        }
        if constexpr (next_ >= 0 && (next_ < T ? own : next)) {  // the waits for the next one: a scalar instruction is free here
          constexpr int m = next_, s = m % T / NS, j = m % NS / AF, i = m % AF; Block& z = m < T ? o : n;
          if constexpr (m == T || m < AF || (m >= NS && m < NS + AF)) touch(z.a[s][i]);
          if constexpr (i == 0) lgwait<since_patch(P::p, BW, BEFORE, NOW, m)>();
        }
        if constexpr (q == 0 && next) { if constexpr (BEFORE != 0) lgwait<since_ring(P::p, BW, BEFORE)>(); bar(); if constexpr (BEFORE == 0) bases(); sched(); }
        sfor<0, P::p.nread[q]>([&](auto e) {
          constexpr int r = P::p.read[q][e];
          if constexpr (r < 2 * BW) { if constexpr (next) {
            constexpr int j = r / 2, at = decltype(nb)::value * BSZ + j * 1536, sg = at / SEG;
            if constexpr (r % 2 == 0) n.low[j] = lrd<v4u>(pl[sg] + (at - sg * SEG)); else n.m[j] = lrd<v2u>(pm[sg] + (at - sg * SEG));
          } }
          else if constexpr (r < 2 * BW + AF) { if constexpr (own) { constexpr int i = r - 2 * BW; o.a[1][i] = lrd<v8b>(pa[1] + (decltype(sa)::value * ASZ + i * 2048)); } }
          else if constexpr (next) { constexpr int i = r - 2 * BW - AF; n.a[0][i] = lrd<v8b>(pa[0] + (decltype(na)::value * ASZ + i * 2048)); }
          sched();
        });
        if constexpr (q < P::p.turn ? own : next) {
          Block& z = q < P::p.turn ? o : n;
          sfor<P::p.d0[q], P::p.d1[q]>([&](auto i) { decode(z, i); });
          sfor<0, P::p.nfix[q]>([&](auto e) { constexpr int x = P::p.fix[q][e], s = x % 2, j = x / 2; patch(z.b[s][j], s ? z.low[j].z : z.low[j].x, z.k[s][j]); sched(); });
        }
      });
    };
#define INT(v) std::integral_constant<int, (v)>{}
    const uint32_t line = band * 256 + wv * 32, launches = S > 1 ? __builtin_amdgcn_raw_buffer_load_b32(buf(FLAGS), line + ks * 4, 0, NT) : 0;
    Block cur, nx;
    round(INT(0), INT(NEW), INT(0), INT(0), INT(0), nx, nx, INT(0)); cur = nx;
#if STAMP
    t1 = rt();
#endif
    round(INT(NEW), INT(OLD | NEW), INT(0), INT(1), INT(1), cur, nx, INT(SOFT > 0)); cur = nx;
    auto turn = [&](auto b) { round(INT(OLD | NEW), INT(OLD | NEW), INT(b % DA), INT((b + 1) % DA), INT((b + 1) % DB), cur, nx, INT(0)); cur = nx; };
    auto gentle = [&](auto b) { round(INT(OLD | NEW), INT(OLD | NEW), INT(b % DA), INT((b + 1) % DA), INT((b + 1) % DB), cur, nx, INT(1)); cur = nx; };
    constexpr int TURNS = (KL - 2) / TURN, REST = KL - 2 - TURNS * TURN;
    if constexpr (SOFT > 0) for (int it = 0; it < SOFT; it++) { sfor<1, TURN + 1>(gentle); lgwait<since_last_patch(P::p, BW, OLD | NEW)>(); }
    for (int it = SOFT > 0 ? SOFT : 0; it < TURNS; it++) { sfor<1, TURN + 1>(turn); lgwait<since_last_patch(P::p, BW, OLD | NEW)>(); }  // copies the compiler may put here must not see a patch on its way
    sfor<1, REST + 1>(turn);
    round(INT(OLD | NEW), INT(OLD), INT((KL - 1) % DA), INT(0), INT(0), cur, nx, INT(0));
    asm volatile("s_nop 15" ::: "memory");
#if STAMP
    t2 = rt();
#endif
    // lane holds C[16 i + lane % 16][c0 + 16 (J0 + j) + 4 (lane / 16) .. + 3] of fragment j * AF + i
    auto store = [&](uint32_t f, v4f v) {
      v4b o = __builtin_convertvector(v, v4b); const uint32_t m = f % AF * 16 + fr, n = (J0 + f / AF) * 16 + fk * 4;
      if (n < nc && m < M) *(v4b*)(C + ((uint64_t)m * NN + c0 + n) * 2) = o;
    };
    if constexpr (S == 1) sfor<0, NS>([&](auto f) { store(f, acc[f]); });
    else {  // Chunk ks sums the fragments f with f % S = ks, in the order of the chunks. The wave wv of each chunk needs those of wave wv alone: they meet on flags in their XCD's L2.
      constexpr int R = (NS + S - 1) / S, TILE = HF * AF * 1024; char* tile = WS + (uint64_t)band * S * TILE;
      auto at = [&](uint32_t j, uint32_t f) { return (v4f*)(tile + (uint64_t)j * TILE + (J0 * AF + f) * 1024 + lane * 16); };
      sfor<0, S>([&](auto k) { if (ks == k) {
        constexpr int me = decltype(k)::value;
        sfor<0, NS>([&](auto f) { if constexpr (f % S != me) *at(me, f) = acc[f]; });
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");  // this wave's partials are in the L2
        const uint32_t gen = rfl(launches) + 1; if (lane == 0) __builtin_amdgcn_raw_buffer_store_b32(gen, buf(FLAGS), line + me * 4, 0, 0);
        await(buf(FLAGS), line + lane % S * 4, gen);
        v4f in[R][S]; sfor<0, R * S>([&](auto q) { constexpr int f = me + q / S * S, j = q % S; if constexpr (f < NS && j != me) in[q / S][j] = *(const v4f*)at(j, f); });
        sched();
        sfor<0, R>([&](auto r) { constexpr int f = me + r * S; if constexpr (f < NS) {
          in[r][me] = acc[f]; v4f sum = in[r][0]; sfor<1, S>([&](auto j) { sum += in[r][j]; }); store(f, sum);
        } });
      } });
    }
#if STAMP
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); t3 = rt(); if (wv == 0 && lane == 0) { uint64_t* o = ts + g * 4; o[0] = t0; o[1] = t1; o[2] = t2; o[3] = t3; }
#endif
    }
  };
  const uint32_t mine = hf / CW + (wv < hf % CW); constexpr int BM = (HF + CW - 1) / CW;
  if (mine == BM) work(std::integral_constant<int, BM>{}); else work(std::integral_constant<int, BM - 1>{});
}
