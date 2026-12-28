// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// FP8 index scoring for decode rows on gfx950: logits[b * RQ + r][j] = scale[j] * sum_h relu(q[b, r, h] . key[b, j]) * w[b, r, h]
// for j < length[b] - RQ + 1 + r, the keys paged through a block table (a page: all its keys, then all its fp32 scales, then padding).
// 256 workgroups, one a CU (the LDS ring leaves no room for a second). A workgroup owns a run of 128-key steps of ONE request, so every key byte
// is read from HBM once; the runs are cut so that the longest is as short as 256 workgroups allow (split.h). SIMD s scores keys 32 s .. 32 s + 31
// of each step for all rows of the request: wave s rows 0 .. RA - 1, wave s + 4 the others, q and w in registers. The keys stream through a ring of
// NS steps by LDS DMA with one barrier a step: step i + NS is requested as soon as every wave holds step i in registers. The rows come through LDS too, once for the 4 waves
// that hold them.
#define KEYPOL "sc0 nt"  // a key is read once
#include "common.h"
#include "split.h"
#ifndef RQ
#define RQ 7      // rows a request, 1 .. 8
#endif
#ifndef PB
#define PB 64     // index rows a page: 64 times a power of two
#endif
#ifndef PS
#define PS 144    // bytes a page takes for each of its rows
#endif
#ifndef BMAX
#define BMAX 16   // requests, a multiple of 16
#endif
#ifndef NS
#define NS 4      // ring slots of 128 keys: a power of two
#endif
#ifndef STAMP
#define STAMP 0
#endif
constexpr int RA = (RQ + 1) / 2, RB = RQ / 2, KEYS = STEP_KEYS * 128, SLOT = STEP_KEYS * 132, PT = PB / 64, ROWS_AT = NS * SLOT;
static_assert(RQ >= 1 && RQ <= 8 && PB % 64 == 0 && (PT & (PT - 1)) == 0 && PS >= 132 && BMAX % 16 == 0 && NS >= 4 && NS <= 8 && ROWS_AT + RQ * ROW_KB * 1024 <= 160 * 1024, "shape");
static __shared__ char lds[ROWS_AT + RQ * ROW_KB * 1024] __attribute__((aligned(1024)));

extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(2, 2))) void
index_decode(const char* Q, const char* KV, const char* W, float* out, const int* len, const int* table, uint64_t* ts, uint32_t B, uint32_t table_width,
             uint32_t stride, uint32_t kv_bytes) {
#if STAMP
  const uint64_t t0 = rt(); uint64_t t1 = 0, ta = 0, tb = 0;
#endif
  const uint32_t lane = threadIdx.x & 63, wv = rfl(threadIdx.x >> 6), g = rfl(blockIdx.x), n = lane & 31, h = lane >> 5;
  // ---- which run: every lane tries one length of the longest run, the first that 256 workgroups can serve wins
  const v4i rl_ = mkrsrc((uint64_t)len, B * 4);
  v16i ln[BMAX / 16]; sfor<0, BMAX / 16>([&](auto i) { ln[i] = sload16(rl_, i * 64); });
  lgkm0(); sfor<0, BMAX / 16>([&](auto i) { landed_s(ln[i]); });
  uint32_t total = 0; sfor<0, BMAX>([&](auto b) { total += steps_for(ln[b / 16][b % 16]); });
  if (!total) return;
  const uint32_t lo = shortest_run(total), inc = run_increment(total, B);
  Candidate c{1.0f / (float)(lo + lane * inc), 0, -1, 0}; uint32_t L_ = 0;
  sfor<0, BMAX>([&](auto b) { const uint32_t l = ln[b / 16][b % 16]; const int was = c.request; consider(c, (float)steps_for(l), b, g); L_ = c.request != was ? l : L_; });
  const uint32_t win = __builtin_ctzll(__builtin_amdgcn_ballot_w64(c.used <= (int)GROUPS));
  const int req = __builtin_amdgcn_readlane(c.request, win), i0 = g - __builtin_amdgcn_readlane(c.first, win);
  if (req < 0) return;  // more workgroups than runs
  const uint32_t b = req, L = __builtin_amdgcn_readlane(L_, win), S = steps_for(L), runs = rfl(runs_of((float)S, __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, c.inverse), win))));
  const uint32_t s0 = rfl(run_start(S, runs, i0)), s1 = rfl(run_start(S, runs, i0 + 1)), cnt = s1 - s0;
#if STAMP
  ta = rt();
#endif
  const uint32_t clean = L + 1 >= RQ ? (L + 1 - RQ) / STEP_KEYS : 0;  // steps whose 128 keys every row sees; the others (at most two) mask their stores

  const uint32_t L0 = rfl((uint32_t)(uintptr_t)&lds[0]);
  const v4i rk = mkrsrc((uint64_t)KV, kv_bytes), ro = mkrsrc((uint64_t)(out + (uint64_t)b * RQ * stride), RQ * stride * 4);
  const v4i rt_ = mkrsrc((uint64_t)(table + (uint64_t)b * table_width), table_width * 4);
  const v4i rq = mkrsrc((uint64_t)Q + (uint64_t)b * RQ * 4096, RQ * 4096), rw = mkrsrc((uint64_t)W + (uint64_t)b * RQ * 128, RQ * 128);
  for (uint32_t kb = wv; kb < RQ * ROW_KB; kb += 8) request_row_kb(kb % ROW_KB, L0 + ROWS_AT + kb / ROW_KB * ROW_KB * 1024, rq, kb / ROW_KB * 4096, rw, kb / ROW_KB * 128, lane, h);

  auto body = [&](auto r0_, auto nr_, auto scales_) {
    constexpr int R0 = decltype(r0_)::value, NR = decltype(nr_)::value, SC = decltype(scales_)::value, ND = 2 + SC, NP = (NR + 1) / 2, NR_ = NR ? NR : 1, NP_ = NP ? NP : 1;
    // ---- the ring. Step i takes slot i % NS: the keys of its two 64-key tiles, 8 KB each, then their scales, 256 B each. This wave's share is KB wv
    // of both tiles, and in waves 4-7 the scales of tile wv & 1.
    auto entry = [&](uint32_t i) { return (s0 + i) * 2 / PT * 4; };  // of step i's first page in the block table, bytes
    auto request = [&](uint32_t i, uint32_t p0, uint32_t p1) {  // past the run: out of bounds, no traffic, but counted by vmcnt all the same
      const uint32_t slot = L0 + (i % NS) * SLOT, st = (s0 + i) * 2; const bool live = i < cnt;
      const uint32_t v16 = live ? lane * 16 : OOB, v4 = live ? lane * 4 : OOB;
      if (PT > 1 || (st + 1) * 64 >= L) p1 = p0;  // the request may end with the first tile: its table entry is all there is
      const uint32_t a0 = live ? p0 * (PB * PS) : 0u, a1 = live ? p1 * (PB * PS) : 0u, k0 = PT == 1 ? 0 : st % PT, k1 = PT == 1 ? 0 : k0 + 1;
      dma16(rfl(slot + wv * 1024), v16, rk, rfl(a0 + k0 * 8192 + wv * 1024));
      dma16(rfl(slot + 8192 + wv * 1024), v16, rk, rfl(a1 + k1 * 8192 + wv * 1024));
      if constexpr (SC) { const uint32_t t = wv & 1; dma4(rfl(slot + KEYS + t * 256), v4, rk, rfl((t ? a1 + k1 * 256 : a0 + k0 * 256) + PB * 128)); }
    };
    const uint32_t tile = wv & 3, vkey = L0 + tile * 4096 + (n >> 4) * 2048 + (n & 15) * 16 + h * 256, vscale = L0 + KEYS + tile * 128 + n * 4;
    auto take = [&](uint32_t i, TileLoads& l) {
      const uint32_t s = rfl((i % NS) * SLOT), p = vkey + s;
      sfor<0, 4>([&](auto j) { l.c[j] = lds16(p, j * 512); }); l.s = lds4(vscale + s, 0);
    };
    // ---- prologue: NS requests, each followed by the stores a loop iteration issues (dropped here), so that one vmcnt count fits every iteration
    v16i ids = sload16(rt_, entry(0)); v2i idn = sload2(rt_, entry(NS));
    lgkm0(); landed_s(ids);
    sfor<0, NS>([&](auto i) {
      if constexpr (PT == 1) request(i, ids[2 * i], ids[2 * i + 1]);
      else { const uint32_t e = (entry(i) - entry(0)) / 4; uint32_t p = ids[0]; sfor<1, NS * 2 / PT + 1>([&](auto j) { p = e == j ? ids[0 + j] : p; }); request(i, p, p); }
      sfor<0, (i == NS - 1 && NP > 0) ? NP - 1 : NP>([&](auto) { put(ro, OOB, 0.f); });
    });
#if STAMP
    if (wv == 0) tb = rt();
#endif
    vmwait<(NS - 1) * (ND + NP) + (NP ? NP - 1 : 0)>(); bar();  // step 0 has landed, and so have q and w, which are older
#if STAMP
    if (wv == 0) t1 = rt();
#endif
    Row row[NR_]; sfor<0, NR>([&](auto r) { take_row(row[r], L0 + ROWS_AT + (R0 + r) * ROW_KB * 1024, lane); });
    TileLoads in[2]; take(0, in[0]);
    // ---- the loop, software pipelined: row r's two MFMAs issue around the halves of row r - 1's fold; the last row folds in the next step. Rows
    // 2 p and 2 p + 1 share a store, lanes 0-31 the even row, 32-63 the odd one (dropped where the wave has no such row).
    constexpr int N = NP + (NS - 2) * (ND + NP);  // VMEM operations of this wave younger than the DMA of step i + 1 when step i waits for it
    v16f acc[2]; asm volatile("" : "=v"(acc[0]), "=v"(acc[1]));
    constexpr uint32_t DROP = 0x7ffffff0u;  // OOB for a store offset that keeps growing: past the request's logits, and never wraps
    uint32_t off[NP_], offl = DROP; float c0 = 0, c1 = 0, x[2] = {0, 0}, sl = 0;
    sfor<0, NP>([&](auto p) { off[p] = 2 * p + 1 < NR || h == 0 ? ((R0 + 2 * p + h) * stride + s0 * STEP_KEYS + tile * 32 + n) * 4 : DROP; });
    auto next = [&](uint32_t i) { vmwait<N>(); bar(); lgkm0(); landed_s(idn); request(i + NS, idn[0], idn[1]); idn = sload2(rt_, entry(i + NS + 1)); };
    auto step = [&](uint32_t i, auto t, auto par) {  // step i's keys are in tile t, its first row computes in accumulator par
      Tile k; lgkm0(); tile_landed(k, in[t]);
      if (__builtin_expect(s0 + i >= clean, 0)) {  // the end of the request: drop the columns a row does not see
        const int j = (s0 + i) * STEP_KEYS + tile * 32 + n;
        sfor<0, NP>([&](auto p) { const int r = 2 * p + h; off[p] = r < NR && j < (int)L + 1 - RQ + R0 + r ? ((R0 + r) * stride + j) * 4 : DROP; });
      }
      sfor<0, NR>([&](auto r) {
        constexpr int C = (decltype(par)::value + r) & 1, P = C ^ 1, PR = r ? r - 1 : NR - 1;  // this row's accumulator, the previous row's, that row
        mf1(acc[C], row[r].a, k.a);
        // 20 wait states from the second MFMA of the row before to the first read of its sums (LLVM: XDL write of 16 passes to VALU read on gfx950):
        // that row's fold, this MFMA and one or two s_nop. Row 0 has the store and the barrier in between.
        if constexpr (r % 2 == 1 || NR == 1) nops<2>(); else if constexpr (r > 0) nops<1>();
        fold1(acc[P], row[PR], c0, c1);
        mf2(acc[C], row[r].b, k.b);
        x[PR & 1] = fold2(acc[P], row[PR], c0, c1);
        if constexpr (r == 0) { put(ro, offl, tail(x[0], x[(NR - 1) & 1], sl)); next(i); take(i + 1, in[t ^ 1]); }
        else if constexpr (r % 2 == 0) put(ro, off[r / 2 - 1], tail(x[0], x[1], k.s));
      });
      offl = off[NP_ - 1]; sl = k.s;
      sfor<0, NP>([&](auto p) { off[p] += STEP_KEYS * 4; });
    };
    auto finish = [&](auto a, auto t) {  // the last row's fold; `in[t]` was asked for in vain, its registers stay taken until it lands
      nops<4>(); fold1(acc[a], row[NR_ - 1], c0, c1); x[(NR - 1) & 1] = fold2(acc[a], row[NR_ - 1], c0, c1); put(ro, offl, tail(x[0], x[(NR - 1) & 1], sl));
      lgkm0(); sfor<0, 4>([&](auto j) { landed(in[t].c[j]); }); landed(in[t].s);
    };
    if constexpr (NR == 0) {  // one row a request: these waves only load
      for (uint32_t i = 0; i < cnt; ++i) next(i);
    } else {
      // step i computes in accumulator parity i * NR; two steps a turn, so that neither the keys nor the accumulators are ever copied
      for (uint32_t i = 0;;) {
        step(i, ic<0>{}, ic<0>{}); if (++i == cnt) { finish(ic<(NR - 1) & 1>{}, ic<1>{}); break; }
        step(i, ic<1>{}, ic<NR & 1>{}); if (++i == cnt) { finish(ic<((NR & 1) + NR - 1) & 1>{}, ic<0>{}); break; }
      }
    }
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");  // no DMA may outlive the LDS
    landed_s(idn);  // the last lookup is never used, but its registers must not serve anything else while it is on its way
  };
  constexpr ic<0> zero; constexpr ic<1> one;
  if (wv < 4) body(zero, ic<RA>{}, zero);
  else body(ic<RA>{}, ic<RB>{}, one);
#if STAMP
  if (wv == 0 && lane == 0) { uint32_t xcc; asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(xcc)); ts[g * 4] = t0; ts[g * 4 + 1] = t1; ts[g * 4 + 2] = rt(); ts[g * 4 + 3] = (uint64_t)cnt << 8 | (xcc & 15); ts[1024 + g * 2] = ta; ts[1024 + g * 2 + 1] = tb; }
#endif
}
