// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// FP8 index scoring for prefill rows on gfx950, packed: out[offs[r] + j - start[r]] = scale[j] * sum_h relu(q[r, h] . key[j]) * w[r, h] for the keys
// start[r] <= j < end[r] of a gathered run (128 bytes a key, scales apart). The logits are those of the K3.1 snapshot's kernel bit for bit, and of
// AITER's where it takes its kernel for large bands: same dot products, same two chains of heads, same order. Its other kernel differs in the last bit.
// A workgroup is 16 rows, 4 in each of 4 waves (one wave a SIMD, two workgroups a CU), over one of `splits` cuts of the keys, which stream through a
// ring of NS steps of 64 keys in LDS, one barrier a step. The two waves that share a SIMD belong to different workgroups and never wait for each other.
// The grid is [splits, row blocks]: workgroup i runs on XCD i % 8, so with 8 or 16 cuts each XCD keeps to its own part of the keys.
#include "common.h"
#ifndef NS
#define NS 6     // ring slots of 64 keys
#endif
#define INLINE __attribute__((always_inline))
constexpr int WR = 16, NR = 4, SK = 64, KEYS = SK * 128, SLOT = SK * 132, ND = 3, ST = 4;  // ND requests and ST stores of a wave a step
static_assert(NS >= 3 && (NS - 1) * (ND + ST) + 1 < 64 && NS * SLOT <= 80 * 1024, "ring");
static __shared__ char lds[NS * SLOT] __attribute__((aligned(1024)));
D_ void put_at(v4i rs, uint32_t vo, uint32_t so, float v) { asm volatile("buffer_store_dword %0, %1, %2, %3 offen " STORE :: "v"(v), "v"(vo), "s"(rs), "s"(so) : "memory"); }

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2, 2))) void
index_prefill(const char* Q, const char* KV, const char* W, float* out, const float* scale, const int* start, const int* end, const void* offs,
              uint32_t off64, uint32_t R, uint32_t S, uint32_t splits, uint32_t q_stride, uint32_t w_stride, uint32_t out_n) {
  const uint32_t lane = threadIdx.x & 63, wv = rfl(threadIdx.x >> 6), n = lane & 31, h = lane >> 5;
  // The longest rows, the last of a context, go first. The last block overlaps its neighbour: same values, same place.
  const uint32_t blk = rfl(gridDim.y - 1 - blockIdx.y), w0 = min(blk * WR, R - WR), r0 = w0 + wv * NR;
  int first = 0x7fffffff, last = 0, late = 0, early = 0x7fffffff;  // the rows' union [first, last) and intersection [late, early)
  sfor<0, WR>([&](auto r) {
    const int a = max(start[w0 + r], 0), e = min(end[w0 + r], (int)S);
    first = min(first, a); last = max(last, e); late = max(late, a); early = min(early, e);
  });
  int st[NR], en[NR], d[NR];  // logit of key j of row r at out[d[r] + j]
  sfor<0, NR>([&](auto r) {
    st[r] = max(start[r0 + r], 0); en[r] = min(end[r0 + r], (int)S);
    d[r] = (int)((off64 ? ((const int64_t*)offs)[r0 + r] : (int64_t)((const int*)offs)[r0 + r]) - st[r]);
  });
  const int steps = last > first ? (last - first + SK - 1) / SK : 0, per = (steps + splits - 1) / splits, s0 = blockIdx.x * per, s1 = min(steps, s0 + per), cnt = s1 - s0;
  if (cnt <= 0) return;
  // Steps every row sees whole, for rows that start together: a lane's place in `out` is then its own offset plus a scalar. The others mask every lane.
  const int clean = late == first && early > first ? (early - first) / SK : 0;

  const uint32_t L0 = rfl((uint32_t)(uintptr_t)&lds[0]);
  const v4i rk = mkrsrc((uint64_t)KV, S * 128), rs = mkrsrc((uint64_t)scale, S * 4), ro = mkrsrc((uint64_t)out, out_n * 4);
  RowLoads in[NR]; sfor<0, NR>([&](auto r) { load_row(in[r], Q + (uint64_t)(r0 + r) * q_stride, W + (uint64_t)(r0 + r) * w_stride * 4, n, h); });
  // ---- the ring. A lane moves 16 bytes; chunk c of key k lies at c ^ (k & 7) of the key's 128 bytes, so that the 8 lanes LDS serves at a time hit
  // different banks. Wave wv requests keys 8 wv + 32 u .. + 7 of a step (u = 0, 1) and, like every wave, the scales: same bytes to the same place.
  const uint32_t key_off = wv * 1024 + (lane >> 3) * 128 + 16 * ((lane & 7) ^ ((lane >> 3) & 7)), scale_off = lane * 4;
  auto request = [&](int i, uint32_t slot) INLINE {  // past the run: at the descriptor's end, so out of range, no traffic, but counted by vmcnt all the same
    const bool live = i < cnt; const uint32_t k0 = first + (s0 + i) * SK, m = L0 + slot * SLOT, ks = live ? k0 * 128 : S * 128, ss = live ? k0 * 4 : S * 4;
    dma16(rfl(m + wv * 1024), key_off, rk, rfl(ks)); dma16(rfl(m + wv * 1024 + 4096), key_off, rk, rfl(live ? min(ks + 4096, S * 128) : ks));
    dma4(rfl(m + KEYS), scale_off, rs, rfl(ss));
  };
  uint32_t kat[4]; sfor<0, 4>([&](auto j) { kat[j] = L0 + n * 128 + 16 * ((2 * j + h) ^ (n & 7)); });
  const uint32_t sat = L0 + KEYS + n * 4;
  auto take = [&](auto slot, auto t, TileLoads& l) INLINE { sfor<0, 4>([&](auto j) { l.c[j] = lds16(kat[j], slot * SLOT + t * 4096); }); l.s = lds4(sat, slot * SLOT + t * 128); };
  // ---- prologue: NS requests, each followed by the stores the loop issues between two (dropped here), so that one vmcnt count fits every step
  sfor<0, NS>([&](auto i) { request(i, i); sfor<0, i == NS - 1 ? 1 : ST>([&](auto) { put_at(ro, OOB, 0, 0.f); }); });
  vmwait<(NS - 1) * (ND + ST) + 1>(); bar();  // step 0 has landed, and so have q and w, which are older
  Row row[NR]; sfor<0, NR>([&](auto r) { row_landed(row[r], in[r]); });
  // ---- the loop, software pipelined: row r's two MFMAs issue around the halves of row r - 1's fold; row 3 folds during the next tile. Rows 2 p and
  // 2 p + 1 share a store, lanes 0-31 the even row, 32-63 the odd one.
  constexpr int N = (NS - 2) * ND + (NS - 1) * ST;  // VMEM operations of this wave younger than the DMA of step i + 1 when step i waits for it
  v16f acc[2]; asm volatile("" : "=v"(acc[0]), "=v"(acc[1]));
  TileLoads tl[2]; float c0 = 0, c1 = 0, x[2] = {0, 0}, sl = 0;
  uint32_t base[2], off[2], offl = OOB, sol = 0; sfor<0, 2>([&](auto p) { off[p] = base[p] = ((h ? d[2 * p + 1] : d[2 * p]) + first + n) * 4; });
  auto tile = [&](int i, auto slot, auto t) INLINE {  // tile t of step i, which lies in `slot`
    const int s = s0 + i; uint32_t so = (s * SK + t * 32) * 4;
    Tile k; lgkm0(); tile_landed(k, tl[t]);
    if (__builtin_expect(s >= clean, 0)) {
      const int j = first + s * SK + t * 32 + n;
      sfor<0, 2>([&](auto p) { const int a = h ? st[2 * p + 1] : st[2 * p], e = h ? en[2 * p + 1] : en[2 * p]; off[p] = j >= a && j < e ? base[p] + so : OOB; }); so = 0;
    }
    sfor<0, NR>([&](auto r) INLINE {
      constexpr int C = r & 1, P = C ^ 1, PR = (r + NR - 1) % NR;  // this row's accumulator, the previous row's, that row
      mf1(acc[C], row[r].a, k.a); if constexpr (r % 2 == 1) nops<2>(); else if constexpr (r > 0) nops<1>();  // 20 wait states, see decode.hip
      fold1(acc[P], row[PR], c0, c1);
      mf2(acc[C], row[r].b, k.b);
      x[PR & 1] = fold2(acc[P], row[PR], c0, c1);
      if constexpr (r == 0) {
        put_at(ro, offl, rfl(sol), tail(x[0], x[1], sl));
        if constexpr (t == 0) take(slot, ic<1>{}, tl[1]);
        else { vmwait<N>(); bar(); request(i + NS, slot); take(ic<(slot + 1) % NS>{}, ic<0>{}, tl[0]); }  // every wave holds step i in registers: its slot is free
      } else if constexpr (r == 2) put_at(ro, off[0], rfl(so), tail(x[0], x[1], k.s));
    });
    offl = off[1]; sol = so; sl = k.s;
  };
  take(ic<0>{}, ic<0>{}, tl[0]);
  for (int i = 0; i < cnt; i += NS) sfor<0, NS>([&](auto slot) INLINE { if (i + slot < cnt) { tile(i + slot, slot, ic<0>{}); tile(i + slot, slot, ic<1>{}); } });  // one copy a slot: its offsets are immediates
  nops<4>(); fold1(acc[1], row[NR - 1], c0, c1); x[1] = fold2(acc[1], row[NR - 1], c0, c1);
  put_at(ro, offl, rfl(sol), tail(x[0], x[1], sl));
  lgkm0(); sfor<0, 4>([&](auto j) { landed(tl[0].c[j]); }); landed(tl[0].s);
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");  // no DMA may outlive the LDS
}
