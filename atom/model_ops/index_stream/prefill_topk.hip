// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// The K best keys of every prefill row on gfx950 without a logits plane: scale[j] * sum_h relu(q[r, h] . key[j]) * w[r, h] for the keys start[r] <= j < end[r]
// of a gathered run, bit for bit the logits of prefill.hip, of which only those that can matter ever leave the registers. Four kernels, a launch each:
//   index_topk_threshold  scores one key in K / EXPECT spread over a row's range and takes the logit that some more than K of all its keys should reach.
//   index_topk_scan       prefill.hip's loop over all keys. Where that stores, this compares: the few keys at or above their row's threshold go to a buffer in
//                         LDS and from there, CHUNK at a time, to the list of their pair of rows, which all cuts of the keys share.
//   index_topk_final      selects exactly K of a pair's listed keys. No key below the threshold can be among the K best if K keys reach it.
//   index_topk_retry      selects from all keys of a row, scored again, where fewer than K reach the threshold or the list ran over.
// The threshold is a guess that only costs time when it is bad; the ids are those of an exact top-K always (which of several equal logits at the cut: any).
#define SGPR_GAP "s_nop 4\n\t"  // index_topk_scan reloads a spilled offset two wait states ahead of a DMA
#include "topk_select.h"
#ifndef NS
#define NS 6         // ring slots of 64 keys
#endif
#ifndef EXPECT
#define EXPECT 32    // of a row's K best keys, those in the sample its threshold is guessed from
#endif
#ifndef SIGMAS
#define SIGMAS 5.0f
#endif
#ifndef AR
#define AR 4         // rows a wave of index_topk_threshold: 4, or 1 for a pass too small to fill the CUs
#endif
constexpr int WR = 16, NR = 4, SK = 64, KEYS = SK * 128, SLOT = SK * 132, ND = 3;  // ND requests of a wave a step
#ifndef CHUNK
#define CHUNK 256    // entries that go to a list at a time: each time the wave waits for an atomic and with it for its keys on their way
#endif
constexpr uint32_t HOLD = CHUNK + 128;                                             // a step appends at most 2 x 64 entries to a buffer
constexpr uint32_t LIST_ALL = 3584;                                                // rows of so few keys list every one
static_assert(NS >= 3 && NS <= 7 && NS * SLOT + WR / 2 * HOLD * 8 <= 80 * 1024, "two workgroups a CU");

D_ uint32_t num_pairs(uint32_t rows) { return (rows + WR - 1) / WR * (WR / 2); }  // lists; the count after theirs is that of the rows the threshold failed
struct Rows { const char* Q; const char* KV; const char* W; const float* scale; const int* start; const int* end; uint32_t R, S, q_stride, w_stride; };
D_ void load_row_of(RowLoads& l, const Rows& a, uint32_t r, uint32_t n, uint32_t h) { load_row(l, a.Q + (uint64_t)r * a.q_stride, a.W + (uint64_t)r * a.w_stride * 4, n, h); }
// ---- scoring outside the ring: any 32 keys, one a lane pair, against one row; plain order, every wait inside
D_ void load_keys(Tile& k, const Rows& a, uint32_t j, uint32_t h) {
  TileLoads l; sfor<0, 4>([&](auto c) { l.c[c] = get16(a.KV, j * 128 + h * 16 + 32 * c); }); const float s = a.scale[j];
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); sfor<0, 4>([&](auto c) { landed(l.c[c]); });
  k.a = cat(l.c[0], l.c[1]); k.b = cat(l.c[2], l.c[3]); k.s = s;
}
D_ float half_logit(const Row& r, const Tile& k) {  // the sum over the 16 heads a lane holds
  v16f acc; float c0, c1; mf1(acc, r.a, k.a); mf2(acc, r.b, k.b); nops<8>(); nops<8>(); nops<4>(); fold1(acc, r, c0, c1); return fold2(acc, r, c0, c1);
}

// ---------------------------------------------------------------------------------------------------------------------------------- threshold
constexpr uint32_t BEST = 256;  // a row's samples in LDS before they are thinned out to the best
constexpr int BATCH = 4;        // tiles of 32 sample keys the four waves fetch together, a quarter each
static __shared__ char lds_keys[2][BATCH * 32 * 132] __attribute__((aligned(1024)));
static __shared__ float lds_best[4 * AR][BEST + 32];
// At most the m-th largest of the c values at v, c <= BEST + 32, m <= c, and that to 20 bits; to all of them if more than `room` values lie above it.
D_ float mth(const LDSP float* v, uint32_t c, uint32_t m, uint32_t lane, uint32_t room = ~0u) {
  constexpr int V = (BEST + 32 + 63) / 64; uint32_t o[V]; sfor<0, V>([&](auto u) { const uint32_t i = u * 64 + lane; o[u] = i < c ? order_of(v[i]) : 0u; });
  auto from = [&](uint32_t y) { uint32_t n = 0; sfor<0, V>([&](auto u) { if (u * 64 < c) n += count(o[u] >= y); }); return n; };
  uint32_t x = 0; int bit = 31; for (; bit >= 12; --bit) if (from(x | 1u << bit) >= m) x |= 1u << bit;
  if (__builtin_expect(room < c && from(x + 1) > room, 0)) for (; bit >= 0; --bit) if (from(x | 1u << bit) >= m) x |= 1u << bit;
  return value_of(x);
}
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2, 2))) void
index_topk_threshold(Rows a, float* thr, uint32_t* counts, uint32_t K) {
  constexpr int GR = 4 * AR, PAIRS = (AR + 1) / 2;
  const uint32_t lane = threadIdx.x & 63, wv = rfl(threadIdx.x >> 6), n = lane & 31, h = lane >> 5, g0 = rfl(min(blockIdx.x * GR, a.R - GR)), r0 = g0 + wv * AR;
  if (const uint32_t p = blockIdx.x * (WR / 2) + threadIdx.x; threadIdx.x < WR / 2 && p < num_pairs(a.R)) counts[p] = 0;  // for index_topk_scan
  if (blockIdx.x == 0 && threadIdx.x == 0) counts[num_pairs(a.R)] = 0;
  RowLoads in[AR]; sfor<0, AR>([&](auto r) { load_row_of(in[r], a, r0 + r, n, h); });
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); Row row[AR]; sfor<0, AR>([&](auto r) { row_landed(row[r], in[r]); });
  int st[GR], len[GR]; uint32_t todo = 0; LDSP float* const best = (LDSP float*)&lds_best[wv * AR][0];
  sfor<0, GR>([&](auto r) { st[r] = max(a.start[g0 + r], 0); len[r] = max(min(a.end[g0 + r], (int)a.S) - st[r], 0); if (len[r] > (int)LIST_ALL) todo |= 1u << r; });
  sfor<0, AR>([&](auto r) { if (lane == 0 && !(todo >> (wv * AR + r) & 1)) thr[r0 + r] = -__builtin_inff(); });
  const uint32_t K0 = rfl((uint32_t)(uintptr_t)&lds_keys[0][0]); constexpr uint32_t BUF = BATCH * 32 * 132, SCALES = BATCH * 4096;
  const v4i rk = mkrsrc((uint64_t)a.KV, a.S * 128), rs = mkrsrc((uint64_t)a.scale, a.S * 4);
  while (todo) {  // rows of one request share the sample; a workgroup across two requests goes round twice
    const uint32_t lead = __builtin_ctz(todo); int s0 = 0, span = 0; sfor<0, GR>([&](auto r) { if (r == lead) { s0 = st[r]; span = len[r]; } });
    uint32_t group = 0; sfor<0, GR>([&](auto r) { if ((todo >> r & 1) && st[r] == s0 && abs(len[r] - span) <= span / 64) group |= 1u << r; });
    sfor<0, GR>([&](auto r) { if (group >> r & 1) span = min(span, len[r]); }); todo &= ~group; const uint32_t own = group >> (wv * AR) & ((1u << AR) - 1);
    // So many keys that EXPECT of the K best are among them, one from each of as many equal stretches, at a place that wanders from one stretch to the next,
    // so that no period of the text can hide from the sample. The threshold is the sample's `want`-th best: SIGMAS standard deviations of that count further down.
    const uint32_t batches = max((uint32_t)((float)span * EXPECT / (float)K) / (BATCH * 32), 1u), samples = batches * BATCH * 32;
    const float q = (float)K * (float)samples / (float)span, stretch = (float)span / (float)samples; const uint32_t want = min((uint32_t)(q + SIGMAS * __builtin_sqrtf(q)) + 3, min(samples, BEST));
    auto place = [&](uint32_t i) INLINE { return s0 + min((uint32_t)(((float)i + (float)(i * 40503u & 0xffff) * 0x1p-16f) * stretch), (uint32_t)span - 1); };
    // Batch b in buffer b % 2, keys as in the ring of prefill.hip. Wave w asks for keys 8 w .. 8 w + 7 of each tile.
    auto ask = [&](uint32_t b) INLINE {
      const uint32_t to = K0 + (b & 1) * BUF, k = wv * 8 + (lane >> 3), chunk = 16 * ((lane & 7) ^ ((lane >> 3) & 7));
      sfor<0, BATCH>([&](auto t) { dma16(rfl(to + t * 4096 + wv * 1024), place((b * BATCH + t) * 32 + k) * 128 + chunk, rk, 0); });
      sfor<0, BATCH / 2>([&](auto t) { dma4(rfl(to + SCALES + t * 256), place((b * BATCH + 2 * t) * 32 + lane) * 4, rs, 0); });
    };
    // Every sample above `low` is in the row's buffer, and `want` samples seen so far are at or above it.
    float low[PAIRS]; sfor<0, PAIRS>([&](auto p) { low[p] = -__builtin_inff(); }); uint32_t held[2 * PAIRS] = {};
    auto keep = [&](auto p, float (&x)[2], float sc) INLINE {  // the logits of rows 2 p and 2 p + 1 that beat `low`
      if constexpr (AR == 1) x[1] = x[0];
      const float v = tail(x[0], x[1], sc); const uint64_t m = ballot(v > low[p] && (AR > 1 || h == 0)); if (!m) return;
      const uint32_t lo = (uint32_t)m, hi = (uint32_t)(m >> 32), at = h ? held[2 * p + 1] + __builtin_amdgcn_mbcnt_hi(hi, 0) : held[2 * p] + __builtin_amdgcn_mbcnt_lo(lo, 0);
      if (m >> lane & 1) best[(2 * p + h) * (BEST + 32) + at] = v;
      held[2 * p] += __builtin_popcount(lo); held[2 * p + 1] += __builtin_popcount(hi);
      sfor<0, AR == 1 ? 1 : 2>([&](auto o) {
        if (__builtin_expect(held[2 * p + o] <= BEST, 1)) return;
        LDSP float* const e = best + (2 * p + o) * (BEST + 32); const uint32_t c = held[2 * p + o]; const float x_ = mth(e, c, want, lane, BEST / 2 + 32); uint32_t to = 0;
        for (uint32_t i = lane; i < ((c + 63) & ~63u); i += 64) { const float y = i < c ? e[i] : x_; const uint64_t g = ballot(y > x_); if (y > x_) e[to + below(g)] = y; to += __builtin_popcountll(g); }
        held[2 * p + o] = to; if (h == o || AR == 1) low[p] = x_;
      });
    };
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); bar(); ask(0);
    for (uint32_t b = 0; b < batches; ++b) {
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); bar();  // batch b has landed and nobody reads batch b - 1 any more
      if (b + 1 < batches) ask(b + 1);
      if (!own) continue;
      // Pipelined as the scan is, over the rows of all tiles of the batch: a row's MFMAs issue around the halves of the fold of the one before.
      v16f acc[2]; asm volatile("" : "=v"(acc[0]), "=v"(acc[1])); float c0, c1, x[2], sl = 0;
      sfor<0, BATCH>([&](auto t) INLINE {
        const uint32_t from = K0 + (b & 1) * BUF; v4i c[4]; sfor<0, 4>([&](auto j) { c[j] = *(const LDSP v4i*)(from + t * 4096 + n * 128 + 16 * ((2 * j + h) ^ (n & 7))); });
        Tile k; k.a = cat(c[0], c[1]); k.b = cat(c[2], c[3]); k.s = *(const LDSP float*)(from + SCALES + t * 128 + n * 4); landed(k.a); landed(k.b);
        sfor<0, AR>([&](auto r) INLINE {
          constexpr int U = t * AR + r, C = U & 1, P = C ^ 1, PR = (r + AR - 1) % AR;
          mf1(acc[C], row[r].a, k.a); if constexpr (U == 1) { nops<8>(); nops<8>(); } nops<3>();  // 20 wait states after the MFMA the fold reads
          if constexpr (U > 0) fold1(acc[P], row[PR], c0, c1);
          mf2(acc[C], row[r].b, k.b);
          if constexpr (U > 0) { x[PR & 1] = fold2(acc[P], row[PR], c0, c1); if constexpr (PR % 2 == 1 || AR == 1) keep(ic<PR / 2>{}, x, r == 0 ? sl : k.s); }
        });
        sl = k.s;
      });
      constexpr int L = AR - 1, P = (BATCH * AR - 1) & 1; nops<8>(); nops<8>(); nops<4>(); fold1(acc[P], row[L], c0, c1); x[L & 1] = fold2(acc[P], row[L], c0, c1); keep(ic<L / 2>{}, x, sl);
    }
    sfor<0, AR>([&](auto r) {
      if (!(own >> r & 1)) return;
      const uint32_t c = held[r]; const float x = c >= want ? mth(best + r * (BEST + 32), c, want, lane) : __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, low[r / 2]), (r & 1) * 32));
      if (lane == 0) thr[r0 + r] = x;
    });
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");  // no DMA may outlive the LDS
}

// --------------------------------------------------------------------------------------------------------------------------------------- scan
static __shared__ char lds_ring[NS * SLOT] __attribute__((aligned(1024)));
static __shared__ Entry lds_hold[WR / 2][HOLD] __attribute__((aligned(16)));

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2, 2))) void
index_topk_scan(Rows a, const float* thr_in, uint32_t* counts, Entry* lists, uint32_t cap, uint32_t splits) {
  const uint32_t lane = threadIdx.x & 63, wv = rfl(threadIdx.x >> 6), n = lane & 31, h = lane >> 5;
  // Workgroups as in prefill.hip, but the cuts of the keys are dealt out a step at a time: the keys worth listing lie close together, and cut x is always
  // XCD x % 8's. The last block overlaps its neighbour: it has lists of its own, and index_topk_final drops what both have.
  const uint32_t blk = rfl(gridDim.y - 1 - blockIdx.y), w0 = min(blk * WR, a.R - WR), r0 = w0 + wv * NR;
  int first = 0x7fffffff, last = 0, late = 0, early = 0x7fffffff;  // the rows' union [first, last) and intersection [late, early)
  sfor<0, WR>([&](auto r) {
    const int s = max(a.start[w0 + r], 0), e = min(a.end[w0 + r], (int)a.S);
    first = min(first, s); last = max(last, e); late = max(late, s); early = min(early, e);
  });
  int st[NR], en[NR]; float th[NR]; sfor<0, NR>([&](auto r) { st[r] = max(a.start[r0 + r], 0); en[r] = min(a.end[r0 + r], (int)a.S); th[r] = thr_in[r0 + r]; });
  const int steps = last > first ? (last - first + SK - 1) / SK : 0, s0 = blockIdx.x, cnt = (steps - s0 + (int)splits - 1) / (int)splits;  // this one's: s0 + i * splits
  if (s0 >= steps) return;
  const int clean0 = (late - first + SK - 1) / SK, clean1 = early > first ? (early - first) / SK : 0;  // steps every row sees whole: [clean0, clean1)
  const uint32_t pair = blk * (WR / 2) + wv * (NR / 2);

  const uint32_t L0 = rfl((uint32_t)(uintptr_t)&lds_ring[0]);
  const v4i rk = mkrsrc((uint64_t)a.KV, a.S * 128), rs = mkrsrc((uint64_t)a.scale, a.S * 4);
  RowLoads in[NR]; sfor<0, NR>([&](auto r) { load_row_of(in[r], a, r0 + r, n, h); });
  // ---- the ring of prefill.hip
  const uint32_t key_off = wv * 1024 + (lane >> 3) * 128 + 16 * ((lane & 7) ^ ((lane >> 3) & 7)), scale_off = lane * 4;
  auto request = [&](int i, uint32_t slot) INLINE {  // past the run: at the descriptor's end, so out of range, no traffic, but counted by vmcnt all the same
    const bool live = i < cnt; const uint32_t k0 = first + (s0 + i * splits) * SK, m = L0 + slot * SLOT, ks = live ? k0 * 128 : a.S * 128, ss = live ? k0 * 4 : a.S * 4;
    dma16(rfl(m + wv * 1024), key_off, rk, rfl(ks)); dma16(rfl(m + wv * 1024 + 4096), key_off, rk, rfl(live ? min(ks + 4096, a.S * 128) : ks));
    dma4(rfl(m + KEYS), scale_off, rs, rfl(ss));
  };
  uint32_t kat[4]; sfor<0, 4>([&](auto j) { kat[j] = L0 + n * 128 + 16 * ((2 * j + h) ^ (n & 7)); });
  const uint32_t sat = L0 + KEYS + n * 4;
  auto take = [&](auto slot, auto t, TileLoads& l) INLINE { sfor<0, 4>([&](auto j) { l.c[j] = lds16(kat[j], slot * SLOT + t * 4096); }); l.s = lds4(sat, slot * SLOT + t * 128); };
  sfor<0, NS>([&](auto i) { request(i, i); });
  vmwait<(NS - 1) * ND>(); bar();  // step 0 has landed, and so have q and w, which are older
  Row row[NR]; sfor<0, NR>([&](auto r) { row_landed(row[r], in[r]); });

  // ---- the buffers: entries of pair p at hold[p] .. at[p]
  uint32_t hold[2], at[2]; sfor<0, 2>([&](auto p) { at[p] = hold[p] = rfl((uint32_t)(uintptr_t)&lds_hold[wv * (NR / 2) + p][0]); });
  auto reserve = [&](auto p, uint32_t m) INLINE {
    uint32_t to = 0; if (lane == 0) to = __hip_atomic_fetch_add(counts + pair + p, m, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return rfl(to);
  };
  auto flush = [&](auto p) INLINE {  // CHUNK entries to the list, the rest to the front
    const uint32_t to = reserve(p, CHUNK); LDSP v4i* const l = (LDSP v4i*)hold[p];
    if (to + CHUNK <= cap) sfor<0, CHUNK / 128>([&](auto c) { ((Entry2*)(lists + (uint64_t)(pair + p) * cap + to))[c * 64 + lane] = l[c * 64 + lane]; });
    l[lane] = l[CHUNK / 2 + lane]; at[p] -= CHUNK * 8;
  };
  auto drain = [&](auto p) INLINE {
    const uint32_t m = (at[p] - hold[p]) / 8; if (!m) return;
    const uint32_t to = reserve(p, m); LDSP Entry* const l = (LDSP Entry*)hold[p];
    if (to + m <= cap) for (uint32_t i = lane; i < m; i += 64) lists[(uint64_t)(pair + p) * cap + to + i] = l[i];
  };

  // ---- the loop of prefill.hip, software pipelined: row r's two MFMAs issue around the halves of row r - 1's fold; row 3 folds during the next tile. Rows
  // 2 p and 2 p + 1 share a comparison, lanes 0-31 the even row, 32-63 the odd one.
  constexpr int N = (NS - 2) * ND;  // requests of this wave younger than the DMA of step i + 1 when step i waits for it (a flush in between only waits longer)
  v16f acc[2]; asm volatile("" : "=v"(acc[0]), "=v"(acc[1]));
  TileLoads tl[2]; float c0 = 0, c1 = 0, x[2] = {0, 0}, sl = 0;
  const float never = __builtin_nanf(""); const uint32_t nh = n | h << 31;
  float thr[2], now[2], thl = never; uint32_t idl = 0; sfor<0, 2>([&](auto p) { now[p] = thr[p] = h ? th[2 * p + 1] : th[2 * p]; });
  auto tile = [&](int i, auto slot, auto t) INLINE {  // tile t of step i, which lies in `slot`
    const int s = s0 + i * splits, kv = first + s * SK + t * 32;
    Tile k; lgkm0(); tile_landed(k, tl[t]);
    const bool edge = s < clean0 || s >= clean1;
    if (__builtin_expect(edge, 0)) { const int j = kv + n; sfor<0, 2>([&](auto p) { const int b = h ? st[2 * p + 1] : st[2 * p], e = h ? en[2 * p + 1] : en[2 * p]; now[p] = j >= b && j < e ? thr[p] : never; }); }
    const uint32_t id = rfl(kv) + nh;
    sfor<0, NR>([&](auto r) INLINE {
      constexpr int C = r & 1, P = C ^ 1, PR = (r + NR - 1) % NR;  // this row's accumulator, the previous row's, that row
      mf1(acc[C], row[r].a, k.a); if constexpr (r % 2 == 1) nops<2>(); else if constexpr (r > 0) nops<1>(); else nops<2>();  // 20 wait states, see decode.hip
      fold1(acc[P], row[PR], c0, c1);
      mf2(acc[C], row[r].b, k.b);
      x[PR & 1] = fold2(acc[P], row[PR], c0, c1);
      if constexpr (r == 0) {
        append(tail(x[0], x[1], sl), thl, idl, at[1]);
        if constexpr (t == 0) take(slot, ic<1>{}, tl[1]);
        else { vmwait<N>(); bar(); request(i + NS, slot); take(ic<(slot + 1) % NS>{}, ic<0>{}, tl[0]); }  // every wave holds step i in registers: its slot is free
      } else if constexpr (r == 2) append(tail(x[0], x[1], k.s), now[0], id, at[0]);
    });
    thl = now[1]; sl = k.s; idl = id;
    if (__builtin_expect(edge, 0)) { now[0] = thr[0]; now[1] = thr[1]; }
  };
  take(ic<0>{}, ic<0>{}, tl[0]);
  for (int i = 0; i < cnt; i += NS)
    sfor<0, NS>([&](auto slot) INLINE {
      if (i + slot < cnt) {
        tile(i + slot, slot, ic<0>{}); tile(i + slot, slot, ic<1>{});
        sfor<0, 2>([&](auto p) INLINE { if (__builtin_expect(at[p] >= hold[p] + CHUNK * 8, 0)) flush(p); });
      }
    });
  nops<4>(); fold1(acc[1], row[NR - 1], c0, c1); x[1] = fold2(acc[1], row[NR - 1], c0, c1);
  append(tail(x[0], x[1], sl), thl, idl, at[1]);
  lgkm0(); sfor<0, 4>([&](auto j) { landed(tl[0].c[j]); }); landed(tl[0].s);
  sfor<0, 2>([&](auto p) INLINE { drain(p); });
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");  // no DMA may outlive the LDS
}

// -------------------------------------------------------------------------------------------------------------------------------------- final
extern "C" __global__ __launch_bounds__(FT) void
index_topk_final(Rows a, const float* thr_in, uint32_t* counts, const Entry* lists, int* ids, uint32_t* failed, uint32_t cap, uint32_t K, uint32_t id_stride) {
  const uint32_t lane = threadIdx.x & 63, wv = rfl(threadIdx.x >> 6), pair = blockIdx.x, blk = pair / (WR / 2), w0 = min(blk * WR, a.R - WR), r0 = w0 + pair % (WR / 2) * 2;
  bool open[2] = {r0 >= blk * WR, r0 + 1 >= blk * WR};  // rows still without ids; never those the block before has
  if (!open[1]) return;
  int st[2], len[2]; uint32_t base[2];
  sfor<0, 2>([&](auto r) { st[r] = max(a.start[r0 + r], 0); len[r] = max(min(a.end[r0 + r], (int)a.S) - st[r], 0); base[r] = order_of(thr_in[r0 + r]); });
  const uint32_t n = counts[pair]; const bool over = n > cap; const Entry* const from = lists + (uint64_t)pair * cap;
  auto listed = [&](auto&& f) INLINE {  // the pair's list, UN loads of a wave on their way
    constexpr int UN = 8;
    for (uint32_t i = wv * 64; i < n; i += FT * UN) {
      Entry e[UN]; sfor<0, UN>([&](auto u) { e[u] = from[min(i + u * FT + lane, n - 1)]; });
      sfor<0, UN>([&](auto u) INLINE {
        if (i + u * FT >= n) return;
        const bool odd = e[u].y < 0; f(order_of(__builtin_bit_cast(float, e[u].x)) - (odd ? base[1] : base[0]), ((uint32_t)e[u].y & ~ROW1) - (odd ? st[1] : st[0]), odd, i + u * FT + lane < n);
      });
    }
  };
  if (!over) select(listed, [&](uint32_t r, uint32_t i, uint32_t key) { ids[(uint64_t)(r0 + r) * id_stride + i] = (int)key; }, open, len, K, lane, wv);
  if (threadIdx.x < 2 && open[threadIdx.x]) failed[__hip_atomic_fetch_add(counts + num_pairs(a.R), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)] = (r0 + threadIdx.x) | (over ? ROW1 : 0u);
}

// Rows the threshold failed: all keys of a row scored again, as the source of the selection: from the same threshold if its list ran over, else from two
// octaves below, and if need be from the lowest order. RETRY workgroups share the rows; without any they are gone at once.
constexpr uint32_t RETRY = 256;
extern "C" __global__ __launch_bounds__(FT) __attribute__((amdgpu_waves_per_eu(2, 2))) void
index_topk_retry(Rows a, const float* thr_in, const uint32_t* counts, int* ids, const uint32_t* failed, uint32_t K, uint32_t id_stride) {
  const uint32_t lane = threadIdx.x & 63, wv = rfl(threadIdx.x >> 6), rows = counts[num_pairs(a.R)];
  for (uint32_t f_ = blockIdx.x; f_ < rows; f_ += RETRY) {
    const uint32_t tag = rfl(failed[f_]), row_ = tag & ~ROW1; const bool over = tag >> 31; const int st = max(a.start[row_], 0), len[2] = {max(min(a.end[row_], (int)a.S) - st, 0), 0};
    const uint32_t low = order_of(thr_in[row_]); uint32_t base = over ? low : low > 1u << 24 ? low - (1u << 24) : 0; bool open[2] = {true, false};
    auto scored = [&](auto&& f) INLINE {  // UN tiles of keys of a wave on their way
      constexpr int UN = 8; const uint32_t m = len[0], n_ = lane & 31, h = lane >> 5; RowLoads in; load_row_of(in, a, row_, n_, h); asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); Row row; row_landed(row, in);
      for (uint32_t i = wv * 32; i < m; i += FT / 2 * UN) {
        TileLoads l[UN];
        sfor<0, UN>([&](auto u) { const uint32_t j = st + min(i + u * (FT / 2) + n_, m - 1); const v4i* const key = (const v4i*)(a.KV + (uint64_t)j * 128 + h * 16); sfor<0, 4>([&](auto c) { l[u].c[c] = key[2 * c]; }); l[u].s = a.scale[j]; });
        sfor<0, UN>([&](auto u) INLINE {
          const uint32_t j = i + u * (FT / 2) + n_; if (i + u * (FT / 2) >= m) return;
          Tile k; k.a = cat(l[u].c[0], l[u].c[1]); k.b = cat(l[u].c[2], l[u].c[3]); k.s = l[u].s; const float v = half_logit(row, k); const uint32_t o = order_of(tail(v, v, k.s));
          f(o - base, j, false, h == 0 && j < m && o >= base);
        });
      }
    };
    for (int go = 0; go < 2 && open[0]; ++go, base = 0) select(scored, [&](uint32_t, uint32_t i, uint32_t key) { ids[(uint64_t)row_ * id_stride + i] = (int)key; }, open, len, K, lane, wv);
    __syncthreads();
  }
}
