// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// What the prefill top-k kernels share, whatever the format of the keys: the entries of their lists, logits as integers of the same order, and the exact choice
// of the K best of what a source offers, for two rows at a time.
#pragma once
#include "common.h"
#define INLINE __attribute__((always_inline))
constexpr uint32_t ROW1 = 1u << 31;
typedef v2i Entry;  // {logit bits, key | odd row of the pair << 31}
typedef v4i Entry2 __attribute__((aligned(8)));

D_ uint64_t ballot(bool b) { return __builtin_amdgcn_ballot_w64(b); }
D_ uint32_t count(bool b) { return __builtin_popcountll(ballot(b)); }
D_ uint32_t below(uint64_t m) { return __builtin_amdgcn_mbcnt_hi((uint32_t)(m >> 32), __builtin_amdgcn_mbcnt_lo((uint32_t)m, 0)); }
// Logits as integers in the same order. Minus zero equals zero, as it does for the comparison of the scan.
D_ uint32_t order_of(float v) { const uint32_t b = __builtin_bit_cast(uint32_t, v + 0.0f); return b ^ ((uint32_t)((int)b >> 31) | 0x80000000u); }
D_ float value_of(uint32_t o) { return __builtin_bit_cast(float, o >> 31 ? o ^ 0x80000000u : ~o); }
// The lanes with v >= thr write {v, id} at LDS byte `at` and up. Only the comparison is paid where no lane has one.
D_ void append(float v, float thr, uint32_t id, uint32_t& at) {
  uint64_t save; uint32_t a, c;
  asm volatile("v_cmp_ge_f32_e32 vcc, %[v], %[thr]\n\ts_and_saveexec_b64 %[save], vcc\n\ts_cbranch_execz 1f\n\t"
               "v_mbcnt_lo_u32_b32 %[a], vcc_lo, 0\n\tv_mbcnt_hi_u32_b32 %[a], vcc_hi, %[a]\n\tv_lshl_add_u32 %[a], %[a], 3, %[at]\n\t"
               "ds_write2_b32 %[a], %[v], %[id] offset1:1\n\ts_bcnt1_i32_b64 %[c], vcc\n\ts_lshl_b32 %[c], %[c], 3\n\ts_add_u32 %[at], %[at], %[c]\n1:\n\ts_mov_b64 exec, %[save]"
               : [save] "=&s"(save), [a] "=&v"(a), [c] "=&s"(c), [at] "+&s"(at) : [v] "v"(v), [thr] "v"(thr), [id] "v"(id) : "vcc", "scc", "memory");
}

constexpr uint32_t FT = 256, BAND = 512;
constexpr int BIN_BITS = 17;                               // a bin of the first count: 1/64 octave
constexpr uint32_t CROWD_ORDER = (1u << BIN_BITS) - 1;     // where a crowded source begins: see `select`
static __shared__ uint32_t f_hist[2][256], f_order[2][BAND], f_key[2][BAND], f_out, f_band, f_room;  // f_out: a count for each row, 16 bits apiece; f_band, f_room: entries of the even and the odd row's bin
struct Cut { uint32_t lo, above, equal; };  // the K-th best entry's order lies in [lo, lo + 2^width): `above` entries beyond that, `equal` inside
static __shared__ Cut f_cut[2];
// The ids of the open rows (put_id(row, place, key)) from the entries source(f) offers, f(order from the row's base up, key, odd row, valid): twice as a rule,
// for a histogram and for the ids. A row offered fewer than it needs stays open. crowded_source: no order lies below CROWD_ORDER and thousands may be equal to it. They have the first bin for
// themselves, a wave counts its own at once, and any of them will do: no more passes to tell them apart.
template <class Source, class Put> D_ void select(Source&& source, Put&& put_id, bool (&open)[2], const int (&len)[2], uint32_t K, uint32_t lane, uint32_t wv, bool crowded_source = false) {
  auto clear = [&]() { __syncthreads(); f_hist[threadIdx.x & 1][threadIdx.x >> 1] = 0; f_hist[threadIdx.x & 1][128 + (threadIdx.x >> 1)] = 0; if (threadIdx.x == 0) f_out = f_band = f_room = 0; __syncthreads(); };
  auto tally = [&](uint32_t r, uint32_t bin) { __atomic_fetch_add((LDSP uint32_t*)&f_hist[r][bin], 1u, __ATOMIC_RELAXED); };
  // One digit of the selection for row r: the bin with the K-th best entry, `c.above` better ones known from before. Fewer than K in all: equal = 0.
  auto pick = [&](int r, Cut& c, int shift) {
    uint32_t above = c.above; bool done = false; uint32_t bin = 0, eq = 0;
    sfor<0, 4>([&](auto b) {
      if (done) return;
      const uint32_t x = f_hist[r][255 - b * 64 - lane]; uint32_t sum = x;
      sum += __builtin_amdgcn_update_dpp(0u, sum, 0x111, 0xf, 0xf, 0); sum += __builtin_amdgcn_update_dpp(0u, sum, 0x112, 0xf, 0xf, 0);
      sum += __builtin_amdgcn_update_dpp(0u, sum, 0x114, 0xf, 0xf, 0); sum += __builtin_amdgcn_update_dpp(0u, sum, 0x118, 0xf, 0xf, 0);
      const uint32_t q0 = __builtin_amdgcn_readlane(sum, 15), q1 = q0 + __builtin_amdgcn_readlane(sum, 31), q2 = q1 + __builtin_amdgcn_readlane(sum, 47);
      sum += above + (lane < 16 ? 0 : lane < 32 ? q0 : lane < 48 ? q1 : q2);
      const uint64_t m = ballot(sum >= K);
      if (m) { const uint32_t l = __builtin_ctzll(m); bin = 255 - b * 64 - l; eq = __builtin_amdgcn_readlane(x, l); above = __builtin_amdgcn_readlane(sum, l) - eq; done = true; }
      else above = __builtin_amdgcn_readlane(sum, 63);
    });
    c.above = above; c.equal = eq; if (done) c.lo += bin << shift;
  };
  auto picked = [&](Cut (&c)[2], int s0, int s1, bool w0_, bool w1_) {  // both rows' digits, by a wave each
    __syncthreads();
    if (wv == 0 && w0_) { pick(0, c[0], s0); if (lane == 0) f_cut[0] = c[0]; } if (wv == 1 && w1_) { pick(1, c[1], s1); if (lane == 0) f_cut[1] = c[1]; }
    __syncthreads(); if (w0_) c[0] = f_cut[0]; if (w1_) c[1] = f_cut[1];
  };
  Cut c[2] = {{0, 0, 0}, {0, 0, 0}}; int width[2]; bool all[2] = {false, false}, skip[2] = {!open[0], !open[1]}; constexpr int W1 = BIN_BITS;
  // Bins of 1/64 octave upward from the base, the last one for all beyond: the K-th best is mostly one of some 40 entries of its bin.
  clear();
  if (crowded_source) source([&](uint32_t o, uint32_t, bool odd, bool in) INLINE {
    const uint64_t e = ballot(in && o == CROWD_ORDER), e1 = e & ballot(odd), e0 = e & ~e1; if (in && o != CROWD_ORDER) tally(odd, min(o >> W1, 255u));
    if (lane == 0 && e0) atomicAdd(&f_hist[0][0], (uint32_t)__builtin_popcountll(e0)); if (lane == 1 && e1) atomicAdd(&f_hist[1][0], (uint32_t)__builtin_popcountll(e1));
  });
  else source([&](uint32_t o, uint32_t, bool odd, bool in) INLINE { if (in) tally(odd, min(o >> W1, 255u)); });
  picked(c, W1, W1, true, true);
  sfor<0, 2>([&](auto r) {
    width[r] = W1;
    if (c[r].above + c[r].equal < K) { all[r] = true; if (c[r].above < (uint32_t)len[r]) skip[r] = true; }  // all of a row's keys, or too few of them
    else if (crowded_source && c[r].lo == 0) { c[r].lo = CROWD_ORDER; width[r] = 0; }
    else if (c[r].lo == 255u << W1) { c[r].lo = 0; c[r].above = 0; width[r] = 32; }                          // far above the base: all bits of the order
  });
  auto crowded = [&](int r) { return !skip[r] && !all[r] && width[r] > 0 && (width[r] == 32 || c[r].equal > BAND); };
  while (crowded(0) || crowded(1)) {  // 8 more bits of the entries in [lo, lo + 2^width)
    const bool w[2] = {crowded(0), crowded(1)}; const int shift[2] = {max(width[0] - 8, 0), max(width[1] - 8, 0)}; clear();
    source([&](uint32_t o, uint32_t, bool odd, bool in) INLINE {
      const uint32_t d = o - (odd ? c[1].lo : c[0].lo); const int wd = odd ? width[1] : width[0];
      if (in && (odd ? w[1] : w[0]) && o >= (odd ? c[1].lo : c[0].lo) && (wd == 32 || d >> wd == 0)) tally(odd, d >> (odd ? shift[1] : shift[0]));
    });
    picked(c, shift[0], shift[1], w[0], w[1]);
    sfor<0, 2>([&](auto r) { if (w[r]) width[r] = shift[r]; });
  }
  // The entries beyond the bin of the K-th are in: ids 0 .. above - 1. Those of the bin go to LDS to be told apart; if they are all equal, the first ones fill up.
  uint32_t lo[2], hi[2], need[2]; sfor<0, 2>([&](auto r) { lo[r] = all[r] ? 0 : c[r].lo; hi[r] = all[r] ? 0 : c[r].lo + (1u << width[r]); need[r] = K - c[r].above; });
  __syncthreads();
  source([&](uint32_t o, uint32_t key, bool odd, bool in) INLINE {
    const uint32_t l = odd ? lo[1] : lo[0], t = odd ? hi[1] : hi[0]; in = in && !(odd ? skip[1] : skip[0]);
    const bool keep = in && o >= t, near = in && !keep && o >= l;
    const uint64_t m = ballot(keep), k0 = ballot(keep && !odd), b = ballot(near), b0 = ballot(near && !odd), k1 = m & ~k0, b1 = b & ~b0;
    if (m) {
      uint32_t to = 0; if (lane == 0) to = atomicAdd(&f_out, (uint32_t)(__builtin_popcountll(k0) | __builtin_popcountll(k1) << 16)); to = rfl(to);
      const uint32_t at = odd ? (to >> 16) + below(k1) : (to & 0xffff) + below(k0); if (keep) put_id(odd, at, key);
    }
    if (b) {
      uint32_t to = 0; if (lane == 0 && b0) to = atomicAdd(&f_band, (uint32_t)__builtin_popcountll(b0)); to = rfl(to);
      uint32_t t1 = 0; if (lane == 0 && b1) t1 = atomicAdd(&f_room, (uint32_t)__builtin_popcountll(b1)); t1 = rfl(t1);
      const uint32_t at = odd ? t1 + below(b1) : to + below(b0);
      if (near && (odd ? width[1] : width[0]) == 0) { if (at < (odd ? need[1] : need[0])) put_id(odd, (odd ? c[1].above : c[0].above) + at, key); }
      else if (near && at < BAND) { f_order[odd][at] = o; f_key[odd][at] = key; }
    }
  });
  __syncthreads();
  if (wv < 2 && !skip[wv] && !all[wv] && width[wv] > 0) {  // wave r: the best `need` of the bin
    const uint32_t r = wv, m = c[r].equal, V = (m + 63) / 64; uint32_t x = c[r].lo, beyond = 0, to = c[r].above; auto order = [&](uint32_t i) { return i < m ? f_order[r][min(i, BAND - 1)] : 0u; };
    for (int bit = width[r] - 1; bit >= 0; --bit) { uint32_t s = 0; for (uint32_t u = 0; u < V; ++u) s += count(u * 64 + lane < m && order(u * 64 + lane) >= (x | 1u << bit)); if (s >= need[r]) x |= 1u << bit; }
    for (uint32_t u = 0; u < V; ++u) beyond += count(u * 64 + lane < m && order(u * 64 + lane) > x);
    uint32_t ties = need[r] - beyond;
    for (uint32_t u = 0; u < V; ++u) {
      const uint32_t i = u * 64 + lane, o = order(i); bool keep = i < m && o > x; const bool tie = i < m && o == x; const uint64_t t = ballot(tie);
      keep = keep || (tie && below(t) < ties); ties -= min(ties, (uint32_t)__builtin_popcountll(t));
      const uint64_t g = ballot(keep); if (keep) put_id(r, to + below(g), f_key[r][min(i, BAND - 1)]); to += __builtin_popcountll(g);
    }
  }
  sfor<0, 2>([&](auto r) { if (!skip[r]) { if (all[r]) for (uint32_t i = c[r].above + threadIdx.x; i < K; i += FT) put_id(r, i, ~0u); open[r] = false; } });
}
