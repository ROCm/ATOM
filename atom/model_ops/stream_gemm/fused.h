// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// The small launches around a decode GEMM as parts of its own launch (kernel.hip includes this for a kernel that has one of them):
//   NORM=1  C = rmsnorm(A) @ B^T with the norm's gain: A <- BF16(A gain) on its way into the MFMAs, the sum of squares beside them, and 1 / rms, a factor of
//           the whole output row, on the summed partials. One rounding of A as in a launch of its own.
//   TOPK=1  B is [router | latent down] of one buffer. The router's 896 rows are on workgroups 0 .. RGROUPS - 1, narrower than the others, so they end first. They
//           post the BF16 logits past the L2 into `mail`, whose words hold EMPTY until then, and take the top 16 of a row each as it fills: sigmoid +
//           bias, AITER's order and weights (biased_grouped_topk). The reader leaves its row EMPTY for the next launch.
#pragma once
typedef float v2f __attribute__((ext_vector_type(2)));
typedef __bf16 v2b __attribute__((ext_vector_type(2)));
typedef unsigned v4u __attribute__((ext_vector_type(4)));
typedef unsigned v3u __attribute__((ext_vector_type(3)));
typedef unsigned v2u __attribute__((ext_vector_type(2)));
typedef float v3f __attribute__((ext_vector_type(3)));
struct Ext {
  const float* bias; int* ids; float* wts; const int* valid; char *logits, *mail;  // TOPK; mail: BF16 [rows, 896] between launches of a stream, all ones
  const char* nw;                                                           // NORM: the gain, BF16 [K]
  char* flags;                                                              // 256 bytes a band, zero before the first launch
  float neps, scale;
  const char *wv, *o; uint32_t ldo;                                         // GATE: W_V [96, 128, 512] and the attention's output [M, 96, 512], ldo bytes a row
};
constexpr int NR = 896, TOP = 16, RG = RGROUPS;  // router rows of B, picks, workgroups of the router

D_ __amdgpu_buffer_rsrc_t buf(const void* p) { return __builtin_amdgcn_make_buffer_rsrc((void*)p, 0, -1, (7 << 12) | (4 << 15)); }
// Cache policy bits (CDNA 4 ISA, 9.1.10). Loads: nt misses the L1 and is served by the L2; sc1 goes past the L2 too, of which each XCD has its own.
// Stores: 0 ends in the L2, sc0 sc1 in memory.
constexpr int NT = 2, DEVICE = 16, THROUGH = 17;

// Each lane polls its flag at `at` until the flags of all of them hold launch `gen` or a later one.
D_ void await(__amdgpu_buffer_rsrc_t r, uint32_t at, uint32_t gen) {
  for (uint32_t n = 0;; n++) {
    asm volatile("" ::: "memory"); uint32_t v = __builtin_amdgcn_raw_buffer_load_b32(r, at, 0, NT);  // the asm: else the load, not volatile, leaves the loop
    if (!__builtin_amdgcn_ballot_w64((int32_t)(v - gen) < 0)) return;
    if (n > 8000000u) __builtin_trap();  // seconds: a bug, stop loudly
  }
}

#if TOPK
constexpr uint32_t EMPTY = ~0u;  // two BF16 NaNs that no producer writes
// Waves a row: all of a workgroup with one row, else two; EL experts a lane, whole lanes past 896 idle.
constexpr int PW = MR > RG || (CW < 4 && CW > 1) ? 2 : CW >= 4 ? 4 : 1, EL = 16 / PW;
constexpr uint32_t PICK = 10240;  // LDS of a row: three words, 64 candidates and 64 spare slots, the picks, every score for the slow path
static_assert((MR + RG - 1) / RG * PW <= CW, "a wave for each part of each row");

// A larger key is a larger score, -0 as +0: AITER's float_order_key.
D_ uint32_t okey(float x) { uint32_t u = __builtin_bit_cast(uint32_t, x + 0.f); return u >> 31 ? ~u : u | 0x80000000u; }
constexpr uint32_t NONE = 0x007fffffu;  // of -inf
// Equal scores: the lower rank first (AITER's legacy_topk_tie_rank at 64 lanes).
D_ uint32_t tie(uint32_t id) {
  uint32_t v = id >> 2, l = v & 63, low2 = (l & 3) ^ (l & 4 ? 3 : 0), bit2 = (((l >> 2) ^ (l >> 3)) & 1) << 2;
  return (((~l & 0x38) | bit2 | low2) << 5) | ((v >> 6) << 2) | (id & 3);
}
D_ uint64_t lanes(bool x) { return __builtin_amdgcn_ballot_w64(x); }
D_ uint32_t count(uint64_t m) { uint32_t n; asm("s_bcnt1_i32_b64 %0, %1" : "=s"(n) : "s"(m) : "scc"); return n; }  // 32 bits: a popcountll is compared by the VALU
D_ float of_lane(float x, int l) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), l)); }
D_ uint32_t claim(uint32_t c, uint32_t n, uint32_t lane) {  // the LDS word c before n was added, for the wave
  uint32_t o = 0; if (lane == 0) asm volatile("ds_add_rtn_u32 %0, %1, %2\n\ts_waitcnt lgkmcnt(0)" : "=v"(o) : "v"(c), "v"(n) : "memory"); return rfl(o);
}
typedef __attribute__((address_space(3))) v4u l4; typedef __attribute__((address_space(3))) v2u l2; typedef __attribute__((address_space(3))) uint32_t l1;
D_ void ldsbar() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); }

// What a pick needs besides its logits, loaded while the weights stream.
struct Ahead { v4f bias[EL / 4]; int valid; };
D_ uint32_t first_expert(uint32_t part, uint32_t lane) { return part * (64 * EL) + EL * lane; }
D_ Ahead ahead(const Ext& x, uint32_t part, uint32_t lane) {
  Ahead a; uint32_t e = first_expert(part, lane); e = e < NR ? e : 0;
  sfor<0, EL / 4>([&](auto q) { a.bias[q] = *(const v4f*)(x.bias + e + 4 * q); }); a.valid = x.valid ? *x.valid : 0x7fffffff; return a;
}

// Part `part` < PW of the top 16 of row t; mem: PICK bytes of LDS the row's waves share. No other wave of the workgroup may be alive but those of a second row.
D_ void top16(const Ext& x, const Ahead& a, uint32_t t, uint32_t part, uint32_t lane, uint32_t mem, uint64_t* seen) {
  const uint32_t e0 = first_expert(part, lane), CAND = mem + 64, OUT = CAND + 2048, ALL = OUT + 640; const bool in = e0 < NR;
  float* wts = x.wts + t * TOP; int* ids = x.ids + t * TOP; auto r = buf(x.mail); const uint32_t at = t * (NR * 2) + (in ? e0 : 0) * 2;
  auto id = [&](int q) { return e0 + q; };
  if (part == 0 && lane == 0) *(l1*)mem = 0;
  uint32_t g[EL / 2];
  for (uint32_t n = 0;; n++) {  // the row's logits as they come
    bool wait = false; asm volatile("" ::: "memory");  // else the loads, not volatile, leave the loop
    if constexpr (EL == 4) { v2u v = __builtin_amdgcn_raw_buffer_load_b64(r, at, 0, DEVICE); g[0] = v.x; g[1] = v.y; }
    else sfor<0, EL / 8>([&](auto q) { v4u v = __builtin_amdgcn_raw_buffer_load_b128(r, at + 16 * q, 0, DEVICE); sfor<0, 4>([&](auto e) { constexpr int i = decltype(e)::value; g[4 * q + i] = v[i]; }); });
    sfor<0, EL / 2>([&](auto q) { wait |= g[q] == EMPTY; });
    if (!lanes(wait && in)) break;  // an idle lane reads words another wave may have emptied again
    if (n > 8000000u) __builtin_trap();
  }
  if (in) {
    if constexpr (EL == 4) __builtin_amdgcn_raw_buffer_store_b64((v2u)(EMPTY), r, at, 0, THROUGH);
    else sfor<0, EL / 8>([&](auto q) { __builtin_amdgcn_raw_buffer_store_b128((v4u)(EMPTY), r, at + 16 * q, 0, THROUGH); });
  }
#if STAMP
  *seen = rt();
#endif
  if ((int)t >= a.valid) { if (part == 0 && lane < TOP) { wts[lane] = 0.f; ids[lane] = -1; } return; }
  float sig[EL], top = -__builtin_inff(); uint32_t key[EL];
  sfor<0, EL>([&](auto q) {
    constexpr int i = decltype(q)::value; uint32_t w = g[i / 2]; float v = __builtin_bit_cast(float, i % 2 ? w & 0xffff0000u : w << 16);
    sig[i] = __builtin_amdgcn_rcpf(1.0f + exp2f(-1.44269504088896340736 * v));  // AITER's expression, its fp64 product included
    float s = __builtin_fmaxf(in ? sig[i] + a.bias[i / 4][i % 4] : -__builtin_inff(), -__builtin_inff());  // a NaN is never picked
    key[i] = okey(s); top = __builtin_fmaxf(top, s);
  });
  // Below the 16th largest score lies the smallest of the waves' bounds, when wave w's is its lanes' SHARE[w]-th largest maximum and the shares add up to 16:
  // 5, 5, 4 and 2 of 256, 256, 256 and 128 experts. That keeps some 25 candidates. By the upper 20 bits.
  const uint32_t share = PW == 4 ? (part < 2 ? 5 : part == 2 ? 4 : 2) : PW == 2 ? (part ? 7 : 9) : TOP;
  uint32_t k = okey(top), p = 0;
  sfor<0, 20>([&](auto i) { uint32_t q = p | 0x80000000u >> i; p = count(lanes(k >= q)) >= share ? q : p; });
  if (lane == 0) *(l1*)(mem + 4 + 4 * part) = p;
  ldsbar();
  sfor<0, PW>([&](auto j) { uint32_t o = rfl(*(l1*)(mem + 4 + 4 * j)); p = o < p ? o : p; });
  uint64_t m[EL]; uint32_t mine = 0;
  sfor<0, EL>([&](auto q) { m[q] = lanes(key[q] >= p); mine += count(m[q]); });
  uint32_t slot = claim(mem, mine, lane);
  sfor<0, EL>([&](auto q) {
    uint32_t to = slot + __builtin_amdgcn_mbcnt_hi((uint32_t)(m[q] >> 32), __builtin_amdgcn_mbcnt_lo((uint32_t)m[q], 0));
    v4u c; c.x = ~tie(id(q)); c.y = key[q]; c.z = id(q); c.w = __builtin_bit_cast(uint32_t, sig[q]);
    *(l4*)(CAND + (key[q] >= p && to < 64 ? to : 64 + lane) * 16) = c; slot += count(m[q]);
  });
  ldsbar();
  const uint32_t n = rfl(*(l1*)mem); const bool slow = p <= NONE || n > 64; float w = 0.f; uint32_t out = 0;
  if (slow) {  // fewer than 16 lanes of any wave hold a score, or more than 64 reach the bound: every score to the first wave
    sfor<0, EL>([&](auto q) { if (in) { v2u c; c.x = key[q]; c.y = __builtin_bit_cast(uint32_t, sig[q]); *(l2*)(ALL + id(q) * 8) = c; } });
    ldsbar();
  }
  if (part) return;
  if (!slow) {
    v4u c = *(l4*)(CAND + lane * 16); bool live = lane < n; uint64_t mykey = live ? (uint64_t)c.y << 32 | c.x : 0; uint32_t rank = 0;
    for (uint32_t j = 0; j < n; j += 8) {  // eight at a time: a compare waits for the readlanes just before it. Lanes past n hold 0.
      uint64_t o[8]; sfor<0, 8>([&](auto i) { v2u t; t.x = __builtin_amdgcn_readlane((int)mykey, j + i); t.y = __builtin_amdgcn_readlane((int)(mykey >> 32), j + i); o[i] = __builtin_bit_cast(uint64_t, t); });
      sched(); sfor<0, 8>([&](auto i) { rank += o[i] > mykey; }); sched();
    }
    __builtin_amdgcn_wave_barrier();
    v2u e; e.x = c.z; e.y = c.w; *(l2*)(OUT + (live && rank < TOP ? rank : TOP + lane) * 8) = e;
    __builtin_amdgcn_wave_barrier();
    v2u f = *(l2*)(OUT + lane * 8); uint32_t bits = f.y; out = f.x;  // a bit_cast of f.y itself reads f.x: clang takes the vector's address
    w = lane < TOP ? __builtin_bit_cast(float, bits) : 0.f;
  } else {  // one pick after the other over 14 experts a lane
    uint32_t low = 0, ks[14]; float ss[14];
    sfor<0, 14>([&](auto q) { v2u c = *(l2*)(ALL + (lane + 64 * q) * 8); uint32_t b = c.y; ks[q] = c.x; ss[q] = __builtin_bit_cast(float, b); });
    for (int i = 0; i < TOP; i++) {
      uint32_t bo = NONE, bt = ~0u, bi = ~0u; float bs = 0.f;
      sfor<0, 14>([&](auto q) { uint32_t o = ks[q], z = tie(lane + 64 * q); bool up = o > bo || (o == bo && o > NONE && z < bt); bo = up ? o : bo; bt = up ? z : bt; bi = up ? lane + 64 * q : bi; bs = up ? ss[q] : bs; });
      uint64_t m = lanes(bi != ~0u); uint32_t pick; float ws = 0.f;
      if (m) {
        for (int h = 31; h >= 0; h--) { uint64_t u = m & lanes(bo >> h & 1); m = u ? u : m; }
        for (int h = 10; h >= 0; h--) { uint64_t u = m & lanes(!(bt >> h & 1)); m = u ? u : m; }
        int l = __builtin_ctzll(m); pick = __builtin_amdgcn_readlane((int)bi, l); ws = of_lane(bs, l);
        sfor<0, 14>([&](auto q) { ks[q] = lane + 64 * q == pick ? NONE : ks[q]; });
      } else { uint32_t u = ~low, v = u & (~0u << i); pick = __builtin_ctz(v ? v : u); }
      low |= pick < 32 ? 1u << pick : 0; out = lane == i ? pick : out; w = lane == i ? ws : w;
    }
  }
  float total = 0.f; sfor<0, TOP>([&](auto i) { total += of_lane(w, i); });  // in rank order
  w = total > 0.f ? w * (x.scale / total) : 0.f;
  if (lane < TOP) { wts[lane] = w; ids[lane] = (int)out; }
}
#endif
