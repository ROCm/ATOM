// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// Which keys index_decode4_scan lists for a row: those that reach a threshold found in a sample of the request's keys. Also compiled on the host, by tests/index_stream_decode_threshold.cpp.
// One threshold takes all keys of a sum or none of them. Where a text repeats itself, more keys than a row's lists hold have the same sum. Such a sum gets two thresholds, one just below it and one
// just above it, and only a share of the lanes goes by the lower one. Not the sum itself: the scan adds in another order than the sample, so their sums of one key differ in the last digits.
#pragma once
#include <stdint.h>
#ifdef THRESHOLD_HOST
#define THRESHOLD_ static inline
#else
#define THRESHOLD_ __device__ __forceinline__
#endif
#ifndef RATE
#define RATE 128      // one key in RATE is sampled
#endif
#ifndef WANT
#define WANT 40       // the threshold is the WANT-th best of 128 values, the best of the sample's keys 128 k + i each: the 48th best of the sample or so
#endif
#ifndef LONG
#define LONG 262144   // keys from which one in 2 RATE is
#endif
#ifndef WANT_LONG
#define WANT_LONG 22
#endif
constexpr float SLACK = 1e-6f;  // how far the scan's sum of a key may lie from the sample's, in the row's largest: farther were 5 of 28 M pairs of real rows and keys, all below it
constexpr int KEPT = 5760;      // keys a row with a crowded threshold should list, about as many as any other
// The sample of a request whose rows all see `keys` keys: one in `rate`, `m` in all. The threshold is the `want`-th best of 128 values, the best of the sample's keys 128 k + i each: the 48th best
// of a sample of one in 128 or so, the 24th of one in 256, which is some 6,000 keys either way.
struct Sample { int rate, m, want; };
THRESHOLD_ Sample sample_of(int keys) { const bool lng = keys > LONG; const int rate = lng ? 2 * RATE : RATE; return {rate, keys > 0 ? keys / rate : 0, lng ? WANT_LONG : WANT}; }
// The key that is sample s: from every `rate` keys the one at a place that wanders from one stretch to the next, so that no period of the text can hide.
THRESHOLD_ uint32_t sampled_key(uint32_t s, int rate) { return s * rate + ((s * 0x9E3779B1u >> 24) * rate >> 8); }
// Where it goes: number k = s % 128 ^ (a mask of its block of 128) of the 128 values the scan compares. Samples close together stay apart and those of a period of 16K keys do not meet.
THRESHOLD_ uint32_t sample_slot(uint32_t s) { const uint32_t b = s >> 7, k = (s ^ b * 91) & 127; return (b >> 1) * 256 + (k & 63) * 4 + (b & 1) * 2 + (k >> 6); }

struct alignas(16) Threshold { float open, shut; uint32_t share; };  // a lane whose number is below `share` lists what reaches `open`, the others what reaches `shut`
THRESHOLD_ Threshold plain(float sum) { return {sum, sum, 0}; }
// For a sum that `same` keys of the sample have, `above` ones a larger one, and `largest` is the largest of all without its sign. Exact but for this: a key that a lane leaves out may be better than
// one of the K, by 2 SLACK at most. Below the sum no key is lost, so there is room for rows whose sum is small beside its terms; 1.2e-38 is for those that have no sum but 0.
THRESHOLD_ Threshold crowded(float sum, int above, int same, float largest, int rate) {
  const float band = largest * SLACK + 1.2e-38f, part = (float)(KEPT / rate - above) / (float)same;
  return {sum - ((sum < 0 ? -sum : sum) * 0x1p-11f + band), sum + band, part >= 1 ? ~0u : part > 0 ? (uint32_t)(part * 0x1p32f) : 0u};
}
// The number of a lane, from the place of its keys in a group of 64 and from its wave's first group. The numbers of one lane in all waves lie evenly spread, and so do those of all lanes of a wave:
// whatever the period of a loop, the lanes below a share see that share of its keys.
THRESHOLD_ uint32_t lane_number(uint32_t lane, uint32_t wave) { return lane * 0xC13FA9A9u + wave * 0x91E10DA5u; }
