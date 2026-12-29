// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// Which keys index_topk4_scan lists for a row: those that reach a threshold found in a sample of the request's keys. Also compiled on the host, by tests/index_stream_prefill_threshold.cpp.
// A text that repeats itself has thousands of equal keys, whose sums are equal to the last bit. A threshold takes all of them or none: where they lie at a row's cut that is more than a list holds
// or fewer than K. Such a crowd gets a share: every key has a number, and only those whose number lies below the share pass at the threshold, the others above it. Any of the crowd will do, so the
// K best stay exact, and the list is as long as any other.
#pragma once
#include <stdint.h>
#ifdef THRESHOLD_HOST
#define THRESHOLD_ static inline
#else
#define THRESHOLD_ __device__ __forceinline__
#endif
#ifndef CROWD
#define CROWD 8  // values the sample has at a row's threshold beyond those wanted, from which on its keys there are a crowd: some 300 more in the list are no harm
#endif
THRESHOLD_ uint32_t mixed(uint32_t x) { x *= 0x9E3779B1u; x ^= x >> 15; x *= 0x2C1B3C6Du; return x ^ x >> 12; }  // a hash: no period of the text shows in it
// Sample i of a request: of every `stretch` keys one, at a place of its own.
THRESHOLD_ uint32_t sampled_key(uint32_t i, uint32_t stretch) { return i * stretch + ((mixed(i) >> 16) * stretch >> 16); }
// The sample that lies at place `at` of group `nth` of 64. A lane of the threshold keeps the few best of every 32nd place: with the samples in order a text that repeats itself after 32 stretches,
// or a simple part of them, would have all of its best in the same few lanes. So each group has them in an order of its own.
THRESHOLD_ uint32_t sample_at(uint32_t nth, uint32_t at) { return nth * 64 + (at ^ nth * 0x9E3779B1u >> 27); }
// A key's number: 2^27 for each lane of its tile of 32 and a hash of the tile, so that any run or loop of equal keys spreads over all numbers. Even.
THRESHOLD_ uint32_t number_of(uint32_t tile, uint32_t lane) { return (lane << 27) + (mixed(tile) & ~1u); }
// What a row's keys are held against, as bits: the threshold itself or, for a crowd's keys that are not to pass, the next float up. As integers one of the two is the other plus one, the threshold
// if it is negative. So `low` is the smaller, and a key whose number reaches `limit` is held against the larger. Without a crowd no number does.
struct Bar { uint32_t low, limit; };
constexpr uint32_t NO_CROWD = ~0u;
THRESHOLD_ Bar plain_bar(uint32_t threshold) { return {threshold, NO_CROWD}; }
// For a crowd: of the sample's keys `above` lie above the threshold and `reach` at it or above, where `want` are wanted.
THRESHOLD_ Bar crowd_bar(uint32_t threshold, uint32_t want, uint32_t above, uint32_t reach) {
  if (reach <= want || reach == above) return plain_bar(threshold);
  const uint32_t negative = threshold >> 31; if (above >= want) return plain_bar(threshold + 1 - 2 * negative);  // none of it is needed: the next float up
  const uint32_t share = (uint32_t)((float)(want - above) / (float)(reach - above) * 0x1p32f); return {threshold - negative, negative ? 0u - share : share};  // in 2^-32
}
THRESHOLD_ uint32_t bar_for(uint32_t low, uint32_t limit, uint32_t number) { return low + (number >= limit); }
THRESHOLD_ uint32_t threshold_of(Bar x) { return x.low + (x.limit != NO_CROWD ? x.low >> 31 : 0u); }
