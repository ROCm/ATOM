// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// Host test of prefill_threshold.h: a model of what index_topk4_threshold and index_topk4_scan make of a row. A row has ordinary keys, whose sums are random, and a run or a loop of keys that are equal
// again and again. Its list has to hold the K best and be no longer than its half of what two rows share.
#define THRESHOLD_HOST
#include "prefill_threshold.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
constexpr uint32_t K = 2048, EXPECT = 48, SAMPLES = 16384, KEEP = 4, MERGED = 6, HALF = 12288 / 2;  // as in prefill_topk_fp4.hip
static uint32_t bits(float v) { uint32_t b; memcpy(&b, &v, 4); return b; }
static float value(uint32_t b) { float v; memcpy(&v, &b, 4); return v; }
static void best(std::vector<float>& v, uint32_t n) { n = std::min<uint32_t>(n, v.size()); std::partial_sort(v.begin(), v.begin() + n, v.end(), std::greater<float>()); v.resize(n); }
struct Listed { uint32_t keys, reach; bool crowd, sound; };  // keys of the list; keys that reach the sample's value; whether a share is taken; no key above the threshold is missing, none below it is there
static Listed list_of(const std::vector<float>& sum, uint32_t part) {  // part: groups of the sample a task takes
  const uint32_t keys = sum.size(), stretch = std::max(K / EXPECT, keys / SAMPLES + 1), samples = keys / stretch, groups = (samples + 63) / 64; std::vector<float> lane[32], all;
  for (uint32_t from = 0; from < groups; from += part) {
    std::vector<float> task[32];
    for (uint32_t g = from; g < std::min(from + part, groups); ++g) for (uint32_t at = 0; at < 64; ++at) if (const uint32_t s = sample_at(g, at); s < samples) task[at & 31].push_back(sum[sampled_key(s, stretch)]);
    for (int l = 0; l < 32; ++l) { best(task[l], KEEP); lane[l].insert(lane[l].end(), task[l].begin(), task[l].end()); }
  }
  for (auto& l : lane) { best(l, MERGED); all.insert(all.end(), l.begin(), l.end()); }
  const float mean = (float)K * samples / keys; const uint32_t want = std::min((uint32_t)(mean + 5 * sqrtf(mean)) + 3, samples);
  std::sort(all.begin(), all.end(), std::greater<float>()); const float threshold = all[want - 1] + 0.0f; Bar bar = plain_bar(bits(threshold));
  if (std::count_if(all.begin(), all.end(), [&](float v) { return v >= threshold; }) >= want + CROWD) {
    uint32_t above = 0, reach = 0; for (uint32_t s = 0; s < samples; ++s) { const float v = sum[sampled_key(s, stretch)]; above += v > threshold; reach += v >= threshold; }
    bar = crowd_bar(bits(threshold), want, above, reach);
  }
  const float at = value(threshold_of(bar)); Listed r = {0, 0, bar.limit != NO_CROWD, at == threshold || at == nextafterf(threshold, INFINITY)};
  for (uint32_t k = 0; k < keys; ++k) { const bool in = sum[k] >= value(bar_for(bar.low, bar.limit, number_of(k / 32, k % 32))); r.keys += in; r.reach += sum[k] >= threshold; r.sound = r.sound && (in ? sum[k] >= at : sum[k] <= at); }
  return r;
}
static bool pieces() {  // of the header, one by one
  for (float t : {-3.5f, -1e-42f, 0.0f, 1e-42f, 2.25f, 700.0f}) {
    const Bar b = crowd_bar(bits(t), 86, 40, 40 + 460); const float next = nextafterf(t, INFINITY); uint64_t passed = 0;  // a tenth of them
    if (threshold_of(b) != bits(t)) { printf("threshold_of(crowd_bar(%g))\n", t); return false; }
    for (uint32_t n = 0; n < 1u << 20; ++n) { const float x = value(bar_for(b.low, b.limit, n << 12)); if (x != t && x != next) { printf("a key is held against %g, not %g or the next float\n", x, t); return false; } passed += x == t; }
    if (std::abs(passed / 1048576.0 - 0.1) > 1e-5) { printf("a share of %f for 46 of 460\n", passed / 1048576.0); return false; }
    const Bar none = crowd_bar(bits(t), 86, 90, 500), all = crowd_bar(bits(t), 86, 40, 86); if (value(none.low) != next || none.limit != NO_CROWD || value(all.low) != t || all.limit != NO_CROWD) { printf("a crowd of which none or all are wanted at %g\n", t); return false; }
    if (value(bar_for(bits(t), NO_CROWD, number_of(7, 31))) != t) { printf("without a crowd a key is held against another value\n"); return false; }
  }
  for (uint32_t g = 0; g < 256; ++g) { uint64_t seen = 0; for (uint32_t at = 0; at < 64; ++at) { const uint32_t s = sample_at(g, at); if (s / 64 != g) { printf("sample_at leaves its group\n"); return false; } seen |= 1ull << s % 64; } if (~seen) { printf("sample_at names a sample twice\n"); return false; } }
  for (uint32_t stretch : {10u, 42u, 63u}) for (uint32_t i = 0; i < 16384; ++i) if (sampled_key(i, stretch) / stretch != i) { printf("sampled_key leaves its stretch\n"); return false; }
  return true;
}
int main() {
  if (!pieces()) return 1;
  std::mt19937 g(5); std::normal_distribution<float> z; auto below = [&](uint32_t n) { return (uint32_t)(g() % n); }; uint32_t least = ~0u, most = 0; int rows = 0, crowds = 0, saved = 0;
  struct Case { uint32_t period, many; };  // equal keys: every `period`-th of `many`
  for (uint32_t ordinary : {3000u, 30000u, 100000u}) for (const Case c : {Case{1, 0}, {1, 2000}, {1, 6400}, {1, 20000}, {1, 100000}, {2, 20000}, {7, 20000}, {7, 100000}, {16, 20000}, {64, 20000}, {64, 100000}, {192, 100000}, {500, 100000}, {1344, 100000}})
    for (int t = 0; t < 24; ++t) {
      const float middle = t % 3 * 4.0f - 5, scale = t % 5 ? 1 : 0; std::vector<float> sum(ordinary), loop(c.period);  // sums of either sign; every fifth row has the same one everywhere
      for (float& v : sum) v = middle + scale * z(g);
      for (float& v : loop) v = below(3) ? middle + scale * z(g) : middle + scale * (1 + (float)below(1000) / 500);  // a third of the loop's keys are good
      if (c.many) { std::vector<float> run(c.many); for (uint32_t i = 0; i < c.many; ++i) run[i] = loop[i % c.period]; sum.insert(sum.begin() + below(ordinary), run.begin(), run.end()); }
      if (sum.size() <= 3584) continue;  // a row of so few lists them all
      const Listed r = list_of(sum, t % 2 ? 6 : 16); ++rows; crowds += r.crowd; saved += r.reach > HALF; least = std::min(least, r.keys); most = std::max(most, r.keys);
      if (!r.sound || r.keys < K || r.keys > HALF) { printf("%u ordinary keys and %u in a loop of %u: a list of %u, %u reach the threshold%s\n", ordinary, c.many, c.period, r.keys, r.reach, r.sound ? "" : ", and not the right ones"); return 1; }
    }
  if (saved < 100) { printf("only %d rows have more keys at their threshold than a list holds\n", saved); return 1; }
  printf("threshold: ok; %d rows, %d with a crowd, %d of them too large for a list; lists of %u to %u keys\n", rows, crowds, saved, least, most);
}
