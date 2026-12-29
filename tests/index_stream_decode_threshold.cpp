// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// Host test of decode_threshold.h: what the runs of index_decode4_scan list of rows in which many keys have one sum, or nearly one. The last launch chooses among a row's lists if they hold its 2,048 best
// keys, HELD at most and DIRECT a run; else one workgroup scores all keys of the row again. The rule before, one threshold for all lanes and in 16 bits, is counted beside it.
// Before that the header's pieces: whether a loop of any period is sampled as chance would, and how much better a key may be that a row leaves out, also where its sample misleads it.
#define THRESHOLD_HOST
#include "decode_threshold.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#ifndef DIRECT
#define DIRECT 3072
#endif
static const int K = 2048, HELD = 14336, SLOTS = 2048;
struct Row { std::vector<float> sample, scan; float largest = 0; };  // its keys' sums, as the sample adds them and twice as the scan does
struct Lists { bool fit; int listed; double lost; };                 // lost: by how much the best key left out is better than the K-th best of the lists, in the row's largest sum

template <class Listed> static Lists list(const Row& row, int runs, Listed&& listed) {
  std::vector<int> count(runs); std::vector<float> in; float out = -INFINITY; int total = 0, longest = 0;
  for (int j = 0; j < (int)row.scan.size(); ++j) {
    const int group = j / 64, run = group % runs;
    if (listed(j, run + runs * (group / runs % 8))) { ++count[run]; in.push_back(row.scan[j]); } else out = std::max(out, row.scan[j]);
  }
  for (int c : count) { total += (c + 1) & ~1; longest = std::max(longest, c); }
  Lists l = {(int)in.size() >= K && total <= HELD && longest <= DIRECT, (int)in.size(), 0};
  if (l.fit) { std::nth_element(in.begin(), in.begin() + K - 1, in.end(), std::greater<float>()); l.lost = ((double)out - in[K - 1]) / 2 / row.largest; }
  return l;
}
// The thresholds as the scan finds them: every sampled sum goes to its slot, and lane l reads four slots at a time and keeps two values.
static Threshold thresholds(const Row& row, bool sixteen_bits) {
  const Sample s = sample_of(row.sample.size()); std::vector<float> slot(SLOTS, -INFINITY), best(128, -INFINITY); int above = 0, same = 0; float largest = 0;
  for (int i = 0; i < s.m; ++i) {
    float v = row.sample[sampled_key(i, s.rate)]; uint32_t b; memcpy(&b, &v, 4); if (sixteen_bits) b &= 0xffff0000u; memcpy(&v, &b, 4);
    float& kept = slot[sample_slot(i % SLOTS)]; kept = std::max(kept, v);
  }
  for (int i = 0; i < SLOTS; ++i) { float& v = best[i % 256 / 4 * 2 + i % 2]; v = std::max(v, slot[i]); }
  std::vector<float> order = best; std::nth_element(order.begin(), order.begin() + s.want - 1, order.end(), std::greater<float>()); const float x = order[s.want - 1];
  if (sixteen_bits || std::count(best.begin(), best.end(), x) <= 3) return plain(2 * x);
  for (float v : slot) { above += v > x; same += v == x; if (v > -INFINITY) largest = std::max(largest, std::fabs(v)); }
  return crowded(2 * x, above, same, 2 * largest, s.rate);
}

struct Pattern { const char* name; int period; double spread; bool alone, crowds; int ordinary, repeated; };  // spread: of the sums of keys that nearly agree; crowds: one threshold does not do; the last two: 0 for some
static const Pattern patterns[] = {
  {"no key twice", 0, 0, false, false}, {"one key", 1, 0, false, true}, {"a loop of 2", 2, 0, false, true}, {"a loop of 7", 7, 0, false, true}, {"a loop of 64", 64, 0, false, false},
  {"a loop of 500", 500, 0, false, false}, {"nearly one key", 1, 3e-4, false, true}, {"one key and nothing else", 1, 0, true, true}, {"no sum but 0", 1, 0, true, true},
  {"100,000 keys, a loop of 143", 143, 0, false, false, 30000, 100000}, {"280,000 keys, a loop of 91", 91, 0, false, false, 20000, 280000}, {"255,000 keys, a loop of 500", 500, 0, false, false, 45000, 255000}};

// Whether the samples of a request reach at least 0.8 of as many keys of a loop as keys drawn at random would, whatever its period.
static bool any_period_is_sampled() {
  for (int keys : {46000, 130000, 300000, 600000}) {
    const Sample s = sample_of(keys); std::vector<uint32_t> at(s.m); for (int i = 0; i < s.m; ++i) { at[i] = sampled_key(i, s.rate); if ((int)at[i] / s.rate != i) { printf("sample %d leaves its stretch of %d keys\n", i, s.rate); return false; } }
    for (int period = 2; period <= 6000; ++period) {
      std::vector<char> hit(period); int seen = 0; for (uint32_t j : at) { seen += !hit[j % period]; hit[j % period] = 1; }
      const double chance = period * -std::expm1(s.m * std::log1p(-1.0 / period)); if (seen < 0.8 * chance) { printf("%d keys, a loop of %d: %d of its keys are sampled, by chance it were %.0f\n", keys, period, seen, chance); return false; }
    }
  }
  return true;
}
// Whether what a row lists and what it leaves out are never further apart than 2 SLACK of its largest sum: by the two thresholds, and in lists.
static bool no_better_key_is_lost(std::mt19937& rng) {
  for (int i = 0; i < 100000; ++i) {
    const float largest = std::ldexp(1 + rng() / 4294967296.0f, (int)(rng() % 60) - 40), sum = largest * (rng() / 2147483648.0f - 1); const Threshold t = crowded(sum, rng() % 60, 1 + rng() % 2000, largest, 128 + rng() % 129);
    if (!(t.open < sum && sum < t.shut && (double)t.shut - t.open <= 2.2e-6 * largest)) { printf("a crowd at %g of %g: thresholds %.9g and %.9g\n", sum, largest, t.open, t.shut); return false; }
  }
  // One key stands wherever a sample is taken and at few places besides; all others are a little worse. So fewer than K of it are listed, and the lists must not be filled up with the others.
  const int keys = 40000; Row row; row.largest = 1; row.sample.assign(keys, .7f * (1 - 3e-4f)); const Sample s = sample_of(keys);
  for (int j = 0; j < keys; j += 40) row.sample[j] = .7f; for (int i = 0; i < s.m; ++i) row.sample[sampled_key(i, s.rate)] = i ? .7f : 1; for (float v : row.sample) row.scan.push_back(2 * v);
  const Threshold t = thresholds(row, false); const Lists l = list(row, 26, [&](int j, int wave) { return row.scan[j] >= (lane_number(j % 32, wave) < t.share ? t.open : t.shut); });
  if (l.fit) printf("a sample that misleads: %d listed, one left out better by %.2g\n", l.listed, l.lost); return !l.fit;
}

int main() {
  std::mt19937 rng(11); if (!any_period_is_sampled() || !no_better_key_is_lost(rng)) return 1;
  std::normal_distribution<double> normal; std::vector<double> pool(1 << 20); for (double& v : pool) v = normal(rng);
  auto one_of = [&](std::vector<int> v) { return v[rng() % v.size()]; }; auto error = [&]() { return rng() / 2147483648.0 - 1; }; int bad = 0; double most_lost = 0;
  for (const Pattern& p : patterns) {
    int rows = 0, now = 0, before = 0, least = 1 << 30, most = 0;
    for (; rows < 80; ++rows) {
      const int ordinary = p.alone ? 0 : p.ordinary ? p.ordinary : one_of({16000, 60000, 100000, 100000, 300000}), repeated = !p.period ? 0 : (p.repeated ? p.repeated : one_of({6400, 20000, 100000}) * (p.period > 7 ? 4 : 1)) + rng() % 64, keys = ordinary + repeated, runs = one_of({6, 13, 26, 26, 64, 256});
      // Sums around a middle of either sign, as a row's head weights may be mostly negative. The repeated keys begin at the front, in the middle or behind, and one of them is among the 5,000 best.
      const int from = one_of({0, ordinary / 2, ordinary}), shift = rng() % pool.size(); const double middle = 2 * normal(rng); std::vector<double> sum(keys), off(keys), its, its_off;
      for (int j = 0; j < keys; ++j) { sum[j] = middle + pool[(j + shift) % pool.size()]; off[j] = error(); }
      if (!p.alone) { std::vector<double> s = sum; const int rank = rng() % 5000; std::nth_element(s.begin(), s.begin() + rank, s.end(), std::greater<double>()); its.push_back(s[rank]); } else its.push_back(p.name[0] == 'n' ? 0 : middle);
      for (int i = 0; i < std::max(p.period, 1); ++i) { its.push_back(middle + normal(rng)); its_off.push_back(p.alone ? .25 * error() : error()); }
      for (int i = 0; i < repeated; ++i) { sum[from + i] = its[i % p.period] * (1 + p.spread * pool[(i + 7 * shift) % pool.size()]); off[from + i] = its_off[i % p.period]; }
      Row row; for (double s : sum) row.largest = std::max(row.largest, (float)std::fabs(s));
      // The scan's sum of a key is up to 4e-7 of the largest off the sample's, equal keys' all by the same.
      for (int j = 0; j < keys; ++j) { row.sample.push_back((float)sum[j]); row.scan.push_back((float)(2 * (sum[j] + 4e-7 * off[j] * row.largest))); }
      if (row.largest == 0) row.largest = 1;
      const Threshold one = thresholds(row, true), t = thresholds(row, false);
      const Lists old = list(row, runs, [&](int j, int) { return row.scan[j] >= one.open; }), l = list(row, runs, [&](int j, int wave) { return row.scan[j] >= (lane_number(j % 32, wave) < t.share ? t.open : t.shut); });
      before += !old.fit; now += !l.fit; least = std::min(least, l.listed); most = std::max(most, l.listed); most_lost = std::max(most_lost, l.lost);
      if ((!l.fit || l.lost > 2e-6) && ++bad < 9) printf("%s: %d keys, %d of them repeat from %d on, %d runs, thresholds %.9g and %.9g for %.3g of the lanes: %d listed, one left out better by %.2g\n", p.name, keys, repeated, from, runs, t.open, t.shut, t.share / 4294967296.0, l.listed, l.lost);
    }
    printf("%-25s %d rows list %5d to %5d keys: the lists of %d do not fit, by one threshold in 16 bits those of %d\n", p.name, rows, least, most, now, before);
    if (p.crowds && before < rows / 10) { printf("%s: no longer a hard case\n", p.name); ++bad; }
  }
  printf("threshold: %s, a key left out is better than one taken by %.2g of the largest sum at most\n", bad ? "FAILED" : "ok", most_lost); return bad > 0;
}
