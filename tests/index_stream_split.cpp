// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// Host test of split.h: every step of every request is served exactly once, no run is longer than the chosen T, and T is the shortest that fits.
#define SPLIT_HOST
#include "split.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main() {
  srand(7); long cases = 0; double worst = 0, sum = 0;
  for (int it = 0; it < 6000; ++it) {
    const int B = it < 200 ? 9 : 1 + rand() % 64; std::vector<uint32_t> len(B);
    const int kind = rand() % 4;
    for (auto& l : len) l = kind == 0 ? 157000 : kind == 1 ? rand() % 300000 : kind == 2 ? 131072 + rand() % 60000 : (rand() % 5 ? rand() % 3000 : rand() % 1000000);
    if (it % 17 == 0) len[rand() % B] = 0;
    uint32_t total = 0; std::vector<uint32_t> st(B); for (int b = 0; b < B; ++b) total += st[b] = steps_for(len[b]);
    if (!total) continue;
    const uint32_t lo = shortest_run(total), inc = run_increment(total, B); std::vector<std::vector<char>> hit(B); for (int b = 0; b < B; ++b) hit[b].assign(st[b], 0);
    uint32_t longest = 0, T0 = 0;
    for (int g = 0; g < (int)GROUPS; ++g) {
      Candidate win{}; uint32_t T = 0; bool found = false;
      for (uint32_t lane = 0; lane < CANDIDATES && !found; ++lane) {
        const uint32_t t = lo + lane * inc; Candidate c{1.0f / (float)t, 0, -1, 0};
        for (int b = 0; b < B; ++b) consider(c, (float)st[b], b, g);
        if (c.used <= (int)GROUPS) { win = c; T = t; found = true; }
      }
      if (!found) { printf("no candidate fits: B %d total %u\n", B, total); return 1; }
      if (g == 0) T0 = T; else if (T != T0) { printf("workgroups disagree\n"); return 1; }
      if (win.request < 0) continue;
      const uint32_t S = st[win.request], runs = (S + T - 1) / T;
      if (runs != (uint32_t)runs_of((float)S, 1.0f / (float)T)) { printf("runs_of(%u, %u)\n", S, T); return 1; }
      if ((uint64_t)runs * S >= 1u << 24) { printf("24-bit product: %u runs of %u steps\n", runs, S); return 1; }
      const uint32_t a = run_start(S, runs, g - win.first), e = run_start(S, runs, g - win.first + 1);
      if (e <= a || e > S || e - a > T) { printf("bad run %u..%u of %u, T %u\n", a, e, S, T); return 1; }
      longest = std::max(longest, e - a); for (uint32_t s = a; s < e; ++s) if (hit[win.request][s]++) { printf("step served twice\n"); return 1; }
    }
    for (int b = 0; b < B; ++b) for (char h : hit[b]) if (h != 1) { printf("step not served\n"); return 1; }
    if (inc == 1 && T0 > lo) { uint32_t u = 0; for (int b = 0; b < B; ++b) u += (st[b] + T0 - 2) / (T0 - 1); if (u <= GROUPS) { printf("T %u is not the shortest\n", T0); return 1; } }
    const double over = longest / ((double)total / GROUPS); if (total > 2560) { worst = std::max(worst, over); sum += over; ++cases; }
  }
  printf("split: ok; longest run over the mean at 10 or more steps a workgroup: %.3f mean, %.3f worst of %ld\n", sum / cases, worst, cases);
}
