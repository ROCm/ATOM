// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//
// Which of a request's keys the top-k launches on an FP4 index score first, to find a row's threshold. For prefill_threshold.h and decode_threshold.h, and with those also compiled on the host.
#pragma once
#include <stdint.h>
#ifdef THRESHOLD_HOST
#define THRESHOLD_ static inline
#else
#define THRESHOLD_ __device__ __forceinline__
#endif
THRESHOLD_ uint32_t mixed(uint32_t x) { x *= 0x9E3779B1u; x ^= x >> 15; x *= 0x2C1B3C6Du; return x ^ x >> 12; }  // a hash: no period of the text shows in it
// Sample i of a request: of every `stretch` keys one, at a place of its own. Not at places that follow a rule, as the multiples of the golden ratio do: some periods of a text fall in with any rule, and
// then a few keys of the loop are sampled again and again and most of them never.
THRESHOLD_ uint32_t sampled_key(uint32_t i, uint32_t stretch) { return i * stretch + ((mixed(i) >> 16) * stretch >> 16); }
