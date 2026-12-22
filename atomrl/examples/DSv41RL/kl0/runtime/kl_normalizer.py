# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Normalize independently over the entire vocabulary, using the native FP32 vectorized reduction.
Every physical batch is 128 rows. Padding never participates in a real row's reduction.
"""

import torch


def normalizer(logits):
    if logits.ndim != 2 or logits.dtype != torch.float32 or logits.size(1) != 129280:
        raise ValueError("Expected full-vocab FP32 logits")
    if not len(logits):
        return logits.new_empty(0)
    results = []
    for a in logits.split(128):
        n = len(a)
        if n != 128:
            b = a.new_zeros((128, 129280))
            b[:n].copy_(a)
        else:
            b = a.contiguous()
        results.append(torch.logsumexp(b, dim=-1)[:n])
    return results[0] if len(results) == 1 else torch.cat(results)
