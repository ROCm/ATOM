# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Checksums of a runner's loaded state, for diffing two runs bit for bit.

Every parameter and registered buffer of the model and of the drafter gets two
int64 sums over its raw bytes read as int32 words: a plain sum and one weighted
by position (so a permutation changes it). Two runs of the same commit and
checkpoint must agree on every parameter; a rank or tensor that does not points
at where the state went wrong. Read-only: nothing is written to the tensors.
"""

from __future__ import annotations

import hashlib
import os
import time

import torch
from torch import nn

# int32 words per reduction chunk: bounds the temporary to 128 MiB.
CHUNK = 32 * 1024 * 1024
_PATTERN_MOD = 251


def _module_tensors(prefix: str, module: nn.Module):
    for name, param in module.named_parameters():
        yield f"{prefix}{name}", "param", param.detach()
    for name, buf in module.named_buffers():
        yield f"{prefix}{name}", "buffer", buf


def runner_tensors(model: nn.Module | None, drafter=None):
    """(name, kind, tensor) for the model's and the drafter's parameters and
    buffers, each storage once. A drafter that is not itself a module
    contributes the modules it holds as attributes."""
    found = []
    if model is not None:
        found += _module_tensors("model.", model)
    if isinstance(drafter, nn.Module):
        found += _module_tensors("drafter.", drafter)
    elif drafter is not None:
        for attr, value in vars(drafter).items():
            if isinstance(value, nn.Module) and value is not model:
                found += _module_tensors(f"drafter.{attr}.", value)
    seen, unique = set(), []
    for name, kind, tensor in found:
        key = (tensor.device, tensor.data_ptr(), tensor.numel(), tensor.dtype)
        if key not in seen:
            seen.add(key)
            unique.append((name, kind, tensor))
    return unique


def tensor_checksum(tensor: torch.Tensor) -> tuple[int, int]:
    """(sum, position-weighted sum) of the tensor's bytes as int32 words."""
    flat = tensor.reshape(-1).view(torch.uint8)
    words = flat.numel() // 4
    pattern = (
        torch.arange(min(CHUNK, max(words, 1)), device=flat.device, dtype=torch.int32)
        % _PATTERN_MOD
    ) + 1
    s1 = torch.zeros((), dtype=torch.int64, device=flat.device)
    s2 = torch.zeros((), dtype=torch.int64, device=flat.device)
    as_int = flat[: words * 4].view(torch.int32)
    for start in range(0, words, CHUNK):
        chunk = as_int[start : start + CHUNK]
        s1 += chunk.sum(dtype=torch.int64)
        s2 += (chunk * pattern[: chunk.numel()]).sum(dtype=torch.int64)
    tail = flat[words * 4 :].to(torch.int64)
    if tail.numel():
        s1 += tail.sum()
        s2 += (tail * 7).sum()
    return int(s1.item()), int(s2.item())


def write_state_checksum(
    model: nn.Module | None, drafter, rank_name: str, tag: str, out_dir: str
) -> dict:
    """Write ``checksum_<tag>_<rank_name>.tsv`` under *out_dir*; return a
    summary whose ``digest`` covers every parameter (buffers may legitimately
    differ between runs). *rank_name* is the runner's (``rank_3``, or
    ``dp1_tp3`` under DP), so the engines of a DP deployment, which share
    TP rank numbers, write distinct files."""
    start = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"checksum_{tag}_{rank_name}.tsv")
    digest = hashlib.sha256()
    rows = 0
    with open(path, "w", encoding="utf-8") as f:
        f.write("name\tkind\tdtype\tshape\tbytes\tsum\tweighted_sum\n")
        for name, kind, tensor in runner_tensors(model, drafter):
            shape = "x".join(map(str, tensor.shape))
            nbytes = tensor.numel() * tensor.element_size()
            if not tensor.is_contiguous():
                f.write(f"{name}\t{kind}\t{tensor.dtype}\t{shape}\t{nbytes}\t-\t-\n")
                continue
            s1, s2 = tensor_checksum(tensor)
            f.write(f"{name}\t{kind}\t{tensor.dtype}\t{shape}\t{nbytes}\t{s1}\t{s2}\n")
            if kind == "param":
                digest.update(f"{name}:{s1}:{s2};".encode())
            rows += 1
    return {
        "rank_name": rank_name,
        "tag": tag,
        "tensors": rows,
        "param_digest": digest.hexdigest()[:16],
        "seconds": round(time.perf_counter() - start, 2),
        "path": path,
    }
