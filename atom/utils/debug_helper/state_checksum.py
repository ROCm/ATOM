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
import json
import os
import time

import torch
from torch import nn

from atom.utils.weight_layout import unshuffle_linear_weight

# int32 words per reduction chunk: bounds the temporary to 128 MiB.
CHUNK = 32 * 1024 * 1024
_PATTERN_MOD = 251
BLOCK_BYTES = 1 << 20
DUMP_BUDGET = 256 << 20
_FLOATS = (torch.float16, torch.bfloat16, torch.float32)
HEADER = "name\tkind\tdtype\tshape\tbytes\tsum\tweighted_sum\tnonfinite\tptr\n"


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


def nonfinite_count(tensor: torch.Tensor) -> int | None:
    """NaN and Inf elements of a float16/bfloat16/float32 tensor; None for
    other dtypes, whose bytes (packed fp4/fp8, ints) have no such values."""
    if tensor.dtype not in _FLOATS:
        return None
    flat = tensor.reshape(-1)
    n = torch.zeros((), dtype=torch.int64, device=flat.device)
    for start in range(0, flat.numel(), CHUNK):
        n += (~torch.isfinite(flat[start : start + CHUNK])).sum()
    return int(n.item())


def block_sums(tensor: torch.Tensor) -> torch.Tensor:
    """int64 sum of each BLOCK_BYTES block of the tensor's bytes (the last
    block short), on the tensor's device: where in it bytes changed."""
    flat = tensor.reshape(-1).view(torch.uint8)
    nbytes = flat.numel()
    full = nbytes // BLOCK_BYTES
    out = torch.empty(-(-nbytes // BLOCK_BYTES), dtype=torch.int64, device=flat.device)
    words = flat[: full * BLOCK_BYTES].view(torch.int32).view(full, BLOCK_BYTES // 4)
    step = max(1, CHUNK // (BLOCK_BYTES // 4))
    for start in range(0, full, step):
        end = min(start + step, full)
        out[start:end] = words[start:end].sum(dim=1, dtype=torch.int64)
    if full < out.numel():
        out[full] = flat[full * BLOCK_BYTES :].to(torch.int64).sum()
    return out


def _block_fp8_digests(model: nn.Module, resident: dict[str, torch.Tensor]):
    """Logical weights in checkpoint order for 128x128 FP8 linears and experts."""
    for prefix, layer in model.named_modules():
        for field in ("weight", "w13_weight", "w2_weight"):
            name = f"{prefix}.{field}" if prefix else field
            weight = resident.get(name)
            if weight is None or weight.dtype != torch.float8_e4m3fn:
                continue
            # FusedMoE keeps the format on its quantization method. Each
            # expert is shuffled independently, just like a dense linear.
            expert = field != "weight"
            owner = getattr(layer, "quant_method", None) if expert else layer
            if getattr(getattr(owner, "quant_type", None), "name", None) != "per_1x128":
                continue
            if weight.ndim != (3 if expert else 2):
                continue
            *batch, n, k = weight.shape
            scale = resident.get(name + "_scale")
            if (
                scale is None
                or not scale.is_floating_point()
                or scale.shape != (*batch, (n + 127) // 128, (k + 127) // 128)
            ):
                continue
            weight = unshuffle_linear_weight(weight)
            scales = scale.float().repeat_interleave(128, dim=-2)[..., :n, :]
            values = weight.float()
            if k % 128:
                values = torch.nn.functional.pad(values, (0, -k % 128))
            values.view(*batch, n, -1, 128).mul_(scales.unsqueeze(-1))
            values = values[..., :k]
            checksum = tensor_checksum(values)
            if expert:
                # The position weights restart each checksum chunk. Include
                # ordered block sums so swapping whole expert chunks is visible.
                checksum += tensor_checksum(block_sums(values))
            yield name + ".dequantized", f"{tuple(weight.shape)}:{checksum}"
            del values


@torch.no_grad()
def weight_digests(
    model: nn.Module, *, dequantize_blocks: bool = False
) -> dict[str, str]:
    """Checksum resident bytes and optionally logical block-FP8 values.

    A power-of-two requantization may change both codes and scales while
    preserving their product. Other layouts stay byte-only.
    """
    resident = dict(model.named_parameters())
    resident.update(
        (name, tensor) for name, tensor in model.named_buffers() if name not in resident
    )
    digests = {}
    for name, tensor in resident.items():
        plain, weighted = tensor_checksum(tensor)
        digests[name] = f"{tensor.dtype}{tuple(tensor.shape)}:{plain}:{weighted}"
    if dequantize_blocks:
        digests.update(_block_fp8_digests(model, resident))
    return digests


def changed_ranges(before: torch.Tensor, after: torch.Tensor, nbytes: int):
    """[start, end) byte offsets of the runs of blocks whose sums differ."""
    ranges = []
    for i in (before != after).nonzero().flatten().tolist():
        lo, hi = i * BLOCK_BYTES, min((i + 1) * BLOCK_BYTES, nbytes)
        if ranges and ranges[-1][1] == lo:
            ranges[-1][1] = hi
        else:
            ranges.append([lo, hi])
    return ranges


def _row(kind: str, tensor: torch.Tensor, full: bool) -> tuple:
    """(kind, dtype, shape, bytes, sum, weighted_sum, nonfinite, ptr); the
    sums are "-" for a non-contiguous tensor, nonfinite "-" unless *full*."""
    shape = "x".join(map(str, tensor.shape))
    nbytes = tensor.numel() * tensor.element_size()
    ptr = f"{tensor.data_ptr():#x}"
    if not tensor.is_contiguous():
        return (kind, str(tensor.dtype), shape, nbytes, "-", "-", "-", ptr)
    s1, s2 = tensor_checksum(tensor)
    bad = nonfinite_count(tensor) if full else None
    bad = "-" if bad is None else bad
    return (kind, str(tensor.dtype), shape, nbytes, s1, s2, bad, ptr)


def _write_rows(path: str, rows: dict) -> tuple[int, str]:
    """Write the TSV; return (summed tensors, digest over the parameters)."""
    digest = hashlib.sha256()
    summed = 0
    with open(path, "w", encoding="utf-8") as f:
        f.write(HEADER)
        for name, row in rows.items():
            f.write(name + "\t" + "\t".join(map(str, row)) + "\n")
            if row[4] == "-":
                continue
            summed += 1
            if row[0] == "param":
                digest.update(f"{name}:{row[4]}:{row[5]};".encode())
    return summed, digest.hexdigest()[:16]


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
    rows = {n: _row(k, t, True) for n, k, t in runner_tensors(model, drafter)}
    summed, digest = _write_rows(path, rows)
    return {
        "rank_name": rank_name,
        "tag": tag,
        "tensors": summed,
        "param_digest": digest,
        "seconds": round(time.perf_counter() - start, 2),
        "path": path,
    }


class StateWatch:
    """Checksums a runner's state at successive points: the first is the
    reference. A point that finds tensors changed since the point before
    writes, besides its TSV, ``changes_<tag>_<rank>.json`` (for each such
    tensor the BLOCK_BYTES runs that differ from the reference, as offsets
    and device addresses), ``dump_<tag>_<rank>.pt`` (those bytes as they are
    now, DUMP_BUDGET per rank in all) and ``memmap_<tag>_<rank>.json`` (the
    caching allocator's segments and blocks), so what wrote them can be told
    from what lies next to them. Reads the tensors only."""

    def __init__(self, model, drafter, rank_name: str, out_dir: str):
        self.model, self.drafter = model, drafter
        self.rank_name, self.out_dir = rank_name, out_dir
        self.prev: dict | None = None
        self.ref_blocks: dict[str, torch.Tensor] = {}
        self.dump_left = DUMP_BUDGET
        os.makedirs(out_dir, exist_ok=True)

    def snapshot(self, tag: str, write: bool = True) -> dict:
        """Checksum every tensor at *tag*. With ``write=False`` (a point
        passed many times, e.g. per captured batch size) the TSV is written
        only if something changed, and NaN/Inf are not counted."""
        start = time.perf_counter()
        live = {n: (k, t) for n, k, t in runner_tensors(self.model, self.drafter)}
        rows = {n: _row(k, t, write) for n, (k, t) in live.items()}
        changed = []
        if self.prev is None:
            for name, (_, t) in live.items():
                if t.is_contiguous():
                    self.ref_blocks[name] = block_sums(t)
        else:
            changed = [
                n
                for n, r in rows.items()
                if n in self.prev and r[4:6] != self.prev[n][4:6]
            ]
        self.prev = rows
        path = None
        summed, digest = len(rows), None
        if write or changed:
            path = os.path.join(self.out_dir, f"checksum_{tag}_{self.rank_name}.tsv")
            summed, digest = _write_rows(path, rows)
        if changed:
            self._report(tag, changed, live, rows)
        return {
            "rank_name": self.rank_name,
            "tag": tag,
            "tensors": summed,
            "param_digest": digest,
            "changed": len(changed),
            "seconds": round(time.perf_counter() - start, 2),
            "path": path,
        }

    def _report(self, tag: str, changed: list, live: dict, rows: dict):
        stem = f"{tag}_{self.rank_name}"
        entries, dump = [], {}
        for name in changed:
            kind, t = live[name]
            row = rows[name]
            nbytes = row[3]
            entry = {
                "name": name,
                "kind": kind,
                "dtype": row[1],
                "shape": row[2],
                "bytes": nbytes,
                "ptr": row[7],
                "nonfinite": nonfinite_count(t),
                "ranges": [],
            }
            ref = self.ref_blocks.get(name)
            if ref is not None and ref.numel() == -(-nbytes // BLOCK_BYTES):
                base = t.data_ptr()
                raw = t.reshape(-1).view(torch.uint8)
                for lo, hi in changed_ranges(ref, block_sums(t), nbytes):
                    span = [lo, hi, f"{base + lo:#x}", f"{base + hi:#x}"]
                    entry["ranges"].append(span)
                    take = min(hi - lo, self.dump_left)
                    if take > 0:
                        chunk = raw[lo : lo + take].cpu()
                        dump.setdefault(name, []).append((lo, chunk))
                        self.dump_left -= take
            entries.append(entry)
        with open(os.path.join(self.out_dir, f"changes_{stem}.json"), "w") as f:
            json.dump(entries, f, indent=1)
        if dump:
            torch.save(dump, os.path.join(self.out_dir, f"dump_{stem}.pt"))
        if torch.cuda.is_available():
            segments = [
                {
                    "device": s["device"],
                    "address": f"{s['address']:#x}",
                    "total_size": s["total_size"],
                    "segment_type": s.get("segment_type"),
                    "blocks": [
                        [f"{b['address']:#x}", b["size"], b["state"]]
                        for b in s.get("blocks", [])
                    ],
                }
                for s in torch.cuda.memory_snapshot()
            ]
            with open(os.path.join(self.out_dir, f"memmap_{stem}.json"), "w") as f:
                json.dump(segments, f)
