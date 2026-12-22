# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Small, local event log. Monotonic intervals are only compared within one process."""

import hashlib
import json
import os
import time
from pathlib import Path


def event(stage, step=None, **fields):
    stamp = time.monotonic_ns()
    info = {
        "stage": stage,
        "step": step,
        "mono": stamp,
        "epoch_ns": time.time_ns(),
        "pid": os.getpid(),
        "node": os.environ.get("PAIR_NODE"),
        "rank": os.environ.get("RANK"),
    }
    info.update(fields)
    path = Path(os.environ["PAIR_EVIDENCE_DIR"]) / f"events-{os.getpid()}.jsonl"
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(info, separators=(",", ":"), default=str) + "\n")


def device_done(stage, step, **fields):
    import torch

    torch.cuda.synchronize()
    event(stage, step, device=int(torch.cuda.current_device()), **fields)


def _hash(values):
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def rows(step, samples, data, version):
    result = []
    for pos, (sample, mask) in enumerate(zip(samples, data["loss_masks"], strict=True)):
        n = int(sample.response_length)
        prompt = len(sample.tokens) - n
        tokens = sample.tokens
        versions = sorted({str(x.version) for x in sample.all_weight_version_spans})
        result.append(
            {
                "i": int(sample.index),
                "g": int(sample.group_index),
                "row": (sample.metadata or {}).get("row"),
                "raw": float(data["raw_reward"][pos]),
                "normalized": float(data["rewards"][pos]),
                "prompt": prompt,
                "response": n,
                "loss": int(sum(mask)),
                "removed": bool(sample.remove_sample),
                "prompt_sha": _hash(tokens[:prompt]),
                "reply_sha": _hash(tokens[prompt:]),
                "versions": versions,
                "stop": str(sample.status),
                "routes": sample.rollout_routed_experts is not None,
            }
        )
    event("rows", step, version=version, samples=result)


# Diagnostic only. Capture a prefill before and after the first weight synchronization.
probe_version = 0
probe_seen = set()
probe_buf = None
probe_before = {}


def probe_begin(batch):
    global probe_buf
    if (
        batch.forward_mode.is_extend()
        and probe_version <= 1
        and probe_version not in probe_seen
    ):
        import torch

        if not torch.cuda.is_current_stream_capturing():
            probe_buf = []
            probe_seen.add(probe_version)


def observe(label, x):
    if probe_buf is not None and x is not None and x.numel():
        probe_buf.append((label, x.detach().abs().amax().float()))


def probe_end():
    global probe_buf
    if probe_buf:
        import math

        import torch

        v = torch.stack([s for k, s in probe_buf]).tolist()
        vals = {
            k: round(d, 6) if math.isfinite(d) else str(d)
            for (k, _), d in zip(probe_buf, v)
        }
        event("prefill_max", version=probe_version, maxima=vals)
        print(
            "PAIR_PREFILL",
            probe_version,
            "nonfinite",
            [k for k, x in vals.items() if isinstance(x, str)][:8],
            flush=True,
        )
    probe_buf = None


def sample_model(model, pre):
    global probe_version, probe_before
    import torch

    if pre and probe_version > 0:
        return
    if not pre:
        probe_version += 1
        if probe_version > 4:
            return
    _sample_start = time.monotonic_ns()
    if not pre and probe_version in _rpc:
        event("recv_totals", version=probe_version, counts=_rpc[probe_version])
    with torch.no_grad():
        samples = []
        names = []
        for name, p in model.named_parameters():
            if not p.is_cuda or not p.numel():
                continue
            block = p.detach()[
                tuple(slice(None, None, max(1, d // 3)) for d in p.shape)
            ]
            samples.append(block.contiguous().view(-1).view(torch.uint8))
            names.append(name)
        raw = torch.cat(samples).cpu().numpy().tobytes()
        pos = 0
        check = {}
        for k, t in zip(names, samples):
            check[k] = hashlib.sha256(raw[pos : pos + t.numel()]).hexdigest()
            pos += t.numel()
        if pre:
            probe_before = check
        changed = [k for k in check if probe_before.get(k) != check[k]]
        event(
            "parameter_sample",
            pre=pre,
            version=probe_version,
            probe_ns=time.monotonic_ns() - _sample_start,
            tensors=len(check),
            changed=len(changed),
            examples=changed[:24],
            sample_bytes=pos,
            sha256=hashlib.sha256(
                json.dumps(check, sort_keys=True).encode()
            ).hexdigest(),
        )
        probe_before = check
        print("PAIR_PARAM", pre, len(check), len(changed), changed[:3], flush=True)


def clear_padding(pool):
    import torch

    # The AMD sparse kernel redirects negative indices to slot 0. The first page
    # is reserved. Only initialize the pad after a release and an idle resume.
    if getattr(pool, "swa_kv_pool", None) is None:
        return
    chunks = []
    with torch.no_grad():
        for obj in [pool.swa_kv_pool, *pool.kv_pools.values()]:
            for t in obj.kv_buffer:
                chunks.append(torch.count_nonzero(t[0]))
                t[0].zero_()
        counts = torch.stack(chunks).tolist()
        event("kv_pad", pages=len(counts), nonzero=sum(counts), version=probe_version)
        print("PAIR_PAD", probe_version, len(counts), sum(counts), flush=True)


probes = 0


def probs_check(p):
    global probes
    if probes >= 3:
        return
    import torch

    torch.cuda.synchronize()
    sums = p.float().sum(-1)
    stats = torch.stack(
        [
            p.float().amin(),
            p.float().amax(),
            sums.amin(),
            sums.amax(),
            (~torch.isfinite(sums) | (sums <= 0)).sum().float(),
        ]
    ).tolist()
    event(
        "probability",
        version=probe_version,
        shape=list(p.shape),
        stats=list(map(str, stats)),
    )
    print("PAIR_PROBS", probe_version, tuple(p.shape), stats, flush=True)
    probes += 1
    if stats[-1] or stats[0] < 0:
        raise RuntimeError("PAIR invalid multinomial input; stopped before sampling")


_rpc = {}


def rpc_elapsed(a, b, c, d):
    end = time.monotonic_ns()
    totals = _rpc.setdefault(probe_version + 1, [0, 0, 0, 0, 0])
    for i, x in enumerate((1, b - a, c - b, d - c, end - d)):
        totals[i] += x
    if totals[0] % 128 == 0:
        event("recv_progress", version=probe_version + 1, counts=totals)
