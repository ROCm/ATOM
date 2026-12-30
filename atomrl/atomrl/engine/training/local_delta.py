# SPDX-License-Identifier: MIT
"""Build checkpoint-coordinate patches from dense Megatron TP shards."""

from dataclasses import dataclass, replace
from math import prod

import torch
import torch.distributed as dist

from atom.weight_sync.codec import encode
from atom.weight_sync.publication import FORMAT, Snapshot
from atomrl.engine.training.bridges.gpt import megatron_to_hf


@dataclass
class PreparedBucket:
    frame: dict
    payload: torch.Tensor


def local_weights(engine, tp):
    """Split GQA and SwiGLU locally using the same bridge as full export."""
    dims = engine._dims
    if dims.num_kv_groups % tp or dims.num_heads % dims.num_kv_groups:
        raise ValueError("local_diff needs complete KV groups on each TP rank")
    local = replace(
        dims, num_heads=dims.num_heads // tp, num_kv_groups=dims.num_kv_groups // tp
    )
    params = dict(engine.module.named_parameters())
    for recipe in engine._stage_plan():
        (out,) = recipe.outputs
        axis = out.tp_split_dim
        value = params[recipe.local_name].detach()
        shape = list(value.shape)
        if axis is not None:
            shape[axis] *= tp
        if tuple(shape) != out.shape or out.tp_size != tp:
            raise ValueError(f"unsupported TP geometry for {out.name}")
        if out.name.endswith(("linear_fc1.weight", "linear_qkv.weight")) and axis != 0:
            raise ValueError(f"unsupported fused layout for {out.name}")
        for name, tensor in megatron_to_hf([(out.name, value)], local):
            yield name, tensor.to(torch.bfloat16), axis


def buckets(weights, tp, limit):
    entries, pieces, axes = [], [], []
    offset = 0
    for name, tensor, axis in weights:
        shape = list(tensor.shape)
        if axis is not None:
            shape[axis] *= tp
        size = prod(shape) * 2
        if entries and offset + size > limit:
            yield entries, pieces, axes
            entries, pieces, axes = [], [], []
            offset = 0
        entries.append(
            {
                "name": name,
                "shape": shape,
                "offset": offset,
                "nbytes": size,
                "dtype": "bfloat16",
            }
        )
        pieces.append(tensor.reshape(-1))
        axes.append(axis)
        offset += size
    if entries:
        yield entries, pieces, axes


def merge_full(entries, axes, shards):
    result = []
    start = 0
    for entry, axis in zip(entries, axes):
        shape = entry["shape"].copy()
        if axis is not None:
            shape[axis] //= len(shards)
        end = start + prod(shape) * 2
        parts = [s[start:end].view(torch.bfloat16).view(shape) for s in shards]
        result.append(
            (parts[0] if axis is None else torch.cat(parts, axis)).reshape(-1)
        )
        start = end
    return torch.cat(result).view(torch.uint8)


def merge_patches(entries, axes, shards):
    """Map local row/column partitions to sorted global index32 wire format."""
    tp = len(shards)
    ends, starts, offsets, widths = [], [], [], []
    end = 0
    for entry, axis in zip(entries, axes):
        starts.append(end)
        offsets.append(entry["offset"] // 2)
        end += entry["nbytes"] // (2 if axis is None else 2 * tp)
        ends.append(end)
        widths.append(0 if axis is None else prod(entry["shape"][axis:]) // tp)
    device = shards[0].device
    bounds, base, dst, width = torch.tensor(
        [ends, starts, offsets, widths], device=device, dtype=torch.int32
    )
    positions, values = [], []
    for rank, wire in enumerate(shards):
        split = wire.numel() // 6 * 4
        idx = wire[:split].view(torch.int32)
        part = torch.bucketize(idx, bounds, right=True)
        rel = idx - base[part]
        stride = width[part]
        # Only rank zero owns replicated parameters.
        pos = (
            dst[part] + rel + stride * (rank + (tp - 1) * (rel // stride.clamp_min(1)))
        )
        positions.append(pos)
        values.append(wire[split:].view(torch.int16))
    indices, order = torch.cat(positions).sort()
    return torch.cat(
        (indices.view(torch.uint8), torch.cat(values)[order].view(torch.uint8))
    )


def prepare(weights, group, limit, previous, pending, direct):
    rank = dist.get_rank(group)
    tp = dist.get_world_size(group)
    for index, (entries, pieces, axes) in enumerate(buckets(weights, tp, limit)):
        layout = (entries, axes, tp)
        base = previous.consume(index, layout) if previous else None
        current = torch.cat(pieces).view(torch.uint8)
        if rank:
            # Non-owners never publish replica changes, including signed zero.
            start = 0
            for piece, axis in zip(pieces, axes):
                end = start + piece.numel() * 2
                if axis is None:
                    current[start:end].zero_()
                start = end
        pending.buckets.append((layout, current))
        nbytes = sum(e["nbytes"] for e in entries)
        mode, wire = encode(current, base if nbytes < 2**32 else None, "index32")
        size = -1 if mode == "full" else 0 if mode == "skip" else wire.numel()
        sizes = torch.empty(tp, device=current.device, dtype=torch.long)
        dist.all_gather_into_tensor(sizes, sizes.new_tensor([size]), group=group)
        counts = sizes.tolist()
        dense = min(counts) < 0 or sum(counts) >= nbytes
        if dense:
            wire = current
        elif max(counts):
            wire = torch.nn.functional.pad(wire, (0, max(counts) - wire.numel()))
        if dense or max(counts):
            parts = [torch.empty_like(wire) for _ in counts] if not rank else None
            dist.gather(wire, parts, dst=0, group=group)
        if rank:
            continue
        if dense:
            mode, payload = "full", merge_full(entries, axes, parts)
        elif not max(counts):
            mode, payload = "skip", current.new_zeros(1)
        else:
            mode = "index32"
            payload = merge_patches(
                entries, axes, [p[:n] for p, n in zip(parts, counts)]
            )
        frame = {
            "format": FORMAT,
            "bucket": index,
            "entries": entries,
            "mode": mode,
            "base": None if dense else previous.version,
        }
        if direct:
            frame["direct"] = True
        yield PreparedBucket(frame, payload)


def send_local(worker, version, acknowledged, bucket_mb, direct):
    from megatron.core import parallel_state as mpu

    from atomrl.engine.inference.rdma_weight_transfer import send_weight_stream

    engine = worker._engine
    tp = mpu.get_tensor_model_parallel_world_size()
    if (
        engine._spec.name != "gpt_dense"
        or tp < 2
        or dist.get_world_size() != tp
        or mpu.get_tensor_model_parallel_rank() != worker.rank
    ):
        raise ValueError(
            "local_diff requires a single dense TP group in global rank order"
        )
    previous = getattr(worker, "_local_snapshot", None)
    worker._local_snapshot = None
    if previous is not None and previous.version != acknowledged:
        previous = None
    pending = Snapshot(version)
    limit = int(bucket_mb) << 20
    stream = prepare(
        local_weights(engine, tp),
        mpu.get_tensor_model_parallel_group(),
        limit,
        previous,
        pending,
        direct,
    )
    if worker.rank:
        for _ in stream:
            pass
        stats = {"writer": False}
    else:
        stats = send_weight_stream(
            worker._rdma_weight_group,
            stream,
            bucket_size_bytes=limit,
            version=version,
            prepared=True,
        )
        stats.update(writer=True, fp8_quantized=False)
    worker._local_snapshot = pending
    return stats
