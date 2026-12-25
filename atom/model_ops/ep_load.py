# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Per-forward expert counts for plain EP. Independent of EPLB and torch.profiler."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import torch
import triton
import triton.language as tl

from atom.utils.custom_register import direct_register_custom_op
from atom.utils.forward_context import pass_scheduled_tokens_gpu


@triton.jit
def _ep_load_count(
    ids,
    expert_map,
    counts,
    valid_rows,
    rows,
    stride_m,
    stride_k,
    K: tl.constexpr,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # The scheduled row count lives on device and changes on graph replay.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // K
    if valid_rows is not None:
        rows = tl.minimum(rows, tl.load(valid_rows))
    expert = tl.load(ids + row * stride_m + (i % K) * stride_k, row < rows, -1)
    slot = tl.load(expert_map + expert, (expert >= 0) & (expert < EXPERTS), -1)
    tl.atomic_add(counts + slot, 1, mask=slot >= 0, sem="relaxed")


def _record(
    ids: torch.Tensor,
    expert_map: torch.Tensor,
    counts: torch.Tensor,
    top_k: int,
) -> None:
    # Some routers append shared experts after the routed top-k.
    rows = ids.shape[0]
    if rows == 0:
        return
    assert ids.ndim == 2 and ids.shape[1] >= top_k
    block = 256
    _ep_load_count[(triton.cdiv(rows * top_k, block),)](
        ids,
        expert_map,
        counts,
        pass_scheduled_tokens_gpu(rows),
        rows,
        ids.stride(0),
        ids.stride(1),
        top_k,
        expert_map.numel(),
        block,
    )


# Read the current pass's row count inside the op, outside Dynamo tracing.
record_ep_load = direct_register_custom_op(
    "record_ep_load", _record, ["counts"], lambda *args, **kwargs: None
)


class EPLoadDump:
    """One writer per EP worker. No collective or per-layer host transfer."""

    def __init__(self, directory, model, config):
        from atom.models.utils import extract_layer_index

        layers = {}
        # FusedMoE is a lazy wrapper that constructs its base class.
        # Find the recording slot on the actual layers (as SP MegaMoE does).
        for layer in model.modules():
            if not hasattr(layer, "ep_load_external_top_k") or not layer.use_ep:
                continue
            if (
                config.pipeline_parallel_size != 1
                or layer.dp_size != 1
                or layer.moe_parallel_config.pcp_merge
                or config.eplb_enable
                or config.fake_eplb
            ):
                raise ValueError(
                    "ATOM_EP_LOAD_DUMP_DIR requires plain EP with replicated routes"
                )
            index = layer.layer_id
            if index is None:
                index = extract_layer_index(layer.prefix)
            if index in layers:
                raise ValueError(f"Duplicate EP layer {index}")
            layers[index] = layer
        if not layers:
            raise ValueError("ATOM_EP_LOAD_DUMP_DIR requires EP MoE layers")

        first = next(iter(layers.values()))
        width = first.expert_layout.routed_physical_per_rank
        self.counts = torch.zeros(
            (len(layers), width), dtype=torch.int32, device=first.expert_map.device
        )
        metadata = []
        for row, (index, layer) in enumerate(sorted(layers.items())):
            mapping = layer.expert_map[: layer.expert_layout.num_routed]
            local = sorted(
                (slot, expert)
                for expert, slot in enumerate(mapping.tolist())
                if slot >= 0
            )
            if [slot for slot, _ in local] != list(range(width)):
                raise ValueError(f"Unexpected EP expert map at layer {index}")
            top_k = layer.ep_load_external_top_k or layer.top_k
            layer.ep_load = partial(
                record_ep_load, expert_map=mapping, counts=self.counts[row], top_k=top_k
            )
            metadata.append(
                {
                    "layer_id": index,
                    "top_k": top_k,
                    "expert_ids": [expert for _, expert in local],
                }
            )

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.file = (path / f"rank_{first.ep_rank}-{os.getpid()}.jsonl").open(
            "x", buffering=1
        )
        self.file.write(
            json.dumps(
                {"rank": first.ep_rank, "ep_size": first.ep_size, "layers": metadata}
            )
            + "\n"
        )
        self.forward_id = 0
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ep-load")
        self.slots = [
            (
                torch.empty_like(self.counts, device="cpu", pin_memory=True),
                torch.cuda.Event(),
                None,
            )
            for _ in range(2)
        ]

    def _write(self, finished, host, record):
        finished.synchronize()
        record["counts"] = host.tolist()
        self.file.write(json.dumps(record, separators=(",", ":")) + "\n")

    def submit(self, batch):
        # Bound pinned memory and queue depth even on a slow filesystem. Only
        # wait when reusing a slot, never read from GPU on the writer thread.
        i = self.forward_id % len(self.slots)
        host, finished, pending = self.slots[i]
        if pending is not None:
            pending.result()
        host.copy_(self.counts, non_blocking=True)
        finished.record()
        record = {
            "forward_id": self.forward_id,
            "tokens": int(batch.total_tokens_num),
            "prefill": int(batch.total_seqs_num_prefill),
            "decode": int(batch.total_seqs_num_decode),
        }
        self.slots[i] = (
            host,
            finished,
            self.writer.submit(self._write, finished, host, record),
        )
        self.forward_id += 1

    def close(self):
        self.writer.shutdown()
        self.file.close()
        for _, _, pending in self.slots:
            if pending is not None:
                pending.result()
