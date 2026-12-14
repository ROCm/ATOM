# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ATOM Project Contributors

"""Convert local Hugging Face safetensors and initialize sharded FSDP2 weights."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp


class RowChunkPlanner(dcp.DefaultSavePlanner):
    """Bound each DCP read to a row range, even when training world size changes."""

    def __init__(self, chunk_bytes: int):
        super().__init__(flatten_state_dict=False)
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        self.chunk_bytes = chunk_bytes

    def create_local_plan(self):
        from torch.distributed.checkpoint.planner import WriteItemType

        plan = super().create_local_plan()
        items = []
        for item in plan.items:
            tensor = self.state_dict[item.index.fqn]
            if tensor.nbytes <= self.chunk_bytes or tensor.ndim == 0:
                items.append(item)
                continue
            rows = max(1, self.chunk_bytes // (tensor.nbytes // tensor.size(0)))
            data = item.tensor_data
            for start in range(0, tensor.size(0), rows):
                count = min(rows, tensor.size(0) - start)
                offsets = torch.Size((start, *data.chunk.offsets[1:]))
                sizes = torch.Size((count, *tensor.shape[1:]))
                chunk = replace(data.chunk, offsets=offsets, sizes=sizes)
                items.append(
                    replace(
                        item,
                        type=WriteItemType.SHARD,
                        index=replace(item.index, offset=offsets),
                        tensor_data=replace(data, chunk=chunk),
                    )
                )
        return replace(plan, items=items)

    def resolve_data(self, write_item):
        tensor = self.state_dict[write_item.index.fqn]
        if tensor.ndim == 0 or tensor.nbytes <= self.chunk_bytes:
            return tensor
        chunk = write_item.tensor_data.chunk
        # torch.save would otherwise serialize the entire backing storage.
        return tensor.narrow(0, chunk.offsets[0], chunk.sizes[0]).clone()


def convert(source: Path, output: Path, *, chunk_bytes: int = 64 << 20) -> None:
    """Keep input tensors file-backed during the single-process conversion."""
    from safetensors import safe_open

    index = source / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"] if index.exists() else None
    shards = (
        sorted(set(mapping.values())) if mapping is not None else ["model.safetensors"]
    )
    state = {}
    for shard in shards:
        if Path(shard).name != shard:
            raise ValueError(f"Expected local shard filename, got {shard}")
        with safe_open(source / shard, framework="pt", device="cpu") as reader:
            for key in sorted(reader.keys()):
                if key in state or (mapping is not None and mapping.get(key) != shard):
                    raise ValueError(f"Inconsistent shard index for {key}")
                state[key] = reader.get_tensor(key)
    if not state or (mapping is not None and state.keys() != mapping.keys()):
        raise ValueError("Empty or incomplete safetensors checkpoint")
    planner = RowChunkPlanner(chunk_bytes)
    output.mkdir(parents=True, exist_ok=False)
    dcp.save(
        state,
        planner=planner,
        storage_writer=dcp.FileSystemWriter(output, overwrite=False),
        no_dist=True,
    )


@torch.no_grad()
def load_weights(model, path, device, *, cpu_offload=False):
    """Load directly into local shards. Preserve config-derived buffers such as RoPE."""
    reader = dcp.FileSystemReader(path)
    metadata = reader.read_metadata().state_dict_metadata
    expected = model.state_dict()
    missing = expected.keys() - metadata.keys()
    extra = metadata.keys() - expected.keys()
    # HF safe serialization omits one key for tied embeddings.
    aliases = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        if name in metadata:
            aliases[id(param)] = name
    tied = {
        name: aliases[id(param)]
        for name, param in model.named_parameters(remove_duplicate=False)
        if name in missing and id(param) in aliases
    }
    missing -= tied.keys()
    if missing or extra:
        raise ValueError(
            f"DCP key mismatch: missing={sorted(missing)}, unexpected={sorted(extra)}"
        )
    for key, value in expected.items():
        if metadata[tied.get(key, key)].size != value.shape:
            raise ValueError(f"DCP shape mismatch for {key}")

    buffers = dict(model.named_buffers(remove_duplicate=False))
    if any(buf.is_meta for buf in buffers.values()):
        raise ValueError("DCP requires initialized model buffers")
    model.to_empty(device="cpu" if cpu_offload else device)
    for name, buf in buffers.items():
        parent, _, attr = name.rpartition(".")
        setattr(model.get_submodule(parent), attr, buf.to(device))
    for key, original in tied.items():
        if model.get_parameter(key) is not model.get_parameter(original):
            parent, _, attr = key.rpartition(".")
            setattr(model.get_submodule(parent), attr, model.get_parameter(original))
    state = model.state_dict()
    for key in tied:
        del state[key]
    dcp.load(state, storage_reader=reader)
    if any(p.is_meta for p in model.parameters()):
        raise RuntimeError("DCP left parameters on meta")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chunk-mib", type=int, default=64)
    args = parser.parse_args()
    convert(args.source, args.output, chunk_bytes=args.chunk_mib << 20)
