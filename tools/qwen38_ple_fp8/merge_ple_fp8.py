# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Give a Qwen3.8 checkpoint with a BF16 PLE n-gram table the FP8 table of another.

The PLE n-gram table is Qwen3.8-Flash-Next's largest tensor: 128 checkpoint
shards, 95.4 GiB in BF16. ATOM keeps it in page-locked host memory and reads
the rows each step needs over UVA, so its size is host RAM, not HBM.
``Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8`` stores it in FP8 E4M3 with
one per-tensor ``weight_scale`` (47.7 GiB), but quantizes other weights (the MTP
layer among them) too. This builds a checkpoint directory that is ``--base``
except for the n-gram table, which comes from ``--fp8-source``:

- every ``--base`` file that holds no n-gram shard is linked in (hard link,
  falling back to a copy on another filesystem; never a symlink, which a
  container that mounts only the output directory cannot follow);
- a ``--base`` file that holds n-gram shards and other tensors is rewritten
  without the shards;
- the FP8 shards and their ``weight_scale`` go into new ``ple-fp8-NNN`` files;
- ``config.json`` gains ``"ple_embedding_dtype": "float8_e4m3fn"`` (also in
  ``text_config``), which makes ATOM build the FP8 table (Native and Mono).

    python tools/qwen38_ple_fp8/merge_ple_fp8.py \\
        --base amd/Qwen3.8-Flash-Next-Quark-MXFP4 \\
        --fp8-source Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8 \\
        --out Qwen3.8-Flash-Next-Quark-MXFP4-PLEFP8mix

Both checkpoints must have the same n-gram shard names, and ``--out`` must be
new or empty. Needs ``torch`` and
``safetensors``; reads each FP8 shard once and writes ~48 GiB.
"""

import argparse
import collections
import json
import os
import shutil
import sys

NGRAM = "ngram_embedding"
SHARDS_PER_FILE = 16
INDEX = "model.safetensors.index.json"


def _read_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _link(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _nople(file: str) -> str:
    return file.replace(".safetensors", "-nople.safetensors")


def _part(i: int) -> str:
    return f"ple-fp8-{i:03d}.safetensors"


def merge(base: str, fp8_source: str, out: str) -> dict:
    """Build `out`; returns its weight map."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if os.path.exists(out) and os.listdir(out):
        # a stale file of the same name would be kept under the new index
        raise ValueError(f"{out}: the output directory must be new or empty")
    base_index = _read_json(os.path.join(base, INDEX))
    base_map = base_index["weight_map"]
    src_map = _read_json(os.path.join(fp8_source, INDEX))["weight_map"]

    base_shards = {k for k in base_map if NGRAM in k and "weight_scale" not in k}
    src_shards = {k for k in src_map if NGRAM in k and "weight_scale" not in k}
    src_scales = [k for k in src_map if NGRAM in k and k.endswith("weight_scale")]
    if not base_shards:
        raise ValueError(f"{base}: no PLE n-gram shards")
    if base_shards != src_shards:
        raise ValueError(
            "the two checkpoints name their n-gram shards differently: "
            f"only in --base {sorted(base_shards - src_shards)[:4]}, "
            f"only in --fp8-source {sorted(src_shards - base_shards)[:4]}"
        )
    # the table's own scale, beside its shards (`...ngram_embedding.weight_scale`)
    want = sorted({k.rsplit(".shard_", 1)[0] + ".weight_scale" for k in src_shards})
    if len(want) != 1 or sorted(src_scales) != want:
        raise ValueError(
            f"{fp8_source}: expected one n-gram weight_scale {want}, got {src_scales}"
        )

    by_file = collections.defaultdict(list)
    for name, file in base_map.items():
        by_file[file].append(name)
    mixed = [
        file
        for file, names in by_file.items()
        if 0 < sum(n in base_shards for n in names) < len(names)
    ]
    parts = -(-(len(src_shards) + 1) // SHARDS_PER_FILE)
    new_files = [_nople(file) for file in mixed] + [_part(i) for i in range(parts)]
    clash = sorted(
        {os.path.normpath(file) for file in new_files}
        & {os.path.normpath(file) for file in by_file}
    )
    if clash:
        # a linked base file would be overwritten through its hard link
        raise ValueError(f"{base}: holds files named like the tool's output {clash}")

    os.makedirs(out, exist_ok=True)
    out_map = {}
    for file, names in sorted(by_file.items()):
        rest = [n for n in names if n not in base_shards]
        if len(rest) == len(names):
            _link(os.path.join(base, file), os.path.join(out, file))
            out_map.update(dict.fromkeys(names, file))
        elif rest:
            name = _nople(file)
            with safe_open(os.path.join(base, file), "pt") as f:
                metadata = f.metadata() or {"format": "pt"}
                tensors = {n: f.get_tensor(n) for n in rest}
            save_file(tensors, os.path.join(out, name), metadata=metadata)
            out_map.update(dict.fromkeys(rest, name))

    handles = {}
    group: dict = {}
    part = 0

    def flush():
        nonlocal group, part
        if group:
            name = _part(part)
            save_file(group, os.path.join(out, name), metadata={"format": "pt"})
            out_map.update(dict.fromkeys(group, name))
            group, part = {}, part + 1

    for name in sorted(src_shards) + src_scales:
        file = src_map[name]
        if file not in handles:
            handles[file] = safe_open(os.path.join(fp8_source, file), "pt")
        tensor = handles[file].get_tensor(name)
        if name in src_shards and tensor.dtype != torch.float8_e4m3fn:
            raise ValueError(f"{name}: expected float8_e4m3fn rows, got {tensor.dtype}")
        if name not in src_shards and tensor.numel() != 1:
            raise ValueError(
                f"{name}: expected a per-tensor scale, got {tuple(tensor.shape)}"
            )
        group[name] = tensor
        if len(group) >= SHARDS_PER_FILE:
            flush()
    flush()

    with open(os.path.join(out, INDEX), "w") as f:
        json.dump(
            {
                # the base's total_size no longer holds
                "metadata": {
                    k: v
                    for k, v in base_index.get("metadata", {}).items()
                    if k != "total_size"
                },
                "weight_map": out_map,
            },
            f,
            indent=1,
        )
    config = _read_json(os.path.join(base, "config.json"))
    config["ple_embedding_dtype"] = "float8_e4m3fn"
    if isinstance(config.get("text_config"), dict):
        config["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    # tokenizer, generation config, chat template, ...
    for file in os.listdir(base):
        path = os.path.join(base, file)
        if (
            os.path.isfile(path)
            and not file.endswith(".safetensors")
            and file not in ("config.json", INDEX)
        ):
            _link(path, os.path.join(out, file))
    return out_map


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--base", required=True, help="checkpoint with the BF16 PLE table"
    )
    parser.add_argument(
        "--fp8-source", required=True, help="checkpoint with the FP8 PLE table"
    )
    parser.add_argument("--out", required=True, help="directory to build")
    args = parser.parse_args(argv)
    out_map = merge(args.base, args.fp8_source, args.out)
    print(f"{args.out}: {len(set(out_map.values()))} files, {len(out_map)} tensors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
