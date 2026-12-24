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

- every ``--base`` weight file that holds no n-gram shard is hard-linked in
  (the file a symlink points to, as in a Hugging Face cache snapshot), or
  copied on another filesystem; never a symlink, which a container that mounts
  only the output directory cannot follow;
- a ``--base`` weight file that holds n-gram shards and other tensors is
  rewritten without the shards;
- the FP8 shards and their ``weight_scale`` go into new ``ple-fp8-NNN`` files;
- ``config.json`` gains ``"ple_embedding_dtype": "float8_e4m3fn"`` (also in
  ``text_config``), which makes ATOM build the FP8 table (Native and Mono);
- the other, small files (tokenizer, chat template, generation config, ...)
  are copied, so editing one in ``--out`` leaves ``--base`` as it was.

``--base`` and ``--fp8-source`` are local checkpoint directories (a downloaded
copy or a hub cache snapshot directory), not hub ids:

    python tools/qwen38_ple_fp8/merge_ple_fp8.py \\
        --base /models/Qwen3.8-Flash-Next-Quark-MXFP4 \\
        --fp8-source /models/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8 \\
        --out /models/Qwen3.8-Flash-Next-Quark-MXFP4-PLEFP8mix

Both checkpoints must have the same n-gram shard names, ``--base``'s weight
files must sit in its top directory (the only place ATOM loads them from), and
``--out`` must be new or empty (a lock file in it refuses a second merge
writing it at the same time). Everything is checked (index entries, files,
tensor names, the FP8 rows' dtype and their shape against ``--base``'s, the
scale's shape, read from the headers, and ``--base``'s ``config.json``) before
``--out`` is created; if writing fails anyway, what was written is removed, so
a retry starts clean. Needs ``torch`` and ``safetensors``; reads each FP8 shard
once and writes ~48 GiB.
"""

import argparse
import collections
import json
import math
import os
import shutil
import sys

NGRAM = "ngram_embedding"
SHARDS_PER_FILE = 16
INDEX = "model.safetensors.index.json"
LOCK = ".merge_ple_fp8.lock"


def _relative(root: str, file: str) -> str:
    """Index entry `file` as a normalized path inside `root`."""
    norm = os.path.normpath(file)
    if os.path.isabs(norm) or norm == os.pardir or norm.startswith(os.pardir + os.sep):
        raise ValueError(f"{root}: index entry {file!r} is outside the checkpoint")
    return norm


def _clear(out: str, created: bool) -> None:
    """Remove what a failed merge wrote to `out` (new or empty before)."""
    if created:
        shutil.rmtree(out, ignore_errors=True)
        return
    for entry in os.listdir(out):
        path = os.path.join(out, entry)
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            os.unlink(path)


def _read_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _link(src: str, dst: str) -> None:
    """Hard-link the file `src` names (`link(2)` does not follow a symlink, and
    a hub cache snapshot holds only relative ones); copy it across filesystems."""
    try:
        os.link(os.path.realpath(src), dst)
    except FileExistsError:
        # copying over `dst` would rewrite whatever file it is a link to
        raise
    except OSError:
        shutil.copy2(src, dst)


def _reserve(out: str) -> bool:
    """Make `out` this merge's alone: a second merge into it cannot create the
    lock file, so it never links over or clears this one's files. Returns
    whether `out` was created."""
    created = not os.path.exists(out)
    os.makedirs(out, exist_ok=True)
    lock = os.path.join(out, LOCK)
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        raise ValueError(f"{out}: another merge is writing it") from None
    if os.listdir(out) != [LOCK]:
        os.unlink(lock)
        raise ValueError(f"{out}: the output directory must be new or empty")
    return created


def _nople(file: str) -> str:
    return file.replace(".safetensors", "-nople.safetensors")


def _part(i: int) -> str:
    return f"ple-fp8-{i:03d}.safetensors"


def merge(base: str, fp8_source: str, out: str) -> dict:
    """Build `out`; returns its weight map."""
    from safetensors import safe_open

    if os.path.exists(out) and os.listdir(out):
        # a stale file of the same name would be kept under the new index
        raise ValueError(f"{out}: the output directory must be new or empty")
    base_index = _read_json(os.path.join(base, INDEX))
    base_map = {n: _relative(base, f) for n, f in base_index["weight_map"].items()}
    nested = sorted({f for f in base_map.values() if os.path.dirname(f)})
    if nested:
        # ATOM loads only top-level *.safetensors; tensors indexed in a
        # subdirectory would be left uninitialized
        raise ValueError(f"{base}: index entries in a subdirectory {nested[:4]}")
    config_path = os.path.join(base, "config.json")
    if not os.path.isfile(config_path):
        raise ValueError(f"{base}: no config.json")
    config = _read_json(config_path)
    if not isinstance(config, dict):
        raise TypeError(f"{config_path}: expected a JSON object")
    src_map = {
        n: _relative(fp8_source, f)
        for n, f in _read_json(os.path.join(fp8_source, INDEX))["weight_map"].items()
    }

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
    clash = sorted(set(new_files) & set(by_file))
    if clash:
        # a linked base file would be overwritten through its hard link
        raise ValueError(f"{base}: holds files named like the tool's output {clash}")

    # Everything below the headers is checked before `out` is created, so a
    # refusal leaves nothing behind.
    base_shapes = {}
    for file, names in by_file.items():
        with safe_open(os.path.join(base, file), "pt") as f:
            missing = set(names) - set(f.keys())
            if not missing:
                base_shapes.update(
                    (n, f.get_slice(n).get_shape()) for n in names if n in base_shards
                )
        if missing:
            raise ValueError(f"{base}/{file}: lacks {sorted(missing)[:4]}")
    handles = {}
    keys = {}
    for name in sorted(src_shards) + src_scales:
        file = src_map[name]
        if file not in handles:
            handles[file] = safe_open(os.path.join(fp8_source, file), "pt")
            keys[file] = set(handles[file].keys())
        if name not in keys[file]:
            raise ValueError(f"{fp8_source}/{file}: lacks {name}")
        header = handles[file].get_slice(name)
        dtype, shape = header.get_dtype(), header.get_shape()
        if name in src_shards and dtype != "F8_E4M3":
            raise ValueError(f"{name}: expected float8_e4m3fn rows, got {dtype}")
        if name in src_shards and list(shape) != list(base_shapes[name]):
            # ATOM's loader would reject the shard only after ~48 GiB is written
            raise ValueError(
                f"{name}: --fp8-source shape {tuple(shape)} differs from "
                f"--base {tuple(base_shapes[name])}"
            )
        if name not in src_shards and math.prod(shape) != 1:
            raise ValueError(f"{name}: expected a per-tensor scale, got {tuple(shape)}")

    def write() -> dict:
        from safetensors.torch import save_file

        def save(tensors, file, metadata):
            save_file(tensors, os.path.join(out, file), metadata=metadata)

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
                save(tensors, name, metadata)
                out_map.update(dict.fromkeys(rest, name))

        group: dict = {}
        part = 0

        def flush():
            nonlocal group, part
            if group:
                name = _part(part)
                save(group, name, {"format": "pt"})
                out_map.update(dict.fromkeys(group, name))
                group, part = {}, part + 1

        for name in sorted(src_shards) + src_scales:
            group[name] = handles[src_map[name]].get_tensor(name)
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
        config["ple_embedding_dtype"] = "float8_e4m3fn"
        if isinstance(config.get("text_config"), dict):
            config["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
        # tokenizer, generation config, chat template, ..., subdirectories too
        # (not hidden ones such as a download cache, nor `out` itself); copied,
        # so editing one in `out` does not edit the base through a hard link
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(
                d
                for d in dirs
                if not d.startswith(".")
                and not os.path.samefile(os.path.join(root, d), out)
            )
            for file in files:
                rel = os.path.relpath(os.path.join(root, file), base)
                if not file.endswith(".safetensors") and rel not in (
                    "config.json",
                    INDEX,
                ):
                    os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
                    shutil.copy2(os.path.join(root, file), os.path.join(out, rel))
        return out_map

    created = _reserve(out)
    try:
        out_map = write()
    except BaseException:
        # a retry needs `out` new or empty again (the lock goes too)
        _clear(out, created)
        raise
    os.unlink(os.path.join(out, LOCK))
    return out_map


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--base",
        required=True,
        help="local checkpoint directory with the BF16 PLE table (not a hub id)",
    )
    parser.add_argument(
        "--fp8-source",
        required=True,
        help="local checkpoint directory with the FP8 PLE table (not a hub id)",
    )
    parser.add_argument("--out", required=True, help="directory to build")
    args = parser.parse_args(argv)
    out_map = merge(args.base, args.fp8_source, args.out)
    print(f"{args.out}: {len(set(out_map.values()))} files, {len(out_map)} tensors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
