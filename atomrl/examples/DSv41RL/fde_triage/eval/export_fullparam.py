# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The weights a full-parameter run saved on its ranks + the base checkpoint -> one model directory.

  export_fullparam.py check  --base DIR --ranks DIR [--ranks DIR]     headers and JSON only, writes nothing
  export_fullparam.py export --base DIR --ranks DIR [--ranks DIR] --out DIR [--jobs 8]
  export_fullparam.py verify --out DIR [--jobs 8]                     re-hash a finished directory
  export_fullparam.py bundle DIR > x.json                             a directory's headers as one file

--base is the checkpoint the run trained from (BF16 routed experts), --ranks the save directory of each
node: copy the other node's here first, or give `check` its `bundle` file. CPU only.

Every trained tensor (train/label_sft/worker.py save_trained_weights) replaces the base's tensor of that name
once; the rest is the base's, bytes unchanged. A dense linear the base holds as FP8 (.weight + .scale)
becomes the trained BF16 .weight and loses its .scale; its name goes into bf16_dense.json, which
eval/bf16_dense.py reads: ATOM alone refuses such a directory. Tensors the trainer keeps in FP32 but the
release in BF16 (the head, some compressors) are rounded to BF16, as a weight sync's copy into ATOM's
parameter does. Shards nothing trained in are cloned (reflink, else hard link), and so is the large
unchanged part of a shard that is rewritten. EXPORTED is the last file written. A stopped export goes on
where it was; a finished directory is refused."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

INDEX, DENSE, SUMS, TENSORS, DONE, WORK = (
    "model.safetensors.index.json",
    "bf16_dense.json",
    "SHA256SUMS",
    "export_tensors.json",
    "EXPORTED",
    ".export",
)
VERSION = 1
CHUNK = 64 << 20
BLOCK = 4096
CLONE_MIN = 64 << 20
FLUSH = 2 << 30
FICLONE, FICLONERANGE = 0x40049409, 0x4020940D
SIZE = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "F16": 2}
TORCH = {"torch.bfloat16": "BF16", "torch.float32": "F32"}
RANK_FILE = re.compile(r"rank(\d\d)-(\d{3})\.safetensors")
# What does not train under configs/label_sft_dsv41_flash_fullparam_2node.yaml: the router (moe_router_freeze_gate; its biases are buffers), the indexers
# (engine/training/bridges/dsv41.py FROZEN), the Engram tables (not parameters), and what the trainer does not build: vision and the DSpark draft.
UNTRAINED = re.compile(
    r"^(vision|aligner|mtp)\.|^image_|\.ffn\.gate\.|\.attn\.indexer\.|\.engram\.embed\."
)


class Bad(Exception):
    """The inputs do not make a model; the message names the first few offenders."""


def need(ok, what, items=()):
    if not ok:
        items = sorted(items)
        raise Bad(what + (f" ({len(items)}): {items[:8]}" if items else ""))


# ---- headers -------------------------------------------------------------------------------------------------------------------------


def header(path):
    """{tensor: [dtype, shape, start, end]} with file offsets, the metadata, the file size. The data must tile the file."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        need(len(raw) == 8, f"{path}: too short")
        n = struct.unpack("<Q", raw)[0]
        need(0 < n <= min(size - 8, 1 << 30), f"{path}: header length {n}")
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", None) or {}
    out, end = {}, 0
    for k, v in sorted(h.items(), key=lambda x: x[1]["data_offsets"]):
        a, b = v["data_offsets"]
        count = SIZE.get(v["dtype"], 0)
        for d in v["shape"]:
            count *= d
        need(a == end and b - a == count, f"{path}: {k} does not tile the file")
        end = b
        out[k] = [v["dtype"], v["shape"], 8 + n + a, 8 + n + b]
    need(8 + n + end == size, f"{path}: {size} bytes, the header says {8 + n + end}")
    return out, meta, size


def bundle(d):
    """Everything planning needs to know about directory *d*: names, never tensor data."""
    if os.path.isfile(d):
        with open(d) as f:
            return json.load(f)
    names = sorted(os.listdir(d))
    out = {
        "dir": os.path.abspath(d),
        "files": {},
        "json": {},
        "sha": {},
        "partial": [n for n in names if n.endswith(".tmp")],
    }
    for n in names:
        p = os.path.join(d, n)
        if n.endswith(".safetensors"):
            h, meta, size = header(p)
            out["files"][n] = {
                "tensors": h,
                "meta": meta,
                "size": size,
                "mtime_ns": os.stat(p).st_mtime_ns,
            }
        elif n == INDEX or re.fullmatch(r"rank\d\d\.json", n):
            with open(p, "rb") as f:
                raw = f.read()
            out["json"][n], out["sha"][n] = (
                json.loads(raw),
                hashlib.sha256(raw).hexdigest(),
            )
    return out


# ---- the plan ------------------------------------------------------------------------------------------------------------------------


def trained(ranks, n_ranks):
    """{name: [(rank, dir, file, dtype, shape, start, end), ...]} over every rank, each rank's JSON checked against its files' headers."""
    held, seen, steps = {}, set(), set()
    for b in ranks:
        need(not b["partial"], f"{b['dir']}: unfinished files", b["partial"])
        files = b["files"]
        need(
            all(RANK_FILE.fullmatch(f) for f in files),
            f"{b['dir']}: not only rank files",
            [f for f in files if not RANK_FILE.fullmatch(f)],
        )
        listed = set()
        for j, index in b["json"].items():
            r = int(j[4:6])
            need(r not in seen, f"rank {r:02d} is there twice")
            seen.add(r)
            for name, (f, dtype, shape) in index.items():
                need(
                    f in files and int(RANK_FILE.fullmatch(f)[1]) == r,
                    f"{j}: {name} names {f}, which is not there",
                )
                got = files[f]["tensors"].get(name)
                need(
                    got is not None
                    and dtype in TORCH
                    and got[:2] == [TORCH[dtype], shape],
                    f"{j} and {f} disagree on {name}",
                )
                listed.add((f, name))
                held.setdefault(name, []).append((r, b["dir"], f, *got))
        there = {(f, name) for f, v in files.items() for name in v["tensors"]}
        need(
            there == listed,
            f"{b['dir']}: tensors no rank JSON lists",
            [f"{f}:{n}" for f, n in there ^ listed],
        )
        steps |= {v["meta"].get("step") for v in files.values()}
    need(
        seen == set(range(n_ranks)),
        f"ranks 0..{n_ranks - 1} wanted, got {sorted(seen)}",
    )
    need(
        len(steps) == 1 and None not in steps,
        f"files of different steps: {sorted(map(str, steps))}",
    )
    for name, h in held.items():
        need(
            len(h) == 1 or ".ffn.experts." not in name,
            f"expert {name} held by ranks {[x[0] for x in h]}",
        )
        need(
            len({(x[3], tuple(x[4])) for x in h}) == 1,
            f"{name}: dtype or shape differs between ranks {[x[0] for x in h]}",
        )
    return held, steps.pop()


def make_plan(base, ranks, n_ranks):
    index = base["json"].get(INDEX)
    need(index is not None, f"{base['dir']}: no {INDEX}")
    weight_map = index["weight_map"]
    old = {}
    for f, v in base["files"].items():
        for name, t in v["tensors"].items():
            need(weight_map.get(name) == f, f"base: index and shard disagree on {name}")
            old[name] = [f, *t]
    need(
        old.keys() == weight_map.keys(),
        "base: index names what no shard holds",
        weight_map.keys() - old.keys(),
    )
    held, step = trained(ranks, n_ranks)
    want = {n for n in old if not UNTRAINED.search(n) and not n.endswith(".scale")}
    need(
        not held.keys() - old.keys(),
        "trained tensors the base does not have",
        held.keys() - old.keys(),
    )
    need(
        not held.keys() - want,
        "tensors that should not have trained",
        held.keys() - want,
    )
    need(not want - held.keys(), "trained tensors no rank saved", want - held.keys())

    dense, cast, dropped, shards = [], [], set(), {}
    for name, h in held.items():
        _, base_dtype, base_shape, _, _ = old[name]
        dtype, shape = h[0][3], h[0][4]
        need(shape == base_shape, f"{name}: trained shape {shape}, base {base_shape}")
        scale = name.removesuffix(".weight") + ".scale"
        if (
            base_dtype == "F8_E4M3"
            and dtype == "BF16"
            and name.endswith(".weight")
            and scale in old
        ):
            dense.append(name)
            dropped.add(scale)
        elif base_dtype == "BF16" and dtype == "F32":
            cast.append(name)
        else:
            need(dtype == base_dtype, f"{name}: trained {dtype}, base {base_dtype}")
    for f, v in sorted(base["files"].items()):
        if not any(n in held for n in v["tensors"]):
            need(
                not dropped & v["tensors"].keys(),
                f"{f}: a scale without its trained weight",
                dropped & v["tensors"].keys(),
            )
            shards[f] = None  # as it is
            continue
        items = []
        for name, (dtype, shape, a, b) in v["tensors"].items():
            if name in dropped:
                continue
            if name in held:
                items.append(
                    {
                        "name": name,
                        "dtype": "BF16" if name in cast or name in dense else dtype,
                        "shape": shape,
                        "src": [[x[1], x[2], x[5], x[6]] for x in held[name]],
                        "ranks": [x[0] for x in held[name]],
                        "cast": name in cast,
                    }
                )
            else:
                items.append(
                    {
                        "name": name,
                        "dtype": dtype,
                        "shape": shape,
                        "src": [[base["dir"], f, a, b]],
                        "ranks": [],
                        "cast": False,
                    }
                )
        # As safetensors writes them, wider types first, but the largest unchanged tensor last: its blocks can be cloned.
        items.sort(key=lambda t: (-SIZE[t["dtype"]], t["name"]))
        kept = max(
            (t for t in items if not t["ranks"]),
            key=lambda t: t["src"][0][3] - t["src"][0][2],
            default=None,
        )
        if kept and kept["src"][0][3] - kept["src"][0][2] >= CLONE_MIN:
            items.remove(kept)
            items.append(kept)
        shards[f] = items
    new = {t["name"]: f for f, items in shards.items() for t in (items or [])}
    new.update(
        {
            n: f
            for f, items in shards.items()
            if items is None
            for n in base["files"][f]["tensors"]
        }
    )
    need(
        new.keys() == old.keys() - dropped,
        "the new index is not the base's less the dropped scales",
    )
    replaced = [
        t["name"] for items in shards.values() for t in (items or []) if t["ranks"]
    ]
    need(
        len(replaced) == len(set(replaced)) == len(held),
        "not every trained tensor lands exactly once",
    )
    ident = {
        "version": VERSION,
        "base": base["sha"][INDEX],
        "ranks": {j: s for b in ranks for j, s in b["sha"].items()},
        "files": sorted(
            [f, v["size"], v["mtime_ns"]]
            for b in [base, *ranks]
            for f, v in b["files"].items()
        ),
    }
    return {
        "shards": shards,
        "weight_map": new,
        "dense": sorted(dense),
        "cast": sorted(cast),
        "step": step,
        "trained": len(held),
        "dropped": len(dropped),
        "repeated": sorted(n for n, h in held.items() if len(h) > 1),
        "untrained": len(old) - len(dropped) - len(held),
        "digest": hashlib.sha256(
            json.dumps(ident, sort_keys=True).encode()
        ).hexdigest(),
        "rank_sha": ident["ranks"],
        "base_sha": ident["base"],
        "base_dir": base["dir"],
        "index_meta": index.get("metadata") or {},
    }


def summary(p):
    def bytes_of(t):
        return SIZE[t["dtype"]] * _count(t["shape"])

    rewritten = [f for f, v in p["shards"].items() if v is not None]
    data = sum(bytes_of(t) for f in rewritten for t in p["shards"][f])
    clone = sum(
        bytes_of(p["shards"][f][-1]) for f in rewritten if clonable(p["shards"][f])
    )
    print(
        f"PLAN OK step {p['step']}: {p['trained']} trained tensors ({len(p['dense'])} dense FP8 -> BF16, {len(p['cast'])} FP32 -> BF16, "
        f"{len(p['repeated'])} saved by several ranks), {p['dropped']} scales dropped, {p['untrained']} tensors from the base"
    )
    print(
        f"  shards: {len(rewritten)} rewritten ({data / 1e9:.1f} GB, {clone / 1e9:.1f} GB of it cloned), {len(p['shards']) - len(rewritten)} as they are"
    )


def _count(shape):
    n = 1
    for d in shape:
        n *= d
    return n


# ---- bytes ---------------------------------------------------------------------------------------------------------------------------


def forget(fd, a=0, n=0):
    os.posix_fadvise(fd, a, n, os.POSIX_FADV_DONTNEED)


def pieces(path, a, b):
    """The bytes [a, b) of a file, a chunk at a time, without leaving them in the page cache."""
    with open(path, "rb") as f:
        f.seek(a)
        while a < b:
            c = f.read(
                min(CHUNK, b - a)
            )  # all of it, short only at the end of the file
            if len(c) != min(CHUNK, b - a):
                raise Bad(f"{path}: ends early")
            yield c
            forget(f.fileno(), a, len(c))
            a += len(c)


def to_bf16(raw):
    """FP32 bytes as BF16 ones: torch's own rounding (nearest, ties to even), the one of the sync's copy into a BF16 parameter."""
    import torch

    torch.set_num_threads(1)
    x = torch.frombuffer(bytearray(raw), dtype=torch.float32).to(torch.bfloat16)
    return x.view(torch.uint8).numpy().tobytes()


def clonable(items):
    t = items[-1]
    return not t["ranks"] and SIZE[t["dtype"]] * _count(t["shape"]) >= CLONE_MIN


def layout(items, step):
    """The header, spaces included, and where the data starts. The padding puts a clonable last tensor at its old place within a block."""
    head, at = {"__metadata__": {"format": "pt", "step": str(step)}}, 0
    for t in items:
        n = SIZE[t["dtype"]] * _count(t["shape"])
        head[t["name"]] = {
            "dtype": t["dtype"],
            "shape": t["shape"],
            "data_offsets": [at, at + n],
        }
        t["at"], at = at, at + n
    raw = json.dumps(head, separators=(",", ":")).encode()
    pad = -(8 + len(raw)) % 8
    if clonable(items):
        shift = (
            items[-1]["src"][0][2] - (8 + len(raw) + pad + items[-1]["at"])
        ) % BLOCK
        if shift % 8 == 0:
            pad += shift
    raw += b" " * pad
    return struct.pack("<Q", len(raw)) + raw


def clone_range(src, dst, a, b, to):
    """Share the whole blocks of src [a, b) with dst at *to*; the ends are copied. False when the file system will not."""
    if (a - to) % BLOCK:
        return False
    first = -(-a // BLOCK) * BLOCK
    last = b // BLOCK * BLOCK
    if last <= first:
        return False
    os.ftruncate(dst, max(os.fstat(dst).st_size, to + b - a))
    try:
        fcntl.ioctl(
            dst,
            FICLONERANGE,
            struct.pack("qQQQ", src, first, last - first, to + first - a),
        )
    except OSError:
        return False
    for x, y in ((a, first), (last, b)):
        if y > x:
            os.pwrite(dst, os.pread(src, y - x, x), to + x - a)
    return True


def write_shard(f, items, step, out):
    """One rewritten shard. Returns its record: a sha256 for every tensor whose bytes went through here."""
    path = os.path.join(out, f)
    tmp = os.path.join(out, WORK, f + ".part")
    head, rec = layout(items, step), {"file": f, "tensors": {}, "cloned": []}
    fd, dirty = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600), 0
    try:
        os.pwrite(fd, head, 0)
        for t in items:
            to = len(head) + t["at"]
            d, name, a, b = t["src"][0]
            if t is items[-1] and clonable(items):
                with open(os.path.join(d, name), "rb") as s:
                    if clone_range(s.fileno(), fd, a, b, to):
                        rec["cloned"].append(t["name"])
                        continue
            h = hashlib.sha256()
            others = [
                pieces(os.path.join(x[0], x[1]), x[2], x[3]) for x in t["src"][1:]
            ]
            for c in pieces(os.path.join(d, name), a, b):
                for r, o in zip(t["ranks"][1:], others):
                    need(
                        next(o, None) == c,
                        f"{t['name']}: ranks {t['ranks'][0]:02d} and {r:02d} hold different bytes",
                    )
                if t["cast"]:
                    c = to_bf16(c)
                h.update(c)
                dirty += len(c)
                while c:
                    n = os.pwrite(fd, c, to)
                    to, c = to + n, c[n:]
                if dirty >= FLUSH:  # little of it in the page cache at a time
                    os.fdatasync(fd)
                    forget(fd)
                    dirty = 0
            need(
                to == len(head) + t["at"] + SIZE[t["dtype"]] * _count(t["shape"]),
                f"{t['name']}: wrong length",
            )
            rec["tensors"][t["name"]] = h.hexdigest()
        os.fsync(fd)
        forget(fd)
        rec["size"] = os.fstat(fd).st_size
    finally:
        os.close(fd)
    os.replace(tmp, path)
    return rec


def same_shard(f, base, out, link):
    """An unchanged shard: the base's blocks under a new inode, or a hard link; never a second copy unless asked."""
    src, path = os.path.join(base, f), os.path.join(out, f)
    tmp = os.path.join(out, WORK, f + ".part")
    if os.path.lexists(tmp):
        os.remove(tmp)
    how = ""
    if link in ("auto", "reflink"):
        with open(src, "rb") as s, open(tmp, "wb") as d:
            try:
                fcntl.ioctl(d.fileno(), FICLONE, s.fileno())
                how = "reflink"
            except OSError as e:
                if link == "reflink":
                    raise Bad(f"{f}: no reflink here ({e})") from None
        if not how:
            os.remove(tmp)
    if not how and link in ("auto", "hardlink"):
        try:
            os.link(src, tmp)
            how = "hardlink"
        except OSError as e:
            raise Bad(
                f"{f}: neither a reflink nor a hard link ({e}); --link copy takes the space"
            ) from None
    if not how:
        shutil.copyfile(src, tmp)
        how = "copy"
    os.replace(tmp, path)
    return {
        "file": f,
        "same": how,
        "size": os.path.getsize(path),
        "tensors": {},
        "cloned": [],
    }


def one_shard(job):
    f, items, step, base, out, link = job
    rec = (
        same_shard(f, base, out, link)
        if items is None
        else write_shard(f, items, step, out)
    )
    dump(os.path.join(out, WORK, f + ".json"), rec)
    return rec


def check_shard(job):
    """Read a written shard back from the disk: header against the plan, every tensor's hash, the file's own hash. A cloned tensor is
    compared with the base at 64 places."""
    f, items, rec, out = job
    path = os.path.join(out, f)
    h, _, size = header(path)
    need(size == rec["size"], f"{f}: {size} bytes, written {rec['size']}")
    whole = hashlib.sha256()
    if items is None:
        for c in pieces(path, 0, size):
            whole.update(c)
        return f, whole.hexdigest()
    need(
        {k: v[:2] for k, v in h.items()}
        == {t["name"]: [t["dtype"], t["shape"]] for t in items},
        f"{f}: not the planned header",
    )
    first = min(v[2] for v in h.values())
    for c in pieces(path, 0, first):
        whole.update(c)
    for name, (_, _, a, b) in sorted(h.items(), key=lambda x: x[1][2]):
        one = hashlib.sha256()
        for c in pieces(path, a, b):
            whole.update(c)
            one.update(c)
        if name in rec["cloned"]:
            d, src, x, y = items[-1]["src"][0]
            with open(os.path.join(d, src), "rb") as s, open(path, "rb") as g:
                for i in range(64):
                    off = (y - x - BLOCK) * i // 63
                    need(
                        os.pread(s.fileno(), BLOCK, x + off)
                        == os.pread(g.fileno(), BLOCK, a + off),
                        f"{f}: {name} is not the base's",
                    )
        else:
            need(
                one.hexdigest() == rec["tensors"].get(name),
                f"{f}: {name} reads back different",
            )
    return f, whole.hexdigest()


def dump(path, obj):
    text = obj if isinstance(obj, str) else json.dumps(obj, indent=1)
    with open(path + ".tmp", "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def read(path):
    with open(path) as f:
        return f.read()


def file_sha(path):
    h = hashlib.sha256()
    for c in pieces(path, 0, os.path.getsize(path)):
        h.update(c)
    return h.hexdigest()


# ---- commands ------------------------------------------------------------------------------------------------------------------------


def run(pool, fn, jobs, what):
    out, t0 = [], time.time()
    todo = [pool.submit(fn, j) for j in jobs]
    try:
        for i, x in enumerate(as_completed(todo), 1):
            out.append(x.result())
            print(f"  {what} {i}/{len(todo)} {time.time() - t0:.0f} s", flush=True)
    except BaseException:
        for x in todo:
            x.cancel()
        raise
    return out


def export(a):
    base, ranks = bundle(a.base), [bundle(d) for d in a.ranks]
    need(
        all(os.path.isdir(d) for d in [a.base, *a.ranks]),
        "export needs directories, not bundles",
    )
    out = os.path.abspath(a.out)
    need(
        not any(
            os.path.commonpath([out, os.path.abspath(d)]) in (out, os.path.abspath(d))
            for d in [a.base, *a.ranks]
        ),
        "the output is inside an input, or the other way round",
    )
    need(
        not os.path.exists(os.path.join(out, DONE)),
        f"{out} is finished; verify it, or export to another name",
    )
    p = make_plan(base, ranks, a.n_ranks)
    summary(p)
    work = os.path.join(out, WORK)
    if os.path.isdir(out) and os.listdir(out):
        got = os.path.join(work, "plan")
        need(
            os.path.isfile(got) and read(got) == p["digest"],
            f"{out} is not empty and not a stopped export of these inputs",
        )
    os.makedirs(work, mode=0o700, exist_ok=True)
    lock = os.open(os.path.join(work, "lock"), os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise Bad("another export of this directory is running") from None
    need(not os.path.exists(os.path.join(out, DONE)), f"{out} is finished")
    dump(os.path.join(work, "plan"), p["digest"])
    recs, todo = {}, []
    for f, items in p["shards"].items():
        r = os.path.join(work, f + ".json")
        rec = json.loads(read(r)) if os.path.isfile(r) else None
        if (
            rec
            and os.path.isfile(os.path.join(out, f))
            and os.path.getsize(os.path.join(out, f)) == rec["size"]
        ):
            recs[f] = rec
        else:
            todo.append((f, items, p["step"], a.base, out, a.link))
    print(
        f"  {len(recs)} shards there already, {len(todo)} to write, {a.jobs} processes",
        flush=True,
    )
    todo.sort(key=lambda j: j[1] is None)
    with ProcessPoolExecutor(a.jobs) as pool:
        for rec in run(pool, one_shard, todo, "written"):
            recs[rec["file"]] = rec
        for n in sorted(
            os.listdir(a.base)
        ):  # config, tokenizer, template; not the base's index
            if (
                os.path.isfile(os.path.join(a.base, n))
                and not n.endswith(".safetensors")
                and n != INDEX
            ):
                shutil.copyfile(os.path.join(a.base, n), os.path.join(out, n))
        sums = dict(
            run(
                pool,
                check_shard,
                [(f, i, recs[f], out) for f, i in p["shards"].items()],
                "read back",
            )
        )
    source = {
        "tool": f"export_fullparam.py {VERSION}",
        "step": p["step"],
        "base": os.path.abspath(a.base),
        "base_index_sha256": p["base_sha"],
        "rank_dirs": [os.path.abspath(d) for d in a.ranks],
        "rank_json_sha256": p["rank_sha"],
        "plan": p["digest"],
        "trained": p["trained"],
        "fp32_to_bf16": p["cast"],
        "dense_bf16": len(p["dense"]),
        "scales_dropped": p["dropped"],
        "from_base": p["untrained"],
        "needs": f"dense linears are BF16 without .scale ({DENSE}): ATOM_NATIVE_GROUP32_BF16=1 and eval/bf16_dense.py",
    }
    dump(os.path.join(out, DENSE), {"format": 1, "tensors": p["dense"]})
    dump(
        os.path.join(out, TENSORS),
        {
            t["name"]: {
                "ranks": t["ranks"],
                "source": t["src"][0][1],
                "cast": t["cast"],
                "sha256": recs[f]["tensors"].get(t["name"]),
            }
            for f, items in p["shards"].items()
            for t in (items or [])
        },
    )
    dump(
        os.path.join(out, INDEX),
        {
            "metadata": {
                **p["index_meta"],
                "total_size": sum(r["size"] for r in recs.values()),
                "label_sft_export": source,
            },
            "weight_map": p["weight_map"],
        },
    )
    for n in sorted(os.listdir(out)):
        if (
            n not in sums
            and n not in (SUMS, DONE)
            and os.path.isfile(os.path.join(out, n))
        ):
            sums[n] = file_sha(os.path.join(out, n))
    dump(
        os.path.join(out, SUMS), "".join(f"{s}  {n}\n" for n, s in sorted(sums.items()))
    )
    shutil.rmtree(work)
    dump(
        os.path.join(out, DONE),
        {
            "step": p["step"],
            "plan": p["digest"],
            "sums": file_sha(os.path.join(out, SUMS)),
            "files": len(sums),
        },
    )
    how = sorted({r["same"] for r in recs.values() if "same" in r})
    print(
        f"EXPORT DONE {out}: {len(sums)} files, unchanged shards by {'/'.join(how) or 'none'}, cloned tensors {sum(len(r['cloned']) for r in recs.values())}"
    )


def verify(a):
    done = os.path.join(a.out, DONE)
    need(os.path.isfile(done), f"{a.out}: not finished (no {DONE})")
    with open(os.path.join(a.out, SUMS)) as f:
        want = dict(reversed(x.rstrip("\n").split("  ", 1)) for x in f)
    with open(done) as f:
        sums = json.load(f)["sums"]
    need(
        sums == file_sha(os.path.join(a.out, SUMS)),
        f"{SUMS} is not the one {DONE} names",
    )
    there = {n for n in os.listdir(a.out)} - {SUMS, DONE}
    need(there == want.keys(), "files differ from the manifest", there ^ want.keys())
    with ProcessPoolExecutor(a.jobs) as pool:
        got = dict(
            zip(
                sorted(want),
                pool.map(file_sha, [os.path.join(a.out, n) for n in sorted(want)]),
            )
        )
    need(got == want, "hashes differ", [n for n in want if got[n] != want[n]])
    b = bundle(a.out)
    need(
        b["json"][INDEX]["weight_map"]
        == {n: f for f, v in b["files"].items() for n in v["tensors"]},
        "index and shards disagree",
    )
    print(f"VERIFY OK {len(want)} files, {len(b['json'][INDEX]['weight_map'])} tensors")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("check", "export"):
        s = sub.add_parser(c)
        s.add_argument("--base", required=True)
        s.add_argument("--ranks", action="append", required=True)
        s.add_argument("--n-ranks", type=int, default=16)
    s.add_argument("--out", required=True)
    s.add_argument("--jobs", type=int, default=8)
    s.add_argument(
        "--link", choices=("auto", "reflink", "hardlink", "copy"), default="auto"
    )
    s = sub.add_parser("verify")
    s.add_argument("--out", required=True)
    s.add_argument("--jobs", type=int, default=8)
    sub.add_parser("bundle").add_argument("dir")
    a = ap.parse_args()
    try:
        if a.cmd == "bundle":
            json.dump(bundle(a.dir), sys.stdout)
        elif a.cmd == "check":
            summary(make_plan(bundle(a.base), [bundle(d) for d in a.ranks], a.n_ranks))
        else:
            {"export": export, "verify": verify}[a.cmd](a)
    except Bad as e:
        print(f"REFUSED {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
