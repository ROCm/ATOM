#!/usr/bin/env python3
"""Diff aiter's tuned tables between two aiter commits as aiter merges and reads them.

    python3 tuned_table_diff.py <aiter repo> <old> <new> [--model REGEX] [--gfx] [--cu]

<old> / <new>: commits of <aiter repo>, or dir:<aiter checkout>. Each family with an
untuned CSV in aiter/configs/ is rebuilt as jit/core.py get_config_file merges it
(configs/<name>.csv + model_configs/*<name>*.csv) on one gfx / cu_num. --model picks
files by name. Reported per family: duplicate shape keys (aiter keeps the lowest `us`
and rewrites the CSVs); per file, keys added / removed / changed; for grouped MoE, the
row _find_grouped_config picks per key (blank cells match anything, an ep_fused row
first, then the lowest `us`). Exit 1 on a duplicate, a removed or changed row, or a
changed or foreign grouped-MoE pick in the selected files (455-CI guide §2.6).
"""

import argparse
import collections
import csv
import glob
import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile

# measured columns, not configuration
MEASURE = {
    *("us", "us1", "us2", "tflops", "bw", "watts", "tflops_per_w"),
    *("errRatio", "err_ratio", "err1", "err2"),
}
# _find_grouped_config's keys besides gfx, cu_num and token
GROUPED_KEYS = [
    "model_dim",
    "inter_dim",
    "expert",
    "topk",
    "act_type",
    "dtype",
    "q_dtype_a",
    "q_dtype_w",
    "q_type",
    "ep_fused",
]
TILES = ("tile_m", "tile_n", "tile_k", "tile_m2", "tile_n2", "tile_k2")
# chip_info._LEGACY_CU_NUM_TO_GFX: the arch of a row without a gfx column
CU_GFX = {"256": "gfx950", "80": "gfx942", "228": "gfx942", "304": "gfx942"}
SHOW = 8  # example rows per kind and file


def checkout(repo, rev, tmp):
    if rev.startswith("dir:"):
        return os.path.join(rev[4:], "aiter", "configs")
    cmd = ["git", "-C", repo, "archive", rev, "aiter/configs"]
    data = subprocess.run(cmd, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(tmp)
    return os.path.join(tmp, "aiter", "configs")


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def families(cfg):
    """{merge name: untuned header} for every configs/*untuned*.csv."""
    out = {}
    for p in glob.glob(os.path.join(cfg, "*untuned*.csv")):
        with open(p, newline="") as f:
            header = next(csv.reader(f), [])
        out["tuned".join(os.path.basename(p)[:-4].rsplit("untuned", 1))] = header
    return out


def merged(cfg, name):
    """[(file, row)] in aiter's merge order."""
    paths = [os.path.join(cfg, f"{name}.csv")]
    paths += sorted(glob.glob(os.path.join(cfg, "model_configs", f"*{name}*.csv")))
    return [
        (os.path.basename(p), r)
        for p in paths
        if os.path.exists(p) and "untuned" not in os.path.basename(p)
        for r in read(p)
    ]


def num(v):
    v = (v or "").strip()
    try:
        f = float(v)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return "" if v.lower() in ("nan", "none") else v


def on_hw(row, gfx, cu):
    c = num(row.get("cu_num"))
    return (num(row.get("gfx")) or CU_GFX.get(c, gfx)) == gfx and c in ("", cu)


def grouped_pick(rows, key):
    """The (file, row) _find_grouped_config picks; split_m and the token cap not modelled."""

    def ok(r, need_cu):
        items = [(c, v) for c, v in key.items() if need_cu or c != "cu_num"]
        return all(not num(r.get(c)) or num(r.get(c)) == v for c, v in items)

    def us(x):
        try:
            u = float(num(x[1].get("us")) or 0)
        except ValueError:
            u = 0.0
        return (u <= 0, u)  # unmeasured rows last

    m = [x for x in rows if ok(x[1], True)] or [x for x in rows if ok(x[1], False)]
    m = [x for x in m if num(x[1].get("ep_fused"))] or m
    return min(m, key=us) if m else None


def family(old_cfg, new_cfg, name, header, sel, gfx, cu):
    keys = header + [k for k in ("cu_num", "gfx", "_tag") if k not in header]
    old = [(p, r) for p, r in merged(old_cfg, name) if on_hw(r, gfx, cu)]
    new = [(p, r) for p, r in merged(new_cfg, name) if on_hw(r, gfx, cu)]

    def kf(r):
        return tuple(num(r.get(k)) for k in keys if k in r)

    def cfg(r):
        return {c: num(v) for c, v in r.items() if c not in MEASURE and c not in keys}

    O = {(p, kf(r)): r for p, r in old if sel(p)}
    N = {(p, kf(r)): r for p, r in new if sel(p)}
    selkeys = {k for _, k in O} | {k for _, k in N}
    bad, lines = False, []

    first, dups = {}, []
    for p, r in new:
        k = kf(r)
        if k in selkeys and first.setdefault(k, p) != p:
            dups.append(f"    {k}: {first[k]} and {p}")
    if dups:
        bad = True
        lines += [f"  duplicate keys on selected rows: {len(dups)}"] + dups[:SHOW]

    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for pk in set(O) | set(N):
        if pk not in O:
            kind = "added"
        elif pk not in N:
            kind = "removed"
        elif cfg(O[pk]) != cfg(N[pk]):
            kind = "changed"
        elif num(O[pk].get("us")) != num(N[pk].get("us")):
            kind = "us only"
        else:
            continue
        per[pk[0]][kind].append(pk)
    if per:
        lines.append(f"  {'file':58s}   added removed changed us-only")
    for p, d in sorted(per.items()):
        n = [len(d[x]) for x in ("added", "removed", "changed", "us only")]
        lines.append(f"  {p:58s} " + " ".join(f"{x:7d}" for x in n))
        bad |= bool(d["removed"] or d["changed"])
        for kind in ("removed", "changed"):
            for pk in sorted(d[kind])[:SHOW]:
                a, b = (cfg(O[pk]), cfg(N[pk])) if kind == "changed" else ({}, {})
                diff = [
                    f"{c}: {a.get(c)} -> {b.get(c)}"
                    for c in sorted({*a, *b})
                    if a.get(c) != b.get(c)
                ]
                lines.append(f"    {kind:7s} {pk[1]} {', '.join(diff)[:240]}")
            if len(d[kind]) > SHOW:
                lines.append(f"    ... {len(d[kind]) - SHOW} more {kind}")

    if name == "tuned_grouped_fmoe":
        count = collections.Counter()
        for (p, _), r in sorted({**O, **N}.items()):
            key = {"gfx": gfx, "cu_num": cu, "token": num(r.get("token"))}
            key.update({c: num(r.get(c)) for c in GROUPED_KEYS})
            a, b = grouped_pick(old, key), grouped_pick(new, key)
            ta, tb = [
                tuple(num(x[1].get(t)) for t in TILES) if x else None for x in (a, b)
            ]
            foreign = b is not None and b[0] != p
            if ta is None and tb is not None and not foreign:
                count["newly answered"] += 1  # the old tables had no row for it
            elif ta != tb or foreign:
                count["changed"] += ta != tb
                count["from another file"] += foreign
                if count["changed"] + count["from another file"] <= SHOW:
                    where = lambda x: x[0] if x else "-"
                    lines.append(
                        f"    pick [{p}] {key}: {ta} [{where(a)}] -> {tb} [{where(b)}]"
                    )
        lines.append(
            "  grouped-MoE picks: "
            + ", ".join(
                f"{count[x]} {x}"
                for x in ("changed", "from another file", "newly answered")
            )
        )
        bad |= bool(count["changed"] or count["from another file"])

    if lines:
        print(f"\n== {name}: {len(new)} rows on {gfx} / {cu} (old {len(old)})")
        print("\n".join(lines))
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for a in ("repo", "old", "new"):
        ap.add_argument(a)
    ap.add_argument("--model", default="", help="regex on the file name")
    ap.add_argument("--gfx", default="gfx1250")
    ap.add_argument("--cu", default="256")
    a = ap.parse_args()
    rx = re.compile(a.model) if a.model else None
    with tempfile.TemporaryDirectory() as t_old, tempfile.TemporaryDirectory() as t_new:
        old_cfg = checkout(a.repo, a.old, t_old)
        new_cfg = checkout(a.repo, a.new, t_new)
        print(f"aiter tuned tables {a.old} -> {a.new}, files: {a.model or 'all'}")
        # both trees: a family whose untuned CSV is gone in <new> is still compared
        fams = {**families(old_cfg), **families(new_cfg)}
        sel = lambda p: rx is None or bool(rx.search(p))
        bad = False
        for name, header in sorted(fams.items()):
            bad |= family(old_cfg, new_cfg, name, header, sel, a.gfx, a.cu)
    print(
        "\nTUNED TABLES", "CHANGED (see above)" if bad else "UNCHANGED (selected files)"
    )
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
