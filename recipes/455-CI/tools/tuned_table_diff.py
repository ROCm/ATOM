#!/usr/bin/env python3
"""Diff aiter's tuned tables between two aiter commits, the way aiter merges and reads them (455-CI guide §2.6).

    python3 tuned_table_diff.py <aiter repo> <old> <new> [--model REGEX] [--gfx gfx1250] [--cu 256]

<old> / <new> are commits of <aiter repo>, or dir:<path> for an aiter checkout on disk. No GPU, no aiter import.

Every family that has an untuned CSV in aiter/configs/ is rebuilt as aiter does at import (jit/core.py
get_config_file: configs/<name>.csv plus every model_configs/*<name>*.csv without "untuned"), on one gfx / cu_num.
--model selects files by a regex on the file name (e.g. kimik3, dsv41, minimax_m3); without it every file counts.
Per family:
  1. duplicate shape keys (the untuned CSV's columns + cu_num + gfx + _tag, as _shape_dedup_keys): aiter raises at
     import, keeps the lowest-`us` row and rewrites the source CSVs, so another file's row can replace the selected one;
  2. per selected file: keys added, removed, config changed (kernel / tile columns), `us`-only changed;
  3. tuned_grouped_fmoe only: the row grouped_moe_gfx1250._find_grouped_config picks for each selected key (blank
     cells are wildcards, a row naming ep_fused beats a blank one, then the lowest measured `us` over all files):
     changed between old and new, or taken from another file (a key the old tables did not answer is only counted).
Exit 1 if a selected key has a duplicate, a removed or changed row, or a changed or foreign grouped-MoE pick.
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

MEASURE = {
    "us",
    "us1",
    "us2",
    "tflops",
    "bw",
    "errRatio",
    "err_ratio",
    "err1",
    "err2",
    "watts",
    "tflops_per_w",
}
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
]  # _find_grouped_config's keys besides gfx, cu_num, token
LEGACY_CU_TO_GFX = {
    "256": "gfx950",
    "80": "gfx942",
    "228": "gfx942",
    "304": "gfx942",
}  # chip_info._LEGACY_CU_NUM_TO_GFX
SHOW = 8  # example rows per kind and file


def checkout(repo, rev, tmp):
    """aiter/configs of <rev> as a directory."""
    if rev.startswith("dir:"):
        return os.path.join(rev[4:], "aiter", "configs")
    data = subprocess.run(
        ["git", "-C", repo, "archive", rev, "aiter/configs"],
        capture_output=True,
        check=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(tmp)
    return os.path.join(tmp, "aiter", "configs")


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def families(cfg):
    """(merge name, untuned header) for every configs/*untuned*.csv, as jit/core.py names them."""
    out = []
    for p in sorted(glob.glob(os.path.join(cfg, "*untuned*.csv"))):
        base = os.path.basename(p)[:-4]
        with open(p, newline="") as f:
            header = next(csv.reader(f), [])
        out.append(("tuned".join(base.rsplit("untuned", 1)), header))
    return out


def merged(cfg, name):
    """[(file name, row)] in aiter's merge order: the default file, then model_configs/*<name>*.csv."""
    out = []
    p = os.path.join(cfg, f"{name}.csv")
    if os.path.exists(p):
        out += [(os.path.basename(p), r) for r in read(p)]
    for p in sorted(glob.glob(os.path.join(cfg, "model_configs", f"*{name}*.csv"))):
        if "untuned" not in os.path.basename(p):
            out += [(os.path.basename(p), r) for r in read(p)]
    return out


def num(v):
    v = (v or "").strip()
    try:
        f = float(v)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return "" if v.lower() in ("nan", "none") else v


def on_hw(row, gfx, cu):
    c = num(row.get("cu_num"))
    g = num(row.get("gfx")) or LEGACY_CU_TO_GFX.get(
        c, gfx
    )  # a row without gfx is migrated by its cu_num
    return g == gfx and c in ("", cu)


def grouped_pick(rows, key):
    """_find_grouped_config's choice among rows for key (token as given; split_m and the token cap not modelled)."""

    def ok(r, need_cu):
        return all(
            not num(r.get(c)) or num(r.get(c)) == v
            for c, v in key.items()
            if need_cu or c != "cu_num"
        )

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
    if not old and not new:
        return False
    kf = lambda r: tuple(num(r.get(k)) for k in keys if k in r)
    cfg = lambda r: tuple(
        (c, num(v)) for c, v in sorted(r.items()) if c not in MEASURE and c not in keys
    )
    O = {(p, kf(r)): r for p, r in old if sel(p)}
    N = {(p, kf(r)): r for p, r in new if sel(p)}
    selkeys = {k for _, k in O} | {k for _, k in N}
    bad = False
    lines = []
    # 1. duplicates in the new merged table
    first, dups = {}, []
    for p, r in new:
        k = kf(r)
        if k in first and first[k] != p:
            dups.append((k, first[k], p))
        first.setdefault(k, p)
    seldups = [d for d in dups if d[0] in selkeys]
    if seldups:
        bad = True
        lines.append(
            f"  duplicate keys on selected rows: {len(seldups)} (aiter keeps the lowest us and rewrites the CSVs)"
        )
        lines += [f"    {k}: {a} and {b}" for k, a, b in seldups[:SHOW]]
    # 2. per selected file
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for pk in set(O) | set(N):
        p, k = pk
        if pk not in O:
            per[p]["added"].append(k)
        elif pk not in N:
            per[p]["removed"].append(k)
        elif cfg(O[pk]) != cfg(N[pk]):
            per[p]["changed"].append(k)
        elif num(O[pk].get("us")) != num(N[pk].get("us")):
            per[p]["us only"].append(k)
    moved = {p: d for p, d in per.items() if any(d.values())}
    if moved:
        lines.append(
            f"  {'file':58s} {'added':>6} {'removed':>8} {'changed':>8} {'us only':>8}"
        )
        for p in sorted(moved):
            d = moved[p]
            lines.append(
                f"  {p:58s} {len(d['added']):6d} {len(d['removed']):8d} {len(d['changed']):8d} {len(d['us only']):8d}"
            )
            bad |= bool(d["removed"] or d["changed"])
            for kind in ("removed", "changed"):
                for k in sorted(d[kind])[:SHOW]:
                    diff = ""
                    if kind == "changed":
                        a, b = dict(cfg(O[(p, k)])), dict(cfg(N[(p, k)]))
                        diff = (
                            " "
                            + ", ".join(
                                f"{c}: {a.get(c)} -> {b.get(c)}"
                                for c in sorted(set(a) | set(b))
                                if a.get(c) != b.get(c)
                            )[:240]
                        )
                    lines.append(f"    {kind:7s} {k}{diff}")
                if len(d[kind]) > SHOW:
                    lines.append(f"    ... {len(d[kind]) - SHOW} more {kind}")
    # 3. grouped MoE: the row the lookup picks for each selected key
    if name == "tuned_grouped_fmoe":
        tiles = ("tile_m", "tile_n", "tile_k", "tile_m2", "tile_n2", "tile_k2")
        n_new = n_diff = n_foreign = shown = 0
        for p, r in sorted(
            {pk: r for pk, r in list(O.items()) + list(N.items())}.items()
        ):
            p = p[0]
            key = {"gfx": gfx, "cu_num": cu, "token": num(r.get("token"))}
            key.update({c: num(r.get(c)) for c in GROUPED_KEYS})
            a, b = grouped_pick(old, key), grouped_pick(new, key)
            ta = tuple(num(a[1].get(c)) for c in tiles) if a else None
            tb = tuple(num(b[1].get(c)) for c in tiles) if b else None
            foreign = b is not None and b[0] != p
            if ta is None and tb is not None and not foreign:
                n_new += 1  # a key the old tables did not answer at all
            elif ta != tb or foreign:
                n_diff += ta != tb
                n_foreign += foreign
                shown += 1
                if shown <= SHOW:
                    lines.append(
                        f"    pick [{p}] token {key['token']} dims {key['model_dim']}x{key['inter_dim']} "
                        f"E{key['expert']} top{key['topk']} ep_fused '{key['ep_fused']}': {ta} [{a[0] if a else '-'}] "
                        f"-> {tb} [{b[0] if b else '-'}]"
                    )
        lines.append(
            f"  grouped-MoE picks for the selected keys: {n_diff} changed, {n_foreign} from another file, "
            f"{n_new} newly answered"
        )
        bad |= bool(n_diff or n_foreign)
    if lines:
        print(
            f"\n== {name}: {len(new)} rows on {gfx} / {cu} (old {len(old)}), {len(selkeys)} selected keys"
        )
        print("\n".join(lines))
    return bad


def exact(old_cfg, new_cfg, sel):
    """configs/*_exact_gemm.csv (one file each, checked before the padded-M tables, e.g. kimik3_fp8_exact_gemm)."""
    bad = False
    names = {
        os.path.basename(p)
        for c in (old_cfg, new_cfg)
        for p in glob.glob(os.path.join(c, "*_exact_gemm.csv"))
    }

    def get(c, n):
        p = os.path.join(c, n)
        return {
            tuple(r.get(k) for k in ("scheme", "gfx", "cu_num", "M", "N", "K")): (
                r.get("kernelName"),
                r.get("splitK"),
            )
            for r in (read(p) if os.path.exists(p) else [])
        }

    for n in sorted(x for x in names if sel(x)):
        o, w = get(old_cfg, n), get(new_cfg, n)
        ch = [k for k in set(o) & set(w) if o[k] != w[k]]
        if set(o) ^ set(w) or ch:
            print(
                f"\n== {n}: {len(w)} rows (old {len(o)}): {len(set(w) - set(o))} added, {len(set(o) - set(w))} removed, {len(ch)} changed"
            )
            bad |= bool(ch or set(o) - set(w))
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("repo")
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument(
        "--model", default="", help="regex on the file name; default: every file"
    )
    ap.add_argument("--gfx", default="gfx1250")
    ap.add_argument("--cu", default="256")
    a = ap.parse_args()
    rx = re.compile(a.model) if a.model else None
    sel = lambda p: rx is None or bool(rx.search(p))
    with tempfile.TemporaryDirectory() as t_old, tempfile.TemporaryDirectory() as t_new:
        old_cfg, new_cfg = checkout(a.repo, a.old, t_old), checkout(
            a.repo, a.new, t_new
        )
        print(
            f"aiter tuned tables {a.old} -> {a.new} on {a.gfx} / cu_num {a.cu}, files: {a.model or 'all'}"
        )
        bad = False
        for name, header in families(new_cfg):
            bad |= family(old_cfg, new_cfg, name, header, sel, a.gfx, a.cu)
        bad |= exact(old_cfg, new_cfg, sel)
    print(
        "\nTUNED TABLES",
        (
            "CHANGED (review the rows above)"
            if bad
            else "UNCHANGED for the selected files"
        ),
    )
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
