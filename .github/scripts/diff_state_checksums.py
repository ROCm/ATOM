# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Diff the per-rank checksum_<tag>_<rank_name>.tsv files that
POST /debug/state_checksum and the post_load hook write.

  diff_state_checksums.py --dir D --from post_load --to pre_eval
      within one run: which tensors changed between two points
  diff_state_checksums.py --dir D --base-dir B --from post_load --to post_load
      across runs: this run against a known-good one at the same point

Compares tensor by tensor over the names present on both sides; tensors only
on one side are counted separately (e.g. MLA's _qrep_local_proj views appear
on the first forward). Reporting only; exits 0.
"""

import argparse
import glob
import os
import re
import sys


def rows(path):
    """name -> columns; the content ones (kind..weighted_sum) first, then
    nonfinite and ptr where the file has them (a device address differs
    between runs, so only the first six are compared)."""
    with open(path) as f:
        next(f, None)  # header
        return {
            fields[0]: fields[1:]
            for fields in (line.rstrip("\n").split("\t") for line in f)
        }


def nonfinite(row):
    return int(row[6]) if len(row) > 6 and row[6].isdigit() else 0


def rank_files(directory, tag):
    out = {}
    pattern = re.compile(rf"checksum_{re.escape(tag)}_(.+)\.tsv")
    for p in glob.glob(os.path.join(directory, f"checksum_{tag}_*.tsv")):
        m = pattern.fullmatch(os.path.basename(p))
        if m:
            out[m.group(1)] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--base-dir", help="other run's diag dir; default: --dir")
    ap.add_argument("--from", dest="tag_from", required=True)
    ap.add_argument("--to", dest="tag_to", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--max-names", type=int, default=20)
    args = ap.parse_args()

    base_dir = args.base_dir or args.dir
    before = rank_files(base_dir, args.tag_from)
    after = rank_files(args.dir, args.tag_to)
    what = args.label or f"{args.tag_from} -> {args.tag_to}"
    ranks = sorted(set(before) & set(after))
    if not ranks:
        print(f"state_checksum diff ({what}): no rank has both sides; skipped")
        return 0

    total = 0
    for rank in ranks:
        a, b = rows(before[rank]), rows(after[rank])
        changed = sorted(k for k in b if k in a and a[k][:6] != b[k][:6])
        only_after = sum(1 for k in b if k not in a)
        only_before = sum(1 for k in a if k not in b)
        bad = sorted(k for k in b if nonfinite(b[k]) > nonfinite(a.get(k, b[k])))
        total += len(changed)
        print(
            f"state_checksum diff ({what}) {rank}: {len(changed)} changed, "
            f"{only_after} only after, {only_before} only before, "
            f"{len(bad)} with new NaN/Inf"
        )
        for k in changed[: args.max_names]:
            print(f"::warning title=Tensor differs ({what}, {rank})::{k}")
        for k in bad[: args.max_names]:
            print(f"::warning title=NaN/Inf ({what}, {rank})::{k}: {b[k][6]}")
    print(f"state_checksum diff ({what}): {total} changed tensors in total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
