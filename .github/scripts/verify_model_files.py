#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""sha256 every *.safetensors in a cached model directory and compare it with
the LFS sha256 the hub records for the same revision.

atom_test.sh starts this detached at server launch for output_length_check
cases, so hashing (minutes for a 1.5 TB checkpoint) overlaps the load. Writes <out>/model_sha256.tsv
(file, bytes, local sha256, hub sha256, status) and prints one ::error per
mismatching file. If the hub cannot be reached, the local hashes are still
written so two machines' caches can be diffed. Reporting only; exits 0.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CHUNK = 16 << 20


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                return h.hexdigest()
            h.update(b)


def hub_hashes(repo_id, revision):
    url = f"https://huggingface.co/api/models/{repo_id}/tree/{revision}?recursive=true"
    headers = {}
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    out = {}
    while url:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            for e in json.load(resp):
                lfs = e.get("lfs") or {}
                if lfs.get("oid"):
                    out[e["path"]] = lfs["oid"]
            url = None
            for part in (resp.headers.get("Link") or "").split(","):
                if 'rel="next"' in part:
                    url = part[part.find("<") + 1 : part.find(">")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    files = sorted(
        os.path.relpath(os.path.join(d, n), args.model_dir)
        for d, _, names in os.walk(args.model_dir)
        for n in names
        if n.endswith(".safetensors")
    )
    if not files:
        print(f"verify_model_files: no *.safetensors under {args.model_dir}")
        return 0

    rev_file = os.path.join(args.model_dir, ".hf-revision")
    revision = "main"
    if os.path.exists(rev_file):
        with open(rev_file) as f:
            revision = f.read().strip() or "main"
    try:
        expected = hub_hashes(args.repo_id, revision)
    except (OSError, ValueError) as e:  # network/auth/rate limit, bad JSON
        print(f"verify_model_files: hub lookup failed ({e}); local hashes only")
        expected = {}

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        local = dict(
            zip(
                files,
                pool.map(
                    lambda f: sha256_file(
                        os.path.realpath(os.path.join(args.model_dir, f))
                    ),
                    files,
                ),
            )
        )
    seconds = time.time() - t0

    bad = []
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "model_sha256.tsv"), "w") as f:
        f.write(f"# repo={args.repo_id} revision={revision}\n")
        f.write("file\tbytes\tlocal_sha256\thub_sha256\tstatus\n")
        for name in files:
            want = expected.get(name, "")
            if not want:
                status = "unknown"
            elif want == local[name]:
                status = "ok"
            else:
                status = "MISMATCH"
            if status == "MISMATCH":
                bad.append(name)
            size = os.path.getsize(os.path.join(args.model_dir, name))
            f.write(f"{name}\t{size}\t{local[name]}\t{want or '-'}\t{status}\n")

    checked = sum(1 for n in files if n in expected)
    print(
        f"verify_model_files: {len(files)} files hashed in {seconds:.0f}s, "
        f"{checked} compared with {args.repo_id}@{revision[:12]}, "
        f"{len(bad)} mismatched"
    )
    for name in bad:
        print(
            f"::error title=Cached model file differs from the hub::"
            f"{args.model_dir}/{name} sha256 {local[name]} != {expected[name]}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
