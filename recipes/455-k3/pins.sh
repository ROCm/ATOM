#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# pins.sh <container | image> [ATOM / aiter branch, default k3-455-dev]: record the code a container or image imports
# and check each commit upstream (455-k3-recipe.md, "When the image or the code changes"; LLM-Booster #877).
#   In the container: for atom / aiter / mori, the checkout Python actually imports (not a label, not whatever sits
#   in /app), its HEAD, branch and number of modified files (a dirty tree is a local change too: aiter's duplicate-
#   shape dedup rewrites tuned CSVs in place); flydsl / triton / torch versions; the image labels for comparison.
#   On the host: GitHub compare <branch>...<sha> per repo (mori against main): identical / behind = on the branch; diverged = on GitHub
#   but not on the branch (a PR head, a personal branch); 404 = not on GitHub at all (a local commit or bundle).
# Read-only. An image is started with --rm --network none and no GPU devices. Exit 1 if any pin is off the branch, or
# if ATOM or aiter is not a git checkout (mori may be an installed wheel: its version is printed). Exit 2 if the pins
# cannot be read or checked (no gh on the host, a GitHub API error).
set -uo pipefail
T=${1:?usage: pins.sh <container | image> [branch]}
BR=${2:-k3-455-dev}
GH=${GH:-gh}
command -v "$GH" > /dev/null || { echo "no $GH on the host: cannot check the pins upstream"; exit 2; }
# find_spec / metadata only: importing aiter would merge (and may dedup-rewrite) its tuned CSVs inside a live container
PY='import importlib.metadata as md, importlib.util as iu, json, os, subprocess
out = {}
for mod in ("atom", "aiter", "mori"):
    try:
        d = os.path.dirname(iu.find_spec(mod).origin)
    except Exception as e:
        out[mod] = {"error": repr(e)[:120]}; continue
    g = lambda *a: subprocess.run(["git", "--no-optional-locks", "-c", "safe.directory=*", "-C", d, *a], capture_output=True, text=True).stdout.strip()
    out[mod] = {"path": d, "head": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": len([l for l in g("status", "--porcelain", "--untracked-files=no").splitlines() if l]),
                "version": next((md.version(x) for x in md.packages_distributions().get(mod, [])), "?")}
for mod in ("flydsl", "triton", "torch"):
    try:
        out[mod] = {"version": md.version(mod), "path": os.path.dirname(iu.find_spec(mod).origin)}
    except Exception as e:
        out[mod] = {"error": repr(e)[:120]}
print("PINS " + json.dumps(out))'
# The Python the image's entrypoint would run: CI images activate /root/venv/atom-venv-<arch> (ARCH, default
# gfx1250); images without it use python3 on PATH
RUN='a=/root/venv/atom-venv-${ARCH:-gfx1250}/bin/activate; [ -f "$a" ] && . "$a"; echo "PY $(command -v python3)"; python3 -c "$PY"'
if docker inspect -f '{{.State.Running}}' "$T" 2> /dev/null | grep -q true; then
  raw=$(docker exec -w /tmp -e PY="$PY" -e ARCH="${ARCH:-}" "$T" bash -c "$RUN" 2> /dev/null)
  IMG=$(docker inspect -f '{{.Image}}' "$T")  # its own image: a tag may have moved since
elif docker container inspect "$T" > /dev/null 2>&1; then
  echo "container $T is not running"; exit 2
else
  raw=$(timeout 300 docker run --rm --network none -w /tmp -e PY="$PY" -e ARCH="${ARCH:-}" --entrypoint bash "$T" -c "$RUN" 2> /dev/null)
  IMG=$T
fi
json=$(sed -n 's/^PINS //p' <<< "$raw")
[ -n "$json" ] || { echo "cannot read the pins from $T"; exit 2; }
echo "== $T (image $IMG), $(sed -n 's/^PY //p' <<< "$raw")"
labels=$(docker image inspect -f '{{json .Config.Labels}}' "$IMG" 2> /dev/null || echo '{}')
python3 - "$json" "$labels" "$BR" "$GH" << 'EOF'
import json, subprocess, sys
pins, labels, br, gh = json.loads(sys.argv[1]), json.loads(sys.argv[2]) or {}, sys.argv[3], sys.argv[4]
repo = {"atom": ("ROCm/ATOM", br, "com.amd.atom.commit"), "aiter": ("ROCm/aiter", br, "com.amd.aiter.commit"),
        "mori": ("ROCm/mori", "main", "com.amd.mori.commit")}
bad = 0
for mod, (r, b, lab) in repo.items():
    p = pins[mod]
    if "error" in p:
        print(f"  FAIL {mod}: import failed {p['error']}"); bad = 1; continue
    sha = p["head"]
    if not sha:  # an installed package, not a git checkout: nothing to compare upstream
        ok = mod == "mori"
        print(f"  {'NOTE' if ok else 'FAIL'} {mod:5s} installed package {p['version']} at {p['path']}, no git checkout"
              + ("" if ok else ": cannot pin it"))
        bad |= not ok
        continue
    res = subprocess.run([gh, "api", f"repos/{r}/compare/{b}...{sha}", "--jq", ".status"], capture_output=True, text=True)
    if res.returncode and "404" not in res.stderr:  # not an answer about the commit: an error, not a FAIL
        print(f"  ERROR {mod}: gh api {r} compare failed: {res.stderr.strip()[:120]}")
        sys.exit(2)
    st = res.stdout.strip() or "404"
    on = st in ("identical", "behind")
    label = labels.get(lab, "")
    note = "" if not label or label == sha else f"; image label says {label[:10]}"
    print(f"  {'OK  ' if on and not p['dirty'] else 'FAIL'} {mod:5s} {sha[:10]} ({p['branch']}, {p['dirty']} modified files) "
          f"at {p['path']}: {r} {b}...{sha[:10]} = {st}{note}")
    bad |= (not on) or p["dirty"] > 0
for mod in ("flydsl", "triton", "torch"):
    p = pins[mod]
    label = labels.get(f"com.amd.{mod}.version", "")
    print(f"  NOTE {mod:6s} {p.get('version', p.get('error'))} at {p.get('path', '?')}" + (f"; label {label}" if label else ""))
print("PINS", "FAIL" if bad else "PASS")
sys.exit(bad)
EOF
