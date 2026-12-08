#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Substitute the placeholders in prompts/<template>.md with this run's actual values, to stdout.
#   render.sh finder  <WORK>/finder-<x>       (a finder, Steps 1-7.6, in its directory)
#   render.sh refuter <WORK>/seats/<reader>   (a Step 7.7 reader, in its seat)
# The finder's or reader's name is its directory's, and the PR number is read from
# {{WORK}}'s pr_meta.json (the run's, or the seat's copy): neither is typed by hand
# (hand entry errs).
set -euo pipefail
USAGE="usage: render.sh finder <WORK>/finder-<x> | render.sh refuter <WORK>/seats/<reader>"
T="${1:?$USAGE}"
# `CDPATH=`: a relative name is the caller's directory, never one CDPATH finds.
DIR="$(CDPATH='' cd -- "${2:?$USAGE}" && pwd -P)"
PARENT="$(dirname "$DIR")"
case "$T" in
  # A reader's {{WORK}} is its seat, which holds every fact it reads.
  refuter)
    [ "$(basename "$PARENT")" = seats ] || {
      echo "$DIR is not a seat: _panel.py seat makes one under <WORK>/seats/" >&2; exit 1; }
    WORK="$DIR" ;;
  # A finder's {{WORK}} is the run, the directory fetch.sh made and marked, and its
  # {{FINDER}} the directory fetch.sh made in it.
  finder)
    [ -f "$PARENT/review-pr.run" ] && [ ! -L "$PARENT/review-pr.run" ] || {
      echo "$DIR is not a finder directory: fetch.sh makes them in the run it marks" >&2
      exit 1; }
    WORK="$PARENT" ;;
  *) echo "$USAGE" >&2; exit 1 ;;
esac
HERE="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TPL="$HERE/prompts/$T.md"
[ -f "$TPL" ] || { echo "no such template: $TPL" >&2; exit 1; }
[ -s "$WORK/pr_meta.json" ] || { echo "missing $WORK/pr_meta.json -- run fetch.sh first" >&2; exit 1; }

# Substitution in python: no shell word-splitting of a value. {{SKILL}} is this skill's
# own checkout, the code running; {{PROJ}} the repository under review, as fetch.sh
# recorded it (scope.json `root`), wherever the skill itself lives.
TPL="$TPL" WORK="$WORK" DIR="$DIR" HERE="$HERE" python3 <<'PY'
import json,os,re,sys
W=os.environ['WORK']
d=json.load(open(os.path.join(W,'pr_meta.json'),encoding='utf-8'))
P=json.load(open(os.path.join(W,'scope.json'),encoding='utf-8')).get('root') or ''
if not P: sys.exit('no repository root in scope.json -- run fetch.sh first')
vals={
 'PR':     str(d.get('number') or ''),
 'WORK':   W,
 'PROJ':   P,
 'SKILL':  os.environ['HERE'],
 # The finder's directory, or the reader's seat (SKILL.md Step 0, Step 7.7).
 'FINDER': os.environ['DIR'],
 'VOTER':  os.path.basename(os.environ['DIR']),
}
if not vals['PR']:    sys.exit('no PR number in pr_meta.json')
t=open(os.environ['TPL'],encoding='utf-8').read()
for k,v in vals.items(): t=t.replace('{{%s}}'%k, v)
un=sorted(set(re.findall(r'\{\{[A-Z]+\}\}', t)))
if un: print('warning: unsubstituted placeholders: '+' '.join(un), file=sys.stderr)
sys.stdout.write(t)
PY
