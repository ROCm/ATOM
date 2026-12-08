#!/usr/bin/env bash
# Substitute the placeholders in prompts/<template>.md with this run's actual values, to stdout.
#   render.sh refuter <WORK>/seats/<reader>   (a Step 7.7 reader, in its seat)
# The reader's name is its seat's, and the PR number is read from the seat's pr_meta.json:
# neither is typed by hand (hand entry errs).
set -euo pipefail
T="${1:?usage: render.sh refuter <WORK>/seats/<reader>}"
# `CDPATH=`: a relative name is the caller's directory, never one CDPATH finds.
WORK="$(CDPATH='' cd -- "${2:?usage: render.sh refuter <WORK>/seats/<reader>}" && pwd -P)"
[ "$(basename "$(dirname "$WORK")")" = seats ] || {
  echo "$WORK is not a seat: _panel.py seat makes one under <WORK>/seats/" >&2; exit 1; }
HERE="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TPL="$HERE/prompts/$T.md"
[ -f "$TPL" ] || { echo "no such template: $TPL" >&2; ls "$HERE/prompts"/*.md >&2; exit 1; }
[ -s "$WORK/pr_meta.json" ] || { echo "missing $WORK/pr_meta.json -- run fetch.sh first" >&2; exit 1; }

# Substitution in python: no shell word-splitting of a value. {{SKILL}} is this skill's
# own checkout, the code running; {{PROJ}} the repository under review, as fetch.sh
# recorded it (scope.json `root`), wherever the skill itself lives.
TPL="$TPL" WORK="$WORK" HERE="$HERE" python3 <<'PY'
import json,os,re,sys
W=os.environ['WORK']
d=json.load(open(os.path.join(W,'pr_meta.json'),encoding='utf-8'))
P=json.load(open(os.path.join(W,'scope.json'),encoding='utf-8')).get('root') or ''
if not P: sys.exit('no repository root in scope.json -- run fetch.sh first')
vals={
 'PR':    str(d.get('number') or ''),
 'WORK':  W,
 'PROJ':  P,
 'SKILL': os.environ['HERE'],
 # The reader's name, its seat directory's (SKILL.md Step 7.7).
 'VOTER': os.path.basename(W),
}
if not vals['PR']:    sys.exit('no PR number in pr_meta.json')
t=open(os.environ['TPL'],encoding='utf-8').read()
for k,v in vals.items(): t=t.replace('{{%s}}'%k, v)
un=sorted(set(re.findall(r'\{\{[A-Z]+\}\}', t)))
if un: print('warning: unsubstituted placeholders: '+' '.join(un), file=sys.stderr)
sys.stdout.write(t)
PY
