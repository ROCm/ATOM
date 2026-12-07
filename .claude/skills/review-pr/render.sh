#!/usr/bin/env bash
# Substitute the placeholders in prompts/<template>.md with this run's actual values, to stdout.
#   VOTER=<name> render.sh refuter <WORK>   (a Step 7.7 reader, in its seat)
# The PR number is read from <WORK>/pr_meta.json, not typed by hand (hand entry errs).
set -euo pipefail
T="${1:?usage: render.sh <template> <WORK_DIR>}"
WORK="${2:?work dir}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="$(git -C "$HERE" rev-parse --show-toplevel)"
TPL="$HERE/prompts/$T.md"
[ -f "$TPL" ] || { echo "no such template: $TPL" >&2; ls "$HERE/prompts"/*.md >&2; exit 1; }
[ -s "$WORK/pr_meta.json" ] || { echo "missing $WORK/pr_meta.json -- run fetch.sh first" >&2; exit 1; }

# Substitution in python: no shell word-splitting of a value.
TPL="$TPL" WORK="$WORK" PROJ="$PROJ" python3 <<'PY'
import json,os,re,sys
W=os.environ['WORK']; P=os.environ['PROJ']
d=json.load(open(os.path.join(W,'pr_meta.json'),encoding='utf-8'))
vals={
 'PR':    str(d.get('number') or ''),
 'WORK':  W,
 'PROJ':  P,
 'SKILL': os.path.join(P,'.claude','skills','review-pr'),
 # The reader's seat name (SKILL.md Step 7.7).
 'VOTER': os.environ.get('VOTER', ''),
}
if not vals['PR']:    sys.exit('no PR number in pr_meta.json')
t=open(os.environ['TPL'],encoding='utf-8').read()
for k,v in vals.items(): t=t.replace('{{%s}}'%k, v)
un=sorted(set(re.findall(r'\{\{[A-Z]+\}\}', t)))
if un: print('warning: unsubstituted placeholders: '+' '.join(un), file=sys.stderr)
sys.stdout.write(t)
PY
