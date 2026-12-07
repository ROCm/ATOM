#!/usr/bin/env bash
# Substitute the placeholders in prompts/<template>.md with this run's actual values, to stdout.
#   LENS=<lens> render.sh worker <WORK>     (a finder)
#   VOTER=<name> render.sh refuter <WORK>   (a verifier)
# PR number and title are read from <WORK>/pr_meta.json, not typed by hand (hand entry errs).
set -euo pipefail
T="${1:?usage: render.sh <template> <WORK_DIR>}"
WORK="${2:?work dir}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The project root the agent works in: this checkout, or a replay's own repository
# (run_one.sh passes REVIEW_PROJ).
PROJ="${REVIEW_PROJ:-$(git -C "$HERE" rev-parse --show-toplevel)}"
TPL="$HERE/prompts/$T.md"
[ -f "$TPL" ] || { echo "no such template: $TPL" >&2; ls "$HERE/prompts"/*.md >&2; exit 1; }
[ -s "$WORK/pr_meta.json" ] || { echo "missing $WORK/pr_meta.json -- run fetch.sh first" >&2; exit 1; }

# Substitution in python: shell word-splitting would shred a title with spaces.
TPL="$TPL" WORK="$WORK" PROJ="$PROJ" python3 <<'PY'
import json,os,re,sys
W=os.environ['WORK']; P=os.environ['PROJ']
d=json.load(open(os.path.join(W,'pr_meta.json'),encoding='utf-8'))
vals={
 'PR':    str(d.get('number') or ''),
 'TITLE': str(d.get('title') or '').replace('\n',' ').strip(),
 'WORK':  W,
 'PROJ':  P,
 'SKILL': os.path.join(P,'.claude','skills','review-pr'),
 # run_one.sh's panel: a finder's primary lens, a verifier's ballot name.
 'LENS':  os.environ.get('LENS', ''),
 'VOTER': os.environ.get('VOTER', ''),
}
if not vals['PR']:    sys.exit('no PR number in pr_meta.json')
if not vals['TITLE']: sys.exit('no title in pr_meta.json')
t=open(os.environ['TPL'],encoding='utf-8').read()
for k,v in vals.items(): t=t.replace('{{%s}}'%k, v)
un=sorted(set(re.findall(r'\{\{[A-Z]+\}\}', t)))
if un: print('warning: unsubstituted placeholders: '+' '.join(un), file=sys.stderr)
sys.stdout.write(t)
PY
