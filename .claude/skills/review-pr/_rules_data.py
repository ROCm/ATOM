# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's review rules as data, one record per rule id: the source rules.md is
rendered from (`triage.py render`) and `triage.py expand` looks a rule up in. Edit
a record here, then run `python3 triage.py render` and commit both; the selftest
lane's `triage.py rendered` fails on a rules.md that differs from its render.

PREAMBLE is rules.md's text before its first category; CATEGORIES each heading, the
text before its first rule (`intro`) and after its table (`outro`); RULES each
rule: `id`, `category` (a CATEGORIES key), `title` (its heading line after
`**<id> — `) and `body`, or for a housekeeping row `title`, `trigger` and `flag`.
"""

PREAMBLE = """\
# ATOM review rules

Rendered from `_rules_data.py` by `triage.py render`. Do not edit — edit the record there
and render; `triage.py rendered` (the selftest lane) fails on a copy that differs.

Rule bodies, injected into a review by `triage.py expand` according to the
families triage derived for the diff. They are NOT in SKILL.md: the median PR
needs a fraction of them, and shipping all of them into every review costs
attention that the derived subset is supposed to buy back.

A rule is either anchored on a real ATOM PR, or it says in its own body that it is
not. Seven bodies currently say so -- B1, D4, E3, G2, H1, H2 and T6 are carried from
aiter with no ATOM-native instance found despite a search, and A3 cites an unmerged
commit. They are kept as preventive rules and labelled, not quietly presented as
evidenced; deleting them is a separate decision from pretending they are cited.

The bar for ADDING one is unchanged and stricter: a merged ATOM fix of that exact
shape, or it does not go in. "Carried from aiter" is a description of history, never
a licence. One body entered short of it, and says so: J1 is an iron rule the user
decided on 2026-12-01, anchored on a real defect in merged ATOM code whose failure was
observed on ATOM's own suite, but whose fix was not yet merged when the rule was
written. Its body names the branch; when the fix lands, the citation is to be replaced
by the merged sha.

## Descent from `references/rule-catalog.md`

This file and the team's `references/rule-catalog.md` share an ancestor, which is
why the A-G sections and ids `A1-A3`, `B1-B6`, `C1-C3`, `D1-D9`, `E1-E3`, `F1`, `G1`
mean the same thing in both. The catalog is the human-facing authority; this file is
what `triage.py expand` injects. Where they differ, they differ on purpose, and the
two divergences are recorded here so neither reads as drift:

**This file carries 31 rules the catalog does not.** `A4 A5 B7 D10 D11 E4 F2 G2`
extend existing families; `H` (batch object invariants), `I` (stateful cache
invariants), `J` (process environment invariants), `K` (the repo's `REVIEW.md`
checklist) and `T` (Triton kernel review) are new families; `STEP4` is a pseudo-rule, a
step to perform rather than a defect shape; `N1-N6` are distilled
from `references/maintainer-lens.md` section 3 -- the maintainer's lens -- so a
reviewer reading the lens and a bot applying `N1-N6` are applying the same standard.
`HK1-HK7` are here too, as the Housekeeping table rather than numbered bodies.

**This file does not carry `P1-P5`.** The catalog's performance-evidence family was
removed here on evidence, not taste: none of the five had an ATOM citation, a
targeted search for each found no ATOM instance, and they were the only ids in
`UNREACHABLE_BY_DESIGN` whose section header claimed "always check" -- no evidence
AND no trigger. The asks themselves did not disappear: SKILL.md Step 3's "Performance
optimization" item asks the reviewer to read the PR's numbers (units, baseline, shapes)
and its tests directly. The full reasoning is at the end of this file.
**If an ATOM instance of any one of them turns up, re-add that one with its citation
-- not the family uncited.** Re-adding them wholesale from the catalog would undo a
decision that was made with a search behind it.

---

"""

CATEGORIES = [
    {
        "key": "STEP",
        "heading": "### STEP — Steps a diff makes mandatory",
        "intro": """\

""",
        "outro": "",
    },
    {
        "key": "K",
        "heading": "### K — REVIEW.md checklist",
        "intro": """\
_"Each line of the repo's REVIEW.md, with the place to look and what a hit means."_

These are the classes ATOM's reviews missed most, counted over the logged misses and
the findings asked of authors (the PR that added this family says how they were counted).
Text that lies, K1 and K2, is the #1 finding: the squash text and the docs, recipes and
comments a change makes false. Each item is a look you take and then READ: a `git grep`,
a CI log, a JUnit report. None of them is run as a test, and none is settled by a name.
The verdict names what you looked at (`K3 CLEAR -- git grep -n -w create_x $(cat
$WORK/base_head.txt): 2 callers, both updated in the diff`).

""",
        "outro": "",
    },
    {
        "key": "A",
        "heading": "### A — Coverage Gaps",
        "intro": """\
_"Fixed one path; the same bug lives in a sibling."_

""",
        "outro": "",
    },
    {
        "key": "B",
        "heading": "### B — Silent Bypass",
        "intro": """\
_"The code looks complete but certain inputs silently take the wrong path."_

""",
        "outro": "",
    },
    {
        "key": "C",
        "heading": "### C — Hardcoded Arch / Dtype Assumptions",
        "intro": """\
_"The constant is correct for gfx942/bf16; it silently breaks on gfx950 or fp8."_

""",
        "outro": "",
    },
    {
        "key": "D",
        "heading": "### D — Uninitialized / Boundary State",
        "intro": """\
_"The buffer is used before it's properly set up."_

_Rule numbers are aligned with aiter's D-section. D3 (hipblaslt tuning config) is aiter-only and does not apply to ATOM._

""",
        "outro": "",
    },
    {
        "key": "E",
        "heading": "### E — Cross-Repo Sync",
        "intro": """\
_"The change is incomplete without a matching update in another repo or file."_

""",
        "outro": "",
    },
    {
        "key": "F",
        "heading": "### F — Resource Duplication",
        "intro": """\
_"The change pins the same data twice without freeing the original."_

""",
        "outro": "",
    },
    {
        "key": "G",
        "heading": "### G — Multi-Stream Synchronization",
        "intro": """\
_"Written on stream A, consumed on stream B — no sync between them."_

**Derived (both G1 and G1b)** for every code change under `atom/`: the `stream-lifetime`
family is keyed on the path, not on the diff's text. A scan of added lines for stream API
calls missed G1's own citation, ATOM#1369, whose hazard is a bare tensor handoff with no
stream call in the diff at all. What to look for is below: a stream created or handed off
(`cuda.Stream(`, `.record_stream(`, `.wait_stream(`, `.set_stream(`, `.to(...,
non_blocking=True)`), or a tensor produced on one stream and consumed on another.

""",
        "outro": "",
    },
    {
        "key": "H",
        "heading": "### H — Batch Object Invariants",
        "intro": """\
_"`ScheduledBatch` is a snapshot, not a scratchpad."_

""",
        "outro": "",
    },
    {
        "key": "I",
        "heading": "### I — Stateful Cache Invariants",
        "intro": """\
_"The paged cache is content-addressed and shared; a per-request buffer beside it is neither."_

""",
        "outro": "",
    },
    {
        "key": "J",
        "heading": "### J — Process Environment Invariants",
        "intro": """\
_"The process environment is state every library in the process reads; product code borrows it and gives it back."_

""",
        "outro": "",
    },
    {
        "key": "P",
        "heading": "### P — ATOM Directory Contract",
        "intro": """\
_"A file in the wrong directory does not corrupt output. It is still the single most
frequent thing ATOM's lead reviewer actually comments on."_

Every rule below is `⚠️` or `📝`, **never `🔴`**, on purpose, and that is a property of the
whole family, not a per-rule judgment call to be revisited: a misplaced env var, a
model-specific branch in a common file, or a plugin symbol in native code does not compute a
wrong answer, read out of bounds, or fail silently the way A-through-I's 🔴 findings do. It
violates how ATOM is meant to be built — a structural convention `atom-patterns/SKILL.md`
already states — and several rules here enforce exactly what that skill already says rather
than something inferred from a bug. Nobody should "upgrade" one of these to `🔴` later: if a
finding under this header asserts a wrong computed value, it belongs in A-I, not here.

""",
        "outro": "",
    },
    {
        "key": "T",
        "heading": "### T — Triton Kernel Review",
        "intro": """\

Ported from aiter's own `.claude/skills/review-pr/rules.md`, graded individually rather
than flattened: aiter's own T1-T9 (plus its B2, which duplicates T1 under a second id) are
not all equally evidenced on ATOM, and this section says so per rule instead of porting
the whole family at the same confidence. T2 (mask with no `other=`) and T4 (AMD launch
knobs — `waves_per_eu`/`matrix_instr_nonkdim`/`kpack` — hardcoded ACROSS archs) are **not
ported**: T2 was never checked against ATOM (absence of a citation here is "not checked",
not "clean"), and T4 was checked and came back with zero hits for those three names in the
directories sampled for this assessment — "not found in sampled directories", not "absent
from ATOM". Neither claim should be read as more than it is.

**T5 ("accumulator precision loses tail-of-sum bits") was landed here, then removed.** It
had no ATOM citation from the start — carried from aiter and labeled uncited, same as T6
below — and P1's 26-PR distribution measurement (`p1-distribution.md`) found it fired 0/14
times across every Triton-gated PR in the sample, the same zero-fire result as T8 before
T8's trigger bug was found and fixed. Re-checked for real ATOM evidence before removal (a
fix commit for an fp16/bf16 accumulator losing tail-of-sum precision, or a review comment
naming that failure): none was found. A rule carried on the strength of "it fires in
aiter" with no ATOM instance to show for it, and that still fires on nothing after a real
measurement, cannot answer "which real ATOM change would this have caught" — so it was
dropped rather than kept as a line that reads as coverage but isn't. If an ATOM instance
of this defect turns up later, it should be re-added with that citation, not restored
uncited.

""",
        "outro": "",
    },
    {
        "key": "Performance",
        "heading": "### Performance Evidence (P1-P5) — landed here, then removed",
        "intro": """\

The whole family (perf-claim benchmark numbers, production shapes, reproducibility, TP/PP/DP/
DCP/EP split coverage, hidden recurring cost) had zero ATOM citations from the start — carried
in from a pre-pipeline checklist, not derived from any ATOM commit, PR, or review comment, and
a targeted search for each of the five (benchmark-numbers asks, toy-shape complaints, missing
repro info, TP-split shape bugs, hidden-setup-cost benchmarks) found no ATOM instance for any
of them. P1-P5 were also the only rule ids in `UNREACHABLE_BY_DESIGN` whose containing section
header claimed "always check" — i.e. doubly weak: no evidence AND no trigger, unlike D6/D8/D9,
which stay `UNREACHABLE_BY_DESIGN` on the strength of real cited evidence reached by another
route (a scanner, a fake-function diff). A rule with neither a citation nor a path to firing
is not a weaker version of a real rule, it is prose with nothing under it.

The underlying asks have not disappeared from the skill: SKILL.md Step 3's "Performance
optimization" item asks for "no units/baseline named," "shapes are all small," and similar
evidence to be read in the PR body and its tests and judged directly, without citing a rule id
that has no ATOM instance behind it. If an ATOM-evidenced instance of any of these five turns up
later, re-add the specific one with that citation — not the whole family uncited.

---

""",
        "outro": "",
    },
    {
        "key": "Housekeeping",
        "heading": "### Housekeeping (quick scan)",
        "intro": """\

| Check | Trigger | Flag |
|---|---|---|
""",
        "outro": """\


""",
    },
    {
        "key": "Refutation",
        "heading": "## Refutation",
        "intro": """\

Step 7.6 attacks each finding before it is reported. What to attack, in the order that has
actually killed things in the sibling aiter review skill's history (ATOM has not yet run this
skill long enough to have its own refutation incidents on record — these are borrowed, not
fabricated as ATOM's own):

1. **The premise.** aiter's sibling skill once reported most rows of a tuned-config table as
   unreachable, marked `[verified]`, reasoning about a padding chain — but the real lookup
   function tried the exact value first, so the rows were reachable and the finding was false.
   Ten seconds in the lookup function would have ended it. Read the code the claim depends on,
   not the code the claim is about.
2. **The tree you read.** A local worktree is not the merge target. Anchor line numbers with
   `git show <base>:<path>`; `base_head.txt` has the sha.
3. **Reachability.** Can the trigger you named actually occur, or does something upstream
   already prevent it — a caller that never passes that value, a guard added since, an arch
   gate?
4. **Suspicion versus defect.** "This looks wrong" is not a finding. If you cannot name
   inputs that produce a wrong result, it is a question, and 📝 is where questions go.
5. **Severity.** A 🔴 asserts a wrong result or a crash. Without a reachable triggering case
   it is ⚠️ at most.
6. **The Action.** The fix the finding asks for is checked like the finding: traced into the
   code that consumes it, under every value of the flags it touches. The most frequent
   reviewer error in ATOM's logged misses is a requested fix or wording that was itself
   wrong -- a remedy taken from a stale comment (ATOM#2616), an asked-for per-step flag the
   author threaded as a kwarg through every layer, about 0.3 µs a layer on eager.

Write the attempt into each surviving finding's `refutation`: what you opened and what it
said. Name a file, a symbol or a command: a refutation nobody can repeat is not one.

**This is the weaker of the two tiers, and aiter's numbers say how much weaker.** Across 200
PRs in four waves on the aiter sibling skill, Step 7.6 killed 260–280 candidates per 50 PRs
before they reached a card -- and 28% of what survived it was still killed by an independent
reader told the findings were false until defended. Refuting your own finding catches a
premise you never tested. It does not catch a conclusion you are committed to, and
instructing yourself more firmly is not a substitute for a reader who was never committed.
ATOM has not measured this on its own review history yet; treat the numbers above as aiter's
until ATOM has its own.

That is why Step 7.7 is a step and not a suggestion. Anthropic's code review runs several
finders and has verifiers vote, so that one reader's blind spot or bad day does not decide
a finding; here the counts are `ATOM_REVIEW_FINDERS` and `ATOM_REVIEW_VERIFIERS`, one each
until `evals/` shows the panel finds more without more false alarms. A finding is posted
on a majority of the verifier seats. A reader that does not finish abstains, and a finding
short of a majority either way is held back, never posted: an unrefuted finding with an
admission on the card read the same as a refuted one to everyone who skimmed it, and a
reader of the card cannot weigh an admission it does not see. `_panel.py` decides each
finding from the ballots and writes `verdict.json` and the card; the Panel line says who
voted and what was held back.

**A caveat that belongs next to that 28%:** it is the rate at which an adversary instructed
to assume falsity judged a finding dead. That adversary has not itself been audited, so the
number is an upper bound on the error rate, not a measurement of it. It says nothing about
false *clearance* -- reporting nothing when something is wrong. That number has never been
measured here at all.
""",
        "outro": "",
    },
]

RULES = [
    {
        "id": "STEP4",
        "category": "STEP",
        "title": "Full backbone assessment required**",
        "body": """\

Not a defect pattern: a pseudo-rule that says this diff touches a Tier 1
backbone file, so Step 4's assessment is mandatory rather than optional, and
`steps.json`'s `core_files` must carry an entry for every backbone file in the diff.

ATOM's Tier 1 is not an import chain -- there is no `import atom` to break.
It is "executes on every forward-pass request regardless of model"
(`model_runner.py`, `config.py`) or "base class for more than two production
model families" (`deepseek_v2.py` backs DSv2 / V3 / V3-0324 / Kimi, so a
change there reaches all four even when the PR says it is Kimi-only).

The reason must name what THIS PR changed. "core file, large blast radius" is
equally true of every PR ever opened against that file, and the corefiles
gate rejects it as UNANCHORED.

---

""",
    },
    {
        "id": "K1",
        "category": "K",
        "title": "The squash text says something false, or tells history** ⚠️",
        "body": """\
A squash merge writes the PR title and body to main (`gh api repos/ROCm/ATOM --jq
.squash_merge_commit_message` is `PR_BODY`). Read `pr_meta.json`'s title and body clause by
clause against the head: every claim (what changed, what is refused, what was measured,
"every"/"all"/"no change") true at head; no status or review-history prose ("CI pending",
"addressed review", "round 3", stale SHAs or commit counts); no `[skip ci]`; every PR it
calls pending still pending (`gh pr view <N> --json state`; in a replay GitHub answers as
of today, so that check is not made and the verdict says so).
A failure lands on main as its permanent description.
Real example: ATOM#3615 squashed a commit list with two `[skip ci]` subjects into main's
commit message, and main ran no CI on that commit.
→ `⚠️ PR body: "[quote]" is [false at head because file:line / history] — reword to "[proposal]"`

""",
    },
    {
        "id": "K2",
        "category": "K",
        "title": "Text outside the diff that the diff makes false** ⚠️ (📝 when it changes nothing a user does)",
        "body": """\
For every name, default, flag, env var, refusal or supported configuration the diff
changes or removes, run `git grep -n -w <name> <head>` over the whole tree -- `CLAUDE.md`,
`.claude/**`, `docs/`, `recipes/`, `README.md`, `atom/utils/envs.py`, and the comments and
docstrings of files the PR does not touch -- then READ every hit that is not code, and the
comment around every code hit. A sentence that is now false is the finding; one that only
mentions the name is not. A false default, refusal or remedy a user would follow is ⚠️.
→ `⚠️ [stale file]:[line] (outside this diff) says "[quote]", but [changed file]:[line] now [behaviour] — reword it to "[proposal]"`

""",
    },
    {
        "id": "K3",
        "category": "K",
        "title": "Callers on the base branch's current tip of what the PR changes** 🔴/⚠️",
        "body": """\
The PR's CI ran on a merge with its base as the base was then; the base has moved, and `git
merge-tree` is clean when nothing conflicts textually. For every def, method, field,
signature or name the diff removes or changes, run `git grep -n -w <name> $(cat
$WORK/base_head.txt)` (or grep `$WORK/merge-target/`, checked out there) -- the tip
`fetch.sh` read from the API and fetched, not the merge base and never `origin/main`: a
fork's `origin` is the fork, and a stacked PR's base is another branch. READ each call
site, Rust and tests included, and every place that builds the object. A caller the base
gained since the PR branched, still on the old shape, is the finding.
→ `🔴 [caller]:[line] on the base tip calls [name]([old shape]) but [changed file]:[line] makes it [new shape] — [failure] once merged; update the caller`

""",
    },
    {
        "id": "K4",
        "category": "K",
        "title": "A new guard, branch or wiring no CPU-lane test pins** ⚠️",
        "body": """\
For each condition the diff adds on a default path (a dispatch, refusal or `getattr`
default) and each argument a new call site forwards, name the test that FAILS without it:
in `tests/` but not `tests/plugin/` (`.github/scripts/run_unit_tests.sh` ignores it), not
behind a module-level `importorskip` of aiter/triton/flydsl, building its state through the
real constructor or handshake rather than setting a private field. For each field a new
guard reads, name the production line that writes it (`git grep -n '<field> =' <head>`);
none, or a constant in every build, means the guard is dead or decided at load.
→ `⚠️ [file]:[line] [guard] — no CPU-lane test fails without it; add one in [CPU-lane file] that goes through [real writer]`

""",
    },
    {
        "id": "K5",
        "category": "K",
        "title": "The evidence is for this head and ran** ⚠️",
        "body": """\
Read, do not run (and in a replay, not at all: GitHub answers as of today). For each
test the PR adds or relies on, open the `Pre Checkin` run at head: `gh run list -R ROCm/ATOM --workflow pre-checks.yaml --commit <headRefOid>` with the
full SHA from `pr_meta.json` (an abbreviated one matches nothing). List what that run
uploaded, `gh api repos/ROCm/ATOM/actions/runs/<id>/artifacts --jq '.artifacts[].name'`,
download the JUnit report among them (`gh run download <id> -R ROCm/ATOM -n <name>`;
`unit-test-report` holds every shard's XML on current runs and the one report on older
ones, which have no `unit-report-shard-N`), and confirm each new test case ran: present,
not `<skipped>`. A new test file must also pass alone and in any
order (no reliance on a module another test imported). For GPU numbers, accuracy runs
and benchmarks, check the SHA they name is the head, or that `git diff <their-sha>
<head>` does not touch the path they measure.
→ `⚠️ [test] did not run in [job] at [head] ([skip reason]) — load it under the CPU-lane stub so it runs`

""",
    },
    {
        "id": "K6",
        "category": "K",
        "title": "Host cost on the default path** ⚠️",
        "body": """\
List the functions the diff changes that run every step or every layer with the feature
off, and their call sites. Estimate the per-step total (per-call cost × calls per step,
per-layer work × layers): `references/maintainer-lens.md` §3.4 sets the bar (about 1 µs
per step) and the shapes that pass it -- per-call imports, `triton.cdiv` /
`next_power_of_2` on the host, kwargs dicts built per layer, capability queries asked
every step, an expensive gate term before a cheap one. Unmeasured, ask for one same-node
A/B rather than assert a cost.
Real example: ATOM#3723 ran `triton.cdiv` and `triton.next_power_of_2` on the host every
draft step, about 7 µs a step, found only in a later round.
→ `⚠️ [file]:[line] runs [work] every [step/layer] on the default path (~[x] µs/step) — decide it once at [init/bind]`

""",
    },
    {
        "id": "K7",
        "category": "K",
        "title": "Shared code gains one mode's, one model's or one flag's state** ⚠️",
        "body": """\
For each field or branch the diff adds to a shared class (engine, scheduler, runner,
block manager, IO processor, common layer, connector base), ask who reads it: `git grep
-n -w <field> <head>`. Read only by one opt-in mode, model or flag: it belongs in that
feature's module behind a generic hook (registry, strategy, admission list). Same for a
`getattr`/`hasattr` default only a test fake needs (`git grep -n <field> <head> --
tests`). (aiter probed or its dispatch rule copied is K9.)
→ `⚠️ [file]:[line] adds [field/branch] to shared [class] for [mode] only — move it to [module] behind [hook]`

""",
    },
    {
        "id": "K8",
        "category": "K",
        "title": "The bug is a class: every instance, every path that carries it** ⚠️",
        "body": """\
For each finding and each fix the PR makes, name the shape and find every instance: the
sibling functions and models (`git grep` by the operation, not only the name), every
subclass of a receiver type the PR calls a new method on, every backend, arch or
transport the new state or route reaches (P/D backends and offload tiers, MHA/MLA/GDN
families, gfx942 and gfx950). A fix that covers one of N sites is not fixed.
Real example: ATOM#3700 called a new method on the block pool; `UmbpBlockPool`, another
subclass, did not have it (the squash `578438eb66` adds `tests/test_umbp_block_pool.py`).
→ `⚠️ [shape] at [file]:[line] also at [site 2], [site 3] — fix every site`

""",
    },
    {
        "id": "K9",
        "category": "K",
        "title": "A model op takes the wrong path, or ATOM decides for aiter** 🔴/⚠️",
        "body": """\
For each gate the diff adds or changes in front of a kernel (arch, dtype, quant
format, topology, shape bound, env switch), list the configurations that reach it and
READ which kernel each one calls, on head and on the base tip: every arch and dtype the
function serves (gfx942 and gfx950, bf16 / fp8 / mxfp4), every TP/EP/DP layout. A
configuration sent to a kernel that does not serve it, or kept off one it should reach,
is the finding. `hasattr` / `getattr` / `inspect` / `try: import` on aiter, and a copy
of aiter's own dispatch rule, are findings too: ATOM calls aiter's entry and lets aiter
choose (`git grep -n -E 'hasattr\\(aiter|inspect\\.(signature|getfullargspec)' <head>`).
Real example: ATOM#3108 (`9113314b1`): ATOM's probe of aiter's `pa_decode` signature
read a keyword's new default as "this aiter predates the API" and sent every FlyDSL
paged decode to gluon, `ATOM_PA_FLYDSL=1` included.
→ `🔴 [file]:[line] sends [configuration] to [kernel] but [kernel] serves only [range] — gate on [condition] / call aiter's [entry] instead of probing it`

""",
    },
    {
        "id": "K10",
        "category": "K",
        "title": "A config value, env var or flag routes somewhere its name, doc or default does not say** ⚠️",
        "body": """\
For each config field, CLI flag or `ATOM_*` variable the diff adds or changes, READ its
definition (`atom/config.py`, `atom/utils/envs.py`, the argparse site), its row in
`docs/environment_variables.md` or `docs/configuration_guide.md`, and every reader
(`git grep -n -w <name> <head>`). The finding is a value that sends a user down a path
its name or doc does not say, a default that differs between the definition and the
doc, a reader that ignores the value on some path, or a value that changes behaviour
but not the compile-cache key (`Config.compute_hash`), so a restart reuses an artifact
built for another value.
Real example: ATOM#3072 (`16f37e760`): `--max-num-batched-tokens` sized buffers the
compiled graph checks, but `Config.compute_hash` left it out, so a restart that changed
only that flag reused the old artifact and failed its first warm-up forward
(`expected size 8192==16384`); ATOM#2566 and ATOM#2927 fixed the same class for the
speculative width and the HF architecture.
→ `⚠️ [file]:[line] [name]=[value] routes to [path], but its [doc/default/hash] says [other] — [make them agree]`

---

""",
    },
    {
        "id": "A1",
        "category": "A",
        "title": "Sibling function/kernel not fixed** ⚠️ (🔴 if Tier-1/2 backbone)",
        "body": """\
Fix changes address calc, bounds check, or data layout: scan same file for variants named `_opt`, `_prefill_opt`, `_decode`, `_v2`. The sibling is not always same-file: also scan plugin backend directories (`atom/plugin/vllm/`, `atom/plugin/sglang/`) for a copy of the same allocation/dispatch pattern.
Real example (aiter#3841): strided q_nope fix on decode kernel; `_prefill_opt` in same file had same bug.
Real example (ATOM#1091, `atom/model_ops/moe.py`, fixed `5663a664`): `expert_data` narrowed to actual shard size with remainder zeroed — a trailing partial rank (e.g. `tp=4, D=10`) no longer hits a `copy_()` shape mismatch; the same PR also removed a redundant `all_reduce` in `Mxfp4MoEMethod.apply` ("other `apply()` methods don't reduce internally... reduction now happens once") — a second, distinct defect (duplicate collective → silently wrong numeric result), single occurrence so far, worth checking for alongside the shard-remainder bug.
Real example (ATOM#2607, valarLip, `COMMENTED`): "Incomplete fix (same allocation pattern remains): `atom/models/glm5_next.py:748` — `Glm5NextIndexer.forward` (non-kpool branch) still calls `sparse_attn_indexer_impl` without `indexer_logits_ws`... `atom/plugin/vllm/attention/layer_sparse_mla.py:466` and the SGLang plugin... still allocate a `[num_decode_tokens, max_model_len]` fp32 plane per layer — the same unbounded pattern this PR chunks natively." Here the "sibling" is a cross-plugin-backend copy, not a same-file variant — confirms the backend-directory scan above.
→ `⚠️ same bug may exist in [variant] — check function family in this file`

""",
    },
    {
        "id": "A2",
        "category": "A",
        "title": "Change covers one model/GPU, shared path affects others** ⚠️",
        "body": """\
PR labeled "[MI308]" or "DSv4-only" but touches a backbone file shared with Kimi/DSv3/gfx950:
- Special: `deepseek_v2.py` is the base class for DSv2, DSv3, DSv3-0324, and Kimi — a "Kimi-only fix" here affects all four.
- If benchmark only shows one GPU arch, ask about the other.
Real example (ATOM#1498): "[MI308]" backbone change still affects gfx950 (MI355X).
→ `⚠️ [change] labeled [scope] but shared backbone [file] also affects [other models/archs]`

""",
    },
    {
        "id": "A3",
        "category": "A",
        "title": "Activation condition broader than validated scope** ⚠️",
        "body": """\
New dispatch enables kernel for model family X, tested only on subcase Y.
Real example (vLLM#16435): FusedMoE activated for wrong families → follow-up restrict PR needed.
Real example (ATOM, commit `4c7067735`, branch `mono-glm52-k3`, **not yet merged, no PR
opened** — caught by an automated Copilot review pass, not a human, and cited here only as
the fix): GLM-5.2's `config_refusal()` admitted a TP4/FP8 deployment on any arch, although the
kernel is built specifically for gfx950's LDS budget and the runner always asks for native
FP4 MFMA — the activation condition was broader than the validated scope, and an unsupported
arch reached compile/launch instead of being refused. Same shape as the vLLM citation above;
flagged here as real but unmerged evidence, not a landed/live-on-`main` instance.
→ `⚠️ activation condition enables [X] but only [Y] was tested`

""",
    },
    {
        "id": "A4",
        "category": "A",
        "title": "Distributed handshake or coordination invariant changes on one side only** ⚠️/🔴",
        "body": """\
A new per-connection config field (parallelism degree, block size, dtype, layout) is read on one side of a cross-process relationship — a P/D handshake, a KV-connector aggregator, a producer/consumer coordination predicate — without the matching update on the other side: the exchanged metadata, the merge/aggregation logic, or the assumption the other side's predicate relies on. The mismatch is never caught; a downstream index or control-flow decision silently goes wrong.
Trigger: diff adds/reads a new `self.<field>` on a connector/engine/producer side (`kv_transfer`, `disaggregation`, `mooncake`, or similar cross-process code) that feeds an index computation or a cross-process control predicate, without the corresponding field being added to the handshake message exchanged with the remote side, or to the aggregator that merges per-connector output.
Real example (ATOM#1994): yitingw1: "The handshake exchanges `tp_size`/`remote_pp_size` but never `hash_block_size`, so nothing catches a P/D pair with mismatched `decode_context_parallel_size`; since `num_computed_blocks` is computed on one side and used as a block-table index on the other, a mismatch here silently misaligns the slice." Author (Phi-C): "we can add this warning and fallback path here as you suggested." — caught in review.
Real example (ATOM#2000, yhl-amd, `COMMENTED`): "`MultiConnector.get_finished()` drops `connector_completions`. DSV4 reports SLOT/sidecar save success or failure through `KVConnectorOutput.connector_completions`, but the `MultiConnector` merge only collects recv/send/load/save fields. A sidecar completion entering a sub-connector therefore produces an empty `MultiConnector` output." Same shape, at the aggregator layer instead of the wire layer — also caught in review.
Real example (Revert ATOM#2315, `Revert "feat(kimi-k3): support P/D disaggregation (#2154)"`): "The producer now disables deferred output, but the DPA draft lockstep predicate still uses deferred output to exclude pipeline parallelism. Output-less producer prefill chunks skip draft collectives while idle DP peers enter them, hanging V4 DPA P/D requests." This one was **not** caught in review and needed a full revert — a reminder that this defect class is genuinely hard to catch from a single-file diff.
→ `⚠️/🔴 [field/invariant] changed on [side] but not matched on [other side] — a mismatch silently [misaligns index / hangs / drops output]`

""",
    },
    {
        "id": "A5",
        "category": "A",
        "title": "Routing/dispatch accounting state not threaded through every request path** 🔴",
        "body": """\
A value computed once at request dispatch — a load-tracking guard, a sticky affinity rank, any state a later scheduling decision reads — is applied on the non-streaming/happy-path branch but silently skipped or not re-derived on the streaming, error, or retry branch of the same dispatch function. The scheduler or router keeps making decisions off state that only half of its callers kept honest; nothing raises, the request completes, and load/affinity just drifts.
Trigger: a diff in `atom/mesh/src/` changes how a per-request guard, counter, or rank is constructed/propagated, and the construction is conditional on `is_stream` (or a similar streaming/error branch) rather than applying uniformly to every branch that can reach the same dispatch path.
Real example (ATOM#2351, `atom/mesh/src/routers/http_pd_router.rs`): the prefill/decode `WorkerLoadGuard`s were built only `(!context.is_stream).then(...)` — "Load tracking: streaming uses guards inside create_streaming_response" — but the streaming path's own guard construction had drifted, so a streaming request's worker load was never reserved/released the same way a non-streaming request's was; fixed by constructing both guards unconditionally and moving the drop point to the actual completion of each half (P drops its guard when its body is drained, not when D finishes).
Real example (ATOM#1886): "Preserve mesh-selected DP ranks across streaming and non-streaming request paths to maintain sticky affinity" — the DP rank chosen at routing time was forwarded through non-streaming chat paths but not the streaming ones, so `EngineCore` could not honor the sticky affinity the router had already decided on for a streaming request; same PR also found "deferred-output placeholders" missing before scheduler token replacement — same shape, a different piece of per-request state.
→ `🔴 [guard/rank/state] computed for [non-streaming/happy path] but not applied on [streaming/error path] in the same dispatch function — scheduling decisions elsewhere will silently read stale [load/affinity] state`

---

""",
    },
    {
        "id": "B1",
        "category": "B",
        "title": "Dispatch gate with unchecked parameter** 🔴",
        "body": """\
New `if/elif/else`: for each parameter gated off — is it **asserted** or **forwarded**?
Trigger params: `block_table`, `alibi_slopes`, `window_size`, `logits_soft_cap`, `dropout_p`.
Real example (aiter#3576): `block_table is not None` False-branch computed dense attention silently.
No ATOM-native instance found despite search — carried from aiter and labeled as such, the
same way H1/G2 mark their uncited rules; kept because the trigger (new dispatch gate on one
of five named params) matches B2/B6's well-evidenced siblings in the same `dispatch-change`
family closely enough to be a sound preventive check, not because an ATOM PR proves it.
→ `🔴 [param] silently ignored in [branch] — assert or forward`

""",
    },
    {
        "id": "B2",
        "category": "B",
        "title": "Decode/prefill phase classified by size proxy** ⚠️",
        "body": """\
Code checks `max_q`, `q.shape[0] == 1`, or `seq_len <= 1` to decide decode vs. prefill:
short prefill / chunked prefill with small `max_q` → misclassified as decode → wrong kernel path.
Use explicit phase flag from batch metadata (`is_prefill`, `attn_metadata.is_prefill`).
Real example (ATOM#1372): vLLM plugin used `max_q` heuristic; zejunchen: "short prefill wrongly treated as DECODE."
Real example (ATOM#2320, `atom/model_ops/fused_moe/mori_prepare_finalize.py`, fixed `7acd75755`): same shape outside attention — the MoRI all2all path picked its kernel/transport off `internode` inferred from `world_size <= 8` (a GPUs-per-node assumption, not a measurement); a 2-nodes×4-GPUs job reads as intra-node and selects kernels that assume P2P mappings across a boundary that has none. Fixed by routing `internode` through `all2all_manager.internode`, a real topology probe, instead of the size proxy — the removed comment says it plainly: "`internode` must come from a real topology probe. It used to be inferred from `world_size <= 8`." Confirms B2's defect shape (semantic state classified by a numeric threshold instead of an explicit flag/probe) is not attention-specific.
→ `⚠️ phase classified by [proxy] — chunked/short prefill may be misclassified`

""",
    },
    {
        "id": "B3",
        "category": "B",
        "title": "cudagraph capture compatibility** 🔴",
        "body": """\
New Python `if`/`else`/loop, dynamic shape computation (`tensor.item()`, `.tolist()`), or tensor allocation (`torch.empty`, `torch.zeros`) inside a cudagraph-captured region breaks capture — graph replays the original trace, any branching or dynamic allocation at replay time raises or silently corrupts.
Static changes are safe: constant arithmetic, dtype cast on an existing tensor, forwarding kwargs without branching.
Trigger: new control flow or allocation inside `model_runner.py` forward path, a model's `forward()` method, or any function decorated with cudagraph context. NOT a trigger: new fixed-shape kernel call with no branching.
Real example (ATOM#1321): root cause of cudagraph fix unclear — reviewer asked for explanation.
→ `🔴 [new if/allocation] inside cudagraph-captured region — explain why capture remains valid`

""",
    },
    {
        "id": "B4",
        "category": "B",
        "title": "Triton `tl.constexpr` safety check disabled without invariant proof** ⚠️",
        "body": """\
A `tl.constexpr` bool that gates a validity check (e.g., `CHECK_NEG_ONE_SENTINEL`, `CHECK_BOUNDS`) can be set `False` by a caller to skip the check. If the invariant the check enforces is not independently guaranteed on that path, illegal memory access or silent wrong values result.
Trigger: new `tl.constexpr` bool in a Triton kernel that disables a bounds/sentinel/validity check; PR comment says "X path can disable this" without documenting what guarantees the invariant holds on that path.
Real example (ATOM#1498): `CHECK_NEG_ONE_SENTINEL=False` disables -1 slot filter in paged prefill kernel; illegal access if any -1 slot appears without the check.
→ `⚠️ [constexpr] disables [check] — document which caller invariant guarantees no [invalid value] on that path`

""",
    },
    {
        "id": "B5",
        "category": "B",
        "title": "API propagation incompleteness** 🔴/⚠️",
        "body": """\
When an API surface changes in dimension X, all downstream receivers (Y) must be updated. Unhandled propagation silently falls through to wrong behavior (Z).

| Sub-type | X (what changed) | Y (downstream not updated) | Z (failure) | Sev |
|----------|-----------------|---------------------------|-------------|-----|
| param-discard | new param in signature | function body | value accepted but never used | ⚠️/🔴 |
| param-removed | param removed from signature | all call sites (subclasses/bridges if public) | TypeError at call time | 🔴 |
| attr-missing | new `getattr` attribute key | all call paths without the attr | silent zero/None fallback | ⚠️/🔴 |
| dispatch-silent | multi-backend fallback | caller logging | backend switch with no diagnostic | ⚠️ |
| rename | public symbol renamed | all importers (subclasses/bridges if public) | AttributeError at import/call time | 🔴 |

Severity (param-discard): 🔴 if param controls output correctness (`expert_mask`, `q_scale`, `expert_mapping`); ⚠️ for performance knobs or optional features with working defaults.
**Public/base-class scope:** if the changed symbol is a base-class method (`deepseek_v2.py` is the base for DSv2/V3/V3-0324/Kimi) or a signature read by a plugin bridge, param-removed and rename break all subclasses and bridges, not just same-file call sites — also apply E2 (plugin bridge sync).
Exception: method override where base class forces the signature but subclass legitimately ignores the param — flag as 📝 (structural discard, not a bug). E.g., `needs_independent_noise` structurally `del`-ed inside `ATOM_USE_TORCH_SAMPLER` override → 📝.
FP self-check (rename / param-removed): before firing, confirm the old symbol is NOT preserved by a compatibility shim added in the same PR — a same-named wrapper, an alias, or a backward-compat re-export. A rename/removal behind such a shim is backward-compatible — do not fire. (cf. aiter#4227: `get_mla_metadata_v1` renamed but a same-named wrapper preserved the symbol → not a break.)
Real examples (param-discard): `expert_mask` accepted but `# return None` commented out → TP expert-parallel callers silently routed wrong; `needs_independent_noise` dropped in `prefill_forward` — first token uses wrong sampling mode (ATOM#860).
Real example (attr-missing): `getattr(self.args,'n_shared_experts',0)` silent zero fallback — shared expert slots silently dropped from mapping with no warning if attribute absent (ATOM#1548).
→ `🔴/⚠️ [sub-type]: [what changed] — [downstream not updated] — [failure]`

""",
    },
    {
        "id": "B6",
        "category": "B",
        "title": "New dispatch value not handled by all paths, no warning** ⚠️/🔴",
        "body": """\
When a PR introduces a new routing value to a multi-way dispatch — a new dtype, a new arch string, a new layout flag, a new `getattr` attribute key — every reachable dispatch branch must either (a) handle it explicitly, (b) fall through to a documented safe default, or (c) assert/warn before the wrong branch is reached. Silent fallback to an incorrect behavior is a bug.
Severity: 🔴 if the wrong path produces incorrect output (wrong expert mapping, wrong kernel, wrong scale). ⚠️ if the wrong path is a safe-but-suboptimal default.
Exception: an upstream assert/raise/isinstance check that prevents the bad value from reaching the branch → not B6. A runtime assert that fires for the dangerous combo → not B6.
FP self-check: Is the uncovered branch actually reachable with the new value? Is there a caller contract preventing the bad combo?
Real examples: `getattr(self.args,'n_shared_experts',0)` silent zero fallback — shared expert slots silently dropped from mapping with no warning if attribute absent (ATOM#1548); `x_pad_to_multiple=256` kwarg added to fused AR+RMSNorm call before aiter PR merged — TypeError at dispatch for all callers (ATOM#841).
→ `🔴/⚠️ [new value/attribute] reaches [branch] which assumes [old behavior] — [what wrong thing happens] — add assert or explicit handling`

""",
    },
    {
        "id": "B7",
        "category": "B",
        "title": "Parallel linear layer constructed without `prefix=` takes the wrong quant path** 🔴",
        "body": """\
A `ColumnParallelLinear` / `RowParallelLinear` / `ReplicatedLinear` / `MergedColumnParallelLinear` / `QKVParallelLinear` built without a `prefix=` argument queries `get_layer_quant_config` with the empty string, which cannot match any entry in the checkpoint's `quantization_config.modules_to_not_convert` (or any per-layer override list keyed the same way). A layer the checkpoint ships in BF16 silently falls through to the global quant spec instead, builds with an uninitialized `weight_scale`, and the weight loader casts the BF16 tensor into the quant dtype slot. No crash — wrong numerics only, and only on the layers that needed the exclusion.
Derived for every PR changing product code under `atom/models/` or `atom/model_ops/` (triage reads the path, not the diff's text: a constructor call spans hunks, and another call's `prefix=` reads as its own). Check: every new/changed parallel-linear constructor call there passes `prefix=` — most often missing on a new or newly-wired auxiliary head (MTP/draft/entry-proj) where the main model's layers already pass `prefix` and the new one was copy-pasted without it.
ATOM's own `.claude/commands/add-model.md` states the mechanism directly: "For the exclusion to work, `ColumnParallelLinear` must receive the correct `prefix` argument so `get_layer_quant_config(prefix)` can match" — `prefix=""` → `get_layer_quant_config("")` → global FP8 config → BF16 weight cast to FP8 → zeros; `prefix` matching a `modules_to_not_convert` entry → BF16 preserved.
Real example (ATOM#755, fixed `954a66f8c`): Qwen3-Next MTP's `fc` was constructed via `ColumnParallelLinear` with no `prefix=`. `LinearBase` queried the empty string against `exclude_layers`, missed, fell back to the global FP8 spec, and built the layer with an uninitialized `weight_scale` — "the dtype-cast path... silently turned the bf16 weight into garbage FP8." Fixed by mirroring `qwen3_5_mtp.py:50`, which already passed `prefix` correctly. This was one of three independent root causes an ablation table in the same commit proves were all required: with it, MTP accept rate on Qwen3-Next-80B-A3B-Instruct-FP8/TP=4 went from 0.00% (0/11000) to 60.14% (4210/7000).
→ `🔴 [layer] constructed without prefix= — get_layer_quant_config("") cannot match modules_to_not_convert, [layer] silently takes the wrong quant path`

---

""",
    },
    {
        "id": "C1",
        "category": "C",
        "title": "Dtype hardcoded without checking actual tensor** ⚠️",
        "body": """\
Fixed `bf16`, `fp8_e8m0`, or similar in an attention backend, norm, or scale path that handles multiple configs.
FP self-check first: search the unchanged lines of this file for the same hardcoded dtype — if it already appears pre-existing on the same path, this is not a new violation (do not fire as new). Fire only when the hardcode is newly introduced, or the path newly handles more than one dtype/config.
Real examples: ATOM#1423 valarLip: "not always bf16"; ATOM#1458 valarLip: "hard code to fp8_e8m0?"
→ `⚠️ dtype hardcoded to [type] — should derive from actual tensor/config dtype`

""",
    },
    {
        "id": "C2",
        "category": "C",
        "title": "FP8 fnuz check uses arch name** ⚠️",
        "body": """\
`if "gfx942" in arch: treat_as_fnuz()` — wrong. Same arch can have both fn and fnuz tensors in flight (fnuz KV, fn Q).
Use `tensor.dtype == fp8_fnuz` to check IS fnuz. Gating CONVERSION by arch is OK.
Real example (aiter#4073): valarLip: "check _is_fnuz by tensor's DType instead of arch."
No ATOM-native instance of this exact mechanism found despite search. The closest ATOM hit,
PR#1793 (`fix(deepseek_v4): gfx942 dtype-dialect and MXFP4 swizzle fixes`), is adjacent, not a
match: it fixes a dtype-literal check missing one fnuz dialect, not an arch-string substituting
for a dtype check — cited here only as evidence that fn/fnuz dialect confusion is a real,
recurring defect class on ATOM, not as a direct instance of C2's specific anti-pattern. Carried
from aiter and labeled as such, same convention as H1/G2.
→ `⚠️ fnuz check uses arch name — use tensor.dtype comparison`

""",
    },
    {
        "id": "C3",
        "category": "C",
        "title": "New GPU arch string or arch-specific constant hardcoded in dispatch** ⚠️",
        "body": """\
**FP self-check first (do this before deciding to fire):** Search the unchanged lines of this file for the same arch string or constant value (e.g., `'gfx942'`, `576`). If it already appears on an unchanged line → **do not fire** (pre-existing style). Only proceed if it is genuinely new to this file.
Trigger (only after self-check passes): a new `+` line introduces an arch string literal in a dispatch condition (`if arch == 'gfx942':`, `'gfx950' in arch_str`), or a magic constant tied to a specific arch/model config (`576` for MLA kv_lora_rank+qk_rope_head_dim), rather than deriving from config or a named constant.
Also exempt: strings in comments, docstrings, or directory names; values imported from a central registry; arch strings used as **capability guards inside a model-specific or kernel-specific function** (not in the centralized dispatch layer) — e.g., `gfx_name.startswith("gfx1201")` inside `activation.py`'s `_detect_gfx1201()` function determines backend availability; that check belongs at the detection layer and does not trigger C3.
Real examples: hardcoded `576` in `_bind_kv_cache_to_modules()` instead of `kv_lora_rank + qk_rope_head_dim` — breaks any MLA variant where the sum ≠ 576 (ATOM#860 → fire C3); `'gfx942'` already in `attention_mla.py` and new `+` line extends same pattern (→ skip, pre-existing style); `gcnArchName.startswith("gfx1201")` in a dedicated `_detect_gfx1201()` helper (ATOM#749 → skip, capability guard).
→ `⚠️ new arch-specific [string/constant] hardcoded in dispatch — derive from config or named constant`

---

""",
    },
    {
        "id": "D1",
        "category": "D",
        "title": "Atomic reduction on uninitialized buffer** 🔴",
        "body": """\
`atomic_fmax(*ptr, val)` = `*ptr = max(*ptr, val)`. If `*ptr` is uninitialized (from `::empty()` / `torch.empty()`), garbage dominates the max → corrupted amax → corrupted FP8 descale → silent wrong quantization.
Trigger: ATOM code passes a freshly-allocated `torch.empty()` tensor to an aiter kernel that uses atomic reductions internally (e.g., `fused_qk_norm_rope_cache_pts_quant_shuffle` v_amax buffers); or any new allocation on the `torch.empty` path near a kernel that calls `atomic_fmax`.
Severity: 🔴 for atomic accumulation (atomic_fmax, atomicAdd) — garbage propagates into every output element. ⚠️ for partial-sum buffers where a zero-weight coefficient mathematically cancels the contribution (e.g., online softmax with empty batch: `exp(-inf) × garbage = 0`); still flag because `0.0 × NaN = NaN` on IEEE hardware if the allocator returns dirty pages.
Real example (aiter#4015): yzhou103: "AiterTensor::empty does not zero-initialize... garbage in v_amax silently corrupts descale."
Real example (ATOM, commit `1e0e51644`, **open PR#2357, not yet merged**): `init_aiter_topK_meta_data` allocates one process-wide buffer and initializes only the shared-expert columns; the `top_k` routed columns — which hold expert *ids* that `moe_sorting` and the scatter/reduce kernel use to index expert-sized storage — were left on `torch.empty`, so a row the routing kernel doesn't write in a given step reads whatever the allocator last left there: an out-of-range index, not just a wrong number. Fixed by zeroing the buffer. Same shape as the aiter citation, on ATOM's own MoE routing path.
→ `🔴 [buffer] passed to atomic kernel not zero-initialized — use torch.zeros not torch.empty`

**D2 ("new default path without rollback env-var") was landed here, then removed.** It had
no ATOM citation from the start — inherited from a pre-pipeline checklist with no PR or
commit behind it — and a targeted search (git log/PR search for a rollback-env-var
discussion, a reverted default, or a review comment asking for one) found no ATOM instance.
Unlike B1/C2/D4/E3 above, it does not clear the lower "sound preventive check borrowed from
a well-evidenced sibling family" bar either — it has no aiter citation and no sibling rule
with its own ATOM evidence to borrow plausibility from, just a one-line "is there an env var
to revert?" question with no concrete trigger shape. Dropped rather than kept as a label with
nothing under it. If an ATOM instance turns up later, re-add with that citation, not uncited.

""",
    },
    {
        "id": "D1b",
        "category": "D",
        "title": "Python-side UnboundLocalError from conditional assignment** 🔴",
        "body": """\
A variable is assigned inside an `if/elif` branch but referenced unconditionally after the block. Python does not detect this statically — `UnboundLocalError` or `NameError` fires only at runtime when the skipped branch is exercised. Silent in test environments that never hit the uninitialized path.
Trigger: new `if/elif` gate assigns a variable (`result = ...`) on some branches; a later line references it without a pre-block default. Check: is there a `var = None` or `var = default_val` before the if-block?
Exception: if there is a definitive `else` branch that also assigns the variable, or if the variable is only ever used inside the branch that assigns it.
Real example (ATOM#860): `needs_independent_noise` returned from `prepare_model()` tuple but assigned only in one branch of `prefill_forward` — other branch paths raised `NameError` when the sampler tried to use it.
→ `🔴 [var] assigned only inside [branch] but referenced unconditionally — add [var = default] before the if-block`

""",
    },
    {
        "id": "D4",
        "category": "D",
        "title": "Invariant reversal without citation** 🔴",
        "body": """\
A documented safety invariant is reversed: old comment says "must X because Y" → new code removes X claiming "X not needed" but no spec/asm/test is cited to prove Y no longer holds.
Trigger: `torch.zeros → torch.empty` where old comment mentions "must" / "required" / "read back as zero"; assert deletion without explanation; `.contiguous()` removal; zero-init removal with contradicting justification.
Real example (aiter#4043): old: "trailing pad must read back as zero for the asm reader, so zero-initialise it here" → new: "trailing pad is never read by the asm reader, so no zero-init is needed" — two comments directly contradict; PR cites no spec.
No ATOM-native instance found despite search — carried from aiter and labeled as such. Kept
preventively: the trigger (a removed/reversed safety comment with no replacement citation) is
the same class D1's own ATOM evidence shows actually happens on ATOM (an uninitialized-buffer
invariant silently dropped), just not yet caught in this exact "comment reversal" shape.
→ `🔴 [operation] reverses a documented safety invariant — cite the spec/asm/test proving new assumption is safe`

""",
    },
    {
        "id": "D5",
        "category": "D",
        "title": "Verbatim duplication across backbone files** ⚠️",
        "body": """\
The same fix is copy-pasted into 2+ Tier 1/2 backbone files with trivial name substitution (different variable names, identical algorithm and comments). AI code signature: changes look symmetric but each file's invariants may differ and were not independently verified.
Trigger: nearly identical `+` blocks appearing in two backbone files in the same PR diff; same formula / same comment structure / same magic constants, only variable names differ.
Real example (ATOM#1493): chunked indexer loop copy-pasted verbatim between `deepseek_v2.py` (num_rows, total_kv) and `deepseek_v4.py` (total_tokens, total_committed) — same `(budget_rows // 128) * 128` formula and same `bit_length() - 1` fallback, same block of comments.
→ `⚠️ identical algorithm in [file_a] and [file_b] — was correctness verified independently in each context, or copy-pasted?`

""",
    },
    {
        "id": "D6",
        "category": "D",
        "title": "Fake / meta function dtype or shape mismatch** 🔴",
        "body": """\
When a `gen_fake` / `_fake` / `abstract_impl` function is added or modified, its return tensor dtypes and shapes must match the real op exactly. torch.compile uses the fake to infer output types; a wrong dtype compiles cleanly but fails at runtime with a dtype mismatch or silently produces wrong values.
Trigger (1): diff contains a `_fake` / `gen_fake` function alongside the real op; compare each return tensor's dtype and shape against the real op's actual output.
Trigger (2): real op's return dtype or arity changes in the diff but no corresponding `_fake` / `gen_fake` change appears — the existing fake is now stale.
Real example (aiter#4110): `fused_allreduce_rmsnorm_quant_fake` returned `torch.empty_like(res_inp)` (bf16) as first element, but real op returns fp8 — wrong dtype for torch.compile's dtype checks.
Real example (ATOM, PR#119, merged, commit `c5fab3e49`): the DS FP4/FP8 fused-quant fake function's `transpose_scale` argument controls whether the returned scale tensor's shape is transposed against the real op; an earlier revision dropped the argument from the fake while the real op kept it, desyncing the fake's output shape from the real op's — commit message: "Added transpose_scale back to fp8 fake function." Older history of the same fix (commit `9dc331cb7`) sits on a separate PR#116 that was closed without merging; the content landed via PR#119 instead.
→ `🔴 [fake_fn] return [N] dtype is [X] but real op returns [Y] — torch.compile will assert or silently miscompute`

**D7 ("new torch.compile op without fake function") was landed here, then removed.** It had
no ATOM citation from the start and a targeted search (`register_fake`/`abstract_impl`/"no
fake"/"missing fake" across the full commit history) found zero matches — not even an
adjacent near-miss the way C2 and D6 had before D6 was evidenced. D6 above covers the
sibling defect (a fake function that exists but has *drifted* from the real op) with a real,
merged ATOM instance; D7's narrower claim — that a fake is missing *entirely* — has no ATOM
instance to show for it. Dropped rather than kept as a label with nothing under it. If an
ATOM instance turns up later, re-add with that citation, not uncited.

""",
    },
    {
        "id": "D8",
        "category": "D",
        "title": "Kernel call missing contiguous check** ⚠️",
        "body": """\
Python code calls a C++ / aiter kernel but doesn't assert `.is_contiguous()` or call `.contiguous()` on inputs that may arrive strided (slice of larger tensor, `.T`, output of non-contiguous `view()`). Kernel reads from wrong addresses — completely silent wrong result.
Trigger: new call to an aiter kernel or C-extension; check that non-trivially-shaped inputs are either asserted contiguous or made contiguous before the call.
Real example (ATOM#2371, review comment from xytpai, found via the closed-PR channel —
the PR itself was closed as superseded by #2431, not closed for this reason): *"The
wrapper validates the index tensors' device, shape, and dtype, but the kernel reads them
using `ptr + token_id`, which assumes contiguous storage. A non-contiguous view such as
`buffer[::2]` passes validation but produces incorrect output."* xytpai reproduced it on
GPU with logically identical index values — making only `src_token` non-contiguous
produced 1,056 mismatched output bytes, with no exception raised. D8's first ATOM-native
citation; until this, the rule had evidence from elsewhere (vendored prose) but no ATOM
instance of its own.
→ `⚠️ [tensor] passed to [kernel] without contiguous check — add .contiguous() or assert .is_contiguous()`

""",
    },
    {
        "id": "D9",
        "category": "D",
        "title": "INT32 overflow in GPU pointer arithmetic** 🔴 *(scanner-backed — read the scan output, not this prose)*",
        "body": """\

ATOM's best-evidenced rule (three independent production fixes below) is live: `fetch.sh`
runs `review-pr/scan_index_width.py` over the PR's Python files and writes its candidate list to
`$WORK/index_width_scan.txt` as part of Step 1 evidence, before the rule pass even starts.
The defect this rule names is an *absence* — no int64 widening before a stride multiply
that reaches pointer arithmetic — and detecting an absence on a diff hunk needs the index
variable's type traced through the expression, which a regex cannot do (an earlier
name-list trigger caught 0 of 3 known ATOM overflow fixes in a controlled run). The scanner
is an AST pass whose trigger is aiter's `scan_index_width.py`'s; it takes its files from
`scope.json` (git's list) and each file's added lines from its head and merge-base blobs, not
from diff text, and a file it cannot read or parse is listed NOT SCANNED. A multiplication is a
candidate when it feeds pointer/index arithmetic, at least one operand derives from a
non-`constexpr` kernel parameter (runtime-supplied — the only kind that can grow past
2^31), and no operand is 64-bit widened (counting widening on an earlier line, carried in
through a local name). Only sites on lines the PR adds are reported.

Python wrapper or model code computes a buffer offset or index in `int32` (or
`torch.int32`) when the product of dimensions can exceed 2^31 (~2 billion) at production
scale. Common patterns: `token_id * (num_heads * head_dim)` overflows at token_id > 16M
with H=32, D=128; `total_tokens * head_dim` overflows for long-context batches.

**The candidate list is already in context.** Work it: clear each candidate, and fire D9
only where you can name the production scale at which the product exceeds 2^31. If the
list is empty, say so rather than skipping the category silently. If the scan printed a
`NOT SCANNED` section, D9 cannot be cleared for those files — an empty candidate list that
excluded them is not evidence of absence.

Real example (ATOM#2565, fixed `3795338967f`): packed KV output offsets computed in int32
could exceed int32 for long cached batches — fixed by widening the stride multiply to
int64 before it reaches pointer arithmetic. Scanned clean post-fix (see below).
Real example (ATOM#2211, fixed `1580bf1af6a`): `address` wraps at `vocab*hidden >= 2^31`,
shipped NaN at gqa=16 before the int64 widening landed. Scanned clean post-fix.
Real example (ATOM#1460, fixed `7986573b10c`, `v4_kernels/inverse_rope.py`): same shape,
same fix. Scanned clean post-fix.
→ `🔴 [expr] in int32 — widen [token_id / total_tokens / seq_start] to int64 before multiplying by [stride]`

""",
    },
    {
        "id": "D10",
        "category": "D",
        "title": "Sentinel value collides with valid data** 🔴",
        "body": """\
A numeric sentinel (`-1`, `0`, `None`-as-0) is reused to mean "no limit / unset / unavailable" in a field that elsewhere holds a real count, offset, or limit. The collision is silent: the receiving code cannot tell "legitimately zero" from "not set."
Trigger: a new/changed line sets or compares a sentinel constant (`-1`, `0`) against a field whose name suggests a count/limit/offset/index/deadline (`max_tokens`, `limit`, `stop_at_idx`, `deadline`, `timeout`, `seq_num`, `budget`, `tier`), especially where the same field is read elsewhere as real data; or a function's return narrows away an `Optional[int]` in favor of returning `0`/`-1` for "no answer."
Real example (ATOM#2012): yitingw1 reproduced the hang independently — `max_tokens=0` → `stop_at_idx=-1` → the `if new_tokens` guard drops the terminal chunk → client blocks forever on `token_queue.get()`; the fix needed a second sentinel (`-2`) because `-1` was already load-bearing on the same path for the P/D `injected_t0` case. Fixed `9a70c95`, then `58ed37d3`.
Real example (ATOM#2046, `atom/model_ops/fused_moe_triton.py`): JiaoliangYu: "`limit=0` means the opposite here than it did on the old path, and it makes the whole MoE layer output exactly zero... `0.0` is taken as a real bound... No error, no assert."
Real example (ATOM#2305, `atom/kv_transfer/offload/chunked_scheduler.py`): yhl-amd: "`_MPLookupClient.lookup()` returns `0`, not `None`, when its poll deadline expires... this branch memoizes an MP timeout as a real tier miss." Confirmed + fixed `da8c39ea3`.
Real example (ATOM#1316, `atom/distributed/kv_events.py`): yitingw1: sequence numbers wrap into the reserved `REPLAY_DONE` sentinel value. Fixed `918f7dcf`.
→ `🔴 [field] reuses [sentinel] to mean "unset" but also holds real data on [path] — disambiguate with Optional or a distinct sentinel`

""",
    },
    {
        "id": "D11",
        "category": "D",
        "title": "Unbounded FlyDSL descriptor over a ragged/row-addressed extent** 🔴 *(read every buffer-resource call the PR adds or changes in the head tree: `rsrc()`, `create_buffer_resource*`, `make_buffer_tensor`, `ptr_buffer_resource`, and what bounds each)*",
        "body": """\

ATOM authors its own FlyDSL kernels under `atom/mono/` (plus the model-specific trees
`atom/models/{deepseek_v41,minimax_m3}/mono/`) — a surface discovered mid-project during
P1 mining, about five months old, never mined before. `atom/mono/device/ops.py` defines
`rsrc(addr, nbytes=None)`, wrapping `bo.create_buffer_resource_from_addr(addr,
num_records_bytes=nbytes)`: omitting `nbytes` yields an **unbounded** descriptor
(`num_records_bytes=None`), the same shape as aiter's `max_size=True` default — D9's
sibling mechanism for FlyDSL, see its docstring for the aiter-side citations this rule
is modeled on.

**This is not "every omitted bound."** The mining pass checked roughly eighteen other
`rsrc()` call sites in `atom/mono/` by hand (epoch/fence flags in `sync.py`, mailbox
slots in `step_begin.py`, fixed-width tables in `ops.py`) and found them fixed-extent
and safe by inspection — an unbounded descriptor over a table whose size never varies
at runtime is not a defect. The rule fires only when the addressed extent is **ragged
or row-addressed**: a per-token, per-candidate, or per-expert-row structure where a
computed offset can legitimately land outside one row and nothing bounds it from doing
so.

Real example (ATOM, fixed `e1e8cb034`, PR#2683, "fix(v41): bound mono candidate
prefetches without branching"): `atom/models/deepseek_v41/mono/kernels/index_score.py:352`
— `bo.buffer_load(rsrc(a["icand"]), ip.candidate_offset(t, ident), ...)` could, for a
FULL or padding row, compute an `ident` landing outside that token's candidate row;
inside an unbounded descriptor (`rsrc()` called with no `nbytes`), nothing caught it.
The fix clamps the offset in Python rather than bounding the descriptor — its own
comment: "clamp the speculative address, not the selected row" — adding `slot =
imin(imax(ident, 0) // BLOCK_ROWS, TOPK_BLOCKS - 1)`. Either fix shape clears D11: bound
the descriptor with an explicit `nbytes`, or clamp the computed row offset so it cannot
leave the row the descriptor covers.
→ `🔴 rsrc([tensor]) omits nbytes over a ragged/row-addressed extent — [computed offset] can land outside its row with nothing to catch it; bound the descriptor or clamp the offset`

*Gluon is a clean negative, not a rule.* `atom/model_ops/v4_kernels/paged_decode_gluon.py`
(218 lines, two `@gluon.jit` kernels) landed whole in `5f98bafd1` (PR#2377) as a perf
change, with zero subsequent commits, zero fix commits, zero review comments. No history
to mine, no rule to write — noted here so the next pass does not re-mine an empty surface.

---

""",
    },
    {
        "id": "E1",
        "category": "E",
        "title": "New aiter symbol or kwarg without linked aiter PR** ⚠️",
        "body": """\
New `from aiter import X`, new kwargs on aiter calls: PR links an aiter PR?
New kwargs may require an aiter version not yet released.
Real example (ATOM#1494): `emit_bf16=True` kwarg added → needed aiter PR first.
→ `⚠️ new aiter usage — corresponding aiter PR not mentioned`

""",
    },
    {
        "id": "E2",
        "category": "E",
        "title": "Plugin bridge not updated** ⚠️",
        "body": """\
PR changes KV layout, function signature, or data structure that `deepseek_v4_bridge.py` / `sglang_bridge.py` read directly.
Real example (ATOM#1423): paged-SWA layout changed; bridge still used old layout.
→ `⚠️ [structure] changed — plugin bridge sync needed`

""",
    },
    {
        "id": "E3",
        "category": "E",
        "title": "New param with backward-compatible default is dead code** 📝",
        "body": """\
New aiter param added with default that preserves old behavior: fix only activates when consumer passes non-default. Who updates the consumer?
Real example (aiter#3773): `max_seqlen=-1` — fix never activated until ATOM passed actual value.
No ATOM-native instance found despite search — carried from aiter and labeled as such. Kept
preventively in the same `plugin-bridge` family as E2, whose own ATOM evidence (#1423) shows
the general "consumer doesn't pick up an upstream change" failure mode is real on this
boundary; E3 covers the narrower default-param variant of it.
→ `📝 new API param needs consumer-side update to activate — follow-up tracked?`

""",
    },
    {
        "id": "E4",
        "category": "E",
        "title": "A production kernel or dispatch belongs in aiter, not ATOM** ⚠️",
        "body": """\
Found via the closed-unmerged-PR channel (ROCm/ATOM PRs closed, not merged, with a
stated technical reason), not the inline-comment corpus the rest of this file draws
from — the strongest cluster in that channel, well above the 1-citation bar. The
shape repeats: a contributor lands a self-contained production kernel or an
`ATOM_*` dispatch switch in ATOM, and the PR is later closed because the same
specialization already lives, or is decided to belong, in aiter — not because the
kernel itself was wrong. In every citation below, the kernel had already cleared
local correctness/perf review; the boundary violation was caught only by a
maintainer or author noticing the aiter PR existed, never by anything in the diff.
Real examples: ATOM#2465 (`atom/model_ops/triton_k3_grouped_topk.py` — closed,
"superseded by the AITER-native implementation... dispatches through the public
biased_grouped_topk / topk_gating APIs, so ATOM needs no production kernel copy");
ATOM#1104 (`atom/model_ops/mamba_ops/causal_conv1d.py` — closed, "superseded by
aiter #3803... future maintenance... will follow the aiter implementation as the
source of truth"); ATOM#2510 (new `ATOM_MHC_GLUON_POST_PRE` env-var — closed,
"migrate the switch on AITER side entirely"); ATOM#1593 (author's own close: "real
fix should be in aiter side"). ATOM#987 is the same boundary one layer up (a CI
job, not a kernel): closed as "wrong repo... the intent is a downstream CI check
in ROCm/aiter."
Derived for every product-code change under `atom/` (by path: whether a file holds a
kernel is in its text), but the finding is about **new** files only: ATOM has 116
existing Triton kernel files, and editing an existing, already-ATOM-resident kernel is
not the thing these closures are about. The trigger is a
**new** file (not a new function in an existing file) that is both self-contained
(no call into `aiter.<fn>`/`from aiter import`) and implements a kernel primitive,
OR a new `ATOM_*` env-var that switches between ATOM-side kernel variants for a
choice aiter itself could make.
→ `⚠️ new [file] implements a production kernel/dispatch with no aiter counterpart linked — confirm this doesn't duplicate (or belong in) aiter, per #2465/#1104/#2510/#1593`

---

""",
    },
    {
        "id": "F1",
        "category": "F",
        "title": "New weight variant alongside original** ⚠️",
        "body": """\
New `w13_weight_preshuffled` / `w_quantized` stored alongside `w13_weight`: both pinned simultaneously → double HBM.
For large MoE models (w13 = 7B+), OOM only at peak load — silent until prod.
Real example (ATOM#1469): valarLip: "this will make us pin double weight."
Check: is the original freed after the new variant is created?
→ `⚠️ [new_attr] alongside [original] — doubles HBM; is original freed?`

""",
    },
    {
        "id": "F2",
        "category": "F",
        "title": "Unbounded per-request/per-shape cache never evicted on the no-op path** ⚠️",
        "body": """\
A dict/set keyed by request id, sequence id, or tensor shape gets an entry on every call (or every success), but the matching cleanup only fires on a narrower event some calls never reach — short requests, error paths, or shapes that stop recurring leave the entry forever.
Trigger: a new `+` line adds to a dict/set (`.add(`, `.append(`, `.setdefault(`, `[key] =`) whose name suggests request/shape tracking (`awaiting`, `pending`, `in_flight`/`inflight`, `finished_*`, `*_cache`, `retained`, `deferred`), while the removal (`del`, `.discard(`, `.pop(`) is reachable only from a different, narrower branch than the one that adds the entry.
Real example (ATOM#2146): yhl-amd: "Do not retain finished IDs for requests that never issued a save — this adds every completed request to `_finished_awaiting_save`, but an ID is removed only if it later appears in `finished_saving`. Short requests with no aligned chunk... remain in this set for the lifetime of the worker."
Real example (ATOM#1316, `atom/distributed/kv_events.py`): yitingw1: replay ring buffer reuses `buffer_steps`, "adding a long-lived, count-based memory retention... retaining up to 10000 encoded payloads (including potentially large token_ids) for the lifetime of the publisher." Fixed with a dedicated, decoupled knob in `75792547`.
Real example (ATOM#1881, `atom/plugin/sglang/attention_backend/attention_gdn.py`): zovonoir: per-shape caches "can grow unbounded over time as `bs` varies" — same defect class.
→ `⚠️ [tracking_structure] grows on every call but is only cleared on [narrower path] — bound it or evict unconditionally`

---

""",
    },
    {
        "id": "G1",
        "category": "G",
        "title": "Missing HIP/CUDA stream synchronization** 🔴",
        "body": """\
HIP/CUDA streams execute concurrently by default. A tensor produced on stream A and consumed by a kernel on stream B without an explicit sync between them causes the consumer to read garbage — no crash, no error, silent wrong output.
Trigger: diff introduces a non-default `torch.cuda.Stream`, passes an explicit `stream=` argument to a kernel, or prepares weights/KV buffers on a side stream at model-load time that are later consumed during forward pass on the compute stream. Check: is there `stream.synchronize()`, `stream.wait_stream(other)`, `hipEventRecord` + `hipStreamWaitEvent`, or `torch.cuda.current_stream().wait_stream(other)` between the last write on stream A and the first read on stream B?
Real example (ATOM#1369, `atom/model_ops/moe.py:3515`): jpy794: "This fixes the use-after-free race for the tensor allocated in stream A and used in stream B. Without this fix the intermediate tensor could be reused by pytorch in the allocating stream before its real use by kernels in the other stream." (H2D/compute-side: allocated on one stream, consumed on another.)
Real example (ATOM#2654, `fix(mtp): keep side-stream D2H sources alive until the copy runs`): the same rule in the opposite direction — a D2H race. Commit body: "tokenIDProcessor copies the sampled ids... to the host on `async_copy_stream`. The sources are fresh default-stream allocations that the caller drops right after queuing the copy, so the caching allocator can hand their block to the next default-stream allocation before the side-stream copy has run... Under MTP the stale `num_bonus` becomes `num_accepted_tokens`, which the GDN conv update kernel adds to the conv-state offset unchecked: an illegal memory access." The same PR fixed the identical pattern a second and third time in the same commit (dspark ell D2H, output D2H) — three instances of the same mechanism before it was generalized.
A new `.record_stream(...)` call (a non-deterministic cross-stream handoff — correct only while the allocator's own polling is guaranteed to run before the tensor is freed) should be held to the same bar as a missing sync: prefer deterministic `wait_stream`/event-based sync whenever the free point is actually controllable, and expect the diff to say why `record_stream` was chosen instead. `atom/models/kimi_k3/model.py:681,689` already relies on `record_stream` for the TBO shared-expert output handoff between `alt` and `current` streams, and `atom/utils/tbo/ubatch_wrapper.py`'s `comm_stream`/`compute_stream` pair does the same — a new `record_stream` call elsewhere should explain why `wait_stream` could not be used. (pytorch `.agents/skills/cuda-streams/SKILL.md`, borrowed for this sharper criterion — no independent ATOM citation for the `record_stream`-vs-`wait_stream` choice specifically.)
→ `🔴 [tensor] written on [stream A] consumed on [stream B] without sync — add stream.wait_stream() or hipStreamWaitEvent`

""",
    },
    {
        "id": "G1b",
        "category": "G",
        "title": "Blocking queue.get() without timeout in production serving code** ⚠️",
        "body": """\
`queue.get()` without `timeout=` in a worker or service thread that depends on an external producer (decode loop, stream consumer, request handler). If the producer exits abnormally, the worker blocks forever — no crash, no log, hung process.
Trigger: `queue.get()` or `asyncio.Queue.get()` inside a `while True:` worker loop in production serving paths (entrypoints, engine loop, scheduler) without `timeout=` and without a corresponding `except queue.Empty` / `asyncio.TimeoutError` handler or a `done` flag.
Exception: test code, CLI tools, or one-shot scripts where a hang is detectable (CI timeout, interactive TTY).
Real example (ATOM#789): `loop.call_soon_threadsafe` routes incremental detokenizer state mutations to the event-loop thread — this is correct and is NOT a G1b violation.
→ `⚠️ [worker] blocks on queue.get() without timeout — add timeout= and handle Empty/TimeoutError to survive producer failure`

""",
    },
    {
        "id": "G2",
        "category": "G",
        "title": "Blocking CPU/GPU synchronization added to the decode loop** ⚠️",
        "body": """\
A new `.item()`, `.tolist()`, boolean-tensor indexing, or blocking `.to("cpu")` (no `non_blocking=True`) inside the model runner's forward path or a model's `forward()` forces the CPU to wait for the GPU queue to drain at that point, on every call. ATOM has no `VLLM_GPU_SYNC_CHECK`-equivalent env var (verified: no such flag in `atom/utils/envs.py`), so there is no automated gate for it; the runnable check is `torch.cuda.set_sync_debug_mode('error')` around the suspect region, which raises instead of silently stalling.
Trigger: a new `.item()`, `.tolist()`, or `.to("cpu")` without `non_blocking=True` added inside `atom/model_engine/model_runner.py` or a model's `forward()`.
Grounded in: `model_runner.py`'s `tokenIDProcessor` class (`send_to_cpu_async`/`recv_async_output`, ~line 206-298) already hand-manages `non_blocking=True` transfers for logprobs and rejected/bonus-token counts specifically to avoid forcing a sync — the hazard is real and already worked around ad hoc for existing code; a new unguarded `.item()`/`.tolist()` elsewhere in the same hot path defeats that work.
Source: vLLM `.agents/skills/pr-checklist/SKILL.md` §1.5 (sync-check); detection method from TensorRT-LLM `.claude/skills/perf-torch-sync-free/SKILL.md` (`torch.cuda.set_sync_debug_mode`). Borrowed, not ATOM-native — no ATOM PR citation yet for this specific rule.
→ `⚠️ [call] forces a CPU/GPU sync in [function] — confirm with torch.cuda.set_sync_debug_mode('error'), or move it off the hot path`

---

""",
    },
    {
        "id": "H1",
        "category": "H",
        "title": "ScheduledBatch mutated in place after capture** 🔴",
        "body": """\
`atom/model_engine/scheduler.py` docstrings `ScheduledBatch` as an "Immutable snapshot of sequences selected for a single forward pass," and `model_runner.py` holds `self.prev_batch: ScheduledBatch | None` across steps so a later step can inspect what an earlier one actually ran. An in-place mutation after capture (`.append()`/`.extend()`/`+=`/`-=`/`.add_()`/`.fill_()`/slice-assignment on a `batch.*` or `prev_batch.*` field) corrupts what `prev_batch` thinks it holds instead of producing a fresh value — the same failure mode sglang's own `ScheduledBatch` equivalent hit before it adopted an out-of-place-mutation rule.
Trigger: a diff calls `.append(`, `.extend(`, `.add_(`, `.fill_(`, or slice/index-assigns a field of a `batch` or `prev_batch` object, or does `batch.<field> +=`/`-=`, instead of rebinding to a new value.
Source: sglang `.claude/rules/schedule-batch-out-of-place-mutation.md`, adapted to ATOM's `ScheduledBatch`. Borrowed, not ATOM-native — no ATOM PR citation yet.
**Defect shape never found in a real PR.** This is a stronger statement than "no
ATOM PR citation yet" above: across two increments, nobody has produced a real ATOM diff,
open or closed, merged or not, with this shape (H1 is derived for every code change under
`atom/`, by path, so its appearing in a `rules=` line says nothing about the diff).
Re-searched: `gh search prs`/`gh search issues` for
"ScheduledBatch mutate"/"prev_batch mutated"/"immutable snapshot" (no relevant hits), and
grepped the full tree for `batch.<field>.append(`/`.extend(`/`.add_(`/`.fill_(`/`prev_batch.
<field> +=`/`-=` outside tests (one hit, `atom/plugin/register.py:1084`'s
`forward_batch.positions.add_(1)` — a different object, SGLang's own `ForwardBatch`, not
ATOM's `ScheduledBatch`, and outside this trigger's `batch`/`prev_batch` name scope
anyway). Kept derived rather than parked in `UNREACHABLE_BY_DESIGN` — the defect is
possible by design, just not yet seen — but do not read H1 appearing in a `rules=` line
as proof the rule has ever actually caught anything.
→ `🔴 [field] mutated in place on [batch/prev_batch] — rebind to a new value instead of mutating the captured snapshot`

""",
    },
    {
        "id": "H2",
        "category": "H",
        "title": "Batch-consuming entry points must treat ScheduledBatch as read-only** ⚠️",
        "body": """\
Pairs with H1: entry points that consume a `ScheduledBatch` (`prepare_model`, `get_token_locations`, and similar methods in `atom/model_engine/model_runner.py`) are expected to read from `batch` and return/thread a new value, not write back into the `batch` object they were handed — the same "init must stay pure" discipline sglang's `forward-batch-init-new-purity` rule encodes for its own forward-batch construction.
Trigger: a diff inside a batch-consuming method of `atom/model_engine/model_runner.py` (signature takes a `batch: ScheduledBatch` parameter) writes to a `batch.<field> = ...` field instead of returning a new value.
Source: sglang `.claude/rules/forward-batch-init-new-purity.md`, adapted to ATOM's `prepare_model`/`get_token_locations`. Borrowed, not ATOM-native — no ATOM PR citation yet.
→ `⚠️ [method] writes back into batch.[field] instead of returning a new value — keep batch-consuming entry points read-only`

---

""",
    },
    {
        "id": "I1",
        "category": "I",
        "title": "Per-request state buffer lives outside the content-addressed paged cache** 🔴",
        "body": """\
ATOM's paged KV cache is content-addressed and shared across requests — that invariant is what makes prefix caching safe: a cache hit means "this exact block of tokens was computed by someone, reuse it." A per-request state buffer that a stateful-attention or recurrent op keeps *beside* that cache instead of *inside* it — a sliding-window (SWA) ring indexed by `slot`/`pos % cache_size`, a GDN/mamba recurrent-state tensor keyed by request slot — is not content-addressed. A cross-request prefix-cache hit correctly reuses the shared KV blocks, but the attention op still reads the per-request ring/state at that slot, which belongs to whichever request last wrote it — stale, wrong, or simply someone else's history. Output silently corrupts; nothing raises, because the cache hit itself is legitimate and the bug is entirely in what gets read alongside it.
Trigger: a diff adds or changes a fixed per-request-slot state structure (a ring indexed by `slot`, a GDN/mamba recurrent-state tensor, a windowed KV buffer kept outside the block-table-addressed pool) in an attention backend or the model-engine's cache/state-tracking code, in a model that already supports prefix caching for its non-stateful (paged KV) portion. The fix shape is one of: fold the state into the content-addressed cache (checkpoint it, address it by the same block hash so a hit resumes it too), or pair every prefix-cache hit with an explicit state copy/restore so the resuming request gets its own state rather than whatever request last owned the slot.
Real example (ATOM issue #1417, "[Bug] DeepSeek-V4: prefix caching corrupts output on cross-request hit (SWA window read from stale per-request ring)", closed): DeepSeek-V4 kept SWA KV in a per-request ring (`swa_kv[slot, pos % cache_size]`) outside the content-addressed prefix cache. A cross-request hit replayed the compressed KV correctly but read the SWA window from whichever request last owned that ring slot, collapsing decode to empty/EOS. Disabling prefix caching (full recompute) hid the bug rather than fixing it.
Real example (fix PR #1423, "content-addressed paged SWA fixes prefix-cache corruption (#1417)", merged `081045f6a`): made SWA content-addressed via `block_tables`, the same way the compressed KV already was — either sharing the compressed physical pool (correctness fix, but shrinks `num_kvcache_blocks`) or a separate windowed SWA pool with its own free-list, content hash, and sliding-window freeing (kept: restores KV capacity while fixing correctness). Validated eager + CUDAGraph + MTP/spec paths, 0/3 repro collapses, dual-pool unit tests 40/40, no gsm8k regression.
Real example (follow-up PR #1573, "fix sglang/vllm plugin SWA after paged-SWA migration (#1417/#1423)", merged): the sglang/vllm plugin bridges had drifted from the new paged-SWA layout and needed a separate fix — the same invariant, a second consumer that had not yet caught up.
Independent confirmation: `docs/scheduling_kv_cache_guide.md` (~line 320) states the invariant on its own terms, with no reference to this bug: "Neither the GDN recurrent state nor the V4 compressor ring can be rebuilt from cached KV blocks — the cache holds the compressor's *output*, the state is its rolling *input* window. So for a stateful model a prefix-cache hit is only resumable at a boundary where some earlier request saved its state" — the `StateCache`/`resumable_hit`/`checkpoint` protocol the guide documents is the generalization ATOM built after #1417/#1423.
→ `🔴 [per-request state] lives outside the content-addressed cache — a cross-request prefix-cache hit reuses the shared KV but still reads stale [state] from [slot]; fold the state into the cache or pair the hit with an explicit state copy`

---

""",
    },
    {
        "id": "J1",
        "category": "J",
        "title": "product code leaves the process environment changed** 🔴 (iron rule)",
        "body": """\
Decided by the user on 2026-12-01, blocking: code under `atom/` must not leave the process environment different from how it found it. Scope: `atom/plugin/` is out of it. Plugin code runs inside a host engine's process (vLLM, SGLang), which ATOM does not own and has no entrypoint in; what such code does to that host's environment is the host's business, not ATOM's, so neither this rule's derivation nor `tests/test_process_env_rule.py` looks there. Three forms are allowed, and all live in `atom/process_env.py`:
1. `scoped_env(**values)` — sets the values on entry and restores the previous ones (absence included) on exit, around just the call into a library that reads only the environment: FlyDSL's `COMPILE_ONLY` / `FLYDSL_GPU_ARCH` at a compile, NCCL's `TORCH_NCCL_ASYNC_ERROR_HANDLING` at group build.
2. One entrypoint setup function per kind of process, called only from that process's entrypoint (the server's `main`, a spawned worker's entry function), for a library that reads the environment throughout the process's life: aiter's `AITER_*`, torch.distributed's `MASTER_ADDR` / `MASTER_PORT`.
3. One named exception, `set_compile_cache_dirs`, called only by `compiler_inferface.InductorAdaptor.initialize_cache`: the Inductor / Triton cache dirs are known only once a compile has hashed what it traced, and torch (2.9) takes them only from the environment (`torch._inductor.runtime.cache_dir_utils`, its compile workers' env, its Triton heuristics' `os.getenv`), so neither an entrypoint nor a scope can carry them. A new exception needs the same kind of evidence that no other interface exists; revisit this one when torch grows a config setting.
A child process gets its environment explicitly — `subprocess`'s `env=`, or for a multiprocessing `spawn` worker through the worker's arguments, applied by that worker's entrypoint setup; where the child reads the value as its interpreter starts, before any entrypoint of its own runs (the diffusion workers' `ATOM_LOG_LEVEL` in `atom/diffusion/engine/core_manager.py`, the API server's `LD_PRELOAD`), the spawn runs inside `scoped_env`, around just the spawn — never by otherwise changing this process before the spawn. Everything else is the defect, in any module other than `process_env.py`: `os.environ[...] = x`, `os.environ.setdefault` / `update` / `pop` / `clear`, `del os.environ[...]`, `os.putenv` / `os.unsetenv` — a hand-rolled save-and-restore around a call included: that is `scoped_env` written a second time, and it goes through `scoped_env`. Why 🔴 rather than a P-style convention: a leaked variable changes what an unrelated library computes later in the same process — another arch, another cache, another compile mode — far from the line that set it, and the failure moves with import and test order, so a serial run can pass because of the leak and a parallel one fail without it.
Derived for every PR changing product code under `atom/`, outside `atom/process_env.py` and `atom/plugin/` (triage reads the path, not the diff's text: a line-by-line scan read a write inside a string as a write and missed one after `//`). Check every added or changed line there that writes the environment — `os.environ[...] =` or any augmented assignment (`+=`, `|=`, ...), `os.environ |=`, `os.environ.setdefault(` / `.update(` / `.pop(` / `.popitem(` / `.clear(`, `del os.environ`, `os.putenv(` / `os.unsetenv(` — and a write through an alias (`env = os.environ`, `from os import environ`) the same; the tree's CPU test `tests/test_process_env_rule.py` enforces this rule on every module.
Real example (fix not merged yet — on branch `fix/env-writes-entrypoint-only`, no PR number or merged sha at the time of writing; replace this note with them when it lands): `atom/models/deepseek_v41/mono/hi_contract.py`'s `check()` did `os.environ.setdefault("ARCH", "gfx950")` and `os.environ.setdefault("FLYDSL_GPU_ARCH", "gfx950")` and never restored them (lines 52-53 on `origin/main` at `99c4d7da12`). In the unit suite, `test_deepseek_v41_mono_hi_contract` ran before `tests/test_minimax_m3_mono_build_key.py` and `tests/test_minimax_m3_mono_contract.py` in the same process; those two set only `ARCH`, so they passed serially only on the leaked `FLYDSL_GPU_ARCH`, and 34 of their cases failed once the suite ran under pytest-xdist in separate worker processes — found 2026-12-01 while splitting the Pre Checkin unit tests. A sweep of `origin/main` found 43 such writes under `atom/`; the 41 outside `atom/plugin/` are being moved to the two allowed forms on the same branch.
How this instance meets the bar at the top of this file: the defect is in merged ATOM code and its failure was observed on ATOM's own test suite, not carried from aiter or sglang. The "merged fix" half is not met yet, which is why the line above says so, as A3 does for its unmerged commit.
→ `🔴 [file]:[line] writes [VAR] into the process environment and leaves it changed — wrap just the library call in process_env.scoped_env(...), or move it into this process's entrypoint setup; a child gets it through env= or its spawn arguments`

---

""",
    },
    {
        "id": "N1",
        "category": "P",
        "title": "a new engine tunable is read from the environment instead of `atom/utils/envs.py`** ⚠️",
        "body": """\
`atom-patterns/SKILL.md`: "Authoritative list: `atom/utils/envs.py` (all `ATOM_*` defined as
lazy lambdas)." An `os.getenv("ATOM_...")` / `os.environ["ATOM_..."]` anywhere else bypasses
that registry — the var is settable in production but absent from the one file anyone would
grep to find out what it does or what it defaults to.
Trigger: an added `os.getenv` / `os.environ` read under `atom/{model_ops,model_engine,models,
spec_decode,mono}/`, for a variable that is not a well-known external one (`MASTER_*`, `CUDA_*`,
`GITHUB_*`, `AITER_*`, …). Keyed on **path, not on an `ATOM_` prefix**: the first version of this
rule required the name to start with `ATOM_` and so would not have fired on its own citation
below, whose variables were `MONO_*`. A tunable that misses the naming convention as well as the
registry is the worse case, not the excluded one. Measured on `main`: 141 reads live under
`atom/` outside `envs.py`, but only 40 are in engine code — the rest are benchmark and CI
harness scripts, where reading the environment directly is correct. Hence the path gate.
Real example (ATOM#2535, "feat(mono): GLM-5.2 and Kimi-K3 mono decode", follow-up fixed in
`35218f381`): `atom/models/glm52/mono/kernels/kernel.py` and `layout.py` read six scheduling
switches straight from `os.environ`. valarLip: "This... read[s] six undocumented scheduling
switches from `os.environ`... outside `atom/utils/envs.py`." gbyu-amd, confirming rather than
dismissing it: "the six `MONO_*` switches... stay readable from `os.environ` and absent from
`envs.py` and `docs/environment_variables.md`, so they are settable in production while being
undiscoverable there." Fixed by registering all six in `envs.py` with the same names and
defaults. The switches were named `MONO_*`, not `ATOM_MONO_*` — the review thread's concern
(registry bypass, undiscoverable default) is exactly P1's, but this rule's trigger, scoped to
the `ATOM_` prefix because that is the only prefix `envs.py` itself claims, is narrower than
what was actually flagged here.
→ `⚠️ [NAME] read via os.getenv/os.environ in [file] — move the definition into atom/utils/envs.py so it is discoverable`

""",
    },
    {
        "id": "N2",
        "category": "P",
        "title": "a new env switch leaves the new behaviour off by default** 📝",
        "body": """\
A flag that ships off by default ships code nobody runs until someone separately flips it and
re-validates. Not every off-by-default var is wrong — some need a staged rollout — so this is
a question the PR body should answer, not a defect to fix on sight.
Trigger: an added line in `atom/utils/envs.py` defining an `ATOM_*` entry whose default is
falsy (`"0"`, `False`, `None`, `""`).
Real example (ATOM#741, "[feat][breaking] Enable prefix caching by default", CLOSED): the PR
flips `enable_prefix_caching`'s default from `False` to `True` because the off-by-default
value had shipped a feature nobody ran by default — "aligning ATOM with every other major
serving runtime" — and had to add an explicit auto-disable fallback for the two MTP variants
that cannot support it. The PR itself was closed, not merged, but its own title and stated
motivation are exactly the question P2 asks a new off-by-default switch to answer up front.
→ `📝 [NAME] defaults off — why not on by default, or what's the plan to flip it?`

""",
    },
    {
        "id": "N3",
        "category": "P",
        "title": "model-specific logic added to a shared path** ⚠️",
        "body": """\
`atom/model_ops/`, `atom/model_engine/`, and `atom/spec_decode/` are common path: every model
that dispatches through them inherits whatever any one model's change does there. A branch
keyed to one model family belongs in that model's own file under `atom/models/`, not in the
shared layer.
Trigger: added lines under `atom/model_ops/`, `atom/model_engine/`, or `atom/spec_decode/`
containing a model-family token. Derived from `atom/models/`'s current file list (`ls
atom/models/`, checked 2026-10-30), not hardcoded from memory: `deepseek`, `eagle3`, `glm4`,
`glm5`, `glm52`, `gpt_oss`, `kimi`, `llama`, `mimo`, `minimax`, `mistral3`, `mixtral`, `qwen3`,
`qwen4`, `dspark`. Re-derive this list the same way rather than reuse it verbatim once
`atom/models/` grows a new family.
Real example (ATOM#2116, "perf: capture DeepSeek-V4 MTP step zero", OPEN,
`atom/spec_decode/eagle_proposer.py:102`): valarLip: **"this file is for common path!!"** — a
DeepSeek-V4-specific MTP step-zero change had landed inside `EagleProposer`, the shared
speculative-decoding proposer every MTP model dispatches through. Fixed in `f881de73` (not yet
on `main` as of this writing, since #2116 itself has not merged): the author moved the
DSv4-specific step-0 graph declaration, full-q staging, and decode-only eligibility checks into
a new, dedicated `DeepseekV4Proposer`, routed to it only from the factory for
`DeepseekV4MTPModel`, and left `EagleProposer` holding only the model-agnostic step-0 hooks and
the shared loop.
→ `⚠️ [model]-specific [logic] added to [shared file] — this file is common path for every model that dispatches through it; move this into the model's own file`

""",
    },
    {
        "id": "N4",
        "category": "P",
        "title": "the same change repeated once per model instead of once at the top** 📝",
        "body": """\
When a fix or feature needs the identical change copied into three or more model files, the
shared base layer usually already has (or should grow) the hook the change should have gone
through instead — the repetition is itself the signal, independent of whether any one copy is
individually correct.
Trigger: three or more files under `atom/models/` changed in one PR with the same shape of
addition. "Same shape" is read off the diff itself: near-identical statements across the
files, differing only in the receiver name or a literal (an attribute override, a constructor
kwarg, an identical conditional) — not merely "these files all changed." Where the shape
cannot be pinned down precisely, fall back to the file count alone and say so in the finding
rather than asserting a shape match that isn't there.
Real example (ATOM#126, "[1/N][feat] Make ATOM work with vLLM and SGLang", MERGED,
`atom/models/deepseek_v2.py`): valarLip: "can we find a better way... instead of modify all the
model files." zejunchen-zejun, agreeing and fixing: "I change the code here and hide the
attention selection logic into the base_attention file, as a result, there is no code changes
to all model files. The developers can construct the model and call `self.attn = Attention(...)`
like before."
Real example (ATOM#262, "[feat](gpt-oss): support gpt-oss for vllm plugin", MERGED,
`atom/models/gpt_oss.py`): valarLip: "let's overide this at top level maybe in loader.py
instead of every model..." wuhuikx, agreeing: "Then add a new model in OOT mode, we just need
to modify the regiter.py and wrapper.py in plugin folder, which will be much more clean."
PerryZhang01's fix, same thread: "moved it to base class" / "moved it to ATOMModelBase."
Real example (ATOM#401, "[plugin][oot] Add Kimi-K2.5 support", MERGED,
`atom/plugin/vllm/models/kimi_k25.py`): valarLip, the same question one layer down in the
plugin tree: "we have to do this for every new model?" zejunchen-zejun, independently on the
same PR: "Can we have a dict or set to store which model should be excluded for processing
config here? So that the new OOT multi-model will not frequently introduce code change here."
→ `📝 [change] repeated across [N] files under atom/models/ — does a shared hook (base class, loader, factory) belong here instead of one copy per model?`

""",
    },
    {
        "id": "N5",
        "category": "P",
        "title": "a vLLM or SGLang symbol introduced outside `atom/plugin/`** ⚠️",
        "body": """\
`atom-patterns/SKILL.md` assigns `atom/plugin/` to "vLLM/SGLang plugin adapters" specifically
so native ATOM code never has to know which serving framework, if any, it is running under. A
literal `vllm`/`sglang` reference or framework-specific branching landing in `atom/models/` or
`atom/model_ops/` reintroduces that coupling one file at a time.
Trigger: an added line referencing `vllm` or `sglang` (case-insensitive token) in a path under
`atom/models/` or `atom/model_ops/` — scoped to those two directories, not "anywhere outside
`atom/plugin/`", because that is where the cited instance actually landed and where
`atom-patterns`'s own model-file contract applies; `atom/config.py` and the entrypoints
already do legitimate framework detection (`is_plugin_mode()`, `is_vllm`) as part of the
dispatch layer itself, the same kind of exemption C3 carves out for a centralized detection
function.
Real example (ATOM#1910, "feat(k3): Kimi-K3 vLLM plugin vision + DSpark draft support", MERGED,
review-time path `atom/models/kimi_k3_dspark.py` — removed from the PR's final diff): a
`slot_mapping=None` parameter was added to `write_context_kv` in the shared model file to
serve vLLM-plugin-only behaviour. sajandhy, explaining the vLLM-specific need in that same
native file: "In the vLLM plugin, context KV is written from the speculator via
`precompute_and_store_context_kv(..., slot_mappings=...)`... vLLM builds those slots from
block tables." valarLip: "why can't plugin follow the same way?" By the version that merged,
this logic lives in `atom/plugin/vllm/models/kimi_k3.py`, not `atom/models/`.
Checked and dropped: PR #582 ("[Acc] remove flatten in dpsk fp4 by quantizing mla weights",
MERGED) was the other citation under consideration for this rule, but its entire diff sits
inside `atom/plugin/sglang/attention_backend/sgl_attention_mla.py` — it mimics vLLM's weight
layout to fix a performance regression, it does not place a vLLM/SGLang symbol outside
`atom/plugin/`. Not cited; #1910 alone carries this rule. Note also that #1910's own citation
is a vLLM-plugin-specific *kwarg* name (`slot_mapping`), not a literal `vllm`/`sglang` token —
the trigger above, which looks for the literal token, is narrower than the review comment that
motivates it.
→ `⚠️ [vllm/sglang reference] introduced in [file] under atom/models or atom/model_ops — framework-specific logic belongs in atom/plugin/, not the native path`

---

""",
    },
    {
        "id": "N6",
        "category": "P",
        "title": "a self-described workaround with no root cause named** ⚠️",
        "body": """\
The reviewer's standing objection to a special case is not that special cases are wrong, but
that the PR stops at the symptom. A comment that calls its own code a workaround, a hack, or
temporary is the author telling you where the real defect is — and the review's job is to ask
why it is not fixed there instead.
Derived for every product-code change: whether a change stops at the symptom is the
reviewer's question for any of them, and a comment saying so is only the case the author
admitted. Look for: an added comment calling the code a `workaround` / `work around` /
`temporar*` / `for now` / `hack` / `WAR` (measured over 40 merged PRs: 5% carry one), and
an unlabelled special case -- a branch on one model, shape or caller that patches where a
value goes wrong instead of where it is made.
Real example (ATOM#741, "[feat][breaking] Enable prefix caching by default", **CLOSED**).
valarLip, verbatim: "i would like to fix it instead of workaround for special cases..". The PR
was closed over exactly this, which is the strongest form the objection takes — not a change
request, a refusal of the approach.
This rule does not say the workaround is wrong. It says the card must carry the root cause and
the reason it is not being fixed here, so the reviewer decides that rather than inheriting it.
→ `⚠️ [FILE]:[LINE] describes itself as [WORD] — name the underlying defect and say why it
is handled here rather than at its source, or drop the wording if it is not actually temporary`

""",
    },
    {
        "id": "T1",
        "category": "T",
        "title": "Triton load/store without a bounds mask** ⚠️",
        "body": """\
aiter numbers this defect twice (its own T1 and B2 are the same check); ATOM already has
an unrelated B2 ("decode/prefill phase classified by size proxy"), so only "T1" is added
here to avoid an id collision. This is a **regression guard on currently-correct code**,
not a response to a known ATOM defect: `atom/model_ops/fla_ops/chunk_delta_h.py`'s tile
loads already carry `mask=`/`other=` throughout, and the handful of unmasked `tl.load`/
`tl.store` calls in that file are safe by construction — scalar, single-index loads with
no tile dimension to run past. The rule exists so a future edit that turns one of those
scalar loads into a tiled one doesn't lose the mask silently.
Trigger: `tl.load(`/`tl.store(` on a `+` line with no `mask=` kwarg, or a `tl.load(` with
`mask=` but no `other=`.
→ `⚠️ [call] has no bounds mask ([or: no other= fallback]) — confirm the index range cannot exceed the tensor, or add mask=/other=`

""",
    },
    {
        "id": "T3",
        "category": "T",
        "title": "Launch config (`num_warps`/`num_stages`) carried over unretuned** ⚠️",
        "body": """\
ATOM evidence: `atom/model_ops/v4_kernels/paged_decode.py`'s `_kernel_config()` (lines
105-133) picks `num_warps`/`num_stages` from an in-source heuristic ("without autotune",
per its own docstring) based on `block_h`, and every call site that launches off it
(lines 712, 787-788, 846-847) inherits that heuristic's choice rather than a per-shape
tuned value. That is exactly T3's shape: a launch knob set once by reasoning about one
shape family and carried forward, with no autotune sweep re-deriving it as new shapes
(block sizes, head counts) are added.
Trigger: `num_warps=`/`num_stages=`/`num_ctas=` set in added lines, inside a file that
also defines or calls a Triton kernel.
→ `⚠️ num_warps/num_stages set from [heuristic/literal] — confirm this was re-tuned for the new shape, not carried over from the shape it was picked for`

""",
    },
    {
        "id": "T8",
        "category": "T",
        "title": "Launch knob hardcoded in kernel source instead of the config system** ⚠️",
        "body": """\
ATOM evidence, same file: `paged_decode.py:896` hardcodes `num_warps=4` directly at a
Triton kernel call site, bypassing `_kernel_config()`'s own heuristic entirely for that
one launch. A literal at a call site is invisible to whatever tuning process the config
system represents — it will not be swept, and a later retune of the heuristic silently
stops applying to this one call.
Trigger: a `waves_per_eu=`/`matrix_instr_nonkdim=`/`kpack=`/`num_stages=`/`num_warps=`/
`num_ctas=` literal (not sourced from `config`/`cfg`/`tune`/`kwargs`/an uppercase constant),
a typed default (`num_warps: int = 4`) and a keyword split over lines included, in product
code: a literal in a JSON/CSV config is the config system working, a test pins a knob on
purpose, and `tl.range(..., num_stages=N)` is loop pipelining depth, not a launch knob.
→ `⚠️ [knob]=[value] hardcoded at [location] instead of read from config — move it to the tuned config, or justify why this call site is exempt`

""",
    },
    {
        "id": "T6",
        "category": "T",
        "title": "Grid / `program_id` axis disagreement** ⚠️",
        "body": """\
Carried from aiter **without an ATOM citation** — labeled as such, same as aiter marks
its own uncited rules, rather than silently presented as proven. The trigger shape
(`grid = lambda` or `tl.program_id`) fires throughout `fla_ops`/`v4_kernels`, but no ATOM
defect commit was found for this specific failure (a launch grid's axis order disagreeing
with the `tl.program_id(axis)` the kernel reads it back with — including a swizzled grid
where the swizzle axis and the `program_id` axis it's applied to don't agree).
Trigger: `grid = lambda` or `tl.program_id` on an added line.
→ `⚠️ program_id(axis=[n]) — confirm this matches the grid's own axis order (and the swizzle axis, if the grid is swizzled) — no ATOM instance found for this specific rule, carried from aiter`

---

""",
    },
    {
        "id": "HK1",
        "category": "Housekeeping",
        "title": "Temp script",
        "trigger": "A file the PR adds that reads as a one-off (a local run, a benchmark or probe script, scratch output)",
        "flag": "`⚠️ [file] looks temporary — remove before merge`",
    },
    {
        "id": "HK2",
        "category": "Housekeeping",
        "title": "Unrelated files",
        "trigger": "Files with no connection to PR purpose",
        "flag": "`⚠️ [file] appears unrelated`",
    },
    {
        "id": "HK3",
        "category": "Housekeeping",
        "title": "Bug fix without test",
        "trigger": "No regression test or repro script",
        "flag": "`📝 bug fix without test — how to prevent regression?`",
    },
    {
        "id": "HK4",
        "category": "Housekeeping",
        "title": "TODO/stub in new path",
        "trigger": "`# TODO`, `# FIXME`, `raise NotImplementedError`, lone `pass` on a `+` line inside a new branch",
        "flag": "`⚠️ [location] — incomplete implementation in new code path, will silently not execute on default path`",
    },
    {
        "id": "HK5",
        "category": "Housekeeping",
        "title": "Undocumented new env var",
        "trigger": '`os.environ.get("ATOM_...` or `os.environ.get("AITER_...` on a `+` line',
        "flag": "`📝 new env var [NAME] — register in atom/utils/envs.py AND document in README`",
    },
    {
        "id": "HK6",
        "category": "Housekeeping",
        "title": "Test reference dtype promotion",
        "trigger": "New test reference impl uses Python float literal (`1.0 + weight`, `0.5 * x.float()`) or explicit upcast (`.to(torch.float32)`, `.double()`) promoting to fp32 while kernel runs in bf16/fp8 — comparison calibrated against wrong-precision baseline",
        "flag": "`⚠️ reference [fn] promotes to fp32 — cast back to [kernel dtype] before comparison`",
    },
    {
        "id": "HK7",
        "category": "Housekeeping",
        "title": "New third-party dependency",
        "trigger": "New package in `requirements*.txt`, `setup.py`, `pyproject.toml`; or new top-level `import [pkg]` not already a project dep. Exception: ROCm system packages (`amdsmi`, `hip`, `rccl`) are intentionally not on PyPI — flag only if there is no `try/except ImportError` guard AND no comment explaining the ROCm-only dependency",
        "flag": "`📝 new dependency [pkg] — add to requirements, or add try/except ImportError with a comment for ROCm system packages`",
    },
]
