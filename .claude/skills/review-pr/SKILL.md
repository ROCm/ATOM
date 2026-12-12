---
name: review-pr
description: AI code review for ATOM PRs. ATOM consumes aiter kernels and integrates with vLLM/SGLang plugins. Reviews check perf claims, aiter cross-repo deps, model coverage, dispatch correctness, and AI-generated code patterns. Invoke with a PR number.
argument-hint: <PR number>
---

# ATOM PR Review

ATOM is a ROCm/AMD GPU kernel optimization layer (MI300X/MI355X) that:
- Consumes aiter ops (attention, MoE, GEMM, norm, quant)
- Integrates with vLLM and SGLang as a plugin/backend
- Provides custom MLA, sparse attention, TBO, and quantization fusion

A change here can break inference for all models using the affected kernel path.

---

## Step 0 — Fetch, once per review

Whoever starts the review runs this once, before any finder. The scripts need Python 3.10
or later as `python3`. `fetch.sh` runs from anywhere inside the repository (it moves to
the top level itself); the paths below are from the top level.

```bash
WORK=$(mktemp -d "${TMPDIR:-/tmp}/review-pr-XXXXXX")
REVIEW_WORK="$WORK" .claude/skills/review-pr/fetch.sh "$PR"   # writes into $WORK
```

**Two finders, each on its own.** Steps 1–7.6a are one finder's pass. The standard is two
independent finders: two sessions, each handed the same `$WORK` and its own directory,
`$WORK/finder-a` or `$WORK/finder-b`, writing only that one and never opening the other's.
One finder is allowed. A finder starts at Step 1 and never runs Step 0: `fetch.sh` made
both directories (`_panel.FINDERS`, the one list), each with its `steps.json` ready to
fill (`_panel.py skeleton`), and refuses a `$WORK` it already filled. Every command names
a finder or a seat by its name, never a path. Each finder is given only
`prompts/finder.md` as `render.sh finder "$WORK" finder-a` (or `finder-b`) renders it.
Below, `$FINDER` is your
own directory: the `card.json`, `steps.json` and `findings.jsonl` you write are
`$FINDER`'s, and it holds nothing else (a helper or a note goes under `${TMPDIR:-/tmp}`; `check`
and `union` refuse a finder directory holding any other file). When both have
exited, Step 8 merges them (`union`), independent readers vote (Step 7.7), and the gate
decides.

---

## Step 1 — Read

**Read `REVIEW.md` at the repo root first.** The code owners wrote it: what failure looks
like in each part of ATOM, how a finding is written, and which paths to skip. Rule
family K (`_rules_data.py`) turns each of its lines into a place to look; CLAUDE.md and `docs/` say how ATOM
works.

**The run's facts.** `fetch.sh` writes them into `$WORK` and, last, lists in
`artifacts.txt` every file it finds it wrote (`_panel.facts_of`, from what is there,
not a hand-kept list): a run without it is a fetch that did not finish, which no step
takes (a reader's seat holds copies, its own `artifacts.txt` naming them). No finder's
file is a fact. This list is the one description of what each holds:
- `pr.diff`: git's diff from the merge base to the head; `pr_meta.json`: GitHub's title,
  body, labels, files, top-level comments, state, base and head (`headRefOid`); the
  reviews are `reviews.jsonl`'s.
- `comments.txt`: every review, comment and inline comment with a body already on the PR, each whole
  and headed by its author's login and its GitHub id (`id=...`), a bot's like anyone's --
  the id a finding restating it cites in `raised_by` (Step 7.6a). `review_comments.json`: the inline comments as
  GitHub's REST API returned them; `reviews_graphql.json`: GitHub's GraphQL pages of the
  reviews, as returned; `reviews.jsonl`: those reviews, one row each as `_scope.py` maps
  them (`rows_from_graphql`), which the round is counted from.
- `pr_issue.json`, only when GitHub links an issue as closed by the PR: the failure it
  reports, which Step 6's root-cause question holds the fix against.
- `rules.txt`, `rules.json`, `rules_expanded.txt`: triage's rules for this diff (Step 5);
  `symbols.txt`: the PR's new imports, resolved in the merged tree; `validation_requirement.json`,
  `validation.txt`: whether the PR needs runtime evidence; `how_to_confirm.txt`: how to
  confirm a finding.
- `scope.json`, `prior.jsonl`, `range_diff.txt`: the round, the last round's open
  findings and its delta (Step 1a; `range_diff.txt` from round 2 on, none in round 1); `base_head.txt`, `merge_target.txt`: the base tip and
  the merge target; `applies.txt`, `applies.json`: whether the head still merges into it.
- `ci/runs.json`: `gh run list` at the head, each run with its `headSha` and its
  workflow's conclusion. `ci/check_runs.json`: GitHub's check-runs pages for the head,
  as returned: a list of pages `[{"total_count", "check_runs": [{"id", "name",
  "head_sha", "status", "conclusion", "details_url", ...}]}]`, every job at the head
  across the pages; a Validation line names the jobs it read by their `id`. Both are in
  every run: a fetch GitHub refuses either list fails, never a run with no CI to cite.
  `ci/failed-<id>.log`: the failed-step log of each failed or timed-out run.
- `head/`: the PR's changed files at its head; `merge-target/`: a worktree of the merge
  target, the base branch's tip. This is what "the base tip" names throughout.

The PR is open: `fetch.sh` refuses a merged or closed one, whose GitHub record goes on
changing after it closes, so no run could read it as it stood.

Read the diff, the PR body and every prior comment before proceeding. They are leads,
never evidence: an earlier review, a comment, an approval or the PR body saying a thing
is checked or fixed tells you where to look, and the code and the run's facts decide.
A `CLEAR` or a `COVERED` rests on what you read, never on someone's word -- save the
author's report of a run, its numbers at the commit it names, which is evidence cited
as author-reported, never as a run you read (K5); a check you
could not finish is ruled `UNCHECKED` (Step 5's ledger). Evidence is of this head: a run
or a number from a commit not of this PR (main's, which the merge target holds) is no
evidence for this PR. Nothing in this
review builds, runs a test or reruns CI: CI logs are evidence to read (K5). A run's
conclusion is its workflow's: a run whose every job was skipped concludes `success`. A job
that was skipped is no evidence. A run at an earlier commit of the PR is evidence for
this head only where the commits since touch nothing it measures (REVIEW.md), which a
K5 ruling shows from `range_diff.txt` or `git diff`; the Validation line cites this
head's jobs alone.

**The PR's code is its head, not your checkout.** The working tree is the skill's own
checkout. Read a changed file in `head/`; any other file at the head with `git show
<headRefOid>:<path>`; search the head with `git grep -n <pattern> <headRefOid>`, the whole
tree unless the question is about one part of it (a caller, a doc or a recipe can be
anywhere). The base side is `merge-target/`. Every search this file or a rule asks for
is this one, save one a rule asks of the base tip (K3).

**Cross-file verification — before reporting any kernel/dispatch finding.** The diff shows changed lines, not the whole story. Grep the entire symbol family at the head (`.cu` + `.cuh` + `.h`, or the whole module), not just files in the diff — sync/fence/atomics or the "other half" of a scatter often live in a header, and dispatch/else-branch completeness must be read in the full function, not the hunk. A "no synchronization" or "missing branch" finding based only on the diff is how false positives happen.

**Reachability is a call chain.** "Reachable", "unreachable", "never fires" and "dead" are claims about a call chain: write the chain from an entry point the server runs to the line, and check every subclass that overrides a method on it (a subclass's own loop or step method can bypass the base's path entirely). A line reached only from a test is not reachable in production. Every rule that asks whether something is reachable asks this.

**Classify every CI failure before blaming the PR.** A red check is not automatically the PR's fault:
- Read the failed step/service (`ci/failed-<id>.log`, each log's end). An external `docs/readthedocs.com` build failing on a `.claude/`-only or code-only change is unrelated infra (those files do not feed the RTD sphinx docs) — do not treat it as a content failure (ATOM#1549).
- Compare against main: if main's runs of the same job (GitHub's public API, `https://api.github.com/repos/ROCm/ATOM/actions/...`) fail in the same window, it is baseline/flaky, not a regression introduced here.
- A `ci/failed-<id>.log` that is gh's `failed to get run log: HTTP 410` (GitHub's Gone: the log expired) or `failed to get run log: log not found` (404: GitHub has no log for it) is a log GitHub no longer serves: on an old run the failure is months-stale and meaningless against today's main — it is unread, never quoted (below), and where a check needed it the finding asks for a rebase + fresh run. A run whose conclusion is `action_required` (awaiting a maintainer's approval) or `startup_failure` (it never started) has no jobs and so no log by design, and fetch.sh reads none: it is not run, naming its conclusion, never a failed fetch. Only a `failure` or `timed_out` run whose log is missing, or holds any other gh error text, is a fetch that failed: it is unread, never expired or green. Either is said in the `why` of the ruling that reads it (K5's): a run not run has no finished job for `validation` to cite (a `NOT RUN` `why` may name it), and a failed job cited there shows only GitHub's conclusion; where a check needed that run, Step 5's "A check the run cannot finish" makes it a finding.

---

## Step 1a — Depth and round

**Depth** is `rules.txt`'s `depth:` line (`_atom_triage.py depth`; a `.py` or `.sh` under
`.claude/` is code). Deep when the diff holds a product file that is Tier 1/2, FlyDSL or
under a kernel path, one `ast` finds importing triton or flydsl (or cannot parse), or one that is not
Python (C++, HIP, Rust, a shell script; a binary one named `binary, unread`) unless the
base's `.gitattributes` declares it `review-depth=data`; or when it adds over `_atom_triage.DEEP_ADDED` lines. Quick
only when no product file changes (prose, tests, build/CI only); Standard otherwise. Deep
reads every changed file whole, not its hunks.

**Round** is on the Scope line in `scope.json`. `_scope.py` counts it from the GraphQL
reviews (`reviews.jsonl`) of your own login alone (the account `gh` is logged in as,
the one Step 8 posts under; when `gh` cannot name it, `fetch.sh` stops) whose body
holds the hidden block's marker (`<!-- review-pr:`) or was edited: one more than the
`round` in the newest of them carrying a valid hidden block (1 when none does). No other
account's review, no pending one, and no unedited review of yours without the marker (a
reply in a thread, a plain approval), is a round or resets one. The last round's open findings are in
`prior.jsonl`, read from your newest review's block, each where it is now: a block's
lines are at the head it was posted on and the base tip it names, and `fetch.sh`
follows each through git's diff to this head and base tip (a rename, the lines above it
moved); one whose own line that diff changed, or whose file it deleted, or whose head is
gone, holds `"changed": true` -- re-read its defect there. One the last panel marked
wrong in a part holds that mark (`"wrong"`), for this round's readers to judge again. An edited card resets the round
wherever it is, the PR's head included. When your newest card is already at the PR's
head and its block is valid, `fetch.sh` stops: a second card at the same head would
count that round again, and drop the open findings that block carries (an LGTM card
carries none, and is refused for the count alone). Review again once the PR moves.
`fetch.sh` checks this when it runs, so two runs fetched before either card is posted
both post.
- Round 1, a round whose last reviewed head is gone, or one whose newest card's block
  is no valid one (corrupt, edited, or of a review-pr before blocks named their base
  tip; an edited review carries no block and is no round; the Scope line names the
  reason; review it at Deep): review the whole diff, and name each bug's class (K8) so
  the author fixes every instance in one round.
- Later rounds: review `range_diff.txt` (`git range-diff` from the last reviewed head,
  rebase-safe) and re-check each finding in `prior.jsonl` at head. `steps.json`'s
  `"priors"` gives every one of its ids a disposition -- `{"disposition": "fixed" |
  "still_open" | "withdrawn", "why"}`, `why` the evidence it is fixed or the reason it is
  withdrawn -- or `union` refuses it. It decides nothing and no reader sees it: the
  readers (Step 7.7) re-check each open finding themselves, and their majority keeps it
  open -- carried, listed apart, counted by its severity -- or closes it. Never refile one as a new finding (the readers
  mark a restatement `duplicate_of` its id, and it is carried, not posted twice) --
  save an inferred one you have now traced to its break: file that as a new verified
  finding, which the readers mark one with it, and which supersedes it (a verified
  finding never folds into an inferred one: the open one folds under it and stops
  being carried) -- and save one whose account is wrong (its `"wrong"` the last
  panel's mark, or a part you find wrong yourself: its line off, a detail of its
  problem, its Action): file the right account as a new finding, of its basis (at
  another file than the open one's, its `"via"` naming the open one's file, below),
  and the readers, marking the open one wrong and yours its duplicate, show yours in
  its place (Step 7.7). From round `_panel.ROUND_CAP`
  with a defect the last round carried at an Important severity still holding --
  under its own id, or under a finding of this round that supersedes it -- the card
  asks the author to reconsider the approach.
- Every round: a finding is in a file of the PR (round 1) or of the delta (later), or is
  refused -- unless it restates, or supersedes, an open finding of the last round at
  its file (or, whatever its class, at the file its `"via"` names): union lets it
  through, and the gate keeps it only where the readers join it to that one (still open or closed: a right restatement of one they close stands as
  its own), else it is off the card as outside the delta, whatever its severity --
  or unless it is Important old code of a file of the PR, outside the delta, that no
  earlier round raised, marked `"missed": true` (round 2 on: a restatement of an open
  finding is none, filed as above; one the readers join to an earlier round's is
  shown without the mark), or a K2, K3 or K8 site whose `"via"` names the
  file of the PR or delta that makes it wrong. The PR text is always in scope. A site
  outside them under any other rule is anchored at the changed line it follows from --
  the change that breaks a caller, the fix a sibling lacks -- naming the site.

---

## Step 2 — Semantic Understanding (answer before rules)

**Write the five answers into `$FINDER/steps.json`'s `"answers"`, keys `"Q1"` … `"Q5"`,
one line each.** `_panel.py union` will not take your findings without them.
(`steps.json` is there before you start, with every key
and entry `union` asks for, empty: fill each in place, and keep every key.)

**Q1 — What specifically changed computationally?**
Not "improves MLA" — which kernel path, what data flow, what formula?

**Q2 — Hardware + model scope: which arch(es), which model family/families?**
gfx942 / gfx950? DeepSeek V3 / V3-0324 / Kimi K2.5 / GPT-OSS / GLM? TP config?

**Q3 — Does this introduce or modify aiter op usage?**
New `from aiter import X`? New kwargs on existing aiter calls? Removed aiter calls?

**Q4 — Performance claim: what is the mechanism?**
Not "faster" — WHY? (fewer kernel launches, fused allreduce+norm, better tiling?)

**Q5 — Does the description explain WHY or only WHAT?**
"Enable ar+norm+quant fusion" = surface. "Eliminates 2 intermediate HBM round-trips between
allreduce, rmsnorm, and quant by calling the aiter fused kernel" = understanding.

---

## Step 3 — PR Type Classification

**The rule set this PR is adjudicated against is `$WORK/rules.txt`** (`triage.py
rules`). The rule ids this checklist names are a reading aid, not the derived set
(Step 7).

- [ ] **Performance optimization** → check for a benchmark number with units (ms, tokens/s,
  TFLOPS, %; accuracy tables and screenshots do not count), production shapes (not only
  M≤256 or a single token), reproduction info (test command, ROCm version, GPU, TP/PP/DP/
  DCP/EP config), and whether the timing window excludes a cost real users pay on every
  call or cold start (read them in the PR body and in the tests it adds)
- [ ] **New aiter op usage / aiter API change** → E1 (aiter dep), B5 (param added/removed/renamed propagation), B6 (new kwarg unhandled by all ATOM dispatch branches?), E3 (dead param)
- [ ] **API signature change** (param added / removed / renamed in an ATOM function or base class, default or return type changed) → B5 (propagation to all receivers), E1 (aiter dep if aiter-side), E2 (plugin bridge sync)
- [ ] **New constexpr / routing flag / new attribute key added** → B6 (do ALL dispatch branches handle the new value, or assert on it?); a new arch string literal?
- [ ] **Model integration** (`atom/models/*.py`) → A2 (shared backbone coverage), Step 4 risk
- [ ] **Dispatch logic change** → B1 (silent bypass), B2 (phase proxy), B6 (new value unhandled?), A3 (scope too broad)
- [ ] **cudagraph / capture path** → K11 (does every captured branch replay correctly?)
- [ ] **Plugin / vLLM / SGLang interface** → E2 (bridge sync)
- [ ] **Config / tuning** → A2 (other GPU archs), A3 (scope too broad)
- [ ] **Bug fix** → A1 (sibling variant), a regression test; root cause explained?
- [ ] **FP8 / quantization** → C1 (fnuz by dtype), C2 (dtype hardcoded)
- [ ] **Weight transform / new weight attr** → K6 (is the old copy freed, no double HBM pin?; K11 where it runs out of memory at an input you name)
- [ ] **Async / multi-stream / weight prep** → G1 (stream sync missing), G1b (blocking queue.get without timeout in serving code)
- [ ] **New if/elif dispatch with variable assignment** → K11 (is the variable bound on every path?)
- [ ] **New `@compile_ops` / `torch.library.custom_op`, or change to an op's return dtype/arity** → K11 (does the fake's dtype/shape match the real op?)
- [ ] **Kernel launcher / buffer-offset or index arithmetic (long-context or large-batch path)** → K11 (int32 overflow at production scale?)
- [ ] **New aiter / C-extension kernel call** → K11 (are its inputs contiguous?)
- [ ] **Removes or reverses a zero-init / assert / `.contiguous()` / documented invariant** → D4 (invariant reversal cited?)

---

## Step 4 — Backbone File Risk Assessment

**A file's tier is triage.py's, never yours.** `rules.txt` names each backbone file
of the diff on a `backbone: TIER1|TIER2 <path>` line, and `steps.json`'s
`"core_files"` already holds an entry for each of them (`_panel.py skeleton`). Fill
each entry's `"status": "COVERED"|"GAP"|"N/A"` and `"why": "<reason>"`; the `N/A`
answers "do findings for THIS tier apply", not "is this file backbone". With no
backbone file in the diff, `"core_files"` is `{}`. `union` requires every entry it
asked for and refuses any other. The `why` names what THIS PR changed in that file, and
what breaks if it is wrong (the backbone checks below): "core
file, large blast radius" is true of every PR ever opened against it and says nothing.
A status is your worksheet, never on the card: a `GAP` that matters is a finding (K4
for a guard no CPU-lane test pins, K5 for evidence the run lacks), which the readers
vote on.

**What the tiers mean.** Tier 1 runs on every forward pass whatever the model, or is a
base class of several model families (ATOM has no `import atom` chain to rank by).
Tier 2 implements an op or kernel shared across model families, where a correctness bug
silently gives every user of it wrong results. Everything else is Tier 3; a plugin bridge
(`atom/plugin/vllm/`, `sglang/`) is Tier 3 by blast radius, but its users see an API
break at once (the `plugin-bridge` family covers it). Triage's lists are `_atom_triage.py`'s
`TIER1` / `TIER2`, and the table below is them, row for row (a test keeps the two equal):
a row whose File column ends in `/` covers every file under it. A new file that belongs
on a tier goes into those lists and this table in the same PR, not into a reviewer's
judgement.

Backbone files ranked by git commit frequency (2025–2026) and blast radius:

| Tier | File | Git commits | Blast radius | Common failure mode |
|------|------|-------------|-------------|---------------------|
| **1** | `atom/model_engine/model_runner.py` | 158 | **ALL** inference — every forward pass | OOM, cudagraph break, wrong batch assembly |
| **1** | `atom/config.py` | 91 | All models — config drives dispatch | Wrong model config silently changes kernel path |
| **1** | `atom/models/deepseek_v2.py` | 68 | DSv2/V3/V3-0324/Kimi base class | Wrong MLA, OOM, accuracy drop for all DSv* |
| **2** | `atom/model_ops/moe.py` | 69 | All MoE models | Wrong expert routing, double weight pinning |
| **2** | `atom/model_engine/scheduler.py` | 68 | Request batching for all models | Stall, wrong decode/prefill split |
| **2** | `atom/model_ops/attention_mla.py` | 54 | All MLA attention paths | Wrong KV, accuracy drop, crash |
| **2** | `atom/model_ops/attentions/` | 396 | Attention backends shared by deepseek_v4, deepseek_v41, qwen4_exp | Wrong kernel, wrong dtype, wrong KV |
| **2** | `atom/model_ops/linear.py` | 49 | All linear layers (every model) | Wrong GEMM dispatch, wrong quant |
| **2** | `atom/model_ops/attention_mha.py` | 46 | All MHA models | Wrong attention output |
| **2** | `atom/model_ops/layernorm.py` | 32 | Norm + quant fusion path | Wrong scale, wrong dtype |
| **2** | `atom/models/deepseek_v4/` | 115 | DSv4 backbone (package; replaces the dead `deepseek_v4.py` row) | Wrong sparse MLA, SWA layout break |
| **2** | `atom/models/deepseek_v41/` | 165 | DSv4.1 backbone — single model family, carried at Tier 2 on the same high-churn/high-blast-radius basis as deepseek_v4/ above, not a strict Q3 shared-op fit | Wrong sparse MLA, wrong mono-decode plan |
| **2** | `atom/model_ops/v4_kernels/` | 138 | Kernels shared by deepseek_v4, deepseek_v41, deepseek_v4_dspark | Wrong paged/indexer math for all v4-lineage models |


**Tier-1 special rule**: When `model_runner.py` or `config.py` is touched, ask: does the change
interact with cudagraph capture? Any new Python control flow, dynamic tensor allocation, or
attribute lookup inside the captured region will silently break cudagraph.

**`deepseek_v2.py` special rule**: Base class for DSv2, DSv3, DSv3-0324, and Kimi.
A bug here affects all four model families even if the PR says "Kimi-only fix".
Check: is the changed method overridden in subclasses? If not, all variants are affected.

**Mandatory backbone checks — must be answered before writing the verdict:**

For **Tier 1** files (model_runner, config, deepseek_v2):
- [ ] List every function/method changed. Grep for callers at the head: `git grep -n '<name>(' <headRefOid>` (a caller may be a plugin, a test or a script). Trace each caller not mentioned in the PR: one the change breaks is a finding under its class (Step 7), placed as Step 1a says.
- [ ] For `deepseek_v2.py`: run `git grep -n 'def <changed_method>' <headRefOid> -- atom/models/` — does any subclass override it differently? If not overridden → all DSv2/V3/V3-0324/Kimi are affected.
- [ ] Is there an integration test (full forward pass, not unit test alone) exercising this path after the change? If not, say so in your `Q7.5` answer (Step 7): no rule names a missing full-forward-pass test (K4 names a guard no CPU-lane test pins).
- [ ] State explicitly, in that file's `core_files` entry: if this change is wrong, what breaks? (crash / silent wrong value / OOM / cudagraph break) and how would it be detected?

For **Tier 2** files (every Tier 2 row of the table above: moe, scheduler, attention_mla, attentions/, linear, attention_mha, layernorm, deepseek_v4/, deepseek_v41/, v4_kernels/):
- [ ] Which model families use this op/file? List them. Is at least one from each family tested?
- [ ] Are production shapes covered? (TP=4, TP=8, decode single-token, prefill ISL≥4096)
- [ ] Does the change affect the FP8 path, the BF16 path, or both? If both, are both tested?

**AI code red flag — verbatim duplication across backbone files:** If the same algorithmic block appears in 2+ backbone files with only variable names changed (same formula, same comments, same structure), ask: was each file's invariant verified independently, or was the fix copy-pasted? See `rule-catalog.md`'s D5.

---

## Step 5 — Rule Checklist

Six failure categories to look through, in order, beside every rule `rules.txt` derives (a category is no class: Step 7). Severity: 🔴 block / ⚠️ should fix / 📝 note, ranked by "Severity", Step 7.6a.

**🔴 gate — before firing any 🔴, write down the concrete input that triggers it.** Name the specific shape / scale / dtype / arch / value that makes the finding fire (e.g. "at `token_id` > 16M with H=32, D=128 the int32 product exceeds 2^31", or "when the new attribute is absent the `getattr` default silently drops shared-expert slots"). If you cannot state a concrete triggering case, it is no 🔴 — **rank it by "Severity" (Step 7.6a): ⚠️ where the break is shown at its place, else no finding until it is traced (rule 2 there).** A 🔴 that reads as a definite blocker but names no demonstrable triggering input is exactly how a false positive lands on a maintainer's PR. This gate applies to every rule in `rules_expanded.txt` — including those whose own text omits an explicit FP self-check (e.g. `rule-catalog.md`'s D9, int32 offset overflow): the same index expression is safe in a capped/small-batch path and unsafe only at a scale you must actually exhibit.

| Category | Core question | Key triggers |
|---|---|---|
| **A. Coverage gaps** | Same bug elsewhere? Shared path other models? | `_opt`, `_prefill_opt`, `_v2`; shared backbone; broad condition |
| **B. Silent bypass** | Every input reaches the right branch? | gated-off param; phase proxy (`max_q`); string alias |
| **C. Hardcoded arch/dtype** | Does the constant break on another GPU or config? | `bf16` fixed; `fp8_e8m0` fixed; `gfx942` assumed |
| **D. Uninitialized state** | Is the buffer clean before kernel launch? | `::empty()`+`atomic`; cudagraph dynamic allocation |
| **E. Cross-repo sync** | Does the consumer know? | new aiter symbol; new param nobody passes; plugin bridge |
| **F. Resource duplication** | Does the change double HBM silently, or grow a cache unbounded (K6)? | new `_preshuffled`/`_quantized` weight alongside original |

---

**Adjudicate every rule in `$WORK/rules.txt` into `steps.json`'s `"ledger"`, one entry
per rule id:** `"<RULE-ID>": {"verdict": "FIRE"|"FILED"|"CLEAR"|"N/A"|"UNCHECKED", "why": "<file:line
or the condition you looked at>"}`. `FIRE` is a rule whose defect you filed under its own
class: at least one line of your `findings.jsonl` has that `class`, which is the link
(no `"finding"` key). `FILED` is a rule that applies whose defect you filed
under another class: add `"finding": <n>`, that finding's line number in your
`findings.jsonl` (1 the first line); `union` takes it only when line `n` is a finding it
accepted, and otherwise rejects it like a `FIRE` with no finding.

`CLEAR` means you looked and it does not apply *to this diff*; it is a claim, and the
reason is what makes it checkable ("ok", "fine" are not reasons): the `file:line` you
read that shows it, never an earlier review's or an approval's verdict. `N/A` means the
rule's trigger is not in this diff at all (it changes no code of the kind the rule is
about: no env var, no kernel launch); the `why` says what the diff holds instead. A
rule whose trigger IS in the diff and is fine is `CLEAR`. `union` takes the
ledger only with every derived rule (`rules.json`'s `rules`), and a finding only of a
class ruled `FIRE`; a rule whose finding you refuted is `CLEAR`, saying so.
`UNCHECKED` is a check you started and could not finish (a file you could not read, a
chain you could not trace), its `why` what is left. Any rejected line, a `FIRE` or
`FILED` with no accepted finding, or an `UNCHECKED` rule stops `union`, naming each, and
nothing is posted: what nobody checked is the run's to finish, never a verdict for the
author. Finish it (`_panel.py check` names each) and run `union` again. A check the run
cannot finish at all -- a derived rule asks what reading cannot answer: the code is not
in the clone, the answer is a run's result -- is no `UNCHECKED`: unless a run covers it
-- a head job read in CI, or an author's report at this head (both cited in
`validation`; a report whose commit is `unstated` is at no commit), or a run at an
earlier commit the commits since leave untouched where it measures, a CI job or an
author's report (named in the K5 ruling's `why`, the report also cited in
`validation`; Step 1) -- file it as a finding stating what evidence the run lacks and
asking the author for it: under K5 (K5 `FIRE`; the rule whose check it was `FILED`
under it, or `FIRE` where it holds a finding of its own), or, on a diff K5 is not
derived for, or where the missing thing is that rule's own break (A2, A3, D4, T3:
"Severity"), under the rule whose check it was (that rule `FIRE`). That the run holds
no such evidence is a fact you verified (`"basis": "verified"`); its rule ranks it
("Severity", Step 7.6a: K5 is `warn`), never as an inferred Nit. A cost you only
estimate, with no added work shown at a line (K6's estimate alone), is no such check:
the rule's check is finished, and the estimate is an inferred question. A risk you
suspect is a mechanism to trace ("Severity" rule 2), never an inferred finding.

**The rule bodies are not in this file.** `$WORK/rules_expanded.txt`, written by
`triage.py expand`, holds the full text of exactly the rules this diff derives — read
that. All of them live in `_rules_data.py`; the median PR needs a fraction of their lines,
so keeping them here loaded irrelevant rule text into every review, on top of a skill
that is already long enough that "read all of it" is a hope rather than a guarantee.

---

## Step 6 — AI Code Diagnostic

| Question | Warning sign |
|----------|-------------|
| Description explains mechanism (WHY) not just action (WHAT)? | WHAT only → elevated risk |
| Perf numbers clean integers? (2.0x, 1.5x) | Cherry-picked or fabricated |
| Perf claims only trace screenshots with no numeric values? | Screenshots ≠ numbers; reviewer will ask |
| Test only shows token_num ≤ 256 or only M=1? | AI default toy shapes |
| Dispatch gate: are gated-off params asserted or silent? | Silent → B1 |
| Unrelated files committed? | AI commit artifact → HK2 |
| Root cause of bug fix explained, and does it account for the failure `pr_issue.json` reports? | "fix the issue" without mechanism → AI guess |
| "Test Plan" / "Test Result" section left as template placeholder? | Untested PR, AI-generated description |
| `sys.path.insert` or `sys.path.append` at module level? | Global state leak — use relative imports |
| PR description footer says "🤖 Generated with Claude Code" or similar AI attribution? | Author may not understand the change — elevate review priority on dispatch logic and test coverage |

**Structural verification — the table above is a cheap pre-filter; a clean description does not make the code correct.** When the diff touches code, AI fails in specific *structural* ways. Run these checks and report each hit as a finding under its class (Step 7; a hit that is no defect and no rule's goes into `Q7.5`), with its `basis` (`verified` or `inferred`), ending in an action verb (per the finding format below):

1. **Hallucinated-symbol sweep.** List every symbol NEW to this diff — function name, kwarg, enum/constant, attribute, import — and grep each against its real definition (aiter API, ATOM module, torch). AI invents plausible names and signatures that do not exist or do not match. A symbol you show absent from a module the clone holds is a defect (K11); one of a repo the clone does not hold (aiter) is a check the run cannot finish (Step 5).
   → K11 (B5 for a changed signature's callers) `[symbol] on [line] not found in [module] / signature mismatch — call the real symbol, or add it`
2. **Twin divergence (copy-paste half-adapted).** Identify mirrored code — fwd/bwd, v2/v3, prefill/decode, per-arch branches. Compare field by field; any asymmetry (one side int64 the other int32, one masked the other not, one stride order flipped) is an unfinished copy. This is the signature AI bug (one side int64, the other int32, is the int32 offset overflow of `rule-catalog.md`'s D9).
   → A1 or K11 `[detail] differs between [twin A] and [twin B] — copy-paste left [side] unadapted`
3. **Claim/comment ↔ code, and number provenance.** Does the code actually enforce the invariant the description or a comment asserts? Then take the single most impressive number in the PR and trace it to its source: an output the run holds, or the author's own report of a run (cite that as author-reported, Step 7.6a). A number or PR/issue citation neither gives — one attributed to a run or a PR that does not say it — is `[unverified]`: never repeat it as fact. (A "1.14x" attributed to aiter#4166 that the PR never claimed is exactly what this catches — verify, do not trust.)
   → K1 or K2 `[claim/comment] asserted but code does [X]`; or K5 `[number] not traceable to any output or report of the author's — ask for the source` (both `verified`: what the code does, or that nothing the run holds gives the number)
4. **Safety theater.** For each new `if`/`try`/`assert` guard: is it reachable, will it ever fire, does `except: pass` swallow a real error? AI adds defensive code that is unreachable or silently hides failures. Write the guard's call chain (Step 1, "Reachability is a call chain").
   → K4 for a guard no test can fail, K11 for one that swallows a real error `guard on [line] is [unreachable / swallows errors] — remove it or make it actually enforce the invariant`
5. **Test calibrated to pass, not to falsify.** Is the reference impl structurally a twin of the kernel (the same bug lives in both, so they always agree)? Is `atol`/`rtol` loosened with no justification? Does it assert against the kernel's own output? AI writes tests that pass rather than tests that could catch a regression.
   → K4 `test [name] cannot fail because [mirrored ref / loose tol / self-comparison] — replace with an independent oracle`
6. **Magic constant without derivation.** A new tile size / threshold / epsilon / literal — is there a stated derivation or tuning basis, or does it merely look plausible?
   → T8 for a launch knob, K11 where the value is shown wrong; else no defect and no rule's: your `Q7.5` answer (`constant [value] on [line] has no stated derivation`)

**Write one line per check into `steps.json`'s `"diagnostic"`, keys `"1"` … `"6"`**, each
naming what you looked at and what you found (`clean` alone is not an answer). `union`
will not take your findings without them.

If 3+ table signs OR any structural check above fires: say "elevated AI code risk — recommend thorough review of dispatch logic and full test coverage" in your `Q7.5` answer. Regardless of the table count, when the diff changes code the structural checks are mandatory — a clean, well-written description is itself something AI produces easily.

---

## Step 7 — Free-Form Review

A finding is a break of a rule derived for this diff (`rules.txt`): its `class` is that
rule. A rule id a checklist, table or template anywhere in this file names is a reading
aid, a class only where `rules.txt` derives it. What you see here that a derived rule
names is filed under it (where two name it, K11 among them, the one "Severity", Step
7.6a, picks), a defect no other rule names under K11 (the code is wrong); a point that
is no defect and no rule's (a log line too loud), or a defect Step 1a's scope refuses (old code no change of the PR's
leads to, outside the PR's files, or below Important outside the delta), is no finding -- record it in your `Q7.5`
answer, this round's record of what you saw, and leave it off the card.

- Does the algorithmic approach make sense for MI300X/MI355X memory hierarchy?
- For MLA changes: does paged KV vs. dense KV distinction hold throughout?
- For MoE changes: expert routing correctness under different EP configurations?
- For quantization fusion: scale computation order, dtype promotion path?
- Memory size calculations: look for missing multiplicative factors. Real example (ATOM#1423): `swa_pages = self.model_runner.num_swa_blocks` missing `* self.block_size` — size was off by block_size factor.
- Tensor copy vs. in-place: `.copy_()` into an existing buffer when an `out=` parameter is available wastes an allocation. Real example (ATOM#1493): reviewer suggested inplace write instead of `copy_`.
- FP8 dtype check: `_is_fnuz` should check `tensor.dtype == fp8_fnuz`, not infer from arch name. Real example (aiter#4073): valarLip: "check _is_fnuz by tensor's DType instead of arch".
- EP vs TP shape math: EP (expert parallelism) shards experts — each device holds `num_experts / EP` experts. TP (tensor parallelism) shards weight matrices — each device holds a column/row slice. A dispatch path that divides `num_experts` by `world_size` when `world_size` is the TP degree silently routes to wrong experts. Always check: is the denominator the right parallelism degree for the dimension being split?
- LDS budget for aiter Triton kernels: gfx942 / gfx950 = 64KB LDS per CU. An ATOM PR that changes tile size, blocking factor, or adds a new Triton kernel should verify the aiter kernel's LDS allocation doesn't exceed 64KB — the compiler falls back to VGPR spilling causing perf regression or compile failure.

---

## Step 7.5 — Blind-Spot Check

Before writing the verdict, answer this one question (one line, as every `steps.json` answer):

**"Is there any correctness risk, resource hazard, or behavioral edge case in this diff that none of Steps 1–7 above caught?"**

If the answer is yes, file it under its class (Step 7); one that is no defect and no
rule's is no finding and stays in this answer. Write the answer, yes or no, with the records Steps 4, 6 and 7 send here -- each named
in a few words, the most serious first, what does not fit left out -- as
`steps.json`'s `"answers"` key `"Q7.5"`.

---

## Step 7.6 — Refutation

**Try to kill each finding before reporting it.** A killed finding never reaches
`findings.jsonl`; a survivor carries the attempt in its `"refutation"` field: what you
opened and what it said. It is yours alone: `union` checks it and leaves it out of what
the readers see. Attack the fix as well as the finding: an Action that would
break a sibling path, add default-path cost or break `REVIEW.md` is wrong, and the
finding does not ship until its Action holds.

## Step 7.6a — What a finder writes

**You write `$FINDER/card.json`, `steps.json` and `findings.jsonl`; scripts write the
card.** `card.json` is `{"what": "<one sentence for a reviewer who has not read the
diff>", "validation": {...}}`, `validation` the facts of the Validation line (below,
"You run nothing"), which `_panel.py` renders. `findings.jsonl` is one JSON
object a finding (`_panel.py` lists the fields): `file` (a path, or `PR title` / `PR
body`), `side` (`head`, or `base` for a K3 caller only the base tip has; no other
class is on the base; PR text is `head`), `line` (a line of that file
in that tree, or null; null for PR text and for a symbolic link, whose text is a path,
no source), `sev` (`red`,
`warn`, `nit`, `pre-existing`), `class` (a `rules.txt` id), `problem` (what is wrong and
its impact), `action`, `basis` (`verified` or `inferred`, below), `refutation` (Step
7.6), Step 1a's `missed` / `via` (left out where they do not apply: `missed` only on
old code in a later round, `via` only on a K2, K3 or K8 site outside this round's
files -- the PR's in round 1, the delta's later -- or on a later round's finding
outside the delta restating an open finding at another file, naming that one's file), and
`raised_by` when the finding restates, or follows from, a review or comment already on
the PR, whoever wrote it, the PR's author and a bot among them -- an earlier ask it
applies to this code counts, a code owner's rule among them: a list of the id of each
such comment, as `comments.txt` heads it (`id=...`), a string (`"123"`), one or more. A finding cites what the run
holds, never retypes it: `union` refuses an id no comment has, and the card shows the
comment's author and link from the run's facts (never an @-mention), on the line of
the finding a group of duplicates is shown as, with every comment the group restates,
and carries them to the next round. Every text field is one line of at most
`_panel.MAX_FIELD` characters. The card's `what` is the first finder's; its Validation line is one line of
every fact any finder states -- each job, the author's report (commit, quote, where),
a state with no evidence and its reason -- each once, a fact not every finder states
followed by the names of those that do: quotes of overlapping lines of the same source,
cited at the same commit, are one report, shown once over the lines of them all; a
quote of other lines, or a reason worded otherwise, is shown beside the first, never
folded into it ("What you cite and what you say"). Every object holds exactly its own
keys -- `steps.json` the sections and entries the skeleton wrote, each entry the
fields its value needs: the skeleton writes `verdict` / `status` / `disposition` and `why`, and you add
a ledger entry's `finding` on FILED, nothing else -- and a key outside an object's
fields is refused, never dropped unseen. A refusal means a step did not happen: go back to it rather than
reporting.

**Output rules (strictly enforced):**
- Run Steps 1–7 internally. Do NOT narrate steps, do NOT show checklists, do NOT show which rules fired.
- Write only `card.json`, `steps.json` and `findings.jsonl`. `_panel.py` renders the card
  from them and the vote; the `scope` gate adds the Scope line. Never type a Review,
  Coverage, Scope or Panel line: the Review line's verdict and count are computed from
  what survived.
- `what` is one sentence, written for a reviewer who hasn't read the diff.
- `red`/`warn` (🔴/⚠️) are Important, `nit` (📝) a Nit (at most `_panel.MAX_NITS` new ones are posted;
  one still open from an earlier round stays listed until closed),
  `pre-existing` a defect already on main, which never decides the verdict: the Review
  line counts it apart ("not this PR's"), and its Action is a follow-up, never a
  condition of this PR. Formatting or naming taste is not a finding.
- `validation` is mandatory, its facts in their fields (below); `_panel.py` writes the
  Validation line from them. Never omit it: silence on it reads as clearance.

**You run nothing: no build, no test, no benchmark.** The evidence is a run someone else
made that you READ — a CI job at this head (K5) — or numbers the PR's author reports.
`card.json`'s `validation` holds the facts of one state, each text field one line, and
`union` refuses any other shape; a run you read and the author's numbers may both stand,
and the line names the run first; neither ever stands in for the other.

**What you cite and what you say.** A fact the run holds -- a CI job, a commit, a
comment, the author's words -- is cited (by its id, hash, or a quote), never retyped,
and `union` checks each citation against the run; the card renders the fact from it,
so two finders citing it alike show it once. A judgment is your own words -- a reason
with no evidence (shown with each finder's name where they differ), a finding's problem
and Action (each finding its own line), the PR's `what` (the first finder's) -- and is
never compared as a fact. A field is one or the other: never a summary of a fact in
your words. A number in a finding's problem or Action says who measured it and what:
one this run measured, as such; one an earlier review, a comment or the PR measured,
as theirs (the comment in `raised_by`) and of the code path they measured -- never as
this review's, nor of another path. A claim that the trigger is every run, that
something cannot be done, or that it is said nowhere, holds only where you traced it:
the condition the code takes it under, the code, its comments and the docs. A reader
marks one that does not hold wrong in the part it is in, `problem` or `action` (Step
7.7).
- a run you read → `"run": {"jobs"}`: the CI jobs you read, each once, the ones that
  run the code this PR changes first (the card shows them in your order and counts
  the rest past a cap), by its check
  run `id` in `ci/check_runs.json`, a number as that file holds it (what each showed is its conclusion there, never
  your words; what it leaves unexercised is a finding, not a gloss) -- a job at this
  head that ran to a result (`success`, `failure` or `timed_out`; a skipped, cancelled
  or unfinished one is no evidence, and refused). The card renders each job's name, linked
  to the job, and its conclusion from that file; you never type them. A job is read
  when you read its own record there; the card shows the conclusion GitHub gives it,
  and what a failed one's log says, or that it is unread, is the K5 ruling's. A workflow's
  conclusion in `ci/runs.json` alone is not a run you read: one whose every job was
  skipped concludes `success`. Not a finding, not clearance either.
- numbers the author reports from a run you did not see (the PR body, a comment) →
  `"author": [{"sha", "numbers", "where"}, ...]`, one report each place they said one
  (the body's table and a later comment at the head are two; cite each report of a run
  of this PR's change, whatever commit it names -- the card says what that commit is):
  `where` is `PR body` or the id of the review
  or comment they said it in (as `comments.txt` heads it, a string; a deleted account,
  headed `ghost`, is no one's, so a deleted author's comments cannot be cited, their
  PR body can), and `numbers` the author's
  own words there, quoted as whole lines of it: one line, or consecutive lines as they
  stand (blank lines aside -- a table's header and a data row take the `|---|` row
  between them), joined by a space, each line's leading spaces and any run of spaces
  one space, a table row with its pipes -- never a summary, a word or a half-line:
  `union` refuses a quote that is not whole lines the source holds (the card shows its
  first `_panel.QUOTE_SHOWN` characters, cut at a word: the fact is the whole lines).
  `sha` is the commit the author says they ran, as they name it in that same source
  (hex digits as `_panel.SHA` takes them; `union` refuses one the source does not name), or `unstated` when it names
  none by hash (a commit named in words is in the quote). Two places the author reported
  are two reports, and so are two quotes of one place that are not one run of lines.
  What the author quotes from another is not the author's words: a markdown quote (a `>`
  line, in a list item too, and the lines that continue it up to a blank line) and an
  HTML `<blockquote>` -- neither quotable nor where a commit is named, and no quote
  spans across one; a fenced code block is the author's own output, quotable. It is a
  claim, not a run you read, and not `NOT RUN` either. The card names the commit by git's 12-digit name (as the author wrote it, in lower case, where the run does not hold it) and says what it is to this
  PR -- a commit of this PR, of the base, one off the head's history (an earlier
  revision or another branch), or one the run does not hold -- a fact for the author,
  never a reason to refuse the claim.
- `"none"` only where you cite no job and no report: triage requires no runtime
  evidence (`validation.txt`) → `"none": {"kind": "N/A", "why"}`; never `NOT RUN` here: the PR as a whole asks for no run (a check that
  needs one is still Step 5's finding).
- triage requires it and you cite neither a head job nor any report of the author's → `"none": {"kind": "NOT RUN",
  "why"}`, e.g. `ships no test target`: a gap in the evidence, which an action may ask the
  author to fill with ONE run.
- `N/A` and `NOT RUN` are different facts, and `union` holds each to triage's
  requirement: `N/A` = nothing to validate, `NOT RUN` = triage asks for evidence and you
  cite no job at this head and no report of the author's (what the jobs you cite leave
  unexercised, and a run at an earlier commit that covers it, are the K5 ruling's and
  findings', Step 5). Nor is `author-reported` a run you read: you saw the numbers, not
  the run.

Each finding must have **three parts**, the first two in `problem`, the third in `action`:
1. **Problem** — what exactly is wrong, at `file`/`line` of the head (or the PR-body sentence); never a guess from a name
2. **Impact** — what goes wrong at runtime if this is not fixed (wrong output / crash / OOM / perf regression)
3. **Action** — end with a verb phrase: "Author must [do X]" or "Reviewer should ask [Y]", in plain words (the card shows every field as code, where `**` stays two literal asterisks) — no verb = incomplete finding, do not include. If the impact was reasoned about rather than observed, name the check from `how_to_confirm.txt` in WORK.

**Severity is REVIEW.md's scale, and this paragraph is its one rule.** Finder and reader
rank a finding the same way:
1. A defect already on main is `pre-existing`, whatever its basis or rule -- save a
   sibling of the defect this PR fixes, left unfixed (A1, K8): the PR's fix is
   incomplete, its own break.
2. Else `inferred` (nothing shown at its line: a cost that is only an estimate, an
   intent you ask about) is `nit`, whatever its rule. A mechanism you have not traced
   to the end is no finding yet: trace it where the clone holds its next link
   (`UNCHECKED` until you do, Step 5), or, where that link is outside the clone, ask
   for the evidence (K5, "A check the run cannot finish", Step 5). A finding that shows
   its break at its line is `verified`, an estimate beside it or not (K6's added
   default-path work with its per-step figure), and whether or not its action asks the
   author why (N2's switch left off, N6's workaround, G1's `record_stream`); so is one stating what the run holds
   or lacks (a number no output nor author's report gives, a check no run covers): the
   absence is the fact you opened.
3. Else, the rule in `rules_expanded.txt` gives it: its title's mark, under the cases
   the rule itself ranks -- in its title (A1's Tier-1/2 backbone) or in its body (a
   `Severity` line, a `Sev` column: B5, B6, D1). A 🔴 (🔴, 🔴/⚠️, ⚠️/🔴, or the
   🔴 case the rule names) is `red` only with a concrete input that makes it fire (the
   🔴 gate, Step 5) and the rule's condition met, else `warn`; ⚠️ alone, or the ⚠️
   case the rule names, is `warn`; a 📝 case the rule names is `nit` (K2's "changes
   nothing a user does", B5's structural discard). A title with no mark is `warn` for
   a defect this PR brings in -- wrong output, crash, hang, OOM, lost data -- and `nit`
   for anything else: a maintainability point (HK4's TODO left in a new path). Every
   template or flag -- the `→` lines here and the flags in `rules_expanded.txt` --
   shows a finding's shape; its mark is never its severity: this rule ranks it. A
   defect two derived rules name, K11 among them, is filed under the one that ranks it
   higher (an engine read of an `ATOM_*` variable: N1's ⚠️ above HK5's unmarked
   title); at a tie, under any rule naming the failure more narrowly than K11 (which
   names every defect, so yields to each), REVIEW.md's own lines first (a base-tip
   caller: K3, not B5; a sibling a fix lacks: K8, unless A1 or K11 ranks it `red`),
   and else the one `rules_expanded.txt` lists first. A request
   for evidence the run lacks -- a run's result a check needs -- is K5's wherever K5 is
   derived ("A check the run cannot finish", Step 5), whatever rule's check needed it;
   a rule whose break is the missing thing itself keeps it (A2's other models or archs
   untested, A3's scope beyond what was tested, D4's reversal with no citation, T3's
   knobs with no tuning shown).
Nothing else moves it: that the PR body admits the gap, or leaves it for later, or that
the path is opt-in, is no exception unless the rule names it. Evidence the run
lacks is shown, not guessed ("A check the run cannot finish", Step 5). The panel ranks
no finding above where its finder put it unless a reader gives the reason (`sev_why`),
save a duplicate's group, posted at the highest severity among its kept rows.

**Every finding states its `basis`, and never ships a root cause you only inferred.**
- `"verified"` — traced to the actual code/evidence chain, at its place.
- `"inferred"` — nothing shown at its line (a cost you only estimated, an intent you ask
  about where nothing at a line shows a break): frame it as a question for the author. `union` refuses an
  inferred finding ranked `red` or `warn`, a reader cannot raise one there, and the card
  shows it as one to check.
A finding that stops at "likely / probably the root cause" is not shippable: trace the
chain (rule 2 of "Severity" says where it ends).

Do NOT use rule codes (B1, D4, A1…) in `problem` or `action` — they are internal labels; `class` carries the id, never shown beside a finding (a rule `FILED` under a finding off the card is named on a "Filed under" line after the Panel line).

**When the action is "run something", ask for ONE run.** Name the smallest run that would
change the verdict and the result that settles it; offer "or name the existing run that covers this".
A same-node A/B is one run, a third arm or extra metrics a matrix. Cost, not hedging: a real BLOCK still blocks.

Examples of good findings:
- `🔴 deepseek_v2.py:1245 changes torch.zeros → torch.empty, and the asm reader it feeds reads the trailing pad (quant_kernel.py:88 loads 16 rows per tile) — at any token count not a multiple of 16 the last tile reads uninitialised memory and the batch's quantized output is wrong. Author must restore torch.zeros, or zero the pad before the call.` (verified: the trigger is named)

Examples of bad findings (too vague, missing action verb):
- `⚠️ Missing perf numbers` — no impact, no action
- `🔴 D4 violation` — rule code means nothing to a reviewer
- `⚠️ The benchmark may not include setup cost` — no "Author must" conclusion

**Before you stop, check your own directory:** `python3 <skill>/_panel.py check "$WORK"
<your finder's name>` (from any directory: `prompts/finder.md` gives it with the
skill's absolute path) runs the checks `union` runs, on your directory alone, and
writes nothing; fix what it names until it ends `0 rejected`.
`CHECK NOT RUN` names the run's facts, not your files: report it instead. Never
run `union`, `seat` or `gate` yourself: they are the run's, and each clears what the
stages after it wrote.

---

## Step 7.7 — Independent refutation

**Readers who have not seen the finders' reasoning vote on every finding**, with the
findings false until defended. When every finder has exited, `_panel.py union` merges
their findings and numbers them in `$WORK/union.jsonl`, beside the
last round's open findings (`"prior": true`, as that round carried them), which the
readers decide alike: SURVIVED keeps one open, KILLED closes it. The standard is two
readers, one is allowed: with one, that reader alone decides each finding and each
severity it raises, and the Panel line says so. For each
reader, `_panel.py seat "$WORK" reader-<k>` makes its own directory, whole or not at all
(a copy of the union and of every fact the run fetched, its `artifacts.txt` naming them
(Step 1, "The run's facts"); and `merge-target/` and `head/`, links to the run's own
trees, shared by every seat, so no reader writes into them; nothing of yours); spawn the
readers at once, each given only `prompts/refuter.md` as `render.sh refuter "$WORK"
reader-<k>` renders it, the reader named by its seat. Each writes `ballot.jsonl` in its
seat, one `{"id", "vote": "SURVIVED"|"KILLED", "why"}` a finding, adding `"sev"` when it
ranks the severity otherwise (`"sev_why"` with it, to rank it higher), `"duplicate_of":
"<id>"` when the finding repeats another one (never itself) or an open finding in
`prior.jsonl`, and `"wrong": ["place"|"problem"|"action", ...]` when the defect holds
but that part of its account is wrong (its own line off; a count, a claim that holds
only in part, a number given as measured here that the run did not measure; a fix that
breaks a sibling path or asks too much). KILLED is for a defect that does not hold at
the head; a wrong detail of one that does is no refutation. No reader's words are on
the card: one seat's words are no panel's, so a `why` is its vote's record (the seat's
`ballot.jsonl`), and the card shows a kept finding in its finder's words, with, under
it, the panel's own words (`_panel.WRONG`) for each part any of the readers keeping
it marks wrong, with how many of them do -- a count, so a split stops nothing and no
tie-break hides a doubt; the part a majority marks is the panel's mark, carried with
the finding for the next readers to judge again, and kept only where they mark it. Among findings of one basis (or a
verified one over an inferred one), a group is shown under a finding no majority
marks wrong before one it does, an open finding of the last round included: a right
restatement (Step 1a) takes a wrong one's place. A ballot votes on every finding, each row holding those
keys and no other, and none its vote leaves unread: a KILLED row is `id`, `vote` and
`why` alone, and a SURVIVED row on an open finding of the last round those and `wrong`
(its severity is
the one it was carried with, or a higher one of a new finding restating it, and it
folds only under a finding restating it, verified where it is inferred or unmarked
where it is marked wrong); a `sev_why` goes only beside a `sev` above the finding's own, and a verified
finding never folds into an inferred one (marked so, the inferred one folds into it,
an open one of the last round included, which it then supersedes); a reader checks
it before it
stops (`_panel.py check-ballot "$WORK"
reader-<k>`). When every reader has exited, the gate reads the ballot of every seat
under `$WORK/seats` once: a seat with no ballot, or one with a line that is no vote or
that stops short of a finding, stops the gate (BALLOT NOT TAKEN, naming each): run that
reader again, never a card from the seats that remain. A majority of the seats decides
each finding: posted, or killed. What is said of a posted finding -- its severity, the
finding it folds into -- a majority of the seats that kept it decides (a seat that
killed it says nothing of it): a fold is a decision too, so short of such a majority
marking it a duplicate, a finding is posted as its own, never folded on one reader's
word -- save one outside the delta that an open finding of the last round alone put in
scope (Step 1a): short of such a majority joining it to that one, still open or closed,
it is off the card, outside the delta. Marks either way round between the same two findings are one vote that they
are one defect (which of two alike findings is the duplicate is arbitrary), and the
findings so joined, however the marks chain, are one group posted once: hosted by
a verified one (never folded into an inferred one), else one no majority marks wrong,
else an open finding of the last round, else the one more readers named a host
within the group, else the
first; an open finding of the last round under another host is superseded, folded
under it and carried on by it. A finding whose vote, or whose severity among those keeping it, is short of a
majority (one seat each way, say: one reader of two keeping it lowering an Important to
a Nit) stops the gate (NO MAJORITY, naming each and what its seats split on; each seat's `ballot.jsonl` holds its
votes): no
tie-break decides for the panel; seat another reader and run the gate again. A seat
made, or a ballot checked, after a gate deletes that gate's card, so no card decided
without it is left to post. When the union holds no finding and the last round left
none open, there is nothing to vote on: `seat` refuses, and the gate runs with no seat.

---

## Step 8 — Verdict

Once every finder has exited:

```bash
S=<the repository's top level>/.claude/skills/review-pr   # absolute: any directory works
# `python3` is Python 3.10 or later (fetch.sh and render.sh refuse an older one; a
# prompt names the interpreter render.sh checked).
# Before: each finder, in its own fresh session, given its prompt:
$S/render.sh finder "$WORK" finder-a   # and finder-b
# Every finder the run holds (one finder: name it, `union "$WORK" finder-a`).
python3 $S/_panel.py union "$WORK"
# Step 7.7: a seat per reader, then each reader, in its own fresh session:
python3 $S/_panel.py seat "$WORK" reader-1   # prints the seat directory
$S/render.sh refuter "$WORK" reader-1   # that reader's prompt, named by its seat
# Every reader has exited (each ran `_panel.py check-ballot "$WORK" reader-<k>`):
python3 $S/_panel.py gate "$WORK"   # every seat under $WORK/seats; green: card.md is it
gh api repos/ROCm/ATOM/pulls/<N>/reviews -f event=COMMENT -F body=@"$WORK/card.md" \
  -f commit_id="$(jq -r .headRefOid "$WORK/pr_meta.json")"   # the head it read
```

`union` checks each value's type and place (the file and line exist in the tree `side`
names, the file is in scope, the class is derived and ruled FIRE) and that each finder's
`steps.json` disposes of every prior open finding, answers every question and check,
assesses each backbone file at its tier, and rules on every derived rule, none
`UNCHECKED`. Any line it rejects, and any finder whose `card.json` or `steps.json` fails,
makes `union` red, naming each, and it writes nothing: fix that finder's files and run
`union` again. Each step deletes what it and every later step write before it checks
anything (`union` the union, the seats and the card, `seat` and `check-ballot` the
card, the gate the card), and writes each file whole or not at all, so in a run a red or crashed step never
leaves an earlier card, or a cut-short one, behind. A directory without the run's mark
(`review-pr.run`, which `fetch.sh` writes first) is refused before anything in it is
touched, whatever it holds: no step deletes in a directory that is not a run. Each step
runs at its stage of the run (`_panel.STEP_STAGES`), and refuses any other, saying
which: `fetch.sh`'s own (`skeleton`, `artifacts`) only while it fetches -- a run without
`artifacts.txt`, which it writes last and only over a whole fetch (every fact it
always writes there, `_panel.FETCHED`, and every finder's `steps.json` the skeleton,
byte for byte), is a fetch that did not finish, which every
other step refuses (fetch again into a new, empty directory); `check` and `union` once
the fetch has finished; `seat` and `check-ballot` once there is a union; the gate after
the fetch. The gate makes the union again from the finders panel.json names and
refuses a `union.jsonl`,
`panel.json` or seat copy that is not those bytes: change a finder's files after
`union` and run `union` again. It decides each finding from the ballots of every
seat, and only when every check passes writes `verdict.json` and
`card.md` with the Scope line `fetch.sh` recorded: every seat voted, a majority decided
every finding, the scope is whole
(GitHub's file list, git's diff and your `pr.diff` agree at the head) and the whole
card fits one review body (nothing is cut).
Red, it writes neither: there is nothing to post.

**When the review is done, the run is yours to delete:** `git worktree remove --force
--force "$WORK/merge-target"`, then `$WORK` itself. No step removes a run's merge target
(another session's run may still read it); a `$WORK` deleted with its merge target in it
leaves a locked record, which the next fetch unlocks for git to prune.

**Who is trusted.** Your Claude Code session; the gate checks types, places and the
vote, not intent.

The card as `_panel.py` renders it (`verdict.json` holds the same, as data); every
text a model or the PR wrote is one code span, and each list is most severe first:
```
Review: [✅ LGTM — 0 Important, 0 Nit[, nothing to fix | <pre>] | ⚠️ NEEDS WORK — <n> Important, <m> Nit[<pre>] | 🔴 BLOCK — <n> Important, <m> Nit[<pre>] | ✂️ SPLIT — 0 Important, 0 Nit in the part read[<pre>]; the diff is beyond one review pass, so split it for a whole review (round 1 only)]

**`[what]`**

Coverage: [rules.json's coverage verdict][ and, in round 1 of a diff beyond one pass, the advice to split]
Scope: [the scope gate's, with the round and the range it read]
Validation: [CI read at this head — [`<job name>`](<job link>): <conclusion>[ (<finder>)], ...[, <k> more that did not pass][, ...][, <k> more that passed]][; <author's>[ (<finder>)]...[; <k> more author's report(s) every finder quotes]][; N/A — `<none.why>`[ (<finder>)] | NOT RUN — `<none.why>`[ (<finder>)]]
Panel: <f> finder(s)[ (`no PR file list, so no file-scope or backbone-entry check`)]; [<s> verifier seat(s) (<seats>), <q> needed[ (one reader: no severity was checked by a second)] | no verifier seat: nothing to vote on]; <n> found, <p> posted, <k> killed[, <d> folded into another][, <r> restated a finding still open][, <o> old code below Important][, <x> outside the delta, restating no open finding][, <c> Nit(s) over the cap of <_panel.MAX_NITS> not shown (`<id>`, ...[; <j> folded into them]; carried to the next round)][; <l> open from the last round: ... still open, ... closed[, ... superseded by a finding restating it]]
[Round <N>: an Important defect the last round carried still holds -- reconsider the approach rather than patch it again.]
[Filed under `<id>`, which is not on this card (killed | old code below Important | outside the delta, restating no open finding | over the cap of <_panel.MAX_NITS> Nits): <rules> -- re-check that rule's concern on its own.]

<sev icon> `file:line`[ (base tip)][ (inferred: to check)] `[problem]` `[action]`[ (old code, missed in an earlier round)][ (also raised by [`<login>`](<comment link>), ... -- every comment it and its folds restate)] [`r<round>.<k>.<n>`]
  [↳ the readers: <each part any of them marks wrong, in `_panel.WRONG`'s words> (<k> of <n>)[; ...] -- check it at the code first]
  [↳ also `<id of a finding folded into it>`[ at `<its file:line>`, when not this one's and no majority of its readers marks it off[ (the readers: <`_panel.WRONG`'s words for its place> (<k> of <n>))]]]

**Still open from an earlier round:**
<sev icon, as carried or a restating finding's higher one> `file:line`[ (base tip)][ (inferred: to check)][ (not shown last round: over the cap of Nits)] `[problem, as that round carried it]` `[action, as that round carried it]`[ (also raised by [`<login>`](<comment link>), ... -- as carried, and a repeat's)] [`<its id>`]
  [↳ the readers: <each part any of this round's readers marks wrong> (<k> of <n>)[; ...] -- check it at the code first]
  [↳ also `<id of a new finding restating it>`[ at `<its file:line>`, as above[ (the readers: ... (<k> of <n>))]]]

**Closed this round:**
<sev icon, as carried> `file:line`[ (base tip)][ (inferred: to check)][ (not shown last round: over the cap of Nits)] `[problem, as that round carried it]` `[action, as that round carried it]`[ (also raised by ..., as carried)] [`<its id>`]

<!-- review-pr:{the hidden block: the PR, the head, the base tip, the round, the findings still open -- the Nits over the cap among them, marked not shown -- each with the parts a majority of this round's readers mark wrong in it, where any} -->
```
The Validation line states each fact once: the jobs read that did not pass, then
those that passed, then the author's reports, each kind in the order the finders cite
them (the first finder's, then what another adds), then the states with no evidence.
`(<finder>)` follows a fact not every finder states, which is always shown; of those
every finder states, at most `_panel.SHOWN` of each kind are shown, the rest counted.
`<author's>` reads: author-reported, at `<commit>` (<what it is to this PR>) —
`<the author's words, quoted>`, in the PR body | in [`<login>`](<link>)'s review or
comment; with "no commit cited" in place of the "at ..."
part when the author names none. `<pre>` is `; <p> pre-existing, not this PR's` when
pre-existing findings are posted (and then no "nothing to fix"). A finding's id is
`r<round>.<k>.<n>`: `<k>` the finder's place among the finders union
took, in the order `union` was given them (`finder-a` 1, `finder-b` 2 as Step 7.7 runs it), `<n>` the finding's line in that
finder's `findings.jsonl`. A Nit the cap cuts is off the card whole, with what folded
into it, but not lost: the block carries it, marked not
shown, and the next round's readers re-check it like any open finding; still open,
it is listed with the others (no cap on those), saying the last card did not show
it. The Panel line names its id.

---

## When a review misses something

Fix the source, not the instance: `REVIEW.md` when a failure shape is new,
`_rules_data.py` when a place to look is missing (the miss may be its example), a gate
when a step can be skipped.
Commit: `review-pr: add R[NAME] — [one line]`.

**Keep this file short:** it holds only the prose every review needs. Conditional
content goes in `_rules_data.py` and reaches the reviewer through `triage.py expand`;
executable content goes in a script and gets called. Provenance lives in `references/README.md`, not here.
