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
  body, reviews, comments, base and head (`headRefOid`).
- `comments.txt`: every review, comment and inline comment already on the PR, each whole
  and headed by its author's login and its GitHub id (`id=...`), a bot's like anyone's --
  the id a finding restating it cites in `raised_by` (Step 7.6a). `review_comments.json`: the inline comments as
  GitHub's REST API returned them; `reviews_graphql.json`: GitHub's GraphQL pages of the
  reviews, as returned; `reviews.jsonl`: those reviews, one row each as `_scope.py` maps
  them (`rows_from_graphql`), which the round is counted from.
- `pr_issue.json`, only when GitHub links an issue as closed by the PR: the failure it
  reports, which Step 6's root-cause question holds the fix against.
- `rules.txt`, `rules.json`, `rules_expanded.txt`: triage's rules for this diff (Step 2);
  `symbols.txt`: the PR's new imports, resolved in the merged tree; `validation_requirement.json`,
  `validation.txt`: whether the PR needs runtime evidence; `how_to_confirm.txt`: how to
  confirm a finding.
- `scope.json`, `prior.jsonl`, `range_diff.txt`: the round, the last round's open
  findings and its delta (Step 1a); `base_head.txt`, `merge_target.txt`: the base tip and
  the merge target; `applies.txt`, `applies.json`: whether the head still merges into it.
- `ci/runs.json`: `gh run list` at the head, each run with its `headSha` and its
  workflow's conclusion. `ci/check_runs.json`: GitHub's check-runs pages for the head,
  as returned: a list of pages `[{"total_count", "check_runs": [{"id", "name",
  "head_sha", "status", "conclusion", "details_url", ...}]}]`, every job at the head
  across the pages; a Validation line names the jobs it read by their `id`.
  `ci/failed-<id>.log`: the failed-step log of each failed or timed-out run.
- `head/`: the PR's changed files at its head; `merge-target/`: a worktree of the merge
  target, the code as it is merged.

Read the diff, the PR body and every prior comment before proceeding. They are leads,
never evidence: an earlier review, a comment, an approval or the PR body saying a thing
is checked or fixed tells you where to look, and the code and the run's facts decide.
A `CLEAR` or a `COVERED` names the place you read (`at`, Steps 2 and 4), never someone's
word; a check you could not finish is ruled `UNCHECKED` (Step 2's ledger). Nothing in this
review builds, runs a test or reruns CI: CI logs are evidence to read (K5). A run's
conclusion is its workflow's: a run whose every job was skipped concludes `success`. A job
that was skipped, or a run whose `headSha` is not the head, is no evidence for this head.

**The PR's code is its head, not your checkout.** The working tree is the skill's own
checkout. Read a changed file in `head/`; any other file at the head with `git show
<headRefOid>:<path>`; search the head with `git grep -n <pattern> <headRefOid>`, the whole
tree unless the question is about one part of it (a caller, a doc or a recipe can be
anywhere). The base side is `merge-target/`. Every search this file or a rule asks for
is this one.

**Cross-file verification — before reporting any kernel/dispatch finding.** The diff shows changed lines, not the whole story. Grep the entire symbol family at the head (`.cu` + `.cuh` + `.h`, or the whole module), not just files in the diff — sync/fence/atomics or the "other half" of a scatter often live in a header, and dispatch/else-branch completeness must be read in the full function, not the hunk. A "no synchronization" or "missing branch" finding based only on the diff is how false positives happen.

**Reachability is a call chain.** "Reachable", "unreachable", "never fires" and "dead" are claims about a call chain: write the chain from an entry point the server runs to the line, and check every subclass that overrides a method on it (a subclass's own loop or step method can bypass the base's path entirely). A line reached only from a test is not reachable in production. Every rule that asks whether something is reachable asks this.

**Classify every CI failure before blaming the PR.** A red check is not automatically the PR's fault:
- Read the failed step/service (`ci/failed-<id>.log`, each log's end). An external `docs/readthedocs.com` build failing on a `.claude/`-only or code-only change is unrelated infra (those files do not feed the RTD sphinx docs) — do not treat it as a content failure (ATOM#1549).
- Compare against main: if main fails the same job in the same window, it is baseline/flaky, not a regression introduced here.
- A `ci/failed-<id>.log` that is gh's `failed to get run log: HTTP 410` (GitHub's Gone: the log expired) or `failed to get run log: log not found` (404: GitHub has no log for it) is a log GitHub no longer serves: on an old run the failure is months-stale and meaningless against today's main — ask for a rebase + fresh run instead of quoting it. A run whose conclusion is `action_required` (awaiting a maintainer's approval) or `startup_failure` (it never started) has no jobs and so no log by design, and fetch.sh reads none: report it as not run, naming its conclusion, never as a failed fetch. Only a `failure` or `timed_out` run whose log is missing, or holds any other gh error text, is a fetch that failed: report it as unread, never as expired or as green.

---

## Step 1a — Depth and round

**Depth** is `rules.txt`'s `depth:` line (`_atom_triage.py depth`; a `.py` or `.sh` under
`.claude/` is code). Deep when the diff holds a product file that is Tier 1/2, FlyDSL or
under a kernel path, one `ast` finds importing triton or flydsl (or cannot parse), or one that is not
Python (C++, HIP, Rust, a shell script; a binary one named `binary, unread`) unless the
base's `.gitattributes` declares it `review-depth=data`; or when it adds over 300 lines. Quick
only when no product file changes (prose, tests, build/CI only); Standard otherwise. Deep
reads every changed file whole, not its hunks.

**Round** is on the Scope line in `scope.json`. `_scope.py` counts it from the GraphQL
reviews (`reviews.jsonl`) of your own login alone (the account `gh` is logged in as,
the one Step 8 posts under; when `gh` cannot name it, `fetch.sh` stops) whose body
holds the hidden block's marker (`<!-- review-pr:`) or was edited: one more than the
`round` in the newest of them carrying a valid hidden block (1 when none does). No other
account's review, no pending one, and no unedited review of yours without the marker (a
reply in a thread, a plain approval), is a round or resets one. The last round's open findings are in
`prior.jsonl`, read from your newest review's block. An edited card resets the round
wherever it is, the PR's head included. When your newest card is already at the PR's
head and its block is valid, `fetch.sh` stops: a second card at the same head would
count that round again, and drop the open findings that block carries (an LGTM card
carries none, and is refused for the count alone). Review again once the PR moves.
`fetch.sh` checks this when it runs, so two runs fetched before either card is posted
both post.
- Round 1, a round whose last reviewed head is gone, or one whose newest card's block
  is corrupt or was edited (an edited review carries no block and is no round; the
  Scope line says so; review it at Deep): review the whole diff, and name each bug's class (K8) so
  the author fixes every instance in one round.
- Later rounds: review `range_diff.txt` (`git range-diff` from the last reviewed head,
  rebase-safe) and re-check each finding in `prior.jsonl` at head. `steps.json`'s
  `"priors"` gives every one of its ids a disposition -- `{"disposition": "fixed" |
  "still_open" | "withdrawn", "why"}`, `why` the evidence it is fixed or the reason it is
  withdrawn -- or `union` refuses it. It decides nothing and no reader sees it: the
  readers (Step 7.7) re-check each open finding themselves, and their majority keeps it
  open -- carried, listed apart, counted by its severity -- or closes it. Never refile one as a new finding (the readers
  mark a restatement `duplicate_of` its id, and it is carried, not posted twice). From round 4
  with an Important finding still open, the card asks the author to reconsider the
  approach.
- Every round: a finding is in a file of the PR (round 1) or of the delta (later), or
  is refused -- unless it is Important old code of a file of the PR, outside the delta,
  marked `"missed": true` (round 2 on), or a K2, K3 or K8 site whose `"via"` names the
  file of the PR or delta that makes it wrong. The PR text is always in scope.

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
rules`). The rule ids this checklist names are a reading aid for what to look for, not
the derived set.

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
- [ ] **cudagraph / capture path** → does every captured branch replay correctly?
- [ ] **Plugin / vLLM / SGLang interface** → E2 (bridge sync)
- [ ] **Config / tuning** → A2 (other GPU archs), A3 (scope too broad)
- [ ] **Bug fix** → A1 (sibling variant), a regression test; root cause explained?
- [ ] **FP8 / quantization** → C1 (fnuz by dtype), C2 (dtype hardcoded)
- [ ] **Weight transform / new weight attr** → is the old copy freed (no double HBM pin)?
- [ ] **Async / multi-stream / weight prep** → G1 (stream sync missing), G1b (blocking queue.get without timeout in serving code)
- [ ] **New if/elif dispatch with variable assignment** → is the variable bound on every path?
- [ ] **New `@compile_ops` / `torch.library.custom_op`, or change to an op's return dtype/arity** → does the fake's dtype/shape match the real op?
- [ ] **Kernel launcher / buffer-offset or index arithmetic (long-context or large-batch path)** → int32 overflow at production scale?
- [ ] **New aiter / C-extension kernel call** → are its inputs contiguous?
- [ ] **Removes or reverses a zero-init / assert / `.contiguous()` / documented invariant** → D4 (invariant reversal cited?)

---

## Step 4 — Backbone File Risk Assessment

**A file's tier is triage.py's, never yours.** `rules.txt` names each backbone file
of the diff on a `backbone: TIER1|TIER2 <path>` line, and `steps.json`'s
`"core_files"` already holds an entry for each of them (`_panel.py skeleton`). Fill
each entry's `"status": "COVERED"|"GAP"|"N/A"` and `"why": "<reason>"`, and on
`COVERED` `"at": {"file", "side", "line"}`, the place in that file you read (a line of
it at that side, or null for the whole file; `union` checks it as it checks a finding's
place); the `N/A` answers "do findings for THIS tier apply", not "is this file
backbone". With no
backbone file in the diff, `"core_files"` is `{}`. `union` requires every entry it
asked for and reads no other. The `why` names what THIS PR changed in that file: "core
file, large blast radius" is true of every PR ever opened against it and says nothing.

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
- [ ] List every function/method changed. Grep for callers at the head: `git grep -n '<name>(' <headRefOid>` (a caller may be a plugin, a test or a script). If any caller not mentioned in the PR exists, flag it.
- [ ] For `deepseek_v2.py`: run `git grep -n 'def <changed_method>' <headRefOid> -- atom/models/` — does any subclass override it differently? If not overridden → all DSv2/V3/V3-0324/Kimi are affected.
- [ ] Is there an integration test (full forward pass, not unit test alone) exercising this path after the change? If not, say so in a 📝 finding.
- [ ] State explicitly: if this change is wrong, what breaks? (crash / silent wrong value / OOM / cudagraph break) and how would it be detected?

For **Tier 2** files (every Tier 2 row of the table above: moe, scheduler, attention_mla, attentions/, linear, attention_mha, layernorm, deepseek_v4/, deepseek_v41/, v4_kernels/):
- [ ] Which model families use this op/file? List them. Is at least one from each family tested?
- [ ] Are production shapes covered? (TP=4, TP=8, decode single-token, prefill ISL≥4096)
- [ ] Does the change affect the FP8 path, the BF16 path, or both? If both, are both tested?

**AI code red flag — verbatim duplication across backbone files:** If the same algorithmic block appears in 2+ backbone files with only variable names changed (same formula, same comments, same structure), ask: was each file's invariant verified independently, or was the fix copy-pasted? See `rule-catalog.md`'s D5.

---

## Step 5 — Rule Checklist

Six failure categories — work all six in order. Severity: 🔴 block / ⚠️ should fix / 📝 note.

**🔴 gate — before firing any 🔴, write down the concrete input that triggers it.** Name the specific shape / scale / dtype / arch / value that makes the finding fire (e.g. "at `token_id` > 16M with H=32, D=128 the int32 product exceeds 2^31", or "when the new attribute is absent the `getattr` default silently drops shared-expert slots"). If you cannot state a concrete triggering case, the 🔴 is unproven — **downgrade to ⚠️ ("worth checking") or drop it.** A 🔴 that reads as a definite blocker but names no demonstrable triggering input is exactly how a false positive lands on a maintainer's PR. This gate applies to every rule below — including those whose own text omits an explicit FP self-check (e.g. `rule-catalog.md`'s D9, int32 offset overflow): the same index expression is safe in a capped/small-batch path and unsafe only at a scale you must actually exhibit.

| Category | Core question | Key triggers |
|---|---|---|
| **A. Coverage gaps** | Same bug elsewhere? Shared path other models? | `_opt`, `_prefill_opt`, `_v2`; shared backbone; broad condition |
| **B. Silent bypass** | Every input reaches the right branch? | gated-off param; phase proxy (`max_q`); string alias |
| **C. Hardcoded arch/dtype** | Does the constant break on another GPU or config? | `bf16` fixed; `fp8_e8m0` fixed; `gfx942` assumed |
| **D. Uninitialized state** | Is the buffer clean before kernel launch? | `::empty()`+`atomic`; cudagraph dynamic allocation |
| **E. Cross-repo sync** | Does the consumer know? | new aiter symbol; new param nobody passes; plugin bridge |
| **F. Resource duplication** | Does the change double HBM silently? | new `_preshuffled`/`_quantized` weight alongside original |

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
reason is what makes it checkable ("ok", "fine" are not reasons), with `"at": {"file",
"side", "line"}`, the place you read that shows it -- side `head` or `base`, a file of
that tree and a line of it, or null (`{"file": "atom/x.py", "side": "head", "line":
12}`); the PR text, `head`, null -- which `union` checks as it checks a finding's
place; or, where the evidence is the run's record and not the code (the CI jobs, a
comment), the fact of the run you read: side `run`, a file `artifacts.txt` lists and
a line of it, or null (`{"file": "comments.txt", "side": "run", "line": 106}`). An earlier review's
or an approval's verdict is no place. `N/A` means the rule's trigger is
not in this diff at all (it changes no code of the kind the rule is about: no env var,
no kernel launch), so there is no place to read and none is named; the `why` says what
the diff holds instead. A rule whose trigger IS in the diff and is fine is `CLEAR`, at
the place that shows it -- never a changed line picked to fill `at`. `union` takes the
ledger only with every derived rule (`rules.json`'s `rules`), and a finding only of a
class ruled `FIRE`; a rule whose finding you refuted is `CLEAR`, saying so.
`UNCHECKED` is a check you started and could not finish (a file you could not read, a
chain you could not trace), its `why` what is left. Any rejected line, a `FIRE` or
`FILED` with no accepted finding, or an `UNCHECKED` rule stops `union`, naming each, and
nothing is posted: what nobody checked is the run's to finish, never a verdict for the
author. Finish it (`_panel.py check` names each) and run `union` again. A check the run
cannot finish at all -- the code is not in the clone, it needs a GPU run -- is no
`UNCHECKED`: file it as a finding asking the author for that evidence (K5's class, or
the rule's own), the rule `FIRE` or `FILED`.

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

**Structural verification — the table above is a cheap pre-filter; a clean description does not make the code correct.** When the diff touches code, AI fails in specific *structural* ways. Run these checks and report each as a finding with its `basis` (`verified` or `inferred`), ending in an action verb (per the finding format below):

1. **Hallucinated-symbol sweep.** List every symbol NEW to this diff — function name, kwarg, enum/constant, attribute, import — and grep each against its real definition (aiter API, ATOM module, torch). AI invents plausible names and signatures that do not exist or do not match. Any symbol you cannot locate is a defect until proven real.
   → `🔴 [symbol] on [line] not found in [module] / signature mismatch — confirm it exists or it is a hallucinated API`
2. **Twin divergence (copy-paste half-adapted).** Identify mirrored code — fwd/bwd, v2/v3, prefill/decode, per-arch branches. Compare field by field; any asymmetry (one side int64 the other int32, one masked the other not, one stride order flipped) is an unfinished copy. This is the signature AI bug (cf. `rule-catalog.md`'s D9, its fwd-int32/bwd-int64 case).
   → `🔴/⚠️ [detail] differs between [twin A] and [twin B] — copy-paste left [side] unadapted`
3. **Claim/comment ↔ code, and number provenance.** Does the code actually enforce the invariant the description or a comment asserts? Then take the single most impressive number in the PR and trace it to its source (script output / log line). A number or PR/issue citation you cannot trace is `[unverified]` — never repeat it as fact. (A "1.14x" attributed to aiter#4166 that the PR never claimed is exactly what this catches — verify, do not trust.)
   → `⚠️ [claim/comment] asserted but code does [X]; or [number] not traceable to any output — mark [unverified] and ask for the source`
4. **Safety theater.** For each new `if`/`try`/`assert` guard: is it reachable, will it ever fire, does `except: pass` swallow a real error? AI adds defensive code that is unreachable or silently hides failures. Write the guard's call chain (Step 1, "Reachability is a call chain").
   → `⚠️ guard on [line] is [unreachable / swallows errors] — remove it or make it actually enforce the invariant`
5. **Test calibrated to pass, not to falsify.** Is the reference impl structurally a twin of the kernel (the same bug lives in both, so they always agree)? Is `atol`/`rtol` loosened with no justification? Does it assert against the kernel's own output? AI writes tests that pass rather than tests that could catch a regression.
   → `⚠️ test [name] cannot fail because [mirrored ref / loose tol / self-comparison] — replace with an independent oracle`
6. **Magic constant without derivation.** A new tile size / threshold / epsilon / literal — is there a stated derivation or tuning basis, or does it merely look plausible?
   → `📝 constant [value] on [line] has no stated derivation — ask for the tuning/source basis`

**Write one line per check into `steps.json`'s `"diagnostic"`, keys `"1"` … `"6"`**, each
naming what you looked at and what you found (`clean` alone is not an answer). `union`
will not take your findings without them.

If 3+ table signs OR any structural check above fires: note "elevated AI code risk — recommend thorough review of dispatch logic and full test coverage." Regardless of the table count, when the diff changes code the structural checks are mandatory — a clean, well-written description is itself something AI produces easily.

---

## Step 7 — Free-Form Review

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

Before writing the verdict, answer this one question in full:

**"Is there any correctness risk, resource hazard, or behavioral edge case in this diff that none of Steps 1–7 above caught?"**

If the answer is yes, add it to the findings. Write the answer, yes or no, as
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
in that tree, or null; null for PR text), `sev` (`red`,
`warn`, `nit`, `pre-existing`), `class` (a `rules.txt` id), `problem` (what is wrong and
its impact), `action`, `basis` (`verified` or `inferred`, below), `refutation` (Step
7.6), Step 1a's `missed` / `via` (left out where they do not apply: `missed` only on
old code in a later round, `via` only on a site outside the PR's files), and
`raised_by` when the finding restates, or follows from, a review or comment already on
the PR, whoever wrote it, the PR's author and a bot among them -- an earlier ask it
applies to this code counts, a code owner's rule among them: a list of the id of each
such comment, as `comments.txt` heads it (`id=...`), one or more. A finding cites what the run
holds, never retypes it: `union` refuses an id no comment has, and the card shows the
comment's author and link from the run's facts (never an @-mention), on the line of
the finding a group of duplicates is shown as, with every comment the group restates,
and carries them to the next round. Every text field is one line of at most 2000
characters. The card's `what` is the first finder's; its Validation line is one line of
every fact any finder states -- each job, the author's report (commit, quote, where),
a state with no evidence and its reason -- each once, a fact not every finder states
followed by the names of those that do: a quote whose lines lie within a longer
quote's lines of the same source is those lines, shown once; other words of the author, or a reason worded otherwise,
are shown beside the first, never folded into it ("What you cite and what you say"). A backbone file's Step 4
status is shown by finder, named, where they differ. Every object holds exactly its own
keys -- `steps.json` the sections and entries the skeleton wrote, each entry the
fields its value needs: the skeleton writes `verdict` / `status` and `why`, and you add
a ledger entry's `finding` on FILED and `at` on CLEAR, a backbone entry's `at` on
COVERED, nothing else -- and a key nothing reads is refused,
never dropped unseen. A refusal means a step did not happen: go back to it rather than
reporting.

**Output rules (strictly enforced):**
- Run Steps 1–7 internally. Do NOT narrate steps, do NOT show checklists, do NOT show which rules fired.
- Write only `card.json`, `steps.json` and `findings.jsonl`. `_panel.py` renders the card
  from them and the vote; the `scope` gate adds the Scope line. Never type a Review,
  Coverage, Scope or Panel line: the Review line's verdict and count are computed from
  what survived.
- `what` is one sentence, written for a reviewer who hasn't read the diff.
- `red`/`warn` (🔴/⚠️) are Important, `nit` (📝) a Nit (at most three are posted),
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
your words.
- a run you read → `"run": {"jobs"}`: the CI jobs you read, each once, by its check
  run `id` in `ci/check_runs.json` (what each showed is its conclusion there, never
  your words; what it leaves unexercised is a finding, not a gloss) -- a job at this
  head that ran to a result (`success`, `failure` or `timed_out`; a skipped, cancelled
  or unfinished one is no evidence, and refused). The card renders each job's name, linked
  to the job, and its conclusion from that file; you never type them. A job is read
  when you read its own record there (and its log, for a failed one `fetch.sh` fetched:
  a green job has no log in the run, and its record is what there is). A workflow's
  conclusion in `ci/runs.json` alone is not a run you read: one whose every job was
  skipped concludes `success`. Not a finding, not clearance either.
- numbers the author reports from a run you did not see (the PR body, a comment) →
  `"author": [{"sha", "numbers", "where"}, ...]`, one report each place they said one
  (the body's table and a later comment at the head are two; cite each that bears on
  this head): `where` is `PR body` or the id of the review
  or comment they said it in (as `comments.txt` heads it), and `numbers` the author's
  own words there, quoted as whole lines of it: one line, or consecutive lines as they
  stand (blank lines aside -- a table's header and a data row take the `|---|` row
  between them), joined by a space, each line's leading spaces and any run of spaces
  one space, a table row with its pipes -- never a summary, a word or a half-line:
  `union` refuses a quote that is not whole lines the source holds. `sha`
  is the commit the author says they ran, as they name it (7 to 40 lowercase hex
  digits), or `unstated` when they name none by hash (a commit named in words is in the
  quote): a claim, not a run you read, and not `NOT RUN` either. The card names the commit as git resolves it and says what it is to this
  PR -- a commit of this PR, of the base, one off the head's history (an earlier
  revision or another branch), or one the run does not hold -- a fact for the author,
  never a reason to refuse the claim.
- triage requires no runtime evidence (`validation.txt`) → `"none": {"kind": "N/A",
  "why"}`; never `NOT RUN` here, there is no gap to report.
- triage requires it and no run at this head exists → `"none": {"kind": "NOT RUN",
  "why"}`, e.g. `ships no test target`: a gap in the evidence, which an action may ask the
  author to fill with ONE run.
- `N/A` and `NOT RUN` are different facts, and `union` holds each to triage's
  requirement: `N/A` = nothing to validate, `NOT RUN` = something should have been
  validated and wasn't. Nor is `author-reported` a run you read: you saw the numbers, not
  the run.

Each finding must have **three parts**, the first two in `problem`, the third in `action`:
1. **Problem** — what exactly is wrong, at `file`/`line` of the head (or the PR-body sentence); never a guess from a name
2. **Impact** — what goes wrong at runtime if this is not fixed (wrong output / crash / OOM / perf regression)
3. **Action** — end with a verb phrase: "Author must [do X]" or "Reviewer should ask [Y]", in plain words (the card shows every field as code, where `**` stays two literal asterisks) — no verb = incomplete finding, do not include. If the impact was reasoned about rather than observed, name the check from `how_to_confirm.txt` in WORK.

**Severity is REVIEW.md's scale, decided by what the finding shows.** Important (`warn`;
`red` with a concrete input that makes it fire) is a break this PR brings in that the
finding shows at its place: a REVIEW.md rule (the K classes, `rules.txt`'s `review-md`
family) broken -- a test that is missing, a false sentence in the squash text, a
default-path cost measured -- or, in any other class, a defect (wrong output, crash,
hang, lost data). What the finding cannot show -- a cost estimated, not measured; a
question it asks the author to check (`"basis": "inferred"`) -- is `nit`, whatever its
class, as are a maintainability point or a missing test no REVIEW.md rule names. A
defect already on main is `pre-existing`. The panel ranks no finding
above where its finder put it unless a reader gives the reason (`sev_why`).

**Every finding states its `basis`, and never ships a root cause you only inferred.**
- `"verified"` — traced to the actual code/evidence chain, at its place.
- `"inferred"` — plausible but unconfirmed (a mechanism you could not trace to the end,
  a cost you estimated): frame it as a question for the author. `union` refuses an
  inferred finding ranked `red` or `warn`, a reader cannot raise one there, and the card
  shows it as one to check.
A finding that stops at "likely / probably the root cause" without an evidence chain is
not shippable as Important -- trace it to `verified`, or file it `inferred`, a nit.

Do NOT use rule codes (B1, D4, A1…) in `problem` or `action` — they are internal labels; `class` carries the id and is never shown.

**When the action is "run something", ask for ONE run.** Name the smallest run that would
change the verdict and the result that settles it; offer "or name the existing run that covers this".
A same-node A/B is one run, a third arm or extra metrics a matrix. Cost, not hedging: a real BLOCK still blocks.

Examples of good findings:
- `🔴 deepseek_v2.py:1245 changes torch.zeros → torch.empty, but the old comment explicitly says "trailing pad must be zero for asm reader" and the new comment claims "never read" — if padding IS read, every quantized token in the batch gets corrupted output silently. Author must cite the asm spec or a test proving padding is not read.`
- `⚠️ PR claims 1.3–1.5x speedup but the benchmark starts after shuffle_weight() completes — users pay that cost on every cold start. Author must re-run with shuffle_weight included in the timing window and confirm the speedup holds.`
- `⚠️ Chunked indexer logic is copy-pasted verbatim into deepseek_v2.py and deepseek_v4.py with only variable names changed — if v4's variable semantics differ, the formula silently produces wrong KV offsets for all v4 callers. Author must confirm correctness was verified independently under v4's variable layout.`
- `📝 No corresponding ATOM consumer PR mentioned. Reviewer should ask who will pass emit_bf16=True to activate this path.`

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
`prior.jsonl`, and `"note"` when the finding stands but gets something wrong -- its
Action (a fix that breaks a sibling path or asks too much), or a detail of its account
(a count, a claim that holds only in part); a `why` is not on the card for a finding
kept (the card shows a note, by seat, with the finding it was written on and beside
that finding's Action: under its own line, which shows the Action; or, when it folds
into another, under its id on that one's line, after its Action; or under a still-open
line, after the Action the last round's block carried -- never as said of another
finding). A ballot votes on
every finding, each row holding those keys and no other; a reader checks it before it
stops (`_panel.py check-ballot "$WORK"
reader-<k>`). When every reader has exited, the gate reads the ballot of every seat
under `$WORK/seats` once: a seat with no ballot, or one with a line that is no vote or
that stops short of a finding, stops the gate (BALLOT NOT TAKEN, naming each): run that
reader again, never a card from the seats that remain. A majority of the seats decides
each finding and its severity: posted at the severity a majority gave, killed, or
folded into the posted finding it duplicates -- a fold is a decision too: short of a
majority marking it a duplicate, a finding is posted as its own, never folded on one
reader's word. A finding whose vote or severity is short
of a majority (one seat each way, say: one reader of two lowering an Important to a
Nit) stops the gate (NO MAJORITY, naming each; `panel_tally.json` holds the votes): no
tie-break decides for the panel; seat another reader and run the gate again. A seat
made, or a ballot checked, after a gate deletes that gate's card, so no card decided
without it is left to post. When the union holds no finding and the last round left
none open, there is nothing to vote on: `seat` refuses, and the gate runs with no seat.

---

## Step 8 — Verdict

Once both finders have exited:

```bash
S=<the repository's top level>/.claude/skills/review-pr   # absolute: any directory works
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
`UNCHECKED`, each `CLEAR` and `COVERED` at a place the run holds. Any line it rejects, and any finder whose `card.json` or `steps.json` fails,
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

Coverage: [rules.json's coverage verdict]
Scope: [the scope gate's, with the round and the range it read]
Validation: [CI read at this head — [`<job name>`](<job link>): <conclusion>[ (<finder>)], ...][; <author's>[ (<finder>)]][; N/A — `<none.why>`[ (<finder>)] | NOT RUN — `<none.why>`[ (<finder>)]], each fact once, `(<finder>)` after one not every finder states
Panel: <f> finder(s)[ (`no PR file list, so no file-scope or backbone-entry check`)]; [<s> verifier seat(s) (<seats>), <q> needed[ (one reader: no severity was checked by a second)] | no verifier seat: nothing to vote on]; <n> found, <p> posted, <k> killed[, <d> folded into another][, <r> restated a finding still open][, <o> old code below Important][, <c> Nit(s) over the cap of 3 not shown (`<id>`, ...[; <j> folded into them])][; <o> open from the last round: ... still open, ... closed]
[Finders differ on Step 4 for `<path>`: <status> (<finder>), <status> (<finder>).]
[Round <N>: an Important finding is still open after <N-1> rounds -- reconsider the approach rather than patch it again.]
[Filed under `<id>`, which is not on this card (killed | old code below Important | over the cap of 3 Nits): <rules> -- re-check that rule's concern on its own.]

🔴 `file:line`[ (base tip)] `[problem]` `[action]`[ (old code, missed in an earlier round)][ (also raised by [`<login>`](<comment link>), ... -- every comment it and its folds restate)] [`r<round>.<k>.<n>`]
  [↳ <seat> notes: `<its note>`]
  [↳ also `<id of a finding folded into it>`[ at `<its file:line>`, when not this one's]
    [↳ its action: `<that finding's action>`
    ↳ <seat> notes: `<that finding's note>`]]

**Still open from an earlier round:**
⚠️ `file:line`[ (base tip)][ (inferred: to check)] `[problem, as that round carried it]`[ (also raised by [`<login>`](<comment link>), ... -- as carried, and a repeat's)] [`<its id>`]
  [↳ its action: `<its action, as that round carried it>`
  ↳ <seat> notes: `<its note>`]
  [↳ also `<id of a new finding restating it>`[ at `<its file:line>`]
    [↳ its action: `<that finding's action>`
    ↳ <seat> notes: `<that finding's note>`]]

**Closed this round:**
🔴 `file:line` `[problem, as that round carried it]` [`<its id>`] — `[the closing reader's why]`
```
`<author's>` reads: author-reported, at `<commit>` (<what it is to this PR>) —
`<the author's words, quoted>`, in the PR body | in [`<login>`](<link>)'s comment; with
"commit not stated" in place of the "at ..."
part when the author names none. `<pre>` is `; <p> pre-existing, not this PR's` when
pre-existing findings are posted (and then no "nothing to fix"). A finding's id is
`r<round>.<k>.<n>`: `<k>` the finder's place among the finders union
took (`finder-a` 1, `finder-b` 2 when both are there), `<n>` the finding's line in that
finder's `findings.jsonl`. A Nit the cap cuts is off the card whole, with what folded
into it and any reader's word on it: the Panel line names its id.

---

## When a review misses something

Fix the source, not the instance: `REVIEW.md` when a failure shape is new,
`_rules_data.py` when a place to look is missing (the miss may be its example), a gate
when a step can be skipped.
Commit: `review-pr: add R[NAME] — [one line]`.

**Keep this file short:** it holds only the prose every review needs. Conditional
content goes in `_rules_data.py` and reaches the reviewer through `triage.py expand`;
executable content goes in a script and gets called. Provenance lives in `references/README.md`, not here.
