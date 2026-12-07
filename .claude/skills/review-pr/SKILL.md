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

## Step 1 — Fetch

**Read `REVIEW.md` at the repo root first.** The code owners wrote it: what failure looks
like in each part of ATOM, how a finding is written, and which paths to skip. `rules.md`
family K turns each of its lines into a place to look; CLAUDE.md and `docs/` say how ATOM
works.

```bash
WORK=$(mktemp -d "${TMPDIR:-/tmp}/review-pr-XXXXXX")
REVIEW_WORK="$WORK" .claude/skills/review-pr/fetch.sh "$PR"   # writes into $WORK
```

`fetch.sh` writes the diff, `pr_meta.json` (title, body, reviews, comments, base, head),
GitHub's file list, the Step 1b artifacts, `rules.txt`, the prior and inline reviewer
comments (`comments.txt`), how to confirm a finding (`how_to_confirm.txt`) and the list of
what it wrote (`artifacts.txt`) into `$WORK`. Read the diff, the
PR body and every prior comment before proceeding. It fetches facts. Nothing in this review
builds, runs a test or reruns CI: CI logs and JUnit reports are evidence to read (K5), in `$WORK/ci/` (`ci/manifest.json`).

**Cross-file verification — before reporting any kernel/dispatch finding.** The diff shows changed lines, not the whole story. Grep the entire symbol family (`.cu` + `.cuh` + `.h`, or the whole module), not just files in the diff — sync/fence/atomics or the "other half" of a scatter often live in a header, and dispatch/else-branch completeness must be read in the full function, not the hunk. A "no synchronization" or "missing branch" finding based only on the diff is how false positives happen.

**Classify every CI failure before blaming the PR.** A red check is not automatically the PR's fault:
- Read the failed step/service (`ci/manifest.json`'s `failed_jobs`, each log's end). An external `docs/readthedocs.com` build failing on a `.claude/`-only or code-only change is unrelated infra (those files do not feed the RTD sphinx docs) — do not treat it as a content failure (ATOM#1549).
- Compare against main: if main fails the same job in the same window, it is baseline/flaky, not a regression introduced here.
- Expired CI logs (the manifest's `not_available`: `HTTP 410 Gone`) on old runs mean the failure is months-stale and meaningless against today's main — ask for a rebase + fresh run instead of quoting it.

---

## Step 1a — Depth and round

**Depth** is `rules.txt`'s `depth:` line (`_atom_triage.py depth`; a `.py` or `.sh` under
`.claude/` is code). Deep when the diff holds a product file that is Tier 1/2, FlyDSL or
under a kernel path, one `ast` finds importing triton (or cannot parse), or one that is not
Python (C++, HIP, Rust, a shell script; a binary one named `binary, unread`) unless the
base's `.gitattributes` declares it `review-depth=data`; or when it adds over 300 lines. Quick
only when no product file changes (prose, tests, build/CI only); Standard otherwise. Deep
reads every changed file whole, not its hunks.

**Round** is on the Scope line in `scope.json`. `_scope.py` counts it from the GraphQL
reviews (`reviews.jsonl`) of the bot's login alone: one more than the `round` in the
newest of them carrying a valid hidden block (1 when none does). No other review is a
round, a card a maintainer posts by hand included. The last round's open findings are in
`prior.jsonl`, read from the bot's newest review's block.
- Round 1, a round whose last reviewed head is gone, or one whose newest review lost its
  block or was edited (an edited review carries no block and is no round; the Scope line
  says so; review it at Deep): review the whole diff, and name each bug's class (K8) so
  the author fixes every instance in one round.
- Later rounds: review `range_diff.txt` (`git range-diff` from the last reviewed head,
  rebase-safe) and re-check each finding in `prior.jsonl` at head. `steps.json`'s
  `"priors"` gives every one of its ids a disposition -- `{"disposition": "fixed" |
  "still_open" | "withdrawn", "why"}`, `why` the evidence it is fixed or the reason it is
  withdrawn -- or `union` refuses it. It decides nothing: it is your evidence for the
  readers (Step 7.7), whose majority keeps the finding open -- carried, listed apart,
  counted by its severity -- or closes it. Never refile one as a new finding (the readers
  mark a restatement `duplicate_of` its id, and it is carried, not posted twice). From round 4
  with an Important finding still open, the card asks the author to reconsider the
  approach.
- Every round: a finding is in a file of the PR (round 1) or of the delta (later), or
  is refused -- unless it is Important old code marked `"missed": true` (round 2 on),
  or a K2, K3 or K8 site whose `"via"` names the file of the PR or delta that makes it
  wrong. The PR text is always in scope.

---

## Step 2 — Semantic Understanding (answer before rules)

**Write the five answers into `$WORK/steps.json`'s `"answers"`, keys `"Q1"` … `"Q5"`,
one line each.** `_panel.py union` will not take your findings without them — an
inline `_Answer:_` blank left nothing behind, so a review that skipped this step read
as identical to one that did it. (`steps.json` is there before you start, with every key
and entry `union` asks for, empty: fill each in place, and keep every key.)

**Q1 — What specifically changed computationally?**
Not "improves MLA" — which kernel path, what data flow, what formula?
_Answer:_

**Q2 — Hardware + model scope: which arch(es), which model family/families?**
gfx942 / gfx950? DeepSeek V3 / V3-0324 / Kimi K2.5 / GPT-OSS / GLM? TP config?
_Answer:_

**Q3 — Does this introduce or modify aiter op usage?**
New `from aiter import X`? New kwargs on existing aiter calls? Removed aiter calls?
_Answer:_

**Q4 — Performance claim: what is the mechanism?**
Not "faster" — WHY? (fewer kernel launches, fused allreduce+norm, better tiling?)
_Answer:_

**Q5 — Does the description explain WHY or only WHAT?**
"Enable ar+norm+quant fusion" = surface. "Eliminates 2 intermediate HBM round-trips between
allreduce, rmsnorm, and quant by calling the aiter fused kernel" = understanding.
_Answer:_

---

## Step 3 — PR Type Classification

**The rule set this PR is actually adjudicated against is `$WORK/rules.txt`**, derived by
`triage.py rules` in Step 1b and adjudicated in Step 7. Every rule id this step's checklist
names below is pre-pipeline prose, carried over from before Step 1b existed: it is a reading
aid for the human classifying the PR, not a derivation, and some of the ids it names (HK3)
are not emitted by the current deriver at all -- see `MAPPING.md`'s "deliberately never
derived" list. Treat this checklist as a prompt for what to look for, not as a citation of
what will appear on the card.

- [ ] **Performance optimization** → check for a benchmark number with units (ms, tokens/s,
  TFLOPS, %; accuracy tables and screenshots do not count), production shapes (not only
  M≤256 or a single token), reproduction info (test command, ROCm version, GPU, TP/PP/DP/
  DCP/EP config), and whether the timing window excludes a cost real users pay on every
  call or cold start (read them in the PR body and in the tests it adds)
- [ ] **New aiter op usage / aiter API change** → E1 (aiter dep), B5 (param added/removed/renamed propagation), B6 (new kwarg unhandled by all ATOM dispatch branches?), E3 (dead param)
- [ ] **API signature change** (param added / removed / renamed in an ATOM function or base class, default or return type changed) → B5 (propagation to all receivers), E1 (aiter dep if aiter-side), E2 (plugin bridge sync)
- [ ] **New constexpr / routing flag / new attribute key added** → B6 (do ALL dispatch branches handle the new value, or assert on it?), C3 (new arch string literal?)
- [ ] **Model integration** (`atom/models/*.py`) → A2 (shared backbone coverage), Step 4 risk
- [ ] **Dispatch logic change** → B1 (silent bypass), B2 (phase proxy), B6 (new value unhandled?), A3 (scope too broad)
- [ ] **cudagraph / capture path** → B3 (cudagraph compatibility)
- [ ] **Plugin / vLLM / SGLang interface** → E2 (bridge sync)
- [ ] **Config / tuning** → A2 (other GPU archs), A3 (scope too broad)
- [ ] **Bug fix** → A1 (sibling variant), HK3 (regression test); root cause explained?
- [ ] **FP8 / quantization** → C1 (fnuz by dtype), C2 (dtype hardcoded)
- [ ] **Weight transform / new weight attr** → F1 (double HBM pin)
- [ ] **Async / multi-stream / weight prep** → G1 (stream sync missing), G1b (blocking queue.get without timeout in serving code)
- [ ] **New if/elif dispatch with variable assignment** → D1b (UnboundLocalError on uninitialized path)
- [ ] **New `@compile_ops` / `torch.library.custom_op`, or change to an op's return dtype/arity** → D6 (fake dtype/shape matches real op?)
- [ ] **Kernel launcher / buffer-offset or index arithmetic (long-context or large-batch path)** → D9 (int32 overflow at production scale)
- [ ] **New aiter / C-extension kernel call** → D8 (contiguous check)
- [ ] **Removes or reverses a zero-init / assert / `.contiguous()` / documented invariant** → D4 (invariant reversal cited?)

---

## Step 4 — Backbone File Risk Assessment

**Write one entry per backbone file this diff touches into `steps.json`'s
`"core_files"`: `"<path>": {"tier": "TIER1"|"TIER2"|"TIER3", "status":
"COVERED"|"GAP"|"N/A", "why": "<reason>"}`** — `union` requires one for every Tier 1/2
file in `rules.json`'s `tiers`, at that tier, and refuses one for a file the PR does not
change. Only backbone files (Tier 1, 2, or
Tier-3-by-Q4) get an entry; the `N/A` answers "do findings for THIS tier apply", not "is
this file backbone". With none in the diff, `"core_files"` is `{}`. This step was prose
only, so a review that skipped it was textually identical to one that performed it.

**What makes an ATOM file "backbone"?** Apply these questions to any file in the diff.

```
Q1 — Tier 1 test: Is this file executed on EVERY forward-pass request,
     regardless of which model is being served?
     (model_runner, engine_core, scheduler, config = YES)
     → YES → Tier 1 (system-critical: every inference is affected)

Q2 — Tier 1 alt: Is this file a base class inherited by >2 production model
     implementations, so a bug here affects all of them even if the PR says
     "model-specific fix"?
     (deepseek_v2.py is base for DSv2/V3/V3-0324/Kimi = YES)
     → YES → Tier 1

Q3 — Tier 2 test: Does this file implement an op (attention, linear, norm, MoE)
     that is shared across >1 model family, where a correctness bug
     silently produces wrong results for all users of that op?
     (attention_mla.py, linear.py, moe.py = YES)
     → YES → Tier 2

Q4 — Tier 3 note: Is this a plugin bridge file (vllm/*.py, sglang/*.py)?
     → Tier 3 by blast radius, but HIGH VISIBILITY — only plugin users
       are affected, but those users see the API break immediately.

Otherwise → Tier 3 (model-specific or kernel-specific).
```

Key difference from aiter: ATOM has no `import atom` — Tier 1 is defined by
"executes on every request" or "base class for multiple model families", not by import chain.

The table below is the current snapshot; Q1–Q4 classify new files not yet listed. A row
whose File column ends in `/` is a directory entry — every file under it counts, not just
the one it happens to name today. `atom/models/deepseek_v4.py` was a Tier-2 row here until
it became the package `atom/models/deepseek_v4/` on origin/main; the old exact-file row
could then never match a diff again, so the corefiles gate silently stopped demanding a
Step 4 line for it. Measured with `git log --since=2026-04-27 --name-only --pretty=format:
origin/main -- atom/`, aggregated two levels deep, over the last six months: `atom/model_ops/attentions`
396 commits (only the single file `aiter_mla.py` was covered), `atom/plugin/sglang` 328,
`atom/plugin/vllm` 323, `atom/models/deepseek_v41` 165, `atom/model_ops/v4_kernels` 138,
`atom/models/deepseek_v4` 115 — several hotter than every current Tier-2 entry except
`moe.py`. The plugin directories are deliberately not rows here: SKILL.md's own Q4 already
puts a plugin bridge file at Tier 3, and `derive()`'s `plugin-bridge` family already fires
on exactly `atom/plugin/`; adding them here would make the same PR derive both
`tier2-shared-op` and `plugin-bridge` for the same reason.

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
- [ ] List every function/method changed. Grep for callers: `grep -r 'def <name>' atom/models/ atom/model_engine/`. If any caller not mentioned in the PR exists, flag it.
- [ ] For `deepseek_v2.py`: run `grep -rn 'def <changed_method>' atom/models/` — does any subclass override it differently? If not overridden → all DSv2/V3/V3-0324/Kimi are affected.
- [ ] Is there an integration test (full forward pass, not unit test alone) exercising this path after the change? If not, say so in a 📝 — the id is internal
- [ ] State explicitly: if this change is wrong, what breaks? (crash / silent wrong value / OOM / cudagraph break) and how would it be detected?

For **Tier 2** files (every Tier 2 row of the table above: moe, scheduler, attention_mla, attentions/, linear, attention_mha, layernorm, deepseek_v4/, deepseek_v41/, v4_kernels/):
- [ ] Which model families use this op/file? List them. Is at least one from each family tested?
- [ ] Are production shapes covered? (TP=4, TP=8, decode single-token, prefill ISL≥4096)
- [ ] Does the change affect the FP8 path, the BF16 path, or both? If both, are both tested?

**AI code red flag — verbatim duplication across backbone files:** If the same algorithmic block appears in 2+ backbone files with only variable names changed (same formula, same comments, same structure), ask: was each file's invariant verified independently, or was the fix copy-pasted? See D5.

---

## Step 5 — Rule Checklist

Six failure categories — work all six in order. Severity: 🔴 block / ⚠️ should fix / 📝 note.

**🔴 gate — before firing any 🔴, write down the concrete input that triggers it.** Name the specific shape / scale / dtype / arch / value that makes the finding fire (e.g. "at `token_id` > 16M with H=32, D=128 the int32 product exceeds 2^31", or "when the new attribute is absent the `getattr` default silently drops shared-expert slots"). If you cannot state a concrete triggering case, the 🔴 is unproven — **downgrade to ⚠️ ("worth checking") or drop it.** A 🔴 that reads as a definite blocker but names no demonstrable triggering input is exactly how a false positive lands on a maintainer's PR. This gate applies to every rule below — including those whose own text omits an explicit FP self-check (e.g. D9): the same index expression is safe in a capped/small-batch path and unsafe only at a scale you must actually exhibit.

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
per rule id:** `"<RULE-ID>": {"verdict": "FIRE"|"CLEAR"|"N/A", "why": "<file:line or the
condition you looked at>"}`.

`CLEAR` means you looked and it does not apply *to this diff*; it is a claim, and the
reason is what makes it checkable ("ok", "fine" are not reasons). `union` takes the
ledger only with exactly the derived rules (`rules.json`'s `rules`), a `FIRE` only with
a finding line of that `class`, and a finding only of a class ruled `FIRE`; a bad
finding line is rejected alone, and an Important one leaves the review NOT VERIFIED; a
rule whose finding you refuted is `CLEAR`, saying so.

**The rule bodies are not in this file.** `$WORK/rules_expanded.txt`, written by
`triage.py expand`, holds the full text of exactly the rules this diff derives — read
that. All of them live in `rules.md`; the median PR needs a fraction of their lines,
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
| Root cause of bug fix explained? | "fix the issue" without mechanism → AI guess |
| "Test Plan" / "Test Result" section left as template placeholder? | Untested PR, AI-generated description |
| `sys.path.insert` or `sys.path.append` at module level? | Global state leak — use relative imports |
| PR description footer says "🤖 Generated with Claude Code" or similar AI attribution? | Author may not understand the change — elevate review priority on dispatch logic and test coverage |

**Structural verification — the table above is a cheap pre-filter; a clean description does not make the code correct.** When the diff touches code, AI fails in specific *structural* ways. Run these checks and report each as a finding tagged `[verified]`/`[inferred]`, ending in an action verb (per the finding format below):

1. **Hallucinated-symbol sweep.** List every symbol NEW to this diff — function name, kwarg, enum/constant, attribute, import — and grep each against its real definition (aiter API, ATOM module, torch). AI invents plausible names and signatures that do not exist or do not match. Any symbol you cannot locate is a defect until proven real.
   → `🔴 [symbol] on [line] not found in [module] / signature mismatch — confirm it exists or it is a hallucinated API`
2. **Twin divergence (copy-paste half-adapted).** Identify mirrored code — fwd/bwd, v2/v3, prefill/decode, per-arch branches. Compare field by field; any asymmetry (one side int64 the other int32, one masked the other not, one stride order flipped) is an unfinished copy. This is the signature AI bug (cf. D9's fwd-int32/bwd-int64 case).
   → `🔴/⚠️ [detail] differs between [twin A] and [twin B] — copy-paste left [side] unadapted`
3. **Claim/comment ↔ code, and number provenance.** Does the code actually enforce the invariant the description or a comment asserts? Then take the single most impressive number in the PR and trace it to its source (script output / log line). A number or PR/issue citation you cannot trace is `[unverified]` — never repeat it as fact. (The sibling aiter skill's P5 once shipped a fabricated "1.14x" for aiter#4166 that the PR never claimed — verify, do not trust.)
   → `⚠️ [claim/comment] asserted but code does [X]; or [number] not traceable to any output — mark [unverified] and ask for the source`
4. **Safety theater.** For each new `if`/`try`/`assert` guard: is it reachable, will it ever fire, does `except: pass` swallow a real error? AI adds defensive code that is unreachable or silently hides failures.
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
opened and what it said. Attack the fix as well as the finding: an Action that would
break a sibling path, add default-path cost or break `REVIEW.md` is wrong, and the
finding does not ship until its Action holds.

## Step 7.7 — Independent refutation

**Readers who have not seen your reasoning vote on every finding**, with the findings
false until defended. `_panel.py union` numbers them in `$WORK/union.jsonl`, beside the
last round's open findings (`"prior": true`, with each finder's disposition), which the
readers decide alike: SURVIVED keeps one open, KILLED closes it. For each
reader, `_panel.py seat "$WORK" reader-<k>` makes its own directory (the union, the
diff, the PR, the rules, `prior.jsonl` and the two trees, nothing of yours); spawn the
readers at once, each given only `prompts/refuter.md` as `VOTER=reader-<k> render.sh
refuter <its seat>` renders it. Each writes `ballot.jsonl` in its seat, one `{"id",
"vote": "SURVIVED"|"KILLED", "why"}` a finding, adding `"sev"` when it ranks the
severity otherwise and `"duplicate_of": "<id>"` when the finding repeats another one
or an open finding in `prior.jsonl`. When every reader has exited, the gate is told
the seats you made and reads each ballot once. A majority of those seats
decides: posted at the severity most of them gave, killed, or folded into the posted
finding it duplicates; short of a majority it is held back, never posted, so with no
reader nothing is posted. Run as many readers as the run's verifiers (one by default).
`rules.md` § Refutation has why.

---

## Step 8 — Verdict

**You write `$WORK/card.json`, `steps.json` and `findings.jsonl`; scripts write the
card.** `card.json` is `{"what": "<one sentence for a reviewer who has not read the
diff>", "validation": "<the line after the colon>"}`. `findings.jsonl` is one JSON
object a finding (`_panel.py` lists the fields): `file` (a path, or `PR title` / `PR
body`), `side` (`head`, or `base` for a K3 caller only the base tip has: linked there,
never inline; no other class is on the base), `line` (a line of that file
in that tree, or null; null for PR text), `sev` (`red`,
`warn`, `nit`, `pre-existing`), `class` (a `rules.txt` id), `problem` (what is wrong and
its impact), `action`, `refutation` (Step 7.6), and Step 1a's `missed` / `via`.
Every text field is one line of at most 2000 characters. A refusal means a step did not
happen: go back to it rather than reporting.

```bash
S=.claude/skills/review-pr
python3 $S/_panel.py union "$WORK" "" "$WORK"   # ids, and steps.json checked
# Step 7.7: a seat per reader, the readers vote and exit, then:
python3 $S/_panel.py gate "$WORK" reader-1   # every seat you made; green: card.md is it
gh api repos/ROCm/ATOM/pulls/<N>/reviews -f event=COMMENT -F body=@"$WORK/card.md" \
  -f commit_id="$(jq -r .headRefOid "$WORK/pr_meta.json")"   # the head it read
```

`union` checks each value's type and place (the file and line exist in the tree `side`
names, the file is in scope, the class is derived and ruled FIRE) and that `steps.json`
disposes of every prior open finding, answers every question and check, assesses each
backbone file at its tier, and rules on exactly the derived rules. The gate reads every
file it decides from once, decides each
finding from the ballots of the seats named, and writes `verdict.json` and `card.md` with
the Scope line `fetch.sh` recorded; green only when the seats voted and the scope is
whole (GitHub's file list, git's diff and your `pr.diff` agree at the head).

**Who is trusted.** By hand, this is your Claude Code session: you, your readers
(Claude Code subagents) and your shell are trusted alike and nothing is sandboxed; the
gate checks types, places and the vote, not intent. The bot (`run_one.sh`) runs every
finder and reader in its own sandbox (`_sandbox.sh`): it writes only its own directory,
reaches no host but the model endpoint and, live, api.github.com (`_net_test.sh`; CI
evidence is `fetch.sh`'s, `_ci_test.py`), and holds no credential but a live review's
read-only job token, and the gate reads
only what the script and those directories hold.

**Output rules (strictly enforced):**
- Run Steps 1–7 internally. Do NOT narrate steps, do NOT show checklists, do NOT show which rules fired.
- Write only `card.json`, `steps.json` and `findings.jsonl`. `_panel.py` renders the card
  from them and the vote; the `scope` gate adds the Scope line. Never type a Review,
  Coverage, Scope or Panel line: the Review line's verdict and count are computed from
  what survived.
- `what` is one sentence, written for a reviewer who hasn't read the diff.
- `red`/`warn` (🔴/⚠️) are Important, `nit` (📝) a Nit (at most three are posted),
  `pre-existing` a defect already on main, which never decides the verdict. Formatting
  or naming taste is not a finding.
- `validation` is mandatory, one line; it renders as `Validation: <validation>`. Never
  omit it: silence on it reads as clearance.

The card as `_panel.py` renders it (`verdict.json` holds the same, as data):
```
Review: [✅ LGTM — 0 Important, 0 Nit, nothing to fix | ⚠️ NEEDS WORK — <n> Important, <m> Nit | 🔴 BLOCK — <n> Important, <m> Nit | ⏸ NOT VERIFIED — <k> finding(s) held back, none posted][; <j> still open from an earlier round, each counted by its severity]

**[what]**

Coverage: [rules.json's coverage verdict]
Scope: [the scope gate's, with the round and the range it read]
Validation: [<the run you read> — <where: CI job and run id at this head, or the PR's posted numbers> | N/A — no runtime surface changed | NOT RUN — <reason>]
Panel: [finders, verifier seats, and how many findings were posted, killed, held back]

🔴 `file:line` [problem] [action] [r<round>.<finder>.<n>]

**Still open from an earlier round:**
⚠️ `file:line` [problem, as that round posted it] [r<round>.<finder>.<n>]

**Closed this round:**
🔴 `file:line` [problem, as that round posted it] [r<round>.<finder>.<n>] — [the closing reader's why]
```

**You run nothing: no build, no test, no benchmark.** The evidence is a run someone else
made that you READ — a CI job at this head (K5), or the numbers the PR posts. Pick
exactly one state, never blend them:
- a run you read → `<the run> — <where>`: not a finding, not clearance either.
- triage decided no runtime surface changed → `N/A — no runtime surface changed`; never
  `NOT RUN` here, there is no gap to report.
- required but no run at this head exists → `NOT RUN — <reason>`, e.g. `NOT RUN — ships
  no test target`: a gap in the evidence, which an action may ask the author to fill
  with ONE run.
- `N/A` and `NOT RUN` are different facts, never merge them into one word: `N/A` = nothing
  to validate, `NOT RUN` = something should have been validated and wasn't.

Each finding must have **three parts**, the first two in `problem`, the third in `action`:
1. **Problem** — what exactly is wrong, at `file`/`line` of the head (or the PR-body sentence); never a guess from a name
2. **Impact** — what goes wrong at runtime if this is not fixed (wrong output / crash / OOM / perf regression)
3. **Action** — end with a verb phrase: "**Author must** [do X]" or "**Reviewer should ask** [Y]" — no verb = incomplete finding, do not include If the impact was reasoned about rather than observed, name the check from `how_to_confirm.txt` in WORK.

**Tag every finding [verified] or [inferred], and never ship a root cause you only inferred.**
- `[verified]` — traced to the actual code/evidence chain.
- `[inferred]` — plausible but unconfirmed; say so and downgrade to "worth checking," do not assert it as the cause.
A finding that stops at "likely / probably the root cause" without an evidence chain is not shippable — either trace it to [verified] or label it [inferred] and frame it as a question.

Do NOT use rule codes (B1, D4, A1…) in `problem` or `action` — they are internal labels; `class` carries the id and is never shown.

**When the action is "run something", ask for ONE run.** Name the smallest run that would
change the verdict and the result that settles it; offer "or name the existing run that covers this".
A same-node A/B is one run, a third arm or extra metrics a matrix. Cost, not hedging: a real BLOCK still blocks.

Examples of good findings:
- `🔴 deepseek_v2.py:1245 changes torch.zeros → torch.empty, but the old comment explicitly says "trailing pad must be zero for asm reader" and the new comment claims "never read" — if padding IS read, every quantized token in the batch gets corrupted output silently. **Author must** cite the asm spec or a test proving padding is not read.`
- `⚠️ PR claims 1.3–1.5x speedup but the benchmark starts after shuffle_weight() completes — users pay that cost on every cold start. **Author must** re-run with shuffle_weight included in the timing window and confirm the speedup holds.`
- `⚠️ Chunked indexer logic is copy-pasted verbatim into deepseek_v2.py and deepseek_v4.py with only variable names changed — if v4's variable semantics differ, the formula silently produces wrong KV offsets for all v4 callers. **Author must** confirm correctness was verified independently under v4's variable layout.`
- `📝 No corresponding ATOM consumer PR mentioned. **Reviewer should ask** who will pass emit_bf16=True to activate this path.`

Examples of bad findings (too vague, missing action verb):
- `⚠️ Missing perf numbers` — no impact, no action
- `🔴 D4 violation` — rule code means nothing to a reviewer
- `⚠️ The benchmark may not include setup cost` — no "Author must" conclusion

---

## When a review misses something

Fix the source, not the instance: `REVIEW.md` when a failure shape is new, `rules.md`
when a place to look is missing, a gate when a step can be skipped. The miss itself
goes into `evals/cases.yaml`, the regression set of confirmed misses and clean PRs; it
may also be a `rules.md` example. A skill change must not lower recall on the misses nor
raise false alarms on the clean PRs (`evals/README.md`).
Commit: `review-pr: add R[NAME] — [one line]`.

**Nothing new goes in this file.** SKILL.md is budgeted at 505 lines and holds
only the prose every review needs, with no code fence over 30 lines.
Conditional content goes in `rules.md` and reaches the reviewer through
`triage.py expand`; executable content goes in a script and gets called.
Raising the budget is a decision to make this file less likely to be read in full
— say why in the commit. Provenance lives in `references/README.md`, not here.
