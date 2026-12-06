#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Step 1b triage: derive which rule families apply, and check the PR's new imports.

Replaces Step 3's self-applied prose checklist. Emits only the matching rules so
the model reads ~12 instead of all of them.  Conservative: when a type cannot be decided
structurally it is INCLUDED, never dropped.

Its input is git's, never pr.diff: the PR's files and their status are scope.json's
(_scope.py, git's `-z` lists), each file's added and deleted lines git's diff of that path
alone, its comments and imports `tokenize` and `ast` over the blobs git holds at the
merge base, the head and the merged tree (applies.json). pr.diff is the text the agents
read; nothing here opens it.
"""
import ast, collections, io, json, re, sys, pathlib, tokenize
from collections import OrderedDict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _atom_triage  # ATOM-only and linted: file type, family K, depth, STEPn sections
import _panel  # git with no inherited config
import _scope  # the PR's files and their blobs, from git

# ATOM's backbone table (spec S7.2 / the original SKILL.md's Step 4 table). Unlike
# aiter, ATOM's Tier 1 is not "import chain" -- ATOM has no module whose breakage kills
# `import atom` the way `aiter/jit/core.py` does. Tier 1 here means "runs on every
# forward pass" or "base class shared by more than one model family"; see TIER1 below,
# which names the three files that meet that bar.
#
# Entries ending in "/" are DIRECTORY prefixes, not files -- `atom/models/deepseek_v4.py`
# became the package `atom/models/deepseek_v4/` on origin/main sometime after this table
# was written, and `p in TIER`'s exact-equality match can never match a path inside a
# package, so that entry was a backbone file the corefiles gate would never demand an
# assessment for (measured: `git log --since=2026-04-27 --name-only ... origin/main --
# atom/` shows zero commits can touch the literal path `atom/models/deepseek_v4.py` on
# today's tree). `_tier_hit` below matches a directory entry by prefix; exact-file entries
# are unaffected. The four directories added here are the hottest paths that same
# six-month `git log` turned up with NOTHING in TIER: atom/model_ops/attentions (396
# commits, only the single file aiter_mla.py was covered), atom/model_ops/v4_kernels
# (138), atom/models/deepseek_v41 (165), and atom/models/deepseek_v4 (115, the package
# that replaced the dead file). atom/plugin/sglang (328) and atom/plugin/vllm (323) were
# also hot but are deliberately NOT here -- see the plugin-bridge comment in derive().
TIER1 = ("atom/model_engine/model_runner.py", "atom/config.py",
         "atom/models/deepseek_v2.py")
# Tier 2: ops shared across more than one model family, where a correctness bug silently
# produces wrong results for every user of that op (SKILL.md Q3). attentions/ and
# v4_kernels/ are clean fits: both are imported by deepseek_v4, deepseek_v41 and (for
# attentions/) qwen4_exp -- distinct production model families sharing one dispatch.
# deepseek_v4/ and deepseek_v41/ are a softer fit -- each is one model's own
# implementation, not an op several families share -- but deepseek_v4.py was already
# carried here before it became a package (see table above), on the same reasoning this
# keeps: a bug in a single model's backbone file is still silent-wrong-answer for every
# user of THAT model, and these two are among the highest-churn files in the whole tree
# (115 and 165 commits respectively, more than every current Tier 2 entry except moe.py).
# Classifying them Tier 3 ("model-specific") would be literally defensible by SKILL.md's
# Q1-Q3 but would mean the corefiles gate never requires an assessment for either --
# which is exactly the coverage hole this fix exists to close. Calibrating this line
# more precisely is P1's job (see spec S7).
TIER2 = ("atom/model_ops/moe.py", "atom/model_engine/scheduler.py",
         "atom/model_ops/attention_mla.py", "atom/model_ops/attentions/",
         "atom/model_ops/linear.py", "atom/model_ops/attention_mha.py",
         "atom/model_ops/layernorm.py",
         "atom/models/deepseek_v4/", "atom/models/deepseek_v41/",
         "atom/model_ops/v4_kernels/")
TIER = TIER1 + TIER2


def _tier_hit(p, entries):
    """True when path `p` is one of `entries` -- an exact file, or under a directory
    entry (one ending in "/"). Exact-file entries still require exact equality, so a
    file that merely starts with another file's name as a prefix does not false-hit."""
    return any(p == e or (e.endswith("/") and p.startswith(e)) for e in entries)


def scoped_files(scope_path):
    """`rules`' input: the PR's files as _scope.py recorded them (scope.json `files`,
    git's own list, read from `-z` output), each with its added and deleted lines from
    git's diff of that path alone, its added-line count git's, and the comments new in
    it (a Python file's, by tokenize over its blobs); None when git could not name
    them. A name with a space, or one git quotes, is as it is."""
    kept = json.loads(pathlib.Path(scope_path).read_text(encoding="utf-8"))
    if kept.get("files") is None:
        return None
    out = OrderedDict()
    for path, change in kept["files"].items():
        add, dele = changed_lines(kept["root"], kept["merge_base"], kept["head"], path)
        out[path] = {"add": add, "del": dele, "new": change["status"] == "A",
                     "added": change["additions"],
                     "comments": new_comments(kept["root"], kept["merge_base"], kept["head"], path)}
    return out


def changed_lines(root, base, head, path):
    """(added, deleted) lines of one file between two commits: git's diff of that path
    alone (a literal pathspec, no context), the lines after its first hunk header. A
    renamed file's diff alone is its whole content added."""
    raw = _panel.git(root, "diff", "-U0", "--no-ext-diff", "--no-textconv", "--no-color",
                     base, head, "--", f":(literal){path}")
    add, dele, body = [], [], False
    for line in raw.decode("utf-8", "replace").split("\n"):
        if line.startswith("@@"):
            body = True
        elif body and line.startswith("+"):
            add.append(line[1:])
        elif body and line.startswith("-"):
            dele.append(line[1:])
    return add, dele


def _calls(src, name):
    """Argument text of each `name(...)` call, paren-balanced.

    A regex with `[^)]*` stops at the first close paren, so `tl.load(p, mask=(a<b),
    other=0.0)` reads as having no `other=` -- 20 of the 195 Triton PRs in the corpus
    contain exactly that shape."""
    out, i, key = [], 0, name + "("
    while True:
        j = src.find(key, i)
        if j < 0:
            return out
        k, depth = j + len(key), 1
        while k < len(src) and depth:
            if src[k] == "(":
                depth += 1
            elif src[k] == ")":
                depth -= 1
            k += 1
        out.append(src[j + len(key):k - 1])
        i = k


def ctor_missing_kwarg(src, classnames, kwarg):
    """Names of `classnames` constructor calls in `src` whose paren-balanced argument
    text does not mention `kwarg`.

    Reuses `_calls`'s paren-balancing (a plain `[^)]*` regex stops at the first close
    paren, which a multi-line constructor call with nested parens -- e.g. a
    `quant_config=quant_config` kwarg right before the real close -- breaks silently)."""
    out = []
    for name in classnames:
        for args in _calls(src, name):
            if not re.search(r"\b" + kwarg + r"\s*=", args):
                out.append(name)
    return out


def triton_families(add):
    """Triton-specific families. Kept separate from the generic derivation because the
    generic one was tuned on the whole corpus and barely discriminates here: over the 195
    Triton PRs among 600 open aiter PRs, `ops-wrapper` fires on 88% and `modified-kernel`
    on 79%, so a Triton PR arrived carrying a rule set that said little about being Triton.
    Each family below fires on at most 52% of Triton PRs and at most 17% of all of them.

    ATOM ported T1, T3, T6 (not aiter's T2, T4, T5 -- see rules.md for why each of those
    was graded out rather than silently dropped) and B2 was not re-added under its own id:
    aiter's own numbering duplicates T1 on it (same masked-load defect, two ids), and ATOM's
    B2 already names something else entirely ("decode/prefill phase classified by size
    proxy"), so porting aiter's B2 here would collide. T1 alone carries the citation."""
    fams = []
    loads, stores = _calls(add, "tl.load"), _calls(add, "tl.store")
    unmasked = [c for c in loads + stores if "mask=" not in c]
    no_other = [c for c in loads if "mask=" in c and "other=" not in c]
    if unmasked or no_other:
        fams.append(("triton-mask-bounds", "T1"))
    # T4 (AMD launch knobs hardcoded ACROSS archs -- waves_per_eu/matrix_instr_nonkdim/kpack)
    # is deliberately excluded from this family: zero hits for those three names in the
    # directories sampled for the P1 assessment. That is "not found in sampled directories",
    # not "absent" -- not ported, and not claimed as coverage either.
    if re.search(r"\bnum_warps\b|\bnum_stages\b|\bnum_ctas\b", add):
        fams.append(("triton-launch-cfg", "T3"))
    # T5 ("accumulator precision loses tail-of-sum bits") was removed after P1: it had no
    # ATOM citation to begin with (carried from aiter, labelled uncited in rules.md) and
    # fired 0/14 times on Triton-gated PRs in the P1 sample -- a rule that cannot answer
    # "which real ATOM change would have gone unreviewed without it" earns removal, not a
    # parking spot. See rules.md's removal note and MAPPING.md.
    # `tl.cdiv(` is ceiling division, not a grid: of the 7 firings it alone produced, all
    # 7 were a tile count, a block-pointer `shape=`, a mask bound or a loop bound.
    if re.search(r"grid\s*=\s*lambda|tl\.program_id", add):
        fams.append(("triton-grid-map", "T6"))
    return fams


def is_comment_line(line):
    s = line.strip()
    return (not s) or s.startswith(("#", "//", "/*", "*", '"""', "'''"))


def strip_trailing_comment(line):
    out, quote = [], None
    i = 0
    while i < len(line):
        ch = line[i]
        if quote:
            if ch == "\\":
                out.append(line[i:i + 2])
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#" or line[i:i + 2] == "//":
            break
        out.append(ch)
        i += 1
    return "".join(out).rstrip()


LAUNCH_KNOB = re.compile(r"\b(waves_per_eu|matrix_instr_nonkdim|kpack|num_stages|"
                         r"num_warps|num_ctas)\s*(?::\s*\w+\s*)?=\s*\d+")
FROM_CONFIG = re.compile(r"=\s*(config|cfg|conf|tune|tuned|kwargs|\*\*|[A-Z_]+\[)")
TL_RANGE_CALL = re.compile(r"tl\.range\([^)]*\)")


def hardcoded_launch_knob(files):
    """A launch knob set to a literal in kernel source rather than in the tuned config.

    T4 covers a knob hardcoded ACROSS archs. aiter#5137's revert was a single-arch case
    and a different failure: `waves_per_eu=2` written into pa_decode.py with a six-line
    justification, reverted with "change the config file jsons instead of hardcoding it
    in the code". The config system exists so that a tuning sweep and the code disagree
    loudly; a literal in the source is invisible to the sweep, which will either overwrite
    it or fight it.

    Config files and tests are exempt -- a literal in a JSON/CSV is the config system
    working, and a test pinning a knob is pinning it on purpose.

    The trigger was auditted against P1 (33-rule) evidence: 48 ATOM files carry a bare
    `num_warps=<int>`/`num_stages=<int>` yet T8 fired on 0/14 Triton-gated PRs in the P1
    sample. The miss wasn't the keyword list -- it was that `LAUNCH_KNOB` required `name
    = digit` with nothing in between, so a type-annotated default parameter like
    `num_warps: int = 4,` (very common in ATOM's own wrapper functions, e.g.
    `fused_sigmoid_mul_fp8_quant_tiled` in triton_fused_sigmoid_mul_quant.py, PR #2534)
    never matched even though it is exactly the hardcoded-literal-in-source shape T8
    exists to catch. Fixed by allowing an optional `: type` between the name and `=`.

    `tl.range(..., num_stages=N)` is deliberately exempted even though it matches the
    same literal shape: it sets software-pipelining depth for a loop inside the kernel
    body, not a launch configuration handed to the kernel grid. Firing on it would be a
    real precision regression (over-firing on every pipelined inner loop), not a second
    instance of the defect T8 is scoped to -- so `num_stages=` is stripped out wherever
    it occurs inside a `tl.range(...)` call before the keyword search runs."""
    for path, f in files.items():
        if not path.endswith(".py"):
            continue
        if "/configs/" in path or path.startswith(("op_tests/", "tests/")):
            continue
        for line in f["add"]:
            if line.strip().startswith("#"):
                continue
            scan_line = TL_RANGE_CALL.sub(
                lambda mo: re.sub(r"\bnum_stages\s*=\s*\d+", "", mo.group(0)), line)
            m = LAUNCH_KNOB.search(scan_line)
            if m and not FROM_CONFIG.search(scan_line):
                return True
    return False


# Measured over 40 merged ATOM PRs (2026-11), counting only NON-TEST added lines: median
# 139, p75 324, p90 519, p95 908, max 1950. Tests are excluded because they are the part
# of a diff that is long without being hard -- a 300-line change with 900 lines of table
# -driven tests is not the thing a reviewer loses track of, and counting them would flag
# the PRs that are best covered.
#
# The bar is 500 non-test added lines, or 11 files. Three numbers were in play and the
# spread is worth recording, because the next person to touch this will want to know
# whether it was measured or guessed:
#
#   200   the effective-review ceiling in the human code-review literature (SmartBear's
#         2500-review study, Google's eng-practices guidance). Fires on 40% here.
#   400   where that literature puts the drop in defect-detection rate -- and, separately,
#         where this bot's own output saturates: 385 lines already yields 5 findings, the
#         same count 16,647 lines yields. Fires on 20%.
#   519   this repo's p90 of non-test added lines. Fires on 7%.
#
# 500 was chosen between them: close to p90, so it stays the top of normal practice rather
# than a routine annotation, while sitting near the point where the evidence says one pass
# stops sweeping. It is a judgement between 400 and 519, not a measurement -- the
# measurements are the three numbers above, and 400 is the one the evidence argues for if
# the 20% firing rate turns out to be worth paying.
#
# Earlier this was 3500 lines / 20 files, anchored on "larger than anything ever merged".
# That fires on 0 of 40 PRs: a warning that never warns, which is the failure this whole
# line exists to prevent one level up.
TEST_PATH = re.compile(r"(^|/)(tests?|op_tests)/|(^|/)test_|_test\.(py|cpp|cu)$")
BIG_FILES, BIG_ADDED = 11, 500


PROCESS_ENV_MODULE = "atom/process_env.py"
# Out of J1's scope: plugin code runs inside a host engine's process (vLLM, SGLang), whose
# environment ATOM does not own; tests/test_process_env_rule.py does not scan it either.
PLUGIN_PREFIX = "atom/plugin/"
# Every way of writing os.environ (or the C environment under it) by its `os.` spelling;
# a write through an alias is left to the tree's own CPU test, tests/test_process_env_rule.py.
# The subscript cannot span a `]` past one nested level, so `cache[os.environ["K"]] = v` and
# `f(os.environ["A"], x[0]=1)` read os.environ rather than write it; any augmented operator.
PROCESS_ENV_WRITE = re.compile(
    r"\bos\.environ\s*\[(?:[^\[\]\n]|\[[^\[\]\n]*\])*\]\s*[+\-*/%|&^]?=(?!=)"
    r"|\bos\.environ\s*\|="
    r"|\bos\.environ\.(?:setdefault|update|pop|popitem|clear)\("
    r"|\bdel\s+os\.environ\b"
    r"|\bos\.(?:putenv|unsetenv)\(")


def process_env_writes(lines):
    """The lines that write the process environment, comments excluded."""
    return [l for l in lines
            if not is_comment_line(l) and PROCESS_ENV_WRITE.search(strip_trailing_comment(l))]


def coverage_line(files):
    """One line for the card: whether a single pass can cover this diff."""
    return "  coverage: " + coverage_text(files)


def coverage_text(files):
    """coverage_line's verdict, which rules.json carries as data."""
    # Both counts exclude tests, for the same reason and so they cannot disagree: a diff
    # of three source files and nine test files is three files of review surface, and
    # counting the nine would flag exactly the PRs that are best covered.
    code = {path: f for path, f in files.items() if not TEST_PATH.search(path)}
    nf = len(code)
    na = sum(f["added"] for f in code.values())
    if nf <= BIG_FILES and na <= BIG_ADDED:
        return f"{nf} files / {na} added lines -- within one review pass"
    over = []
    if nf > BIG_FILES:
        over.append(f"{nf} files (p90 across 40 merged ATOM PRs is 11)")
    if na > BIG_ADDED:
        over.append(f"{na} non-test added lines (p90 across 40 merged ATOM PRs is 519)")
    return (
        "BEYOND ONE PASS -- " + "; ".join(over) + ". Findings below are a "
        "sample, not a sweep: re-reviews of a diff this size return a similar count each "
        "time without converging. Recommend splitting along the seams the diff already "
        "has -- a reader cannot tell a complete review from a partial one by reading it."
    )


def derive(files, title=""):
    """P0 minimal deriver. The full ATOM family axis is P1 -- see the spec, S7.

    Deliberately small: a family that fires on everything teaches the reviewer
    that the list is noise, which is worse than a list that is short. Each
    family here is one a path or an added line can decide on its own.
    """
    paths = list(files)
    # The content scan must not read this skill's own source. rules.md and SKILL.md quote
    # the trigger tokens they describe -- `num_warps`, `fp8_e8m0`, `tl.program_id` -- so a
    # diff that only edits the reviewer made the reviewer derive the dtype, GPU-buffer,
    # stream and Triton families for a diff with none of that surface in it: 21 rules on
    # ATOM#2762, none applicable. Noise a worker can mistake for a real finding, paid on
    # every PR that touches the skill. Prose about a token is not a use of it: REVIEW.md's
    # "instead of calling aiter." derived aiter-dep for a diff that calls nothing.
    add = "\n".join(
        l
        for path, f in files.items()
        if not path.startswith(".claude/") and not _atom_triage.is_prose(path)
        for l in f["add"]
    )
    t = []
    def hit(name, rules): t.append((name, rules))

    # By file type, not directory (_atom_triage.py): a diff with no code in it -- docs,
    # recipes, config, the skill's own prose -- has no surface for any code family, but
    # docs can lie and every PR has squash text. A `.py` under `.claude/` is code.
    if _atom_triage.text_only(paths):
        return [("text-only", "K1 K2")]

    if any(_tier_hit(p, TIER1) for p in paths):
        hit("tier1-every-request", "STEP4 A2 D4")
    elif any(_tier_hit(p, TIER) for p in paths):
        hit("tier2-shared-op", "A1 A2 B6")
    # atom/plugin/sglang and atom/plugin/vllm are NOT in TIER even though the same
    # six-month git log shows them hotter than every Tier 2 entry (328 and 323 commits).
    # SKILL.md's own Q4 classifies a plugin bridge file as Tier 3 ("HIGH VISIBILITY --
    # only plugin users are affected"), not Tier 1/2, and this family already exists and
    # fires on exactly these paths. Adding them to TIER would make a plugin PR derive
    # both tier2-shared-op and plugin-bridge for the same reason, which is double-firing,
    # not double coverage -- plugin-bridge already carries E2/E3, the rules that cover it.
    if any(p.startswith("atom/plugin/") for p in paths):
        hit("plugin-bridge", "E2 E3")
    if re.search(r"from aiter import|import aiter\b|aiter\.", add):
        hit("aiter-dep", "E1 B5")
    if re.search(r"^\s*(el)?if .*(dtype|arch|layout|quant|backend)", add, re.M):
        hit("dispatch-change", "B1 B2 B6")
    if re.search(r"\b(fp8|e4m3|e5m2|fnuz|mxfp[48]|fp4)\b|448\.0|240\.0", add, re.I):
        hit("fp8-quant", "C1 C2")
    if re.search(r"cuda_?graph|capture", add, re.I):
        hit("cudagraph-capture", "D1 D4")
    if re.search(r"num_experts|\btp_size\b|\bep_size\b|world_size", add):
        hit("ep-tp-shapes", "A3 B2")
    if re.search(r'os\.environ\.get\(\s*["\']ATOM_', add):
        hit("env-var-registry", "HK5")
    if any(p.endswith(".sh") or re.search(r"(^|/)(runperf|test_local_)", p) for p in paths):
        hit("temp-script", "HK1")
    if re.search(r"#\s*(TODO|FIXME)|raise NotImplementedError", add, re.M):
        hit("incomplete-code", "HK4")
    if len({p.split("/")[0] for p in paths}) >= 3:
        hit("scattered-diff", "HK2")
    if re.search(r"\b(stop_at_idx|max_tokens|deadline|timeout\w*|limit|budget|seq_num|tier)\w*\s*(=|==|!=)\s*-?\d+\b", add, re.I):
        hit("sentinel-value", "D10")
    if re.search(r"\bself\.\w*(awaiting|pending|in_?flight|finished_\w*|retained|deferred|_cache)\w*\s*(\.add\(|\.append\(|\.setdefault\(|\[[^\]]+\]\s*=)", add, re.I):
        hit("unbounded-tracking-set", "F2")
    # kv-transfer -- pure path trigger, deliberately NOT content-gated. Measured gap
    # (P1, 2026-10-23): atom/kv_transfer/offload (224 commits) and atom/kv_transfer/
    # disaggregation (147 commits) since 2026-04-27 had zero family routing to them
    # at all; A4/D10/F2 already carry citations anchored in exactly these two
    # directories (D10: ATOM#2305, atom/kv_transfer/offload/chunked_scheduler.py;
    # F2: ATOM#2146, atom/kv_transfer/offload/_offload_common.py +
    # chunked_scheduler.py; A4: ATOM#2000 + the ATOM#2315 revert, both
    # atom/kv_transfer/disaggregation) but were only reachable if the diff happened
    # to also match a sentinel comparison or a tracking-dict mutation -- the path
    # itself routed nowhere. A PR anywhere under these two directories should be
    # asked about all three regardless of what its diff lines look like.
    if any("atom/kv_transfer/offload" in p or "atom/kv_transfer/disaggregation" in p
           or "mooncake" in p for p in paths):
        hit("kv-transfer", "A4 D10 F2")

    # mesh-routing -- pure path trigger. atom/mesh/src (288 commits since 2026-04-27)
    # had no family at all. A5 is anchored on two independent PRs in this exact
    # directory (#2351, #1886), both the same shape: per-request routing state
    # (a load-tracking guard, a sticky DP-affinity rank) applied on the
    # non-streaming branch but silently skipped on the streaming branch of the
    # same dispatch function.
    if any(p.startswith("atom/mesh/src/") for p in paths):
        hit("mesh-routing", "A5")

    # openai-entrypoint -- pure path trigger. atom/entrypoints/openai (170 commits
    # since 2026-04-27) had no family at all. Routes to two existing rules with
    # citations already in this directory: A1 (ATOM#1803 -- the same "include
    # content=''" fix had to be repeated across three sibling SSE chunk-builder
    # call sites: stream_chat_response, stream_chat_response_fanout, and the
    # standalone router) and B6 (ATOM#2041 -- a rejected request is routed through
    # the ADD dispatch branch, which never touches _seq_id_to_callback, so the
    # online client's callback is never invoked and the SSE stream hangs forever).
    if any(p.startswith("atom/entrypoints/openai/") for p in paths):
        hit("openai-entrypoint", "A1 B6")

    # flydsl-unbounded-descriptor -- pure path trigger. atom/mono/ (plus the model-specific
    # atom/models/{deepseek_v41,minimax_m3}/mono/ trees) is ATOM's own FlyDSL kernel
    # surface: five months old, discovered mid-P1, never mined before. D11 is anchored on a real merged
    # fix of exactly this shape (PR#2683, e1e8cb034: an `rsrc()` call with no `nbytes` over
    # a ragged/row-addressed candidate row). Deliberately narrow: `atom/mono/` paths were
    # ~1.4% of commits over the trailing six months (16/1181), so this family should land
    # on roughly that share of a PR sample -- nowhere near the distribution's 35% ceiling.
    if any(p.startswith("atom/mono/") or re.match(r"atom/models/[^/]+/mono/", p)
           for p in paths):
        hit("flydsl-unbounded-descriptor", "D11")
    if (re.search(r"\.item\(\)|\.tolist\(\)", add) or re.search(r'\.to\(\s*["\']cpu["\']\s*\)', add)) \
            and any(p.endswith("model_runner.py") or ("/models/" in p and p.endswith(".py")) for p in paths):
        hit("cpu-gpu-sync", "G2")
    # G1/G1b previously had no derive() trigger at all -- confirmed on ATOM#1369 (fires
    # neither). G1 now carries two citations pointing in opposite directions (#1369,
    # H2D/compute-side; f08cd7f70/#2654, D2H-side), which is exactly the pattern this
    # project keeps flagging: evidence with no way to surface it. Scoped to added lines
    # that create or hand off a stream, or make a cross-stream lifetime promise explicit --
    # a non-default stream, a record_stream/wait_stream/set_stream call, or a non_blocking
    # transfer, any of which puts the reviewer in stream-lifetime territory where both G1
    # (missing sync) and G1b (the record_stream-vs-wait_stream criterion) apply.
    if re.search(r"(?:torch\.)?cuda\.Stream\(|\.record_stream\(|\.wait_stream\(|\.set_stream\("
                 r"|\.to\([^)]*non_blocking\s*=\s*True", add):
        hit("stream-lifetime", "G1 G1b")
    if re.search(r"\b(batch|prev_batch)\.\w+\s*(\.append\(|\.extend\(|\.add_\(|\.fill_\()", add) \
            or re.search(r"\b(batch|prev_batch)\.\w+\s*\[[^\]]*\]\s*=", add) \
            or re.search(r"\b(batch|prev_batch)\.\w+\s*(\+=|-=)", add):
        hit("scheduledbatch-mutation", "H1")
    if any(p.endswith("model_runner.py") for p in paths) and re.search(r"\bbatch\.\w+\s*=(?!=)", add):
        hit("batch-consumer-purity", "H2")

    # E4 -- "a production kernel/dispatch belongs in aiter, not ATOM", from the
    # closed-unmerged-PR channel (ATOM#2465, #1104, #2510, #1593). Scoped to NEW files
    # only: ATOM has 116 existing Triton kernel files, and firing on every edit to any
    # of them would fire on nearly every Triton PR for no reason connected to this
    # defect. A new, self-contained kernel file (has @triton.jit or a __global__
    # kernel decl, and does not itself call into aiter) is the trigger; a new ATOM_*
    # env-var that switches between ATOM-side kernel variants (the #2510 shape) is
    # the second half, and is not new-file-scoped since #2510 itself added its switch
    # to existing files (atom/models/deepseek_v4.py, atom/utils/envs.py) -- but it is
    # scoped to atom/model_ops/ or atom/models/ so a routine config env-var elsewhere
    # does not also claim this family.
    new_kernel_files = [
        p for p, f in files.items()
        if f["new"] and p.endswith((".py", ".cu", ".cuh", ".hip"))
        and re.search(r"@triton\.jit|__global__\s+\w", "\n".join(f["add"]))
        and not re.search(r"from aiter import|import aiter\b|aiter\.", "\n".join(f["add"]))
    ]
    new_dispatch_envvar = any(
        ("atom/model_ops/" in p or "atom/models/" in p)
        and re.search(r'os\.environ\.get\(\s*["\']ATOM_', "\n".join(f["add"]))
        for p, f in files.items()
    )
    if new_kernel_files or new_dispatch_envvar:
        hit("production-kernel-belongs-in-aiter", "E4")

    # parallel-linear-missing-prefix -- B7, anchored on ATOM#755 (954a66f8c): a
    # ColumnParallelLinear built with no prefix= queries get_layer_quant_config("") and
    # silently falls through to the global quant spec instead of the checkpoint's own
    # exclude-layer config. Scoped to atom/models/ and atom/model_ops/ (model-construction
    # code) so this does not fire on the LinearBase/ColumnParallelLinear class definitions
    # themselves, which legitimately have no caller-side prefix= to omit.
    PARALLEL_LINEAR_CLASSES = ("ColumnParallelLinear", "RowParallelLinear",
                               "ReplicatedLinear", "MergedColumnParallelLinear",
                               "QKVParallelLinear")
    if any(p.startswith(("atom/models/", "atom/model_ops/")) for p in paths) \
            and ctor_missing_kwarg(add, PARALLEL_LINEAR_CLASSES, "prefix"):
        hit("parallel-linear-missing-prefix", "B7")

    # stateful-prefix-cache -- I1, pure path trigger. Anchored on issue #1417 / fix PR
    # #1423 (081045f6a) / follow-up PR #1573: DeepSeek-V4's SWA ring lived outside the
    # content-addressed paged cache, so a cross-request prefix-cache hit replayed the
    # compressed KV correctly but read stale per-request SWA state. The files below are
    # today's locus of that invariant post-fix (atom/model_engine/{state_cache,state_pool,
    # state_runtime,page_unit_checkpoint,block_manager}.py, the GDN and DSv4 attention
    # backends, and the plugin bridges both #1423 and its #1573 follow-up had to touch) --
    # a PR touching any of them is exactly the set this rule needs asked about, regardless
    # of what its added lines look like.
    STATEFUL_CACHE_PATHS = (
        "atom/model_engine/state_cache.py", "atom/model_engine/state_pool.py",
        "atom/model_engine/state_runtime.py", "atom/model_engine/page_unit_checkpoint.py",
        "atom/model_engine/block_manager.py", "atom/model_ops/attentions/gdn_attn.py",
        "atom/model_ops/attentions/deepseek_v4_attn.py",
        "atom/plugin/sglang/deepseek_v4_bridge.py", "atom/plugin/vllm/deepseek_v4_bridge.py",
    )
    if any(p in STATEFUL_CACHE_PATHS for p in paths):
        hit("stateful-prefix-cache", "I1")

    # process-env-write -- J1, the iron rule (user, 2026-12-01): product code under atom/
    # must not leave the process environment changed. Anchored on hi_contract.py's check(),
    # whose unrestored os.environ.setdefault("FLYDSL_GPU_ARCH", ...) leaked into the M3 mono
    # tests that ran after it in one process; 34 failed once pytest-xdist split them apart.
    # atom/process_env.py is exempt: scoped_env(), the entrypoint setups and the one named
    # exception, the forms the rule allows, are the only writes that belong there. atom/plugin/ is out of
    # scope: it runs inside a host engine's process, which ATOM does not own.
    if any(process_env_writes(f["add"]) for p, f in files.items()
           if p.startswith("atom/") and p != PROCESS_ENV_MODULE
           and not p.startswith(PLUGIN_PREFIX)):
        hit("process-env-write", "J1")

    # P1-P5 -- ATOM's own directory contract (rules.md section P), not a correctness defect
    # family: a misplaced file doesn't compute a wrong answer, it violates how ATOM is meant
    # to be built. Each trigger below is scoped to the directory/path shape its own ATOM
    # citation actually landed in, per rules.md's "P" section.

    # N1 -- a new engine tunable read straight from the environment instead of being
    # registered in atom/utils/envs.py, which atom-patterns calls the authoritative list.
    # Anchored on ATOM#2535 (follow-up 35218f381): six MONO_* scheduling switches read from
    # os.environ in atom/models/glm52/mono/kernels/{kernel,layout}.py, flagged by valarLip as
    # "outside atom/utils/envs.py" and fixed by registering them.
    #
    # Keyed on PATH, not on an ATOM_ prefix. The first cut required the name to start with
    # ATOM_ and so would not have fired on its own citation -- the real vars were MONO_*,
    # and a tunable that misses the naming convention as well as the registry is the worse
    # case, not the excluded one. Measured on main: 141 env reads live under atom/ outside
    # envs.py, but only 40 are in engine code; the rest are benchmark and CI harness
    # scripts, where reading the environment directly is correct. Hence the path gate.
    # Well-known external variables are let through by name: MASTER_ADDR and friends are
    # torch/CI contracts, not ATOM knobs, and registering them would be wrong.
    ENGINE = ("atom/model_ops/", "atom/model_engine/", "atom/models/",
              "atom/spec_decode/", "atom/mono/")
    EXTERNAL = (r"MASTER|GITHUB|CUDA|HIP|ROCM|NCCL|RCCL|OMP|PYTORCH|PYTHON|TORCH|HF_|"
                r"HUGGING|TRANSFORMERS|VLLM|SGLANG|AITER|TRITON|LD_|PATH|HOME|USER|"
                r"TMPDIR|RANK|WORLD|LOCAL_|NVTE")
    for p_, f_ in files.items():
        if not p_.startswith(ENGINE) or p_ == "atom/utils/envs.py":
            continue
        names = re.findall(r'os\.(?:getenv|environ\.get)\(\s*["\']([A-Z][A-Z0-9_]{2,})'
                           r'|os\.environ\[\s*["\']([A-Z][A-Z0-9_]{2,})',
                           "\n".join(f_["add"]))
        flat = [n for pair in names for n in pair if n]
        if any(not re.match(EXTERNAL, n) for n in flat):
            hit("atom-env-var-outside-registry", "N1")
            break

    # N2 -- a new ATOM_* env var in envs.py itself defaults falsy. Anchored on ATOM#741
    # ("Enable prefix caching by default", CLOSED): the PR's own motivation was that an
    # off-by-default flag had shipped a feature nobody ran.
    if any(p == "atom/utils/envs.py"
           and re.search(r'"ATOM_\w+"\s*:.*(?:,\s*"0"\)|,\s*False\)|,\s*None\)|,\s*""\))',
                         "\n".join(f["add"]))
           for p, f in files.items()):
        hit("new-env-var-defaults-off", "N2")

    # N3 -- model-specific logic landed in common path (atom/model_ops/, atom/model_engine/,
    # atom/spec_decode/). Anchored on ATOM#2116, atom/spec_decode/eagle_proposer.py:102,
    # valarLip: "this file is for common path!!" (a DeepSeek-V4-only change in the shared
    # MTP proposer). Token list derived from `ls atom/models/` (2026-10-30) -- re-derive it
    # rather than hardcode a new one once atom/models/ grows a family this doesn't name.
    MODEL_FAMILY_TOKENS = ("deepseek", "eagle3", "glm4", "glm5", "glm52", "gpt_oss", "kimi",
                           "llama", "mimo", "minimax", "mistral3", "mixtral", "qwen3", "qwen4",
                           "dspark")
    COMMON_PATH_DIRS = ("atom/model_ops/", "atom/model_engine/", "atom/spec_decode/")
    if any(p.startswith(COMMON_PATH_DIRS) for p in paths) \
            and re.search(r"\b(?:" + "|".join(MODEL_FAMILY_TOKENS) + r")", add, re.I):
        # No trailing \b: model-family tokens routinely continue straight into a version
        # suffix or class-name tail with no word break (DeepseekV4MTPModel, Qwen3MoeModel),
        # so a trailing boundary would silently miss exactly the identifiers this exists to
        # catch. A leading \b still keeps this from matching a token embedded mid-identifier.
        hit("model-specific-logic-in-common-path", "N3")

    # N4 -- the same change repeated once per model file instead of once at the shared
    # layer. Anchored on ATOM#126 (valarLip: "can we find a better way... instead of modify
    # all the model files"), ATOM#262 (valarLip: "instead of every model..."), ATOM#401
    # (valarLip: "we have to do this for every new model?"). Pure file-count trigger --
    # rules.md's own body says to fall back to count alone when the "same shape" judgment
    # can't be made mechanically, which is the case here.
    if len([p for p in paths if p.startswith("atom/models/")]) >= 3:
        hit("repeated-per-model-change", "N4")

    # N5 -- a vLLM/SGLang symbol introduced outside atom/plugin/. Anchored on ATOM#1910
    # (atom/models/kimi_k3_dspark.py, review-time path, removed from the final diff):
    # valarLip: "why can't plugin follow the same way?" on a vLLM-plugin-only kwarg added to
    # the shared model file. Scoped to atom/models/ and atom/model_ops/ specifically (not
    # "anywhere outside atom/plugin/"): atom/config.py and the entrypoints already do
    # legitimate framework detection as part of the dispatch layer itself, the same
    # exemption C3 carves out for a centralized arch-detection function.
    PLUGIN_SYMBOL_SCOPE = ("atom/models/", "atom/model_ops/")
    if any(p.startswith(PLUGIN_SYMBOL_SCOPE)
           and re.search(r"\b(?:vllm|sglang)\b", "\n".join(f["add"]), re.I)
           for p, f in files.items()):
        hit("plugin-symbol-outside-plugin-dir", "N5")

    # N6 -- the author's own comment calls the code a workaround. Anchored on ATOM#741,
    # closed by valarLip with "i would like to fix it instead of workaround for special
    # cases..". Comments only: measured over 40 merged PRs, 5% carry the wording in an
    # added comment and 7% in the title/body, and the body text is the looser signal --
    # a description saying "works for now" is not the author marking a known shortcut.
    # A comment is a token tokenize reads in a Python file, new at head (new_comments):
    # never a line of prose, and never this skill's own source, as for `add` above.
    if any(WORKAROUND.search(c) for path, f in files.items()
           if not path.startswith(".claude/") for c in f["comments"]):
        hit("self-described-workaround", "N6")

    # Triton family (T1 T3 T6 T8), ported from aiter's own review-pr skill. Gated so it
    # only looks at Triton PRs: either the diff adds a `@triton.jit`-decorated kernel, or it
    # touches one of the directories that hold ATOM's Triton kernels today. v4_kernels and
    # fla_ops are where T1/T3/T8's citations live (paged_decode.py); the rest of the list is
    # scope, not evidence -- a PR under one of them gets the same family checks run on it.
    TRITON_DIRS = ("atom/model_ops/fla_ops/", "atom/model_ops/v4_kernels/",
                   "atom/model_ops/attentions/", "atom/model_ops/deepseek_v41/",
                   "atom/model_ops/qwen4_exp/", "atom/model_ops/minimax_m3/",
                   "atom/model_ops/kimi_k3/", "atom/plugin/vllm/")
    if re.search(r"@triton\.jit", add) or any(p.startswith(TRITON_DIRS) for p in paths):
        for fam in triton_families(add):
            hit(*fam)
        if hardcoded_launch_knob(files):
            hit("triton-launch-knob-hardcoded", "T8")

    if not t:
        hit("generic-code", "A1 B1 D4")   # never empty: the ledger gate fails closed

    # Family K (rules.md § K): REVIEW.md's checklist, after the generic fallback on
    # purpose -- these add to a rule set, never stand in for one. Which file is code is
    # _atom_triage.py's; whether each check applies is the reviewer's.
    hit("review-text", "K1 K2")
    hit("review-evidence", "K5 K8")
    if _atom_triage.changes_product_code(paths, TEST_PATH.search):
        hit("product-code", "K3 K4 K6 K7 K9 K10")
    return t


# Rules deliberately absent from every derivation, with the reason. A rule not on this
# list and not emitted by any family is unreachable: documented, and read by nobody, ever.
# The failure is invisible from inside a review -- the ledger only ever sees rules that
# were derived -- so `triage.py mapping` is what surfaces it.
#
# These 12 ids are rules.md bodies with no corresponding family in derive(): the P0 minimal
# deriver emits only ALL_RULES's 36 ids, and these are the rest. Carried over verbatim from
# the pre-pipeline SKILL.md prose, same as every rule here -- they are not dead weight, they
# are P1's raw material for regrowing ATOM's own rule-family axis from real review history.
# Do not trim rules.md to make this list shrink; the gap is the thing to see, not to hide.
_P1_FAMILY_AXIS = ("the P0 minimal deriver does not emit this family; P1 owns regrowing "
                   "ATOM's full rule-family axis from real ATOM review history, and this "
                   "body is its raw material, not dead text")
UNREACHABLE_BY_DESIGN = {rid: _P1_FAMILY_AXIS for rid in (
    "B3", "B4", "C3", "D1b", "D5", "D6", "D8", "D9", "F1",
    "HK3", "HK6", "HK7",
)}

ALL_RULES = ("A1 A2 A3 A4 A5 B1 B2 B5 B6 B7 C1 C2 D1 D4 D10 D11 E1 E2 E3 E4 F2 G1 G1b G2 H1 H2 "
             "I1 J1 HK1 HK2 HK4 HK5 STEP4 T1 T3 T6 T8 N1 N2 N3 N4 N5 N6 "
             "K1 K2 K3 K4 K5 K6 K7 K8 K9 K10")


def expand_rules(rule_ids, rules_md):
    """Full text of exactly the derived rules, each under its category heading.

    The derivation cut which rules the reviewer is TOLD to check from 44 to a median
    of 12, but every rule's text still shipped in SKILL.md and loaded on every review:
    383 lines of rule bodies against a median need of 103. Telling a reader to ignore
    73% of what is in front of them is not the same as not putting it there."""
    want = set(rule_ids)
    lines = rules_md.split("\n")
    starts = [(i, m.group(1)) for i, l in enumerate(lines)
              if (m := re.match(r"\*\*([A-Z]+\d+[a-z]?) — ", l))]
    heading, head_at = None, {}
    for i, l in enumerate(lines):
        if l.startswith("### "):
            heading = l
        head_at[i] = heading
    # Housekeeping rules are documented as table rows, not `**HKn — **` blocks. Treating
    # them as a missing body reported 277 of 600 PRs as drifted when nothing had drifted.
    # (STEP4 is an ordinary body, under rules.md's `### STEP` heading.)
    table_rows, table_head = {}, []
    # Both assignments of this flag are equivalent mutants today and that is contingent,
    # not safe: the flag is closed by the first `###` before any table row appears, and
    # nothing after Housekeeping carries a table, so flipping either changes no output.
    # Move a table into the span this scan walks and the equivalence ends -- rows from
    # another section would be emitted as housekeeping rules. No test can distinguish the
    # two today; writing one that passes regardless would only have flattered the score.
    in_hk = False
    for i, l in enumerate(lines):
        if l.startswith("### Housekeeping"):
            in_hk = True
            continue
        if in_hk and l.startswith("### "):
            in_hk = False
        if not in_hk:
            continue
        if l.startswith("|") and len(table_head) < 2:
            table_head.append(l)
        for rid in re.findall(r"\b(HK\d+[a-z]?)\b", l):
            if l.startswith("|"):
                table_rows.setdefault(rid, l)

    out, emitted, last_head = [], [], None
    for (i, rid), (j, _) in zip(starts, starts[1:] + [(len(lines), "")]):
        if rid not in want:
            continue
        k = i
        while k < j and not lines[k].startswith(("### ", "## ")):
            k += 1
        if head_at[i] and head_at[i] != last_head:
            last_head = head_at[i]
            out.append(head_at[i])
            out.append("")
        out.extend(lines[i:k])
        emitted.append(rid)

    hk = [r for r in sorted(want) if r in table_rows]
    if hk:
        out += ["", "### Housekeeping (quick scan)", ""] + table_head
        out += [table_rows[r] for r in hk]
        emitted += hk

    unresolved = sorted(want - set(emitted))
    return "\n".join(out).rstrip() + "\n", emitted, unresolved


# ------------------------------------------------------------------- mapping
def family_mapping():
    """(family, rules) for every family `derive` can emit, read out of this file.

    Step 3 carried this table by hand and it drifted: it claimed D9 was derived (D9 is
    scanner-backed and deliberately is not) and omitted 21 rules that are, including all
    six Triton rules. A mapping a reviewer is told not to apply by hand has no business
    being maintained by hand either -- it is generated now, and tests/ fails if the
    committed copy and this function disagree.

    Scoped to `derive`'s own source, not the whole file -- a whole-file scan would list
    every vendored-but-unreachable helper's families as derivable when they are not. The
    Triton family is the one exception that needs a second step: `derive` now actually
    calls `triton_families` and `hardcoded_launch_knob`, so when its body calls one of
    them by name, that helper's own body is pulled in too -- not the whole file, which
    would still wrongly resurrect any other vendored-but-unreachable helper that happens
    to share the `hit`/`fams.append` shape."""
    src = pathlib.Path(__file__).read_text()
    m = re.search(r"\ndef derive\(.*?\n(?=\ndef |\n[A-Z_]+\s*=)", src, re.S)
    body = m.group(0) if m else src
    extra_bodies = []
    for helper in ("triton_families", "hardcoded_launch_knob"):
        if re.search(rf"\b{helper}\(", body):
            hm = re.search(rf"\ndef {helper}\(.*?\n(?=\ndef |\n[A-Z_]+\s*=)", src, re.S)
            if hm:
                extra_bodies.append(hm.group(0))
    body = body + "\n".join(extra_bodies)
    out, seen = [], set()
    for mm in re.finditer(r'(?:hit|fams\.append)\(\(?"([\w-]+)",\s*"([^"]+)"\)?\)', body):
        fam, rules = mm.group(1), mm.group(2)
        if fam in seen:
            continue
        seen.add(fam)
        out.append((fam, rules))
    return out


def render_mapping():
    rows = family_mapping()
    width = max(len(f) for f, _ in rows)
    lines = ["# Family -> rule mapping",
             "",
             "Generated by `triage.py mapping`. Do not edit — regenerate with",
             "`python3 triage.py mapping > MAPPING.md` and diff, which is how a",
             "disagreement between this file and the deriver is caught.",
             "",
             f"{len(rows)} families, {len(set(r for _, rs in rows for r in rs.split()))} "
             f"distinct rule ids.",
             "",
             "| family | rules |",
             "|---|---|"]
    for fam, rules in rows:
        lines.append(f"| `{fam}`{' ' * (width - len(fam))} | {rules} |")
    excl = sorted(UNREACHABLE_BY_DESIGN)
    if excl:
        lines += ["", "Documented but deliberately never derived:", ""]
        for rid in excl:
            lines.append(f"- **{rid}** — {UNREACHABLE_BY_DESIGN[rid]}")
    return "\n".join(lines) + "\n"


# N6's words: the author's own comment calling the code a workaround.
WORKAROUND = re.compile(r"\b(?:work\s?around|temporar\w*|for now|hack|WAR)\b", re.I)


def comments(data):
    """The comments of Python source `data` (bytes; None for no file), as tokenize reads
    them; a file that stops tokenizing gives the comments before that point."""
    out = []
    if data is None:
        return out
    try:
        for token in tokenize.tokenize(io.BytesIO(data).readline):
            if token.type == tokenize.COMMENT:
                out.append(token.string)
    except (tokenize.TokenError, SyntaxError):
        return out  # what tokenize read before it stopped
    return out


def new_comments(root, base, head, path):
    """The comments of the Python file `path` at `head` that it does not hold as often at
    `base`; none for a file that is not Python."""
    if not path.endswith(".py"):
        return []
    old = collections.Counter(comments(_scope.blob(root, base, path)))
    out = []
    for c in comments(_scope.blob(root, head, path)):
        if old[c]:
            old[c] -= 1
        else:
            out.append(c)
    return out


# ---------------------------------------------------------------- symbol sweep
# The first-party imports the PR adds, resolved against the tree git merged the PR's head
# into its merge target (applies.json `merged_tree`, git merge-tree --write-tree): the
# tree the PR lands as. A module the PR itself adds is in that tree; one deleted on the
# merge target since the PR's base is not. aiter#4994 is the worked example: it imported
# `aiter.ops.flydsl.utils`, which #5116 had deleted from main 19 hours earlier; it merged
# green and was reverted (283e1d4b). A hit is a rebase signal, not an accusation that the
# import was invented. Only what `ast` decides is said: an import, a file or a module it
# cannot decide is counted as not checked, never as resolved.
IMPORT_NODES = (ast.Import, ast.ImportFrom)
# What a module defines that makes its exports undecidable from its own text.
DYNAMIC = ("__getattr__", "__all__")


def _parsed(data):
    """The module `data` (bytes, or None for no file) parses to, or None."""
    if data is None:
        return None
    try:
        return ast.parse(data)
    except (SyntaxError, ValueError):
        return None


def _key(node):
    return ast.dump(node, include_attributes=False)


def new_imports(head_tree, base_tree):
    """The import statements of `head_tree` that `base_tree` (None: no file) does not
    hold as often, compared as `ast.dump` without positions: an import moved or merely
    reformatted is not new."""
    old = collections.Counter(
        _key(n) for n in (ast.walk(base_tree) if base_tree else ())
        if isinstance(n, IMPORT_NODES))
    out = []
    for node in ast.walk(head_tree):
        if not isinstance(node, IMPORT_NODES):
            continue
        if old[_key(node)]:
            old[_key(node)] -= 1
        else:
            out.append(node)
    return out


def module_of(path, node):
    """The absolute module an ImportFrom in the file at `path` names (a relative one
    from the file's own package, its directory), or None when its dots climb out of
    the tree."""
    if not node.level:
        return node.module
    parts = list(pathlib.PurePosixPath(path).parent.parts)
    up = node.level - 1
    if up > len(parts):
        return None
    base = parts[: len(parts) - up]
    return ".".join(base + ([node.module] if node.module else [])) or None


class Tree:
    """One commit's tree, as git ls-tree and cat-file report it (_scope.py)."""

    def __init__(self, root, rev):
        self.root, self.rev = root, rev

    def kind(self, path):
        """'blob', 'tree', 'commit' (a submodule) or None."""
        found = _scope.entry(self.root, self.rev, path)
        return found[1] if found else None

    def source(self, path):
        return _scope.blob(self.root, self.rev, path)

    def module(self, name):
        """The file that defines module `name`; '' for a namespace package (a directory
        with no __init__.py); None when the tree holds no such module."""
        rel = name.replace(".", "/")
        for cand in (f"{rel}.py", f"{rel}/__init__.py"):
            if self.kind(cand) == "blob":
                return cand
        return "" if self.kind(rel) == "tree" else None

    def first_party(self, name):
        """Whether `name`'s top-level package or module is in this tree."""
        top = name.split(".")[0]
        return self.kind(top) == "tree" or self.kind(f"{top}.py") == "blob"


def bindings(tree):
    """The names a module binds at its top level (under a top-level if, try, with or
    for included), or None when what it exports is not decidable from its own text: a
    star import, a module `__getattr__`, an `__all__`."""
    names, todo = set(), list(tree.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, IMPORT_NODES):
            if any(a.name == "*" for a in node.names):
                return None
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                names.add(node.id)
        elif not isinstance(node, (ast.Lambda, ast.comprehension)):
            todo.extend(ast.iter_child_nodes(node))
    return None if names.intersection(DYNAMIC) else names


def check_import(path, node, merged):
    """(state, [why it does not resolve]) of one import the PR adds: state `checked`, or
    `other` (not first-party), or `not checked: <why>`."""
    if isinstance(node, ast.Import):
        mods = [a.name for a in node.names if merged.first_party(a.name)]
        if not mods:
            return "other", []
        return "checked", [f"module '{m}' is not in the merged tree"
                           for m in mods if merged.module(m) is None]
    mod = module_of(path, node)
    if mod is None:
        return "not checked: its dots climb out of the tree", []
    if not merged.first_party(mod):
        return "other", []
    where = merged.module(mod)
    if where is None:
        return "checked", [f"module '{mod}' is not in the merged tree"]
    names = [a.name for a in node.names]
    if "*" in names:
        return "not checked: a star import", []
    defined = set()
    if where:
        tree = _parsed(merged.source(where))
        defined = bindings(tree) if tree is not None else None
        if defined is None:
            return f"not checked: what {where} exports is not decidable from it", []
    missing = [n for n in names
               if n not in defined and merged.module(f"{mod}.{n}") is None]
    return "checked", [f"'{n}' is bound neither in {where or mod.replace('.', '/') + '/'} "
                       "nor as its submodule" for n in missing]


def sweep(scope, merged_tree):
    """(unresolved [(path, import, why)], checked, files read, not checked [(path,
    why)], not first-party) over the PR's Python files at head."""
    root = scope["root"]
    head, base = Tree(root, scope["head"]), Tree(root, scope["merge_base"])
    merged = Tree(root, merged_tree)
    bad, checked, read, skipped, other = [], 0, 0, [], 0
    for path, change in scope["files"].items():
        if change["status"] == "D" or not path.endswith(".py"):
            continue
        tree = _parsed(head.source(path))
        if tree is None:
            skipped.append((path, "no regular file at head that parses as Python"))
            continue
        read += 1
        for node in new_imports(tree, _parsed(base.source(path))):
            state, whys = check_import(path, node, merged)
            text = ast.unparse(node)
            bad += [(path, text, why) for why in whys]
            if state == "checked":
                checked += 1
            elif state == "other":
                other += 1
            else:
                skipped.append((path, f"`{text}`: {state.removeprefix('not checked: ')}"))
    return bad, checked, read, skipped, other


def render_symbols(scope, applies):
    """symbols.txt: each unresolved import, then what was checked and what was not."""
    if scope.get("files") is None:
        return "NOT CHECKED: git could not name the PR's files (scope.json)\n"
    tree = applies.get("merged_tree")
    if not tree:
        return ("NOT CHECKED: git did not merge the PR's head into its merge target "
                "(applies.json), so there is no merged tree to resolve its imports in\n")
    bad, checked, read, skipped, other = sweep(scope, tree)
    out = [f"UNRESOLVED-IMPORT: {why}\n  added by {path}: {text}" for path, text, why in bad]
    out.append(f"checked {checked} first-party import(s) the PR adds, in {read} Python "
               f"file(s), against the merged tree {tree[:12]}; {other} not first-party; "
               f"{len(skipped)} not checked" + (":" if skipped else ""))
    out += [f"  not checked: {path}: {why}" for path, why in skipped]
    return "\n".join(out) + "\n"


USAGE = """usage: triage.py rules <title> <rules.json> <scope.json>
       triage.py symbols <scope.json> <applies.json>
       triage.py expand <rules.json> <rules.md>
       triage.py mapping"""


def rules_mode(title, facts, scope_path):
    """rules.txt on stdout and the same facts as rules.json (for _panel.py, so no reader
    has to find them in the text again). The PR's files are scope.json's, git's own list
    (_scope.py), each read from git path by path."""
    try:
        files = scoped_files(scope_path)
        types = derive(files, title) if files else []
    except Exception as exc:
        # Never take the review down, and never silently narrow it: files this cannot
        # read fall back to the full rule set, which is the pre-derivation behaviour.
        print(f"  DERIVATION FAILED ({type(exc).__name__}: {exc}) -- falling back to all rules",
              file=sys.stderr)
        print(f"    [derivation-failed     ] {ALL_RULES}")
        _atom_triage.write_facts(facts, None, None, ALL_RULES.split(), [])
        return 0
    if not types:
        print("    [underivable           ] " + ALL_RULES)
        _atom_triage.write_facts(facts, None, None, ALL_RULES.split(), [])
        return 0
    rules = sorted({r for _, rs in types for r in rs.split()})
    print(f"  files={len(files)}  types={len(types)}  rules={len(rules)}/{len(ALL_RULES.split())}")
    depth = _atom_triage.depth(files, types, TEST_PATH.search)
    print(coverage_line(files))
    print(f"  depth: {depth[0]} -- {depth[1]}")
    tiers = {p: "TIER1" if _tier_hit(p, TIER1) else "TIER2" if _tier_hit(p, TIER2)
             else "TIER3" for p in files}
    _atom_triage.write_facts(facts, coverage_text(files), depth, rules,
                             [n for n, _ in types], tiers)
    for n, rs in types:
        print(f"    [{n:20s}] {rs}")
    return 0


def expand_mode(facts, rules_md):
    """The bodies of rules.json's rules; exit 1 naming any rules.md lacks."""
    rule_ids = json.loads(pathlib.Path(facts).read_text(encoding="utf-8"))["rules"]
    text, emitted, missing = expand_rules(rule_ids, pathlib.Path(rules_md).read_text())
    sys.stdout.write(text)
    if missing:
        # A derived rule with no body is a rules.md that drifted from the deriver.
        # Say so loudly: silently emitting 11 of 12 reads exactly like emitting 12.
        print(f"\nMISSING-RULE-TEXT: {' '.join(missing)} derived but not found in "
              f"{rules_md}", file=sys.stderr)
        return 1
    print(f"\n({len(emitted)} rule bodies)", file=sys.stderr)
    return 0


def main(argv):
    if argv == ["mapping"]:
        sys.stdout.write(render_mapping())
        return 0
    if len(argv) == 4 and argv[0] == "rules":
        return rules_mode(*argv[1:])
    if len(argv) == 3 and argv[0] == "expand":
        return expand_mode(*argv[1:])
    if len(argv) == 3 and argv[0] == "symbols":
        scope, applies = (json.loads(pathlib.Path(a).read_text(encoding="utf-8"))
                          for a in argv[1:])
        sys.stdout.write(render_symbols(scope, applies))
        return 0
    print(USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
