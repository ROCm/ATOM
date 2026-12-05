#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Step 1b triage: derive which rule families apply, and collect their evidence.

Replaces Step 3's self-applied prose checklist. Emits only the matching rules so
the model reads ~12 instead of all of them.  Conservative: when a type cannot be decided
structurally it is INCLUDED, never dropped.
"""
import ast, difflib, re, sys, pathlib, collections
from collections import OrderedDict, namedtuple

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


DOWNSTREAM = ("mla", "fused_moe", "attention", "mha", "quant", "gemm_op_a8w8",
              "moe_op", "jit/core")

def parse(diff):
    files, cur = OrderedDict(), None
    for ln in diff.splitlines():
        m = re.match(r"^diff --git a/(\S+) b/(\S+)", ln)
        if m:
            cur = m.group(2); files[cur] = {"add": [], "del": [], "new": False}
        elif cur:
            if ln.startswith("new file mode"): files[cur]["new"] = True
            elif ln.startswith("+") and not ln.startswith("+++"): files[cur]["add"].append(ln[1:])
            elif ln.startswith("-") and not ln.startswith("---"): files[cur]["del"].append(ln[1:])
    return files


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



def conditional_binding(files):
    """D1b: a name assigned only inside an added `if/elif` and used after the block.

    Matching "an `if` exists and something is indented" fired on 68% of 600 PRs, which
    is not a triage. D1b's own text says: assigned on some branches, referenced
    unconditionally later, and exempt when a definitive `else` also assigns it."""
    for f in files.values():
        lines = f["add"]
        for i, l in enumerate(lines):
            m = re.match(r"(\s*)(el)?if\b.*:\s*$", l)
            if not m:
                continue
            base = len(m.group(1))
            assigned, has_else, j = set(), False, i + 1
            while j < len(lines):
                cur = lines[j]
                if not cur.strip():
                    j += 1
                    continue
                ind = len(cur) - len(cur.lstrip())
                if ind <= base:
                    if re.match(r"\s*(else|elif)\b", cur):
                        has_else = has_else or cur.lstrip().startswith("else")
                        j += 1
                        continue
                    break
                a = re.match(r"\s*([A-Za-z_]\w*)\s*=(?!=)", cur)
                if a:
                    assigned.add(a.group(1))
                j += 1
            if has_else or not assigned:
                continue
            after = "\n".join(lines[j:j + 25])
            for name in assigned:
                if re.search(rf"(?<![\w.]){re.escape(name)}\b", after):
                    return True
    return False



C_LIKE = ("cu", "cuh", "h", "hpp", "cpp", "cc")
NOT_A_FIELD = re.compile(r"^\s*(break|continue|return|goto|else|case|default|using|"
                         r"typedef|friend|public|private|protected)\b")


COLLECTABLE = re.compile(r"^def test_\w+|^\s+def test_\w+|^class Test\w+", re.M)


def uncollectable_test_file(diff_text):
    """A new test_*.py from which pytest collects nothing, and no other new test.

    HK6 asks a new op to ship `op_tests/test_*.py`. A file named that but written as a
    `main()` script with `_check()` helpers satisfies HK6 by name and contributes nothing
    to CI: pytest imports it and collects zero tests. aiter#4821 ships two.

    aiter already contains such files, so the style is tolerated and this is not a defect
    on its own -- it fires only when the PR ships no collectable test at all, which is the
    case where HK6 reads as satisfied and the code is in fact untested. 3.8% of the 600-PR
    corpus."""
    collectable = False
    candidates = []
    for blk in re.split(r"(?m)^diff --git ", diff_text)[1:]:
        head = blk.split("\n", 1)[0]
        m = re.match(r"a/(\S+) b/(\S+)", head)
        if not m:
            continue
        path = m.group(2)
        base = path.rsplit("/", 1)[-1]
        if not (base.startswith("test_") and base.endswith(".py")):
            continue
        added = "\n".join(l[1:] for l in blk.split("\n")
                           if l.startswith("+") and not l.startswith("+++"))
        if COLLECTABLE.search(added):
            collectable = True
        elif "\nnew file mode" in blk and len(added) > 300:
            candidates.append(path)
    return [] if collectable else candidates



def dropped_parameter(diff_text):
    """Parameters deleted from a Python signature without the name reappearing anywhere.

    api-signature fires only when a `def`/`void`/`template` line is on both sides of the
    diff -- a signature rewritten in place. Deleting one line of a multi-line signature
    never touches the `def` line, so that family stayed silent on 9-11% of open PRs. The
    Python only: the same regex over C++ reads `std::optional<Tensor>& fp8_out,` as a
    parameter named `std`, and telling a type prefix from a parameter name there needs a
    real declaration parser, not a line pattern.
    """
    files, out = parse(diff_text), []
    add_all = "\n".join(l for f in files.values() for l in f["add"])
    cur, old_side = None, []
    for ln in diff_text.splitlines():
        m = re.match(r"^diff --git a/(\S+) b/(\S+)", ln)
        if m:
            cur, old_side = m.group(2), []
            continue
        if ln.startswith("@@"):
            old_side = []
            continue
        if not cur or ln.startswith(("---", "+++")):
            continue
        if ln.startswith("+"):
            continue
        if not ln.startswith(("-", " ")):
            continue
        body = ln[1:]
        if ln.startswith("-") and cur.endswith(".py") \
                and not re.search(r"^(op_tests|tests)/", cur) and "bench" not in cur:
            m = re.match(r"\s*(\w+)\s*(?::[^=]+)?(?:=\s*\S.*)?,\s*(?:#.*)?$", body)
            name = m.group(1) if m else None
            sig = _open_signature(old_side)
            if name and sig and name not in ("return", "if", "else", "for", "while",
                                             "import", "from") \
                    and not re.search(r"\b%s\b" % re.escape(name), add_all):
                out.append((cur, name, sig))
        old_side.append(body)
    return out


SIG_OPEN = re.compile(r"^\s*(def |void |template|__global__|__device__|\w[\w:<>\s\*&]*\s\w+\s*\()")


def _open_signature(old_side):
    """The signature this line sits inside, or None if its parens already closed.

    A hunk header names the ENCLOSING def, not the construct the line belongs to, so
    `transpose_out=True,` passed to a call in the body of `def asm_moe(` read as a dropped
    parameter of asm_moe. Walking the old side back to an unbalanced `(` is what separates
    the signature from everything written inside it.
    """
    depth = 0
    for prev in reversed(old_side[-40:]):
        code = prev.split("#")[0]
        depth += code.count(")") - code.count("(")
        if depth < 0:
            return prev.strip()[:60] if SIG_OPEN.match(prev) else None
    return None


KERNEL_DIRS = ("aiter/ops/triton/", "_triton_kernels/", "_gluon_kernels/", "/gluon/",
               "aiter/ops/flydsl/", "csrc/kernels/", "csrc/py_itfs_cu/")


def kerneltest_applicability(root):
    """Whether KERNEL_DIRS names a directory that actually exists in this tree.

    KERNEL_DIRS is aiter's kernel source layout. None of those paths exist under ATOM, so
    untested_new_kernel's `new` filter can never match a file: `new` is always `[]`, and
    render_untested_kernel prints the affirmative "no new kernel file without a collectible
    test" on every single PR -- the all-clear for a check that structurally cannot run,
    which is the exact failure this project exists to catch. Saying NOT APPLICABLE instead
    of the dead-green all-clear is this function's whole job. Do not try to make KERNEL_DIRS
    work against ATOM here -- porting it to ATOM's own kernel tree is P1's job, and a guess
    now would just move the falsehood instead of removing it."""
    root = pathlib.Path(root)
    if any((root / d.rstrip("/")).is_dir() for d in KERNEL_DIRS):
        return True, None
    return False, (
        "NOT APPLICABLE: new-kernel-without-test coverage is unverified for ATOM -- "
        "KERNEL_DIRS names aiter's kernel source layout (aiter/ops/triton/, "
        "csrc/kernels/, csrc/py_itfs_cu/, ...), and none of those directories exist in "
        "this tree, so untested_new_kernel can never match a file here. Reporting the "
        "all-clear below anyway would be a check that cannot run reading as a check that "
        "passed. P1 owns porting KERNEL_DIRS to ATOM's own kernel source tree."
    )


def untested_new_kernel(diff_text):
    """New kernel files when the PR adds no test pytest will collect.

    HK6 already fires on new-kernel, but it was prose: the reader had to work out whether
    a test existed. Collectibility is decided by FILENAME, the rule pytest actually uses --
    an earlier version looked only under op_tests/ and tests/, and reported aiter#3991 as
    untested while the PR added five test files under aiter/aot/flydsl/tests/. Whether CI
    then runs them is a separate question, and citest is what answers it. A benchmark is
    not a test -- it is the shape these PRs ship instead of one -- so benchmark directories
    and bench_* files do not count. Merely CONTAINING "bench" does not disqualify a file:
    aiter#2889's test_rmsnorm_bench_against_aiter.py holds two collectible tests.
    """
    files = parse(diff_text)
    new = [p for p, f in files.items()
           if f["new"] and p.endswith((".py", ".cu", ".cuh", ".hip"))
           and any(k in p for k in KERNEL_DIRS)
           and not p.startswith(("op_tests/", "tests/"))
           and not re.search(r"tutorial|template|bench", p)]
    if not new:
        return []
    for p, f in files.items():
        base = p.rsplit("/", 1)[-1]
        if not (base.startswith("test_") or base.endswith("_test.py")):
            continue
        if base.startswith("bench") or re.search(r"/(op_)?benchmarks?/", p):
            continue
        if any(re.match(r"\s*(def test_\w+|class Test\w+)", l) for l in f["add"]):
            return []
    return new


def render_untested_kernel(new):
    if not new:
        return "KERNEL TESTS: no new kernel file without a collectible test"
    out = ["NEW KERNEL, NO COLLECTIBLE TEST -- %d file(s). Collectible means a test_*.py" % len(new),
           "or *_test.py anywhere in the tree; benchmark dirs and bench_* files were not",
           "counted. This is evidence for the reviewer's own judgement, not a rule citation --"
           " no current rule id names an untested new kernel file precisely; HK6 is test-"
           "reference dtype promotion, an unrelated rule, and citing it here was wrong."]
    out += ["  %s" % p for p in new]
    return "\n".join(out)


FLYDSL_BUF_CALLS = ("create_buffer_resource", "ptr_buffer_resource", "make_buffer_tensor",
                     "rsrc")

# ATOM authors its own FlyDSL kernels under atom/mono/ (and the model-specific trees
# atom/models/{deepseek_v41,minimax_m3}/mono/) -- none of those paths contain the
# substring "flydsl", so a path test looking only for that substring (aiter's own
# convention: aiter/ops/flydsl/, aiter/aot/flydsl/) never looks at ATOM's surface at
# all. ATOM's buffer-resource wrapper is also named differently: atom/mono/device/
# ops.py:rsrc(addr, nbytes=None) wraps create_buffer_resource_from_addr, and omitting
# nbytes is unbounded the same way omitting max_size is upstream (PR#2683, fixed
# e1e8cb034, atom/models/deepseek_v41/mono/kernels/index_score.py:352 -- see D11).
ATOM_FLYDSL_PATH = re.compile(r"(^|/)atom/mono/|(^|/)atom/models/[^/]+/mono/")


def _is_flydsl_path(path):
    return "flydsl" in path.lower() or bool(ATOM_FLYDSL_PATH.search(path))


def added_line_numbers(diff_text):
    """path -> {new-side line numbers this diff adds}.

    The collector reads the HEAD file, not the diff text, because a FlyDSL buffer call is
    written across four lines and a `+` prefix on each of them is not a parse tree. Line
    numbers are how the two are joined: parse the whole file, keep the calls whose span
    touches a line this diff added. Reporting a site the PR did not write is how a
    forensic turns into 76 rows of noise.
    """
    out, path, newno = {}, None, 0
    for ln in diff_text.splitlines():
        m = re.match(r"^diff --git a/(\S+) b/(\S+)", ln)
        if m:
            path, newno = m.group(2), 0
            continue
        if ln.startswith("@@"):
            m = re.search(r"\+(\d+)", ln)
            newno = int(m.group(1)) if m else 1
            continue
        if path is None or newno == 0 or ln.startswith(("+++", "---")):
            continue
        if ln.startswith("+"):
            out.setdefault(path, set()).add(newno)
            newno += 1
        elif not ln.startswith(("-", "\\")):
            newno += 1
    return out


def _call_name(node):
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")


def _bound_arg(node):
    """The tensor whose extent is at stake -- first positional, else the pointer kwarg."""
    if node.args:
        a = node.args[0]
        if isinstance(a, ast.Name):
            return a.id
        if isinstance(a, ast.Attribute):
            return a.attr
        # The bound tensor is often built inline -- make_buffer_tensor(make_view(...)).
        # Printing the node class ("Call") tells the reader nothing about which tensor.
        try:
            src = ast.unparse(a)
        except Exception:  # noqa: BLE001 - a label must never take the forensic down
            return type(a).__name__
        return src if len(src) <= 48 else src[:45] + "..."
    for k in node.keywords:
        if k.arg in ("ptr", "tensor", "global_ptr") and isinstance(k.value, ast.Name):
            return k.value.id
    return "?"


def _buffer_bounded(name, node):
    """(bounded, explicit): does this call bound the descriptor, and did it say so?

    `max_size` DEFAULTS to True in both constructors, and flydsl's own docstring spells
    out what that means: "max_size=True (default) sets the descriptor to 0xFFFFFFFF".
    Omitting the argument is therefore identical to asking for no bound at all -- and 21
    of the 138 calls in aiter/ops/flydsl (15%) omit it. Matching only the literal text
    `max_size=True` reads those 21 as clean. That is how PR#5301 came back with nothing:
    its one added buffer call is `fx.rocdl.make_buffer_tensor(view)`, bare.

    Positional forms differ per constructor and are read per constructor:
      create_buffer_resource(memref, stride=0, max_size=True, *, num_records_bytes=None)
      make_buffer_tensor(tensor, max_size=True, *, num_records_bytes=None)
      ptr_buffer_resource(ptr, num_records_bytes)   -- a local helper; arg 2 IS the bound
      rsrc(addr, nbytes=None)   -- ATOM's local helper (atom/mono/device/ops.py); arg 2 /
                                   kwarg `nbytes` IS the bound, same shape as
                                   ptr_buffer_resource, just a different kwarg name
    """
    kw = {k.arg: k.value for k in node.keywords}
    if kw.get("num_records_bytes") is not None:
        return True, None
    if name == "ptr_buffer_resource":
        return len(node.args) >= 2, None
    if name == "rsrc":
        nb = kw.get("nbytes")
        if nb is None and len(node.args) >= 2:
            nb = node.args[1]
        bounded = not (nb is None or (isinstance(nb, ast.Constant) and nb.value is None))
        return bounded, None
    ms = kw.get("max_size")
    if ms is None:
        pos = 2 if name == "create_buffer_resource" else 1
        ms = node.args[pos] if len(node.args) > pos else None
    if isinstance(ms, ast.Constant) and ms.value is False:
        return True, None
    return False, ms is not None


def flydsl_bounds(diff_text, root):
    """Candidate FlyDSL buffer/descriptor bounds not tied to the tensor's real extent.

    FlyDSL needs patching after merge 1.66x as often as the repo average: 20 of the 98
    fix-commits that reference another PR touch it, against a 12.3% share of all commits
    (194/1577), one-sided binomial p=0.015, measured on aiter main 636098e5a. Four of its
    21 precise fixes are this one mechanism:

      de9f1f84a  create_buffer_resource(arg_scale_a, max_size=True) while scale_a is
                 per-row(M) and M is ragged -- fixed to max_size=False plus an explicit
                 num_records_bytes. The comment it also corrected ("B and scales are
                 exact-multiple in N and stay max_size") was false for scale_a: the code
                 was written to match a premise that did not hold.
      e6592c373  make_tensor_descriptor_2d bounding the outer extent and not the inner.
      d19f33251  a 32-bit hardware voffset field overflowing on a >4GB weight.
      8cfa77e48  host declaring i64 for a pointer it passes as i32.

    Nothing covered it. `num_records`, `max_size`, `buffer_resource` and `oob_` appear
    nowhere in rules.md, and B2 -- the single out-of-bounds rule -- is `tl.load` without a
    mask. There is no `tl` in FlyDSL, so even a PR deriving `memory-safety` (B2 D1 G1) got
    a rule that cannot fire on this backend.

    NOT D9. D9 is `index * stride` overflowing int32 in Python, and its scanner already
    reads FlyDSL (it knows the `fx.Int64` spelling). This is the descriptor's num_records
    and the hardware voffset: nothing overflows in Python, the read goes out of bounds on
    the GPU. Two mechanisms, two rules -- do not merge them.

    ATOM's own FlyDSL surface (atom/mono/, atom/models/{deepseek_v41,minimax_m3}/mono/)
    is in scope via `_is_flydsl_path` and `rsrc` is in `FLYDSL_BUF_CALLS` -- see D11 for
    the landed ATOM instance of this exact mechanism (PR#2683, e1e8cb034). Most of ATOM's
    ~18 other `rsrc()` call sites (sync.py epoch/fence flags, step_begin.py mailbox slots,
    ops.py fixed-width tables) are fixed-extent and safe despite omitting `nbytes` -- this
    forensic reports every unbounded call as a candidate, same as it does for aiter's
    `max_size`; D11's prose is what tells the reviewer which candidates are ragged /
    row-addressed (the real defect shape) versus fixed-extent (not a finding).
    """
    added = added_line_numbers(diff_text)
    rows = []
    for path in sorted(added):
        if not path.endswith(".py") or not _is_flydsl_path(path):
            continue
        try:
            tree = ast.parse((pathlib.Path(root) / path).read_text(errors="replace"))
        except (OSError, SyntaxError, ValueError):
            # A file that will not parse is a file this forensic cannot speak about. It is
            # not a finding, and it must not take the rest of the diff down with it.
            continue
        lines = added[path]
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            span = range(node.lineno, getattr(node, "end_lineno", node.lineno) + 1)
            if not any(l in lines for l in span):
                continue
            name = _call_name(node)
            if name in FLYDSL_BUF_CALLS:
                bounded, explicit = _buffer_bounded(name, node)
                if not bounded:
                    if name == "rsrc":
                        msg = "nbytes omitted -- unbounded descriptor (0xFFFFFFFF)"
                    elif explicit:
                        msg = "max_size=True -- descriptor is 0xFFFFFFFF"
                    else:
                        msg = ("max_size omitted, so True -- descriptor is "
                               "0xFFFFFFFF and the call does not say so")
                    rows.append((path, node.lineno, name, _bound_arg(node), msg))
            elif name == "make_tensor_descriptor_2d":
                kws = {k.arg for k in node.keywords}
                if "oob_outer_bound" in kws and "oob_inner_bound" not in kws:
                    rows.append((path, node.lineno, name, _bound_arg(node),
                                 "oob_outer_bound set, oob_inner_bound missing"))
    return rows


AOT_DIR = "aiter/aot/flydsl/"
OPS_PREFIX = "aiter.ops.flydsl"


def aot_symbol_table(root):
    """(module, symbol) -> [aot files importing it]: the contract AOT copies from runtime.

    FlyDSL keeps a second copy of "which variant do we compile" under aiter/aot/flydsl/,
    and the copy drifts. Five of the 21 precise FlyDSL fixes are that drift, and the
    deleted comment in e4c980fec is its confession -- "Match the RT condition in
    fused_moe.py / test_moe_2stage.py" -- a hand-copied runtime condition that stopped
    matching.

    Pairing is by SYMBOL. Two cheaper schemes were measured and rejected:

      name similarity  what sibling_variants already does, which is why A1 never caught
                       this: `parse_csv` and `resolve_flydsl_stage1_tile_n` share nothing.
      directory mirror aot/flydsl/X.py <-> ops/flydsl/X_kernels.py does not hold.
                       chunk_gdn_h.py imports kernels.gdr_prefill and kernels.tensor_shim
                       and there is no chunk_gdn_h_kernels.py; gemm.py alone imports 11
                       ops-side modules. The mirror is a coincidence on three files.

    The import statement is the thing that actually holds: 24 modules, 62 symbols on the
    tree this was written against. Symbol level and not module level is what keeps it
    quiet -- editing an ops-side module without touching AOT is routine, editing one of
    these 62 definitions is not.
    """
    table = {}
    d = pathlib.Path(root) / AOT_DIR
    for f in sorted(d.glob("*.py")) if d.is_dir() else []:
        try:
            tree = ast.parse(f.read_text(errors="replace"))
        except (OSError, SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module \
                    and node.module.startswith(OPS_PREFIX):
                for a in node.names:
                    table.setdefault((node.module, a.name), []).append(
                        AOT_DIR + f.name)
    return table


def _aot_side_text(diff_text):
    """Every line this diff adds under aiter/aot/flydsl/, as one blob."""
    out, keep = [], False
    for ln in diff_text.splitlines():
        m = re.match(r"^diff --git a/(\S+) b/(\S+)", ln)
        if m:
            keep = m.group(2).startswith(AOT_DIR)
            continue
        if keep and ln.startswith("+") and not ln.startswith("+++"):
            out.append(ln[1:])
    return "\n".join(out)


def aot_pairing(diff_text, root, symbol_root=None):
    """New ops-side contracts that aiter/aot/flydsl/ was not taught about.

    The first cut of this looked for "ops changed, AOT untouched" and would have caught
    nothing. Measured against the real pair it was built from -- #4397 (313502261) adding
    resolve_flydsl_stage1_tile_n, #4429 (a177781d4) importing it 32 commits later -- #4397
    DOES touch AOT: grouped_moe.py +19, moe.py +9. The defect is not that AOT was left
    alone. It is that AOT was updated and one path was missed: `resolve_flydsl_stage1_tile_n`
    appears zero times in that commit's AOT hunks.

    So the signal is narrower. A symbol is a candidate when all of:

      1. it is a public top-level definition this diff ADDS (the `def` line itself is an
         added line -- a changed body is not a new contract);
      2. it lands in a module aiter/aot/flydsl/ already imports from, so AOT demonstrably
         depends on that module's contract;
      3. AOT does not already import the symbol -- if it does, the two sides agree;
      4. the name appears nowhere in this diff's AOT hunks, so this PR did not teach AOT
         about it.

    Private helpers (leading underscore) are excluded: they are not a contract.
    """
    added = added_line_numbers(diff_text)
    # The symbol table describes what AOT depends on TODAY, so it is read from the merge
    # target; the changed files are read from the PR head, because `root` here is a tree of
    # the diff's own files and a file this PR ADDS exists nowhere else. Reading both from
    # one tree is what made this collector silent on PR#5301: its two new kernel files are
    # absent from the merge target, and for a MODIFIED file the base-side text does not
    # line up with head-side line numbers at all.
    table = aot_symbol_table(symbol_root or root)
    if not table:
        return []
    aot_modules = {mod for mod, _ in table}
    aot_text = _aot_side_text(diff_text)
    rows = []
    for path in sorted(added):
        if not path.endswith(".py") or not path.startswith("aiter/ops/flydsl"):
            continue
        module = path[:-3].replace("/", ".")
        if module not in aot_modules:
            continue
        try:
            tree = ast.parse((pathlib.Path(root) / path).read_text(errors="replace"))
        except (OSError, SyntaxError, ValueError):
            continue
        users = sorted({u for (mod, _), uu in table.items() if mod == module for u in uu})
        lines = added[path]
        for node in tree.body:
            names = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [node.name]
            elif isinstance(node, ast.Assign):
                names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            for name in names:
                if name.startswith("_") or (module, name) in table:
                    continue
                if node.lineno not in lines:
                    continue
                if re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", aot_text):
                    continue
                rows.append((path, node.lineno, name, users))
    return rows


def render_aot_pairing(rows):
    if not rows:
        return ("AOT PAIRING: no new ops-side contract that aiter/aot/flydsl/ was left "
                "unaware of")
    out = [(f"NEW OPS-SIDE CONTRACT, AOT NOT TAUGHT -- {len(rows)} symbol(s). D12 is the "
            f"rule; this is its evidence."),
           "aiter/aot/flydsl/ pre-compiles kernel variants by re-deriving the runtime's own",
           "conditions, so it holds a second copy of them and the copy drifts. Each symbol",
           "below is newly public in a module AOT already imports from, and its name does",
           "not appear in this diff's AOT hunks. CANDIDATES: a helper the pre-compiler has",
           "no reason to call is fine. Ask whether it decides WHICH variant gets built --",
           "a tile resolver, an activation or bias condition, a dtype parse. #4397 added",
           "resolve_flydsl_stage1_tile_n exactly this way and AOT compiled the wrong tile_n",
           "until #4429."]
    for path, line, name, users in rows:
        out.append(f"  {path}:{line}  {name}  -- module imported by {', '.join(users)}")
    return "\n".join(out)


def render_flydsl_bounds(rows):
    if not rows:
        return ("FLYDSL BOUNDS: no unbounded buffer resource or descriptor on an added line")
    out = [(f"FLYDSL BUFFER BOUNDS -- {len(rows)} candidate(s). B8 (aiter) / D11 (ATOM) is "
            f"the rule; this is its evidence."),
           "CANDIDATES, NOT VERDICTS. max_size=True (or an omitted rsrc nbytes) is right",
           "whenever the bound tensor is full-size, and most are: weights and caches",
           "(sin_cache, cos_cache, rms_weight, block_table, plan) have no ragged dimension.",
           "It is a defect only when the bound dimension is a runtime extent -- M, token",
           "count, num_valid, a per-expert/per-candidate row. Name the value that overflows",
           "before firing."]
    for path, line, call, arg, why in rows:
        out.append(f"  {path}:{line}  {call}({arg})  -- {why}")
    return "\n".join(out)


PYDEF = re.compile(r"^(\s*)def\s+(\w+)\s*\(")
SIB_NOISE = re.compile(r"^\s*(from|import|def |@)")


def _py_functions(text):
    """[(name, body_lines)] -- each def's span runs to the next def at its indent or shallower."""
    lines = text.splitlines()
    starts = [(i, m.group(2), len(m.group(1)))
              for i, l in enumerate(lines) for m in [PYDEF.match(l)] if m]
    out = []
    for k, (i, name, ind) in enumerate(starts):
        end = len(lines)
        for j, _, ind2 in starts[k + 1:]:
            if ind2 <= ind:
                end = j
                break
        out.append((name, lines[i + 1:end]))
    return out


def _variant_pair(a, b):
    """True when two function names are variants: a shared stem, not the same name.

    `_dynamic_per_tensor_quant_fp8_i8_kernel` and `_static_per_tensor_quant_fp8_i8_kernel`
    share 30 characters; `_flydsl_stage1_wrapper` and `_adaptive_moe_sort` share nothing
    that long. Without this the check fires on 23.3% of the corpus, mostly on helpers that
    merely sit in the same file.

    Deliberately not a list of variant suffixes. Adding one (_opt, _v2, _prefill, _decode,
    ...) takes 18.3% to 10.8% and the 43 it drops are mostly real: kernel_unified_attention_2d
    against _3d, three times over, and select_2d_config against select_3d_config. D9's rule
    body records the same lesson from the other direction -- do not narrow it to a name list.
    """
    if not a or not b or a == b:
        return False
    m = difflib.SequenceMatcher(None, a, b).find_longest_match(0, len(a), 0, len(b))
    return m.size >= 8


def sibling_variants(diff_text, root):
    """Lines this PR changed that a variant of the changed function still carries.

    A1 asks whether the sibling kernel has the same bug and has never had an answer: twins
    compares whole FILES, and A1's own example -- aiter#3841, a decode kernel fixed while
    `_prefill_opt` beside it was not -- is two functions in ONE file. 18.3% of 600 open
    PRs. Python only: every hit was, and splitting C bodies by brace depth is a heuristic
    with nothing to show for it.

    Evidence, not a finding. A variant legitimately diverges; what the reader is being
    handed is the pair, so that judgement is made rather than skipped.
    """
    out = []
    for path, blk in _diff_blocks(diff_text):
        if not path.endswith(".py") or "new file mode" in blk:
            continue
        if re.search(r"^(op_tests|tests)/|bench|3rdparty", path):
            continue
        try:
            funcs = _py_functions((pathlib.Path(root) / path).read_text(errors="replace"))
        except OSError:
            continue
        if len(funcs) < 2:
            continue
        scope = ""
        for ln in blk.split("\n"):
            h = re.match(r"^@@ [^@]*@@\s*(.*)$", ln)
            if h:
                scope = h.group(1)
                continue
            if not ln.startswith("-") or ln.startswith("---"):
                continue
            s = ln[1:].strip()
            if len(s) < 25 or TRIVIAL_LINE.match(ln[1:]) or SIB_NOISE.match(s):
                continue
            # a line that computes or decides something -- not a bare rebinding, and not
            # a docstring's `x: [BLOCK_SIZE_M, BLOCK_SIZE_N], fp32`
            if re.match(r"^\w+\s*=\s*[\w.\"\'()]+$", s) or re.match(r"^\w+\s*:\s*\[", s):
                continue
            if not re.search(r"[-+*/%<>]|\w\[|\)\s*\.|\bif\b|\breturn\b|=", s):
                continue
            fm = re.search(r"\b(\w+)\s*\(", scope)
            changed = fm.group(1) if fm else None
            for name, body in funcs:
                if not _variant_pair(changed, name):
                    continue
                if any(x.strip() == s for x in body):
                    out.append((path, changed, name, s[:70]))
    seen, uniq = set(), []
    for o in out:
        if (o[0], o[2]) not in seen:
            seen.add((o[0], o[2]))
            uniq.append(o)
    return uniq[:6]


TRIVIAL_LINE = re.compile(r"^\s*[\}\{\)\(\];,\\]*\s*$|^\s*(#|//|\*)")


def _diff_blocks(diff_text):
    for blk in re.split(r"(?m)^diff --git ", diff_text)[1:]:
        m = re.match(r"a/(\S+) b/(\S+)", blk.split("\n", 1)[0])
        if m:
            yield m.group(2), blk


def render_siblings(rows):
    if not rows:
        return "SIBLINGS: no variant of a changed function still carries a changed line"
    out = ["VARIANT SIBLING STILL CARRIES A CHANGED LINE -- %d pair(s). A1 is the rule;"
           % len(rows),
           "divergence can be correct, so this is the pair to judge, not a finding."]
    for path, changed, sib, line in rows:
        out.append("  %s: %s -> %s" % (path, changed, sib))
        out.append("      %s" % line)
    return "\n".join(out)


OWN_TREE = pathlib.Path(__file__).resolve().parents[3]


def _head_date(root):
    try:
        import subprocess
        r = subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%h %ad",
                            "--date=short"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or "not a git checkout"
    except Exception:
        return "unreachable"


def tree_root(arg):
    """The tree a forensic reads, with a warning when it is not the one shipping this file.

    Every root-taking mode answers a question about the MERGE TARGET -- is this struct
    pinned, does a CI job scan this path, does a sibling still carry this line. Pointed at
    a second checkout the answers stay well-formed and quietly describe a different repo.

    That is not hypothetical. A sweep and then a follow-up both read a checkout 53 days
    behind, concluded that nothing pinned `pa_sparse_prefill_kargs`, and filed D11's worked
    example as fiction -- confirmed twice over, because the field offsets are pinned through
    a macro and a literal `offsetof(` is absent either way. The rule was right. fetch.sh
    always passes the correct root because it takes it from `git rev-parse --show-toplevel`;
    it is the hand-run measurement that goes wrong, and that is what this line is for.
    """
    root = pathlib.Path(arg).resolve()
    if root != OWN_TREE:
        print("warning: reading %s, but this skill ships from %s.\n"
              "         given: %s\n         skill: %s\n"
              "         Forensics answer questions about the merge target; a second "
              "checkout answers them about itself."
              % (root, OWN_TREE, _head_date(root), _head_date(OWN_TREE)), file=sys.stderr)
    return root


GUARD_LINE = re.compile(r"(\bassert\b|torch\.zeros|\.contiguous\(\)|AITER_CHECK|TORCH_CHECK)")


def _guard_subject(line):
    return set(re.findall(r"\b[a-z_][a-z0-9_]{3,}\b", line.lower())) - GUARD_NOISE


def guard_changes(diff_text):
    """Each guard the diff deletes, and what became of it: moved, changed, or gone.

    `invariant-removed` fires on 69 of 600 open PRs and D4 is red, so the reviewer has to
    establish what happened to every deleted assert by hand -- deleted_guard_symbols says
    itself that the usual answer is "it moved". In 14.5% of them every deleted guard is
    added straight back unchanged and there is nothing to review at all; 58% drop at least
    one outright, and 46% return at least one in changed form.

    The rest is why this reports the pair instead of filtering on it. A guard that returns
    in changed form looked like the same non-event, and is where the finding actually
    lives: aiter#4295 replaces a null check with a size check and the null check is simply
    gone, aiter#4279 halves a TORCH_CHECK bound, aiter#5168 widens an equality to a set
    membership. Suppressing those would have hidden three real weakenings out of seven read.
    """
    files = parse(diff_text)
    dele = [l for f in files.values() for l in f["del"]
            if GUARD_LINE.search(l) and not is_comment_line(l)]
    add = [l for f in files.values() for l in f["add"] if not is_comment_line(l)]
    add_exact = {l.strip() for l in add}
    add_guards = [l.strip() for l in add if GUARD_LINE.search(l)]
    moved, changed, gone = [], [], []
    for d in dele:
        ds = d.strip()
        if ds in add_exact:
            moved.append(ds)
            continue
        best, score = None, 0
        for a in add_guards:
            n = len(_guard_subject(ds) & _guard_subject(a))
            if n > score:
                best, score = a, n
        if score >= 2:
            changed.append((ds, best))
        else:
            gone.append(ds)
    return moved, changed, gone


def render_guard_changes(res):
    moved, changed, gone = res
    if not (moved or changed or gone):
        return "GUARDS: this diff deletes no assert, check, zero-init or contiguous call"
    out = ["GUARDS DELETED -- %d returned unchanged, %d returned in changed form, %d gone."
           % (len(moved), len(changed), len(gone))]
    if changed:
        out.append("The changed ones are where D4 and B7 live: same subject, "
                   "different bound.")
    for a, b in changed[:8]:
        out.append("  changed:")
        out.append("    - %s" % a[:110])
        out.append("    + %s" % b[:110])
    for g in gone[:8]:
        out.append("  gone:    %s" % g[:110])
    if moved:
        out.append("  moved unchanged: %d line(s); the invariant still holds somewhere"
                   % len(moved))
    return "\n".join(out)


# A parenthetical between the verb and the dashes is how a reviewer says the claim was
# narrowed rather than dropped -- `WARN SURVIVED (severity reduced) -- ...`. Rejecting it
# as MALFORMED taught two reviews to re-encode the same fact as prose, which is a worse
# record of what happened.
REFUTATION = re.compile(
    r"^\s*(RED|WARN|NOTE)\s+(SURVIVED|KILLED)\s*(\([^)]{0,60}\))?\s*(?:--|—|:)\s*(.+)$")
REFUTE_SURFACE = re.compile(
    r"^(i )?(re-?)?(checked|verified|confirmed|reviewed|looked)\b.{0,40}$", re.I)


def audit_refutations(text, diff_text, card_text):
    """Step 7.6: every finding the card reports had to survive an attempt to kill it.

    A review that runs all five other gates can still ship a claim whose premise is
    simply false. aiter#5072 reported 125 of 174 config rows as unreachable, marked
    `[verified]`, having reasoned about `getPaddedM`'s padding chain -- and
    `get_CKGEMM_config` loops `for gl in [None, 0, 1]`, so exact M is tried first and
    those rows are reachable. Ten seconds of reading the lookup would have killed it.
    Nothing in the review asked for those ten seconds.

    So the gate asks for the attempt, not for a verdict it cannot judge. What it can
    check is that an attempt was made per reported finding, that it names something
    consulted -- a path, a symbol, a command -- and that the reasoning is not the word
    "checked" with nothing behind it.

    Self-refutation is the weaker tier. It catches a premise never tested; it does not
    catch a reviewer attached to a conclusion. SKILL.md says so and points at the
    independent pass for anyone who wants the stronger one.
    """
    if not (text or "").strip():
        return ["REFUTATIONS MISSING: Step 7.6 writes one line per reported finding "
                "before the card is judged"]
    reported = len([l for l in (card_text or "").splitlines()
                    if l.lstrip().startswith(("\U0001F534", "\u26A0", "\U0001F4DD"))])
    rows, problems = [], []
    for ln in text.splitlines():
        m = REFUTATION.match(ln)
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        if not m:
            problems.append(("MALFORMED", ln.strip()[:70],
                             "expected `RED|WARN|NOTE SURVIVED|KILLED -- what was checked "
                             "and why it did or did not die`"))
            continue
        sev, outcome, _note, why = m.groups()
        rows.append((sev, outcome, why))
        if len(why.strip()) < MIN_CORE_REASON or REFUTE_SURFACE.match(why.strip()):
            problems.append(("NO-ATTEMPT", why.strip()[:70],
                             "names nothing that was consulted; a refutation that cannot "
                             "be repeated is not one"))
            continue
        cited = [c for c, _ in CITATION.findall(why)]
        tokens = set(re.findall(r"\b\w+\b", why))
        if not cited and not (tokens & changed_tokens(diff_text)) \
                and not WORK_ARTIFACT.search(why) \
                and not re.search(r"`[^`]+`|\bgit \w+|\bgrep\b|\bpytest\b|\b\w+/\w+", why):
            problems.append(("UNSOURCED", why.strip()[:70],
                             "no file, symbol or command -- say what you opened"))
    survived = [r for r in rows if r[1] == "SURVIVED"]
    if reported and len(survived) < reported:
        problems.append(("UNREFUTED-FINDING", f"{reported} reported, {len(survived)} survived",
                         "every finding on the card needs a line saying it survived"))
    if problems:
        out = [f"REFUTATION INCOMPLETE: {len(rows)} attempt(s), {len(problems)} problem(s)"]
        for kind, what, why in problems[:8]:
            out.append(f"{kind}: {what}")
            out.append(f"  {why}")
        return out
    return [f"REFUTATIONS COMPLETE: {len(rows)} attempted, {len(survived)} survived, "
            f"{len(rows) - len(survived)} killed before reaching the card"]


INDEP = re.compile(r"^\s*(SURVIVED|KILLED)\s*(\([^)]{0,60}\))?\s*(?:--|—|:)\s*(.+)$")
INDEP_NONE = re.compile(r"^\s*NONE AVAILABLE\s*(?:--|—|:)\s*(.+)$")


def audit_independent(text, card_text):
    """Step 7.7: a reader who has not seen the reasoning judges each reported finding.

    Measured over 200 PRs in four waves: Step 7.6's self-refutation kills 260-280
    candidates per 50 PRs, real work by any measure -- and 28% of what survives it and
    reaches a card is still killed by an independent adversary told the findings are false
    until defended. Four rounds of fixing the tools moved the gate pushbacks (64 to 33) and
    the completion rate (47/50 to 49/50) and did not move that number at all. Refuting your
    own finding catches a premise you never tested. It does not catch a conclusion you are
    committed to, and no amount of instructing yourself harder substitutes for a reader who
    was never committed.

    The step does not require the ability to spawn anything. Hand $WORK/card.md, the diff
    and the merge-target path to a second agent or a person, with no part of your reasoning
    attached, and record what comes back. What this gate can check is that it happened, per
    finding, with something named that a third party could open -- and, when no such reader
    exists, that the card says so instead of implying one looked.
    """
    reported = [l for l in (card_text or "").splitlines()
                if l.lstrip().startswith(("\U0001F534", "\u26A0", "\U0001F4DD"))]
    if not (text or "").strip():
        return ["INDEPENDENT REFUTATION MISSING: Step 7.7 writes one line per reported "
                "finding, or `NONE AVAILABLE -- <reason>` if no independent reader exists"]
    none = INDEP_NONE.match((text or "").strip().splitlines()[0])
    if none:
        if reported and "not independently refuted" not in (card_text or "").lower():
            return ["INDEPENDENT REFUTATION DECLARED UNAVAILABLE, CARD DOES NOT SAY SO: "
                    "add `not independently refuted` to the review line, so a reader knows "
                    "these findings carry only the author's own check"]
        return ["INDEPENDENT REFUTATION: none available (%s); the card says so"
                % none.group(1)[:60]]
    rows, problems = [], []
    for ln in text.splitlines():
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        m = INDEP.match(ln)
        if not m:
            problems.append(("MALFORMED", ln.strip()[:70],
                             "expected `SURVIVED|KILLED -- what the reader checked`"))
            continue
        outcome, _note, why = m.groups()
        rows.append((outcome, why))
        if len(why.strip()) < MIN_CORE_REASON or REFUTE_SURFACE.match(why.strip()):
            problems.append(("NO-ATTEMPT", why.strip()[:70],
                             "names nothing the reader opened"))
    killed = [r for r in rows if r[0] == "KILLED"]
    survived = [r for r in rows if r[0] == "SURVIVED"]
    if reported and len(survived) < len(reported):
        problems.append(("UNDEFENDED-FINDING",
                         f"{len(reported)} on the card, {len(survived)} defended",
                         "a finding an independent reader did not clear must come off the "
                         "card, not stay on it"))
    if problems:
        out = [f"INDEPENDENT REFUTATION INCOMPLETE: {len(rows)} judged, "
               f"{len(problems)} problem(s)"]
        for kind, what, why in problems[:8]:
            out.append(f"{kind}: {what}")
            out.append(f"  {why}")
        return out
    return [f"INDEPENDENTLY REFUTED: {len(rows)} judged, {len(survived)} defended, "
            f"{len(killed)} killed by a reader who had not seen the reasoning"]


def is_comment_line(line):
    s = line.strip()
    return (not s) or s.startswith(("#", "//", "/*", "*", '"""', "'''"))


def comment_dominated(diff_text, threshold=0.10, floor=60):
    """The non-comment lines of a diff that is almost entirely comments.

    Rare -- 2 of 600 open PRs -- and worth having for the leverage: aiter#4062 changes
    7963 lines across 252 files of which 4 are code, and aiter#4061 changes 6328 of which
    128 are. Those few lines are the entire review; everything else is prose. A reviewer
    facing an 8000-line "condense comments" diff either reads none of it or reads it for
    hours, and both of those miss the four lines."""
    changed = []
    cur = None
    # A `/* ... */` block whose continuation lines carry no leading `*` reads as code
    # line by line. aiter#4061's rewritten quant_utils.cuh header is exactly that, and
    # every one of its prose lines was listed as something to review.
    in_block = {"+": False, "-": False}
    for ln in diff_text.splitlines():
        m = re.match(r"^diff --git a/\S+ b/(\S+)", ln)
        if m:
            cur = m.group(1)
            in_block = {"+": False, "-": False}
            continue
        if ln[:1] not in "+-" or ln.startswith(("+++", "---")):
            continue
        sign, body = ln[0], ln[1:]
        was_in = in_block[sign]
        opens = body.count("/*")
        closes = body.count("*/")
        if opens > closes:
            in_block[sign] = True
        elif closes and was_in:
            in_block[sign] = False
        # Marked as prose, not dropped: the floor and the ratio are about the whole
        # diff, and dropping these left a 6000-line comment rewrite looking like a
        # two-line diff that fell under the floor.
        changed.append((cur, sign, body, was_in))
    if len(changed) < floor:
        return None
    code = [(p_, sg, b) for p_, sg, b, prose in changed
            if not prose and not is_comment_line(b)]
    if len(code) / len(changed) > threshold:
        return None
    # A line whose only change is its trailing comment is not a code change.
    # aiter#4062 reads as four code lines until the trailing comments are stripped,
    # and then as zero, which is the truthful answer for a comment-only PR.
    removed = collections.Counter()
    added = collections.Counter()
    for path, sign, body in code:
        key = (path, strip_trailing_comment(body))
        (removed if sign == "-" else added)[key] += 1
    real = []
    for path, sign, body in code:
        key = (path, strip_trailing_comment(body))
        other = added if sign == "-" else removed
        if other[key]:
            other[key] -= 1
            continue
        real.append((path, sign, body))
    return len(changed), real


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
    # Both counts exclude tests, for the same reason and so they cannot disagree: a diff
    # of three source files and nine test files is three files of review surface, and
    # counting the nine would flag exactly the PRs that are best covered.
    code = {path: f for path, f in files.items() if not TEST_PATH.search(path)}
    nf = len(code)
    na = sum(len(f["add"]) for f in code.values())
    if nf <= BIG_FILES and na <= BIG_ADDED:
        return f"  coverage: {nf} files / {na} added lines -- within one review pass"
    over = []
    if nf > BIG_FILES:
        over.append(f"{nf} files (p90 across 40 merged ATOM PRs is 11)")
    if na > BIG_ADDED:
        over.append(f"{na} non-test added lines (p90 across 40 merged ATOM PRs is 519)")
    return (
        "  coverage: BEYOND ONE PASS -- " + "; ".join(over) + ". Findings below are a "
        "sample, not a sweep: re-reviews of a diff this size return a similar count each "
        "time without converging. Recommend splitting along the seams the diff already "
        "has -- a reader cannot tell a complete review from a partial one by reading it."
    )


def derive(files, title="", raw_diff="", artifacts=None):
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
    # every PR that touches the skill. Prose about a token is not a use of it.
    add = "\n".join(
        l
        for path, f in files.items()
        if not path.startswith(".claude/")
        for l in f["add"]
    )
    t = []
    def hit(name, rules): t.append((name, rules))

    # `.claude/` joins INFRA for the same reason `.github/` is here: it is the machinery
    # that runs the review, not the runtime the rules are about. A skills-only diff has no
    # kernel, dtype or stream surface for any family to be right about.
    INFRA = (".github/", ".claude/", "docs/", "3rdparty/", ".gitignore", "requirements",
             "README", "CONTRIBUTING", ".gitmodules", "setup.py", "pyproject.toml")
    if paths and all(p.startswith(INFRA) or p.endswith((".md", ".txt", ".cfg", ".toml"))
                     or "/docs/" in p for p in paths):
        return [("infra-only", "NONE")]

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
    # surface: five months old, discovered mid-P1, never mined before and -- until
    # flydsl_bounds()'s path/name gate was broadened to know ATOM's `rsrc()` wrapper and
    # these directories -- invisible to the forensic too. D11 is anchored on a real merged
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
    if re.search(r"(?mi)^\+\s*(?:#|//)[^\n]*\b(?:work\s?around|temporar\w*|for now|hack|WAR)\b",
                 raw_diff or ""):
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

    # Families a tree decides, not the diff's lines (ATOM-only; the forensics live in
    # _merged_tree.py and _stale_text.py beside this file). fetch.sh writes their
    # artifacts before `rules` and hands them over. Each artifact says two things, read
    # apart: its status (did the whole check run?) and its finding rows. A finding row
    # derives the rule; any status but `complete` (`partial`, `not-run`, no status
    # line, an unreadable file) derives it as `-not-run` too, since the reviewer then does by
    # hand what the check did not -- whatever rows it found.
    # After the generic fallback on purpose: these add to a rule set, never stand in.
    # No work dir (a hand run) asks nothing of the trees: neither is derived.
    callers = tree_verdict(artifacts, "main_callers.txt")
    if callers and callers.found:
        hit("callers-on-main", "B5")
    if callers and callers.status != "complete":
        hit("callers-on-main-not-run", "B5")
    text = tree_verdict(artifacts, "stale_text.txt")
    if text and text.found:
        hit("text-outside-diff", "S1")
    if text and text.status != "complete":
        hit("text-outside-diff-not-run", "S1")
    # STEP6: Step 6's method checks, on a diff that adds a condition to non-test code.
    if any(STEP6_CONDITION.search(strip_trailing_comment(l))
           for path, f in files.items()
           if not TEST_PATH.search(path) and path.endswith(STEP6_CODE)
           for l in f["add"] if not is_comment_line(l)):
        hit("review-method", "STEP6")
    return t


# Step 1 artifacts `triage.py rules <diff> <title> <work-dir>` reads before deriving:
# file -> its finding rows. B5 reached a review only through `aiter-dep` before, so its
# own cases never derived it: ATOM#4082 (Rust), #3718 (a new test calling a signature
# main had narrowed), #3353 -> #3921 and #3810 -> #4139 (main's tests building the
# object with __new__).
TREE_FINDINGS = {
    "main_callers.txt": r"^(MAIN-CALLER|REMOVED-NAME|INIT-BYPASS):",
    "stale_text.txt": r"^STALE-TEXT:",
}
DERIVE_ARTIFACTS = tuple(TREE_FINDINGS)
# An artifact's first line: `STATUS: complete`, or `partial` / `not-run` with a reason.
TREE_STATUS = re.compile(r"STATUS: (complete|partial|not-run)(?: -- .*)?")
TreeVerdict = namedtuple("TreeVerdict", "status found")


def tree_verdict(artifacts, name):
    """TreeVerdict(status, has finding rows) of a Step 1 artifact, or None when not
    given. The status is its first line's; an artifact without one did not finish."""
    text = (artifacts or {}).get(name)
    if text is None:
        return None
    m = TREE_STATUS.fullmatch(text.split("\n", 1)[0].strip())
    found = re.search(TREE_FINDINGS[name], text, re.M) is not None
    return TreeVerdict(m.group(1) if m else "not-run", found)


# A condition a dispatch, refusal or guard adds: what STEP6's checks are about.
STEP6_CODE = (".py", ".rs", ".c", ".cc", ".cpp", ".cu", ".h", ".hpp", ".hip")
STEP6_CONDITION = re.compile(r"^\s*(?:if|elif|while|assert)\b|\bif\b.+\belse\b|\bgetattr\(|"
                             r"^\s*raise\b|^\s*return\b.*\b(?:and|or|not)\b")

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
             "I1 J1 HK1 HK2 HK4 HK5 STEP4 STEP6 S1 T1 T3 T6 T8 N1 N2 N3 N4 N5 N6")

GUARD_NOISE = frozenset("""not is None True False and or in if else self len int float
str bool tuple list dict set all any isinstance type return raise sizeof static_assert
torch aiter np dtypes""".split())


def deleted_guard_symbols(diff_text):
    """Symbols named by a guard the diff removes.

    The `invariant-removed` family fires on assert / *_CHECK / `.contiguous()` /
    `torch.zeros` in deleted lines, but this collected symbols only from the first three.
    A removed `.contiguous()` normalisation -- the most common shape of the finding, and
    the one where the answer is usually "it moved" -- produced no evidence at all, so the
    reviewer was back to grepping by hand, which is what this exists to stop.
    aiter#5235 relocates two of them and the collector said nothing."""
    syms = set()
    for ln in diff_text.splitlines():
        if not ln.startswith("-") or ln.startswith("---"):
            continue
        body = ln[1:]
        if re.search(r"\b(assert|AITER_CHECK|TORCH_CHECK)\b", body):
            # The subject of the guard, whatever shape it takes. Matching only
            # `X is not None` and `X->` extracted nothing from 51 of the 57 corpus PRs
            # that delete a guard: `assert causal, "..."`, `assert WQ.dtype == fp8`,
            # `assert num_head_qo % 16 == 0`, `assert gfx_version in (...)` are all
            # guards whose subject is simply the first identifier after the keyword.
            cond = re.sub(r"^.*?\b(?:assert|AITER_CHECK|TORCH_CHECK)\b\s*\(?", "", body)
            cond = cond.split(",")[0]
            for m in re.finditer(r"\b([a-zA-Z_]\w*)\b", cond):
                name = m.group(1)
                if name in GUARD_NOISE:
                    continue
                syms.add(name)
                break                      # the subject, not every token
            for m in re.finditer(r"\b([a-zA-Z_]\w*)\s+is\s+not\s+None", body):
                syms.add(m.group(1))
            for m in re.finditer(r"\b([a-zA-Z_]\w*)->", body):
                syms.add(m.group(1))
        if re.search(r"\.contiguous\(\)|torch\.zeros|\.zero_\(\)", body):
            # the thing being normalised: `self.w2 = w2 if ... else w2.contiguous()`
            m = re.match(r"\s*(?:self\.)?([a-zA-Z_]\w*)\s*=", body)
            if m:
                syms.add(m.group(1))
            for m in re.finditer(r"\b([a-zA-Z_]\w*)\.(?:contiguous|zero_)\(\)", body):
                syms.add(m.group(1))
    return sorted(syms)

def evidence(sym, files):
    out = []
    for f in files:
        p = pathlib.Path(f)
        if not p.exists():
            continue
        hits = [(i, l.rstrip()) for i, l in enumerate(p.read_text(errors="replace").splitlines(), 1)
                if re.search(rf"\b{re.escape(sym)}\b", l)]
        if hits:
            out.append((f, hits))
    return out


# ---------------------------------------------------------------- symbol sweep
STDLIB_OR_THIRD_PARTY = re.compile(
    r"^(torch|pytest|numpy|np|pandas|einops|triton|typing|dataclasses|functools|"
    r"itertools|pathlib|argparse|logging|os|sys|re|json|math|time|random|"
    r"collections|contextlib|subprocess|warnings|abc|enum|copy|__future__)\b")


def added_imports(diff_text):
    """(module, [names], line) for every import line the diff ADDS.

    Relative imports are resolved against the file they appear in, so `from .chip_info
    import get_asic_revision` inside aiter/jit/utils/asm_guard.py becomes
    aiter.jit.utils.chip_info. Skipping them entirely left the one case where an
    unresolvable import is worst -- a Tier-1 PR wiring a new module into
    aiter/__init__.py, where a bad relative import breaks `import aiter` outright."""
    out = []
    cur_pkg = None
    for ln in diff_text.splitlines():
        m = re.match(r"^diff --git a/\S+ b/(\S+)", ln)
        if m:
            path = m.group(1)
            # `is_pkg_init` matters: for aiter/ops/flydsl/__init__.py the containing
            # package IS aiter.ops.flydsl, while for aiter/ops/flydsl/x.py it is the
            # parent of x. Stripping `.__init__` and then dropping a component as well
            # resolved `from .kernels.foo import ...` in aiter/ops/flydsl/__init__.py to
            # aiter.ops.kernels.foo -- a module that does not exist -- and reported the
            # PR that wrote it (aiter#4515).
            cur_pkg = path[:-3].replace("/", ".") if path.endswith(".py") else None
            cur_is_pkg_init = bool(cur_pkg) and cur_pkg.endswith(".__init__")
            if cur_is_pkg_init:
                cur_pkg = cur_pkg[: -len(".__init__")]
            continue
        if not ln.startswith("+") or ln.startswith("+++"):
            continue
        if cur_pkg is None:
            # Not a .py file. An `import` line inside docs/tutorials/add_new_op.rst is a
            # worked example, not code, and `from ..jit.core import compile_ops` there
            # was reported as a missing module on two PRs.
            continue
        body = ln[1:].strip()
        rel = re.match(r"from\s+(\.+)([\w.]*)\s+import\s+(.+)$", body)
        if rel:
            dots, tail, names = rel.group(1), rel.group(2), rel.group(3)
            parts = cur_pkg.split(".") if cur_is_pkg_init else cur_pkg.split(".")[:-1]
            up = len(dots) - 1
            if up > len(parts):
                continue                              # escapes the tree; leave alone
            base = parts[: len(parts) - up] if up else parts
            mod = ".".join(base + ([tail] if tail else []))
            names = names.split("#")[0].replace("(", "").replace(")", "")
            out.append((mod, [n.strip().split(" as ")[0]
                              for n in names.split(",") if n.strip()], body))
            continue
        m = re.match(r"from\s+([\w.]+)\s+import\s+(.+)$", body)
        if m:
            mod, names = m.group(1), m.group(2)
            names = names.split("#")[0].replace("(", "").replace(")", "")
            out.append((mod, [n.strip().split(" as ")[0] for n in names.split(",") if n.strip()], body))
            continue
        m = re.match(r"import\s+([\w.]+)", body)
        if m:
            out.append((m.group(1), [], body))
    return out


def resolve_module(mod, root):
    """Path of the .py/package backing a dotted module, or None.

    A directory with no __init__.py is a namespace package and imports fine --
    aiter/utility is one. Requiring __init__.py reported it as hallucinated."""
    rel = mod.replace(".", "/")
    for cand in (root / f"{rel}.py", root / rel / "__init__.py"):
        if cand.exists():
            return cand
    d = root / rel
    if d.is_dir():
        return d          # namespace package: exists, symbols unresolvable here
    return None


def symbol_defined(path, name):
    if path.is_dir():
        return True       # namespace package: cannot disprove without walking it
    # `from pkg import sub` binds a SUBMODULE, which need not be named in
    # __init__.py at all. Searching only the __init__ text called four real
    # imports invented across the 600-PR corpus -- aiter.jit/core,
    # aiter.jit.utils/chip_info, flydsl.kernels/{buffer_ops,vector}.
    if path.name == "__init__.py":
        pkg = path.parent
        if (pkg / f"{name}.py").exists() or (pkg / name).is_dir():
            return True
    try:
        src = path.read_text(errors="replace")
    except Exception:
        return True   # unreadable: do not accuse
    if re.search(rf"^\s*(def|class)\s+{re.escape(name)}\b", src, re.M):
        return True
    if re.search(rf"^\s*{re.escape(name)}\s*[:=]", src, re.M):
        return True
    # re-exported through a star import or __all__; cannot disprove statically
    if "import *" in src or "__all__" in src:
        return True
    return False


def sweep_symbols(diff_text, root):
    """Imports the diff adds that cannot be resolved against `root`. Conservative:
    anything not clearly first-party, or not clearly absent, is left alone.

    `root` MUST be a checkout of the branch this PR will merge INTO, fetched fresh --
    not the PR base, and not whatever the reviewer happens to have on disk. The tree
    you resolve against decides whether this check fires at all, and a stale root
    silently reports nothing. aiter#4994 is the worked example: it added
    `from aiter.ops.flydsl.utils import is_flydsl_available`, and #5116 (3b2a9ce6)
    had deleted that module from main 19 hours earlier. Run against the PR's own base
    the import resolves and this returns clean; run against main-at-merge-time it
    reports. #4994 merged green and was reverted 5.5 hours later (283e1d4b).

    A hit is therefore a REBASE signal, not an accusation of invention -- the import
    may well have been valid when it was written.

    Files the diff ITSELF adds count as existing. The tree available here is the
    base, not head, so without this every PR that adds a module and imports it --
    32% of open aiter PRs, measured -- is reported as unresolved. The check
    that matters is 'this symbol exists nowhere, including in the PR', not 'this
    symbol is missing from base'."""
    bad = []
    added_paths, cur = set(), None
    for ln in diff_text.splitlines():
        m = re.match(r"^diff --git a/(\S+) b/(\S+)", ln)
        if m:
            cur = m.group(2)
        elif ln.startswith("new file mode") and cur:
            added_paths.add(cur)
        elif ln.startswith(("rename to ", "copy to ")):
            # A moved file has no `new file mode`; git writes `rename from`/`rename to`
            # and, at similarity 100%, no hunks at all. Counting only new-file markers
            # made every reorganisation PR report its own destination paths as missing
            # modules -- aiter#5254 moves 74 files under a new linear_attention/ package
            # with 53 renames and 5 new files, and produced 83 UNRESOLVED-IMPORT lines,
            # every one of them pointing at a path the PR itself creates.
            added_paths.add(ln.split(" to ", 1)[1].strip())
    added_syms = set()
    for ln in diff_text.splitlines():
        if ln.startswith("+") and not ln.startswith("+++"):
            m = re.match(r"\s*(?:def|class)\s+(\w+)", ln[1:])
            if m:
                added_syms.add(m.group(1))
            m = re.match(r"\s*(\w+)\s*[:=]", ln[1:])
            if m:
                added_syms.add(m.group(1))
    for mod, names, line in added_imports(diff_text):
        # No `mod.startswith(".")` here: added_imports resolves relative imports against
        # the file they appear in, so nothing dotted-relative reaches this point.
        if STDLIB_OR_THIRD_PARTY.match(mod):
            continue
        top = mod.split(".")[0]
        if not (root / top).exists() and not (root / f"{top}.py").exists():
            continue          # not a first-party module -- out of scope
        rel = mod.replace(".", "/")
        if f"{rel}.py" in added_paths or f"{rel}/__init__.py" in added_paths:
            continue          # this PR adds the module
        target = resolve_module(mod, root)
        if target is None:
            bad.append((line, f"module '{mod}' exists neither in the tree nor in this diff"))
            continue
        for n in names:
            if n in added_syms:
                continue      # this PR defines the symbol
            # `from pkg import sub` where THIS PR adds pkg/sub.py. The added-module check
            # above only covers the dotted module itself, so a PR that adds a submodule
            # and imports it by name was reported against its own new file -- aiter#5157
            # adds aiter/ops/triton/attention/kr_ua.py and imports `kr_ua` from the
            # package.
            if f"{rel}/{n}.py" in added_paths or f"{rel}/{n}/__init__.py" in added_paths:
                continue
            if not symbol_defined(target, n):
                bad.append((line, f"'{n}' is defined neither in {target.relative_to(root)} nor in this diff"))
    return bad


# ------------------------------------------------------------------ rule ledger
ADJUDICATION = re.compile(
    r"^\s*([A-Z]+\d+[a-z]?)\s+(FIRE|CLEAR|N/A)\s*(?:--|—|:)\s*(.+?)\s*$")
MIN_EVIDENCE = 12


def expected_rules(rules_text):
    """Rule ids `rules` mode derived for this diff."""
    ids = []
    for ln in rules_text.splitlines():
        m = re.match(r"\s*\[[\w-]+\s*\]\s*(.+)$", ln)
        if m:
            ids.extend(t for t in m.group(1).split() if re.fullmatch(r"[A-Z]+\d+[a-z]?", t))
    return sorted(set(ids))


# Alternation is longest-first and the tail is guarded: with `cu` before `cuh` and no
# boundary, `gemm_a8w8_blockscale_cktile_common.cuh` matched as `...common.cu`, a file the
# PR changes read as one it does not. `=` belongs in the class because tuned-config names
# carry it -- `gfx1201-GEMM-A8W8_BLOCKSCALE-N=1024-K=1024.json` matched as `1024.json`.
CITATION = re.compile(r"([\w./=-]+\.(?:cuh|hpp|yaml|yml|json|csv|cpp|hip|py|cu|cc|co|h|md|sh|rs|toml))"
                      r"(?![\w])(?::(\d+))?")


def changed_paths(diff_text):
    return set(re.findall(r"^diff --git a/\S+ b/(\S+)", diff_text, re.M))


def check_citations(verdicts_text, diff_text):
    """FIRE verdicts whose citations name no file this PR changes.

    A reason is free text, so the gate can only check the part of it that refers to
    something outside the model: the path. A FIRE on a file the diff never touched is
    either a stale citation carried over from another review or invented, and both are
    worth stopping.

    Only FIRE is checked. A CLEAR legitimately cites files this PR does not touch --
    "E5 CLEAR: aiter/__init__.py unchanged" is a correct reason precisely because that
    file is absent from the diff, and flagging it would teach the reviewer to stop
    citing anything, which is worse than not checking. Reasons naming no file are not
    flagged either. This narrows the gap; it does not close it."""
    if not diff_text:
        return []
    touched = changed_paths(diff_text)
    bad = []
    for ln in verdicts_text.splitlines():
        m = ADJUDICATION.match(ln)
        if not m:
            continue
        rule, verdict, reason = m.groups()
        if verdict != "FIRE":
            continue
        paths = [p for p, _ in CITATION.findall(reason)
                 if not WORK_ARTIFACT.search(p)]
        if not paths:
            continue
        # Same anchor rule as the card gate, and for the same reason. E4's own body tells
        # the reviewer to "confirm the current ci:* definitions in .github/workflows/*.yaml"
        # before quoting a label, and D11's tells them to find the assertion table in the
        # tree; doing either put a path here that the diff does not contain, and the gate
        # called the correct move a stale citation. One cited file from the diff is what
        # separates "this PR" from "some other PR".
        def _norm(p):
            return p[2:] if p.startswith("./") else p
        if not any(any(t == _norm(p) or t.endswith("/" + _norm(p))
                       for t in touched) for p in paths):
            bad.append((rule, verdict, paths[0]))
    return bad


def audit_ledger(rules_text, verdicts_text):
    """(missing, thin) -- rules never adjudicated, and rules adjudicated without
    evidence. Empty/empty means the rule pass actually happened.

    This exists because the skill's own history says prose does not survive contact
    with a busy reviewer: the revised D9 text caught 0 of 3 known overflow defects
    across a 14-PR run and the scanner it names was never once invoked. A checklist
    the model marks off to itself degrades under load, and the load is about to be
    large. This is the same move as running the D9 scan inside Step 1 -- make the
    step produce an artifact something else can check."""
    want = expected_rules(rules_text)
    seen = {}
    for ln in verdicts_text.splitlines():
        m = ADJUDICATION.match(ln)
        if m:
            seen[m.group(1)] = (m.group(2), m.group(3))
    missing = [r for r in want if r not in seen]
    thin = [(r, seen[r][0]) for r in want
            if r in seen and len(seen[r][1].strip()) < MIN_EVIDENCE]
    return missing, thin


def expand_rules(rules_text, rules_md):
    """Full text of exactly the derived rules, each under its category heading.

    The derivation cut which rules the reviewer is TOLD to check from 44 to a median
    of 12, but every rule's text still shipped in SKILL.md and loaded on every review:
    383 lines of rule bodies against a median need of 103. Telling a reader to ignore
    73% of what is in front of them is not the same as not putting it there."""
    want = set(expected_rules(rules_text))
    lines = rules_md.split("\n")
    starts = [(i, m.group(1)) for i, l in enumerate(lines)
              if (m := re.match(r"\*\*([A-Z]+\d+[a-z]?) — ", l))]
    heading, head_at = None, {}
    for i, l in enumerate(lines):
        if l.startswith("### "):
            heading = l
        head_at[i] = heading
    # Housekeeping rules are documented as table rows, not `**HKn — **` blocks, and STEP4
    # names Step 4 rather than a rule body. Treating either as a missing body reported 277
    # of 600 PRs as drifted when nothing had drifted.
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
    # Pseudo-rules (`### STEPn — ...`) are sections, not `**id — **` bodies, so the scan
    # below never saw them: STEP4 was derived on every Tier-1 diff and its text -- "the
    # reason must name what THIS PR changed" -- reached no reviewer. A section runs to the
    # next `---` or heading.
    for i, l in enumerate(lines):
        m = re.match(r"### (STEP\d+) — ", l)
        if not m or m.group(1) not in want:
            continue
        k = i + 1
        while k < len(lines) and not lines[k].startswith(("### ", "## ", "---")):
            k += 1
        out.extend(lines[i:k])
        emitted.append(m.group(1))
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


# --------------------------------------------------------------- answers ledger
ANSWER_KEY = re.compile(r"^\s*(Q[1-5]|BLIND)\s*[:\-]\s*(.+?)\s*$", re.I)
MIN_ANSWER = 40
SURFACE = re.compile(
    r"^(n/?a|none|no|yes|ok|nothing|same|unchanged|see above|tbd|clean|fine|-+)\.?$", re.I)


DIAGNOSTIC_KEY = re.compile(r"^\s*([1-6])\s*[:\-]\s*(.+?)\s*$")


def audit_diagnostic(text):
    """Step 6's six structural checks, as lines rather than as intentions.

    Check 1 is now a pointer at $WORK/symbols.txt rather than a request to grep every new
    symbol by hand -- the sweep already ran. The other five have no tool behind them, which
    is exactly why they need to leave a trace."""
    seen = {}
    for ln in text.splitlines():
        m = DIAGNOSTIC_KEY.match(ln)
        if m:
            seen[m.group(1)] = m.group(2).strip()
    want = [str(i) for i in range(1, 7)]
    missing = [q for q in want if q not in seen]
    thin = [q for q in want
            if q in seen and (len(seen[q]) < MIN_ANSWER or SURFACE.match(seen[q]))]
    return missing, thin


def audit_answers(text):
    """Step 2's five questions and Step 7.5's one, as an artifact.

    They were prose asking the model to fill in `_Answer:_` inline, which leaves nothing
    behind: a review that skipped them is textually identical to one that did them. This
    is the same failure D9 had before its scan moved into Step 1, and the same one the
    rule pass had before the ledger.

    A bare "no" to the blind-spot question is the answer that costs nothing to give and
    is worth nothing to receive, so short and formulaic answers are rejected. This checks
    that an answer was written, not that it is right -- being wrong is visible in the
    card, being absent is not."""
    seen = {}
    for ln in text.splitlines():
        m = ANSWER_KEY.match(ln)
        if m:
            seen[m.group(1).upper()] = m.group(2).strip()
    want = ["Q1", "Q2", "Q3", "Q4", "Q5", "BLIND"]
    missing = [q for q in want if q not in seen]
    thin = [q for q in want
            if q in seen and (len(seen[q]) < MIN_ANSWER or SURFACE.match(seen[q]))]
    return missing, thin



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



# ------------------------------------------------------------- test quality
ASSERT_PRIM = re.compile(r"\bassert\b|assert_close|allclose|checkAllclose|"
                         r"pytest\.raises|\.approx|np\.testing|torch\.testing")
TOL = re.compile(r"(?:atol|rtol)\s*=\s*(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
SHAPE = re.compile(r"\b(?:M|N|K|batch|num_tokens|seqlen|seq_len)\s*[=:]\s*(\d+)")


def test_quality(diff_text):
    """Facts about the tests a diff adds, for the reviewer to judge -- not a verdict.

    "This test asserts nothing" cannot be decided from a diff: assertions routinely live
    in a shared helper (`run_fp8(..., verify=True)`), so a rule that fires on a test body
    with no `assert` is wrong more often than right, and over the 600-PR corpus the strict
    version -- a whole new test file with no assertion primitive anywhere -- fires on 2,
    one of which is a benchmark. Neither is a rule worth having.

    What IS decidable is what the test contains, so this prints that: how many assertion
    primitives, which tolerances, which shapes. Step 3's performance checklist and Step 6's
    check 5 are the judgement; this is the evidence they need in front of them, the same way
    evidence.txt serves the removed-guard rules."""
    rows = []
    for blk in re.split(r"(?m)^diff --git ", diff_text)[1:]:
        head = blk.split("\n", 1)[0]
        m = re.match(r"a/(\S+) b/(\S+)", head)
        if not m:
            continue
        path = m.group(2)
        if not (path.endswith(".py") and
                (path.startswith(("op_tests/", "tests/")) or "test" in path.rsplit("/", 1)[-1])):
            continue
        added = "\n".join(l[1:] for l in blk.split("\n")
                           if l.startswith("+") and not l.startswith("+++"))
        if not added.strip():
            continue
        new_file = "\nnew file mode" in blk
        base = path.rsplit("/", 1)[-1]
        is_bench = (base.startswith(("bench", "profile")) or "benchmark" in path
                    or "op_benchmarks" in path)
        tests = re.findall(r"^def (test_\w+)", added, re.M)
        asserts = len(ASSERT_PRIM.findall(added))
        tols = sorted({t for t in TOL.findall(added)}, key=lambda x: -float(x))
        shapes = sorted({int(x) for x in SHAPE.findall(added)})
        if not (tests or asserts or tols or shapes):
            continue
        rows.append({"path": path, "new": new_file, "tests": tests, "bench": is_bench,
                     "asserts": asserts, "tols": tols, "shapes": shapes})
    return rows


def render_test_quality(rows):
    out = []
    for r in rows:
        tag = "new file" if r["new"] else "modified"
        # A benchmark with no assertions is a benchmark. Telling the reviewer the check
        # "may be in a helper" about a bench_*.py is misleading, and 68 of 682 rows over
        # the corpus are exactly that.
        if r["bench"]:
            tag += ", benchmark"
        out.append(f"{r['path']}  ({tag})")
        out.append(f"  test functions added : {len(r['tests'])}"
                   f"{'  ' + ', '.join(r['tests'][:4]) if r['tests'] else ''}")
        note = ""
        if r["asserts"] == 0:
            note = ("   <- expected for a benchmark" if r["bench"] else
                    "   <- none in the added lines; the check may be in a helper, or"
                    " there may be none")
        out.append(f"  assertion primitives : {r['asserts']}{note}")
        if r["tols"]:
            worst = float(r["tols"][0])
            note = "   <- loose for a kernel comparison" if worst >= 1e-1 else ""
            out.append(f"  tolerances           : {', '.join(r['tols'])}{note}")
        if r["shapes"]:
            note = ("   <- every shape is small; production configs run larger ones"
                    if max(r["shapes"]) <= 16 else "")
            out.append(f"  shapes               : "
                       f"{', '.join(str(x) for x in r['shapes'][:12])}{note}")
        out.append("")
    return "\n".join(out)



# ------------------------------------------------------------------- twins
def near_duplicates(diff_text, root, threshold=0.60):
    """New files that are largely a copy of a file already in the tree.

    Step 6 asks the reviewer to find "mirrored code -- fwd/bwd, v2/v3, prefill/decode,
    gfx942/gfx950 -- and compare it field by field", which is the AI kernel bug signature.
    Finding the twin was left to the reader. Over the 600-PR corpus 3% of PRs add a file
    at least 60% identical to an existing one: fused_gemm_a16w16_copy_x.py against
    _quant_x.py at 68%, test_opus_gmem_gfx1100.cu against _gfx1201.cu at 75%.

    This names the pair and the ratio. It does not judge: a deliberate arch-specific
    variant is the normal shape here, and the finding is an asymmetry BETWEEN the twins,
    which needs a human diff of the two."""
    added = {}
    for blk in re.split(r"(?m)^diff --git ", diff_text)[1:]:
        head = blk.split("\n", 1)[0]
        m = re.match(r"a/(\S+) b/(\S+)", head)
        if not m or "\nnew file mode" not in blk:
            continue
        path = m.group(2)
        if not path.endswith((".py", ".cu", ".cuh", ".h", ".hpp", ".cpp")):
            continue
        lines = {l[1:].strip() for l in blk.split("\n")
                 if l.startswith("+") and not l.startswith("+++") and len(l.strip()) > 21}
        if len(lines) >= 40:
            added[path] = lines
    if not added:
        return []
    out = []
    for path, lines in added.items():
        best, best_path = 0.0, None
        for cand in pathlib.Path(root).rglob("*"):
            if cand.suffix not in (".py", ".cu", ".cuh", ".h", ".hpp", ".cpp"):
                continue
            rel = str(cand.relative_to(root))
            if rel == path or ".git/" in rel or not cand.is_file():
                continue
            try:
                other = {l.strip() for l in cand.read_text(errors="replace").splitlines()
                         if len(l.strip()) > 21}
            except OSError:
                continue
            if len(other) < 40:
                continue
            ratio = len(lines & other) / len(lines)
            if ratio > best:
                best, best_path = ratio, rel
        if best >= threshold:
            out.append((path, best_path, best))
    return out


# ------------------------------------------------------------- symbol twins
PY_TOP_HEADER = re.compile(r"^(def|class)\s+(\w+)")


def _tree_symbol_index(root):
    """[(kind, name, relpath, lineno, lineset)] for every top-level def/class under root.

    Whole tree, not scoped to a directory or package. Measured cost (see
    symbol_duplicates' docstring): 0.16s / ~14k symbols over ATOM's 1504 .py files
    (613k lines) -- cheap enough that a name-similarity prefilter (the kind
    sibling_variants uses within one file) would be optimizing a cost that is not
    there, and it would throw away exactly the hit this check exists to find: two
    symbols with UNRELATED names that are nonetheless near-identical bodies. A
    renamed-and-reused helper ("new util func", "unify the args") does not keep the
    old name, so a prefilter keyed on the name would filter out the complaint this
    was built for and keep only the case sibling_variants already covers in-file.
    """
    out = []
    for p in pathlib.Path(root).rglob("*.py"):
        rel = str(p.relative_to(root))
        if ".git/" in rel or not p.is_file():
            continue
        try:
            lines = p.read_text(errors="replace").splitlines()
        except OSError:
            continue
        starts = [(i, m.group(1), m.group(2)) for i, l in enumerate(lines)
                  for m in [PY_TOP_HEADER.match(l)] if m]
        for k, (i, kind, name) in enumerate(starts):
            end = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
            body = {l.strip() for l in lines[i + 1:end] if len(l.strip()) > 21}
            if len(body) >= 15:
                out.append((kind, name, rel, i + 1, body))
    return out


def _added_top_symbols(blk):
    """[(kind, name, lineset)] for top-level def/class a (non-new-file) diff block adds.

    A `+` header counts as a genuinely new symbol only when its name does not also
    appear on a `-` header line in the same block -- that second shape is a modified
    signature of a symbol that already existed before this PR, which is not the
    "we already have it" complaint this check is evidence for.

    A real new def/class arrives in a unified diff as a run of pure `+` lines; the
    first context or `-` line reached after a new header ends that symbol's body,
    same as `_py_functions` ends a span at the next top-level header -- except here
    the span is read off the diff's added lines directly, not off a file on disk,
    because the point is to catch the symbol at the moment it is proposed, before any
    tree has it.
    """
    minus_headers = set()
    for ln in blk.split("\n"):
        if ln.startswith("-") and not ln.startswith("---"):
            m = PY_TOP_HEADER.match(ln[1:])
            if m:
                minus_headers.add(m.group(2))
    out = []
    cur = None  # [kind, name, [substantial body lines]]
    for ln in blk.split("\n"):
        if ln.startswith("+++") or ln.startswith("---"):
            continue
        if ln.startswith("+"):
            body_line = ln[1:]
            m = PY_TOP_HEADER.match(body_line)
            if m:
                if cur is not None:
                    out.append(cur)
                kind, name = m.group(1), m.group(2)
                cur = [kind, name, []] if name not in minus_headers else None
                continue
            if cur is not None and len(body_line.strip()) > 21:
                cur[2].append(body_line.strip())
            continue
        # a context line or a removed line: a purely-new def/class never has one of
        # these inside its own span, so this closes whatever symbol was open
        if cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return [(k, n, set(ls)) for k, n, ls in out if len(set(ls)) >= 15]


def symbol_duplicates(diff_text, root, threshold=0.60, min_lines=15):
    """Extends near_duplicates from the file grain to the symbol grain.

    Same evidence, same posture: a pair and a ratio, not a verdict -- see
    near_duplicates' docstring, which this one does not repeat. The reason to add
    this rather than widen that one: near_duplicates only fires on a duplicate that
    arrives as a WHOLE new file (`new file mode` in the diff), and reading 350 of the
    lead reviewer's comments for this task, most of "we already have it" /
    "duplicated with the one in aiter" / "use new util func" is a function or class
    added into a file that already exists -- a shape near_duplicates cannot see at
    all, because it never looks inside a diff hunk for a modified file.

    This deliberately does NOT widen near_duplicates' own new-file path: whole new
    files are left to that function so the two never double-report the same evidence
    under two headings (see the `"\\nnew file mode" in blk` guard in the caller).

    min_lines=15, not near_duplicates' 40: a whole FILE keeps its imports, its
    comments, its blank lines around the logic, so 40 substantial lines is already a
    small file. A function body is almost nothing but logic -- no import block,
    usually no docstring once you exclude lines under the 21-char floor both checks
    already use -- so 40 substantial lines is a large function; demanding it would
    miss the ordinary 15-30-line helper that is the shape of real hits below (e.g.
    PR#2553's duplicated test body). 15 is the floor below which two symbols collide
    on shape alone (`if cond: return x` / `else: return y` reads the same in any
    domain) rather than on content.

    threshold=0.60, same as near_duplicates, not raised: measured over 197 merged
    ATOM PRs (#2388-#2830, the most recent 197 with a non-empty diff) at this exact
    threshold, 2 PRs fired (1.0%) -- PR#2560 (10 pairs between `paged_state_image.py`
    /`_scheduler.py` and the pre-existing `paged_state_checkpoint.py`/`_scheduler.py`
    they mirror -- an "image vs checkpoint" twin pair modified in-place, which
    near_duplicates cannot see because neither file is new) and PR#2553 (a test whose
    body is 95% identical to an existing one, down to the mocked runner setup, with
    one of the three asserted values changed). Both spot-checked as the real
    "mirrored code, compare field by field" case Step 6 asks for, not two unrelated
    functions that merely share boilerplate -- so 0.60 was kept rather than raised;
    the ~15% ceiling and the false-alarm check in this function's caller-facing specs
    were not a binding constraint at this operating point. See the commit message for
    the full before/after table, since (like min_lines above) this count will drift
    as ATOM's tree grows and a docstring is not where to chase it.
    """
    index = _tree_symbol_index(root)
    by_kind = {"def": [], "class": []}
    for kind, name, path, lineno, body in index:
        by_kind[kind].append((name, path, lineno, body))
    out = []
    for path, blk in _diff_blocks(diff_text):
        if not path.endswith(".py") or "\nnew file mode" in blk:
            continue
        for kind, name, lines in _added_top_symbols(blk):
            best, best_path, best_line, best_name = 0.0, None, None, None
            for cand_name, cand_path, cand_lineno, cand_body in by_kind[kind]:
                if cand_path == path:
                    continue  # same file: a rename-in-place, not "already in the tree"
                ratio = len(lines & cand_body) / len(lines)
                if ratio > best:
                    best, best_path, best_line, best_name = ratio, cand_path, cand_lineno, cand_name
            if best >= threshold:
                out.append((path, kind, name, best_path, best_line, best_name, best))
    return out


def render_symbol_duplicates(rows):
    if not rows:
        return "no newly added function or class closely mirrors one already in the tree"
    lines = []
    for path, kind, name, old_path, old_line, old_name, ratio in rows:
        lines.append(f"SYMBOL-TWIN: {kind} {name} ({path})")
        lines.append(f"  {ratio:.0%} of its substantive lines already appear in "
                      f"{kind} {old_name} at {old_path}:{old_line}")
        lines.append("  diff the two: a reused helper that was copied instead of "
                      "imported, or an argument list that drifted from the original")
    return "\n".join(lines)


# --------------------------------------------------------------- ci coverage
def citest_applicability(root):
    """Whether this tree matches the CI shape uncovered_test_paths was written to read.

    aiter derives coverage from `.github/scripts/split_tests.sh`'s TEST_DIR declarations plus
    the op_tests/ shard layout those name. ATOM has neither: no split_tests.sh, no op_tests/
    tree. It runs `.github/scripts/run_unit_tests.sh` over `tests/` instead -- a shape this
    function has never been taught to read. Without this guard, uncovered_test_paths sees no
    covered_top and no covered_trees for every ATOM diff and reports every test_*.py the diff
    adds as UNRUN-TEST, naming op_tests paths that do not exist here and handing the reviewing
    model a false claim as evidence. Saying NOT APPLICABLE instead of guessing at ATOM's rule
    is this function's whole job; P1 owns deriving ATOM's actual CI coverage rule from ATOM's
    own CI and review history."""
    root = pathlib.Path(root)
    if (root / ".github" / "scripts" / "split_tests.sh").is_file():
        return True, None
    return False, (
        "NOT APPLICABLE: CI coverage is unverified for ATOM -- this check derives coverage "
        "from aiter's .github/scripts/split_tests.sh and the op_tests/ shard layout it "
        "names, and neither exists in this tree. ATOM instead runs "
        ".github/scripts/run_unit_tests.sh over tests/, a shape this forensic has not been "
        "taught to read; reporting a result anyway would be a guess dressed as fact. P1 "
        "owns deriving ATOM's actual coverage rule from ATOM's own CI."
    )


def uncovered_test_paths(diff_text, root):
    """Test files the diff adds that no CI job will run, and why.

    aiter runs op_tests/*.py at maxdepth 1 plus all of op_tests/triton_tests/. Everything
    else is either label-gated or scanned by nothing: op_tests/multigpu_tests/ needs the
    `multigpu` label and is skipped by default, and op_tests/flydsl_tests/ appears in no
    workflow at all. A test that lands there is not a weak test -- it is not a test, it is
    a script that happens to be committed.

    aiter#4821 ships two files under op_tests/flydsl_tests/. They would not run even if
    every function in them were a `def test_`."""
    root = pathlib.Path(root)
    covered_top, covered_trees, label_gated = set(), [], []
    sh = root / ".github" / "scripts" / "split_tests.sh"
    if sh.is_file():
        t = sh.read_text(errors="replace")
        if re.search(r'TEST_DIR="op_tests"', t) and "-maxdepth 1" in t:
            covered_top.add("op_tests")
        for m in re.finditer(r'TEST_DIR="(op_tests/[\w/]+)"', t):
            covered_trees.append(m.group(1))
    # A path MENTIONED in a workflow is not a path that gets RUN. pr-title-tags.yaml
    # names op_tests/flydsl_tests/ to decide a label, and counting that as coverage made
    # this report aiter#4821 as covered -- the exact case it exists to catch. Only lines
    # that execute something count.
    RUNS = re.compile(r"pytest|python3?\s|run_tests\.sh|split_tests\.sh|\.sh\b")
    wf = root / ".github" / "workflows"
    if wf.is_dir():
        for f in wf.glob("*.y*ml"):
            for line in f.read_text(errors="replace").splitlines():
                if not RUNS.search(line):
                    continue
                for m in re.finditer(r"(op_tests/[\w/]+)", line):
                    d = m.group(1).rstrip("/")
                    if not (root / d).is_dir():
                        d = d.rsplit("/", 1)[0]
                    if (root / d).is_dir() and d not in covered_trees:
                        covered_trees.append(d)
    # Label-gated directories: named in a workflow that also gates on a label.
    for f in (wf.glob("*.y*ml") if wf.is_dir() else []):
        txt = f.read_text(errors="replace")
        if "labels.*.name" not in txt:
            continue
        for m in re.finditer(r"run_(\w+)_tests", txt):
            d = root / "op_tests" / f"{m.group(1)}_tests"
            if d.is_dir():
                rel = str(d.relative_to(root))
                label_gated.append(rel)
                if rel in covered_trees:
                    covered_trees.remove(rel)
    out = []
    for blk in re.split(r"(?m)^diff --git ", diff_text)[1:]:
        head = blk.split("\n", 1)[0]
        m = re.match(r"a/(\S+) b/(\S+)", head)
        if not m or "\nnew file mode" not in blk:
            continue
        path = m.group(2)
        base = path.rsplit("/", 1)[-1]
        if not (base.startswith("test_") and base.endswith(".py")):
            continue
        parent = path.rsplit("/", 1)[0]
        if parent in covered_top:
            continue
        if any(path.startswith(d.rstrip("/") + "/") for d in covered_trees):
            continue
        if any(path.startswith(d.rstrip("/") + "/") for d in label_gated):
            out.append((path, "runs only when the `multigpu` label is set; skipped by "
                              "default, so a merge without the label never runs it"))
            continue
        out.append((path, "no CI job scans this directory -- op_tests is shard-scanned at "
                          "maxdepth 1 and op_tests/triton_tests recursively, nothing else"))
    return out



# --------------------------------------------------------------- perf claims
PERF_NUM = re.compile(r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)\s*"
                      r"(x\b|%|\bus\b|\b[mu]s\b|TFLOPS?\b|GB/s|tok/s)", re.I)
# Wall clock in whole seconds or minutes, but only as a TRANSITION between two of them:
# `from 100.0 s to 62-67 s`, `4.2s -> 1.8s`. aiter#5221's headline claim is exactly that
# shape, and perf_claims told the reviewer "no numeric performance claim in the PR
# description" -- an actively wrong sentence, not a silent miss.
#
# Deliberately not a bare `s` unit. Over 279 PR descriptions a bare second matches four
# lines and two of them are not claims at all: a `600s wait` timeout constant and a
# `4 passed in 541.10s` pytest summary. The transition shape matches one line in the same
# 279 -- aiter#5221's -- and neither trap.
_DUR = r"\d+(?:\.\d+)?(?:\s*-\s*\d+(?:\.\d+)?)?\s*(?:s|sec|secs|seconds?|min|minutes?)\b"
DURATION_DELTA = re.compile(
    rf"(?:from\s+)?\*{{0,2}}{_DUR}\*{{0,2}}\s*(?:to|→|->|—>)\s*\*{{0,2}}{_DUR}", re.I)
HW_MODEL = re.compile(r"\b(MI\d+\w*|gfx\d+|CDNA\d*|RDNA\d*|fp\d+|bf\d+|int\d+|e\dm\d)",
                      re.I)
# aiter PR descriptions are partly Chinese; an English-only word list marks a table that
# does name its baseline as one that does not. The CJK alternatives are spelled as escapes
# so this file stays ASCII -- they read, in order: comparison, baseline, before, after,
# originally, improvement, gain, speed-up, pre-optimisation, post-optimisation, speed-up.
BASELINE = re.compile(r"\bvs\.?\b|versus|baseline|\bbefore\b|\bafter\b|\bmain\b|torch|"
                      r"\bck\b|hipblas|current|previous|reference|speedup|faster|slower|"
                      r"improv|regress|\u2192|->|"
                      r"\u5bf9\u6bd4|\u57fa\u7ebf|\u4e4b\u524d|\u4e4b\u540e|\u539f\u6765|"
                      r"\u6539\u8fdb|\u63d0\u5347|\u52a0\u901f|\u4f18\u5316\u524d|"
                      r"\u4f18\u5316\u540e|\u63d0\u901f", re.I)


SHARE = re.compile(r"%\s*(of|prefill|decode|busy|utili|occupan|GPU time|end of|elements)"
                   r"|of\s+(GPU|total|kernel)\s+time", re.I)


def perf_claims(body):
    """Numeric performance claims in the PR description, and whether each names what it
    is measured against.

    Scoped to the description on purpose. Kernel comments are full of `4x DS_READ`,
    `<4 x i32>`, `num_tokens x 384 x 7168` and `5% of elements`, so extracting claims from
    code produced more noise than signal over the 600-PR corpus -- 61% of what it called
    unbaselined claims were shapes, vector widths and error bounds. A perf claim lives in
    the description; that is where a benchmark number with its units and comparison baseline
    should be stated, and that is where this looks."""
    lines = (body or "").splitlines()
    # A markdown table states its baseline in the header: `| batch | before | after |
    # speedup |`. Judging each row alone called every row of aiter#4443's table
    # unbaselined when the column names are the baseline.
    table_header = None
    rows = []
    # `8x MI355X` is a GPU count, not a speedup. Substituting the model name away first
    # left a bare `8x` looking like one.
    COUNT = re.compile(r"\b\d+\s*[x×]\s*(?=MI\d|gfx|GPU|node|card|rank|device|CU\b|"
                       r"warp|wave|stage|shard)", re.I)
    for line in lines:
        line = COUNT.sub(" ", line)
        is_row = line.strip().startswith("|") and line.count("|") >= 3
        if is_row and BASELINE.search(line) and not PERF_NUM.search(HW_MODEL.sub(" ", line)):
            table_header = line
            continue
        if not is_row:
            table_header = None
        stripped = HW_MODEL.sub(" ", line)
        dur = DURATION_DELTA.search(stripped)
        if not PERF_NUM.search(stripped) and not dur:
            continue
        # A share is not a speedup: "33.07% of GPU time", "81.8% prefill" describe where
        # the time goes, and asking what they are measured against is nonsense.
        if SHARE.search(line) and not re.search(r"\d\s*x\b", stripped):
            continue
        nums = [f"{a}{b}" for a, b in PERF_NUM.findall(stripped)]
        if dur and not nums:
            nums = [dur.group(0).replace("*", "").strip()]
        # A signed percentage is a delta, and a delta's other side is "without this
        # change" -- that is a stated baseline in ordinary English. `+8.64% end-to-end`
        # needs no interrogation; a bare `198 TFLOPS` does.
        signed = bool(re.search(r"[+\-−]\s*\**\d+(?:\.\d+)?\s*%", line))
        # `from A to B` names both sides of the comparison in the sentence itself.
        based = (bool(BASELINE.search(line)) or signed or bool(dur)
                 or (is_row and table_header is not None))
        rows.append((line.strip()[:100], nums, based))
    return rows


def render_perf_claims(rows):
    if not rows:
        return "no numeric performance claim in the PR description\n"
    out = []
    bare = [r for r in rows if not r[2]]
    for line, nums, based in rows:
        mark = "ok" if based else "->"
        out.append(f"{mark} {line}")
        if not based:
            out.append(f"     {', '.join(nums)} with nothing said about what it is measured"
                       f" against")
    if bare:
        out.append("")
        out.append(f"{len(bare)} of {len(rows)} claim lines name no baseline. A real perf "
                   f"claim needs the number with its units AND its comparison, reproducibly. "
                   f"Ask what the other side of the comparison was -- main, torch, CK, the "
                   f"previous kernel -- and on which shapes.")
    return "\n".join(out) + "\n"



def pinned_struct_churn(diff_text, root):
    """Structs the diff changes that the TREE pins with an offsetof/sizeof assertion.

    D11 originally fired on any struct field churn in C-like source, which over batch five
    reported aiter#5223 -- six headers, no assertion anywhere near them. A layout change is
    only a defect when something asserts the layout, and that fact lives in the tree, not
    in the diff. This finds the struct names whose fields moved, then looks for an
    assertion naming them."""
    root = pathlib.Path(root)
    changed = set()
    for blk in re.split(r"(?m)^diff --git ", diff_text)[1:]:
        head = blk.split("\n", 1)[0]
        m = re.match(r"a/(\S+) b/(\S+)", head)
        if not m or m.group(2).rsplit(".", 1)[-1] not in C_LIKE:
            continue
        scope = None
        for ln in blk.split("\n"):
            hh = re.match(r"@@ [^@]*@@\s*(.*)$", ln)
            if hh:
                sm = re.search(r"\b(?:struct|class)\s+(\w+)", hh.group(1))
                scope = sm.group(1) if sm else None
                continue
            sm = re.search(r"\b(?:struct|class)\s+(\w+)[^;]*\{", ln[1:] if ln[:1] in "+- " else ln)
            if sm:
                scope = sm.group(1)
            if not (scope and ln[:1] in "+-") or ln.startswith(("+++", "---")):
                continue
            body = ln[1:]
            if NOT_A_FIELD.match(body) or "(" in body or body.strip().startswith("//"):
                continue
            if re.match(r"\s*(const\s+)?[\w:<>,\*&]+(\s+[\w:<>\*&]+)+"
                        r"(\s*\[[^\]]*\])?\s*;\s*$", body):
                changed.add(scope)
    if not changed:
        return []
    if re.search(r"(?m)^[+-].*(offsetof\(|static_assert\(\s*sizeof)", diff_text):
        return []                    # the PR updates the assertions: correct shape
    out = []
    for name in sorted(changed):
        pat = re.compile(rf"(offsetof\(\s*{re.escape(name)}\b|"
                         rf"static_assert\(\s*sizeof\(\s*{re.escape(name)}\s*\))")
        for cand in root.rglob("*"):
            if cand.suffix not in (".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc"):
                continue
            try:
                text = cand.read_text(errors="replace")
            except OSError:
                continue
            hits = pat.findall(text)
            if hits:
                out.append((name, str(cand.relative_to(root)), len(hits)))
                break
    return out



# ------------------------------------------------------------ core-file ledger
# Step 4's backbone table, as data. Tier 1 is ATOM's three files whose failure mode is
# not an import chain (ATOM has nothing like `import aiter` breaking) but "this runs on
# every forward pass" or "this is the base class for more than one model family": the
# model runner, the config, and the deepseek_v2 base model. Tier 2 is the dispatch shared
# by more than one production model family. Tier 3 (a single op wrapper, one kernel) is
# deliberately not required here -- a Tier-1 rule written to cover every op wrapper fires
# on most PRs and the assessment it mandates then stops being performed at all, which is
# the hole this gate exists to close, not to reopen.
#
# TIER1/TIER2 are defined once, near the top of this file next to TIER and _tier_hit --
# not redefined here, so this gate and derive()'s family axis cannot drift apart again
# the way TIER1 (a literal tuple) and `TIER[:3]` (a slice assumed to be the same three
# files) already had.

# $WORK artifacts are evidence, not citations of tree files. P6 is by construction about
# the absence of a measurement, so validation_requirement.json IS where its evidence
# lives; naming it tripped UNTOUCHED-CITATION on four PRs in one wave and the reviews had
# to reword the line to cite source files instead, which made the ledger less accurate
# about where the evidence actually was. SKILL.md tells the reader to ground verdicts in
# these files; the gate must not then punish saying so.
WORK_ARTIFACT = re.compile(r"(?:\$WORK/|\b)(?:rules_expanded|evidence|symbols|twins|"
                           r"test_quality|ci_coverage|perf_claims|struct_abi|comment_only|"
                           r"guards|siblings|kernel_tests|applies|pr_meta|rules|"
                           r"validation_requirement|auto_validation_outcome)\.(?:txt|json)\b")

CORE_LINE = re.compile(
    # `=` belongs here: gfx950-GEMM-A16W16-N=384-K=7168.json could not be written into
    # core_files.txt at all, and the review deleted the line to get past the gate.
    r"^\s*([\w./+=-]+)\s+TIER([123])\s+(COVERED|GAP|N/A)\s*(?:--|—|:)\s*(.+?)\s*$")
MIN_CORE_REASON = 30
# `\b` before a path fragment is useless (`/` is a non-word char), so anchors are matched
# as substrings after normalising `./` -- the reason is prose, not a parseable field.
# The fourth shape is the one aiter is full of: an arch or dtype name, all lower case,
# no underscore -- gfx1250, gfx942, fp8, a8w8, mxfp4, bf16. A one-line dict edit adding
# `18: "gfx1250",` names its subject with a token the first three shapes all reject, so
# the reason that named exactly the right thing was the reason that failed to anchor.
ANCHOR_IDENT = re.compile(r"\b[a-z]+_[a-z_0-9]{2,}\b|\b[A-Z][A-Z0-9_]{3,}\b|"
                          r"\b[a-z][a-zA-Z0-9]*[A-Z][a-zA-Z0-9]*\b|"
                          r"\b(?=[a-z0-9]{3,}\b)[a-z]+\d[a-z0-9]*\b")


# A header included by this many translation units is backbone whatever language it is in.
# Step 4's tiers were all Python -- "can `import aiter` still succeed" -- so a review of a
# pure C++ PR reached the gate with nothing to declare and passed on one `NONE` line. The
# threshold is measured, not chosen: over 600 open PRs, >=10 puts 56 diffs into tier 2
# (9.3%), against 137 (22.8%) for the Python table; >=20 drops to 47 and excludes
# aiter_opus_plus.h at fan-in 18, and nothing sits between 20 and 50, so the choice is
# this band or only the three giants.
HEADER_FANIN_TIER2 = 10
# The one exemption, and it is a name because there is exactly one of its kind: a pybind11
# op registry that every new operator appends to mechanically. Fan-in 104, changed in 36 of
# the 600, and a tier-2 rule that fires on all of them teaches the reader to ignore it.
GENERATED_REGISTRIES = ("rocm_ops.hpp",)
_FANIN_CACHE = {}


def header_fanin(root):
    """{header basename: how many files include it} for one tree, computed once."""
    root = pathlib.Path(root)
    key = str(root)
    if key not in _FANIN_CACHE:
        counts = collections.Counter()
        for f in root.rglob("*"):
            if f.suffix not in (".cu", ".cuh", ".cpp", ".hpp", ".h") or ".git/" in str(f):
                continue
            try:
                txt = f.read_text(errors="replace")
            except OSError:
                continue
            for m in re.finditer(r'#\s*include\s*[<"]([^">]+)[">]', txt):
                counts[m.group(1).rsplit("/", 1)[-1]] += 1
        _FANIN_CACHE[key] = counts
    return _FANIN_CACHE[key]


def core_files_in(diff_text, root=None):
    """(path, tier) for every backbone file this diff touches, from the table only.

    Q2/Q3 of Step 4 ("is this the dispatch for an op used by >1 model family") need
    judgement about a new file and cannot be decided from a diff, so the reviewer may
    add lines for files the table does not know. What a machine can decide is the
    table, and the table is what it demands a line for."""
    touched = changed_paths(diff_text)
    fanin = header_fanin(root) if root else {}
    out = []
    for p in sorted(touched):
        base = p.rsplit("/", 1)[-1]
        if _tier_hit(p, TIER1):
            out.append((p, "1"))
        elif _tier_hit(p, TIER2):
            out.append((p, "2"))
        elif (base.endswith((".h", ".hpp", ".cuh"))
              and base not in GENERATED_REGISTRIES
              and fanin.get(base, 0) >= HEADER_FANIN_TIER2):
            out.append((p, "2"))
    return out


def changed_tokens(diff_text):
    """Identifier-shaped tokens on the added/deleted lines of this diff."""
    body = "\n".join(l[1:] for l in diff_text.splitlines()
                     if (l.startswith(("+", "-")) and not l.startswith(("+++", "---"))))
    return set(ANCHOR_IDENT.findall(body))


def audit_core_files(text, diff_text, root=None):
    """Step 4 as an artifact: one adjudication per backbone file the diff touches.

    Step 4 was the last step that produced nothing. It could be skipped in silence and
    the review would read identically -- the same hole Step 2 had before answers.txt and
    the rule pass had before the ledger, and the reason both of those exist.

    What is checkable about a risk assessment is not whether the risk was judged right.
    It is that every backbone file in the diff was judged at all, that the judgement
    carries a reason, and that the reason is about THIS PR: a reason naming only the file
    itself, or only code this PR never touched, is a sentence that would be equally true
    of every other PR against that file, which is what "it is a core file, blast radius
    is large" costs nothing to write."""
    want = core_files_in(diff_text, root)
    tier_of = dict(want)
    touched = changed_paths(diff_text)
    tokens = changed_tokens(diff_text)

    declared_none = any(re.match(r"^\s*NONE\b", ln) for ln in text.splitlines())
    seen, problems = {}, []
    for ln in text.splitlines():
        if not ln.strip() or ln.lstrip().startswith("#") or re.match(r"^\s*NONE\b", ln):
            continue
        m = CORE_LINE.match(ln)
        if not m:
            problems.append(("MALFORMED", ln.strip()[:70],
                             "expected `<path> TIER<1|2|3> COVERED|GAP|N/A -- <reason>`"))
            continue
        path, tier, verdict, reason = m.groups()
        base = path.lstrip("./")
        if not any(t == base or t.endswith("/" + base) for t in touched):
            problems.append(("UNTOUCHED-FILE", base,
                             "assessed but absent from this diff -- a risk assessment of "
                             "a file the PR does not change is a stale or invented line"))
            continue
        seen[base] = (tier, verdict, reason)
        if base in tier_of and tier != tier_of[base]:
            problems.append(("TIER-MISMATCH", base,
                             f"recorded TIER{tier}; the backbone table puts it at "
                             f"TIER{tier_of[base]} -- downgrading a tier is not a way "
                             f"past the checks that tier requires"))
        if len(reason) < MIN_CORE_REASON or SURFACE.match(reason):
            problems.append(("NO-EVIDENCE", base,
                             f"marked {verdict} with no reason -- what breaks, and what "
                             f"in this PR makes you say it does not"))
            continue
        # The anchor: something in the reason has to come from this PR's own change.
        # The file's own path does not count -- restating the subject is what a reason
        # that would fit any PR against this file looks like.
        anchored = any(t != base and (t in reason or t.rsplit("/", 1)[-1] in reason)
                       for t in touched)
        if not anchored:
            anchored = any(tok in tokens for tok in ANCHOR_IDENT.findall(reason))
        if not anchored:
            problems.append(("UNANCHORED", base,
                             "the reason names no file or symbol this PR changes -- it "
                             "would read the same against any PR touching this file"))
    for path, tier in want:
        if path not in seen:
            problems.append(("UNASSESSED", path,
                             f"TIER{tier} backbone file in this diff with no assessment "
                             f"line -- Step 4 was not performed for it"))
    if declared_none and want:
        problems.append(("UNDECLARED-CORE", ", ".join(p for p, _ in want)[:70],
                         "declared NONE while the diff touches backbone files"))
    if not text.strip():
        problems.append(("EMPTY", "core_files.txt",
                         "no assessment and no NONE declaration -- an empty artifact is "
                         "a Step 4 that did not happen, not a Step 4 that found nothing"))
    elif not want and not seen and not declared_none:
        problems.append(("EMPTY", "core_files.txt",
                         "no backbone file in this diff, and no `NONE -- <reason>` line "
                         "saying so"))
    return want, seen, problems


# ----------------------------------------------------------------- card gate
FINDING = re.compile(r"^\s*(\U0001F534|\u26A0\uFE0F?|\U0001F4DD)\s*(.+)$")
# A path-less FIRE is claimed by a symbol its own reason put in backticks, and by nothing
# else. Five rounds of review found a hole each time in the shape-based version -- one
# shared word, then lower-casing, then GEMM/BF16, then FP32/MI355X/num_tokens -- because
# no shape separates a name from this codebase's ordinary vocabulary, and the word list
# that tried to was never going to be complete. A backtick is the author saying "this is
# a name"; guessing gets no credit.
CLAIM_SYMBOL = re.compile(r"`([^`\n]{2,60})`")


def _claim_symbols(reason):
    """-> the backticked symbols a reason offers as its handle.

    A span has to carry a word character. Punctuation on its own -- `==`, `--`, `()`,
    `::` -- names nothing: `_mentions_symbol` puts no boundary around an end that is
    already punctuation (it cannot, or `.cuda()` would be rejected after `x`), so a
    reason backticking `==` was claimed by any finding with `==` anywhere in it, and the
    UNREPORTED-FIRE that exists to force that rule onto the card never fired. Symbols
    that mix the two -- `.cuda()`, `->data`, `::empty` -- keep their claim.

    A reason that backticks only punctuation has no claim route, which is where a reason
    that backticks nothing already was.
    """
    return {m.strip() for m in CLAIM_SYMBOL.findall(reason)
            if m.strip() and re.search(r"\w", m)}


def _mentions_symbol(text, symbol):
    """Does text name symbol without embedding a word-character end in a word?

    Punctuation is part of many useful symbols (`.cuda()`, `->data`, `::empty`). A
    boundary on an end that is already punctuation would reject `x.cuda()` because the
    character before `.cuda()` is `x`. Only word-character ends need word boundaries.
    """
    left = r"(?<!\w)" if re.match(r"\w", symbol[0]) else ""
    right = r"(?!\w)" if re.match(r"\w", symbol[-1]) else ""
    return re.search(left + re.escape(symbol) + right, text) is not None


def _same_file(a, b):
    """Do these two citations name the same file?

    A verdict reason writes the path it found (`atom/models/x.py:1`); SKILL.md's own good
    examples write the basename (`x.py:1`). Matching the verdict's exact string meant the
    form the skill teaches could not claim the FIRE it was reporting, and the card was
    left with a fatal UNREPORTED-FIRE. Compared on segment boundaries, so `other/x.py`
    still does not answer for `atom/models/x.py`.
    """
    a, b = a.lstrip("./"), b.lstrip("./")
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


LEAD_NOISE = re.compile(r"^[\s*`_]+")
LEAD_GROUP = re.compile(r"^[\[(]([^\])]{0,60})[\])]")
# The id itself, with the sub-type, the `A5/B1` list and the `(silent bypass)` aside it
# can carry. Written once: the two readers below differ only in what they accept AFTER
# it, and a second copy is a second thing to keep in step.
_ID_HEAD = (r"^([A-Z]+\d+[a-z]?)(?:-[\w-]+)?(?:\s*[/,]\s*[A-Z]+\d+[a-z]?)*"
            r"(?:\s*\([^)]{0,40}\))?[\s*`_]*")
BARE_ID = re.compile(_ID_HEAD + r"(?::|—|–|--|-(?!\w)|\s+(?=[a-z])|(?!\w))")
# After a citation, only the colon form. `_publish.first_clause` drops the citation, so
# both `foo.py:563-569 A5: guard missing` and `README.md:1084, B1-B2 stage before B3-B4`
# reach the reader with an id-shaped word in front -- it draws no distinction between
# them and is not the thing that does. The distinction is what the reader sees: `A5:` is
# a bare label, while `B1-B2 stage before B3-B4` is a sentence that happens to start with
# one of this codebase's own words (the KV-offload chunk groups in
# atom/kv_transfer/offload/README.md, the MTP4 rows in
# atom/models/glm52/mono/kernels/op.py, deepseek_v4's capture topology in
# atom/models/deepseek_v4/mono/session.py). Reading the sentence with BARE_ID refuses a
# lawful finding, and a refusal here is fatal -- the only way out is an untrue
# `-- not reported:`, which is the trap the UNREPORTED-FIRE hint below exists to close.
# This is a trade, not a clean line. first_clause drops the citation either way, so
# `planner.rs:108 A5 charges only on req.stream` still publishes as `A5 charges only
# …` and this gate passes it. Refusing that form would take the lawful sentences with
# it whenever `_diff_vocabulary` does not happen to hold the word. A refusal is fatal
# and an id-led index line is cosmetic, so the cosmetic gap is the one left open.
CITED_ID = re.compile(_ID_HEAD + r":")


def _diff_vocabulary(diff_text):
    """-> the id-shaped words the code under review uses as its own.

    Many of the 54 ids also appear under atom/ as ordinary words: B1..B7 are the
    KV-offload chunk groups (atom/kv_transfer/offload/README.md), C1..C3 the MTP4 rows
    and deepseek_v4's cuda-graph capture topology
    (atom/models/glm52/mono/kernels/op.py, atom/models/deepseek_v4/mono/session.py),
    T1 and D11 label obligations in atom/mesh/tests/*.rs, and there are more.
    (C4 belongs to that topology too and is not an id at all, which is the other half
    of the same problem.)

    Deliberately no number here. Four were written into this comment during review --
    eleven, ten, nineteen, twenty-two -- and every one of them was wrong, because the
    answer moves with the tree and with which file extensions the counter happened to
    grep. A constant in a comment is the thing that rots; the examples are not.

    No shape separates `C1` the rule
    from `C1` the row -- that is the lesson of the word lists this gate went through --
    so ask the diff instead, which is the one thing that is not a guess. `_mentions_symbol`
    answers the neighbouring question the same way: by what the text actually says, never
    by what a word looks like.

    Weighing the two errors: refusing a lawful finding is FATAL (the way out is an untrue
    `-- not reported:`), while shipping an id-led line is cosmetic. So a word the PR uses
    itself stops being read as an id.

    `.claude/` is excluded on purpose. rules.md names every id, so a PR that touches the
    skill -- this one does -- would otherwise put all 54 in the vocabulary and switch the
    whole gate off, silently, in exactly the reviews most likely to exercise it.
    """
    vocab, path = set(), None
    for ln in diff_text.splitlines():
        m = re.match(r"^diff --git a/\S+ b/(\S+)", ln)
        if m:
            path = m.group(1)
            continue
        if path is None or path.startswith(".claude/") or ln[:3] in ("+++", "---"):
            continue
        if ln[:1] in ("+", "-", " "):
            vocab.update(re.findall(r"\b[A-Z]+\d+[a-z]?\b", ln))
    return vocab


def _rule_head(text, vocab=frozenset()):
    """-> the rule id this finding opens with, through whatever sits in front of it.

    One reader for both callers -- the one that registers the claim and the one that
    refuses to ship the id -- so they cannot disagree about what counts. `FP8:`, `TP8:`,
    `MI300:` and `GPU0:` share the shape and none of them is a rule, and neither is a
    word the diff itself uses (`vocab`, from `_diff_vocabulary`).
    """
    rest = text
    cited = False                            # has a citation been stepped over already?
    for _ in range(6):                       # tag, emphasis, and one wrapped in the other
        rest = LEAD_NOISE.sub("", rest)
        m = (CITED_ID if cited else BARE_ID).match(rest)
        if m:
            rid = m.group(1)
            return rid if rid in REFUSED_IDS and rid not in vocab else None
        citation = CITATION.match(rest)
        if citation:
            # Strip exactly what `_publish.first_clause` strips after the citation: the
            # rest of a line range, and a comma or a dash as well as a colon. It drops
            # `(?:-\d+)?` and `[,:]`, so `foo.py:563-569 A5: …` still reached the reader
            # as `A5: …` -- the id-led line this gate exists to refuse. Range citations
            # are common; real bot cards carry 74 of them.
            # The separator class is every punctuation a citation is written against,
            # not only the ones first_clause names: `foo.py:3. A5: guard missing` and
            # `foo.py:3 - A5: broken` reached the reader id-led the same way. Closing
            # them refuses nothing lawful, because what follows the strip still has to
            # be the colon form -- `README.md:1084. B1-B2 stage before B3-B4` has no
            # colon and passes. `--` precedes `-` in the alternation so the long form
            # wins, and a line range is already eaten by `(?:-\d+)?` before any of it.
            rest = re.sub(r"^(?:-\d+)?[\s*`_]*(?:[,:.]|—|–|--|-)?\s*", "",
                          rest[citation.end():])
            cited = True
            continue
        g = LEAD_GROUP.match(rest)
        if not g:
            return None
        inner = g.group(1).strip(" *`_")
        members = [part.strip() for part in re.split(r"[/,]", inner)]
        rid = next((part for part in members
                    if part in REFUSED_IDS and part not in vocab), None)
        if rid:  # `[B1]` is the id itself, not a tag over it.
            return rid
        rest = rest[g.end():]
    return None
RULE_SET = frozenset(ALL_RULES.split())
# Refuse every id rules.md names, not only the derivable ones. SKILL.md:111-113 notes
# that ids such as HK3 live in UNREACHABLE_BY_DESIGN rather than ALL_RULES.
REFUSED_IDS = RULE_SET | frozenset(UNREACHABLE_BY_DESIGN)
# The in-card scan kept its own copy of CITATION's extension list and drifted from it:
# no `rs|toml`, so a Rust-only finding read as citing nothing and skipped both the
# UNANCHORED and the UNBACKED check. Derived from CITATION so they cannot diverge again.
CITATION_BARE = CITATION.pattern.split("(?::(")[0]
VALUE = re.compile(r"\b\d+\b|fp8|fp16|bf16|fp4|int8|int32|int64|e4m3|e5m2|gfx\d+|"
                   r"nullptr|None\b|2\^\d+", re.I)
IDENT = re.compile(r"\b[a-z]+_[a-z_0-9]{2,}\b|\b[A-Z][A-Z0-9_]{3,}\b")


def is_concrete(text):
    """Does the finding name something, or is it a feeling?

    The red threshold asks for the input that makes it fire. A value satisfies that; so
    does naming the exact expressions involved -- "row=(tail_blk*num_kv_heads+kv_head_idx)
    *BLOCK_M vs nrows=tail*num_kv_heads*BLOCK_M" is as concrete as a finding gets, and has
    no bare digit in it. "The reduce kernel looks racy" names nothing. Two distinct code
    identifiers is the line between them."""
    return bool(VALUE.search(text)) or len(set(IDENT.findall(text))) >= 2


def _fold_punct(text):
    """Normalise the punctuation a card and a verdict can spell differently.

    A finding written `62–67 s` (en dash) against a verdict written `62-67 s`, or `414,720`
    against `414720`, was reported as appearing "in no verdict, diagnostic or blind-spot
    line" -- and the message named none of that, so the reviewer guessed. SKILL.md's own
    example card is full of em dashes, so the document teaches the shape the gate rejects.
    """
    for a, b in (("\u2014", "-"), ("\u2013", "-"), ("\u2212", "-"),
                 ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"')):
        text = text.replace(a, b)
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)


HASH_LEDGER = ".artifact_hashes"
LATE_MARK = re.compile(r"--\s*late finding:", re.IGNORECASE)
# Design spec 6.6: a card that says nothing about validation reads as clearance. `N/A`
# ("nothing to validate") and `NOT RUN` ("should have been validated and wasn't") are
# different facts and must not be merged into one word -- so this checks for the line's
# presence AND that whichever word is used carries its own reason, not just the other.
VALIDATION_LINE = re.compile(r"^\s*Validation\s*\(deterministic\)\s*:\s*(.*)$",
                             re.IGNORECASE)
# PR#2705 (archived at reports/PR-2705/card.md): the worker ran a test itself with the
# Bash tool, labelled the result `(deterministic)`, and all seven gates passed it, because
# this function checked only that the line was PRESENT, never that it was ENTITLED. In
# SKILL.md's own vocabulary `(deterministic)` means a head-matched `validation_report.json`
# that ships its own reproducer -- fetch.sh only ever writes that file after its identity
# gate confirms the report's repo.head/base/patch_sha256 match this exact PR (see
# fetch.sh's "same identity gate" block). So the file's mere presence next to card.md IS
# the entitlement check: no separate head comparison belongs here, because a
# non-head-matched report never reaches disk under this name in the first place.
#
# A model that ran something itself did real, often useful, work -- it is just evidence of
# a different kind: unreproducible from the card, unverified against the PR head by
# anything but the model's own say-so. `Validation (advisory)` is where that goes: not
# penalized, just relabelled honestly, mirroring aiter SKILL.md's `Perf (deterministic)` /
# `Perf (advisory)` split for the same kind of evidence gap.
ADVISORY_LINE = re.compile(r"^\s*Validation\s*\(advisory\)\s*:\s*(.*)$", re.IGNORECASE)
VALIDATION_REASON = re.compile(r"(?:--|—|:)\s*\S")
VALIDATION_REPORT_NAME = "validation_report.json"


def _check_coverage_line(card_text, work_dir=None):
    """The card must carry the coverage verdict Step 1 computed, verbatim.

    SKILL.md asks for it, and asking was not enough: ATOM#3034's card carried it and
    ATOM#2762's did not -- the same worker, the same instruction, and the card that
    dropped it was the 47-file one where "this is a sample, not a sweep" mattered most.
    An instruction a model follows most of the time is not a gate, and a reader cannot
    tell a card that omitted the line from one whose diff was small enough not to need it.

    Compared against rules.txt rather than re-derived here: Step 1 owns the measurement,
    this only enforces that it reached the reader.
    """
    # rules.txt is readable and non-empty by the time this runs: the ledger gate (Step
    # 1b, SKILL.md:380) opens it without a guard and exits 1 on LEDGER UNUSABLE, both
    # before the card gate. So an unreadable file is already a red, and this returns [].
    want = ""
    text = None
    if work_dir:
        try:
            text = (pathlib.Path(work_dir) / "rules.txt").read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError:
            return []
        # Case-sensitive on purpose, unlike the card scan below: rules.txt is this
        # module's own output (coverage_line), the card is written by the model.
        for ln in text.splitlines():
            if ln.strip().startswith("coverage:"):
                want = ln.strip()
                break
    # `[diff-too-large]` writes no coverage line, so BEYOND ONE PASS is required here by
    # policy, not by measurement: GitHub's 20000-line cap counts every line of the diff,
    # while BIG_ADDED counts only non-test added lines, so a deletion-heavy refusal could
    # still measure as one pass. The policy holds because the diff was never served -- a
    # review of what could not be read is a sample whatever the counts would have said.
    # `[underivable]` and `[derivation-failed]` measured nothing, so no verdict exists
    # for the card to drop.
    too_large = text is not None and not want and "[diff-too-large" in text
    if not want and not too_large:
        return []
    spell = ("Coverage: BEYOND ONE PASS -- GitHub would not serve this diff (over 20000 "
             "lines). Findings below are a sample, not a sweep.")
    strict = too_large or "BEYOND ONE PASS" in want
    for line in (card_text or "").splitlines():
        st = line.strip()
        if st.lower().startswith("coverage:"):
            if not st.split(":", 1)[1].strip():
                return [("EMPTY-COVERAGE", st[:70],
                         "no verdict after the colon -- copy rules.txt's coverage line")]
            if strict and "BEYOND ONE PASS" not in st:
                # Two different reasons, and the message has to name the right one: the
                # measured path has a rules.txt verdict behind it, the refused one does
                # not and rests on the policy above.
                why = ("GitHub would not serve this diff, so it counts as BEYOND ONE "
                       "PASS, and the card does not say so" if too_large else
                       "Step 1 measured this diff as BEYOND ONE PASS and the card does "
                       "not say so")
                return [("SOFTENED-COVERAGE", st[:70],
                         why + " -- the findings below read as complete when they are "
                         "a sample" + (f". Write: `{spell}`" if too_large else ""))]
            return []
    return [("MISSING-COVERAGE", (want or "[diff-too-large]")[:70],
             f"rules.txt has no line to copy here, so write: `{spell}`" if too_large else
             "Step 1 measured the diff's reviewability and the card drops it; copy the "
             "`coverage:` line from rules.txt above the findings")]


def _check_validation_line(card_text, work_dir=None):
    """Returns a list of (kind, text, why) problems, same shape as audit_card's."""
    for line in (card_text or "").splitlines():
        stripped = line.strip()
        m = VALIDATION_LINE.match(stripped)
        if m:
            body = m.group(1).strip()
            if not body:
                return [("EMPTY-VALIDATION", stripped[:70],
                         "no verdict after the colon -- state PASS/NEEDS_WORK/BLOCK/"
                         "INCONCLUSIVE, N/A, or NOT RUN")]
            is_na_or_not_run = re.match(r"(N/A|NOT RUN)\b", body, re.IGNORECASE)
            if is_na_or_not_run and not VALIDATION_REASON.search(body):
                return [("UNREASONED-VALIDATION", body[:70],
                         "N/A and NOT RUN both need a reason after `--` -- e.g. `N/A -- "
                         "no runtime surface changed` or `NOT RUN -- <why>`")]
            if not is_na_or_not_run:
                # Any other word (PASS, a verdict, a model's own test run, ...) claims the
                # strongest evidence class this pipeline has, and that claim is only ever
                # true when a report already passed fetch.sh's head/base/patch identity
                # gate and was written to $WORK/validation_report.json. No report there
                # means no entitlement, regardless of how real the work behind the line was.
                report = pathlib.Path(work_dir or ".") / VALIDATION_REPORT_NAME
                if not report.is_file():
                    return [("UNENTITLED-VALIDATION", body[:70],
                             f"`(deterministic)` claims a head-matched {VALIDATION_REPORT_NAME} "
                             "that does not exist in $WORK -- a model running a test itself "
                             "is not that report, however real the work was. Write "
                             "`Validation (advisory): <what you ran> -- one run, this box, "
                             "unverified by anything but the model's own say-so`, or, if "
                             "nothing needed validating or nothing could run, the honest "
                             "`Validation (deterministic): N/A -- <reason>` / "
                             "`NOT RUN -- <reason>` forms")]
            return []
        m = ADVISORY_LINE.match(stripped)
        if m:
            body = m.group(1).strip()
            if not body:
                return [("EMPTY-VALIDATION", stripped[:70],
                         "no content after the colon -- say what you ran, where, and that "
                         "it is one unverified run, or use N/A / NOT RUN")]
            is_na_or_not_run = re.match(r"(N/A|NOT RUN)\b", body, re.IGNORECASE)
            if is_na_or_not_run and not VALIDATION_REASON.search(body):
                return [("UNREASONED-VALIDATION", body[:70],
                         "N/A and NOT RUN both need a reason after `--` -- e.g. `N/A -- "
                         "no runtime surface changed` or `NOT RUN -- <why>`")]
            return []
    return [("MISSING-VALIDATION", "Validation (deterministic)",
             "every card needs a Validation line in every state -- silence on it reads "
             "as clearance. Write `Validation (deterministic): N/A -- <reason>` when "
             "nothing needed validating, `NOT RUN -- <reason>` when it did and could not "
             "run or no report exists, or `Validation (advisory): <what you ran> -- one "
             "run, this box, unverified` when the model ran something itself")]


def record_artifact_hash(path):
    """Append `<sha256>  <name>` when an artifact passes its own gate.

    Append-only, and the card gate reads the FIRST line for a name rather than the last.
    A most-recent-wins ledger would leave the back door open in a new shape: edit the
    artifact, re-run its gate, walk through with a fresh hash.
    """
    import hashlib
    f = pathlib.Path(path)
    try:
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        with open(f.parent / HASH_LEDGER, "a") as fh:
            fh.write(f"{digest}  {f.name}\n")
    except OSError:
        pass


def backdated_artifacts(*paths):
    """Artifacts whose bytes no longer match the hash recorded when they passed.

    wave5 PR4862: the agent found a CI problem at Step 7 that no rule covered, the card
    gate called it UNBACKED, and the only way through was for the finding to have been
    known earlier -- so it edited answers.txt, which had already passed its own gate, and
    wrote the finding in as a Step 7.5 blind spot. It called that "slightly dishonest
    bookkeeping". The gate was rewarding fabrication.

    No record is not an accusation. A hand-run card gate never went through the answers
    gate, and treating a missing baseline as tampering would make the honest path the
    noisy one.
    """
    import hashlib
    out = []
    for path in paths:
        f = pathlib.Path(path) if path else None
        if f is None or not f.is_file():
            continue
        ledger = f.parent / HASH_LEDGER
        if not ledger.is_file():
            continue
        first = None
        try:
            for line in ledger.read_text(errors="replace").splitlines():
                parts = line.split(None, 1)
                if len(parts) == 2 and parts[1].strip() == f.name:
                    first = parts[0]
                    break
            if first is None:
                continue
            if hashlib.sha256(f.read_bytes()).hexdigest() != first:
                out.append(f.name)
        except OSError:
            continue
    return out


def audit_card(card_text, verdicts_text, diagnostic_text, answers_text, diff_text,
               late_text="", answers_path=None, work_dir=None):
    """Every finding in the card must trace back to something already adjudicated.

    The three gates before this one check that the work happened. None of them checks
    that the card reports THAT work: a review can adjudicate 27 rules honestly and then
    write a finding that appears in none of them. And the 'before firing any red, write
    down the concrete input that triggers it' threshold was prose with nothing reading it.

    Three things are checkable, and only three. Whether a finding is CORRECT is not one
    of them -- that is what a human reads the card for."""
    touched = set(re.findall(r"^diff --git a/\S+ b/(\S+)", diff_text, re.M))
    # One vocabulary for both id readers below, built once. See _diff_vocabulary:
    # a word this PR's own code uses is not read as a rule id.
    vocab = _diff_vocabulary(diff_text)
    # Every FIRE has to reach the card. Checking only that findings trace back to work
    # left the inverse open: a review can adjudicate nine rules FIRE, report none of
    # them, and pass. FIRE means it goes in the card; if it is not going in, the verdict
    # is not FIRE, and saying so is a one-word edit to the ledger. The escape is
    # deliberate and must be written down: `-- not reported: <reason>` on the verdict.
    fired, fire_paths, fire_tokens, claims = {}, {}, {}, {}
    for ln in (verdicts_text or "").splitlines():
        m = re.match(r"\s*([A-Z]+\d+[a-z]?)\s+FIRE\b\s*(?:--|—|:)\s*(.*)$", ln)
        if m and "not reported:" not in m.group(2).lower():
            fired[m.group(1)] = m.group(2)[:60]
            # The files this verdict cited, so a card that obeys the no-rule-codes rule
            # can still be matched to the FIRE it is reporting.
            fire_paths[m.group(1)] = [pp for pp, _ in CITATION.findall(m.group(2))]
            # For a reason that cites no file: the symbols it backticked, which are the
            # only handle it offers.
            fire_tokens[m.group(1)] = _claim_symbols(m.group(2))
    backing = _fold_punct((verdicts_text or "") + "\n" + (diagnostic_text or "")
                          + "\n" + (answers_text or ""))
    problems = []
    findings = []
    for line in (card_text or "").splitlines():
        m = FINDING.match(line.strip())
        if m:
            findings.append((m.group(1), m.group(2).strip()))
    reported = set()
    for _, text in findings:
        rid = _rule_head(text, vocab)
        if rid:
            reported.add(rid)
        # SKILL.md's output rules say, in as many words, "Do NOT use rule codes (B1, D4,
        # A1...) in output -- they are internal labels only". Claiming a FIRE by its rule
        # id was therefore something the card was forbidden to do, and every correctly
        # written card reported every fired rule as UNREPORTED-FIRE. A finding that names
        # a file the verdict cited is the same claim without the label.
        cited_here = [c.lstrip("./") for c in re.findall(CITATION_BARE, text)]
        for rule, paths in fire_paths.items():
            if paths and any(_same_file(pp, cp) for pp in paths for cp in cited_here):
                claims.setdefault(rule, []).append(text[:40])
            elif not paths and fire_tokens.get(rule):
                # The card has to name one of them, on identifier boundaries. As a plain
                # substring a two-character symbol finds itself everywhere -- `tp` inside
                # "output", `kv` inside "kv_cache", `ep` inside "step" -- and claims a
                # FIRE the finding was never about. Matched as written, not folded: the
                # reason chose the spelling when it chose the backticks.
                if any(_mentions_symbol(text, sym) for sym in fire_tokens[rule]):
                    claims.setdefault(rule, []).append(text[:40])
    # A finding may report more than one rule, and often should: aiter#3165 fired B4 and
    # E5 on the same changed file and one accurate bullet covered both. Requiring N
    # distinct bullets for N rules sharing a path -- which is what this did -- forced the
    # review to annotate E5 `-- not reported: as a separate bullet`, a sentence that was
    # false on its face, since E5 was on the card inside the B4 bullet. Making a reviewer
    # write something untrue to satisfy a gate is worse than the freeloading it prevents,
    # and the freeloading is visible anyway: a card with one bullet and nine FIREs reads
    # as one bullet and nine FIREs.
    for rule, texts in claims.items():
        if texts:
            reported.add(rule)
    for rule, why in sorted(fired.items()):
        if rule not in reported:
            problems.append(("UNREPORTED-FIRE", f"{rule}: {why}",
                             "adjudicated FIRE and absent from the card -- report it, or "
                             "change the verdict, or append `-- not reported: <reason>`. "
                             "A reason that cites no file is matched by the symbols it "
                             "puts in backticks, so give it one the card names -- editing "
                             "the verdict line to add them is a fix, not a cheat"))
    for sev, text in findings:
        red = sev.startswith("\U0001F534")
        cited = [p for p in re.findall(
            # `(?![\w])`: without it `torch.cuda.device(...)` reads as a file called
            # `torch.cu` and `x.contiguous.cuda()` as `x.contiguous.cu`. Those are the
            # two most ordinary words in a HIP review, so the gate produced a citation
            # complaint about a path nobody wrote.
            CITATION_BARE, text)]
        def _is_touched(c):
            # NOT lstrip("./"): it strips every leading dot and slash, so
            # `.github/workflows/perf-parity.yaml` became `github/workflows/...` and a
            # file the PR ADDS was reported as one it does not change.
            c = c[2:] if c.startswith("./") else c
            return any(t == c or t.endswith("/" + c) for t in touched)
        # An ANCHOR is required, not citation purity. Rejecting every path the diff does
        # not contain rejected the forensics the rules ask for: aiter#2478's two strongest
        # findings are contracts stated in csrc/include/moe_sorting_opus.h, which the PR
        # does not touch and which is where the mask convention and the local-id
        # derivation live. The gate made that review delete the filename and describe the
        # header in prose to get through -- it was rewarding vagueness and punishing the
        # reader who went and looked. What it is actually for is stopping a finding that
        # is about some other PR, and one changed file named in the text settles that.
        if cited and not any(_is_touched(c) for c in cited):
            problems.append(("UNANCHORED-FINDING", text[:70],
                             f"cites only {cited[0]} and nothing this PR changes"))
        # Does anything already adjudicated mention this? Match on the rule id if the
        # finding carries one, else on a distinctive token from the text.
        rid = _rule_head(text, vocab)
        if rid:
            # SKILL.md: "Do NOT use rule codes (B1, D4, A1...) in output -- they are
            # internal labels only." Parsing one here as a claim made the gate accept
            # what the instruction forbids, and a model that follows the gate over the
            # prose is behaving correctly. ATOM#3481's published review opened a finding
            # with `A5:`, which tells its reader nothing. The id still counts as the
            # claim above -- withdrawing that would turn such cards into UNREPORTED-FIRE,
            # which is worse -- but the card does not ship with it.
            problems.append(("RULE-CODE-IN-CARD", text[:70],
                             f"opens with the internal rule id `{rid}`, which "
                             "means nothing to a reviewer -- say the thing the rule is "
                             "about instead"))
            # `-- late finding:` is the exit for what no rule covers, so it cannot excuse a
            # finding that names a rule: claiming G1 the ledger adjudicated CLEAR is a
            # contradiction of the ledger, not a discovery arriving late.
            if not re.search(rf"(?<![\w]){re.escape(rid)}\b\s+FIRE", backing):
                problems.append(("UNBACKED-FINDING", text[:70],
                                 f"{rid} is reported but was not adjudicated FIRE"))
        elif LATE_MARK.search(text):
            # The honest path for a Step 7 discovery no rule covers. Before this existed
            # the only way past the gate was to edit an artifact that had already passed
            # and make the finding have been known earlier (wave5 PR4862). The claim still
            # has to be backed -- by an append-only record, not by a rewritten one.
            anchors = [w for w in re.findall(r"[\w./-]{6,}", LATE_MARK.split(text)[0])
                       if not w.isdigit()]
            folded = _fold_punct(late_text or "")
            if not folded.strip() or not any(_fold_punct(a) in folded for a in anchors):
                problems.append(("UNBACKED-LATE", text[:70],
                                 ("claims `-- late finding:` with no matching entry in "
                                  "late_findings.txt -- write the record, appending to it")))
        elif cited and not any(_fold_punct(c).rsplit("/", 1)[-1] in backing for c in cited):
            problems.append(("UNBACKED-FINDING", text[:70],
                             "appears in no verdict, diagnostic or blind-spot line"))
        if red and not is_concrete(text):
            problems.append(("UNPROVEN-RED", text[:70],
                             "names no concrete shape, dtype, arch or value -- the red "
                             "threshold asks for the input that makes it fire"))
    for name in backdated_artifacts(answers_path):
        problems.append(("BACKDATED-ARTIFACT", name,
                         ("its bytes changed after it passed its own gate. A finding that "
                          "arrived late is reported with `-- late finding:` and recorded in "
                          "late_findings.txt; it is not written back into an artifact that "
                          "had already gone green")))
    problems.extend(_check_validation_line(card_text, work_dir))
    problems.extend(_check_coverage_line(card_text, work_dir))
    # The Scope line (ATOM-only, linted, beside this file): _provenance.py.
    from _provenance import check_scope_line
    problems.extend(check_scope_line(card_text, work_dir))
    return findings, problems


# Step 1's ATOM-only forensics, each run by a module beside this file.
FORENSICS = ("maincallers", "staletext", "provenance", "scope")


def forensic_module(mode):
    """The module that runs `mode`, imported here by name (not by a string) so that
    preflight's import scan (_required_modules.py) sees every one."""
    if mode == "maincallers":
        import _merged_tree as module
    elif mode == "staletext":
        import _stale_text as module
    else:
        import _provenance as module
    return module


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("rules", "evidence", "symbols", "ledger", "expand", "answers",
                        "mapping", "diagnostic", "testquality", "flydslbounds", "aotpair",
                        "twins", "citest", "perfclaims",
                        "structabi", "commentonly", "card", "corefiles",
                        "kerneltest", "siblings", "guards", "refutations",
                        "independent", "maincallers", "staletext", "provenance", "scope"):
        print("usage: triage.py rules <diff> [title] [work-dir]\n"
              "       triage.py maincallers <diff> <git-root> <main-tip> <head-sha> <pr-base-sha>\n"
              "       triage.py staletext <diff> <git-root> <pr-base-sha> <head-sha>\n"
              "       triage.py provenance <diff> <pr_meta.json> <git-root>\n"
              "       triage.py scope <card.md> <work-dir> [git-root]\n"
              "       triage.py evidence <diff> <head-file>...\n"
              "       triage.py symbols <diff> <merge-target-root>\n"
              "       triage.py flydslbounds <diff> <head-root>\n"
              "       triage.py aotpair <diff> <head-root> [merge-target-root]\n"
              "       triage.py ledger <rules.txt> <verdicts.txt> [diff]\n"
              "       triage.py expand <rules.txt> <rules.md>\n"
              "       triage.py answers <answers.txt>\n"
              "       triage.py mapping\n"
              "       triage.py diagnostic <ai_diagnostic.txt>\n"
              "       triage.py testquality <diff>\n"
              "       triage.py twins <diff> <root>\n"
              "       triage.py citest <diff> <root>\n"
              "       triage.py perfclaims <pr_meta.json>\n"
              "       triage.py structabi <diff> <root>\n"
              "       triage.py commentonly <diff>\n"
              "       triage.py corefiles <core_files.txt> <diff> [root]\n"
              "       triage.py kerneltest <diff> [root]\n"
              "       triage.py siblings <diff> <root>\n"
              "       triage.py guards <diff>\n"
              "       triage.py refutations <refutations.txt> <diff> <card.md>\n"
              "       triage.py independent <independent.txt> <card.md>\n"
              "       triage.py card <card.md> <verdicts> <diagnostic> <answers> <diff> [late_findings]", file=sys.stderr)
        raise SystemExit(2)

    if mode in FORENSICS:
        # ATOM-only, in linted modules beside this file (pyproject.toml exempts only this
        # vendored one). They import parse/TEST_PATH from here: register this run as
        # `triage` so that is this module, not a second copy of it.
        sys.modules.setdefault("triage", sys.modules[__name__])
        raise SystemExit(forensic_module(mode).cli(mode, sys.argv[2:]))
    if mode == "independent":
        if len(sys.argv) > 3 and not pathlib.Path(sys.argv[3]).exists():
            print("CARD MISSING: %s. Write the card first; this gate checks it against "
                  "the independent verdicts and cannot do that without it" % sys.argv[3])
            sys.exit(1)
        out = audit_independent(
            open(sys.argv[2], errors="replace").read()
            if pathlib.Path(sys.argv[2]).exists() else "",
            open(sys.argv[3], errors="replace").read() if len(sys.argv) > 3 else "")
        print("\n".join(out))
        sys.exit(0 if out[0].startswith(("INDEPENDENTLY REFUTED",
                                         "INDEPENDENT REFUTATION:")) else 1)
    if mode == "refutations":
        # A missing card is not an empty card. Both this gate and `independent` decide
        # "did every reported finding get attacked" by counting the findings ON the card;
        # with no card to read, that check silently does not run and the gate goes green
        # -- the one state in which it certainly cannot do its job.
        if len(sys.argv) > 4 and not pathlib.Path(sys.argv[4]).exists():
            print("CARD MISSING: %s. Write the card first; this gate checks it against "
                  "the refutations and cannot do that without it" % sys.argv[4])
            sys.exit(1)
        out = audit_refutations(open(sys.argv[2], errors="replace").read()
                                if pathlib.Path(sys.argv[2]).exists() else "",
                                open(sys.argv[3], errors="replace").read(),
                                open(sys.argv[4], errors="replace").read()
                                if len(sys.argv) > 4 else "")
        print("\n".join(out))
        sys.exit(0 if out[0].startswith("REFUTATIONS COMPLETE") else 1)
    if mode == "guards":
        print(render_guard_changes(guard_changes(open(sys.argv[2]).read())))
        sys.exit(0)
    if mode == "siblings":
        print(render_siblings(sibling_variants(open(sys.argv[2]).read(), tree_root(sys.argv[3]))))
        sys.exit(0)
    if mode == "aotpair":
        print(render_aot_pairing(aot_pairing(
            pathlib.Path(sys.argv[2]).read_text(), tree_root(sys.argv[3]),
            tree_root(sys.argv[4]) if len(sys.argv) > 4 else None)))
        sys.exit(0)
    if mode == "flydslbounds":
        print(render_flydsl_bounds(flydsl_bounds(pathlib.Path(sys.argv[2]).read_text(),
                                                 tree_root(sys.argv[3]))))
        sys.exit(0)
    if mode == "kerneltest":
        root = tree_root(sys.argv[3] if len(sys.argv) > 3 else ".")
        applicable, reason = kerneltest_applicability(root)
        if not applicable:
            print(reason)
            sys.exit(0)
        print(render_untested_kernel(untested_new_kernel(open(sys.argv[2]).read())))
        sys.exit(0)
    if mode == "corefiles":
        core_path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
        if core_path is None or not core_path.is_file():
            # Fail closed, like the card gate: not writing the file was the cheapest way
            # past every gate that accepted its absence.
            print(f"CORE-FILES MISSING: {core_path}. Step 4 writes its assessment there "
                  f"before this gate runs", file=sys.stderr)
            raise SystemExit(1)
        try:
            diff_text = open(sys.argv[3], errors="replace").read()
        except (OSError, IndexError):
            diff_text = ""
        if not diff_text.strip():
            print(f"CORE-FILES UNUSABLE: no diff read from "
                  f"{sys.argv[3] if len(sys.argv) > 3 else '<missing>'}; without it the "
                  f"backbone set cannot be computed", file=sys.stderr)
            raise SystemExit(1)
        want, seen, problems = audit_core_files(
            core_path.read_text(errors="replace"), diff_text,
            tree_root(sys.argv[4]) if len(sys.argv) > 4 else None)
        for kind, what, why in problems:
            print(f"{kind}: {what}")
            print(f"  {why}")
        if problems:
            print(f"CORE-FILE ASSESSMENT INCOMPLETE: {len(want) - sum(1 for p, _ in want if p not in seen)}"
                  f"/{len(want)} backbone files assessed, {len(problems)} problem(s)",
                  file=sys.stderr)
            raise SystemExit(1)
        if not want:
            print("CORE FILES: none in this diff, declared")
        else:
            print(f"CORE FILES ASSESSED: {len(want)}/{len(want)} backbone files "
                  f"({sum(1 for _, t in want if t == '1')} tier-1), "
                  f"{sum(1 for v in seen.values() if v[1] == 'GAP')} gap(s)")
        raise SystemExit(0)

    if mode == "card":
        def _read(i):
            try:
                return open(sys.argv[i], errors="replace").read()
            except (OSError, IndexError):
                return ""
        card_path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
        if card_path is None or not card_path.is_file():
            print(f"CARD MISSING: {card_path}. Write the card there before the gate runs "
                  f"-- not writing it was the cheapest way past this check",
                  file=sys.stderr)
            raise SystemExit(1)
        findings, problems = audit_card(_read(2), _read(3), _read(4), _read(5), _read(6),
                                        _read(7),
                                        sys.argv[5] if len(sys.argv) > 5 else None,
                                        card_path.parent)
        if not findings and not problems:
            print("CARD: no findings, and no verdict fired")
            raise SystemExit(0)
        for kind, text, why in problems:
            print(f"{kind}: {text}")
            print(f"  {why}")
        if problems:
            unreported = sum(1 for k, _, _ in problems if k == "UNREPORTED-FIRE")
            # RULE-CODE-IN-CARD is about how a finding is written, not whether it
            # traces -- counting it under "cannot be traced" misnames it.
            from _provenance import SCOPE_KINDS as scope_kinds
            about_findings = len({t for k, t, _ in problems
                                  if k not in ("UNREPORTED-FIRE", "RULE-CODE-IN-CARD")
                                  and k not in scope_kinds})
            codes = len({t for k, t, _ in problems if k == "RULE-CODE-IN-CARD"})
            parts = []
            if any(k in scope_kinds for k, _, _ in problems):
                parts.append("the card does not show it reviewed the PR's full diff at "
                             "its head")
            if codes:
                parts.append(f"{codes} finding(s) ship an internal rule id")
            if about_findings:
                parts.append(f"{about_findings} of {len(findings)} findings cannot be "
                             f"traced")
            if unreported:
                parts.append(f"{unreported} verdict(s) fired and are not on the card")
            print("CARD NOT NAILED DOWN: " + "; ".join(parts), file=sys.stderr)
            raise SystemExit(1)
        print(f"CARD NAILED DOWN: {len(findings)} findings, each traced to an "
              f"adjudication and anchored in a changed file; every FIRE accounted for")
        raise SystemExit(0)

    if mode == "commentonly":
        res = comment_dominated(open(sys.argv[2], errors="replace").read())
        if res is None:
            print("not a comment-dominated diff")
            raise SystemExit(0)
        total, code = res
        print(f"COMMENT-DOMINATED: {total} changed lines, {len(code)} of them code "
              f"({len(code)/total:.1%})")
        print("  Everything else is prose. These are the lines to review:")
        for path, sign, body in code[:40]:
            print(f"    {sign} {path}: {body.strip()[:96]}")
        if len(code) > 40:
            print(f"    ... and {len(code) - 40} more")
        raise SystemExit(0)

    if mode == "structabi":
        root = tree_root(sys.argv[3] if len(sys.argv) > 3 else ".")
        rows = pinned_struct_churn(open(sys.argv[2], errors="replace").read(), root)
        if not rows:
            print("no struct with a pinned layout changed shape")
        for name, where, n in rows:
            print(f"PINNED-LAYOUT: {name} gains or loses a field")
            print(f"  {n} assertion(s) in {where} fix its size and field offsets, and this"
                  f" diff changes none of them")
            print("  appending at the end shifts nothing; inserting anywhere else shifts"
                  " every offset after it, and the code objects those assertions guard"
                  " must be rebuilt")
        raise SystemExit(0)

    if mode == "perfclaims":
        import json as _json
        try:
            body = _json.load(open(sys.argv[2])).get("body") or ""
        except Exception:
            body = ""
        sys.stdout.write(render_perf_claims(perf_claims(body)))
        raise SystemExit(0)

    if mode == "citest":
        root = tree_root(sys.argv[3] if len(sys.argv) > 3 else ".")
        applicable, reason = citest_applicability(root)
        if not applicable:
            print(reason)
            raise SystemExit(0)
        diff_src = open(sys.argv[2], errors="replace").read()
        rows = uncovered_test_paths(diff_src, root)
        added = [f for f in changed_paths(diff_src)
                 if re.match(r"test_\w+\.py$|.*_test\.py$", f.rsplit("/", 1)[-1])]
        if not rows:
            # "every new test file lands where a CI job will run it" reads as a green
            # light on a PR that adds no test file at all, which is the opposite of what
            # SKILL.md asks the reader to conclude from silence.
            print("no new test file in this diff, so CI reachability was not exercised"
                  if not added else
                  "every new test file lands where a CI job will run it")
        for path, why in rows:
            print(f"UNRUN-TEST: {path}")
            print(f"  {why}")
        raise SystemExit(0)

    if mode == "twins":
        root = tree_root(sys.argv[3] if len(sys.argv) > 3 else ".")
        diff_text = open(sys.argv[2], errors="replace").read()
        pairs = near_duplicates(diff_text, root)
        if not pairs:
            print("no new file closely mirrors an existing one")
        for new, old, ratio in pairs:
            print(f"TWIN: {new}")
            print(f"  {ratio:.0%} of its substantive lines already appear in {old}")
            print("  diff the two and look for the asymmetry: dtype width, a mask on one"
                  " side only, a flipped stride order, a bound the copy did not adapt")
        print()
        print(render_symbol_duplicates(symbol_duplicates(diff_text, root)))
        raise SystemExit(0)

    if mode == "testquality":
        rows = test_quality(open(sys.argv[2], errors="replace").read())
        if not rows:
            print("no test files touched")
        else:
            sys.stdout.write(render_test_quality(rows))
        raise SystemExit(0)

    if mode == "diagnostic":
        try:
            text = open(sys.argv[2], errors="replace").read()
        except OSError:
            text = ""
        missing, thin = audit_diagnostic(text)
        for q in missing:
            print(f"UNCHECKED: structural check {q} has no line in {sys.argv[2]}")
        for q in thin:
            print(f"NO-SUBSTANCE: check {q} records a verdict but not what was looked at")
        if missing or thin:
            print(f"DIAGNOSTIC INCOMPLETE: {6 - len(missing) - len(thin)}/6",
                  file=sys.stderr)
            raise SystemExit(1)
        print("DIAGNOSTIC COMPLETE: 6/6")
        raise SystemExit(0)

    if mode == "mapping":
        sys.stdout.write(render_mapping())
        raise SystemExit(0)

    if mode == "answers":
        try:
            text = open(sys.argv[2], errors="replace").read()
        except OSError:
            text = ""
        missing, thin = audit_answers(text)
        for q in missing:
            print(f"UNANSWERED: {q} has no line in {sys.argv[2]}")
        for q in thin:
            print(f"NO-SUBSTANCE: {q} is answered with a formula, not an answer")
        if missing or thin:
            print(f"ANSWERS INCOMPLETE: {6 - len(missing) - len(thin)}/6", file=sys.stderr)
            raise SystemExit(1)
        record_artifact_hash(sys.argv[2])
        print("ANSWERS COMPLETE: 6/6")
        raise SystemExit(0)

    if mode == "expand":
        rules_text = open(sys.argv[2], errors="replace").read()
        rules_md = open(sys.argv[3], errors="replace").read()
        text, emitted, missing = expand_rules(rules_text, rules_md)
        sys.stdout.write(text)
        if missing:
            # A derived rule with no body is a rules.md that drifted from the deriver.
            # Say so loudly: silently emitting 11 of 12 reads exactly like emitting 12.
            print(f"\nMISSING-RULE-TEXT: {' '.join(missing)} derived but not found in "
                  f"{sys.argv[3]}", file=sys.stderr)
            raise SystemExit(1)
        print(f"\n({len(emitted)} rule bodies)", file=sys.stderr)
        raise SystemExit(0)

    if mode == "ledger":
        rules_text = open(sys.argv[2], errors="replace").read()
        try:
            verdicts_text = open(sys.argv[3], errors="replace").read()
        except OSError:
            verdicts_text = ""
        missing, thin = audit_ledger(rules_text, verdicts_text)
        diff_text = ""
        if len(sys.argv) > 4:
            try:
                diff_text = open(sys.argv[4], errors="replace").read()
            except OSError:
                diff_text = ""
        stale = check_citations(verdicts_text, diff_text)
        want = expected_rules(rules_text)
        if not want and re.search(r"^\s*\[[\w-]+\s*\]\s*NONE\s*$", rules_text, re.M):
            # The deriver ran and correctly concluded there is nothing to adjudicate:
            # `[infra-only] NONE` for a diff confined to .github/, `[version-bump] NONE`
            # for a submodule pointer. `NONE` is not an id, so `want` is empty and this
            # gate used to read the right answer as proof the derivation never happened.
            # Three .github-only PRs in a 50-PR run were unpassable without either editing
            # the skill or writing rule ids into rules.txt that the deriver never emitted.
            print("LEDGER N/A: the deriver produced no rules for this diff "
                  "(%s), so there is nothing to adjudicate"
                  % re.search(r"^\s*\[([\w-]+)\s*\]\s*NONE", rules_text, re.M).group(1))
            raise SystemExit(0)
        if not want:
            # Fail closed. An empty or unreadable rules file is the state produced by a
            # Step 1b that never ran, which is precisely the run that must not reach a
            # verdict -- passing here would make skipping the derivation the cheapest path.
            print("LEDGER UNUSABLE: no rules parsed from "
                  f"{sys.argv[2]}; Step 1b did not produce a rule set", file=sys.stderr)
            raise SystemExit(1)
        for r in missing:
            print(f"UNADJUDICATED: {r} was derived for this diff and has no verdict line")
        for r, v in thin:
            print(f"NO-EVIDENCE: {r} is marked {v} with no reason given")
        for r, v, path in stale:
            print(f"UNTOUCHED-CITATION: {r} is marked {v} citing {path}, "
                  f"which this PR does not change")
        if missing or thin or stale:
            print(f"LEDGER INCOMPLETE: {len(want) - len(missing) - len(thin)}/{len(want)} "
                  f"rules adjudicated with evidence, {len(stale)} citing untouched files",
                  file=sys.stderr)
            raise SystemExit(1)
        print(f"LEDGER COMPLETE: {len(want)}/{len(want)} rules adjudicated with evidence")
        raise SystemExit(0)

    diff = open(sys.argv[2], errors="replace").read()

    if mode == "symbols":
        root = tree_root(sys.argv[3] if len(sys.argv) > 3 else ".")
        bad = sweep_symbols(diff, root)
        # One line per distinct (import, reason). A PR importing a deleted module from
        # four files produced four identical lines, which reads as four problems.
        seen_pairs = set()
        bad = [b for b in bad if not (b in seen_pairs or seen_pairs.add(b))]
        if not bad:
            # SKILL.md reads an empty artifact as "that axis was not checked". A sweep
            # that ran and found nothing has to say so, or its silence is indistinguishable
            # from the skip it warns about.
            print("IMPORTS RESOLVED: every first-party import the diff adds exists in "
                  "the merge target or in this diff")
        for line, why in bad:
            print(f"UNRESOLVED-IMPORT: {why}")
            print(f"  added by: {line}")
        raise SystemExit(0)

    if mode == "evidence":
        for s in deleted_guard_symbols(diff):
            ev = evidence(s, sys.argv[3:])
            if not ev:
                continue
            print(f"=== {s} on head ===")
            for f, hits in ev:
                keep = [h for h in hits if re.search(
                    r"has_value|!= *nullptr|== *nullptr|optional|Tensor \| None|: *Tensor", h[1])]
                for i, l in (keep or hits)[:6]:
                    print(f"  {pathlib.Path(f).name}:{i}: {l.strip()[:100]}")
            print()
        raise SystemExit(0)

    title = sys.argv[3] if len(sys.argv) > 3 else ""
    # Step 1's forensic artifacts, when fetch.sh ran them first: some families are decided
    # by a tree, not by the diff's lines, and derive() reads their verdicts, not the trees.
    artifacts = {}
    if len(sys.argv) > 4:
        for name in DERIVE_ARTIFACTS:
            try:
                artifacts[name] = (pathlib.Path(sys.argv[4]) / name).read_text(errors="replace")
            except OSError as exc:   # a work dir without it: the check did not run
                artifacts[name] = f"STATUS: not-run -- {name} unreadable: {exc}"
    try:
        files = parse(diff)
        types = derive(files, title, diff, artifacts)
    except Exception as exc:
        # Never take the review down, and never silently narrow it: a diff this cannot
        # parse falls back to the full rule set, which is the pre-derivation behaviour.
        print(f"  DERIVATION FAILED ({type(exc).__name__}: {exc}) -- falling back to all rules",
              file=sys.stderr)
        print(f"    [derivation-failed     ] {ALL_RULES}")
        raise SystemExit(0)
    if not types:
        # GitHub refuses a diff over 20000 lines and returns a JSON error body instead.
        # Falling back to the full rule set is safe but backwards: a 74-file PR is exactly the
        # case that needs narrowing. Say so, so the caller can re-run off the file list.
        if diff.lstrip().startswith("{") and "exceeded the maximum number of lines" in diff:
            print("    [diff-too-large        ] " + ALL_RULES)
            print("  NOTE: GitHub would not serve this diff. Re-run with a path list from\n"
                  "        `gh api repos/OWNER/REPO/pulls/N/files --paginate --jq .[].filename`\n"
                  "        or against a local checkout to get a narrowed rule set.",
                  file=sys.stderr)
            raise SystemExit(0)
        print("    [underivable           ] " + ALL_RULES)
        raise SystemExit(0)
    rules = sorted({r for _, rs in types for r in rs.split()})
    print(f"  files={len(files)}  types={len(types)}  rules={len(rules)}/{len(ALL_RULES.split())}")
    print(coverage_line(files))
    for n, rs in types: print(f"    [{n:20s}] {rs}")
