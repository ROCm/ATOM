# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""S1 (`triage.py staletext`): comments, docstrings and docs OUTSIDE the diff's hunks
that the diff makes false.

Step 6 check 3 reads text the diff adds; this reads the rest of the head tree for
lines that name what the diff changed. A STALE-TEXT line is a claim the diff shows
false (it alone derives S1); a MENTION line names a variable whose handling changed
with nothing shown false (on main, 37 of 44 such fires were still true).

The artifact is `NOT RUN -- <cause>` when the head object or git grep fails, and
`PARTIAL -- <cause>` when a Python file it had to read does not tokenize; only a
complete read prints `NO OUT-OF-DIFF TEXT`. ATOM-only code, linted.
"""

import collections
import io
import re
import tokenize

from _gitobj import (
    NotRun,
    blob,
    diff_lines,
    grep,
    merge_base,
    not_run,
    require_commits,
)
from triage import TEST_PATH

ENV_NAME = re.compile(r"\bATOM_[A-Z0-9_]{3,}\b")
# One segment or several, joined by `-` or `_`: 10 of the 81 flags in ATOM's
# arg_utils.py are `--level` or `--kv_cache_dtype`. A flag counts only where a removed
# line quotes it whole (`_removed_names`), so a bare word in prose is not one.
CLI_FLAG = re.compile(r"(?<![\w-])--[a-z][a-z0-9]+(?:[-_][a-z0-9]+)*\b")
PY_DEF_NAME = re.compile(
    r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w{3,})"
    r"|^([A-Z][A-Z0-9_]{3,})\s*[:=]|^\s*self\.([A-Za-z_]\w{3,})\s*[:=](?!=)"
)
RS_DEF_NAME = re.compile(
    r"\b(?:fn|struct|enum|trait|const|static|type)\s+([A-Za-z_]\w{3,})"
)
TEXT_EXT = (".md", ".rst", ".txt")
HASH_COMMENT_EXT = (".sh", ".yaml", ".yml", ".toml", ".cfg", ".ini")
SLASH_COMMENT_EXT = (".rs", ".c", ".h", ".cc", ".cpp", ".cu", ".cuh", ".hip", ".hpp")
CONDITION = re.compile(r"\b(?:if|elif|while|and|or|not)\b")
ENV_HOMES = ("atom/utils/envs.py", "docs/environment_variables.md")
# An envs.py entry's key / getenv name, or a docs table row's own (first-cell) variable.
ENV_DEFINED = re.compile(
    r'"(ATOM_[A-Z0-9_]{3,})"\s*[:,)]|^\|\s*\*{0,2}`?(?=ATOM_)(ATOM_[A-Z0-9_]{3,})'
)
# Changed-variable hits are read only where a user reads behaviour: docs, recipes, the
# product code's comments and docstrings -- not tests, tooling or CI.
NOT_USER_TEXT = re.compile(r"^(?:atomrl/|\.github/|tools/|scripts/)")
# The vLLM / SGLang plugins describe their host framework's symbols: a comment there
# naming `split_attn_metadata` after ATOM removed its own (ATOM#3136) means vLLM's.
PLUGIN_DIR = "atom/plugin/"


class Reader:
    """Head and merge-base blobs, their Python text spans, and what did not parse."""

    def __init__(self, root, mbase, head):
        self.root, self.mbase, self.head = root, mbase, head
        self.spans = {}
        self.unparsed = set()

    def text(self, path, rev=None):
        return blob(self.root, rev or self.head, path) or ""

    def py_spans(self, path, rev=None):
        """line -> [(col0, col1, is_text)] of `path` at `rev`, or None (recorded as
        unparsed) when it does not tokenize."""
        key = (rev or self.head, path)
        if key not in self.spans:
            self.spans[key] = py_text_spans(self.text(path, rev))
            if self.spans[key] is None:
                self.unparsed.add(path)
        return self.spans[key]


# Python 3.12 splits an f-string into FSTRING_START / _MIDDLE / _END with the
# replacement fields tokenized as code in between (3.14's t-strings likewise); 3.11
# gives one STRING token. Both read the whole literal as one string.
STRING_OPENS = frozenset(["FSTRING_START", "TSTRING_START"])
STRING_CLOSES = frozenset(["FSTRING_END", "TSTRING_END"])


def _literals(toks, src):
    """(type, text, start, end) for each comment and whole string literal."""
    lines, opened = src.split("\n"), []
    for tok in toks:
        name = tokenize.tok_name.get(tok.type, "")
        if name in STRING_OPENS:
            opened.append(tok.start)
        elif name in STRING_CLOSES and opened:
            start = opened.pop()
            if not opened:
                (l0, c0), (l1, c1) = start, tok.end
                body = "\n".join(lines[l0 - 1 : l1])
                cut = len(body) - (len(lines[l1 - 1]) - c1)
                yield tokenize.STRING, body[c0:cut], start, tok.end
        elif not opened and tok.type in (tokenize.COMMENT, tokenize.STRING):
            yield tok.type, tok.string, tok.start, tok.end


def py_text_spans(src):
    """line -> [(col0, col1, is_text)] for comments and string literals. A string
    that is exactly one identifier (`os.getenv("ATOM_X")`, a dict key) is code."""
    spans = collections.defaultdict(list)
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    for kind, text, (l0, c0), (l1, c1) in _literals(toks, src):
        ident = re.fullmatch(r"[rbuRBUfFtT]*(['\"]{1,3})[\w.-]*\1", text)
        is_text = kind == tokenize.COMMENT or not ident
        for ln in range(l0, l1 + 1):
            start, end = c0 if ln == l0 else 0, c1 if ln == l1 else 10**6
            spans[ln].append((start, end, is_text))
    return spans


def code_part(reader, path, line, text, rev):
    """A changed product-code line with its comments and prose strings blanked, or
    None when its file does not tokenize. A docstring line reading "... or the
    fused path" is prose, not a condition (ATOM#2610's qwen38 config docstring)."""
    if path.endswith(".py"):
        spans = reader.py_spans(path, rev)
        if spans is None:
            return None
        chars = list(text)
        for c0, c1, is_text in spans.get(line, []):
            if is_text:
                chars[c0:c1] = " " * len(chars[c0:c1])
        return "".join(chars)
    if path.endswith(SLASH_COMMENT_EXT):
        return text.split("//")[0]
    return text.split("#")[0]


def _is_identifier(t):
    """An identifier, not an English word: `compacts` named a removed function and
    matched prose in four docs."""
    if t.startswith("--") or "_" in t.strip("_"):
        return True
    return re.search(r"[a-z][A-Z]|^[A-Z]", t) is not None


def _removed_names(path, text):
    """Names a removed product-code line defines. A flag counts where the line
    defines it -- the whole string literal (`add_argument("--x")`), not prose in a
    message: ATOM#3419 dropped "(launch with --disable-cuda-graph)", an SGLang flag
    that still exists."""
    names = [
        t
        for t in CLI_FLAG.findall(text)
        if re.search(rf"""["']{re.escape(t)}["']""", text)
    ]
    m = PY_DEF_NAME.match(text) if path.endswith(".py") else None
    names += [g for g in (m.groups() if m else ()) if g]
    if path.endswith(".rs"):
        names += RS_DEF_NAME.findall(text)
    return [t for t in names if _is_identifier(t)]


def _changed_side(f):
    """(line, text, rev) for every changed line: added at the head, removed at the
    merge base (where its line number and its tokens are)."""
    return [(ln, t, "head") for ln, t in f["add"]] + [
        (ln, t, "mbase") for ln, t in f["del_old"]
    ]


def stale_tokens(diff_text, reader):
    """token -> (kind, changed path, line).

    "changed": an env var whose envs.py entry or docs row the diff edits. "gated":
    one a changed condition in product code reads -- directly, or through an
    attribute bound from it (ATOM#3721 gated on `markov.fused_sample`, which
    dspark_draft.py binds from ATOM_DSPARK_FUSED_MARKOV_SAMPLE). "removed": a def,
    constant, field or --flag on a removed line no added line keeps."""
    dl = diff_lines(diff_text)
    added_all = "\n".join(t for f in dl.values() for _, t in f["add"])
    toks, attrs = {}, {}
    for path, f in dl.items():
        if path.startswith(".claude/"):
            continue
        definition = path in ENV_HOMES
        gate = (
            path.startswith("atom/")
            and not TEST_PATH.search(path)
            and not path.endswith(TEXT_EXT)
        )
        for ln, text, side in _changed_side(f):
            if definition:
                # The entry or row's OWN variable, not every name its prose mentions.
                for m in ENV_DEFINED.finditer(text):
                    t = m.group(1) or m.group(2)
                    if toks.get(t, ("",))[0] != "changed":
                        toks[t] = ("changed", path, ln)
                continue
            if not gate:
                continue
            rev = reader.head if side == "head" else reader.mbase
            code = code_part(reader, path, ln, text, rev)
            if code is None or not CONDITION.search(code):
                continue
            for t in ENV_NAME.findall(code):
                toks.setdefault(t, ("gated", path, ln))
            for a in re.findall(r"\.([a-z]\w*_\w+)\b(?!\s*\()", code):
                if len(a) >= 6:
                    attrs.setdefault(a, (path, ln))
        # Removed names count from product code only: a flag dropped from a CI matrix
        # or a helper dropped from a test names nothing a user reads about.
        if not gate:
            continue
        # A deleted file has no head side (its removals sit at line 0): cite the line
        # it had.
        for (ln, text), (old_ln, _) in zip(f["del"], f["del_old"]):
            for t in _removed_names(path, text):
                if not re.search(rf"(?<![\w-]){re.escape(t)}(?![\w-])", added_all):
                    toks.setdefault(t, ("removed", path, ln or old_ln))
    _bound_attrs(reader, attrs, toks)
    return toks


def _bound_attrs(reader, attrs, toks):
    """Env vars bound to an attribute a changed condition reads (`x.a = ...ATOM_Y`)."""
    if not attrs:
        return
    alt = "|".join(re.escape(a) for a in sorted(attrs)[:200])
    rx = rf"\.({alt})\s*=[^=].*\bATOM_[A-Z0-9_]{{3,}}"
    out = grep(reader.root, "-h", "-E", "-e", rx, reader.head, "--", "*.py")
    for ln in out.splitlines():
        m = re.search(rf"\.({alt})\s*=", ln)
        for t in ENV_NAME.findall(ln) if m else ():
            toks.setdefault(t, ("gated",) + attrs[m.group(1)])


def occurrence_kind(reader, path, line, line_text, col):
    """'text' | 'code' | None (a file type this does not read, or one that did not
    tokenize -- recorded, so the artifact says PARTIAL)."""
    if path.endswith(TEXT_EXT):
        return "text"
    if path.endswith(".py"):
        spans = reader.py_spans(path)
        if spans is None:
            return None
        for c0, c1, is_text in spans.get(line, []):
            if c0 <= col < c1:
                return "text" if is_text else "code"
        return "code"
    if path.endswith(SLASH_COMMENT_EXT):
        pre = line_text[:col]
        comment = "//" in pre or pre.lstrip().startswith(("*", "/*"))
        return "text" if comment else "code"
    if path.endswith(HASH_COMMENT_EXT):
        return "text" if "#" in line_text[:col] else "code"
    return None


def registry_comment(reader, path, line, hunks):
    """The comment block right above an envs.py entry: it describes the variable
    without naming it (ATOM#3907's ATOM_PD_FAILED_WRITE_HOLD_S), so a grep misses it."""
    lines = reader.text(path).split("\n")
    i = line - 2
    while i >= 0 and lines[i].strip().startswith("#"):
        i -= 1
    first = i + 2
    if first >= line or any(a <= n <= b for n in range(first, line) for a, b in hunks):
        return []
    # A section banner (`# --- EPLB ---`) is not the entry's description.
    while first < line and re.match(r"\s*#\s*-{2,}.*-{2,}\s*$", lines[first - 1]):
        first += 1
    if first >= line:
        return []
    text = " ".join(x.strip().lstrip("#").strip() for x in lines[first - 1 : line - 1])
    return [(path, first, "# " + text)]


MODEL_ALIASES = {
    "minimax": r"minimax|\bm3(?:\.1)?\b",
    "kimi": r"kimi|\bk3(?:\.1)?\b",
    "deepseek": r"deepseek|\bv3(?:\.2)?\b|\bv4(?:\.1)?\b|\bdsv\d",
    "qwen": r"qwen",
    "glm": r"\bglm",
    "gpt_oss": r"gpt[-_ ]?oss",
    "llama": r"llama",
    "mimo": r"mimo",
    "mistral": r"mistral|mixtral",
}
# A model named as an example or as where something was measured scopes nothing:
# "SwiGLU models (GPT-OSS)" (ATOM#3091), "e.g. Kimi-K3 at mtp_k=2" (ATOM#2610).
NOT_SCOPE = re.compile(
    r"\((?:[^()]|\([^()]*\))*\)"
    r"|\b(?:e\.g\.|such as|for example|for instance|like)\s[^.;:]*"
    r"|\b(?:measured|benchmarked|tested|validated|verified|seen)\s+(?:on|with)\s[^.;]*",
    re.IGNORECASE,
)


def _definition_text(reader, hits):
    """The variable's registry comment block (down to its entry) and docs row."""
    canon = []
    for hpath, hline, _ in hits:
        if hpath in ENV_HOMES:
            lines = reader.text(hpath).split("\n")
            j = hline - 1
            while j < len(lines) and lines[j].strip().startswith("#"):
                j += 1  # a registry comment block runs down to its entry
            canon.append(" ".join(lines[hline - 1 : j + 1]))
    return " ".join(canon).lower()


def doc_omits_family(reader, path, hits):
    """For a variable a changed condition reads: its own description scopes it to
    models, and the changed file's model is not among them. ATOM#3721: the row for
    ATOM_DSPARK_FUSED_MARKOV_SAMPLE covered Kimi-K3 and DeepSeek-V4; the PR gated
    MiniMax-M3.1 on it. A generic variable's row names no model, and a new condition
    on it falsifies nothing -- measured on main, most conditions a diff adds."""
    fam = next((f for f in MODEL_ALIASES if f in path.lower()), None)
    if fam is None:
        return False
    full = _definition_text(reader, hits)
    # Mentioned anywhere, even in passing ("~189 GiB for V4.1-Flash"), the model is
    # not one the text is silent about.
    if re.search(MODEL_ALIASES[fam], full):
        return False
    text = NOT_SCOPE.sub(" ", full)
    # A row naming a model as an exception to a rule it states for every model
    # (ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD, ATOM#3587) scopes nothing to that model.
    if re.search(r"\b(?:every|any|all)\s+(?:other\s+)?models?\b", text):
        return False
    return any(re.search(rx, text) for rx in MODEL_ALIASES.values())


def _fenced_lines(reader, path):
    fenced, inside = set(), False
    for i, ln in enumerate(reader.text(path).split("\n"), 1):
        if ln.lstrip().startswith(("```", "~~~")):
            inside = not inside
            fenced.add(i)
        elif inside:
            fenced.add(i)
    return fenced


def user_text(reader, path, line, text, kind, md_cache, tok):
    """Whether a text hit is prose a reader takes as a claim. A removed name is stale
    wherever it is written; a changed variable's mention is read only in docs,
    recipes and product comments, and not as a shell line (`export ATOM_X=1`)."""
    if kind == "removed":
        return True
    if NOT_USER_TEXT.search(path) or TEST_PATH.search(path):
        return False
    if path.endswith(TEXT_EXT):
        if path not in md_cache:
            md_cache[path] = _fenced_lines(reader, path)
        if line in md_cache[path]:
            return False
        if re.match(r"\s*(?:export\s+|unset\s+|\$\s|[A-Z][A-Z0-9_]+=)", text):
            return False
        if not re.search(rf"\b{re.escape(tok)}\b(?!=)", text):
            return False  # only ever `ATOM_X=1` here: a setting in a table, not a claim
    return True


def env_def_edits(diff_text):
    """token -> {"old": text, "new": text}: what the diff removes from and adds to a
    variable's own definition -- its docs row, and its envs.py entry with the
    comment block right above it."""
    edits = collections.defaultdict(lambda: {"old": [], "new": []})
    for path, f in diff_lines(diff_text).items():
        if path not in ENV_HOMES:
            continue
        # Each side in diff order, numbered on its own side: a deleted run shares one
        # head-side number, and sorting it by that number sorted it by text, which
        # put `"ATOM_X": ...` (`"` < `#`) above its own comment block.
        for side, rows in (("old", f["del_old"]), ("new", f["add"])):
            for i, (_, text) in enumerate(rows):
                defined = {m.group(1) or m.group(2) for m in ENV_DEFINED.finditer(text)}
                for tok in defined:
                    block, j = [text], i
                    # An entry's comment block: contiguous changed `#` lines right
                    # above it.
                    while (
                        path.endswith(".py")
                        and j > 0
                        and rows[j - 1][0] == rows[j][0] - 1
                        and rows[j - 1][1].strip().startswith("#")
                    ):
                        j -= 1
                        block.insert(0, rows[j][1])
                    edits[tok][side].append(" ".join(block))
    return {
        t: {"old": " ".join(e["old"]), "new": " ".join(e["new"])}
        for t, e in edits.items()
    }


# A term a reader can only take as a precise claim: an identifier, a path, a
# number-bearing name (`max_num_batched_tokens`, `DeepSeek-V4.1`) -- not a word.
CLAIM_TERM = re.compile(r"[A-Za-z_][\w\-]*(?:[./][\w\-]+)*")
RESTRICTS = re.compile(
    r"\b(?:unless|except|only (?:when|if|with)|skip(?:s|ped)?|no longer|"
    r"ignor(?:e|es|ed)|refus(?:e|es|ed)|does not apply)\b",
    re.IGNORECASE,
)
# A limit a definition states, which a PR that lifts it deletes: "PAGE path only".
LIMITS = re.compile(
    r"\b[\w-]+\s+only\b|\bonly\s+(?:on|in|for|with|when|if)\s+[\w-]+|"
    r"\bnot\s+supported\b|\bunsupported\b",
    re.IGNORECASE,
)
STOP_STEMS = frozenset(
    [
        "this",
        "that",
        "with",
        "when",
        "only",
        "every",
        "which",
        "from",
        "into",
        "than",
        "then",
        "their",
        "there",
        "have",
        "will",
        "also",
        "does",
        "each",
        "such",
        "some",
        "other",
        "befor",
        "after",
        "long",
        "unless",
        "until",
        "while",
        "where",
        "what",
        "them",
        "they",
        "both",
        "same",
        "once",
        "valu",
        "default",
    ]
)


def claim_terms(text, tok):
    out = set()
    for t in CLAIM_TERM.findall(text or ""):
        t = t.strip(".-/")
        if t != tok and len(t) >= 4 and ("_" in t or re.search(r"\d|[a-z][A-Z]", t)):
            out.add(t)
    return out


def stems(text):
    out = set()
    for w in re.findall(r"[a-z]+", (text or "").lower()):
        for suf in ("ing", "ed", "es", "s", "e"):
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                w = w[: -len(suf)]
                break
        if len(w) >= 4 and w not in STOP_STEMS:
            out.add(w)
    return out


def norm_default(v):
    words = (v or "").strip().strip("`'\"").split()
    v = words[0].strip("`'\",;.()").lower() if words else ""
    table = {"1": "on", "true": "on", "on": "on", "0": "off", "false": "off"}
    table.update({"off": "off", "opt-in": "off"})
    return table.get(v, v)


def default_of(text, tok):
    """A definition's default, normalised: the envs.py getenv literal or the docs
    row's default cell (the first cell after the name that is not a type)."""
    m = re.search(rf'"{re.escape(tok)}"\s*,\s*(?:"([^"]*)"|(-?[\d.]+))', text or "")
    if m:
        return norm_default(m.group(1) if m.group(1) is not None else m.group(2))
    m = re.match(rf"\s*\|\s*\*{{0,2}}`?{re.escape(tok)}\b[^|]*\|(.*)", text or "")
    for cell in m.group(1).split("|")[:2] if m else ():
        cell = cell.strip()
        if cell and cell.lower() not in ("bool", "int", "str", "float", "string"):
            return norm_default(cell)
    return None


def stated_defaults(text):
    """The defaults a line states: `on by default`, `defaults to 1024`, `(default
    2048 MiB)`, `unset: 4`, `opt-in`."""
    vals = set()
    rx = (
        r"`?([\w.\-]+)`?\s+by\s+default|\bdefaults?\s*(?:is|to|=|:|of)?\s*"
        r"`?([\w.\-]+)|\bunset:\s*`?([\w.\-]+)|\b(opt-in)\b"
    )
    for m in re.finditer(rx, text, re.IGNORECASE):
        vals.add(norm_default(next(g for g in m.groups() if g)))
    return vals - {""}


def _flat(s):
    return " ".join((s or "").lower().split())


def _def_half_claim(text, edit):
    """`qualified` / `widened`: the variable's other definition half still states,
    without exception, what the PR qualifies in this half, or a limit it lifts."""
    old_sents = set(re.split(r"(?<=[.;])\s+", edit["old"]))
    for s in re.split(r"(?<=[.;])\s+", edit["new"]):
        if s in old_sents or not RESTRICTS.search(s):
            continue
        if len(stems(s) & stems(text)) >= 4:
            return "qualified"
    for m in LIMITS.finditer(edit["old"]):
        limit = _flat(m.group(0))
        if limit not in _flat(edit["new"]) and limit in _flat(text):
            return "widened"
    return None


def stale_claim(tok, kind, text, is_def_half, edit):
    """Why a hit is a claim the PR made false, or None (a mention).

    removed   -- names a def or flag the PR deletes (and no code at head uses it).
    model     -- the variable's own description scopes it to models that exclude
                 the one a changed condition now gates (ATOM#3721).
    default   -- states the default the PR changed away from.
    replaced  -- repeats a precise term the PR removed from the variable's own
                 definition (ATOM#2037: `max_num_batched_tokens` -> `prefill_budget`).
    qualified -- the other definition half restates a claim the PR qualified with an
                 exception in this half (ATOM#3907).
    widened   -- the other definition half still states a limit the PR deleted from
                 this half (ATOM#3225: "PAGE checkpoint path only").
    The last two read only the variable's own registry comment and docs row."""
    if kind == "removed":
        return "removed"
    if kind == "gated":
        return "model" if is_def_half else None
    if not edit:
        return None
    old_d, new_d = default_of(edit["old"], tok), default_of(edit["new"], tok)
    if old_d and new_d and old_d != new_d and old_d in stated_defaults(text):
        return "default"
    gone = claim_terms(edit["old"], tok) - claim_terms(edit["new"], tok)
    if any(re.search(rf"(?<![\w.-]){re.escape(g)}(?![\w-])", text) for g in gone):
        return "replaced"
    return _def_half_claim(text, edit) if is_def_half else None


def grep_names(reader, names):
    """path -> [(line, text)] for every line at head naming one of `names`."""
    hits = collections.defaultdict(list)
    for i in range(0, len(names), 100):
        args = ["-n", "-I", "-w", "-F"]
        for t in names[i : i + 100]:
            args += ["-e", t]
        args += [reader.head, "--", ".", ":(exclude).claude/skills/review-pr/"]
        out = grep(reader.root, *args)
        for ln in out.splitlines():
            parts = ln.split(":", 3)
            if len(parts) == 4 and parts[2].isdigit():
                hits[parts[1]].append((int(parts[2]), parts[3]))
    return hits


def _rank(h):
    """The registry comment and the env-var docs row are where behaviour is
    promised: read them first, then other docs, then comments elsewhere."""
    if h[0].endswith("utils/envs.py"):
        where = 0
    elif h[0] == "docs/environment_variables.md":
        where = 1
    else:
        where = 2 if h[0].endswith(TEXT_EXT) else 3
    return (h[3] is None, where)


def _first_token(names, text):
    """(token, column) of the first of `names` the line names as a whole word."""
    for t in names:
        m = re.search(rf"(?<![\w-]){re.escape(t)}(?![\w-])", text)
        if m:
            return t, m.start()
    return None, 0


def _collect(reader, toks, hunks):
    """(token -> [(path, line, text, is_own_def_half)], tokens code at head uses)."""
    names = sorted(toks)
    found, md_cache, code_use = collections.defaultdict(list), {}, set()
    for path, rows in sorted(grep_names(reader, names).items()):
        hk = hunks.get(path, ())
        for line, text in rows:
            t, col = _first_token(names, text)
            kind = occurrence_kind(reader, path, line, text, col) if t else None
            if kind == "code":
                code_use.add(t)
                if path.endswith("utils/envs.py") and f'"{t}"' in text:
                    above = registry_comment(reader, path, line, hk)
                    found[t] += [h + (True,) for h in above]
                continue
            if kind != "text" or any(a <= line <= b for a, b in hk):
                continue
            if user_text(reader, path, line, text, toks[t][0], md_cache, t):
                row = ENV_DEFINED.search(text) if path in ENV_HOMES else None
                own = bool(row and row.group(2) == t)
                found[t].append((path, line, text.strip(), own))
    return found, code_use


def stale_text(diff_text, reader, cap_per_token=8, cap_total=40, cap_mentions=10):
    """[(token, kind, (path, line), [(hit_path, hit_line, text, why)])], each token's
    claims (why set) first. why None is a mention."""
    toks = stale_tokens(diff_text, reader)
    edits = env_def_edits(diff_text)
    # A variable this diff introduces (its definition only on added lines) has no
    # earlier meaning for any line to keep (ATOM#3866's ATOM_PD_SEND_PROCESS).
    toks = {
        t: v
        for t, v in toks.items()
        if not (v[0] == "changed" and t in edits and not edits[t]["old"])
    }
    if not toks:
        return []
    hunks = {p: f["hunks"] for p, f in diff_lines(diff_text).items()}
    found, code_use = _collect(reader, toks, hunks)
    out = []
    for t in sorted(toks):
        kind, path, line = toks[t]
        if not found.get(t) or (kind == "removed" and t in code_use):
            continue
        if kind == "gated" and not doc_omits_family(
            reader, path, [h[:3] for h in found[t]]
        ):
            continue
        hits_t = []
        for hp, hl, ht, own in dict.fromkeys(found[t]):
            why = stale_claim(t, kind, ht, own, edits.get(t))
            if why == "removed" and _host_symbol(hp, path):
                why = None
            hits_t.append((hp, hl, ht, why))
        out.append((t, kind, (path, line), sorted(hits_t, key=_rank)[:cap_per_token]))
    return _budget(out, cap_total, cap_mentions)


def _host_symbol(hit_path, def_path):
    """A plugin comment naming a def ATOM removed outside the plugin most plausibly
    names the host framework's own symbol (ATOM#3136: vLLM's split_attn_metadata)."""
    return hit_path.startswith(PLUGIN_DIR) and not def_path.startswith(PLUGIN_DIR)


def _budget(out, claims, mentions):
    """Claims first across tokens too, then mentions, each under its own budget."""
    out.sort(key=lambda r: not any(h[3] for h in r[3]))
    trimmed = []
    for tok, kind, anchor, hs in out:
        keep = []
        for h in hs:
            if h[3] and claims > 0:
                keep.append(h)
                claims -= 1
            elif not h[3] and mentions > 0:
                keep.append(h)
                mentions -= 1
        if keep:
            trimmed.append((tok, kind, anchor, keep))
    return trimmed


STALE_WHY = {
    "removed": "which this PR removes or renames ({c}) and no code at head still uses",
    "model": "which a condition this PR changes now reads ({c}) for a model this "
    "text, the variable's own description, does not name",
    "default": "and states the default this PR changes ({c})",
    "replaced": "and repeats a term this PR removed from the variable's own "
    "definition ({c})",
    "qualified": "in the variable's own description, which still states without "
    "exception what this PR qualifies with one in its other half ({c})",
    "widened": "in the variable's own description, which still states a limit this "
    "PR lifts in its other half ({c})",
}


def render(rows, unparsed=()):
    claims = [(t, c, h) for t, _, c, hs in rows for h in hs if h[3]]
    mentions = [(t, c, h) for t, _, c, hs in rows for h in hs if not h[3]]
    out = []
    if unparsed:
        names = sorted(unparsed)
        out.append(
            f"PARTIAL -- {len(names)} Python file(s) did not tokenize, so text in them "
            f"was not read ({', '.join(names[:5])})"
        )
    elif not claims:
        out.append(
            "NO OUT-OF-DIFF TEXT: no comment, docstring or doc outside the changed "
            "hunks names a name/flag this diff removes, or restates what it changes "
            "about an env var's default, terms or exceptions"
        )
    for tok, (cpath, cline), (hpath, hline, text, why) in claims:
        out.append(
            f"STALE-TEXT: {hpath}:{hline} (not in this diff) names {tok}, "
            + STALE_WHY[why].format(c=f"{cpath}:{cline}")
        )
        out.append(f"  | {text[:110]}")
    if claims:
        out.append(
            "Read each line against the new code. Cite the changed file:line too, so "
            "the finding is anchored in this PR."
        )
    if mentions:
        out.append(
            "Mentions (not derived; read them for a 📝 only): lines outside the diff "
            "that name what this PR changes, with nothing above showing them false -- "
            "usually still true."
        )
    for tok, (cpath, cline), (hpath, hline, text, _) in mentions:
        anchor = f"({cpath}:{cline})"
        out.append(f"MENTION: {hpath}:{hline} names {tok} {anchor} | {text[:90]}")
    return "\n".join(out) + "\n"


def cli(mode, args):
    """`staletext <diff> <git-root> <base-sha> <head-sha>`. A failure it can name
    (missing objects, an unreadable diff, a missing argument) is the artifact's
    `NOT RUN` line; anything else exits non-zero, which fetch.sh's forensic()
    also writes as `NOT RUN` before it carries on to derive rules."""
    try:
        diff_path, root, base, head = args[:4]
        with open(diff_path, errors="replace") as fh:
            diff_text = fh.read()
        require_commits(root, base=base, head=head)
        reader = Reader(root, merge_base(root, base, head), head)
        text = render(stale_text(diff_text, reader), reader.unparsed)
    except (NotRun, OSError, ValueError) as exc:
        text = not_run("text outside the diff", exc)
    print(text, end="")
    return 0
