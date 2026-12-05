# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""S1's claims about an env var (`_stale_text.py`): what the diff changed in the
variable's own definition -- its envs.py entry with the comment block above it, and
its docs row -- and whether a line outside the diff still states what that change
made false (a default, a term, an exception, a limit, the models it covers).
ATOM-only code, linted.
"""

import collections
import re

ENV_HOMES = ("atom/utils/envs.py", "docs/environment_variables.md")
# An envs.py entry's key / getenv name, or a docs table row's own (first-cell) variable.
ENV_DEFINED = re.compile(
    r'"(ATOM_[A-Z0-9_]{3,})"\s*[:,)]|^\|\s*\*{0,2}`?(?=ATOM_)(ATOM_[A-Z0-9_]{3,})'
)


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


def _entry_blocks(path, rows):
    """(variable, its entry with the contiguous `#` comment lines right above it) for
    each entry among one side's changed rows, `rows` being (line, text) in diff order
    and numbered on that side."""
    for i, (_, text) in enumerate(rows):
        for tok in {m.group(1) or m.group(2) for m in ENV_DEFINED.finditer(text)}:
            block, j = [text], i
            while (
                path.endswith(".py")
                and j > 0
                and rows[j - 1][0] == rows[j][0] - 1
                and rows[j - 1][1].strip().startswith("#")
            ):
                j -= 1
                block.insert(0, rows[j][1])
            yield tok, " ".join(block)


def env_def_edits(files):
    """token -> {"old": text, "new": text}: what the diff (`_diff.parse_diff`'s
    files) removes from and adds to a variable's own definition -- its docs row, and
    its envs.py entry with the comment block right above it."""
    edits = collections.defaultdict(lambda: {"old": [], "new": []})
    for path, fd in files.items():
        if path not in ENV_HOMES:
            continue
        sides = (("old", fd.of_kind("-"), "old"), ("new", fd.of_kind("+"), "new"))
        for side, lines, number in sides:
            rows = [(getattr(ln, number), ln.text) for ln in lines]
            for tok, block in _entry_blocks(path, rows):
                edits[tok][side].append(block)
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
