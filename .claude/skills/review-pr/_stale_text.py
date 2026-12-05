# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""S1 (`triage.py staletext`): comments, docstrings and docs OUTSIDE the diff's hunks
that the diff makes false.

Step 6 check 3 reads text the diff adds; this reads the rest of the head tree for
lines that name what the diff changed. A STALE-TEXT line is a claim the diff shows
false (it alone derives S1); a MENTION line names a variable whose handling changed
with nothing shown false (on main, 37 of 44 such fires were still true).

The artifact's first line is its status: `not-run -- <cause>` when an object or git
grep fails, `partial -- <cause>` when a Python file it had to read does not parse,
else `complete`. ATOM-only code, linted.
"""

import collections
import re

from _diff import parse_diff
from _env_claims import (
    ENV_DEFINED,
    ENV_HOMES,
    doc_omits_family,
    env_def_edits,
    stale_claim,
)
from _gitobj import NotRun, blob, grep, is_product_path, not_run, pr_merge_base
from _py_source import cli_flags, code_only, kind_at, parse, py_text_spans
from triage import TEST_PATH

ENV_NAME = re.compile(r"\bATOM_[A-Z0-9_]{3,}\b")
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
# Changed-variable hits are read only where a user reads behaviour: docs, recipes, the
# product code's comments and docstrings -- not tests, tooling or CI.
NOT_USER_TEXT = re.compile(r"^(?:atomrl/|\.github/|tools/|scripts/)")
# The vLLM / SGLang plugins describe their host framework's symbols: a comment there
# naming `split_attn_metadata` after ATOM removed its own (ATOM#3136) means vLLM's.
PLUGIN_DIR = "atom/plugin/"


class Reader:
    """Head and merge-base blobs, what their Python says, and what did not parse."""

    def __init__(self, root, mbase, head):
        self.root, self.mbase, self.head = root, mbase, head
        self.spans, self.flags_at = {}, {}
        self.unparsed = set()

    def text(self, path, rev=None):
        return blob(self.root, rev or self.head, path) or ""

    def py_spans(self, path, rev=None):
        """line -> [(col0, col1, is_text)] of `path` at `rev`, or None (recorded as
        unparsed) when it does not parse."""
        key = (rev or self.head, path)
        if key not in self.spans:
            self.spans[key] = py_text_spans(self.text(path, rev))
            if self.spans[key] is None:
                self.unparsed.add(path)
        return self.spans[key]

    def flags(self, path, rev=None):
        """flag -> line of each `--flag` the file's add_argument calls register."""
        key = (rev or self.head, path)
        if key not in self.flags_at:
            tree = parse(self.text(path, rev))
            if tree is None:
                self.unparsed.add(path)
            self.flags_at[key] = cli_flags(tree) if tree is not None else {}
        return self.flags_at[key]


def is_product_source(path):
    """Where S1 reads changed conditions and removed names: product code under
    atom/, not its tests, not its docs."""
    return (
        is_product_path(path)
        and path.startswith("atom/")
        and not TEST_PATH.search(path)
        and not path.endswith(TEXT_EXT)
    )


def code_part(reader, path, line, text, rev):
    """A changed product-code line with its comments and prose strings blanked, or
    None when its file does not parse. A docstring line reading "... or the fused
    path" is prose, not a condition (ATOM#2610's qwen38 config docstring)."""
    if path.endswith(".py"):
        spans = reader.py_spans(path, rev)
        return None if spans is None else code_only(spans, line, text)
    if path.endswith(SLASH_COMMENT_EXT):
        return text.split("//")[0]
    return text.split("#")[0]


def _is_identifier(t):
    """An identifier, not an English word: `compacts` named a removed function and
    matched prose in four docs."""
    if "_" in t.strip("_"):
        return True
    return re.search(r"[a-z][A-Z]|^[A-Z]", t) is not None


def _removed_names(path, text):
    """Names a removed product-code line defines: a def, class, constant or field. A
    flag is not read off a line: `_removed_flags` asks the add_argument calls."""
    m = PY_DEF_NAME.match(text) if path.endswith(".py") else None
    names = [g for g in (m.groups() if m else ()) if g]
    if path.endswith(".rs"):
        names += RS_DEF_NAME.findall(text)
    return [t for t in names if _is_identifier(t)]


def _changed_side(fd, reader):
    """(path, line, rev, text, anchor) per changed line: an added one at the head, a
    removed one at the merge base under its old path (where its tokens are); anchor
    is the line a finding cites (`FileDiff.anchor`)."""
    added = [
        (fd.path, ln.new, reader.head, ln.text, fd.anchor(ln)) for ln in fd.of_kind("+")
    ]
    removed = [
        (fd.old_path, ln.old, reader.mbase, ln.text, fd.anchor(ln))
        for ln in fd.of_kind("-")
    ]
    return added + removed


def _defined_tokens(fd, reader, toks):
    """Kind "changed": the variable whose envs.py entry or docs row a line edits --
    the entry or row's OWN variable, not every name its prose mentions."""
    for _, _, _, text, at in _changed_side(fd, reader):
        for m in ENV_DEFINED.finditer(text):
            t = m.group(1) or m.group(2)
            if toks.get(t, ("",))[0] != "changed":
                toks[t] = ("changed", fd.path, at)


def _gated_tokens(fd, reader, toks, attrs):
    """Kind "gated": an env var a changed condition reads, and the attributes it
    reads."""
    for path, line, rev, text, at in _changed_side(fd, reader):
        code = code_part(reader, path, line, text, rev)
        if code is None or not CONDITION.search(code):
            continue
        for t in ENV_NAME.findall(code):
            toks.setdefault(t, ("gated", fd.path, at))
        for a in re.findall(r"\.([a-z]\w*_\w+)\b(?!\s*\()", code):
            if len(a) >= 6:
                attrs.setdefault(a, (fd.path, at))


def _removed_def_names(fd, added_all, toks):
    """Kind "removed": a def, constant or field a removed line defines and no added
    line keeps."""
    for ln in fd.of_kind("-"):
        for t in _removed_names(fd.path, ln.text):
            if not re.search(rf"(?<![\w-]){re.escape(t)}(?![\w-])", added_all):
                toks.setdefault(t, ("removed", fd.path, fd.anchor(ln)))


def _anchor_of_old_line(fd, line):
    """The line a finding cites for base line `line` of a changed file."""
    for ln in fd.lines:
        if ln.kind in "- " and ln.old == line:
            return fd.anchor(ln)
    return line


def _removed_flags(files, reader, toks):
    """Kind "removed": a `--flag` an add_argument call registers at the merge base
    and none in the diff's Python files registers at the head (a flag that moved to
    another file was added there, so it is still registered)."""
    sources = [
        fd for p, fd in files.items() if p.endswith(".py") and is_product_source(p)
    ]
    at_head = set()
    for fd in sources:
        if fd.status != "deleted":
            at_head |= set(reader.flags(fd.path))
    for fd in sources:
        if fd.status == "added":
            continue
        for flag, line in reader.flags(fd.old_path, reader.mbase).items():
            if flag not in at_head:
                at = _anchor_of_old_line(fd, line)
                toks.setdefault(flag, ("removed", fd.path, at))


def stale_tokens(files, reader):
    """token -> (kind, changed path, line), from `_diff.parse_diff`'s files.

    "changed": an env var whose envs.py entry or docs row the diff edits. "gated":
    one a changed condition in product code reads -- directly, or through an
    attribute bound from it (ATOM#3721 gated on `markov.fused_sample`, which
    dspark_draft.py binds from ATOM_DSPARK_FUSED_MARKOV_SAMPLE). "removed": a def,
    constant, field or --flag the diff removes and does not keep elsewhere."""
    added_all = "\n".join(ln.text for fd in files.values() for ln in fd.of_kind("+"))
    toks, attrs = {}, {}
    for path, fd in files.items():
        if path in ENV_HOMES:
            _defined_tokens(fd, reader, toks)
        elif is_product_source(path):
            _gated_tokens(fd, reader, toks, attrs)
        # Removed names count from product code only: a flag dropped from a CI matrix
        # or a helper dropped from a test names nothing a user reads about.
        if is_product_source(path):
            _removed_def_names(fd, added_all, toks)
    _removed_flags(files, reader, toks)
    _bound_attrs(reader, attrs, toks)
    return toks


def _bound_attrs(reader, attrs, toks):
    """Env vars bound to an attribute a changed condition reads (`x.a = ...ATOM_Y`)."""
    if not attrs:
        return
    alt = "|".join(re.escape(a) for a in sorted(attrs)[:200])
    rx = rf"\.({alt})\s*=[^=].*\bATOM_[A-Z0-9_]{{3,}}"
    out = grep(reader.root, reader.head, "-h", "-E", "-e", rx, paths=("*.py",))
    for ln in out.splitlines():
        m = re.search(rf"\.({alt})\s*=", ln)
        for t in ENV_NAME.findall(ln) if m else ():
            toks.setdefault(t, ("gated",) + attrs[m.group(1)])


def occurrence_kind(reader, path, line, line_text, col):
    """'text' | 'code' | None (a file type this does not read, or one that did not
    parse -- recorded, so the artifact says partial)."""
    if path.endswith(TEXT_EXT):
        return "text"
    if path.endswith(".py"):
        spans = reader.py_spans(path)
        return None if spans is None else kind_at(spans, line, col)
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


def grep_names(reader, names):
    """path -> [(line, text)] for every line at head naming one of `names`."""
    hits = collections.defaultdict(list)
    for i in range(0, len(names), 100):
        args = ["-n", "-I", "-w", "-F"]
        for t in names[i : i + 100]:
            args += ["-e", t]
        out = grep(reader.root, reader.head, *args)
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
    files = parse_diff(diff_text)
    toks = stale_tokens(files, reader)
    edits = env_def_edits(files)
    # A variable this diff introduces (its definition only on added lines) has no
    # earlier meaning for any line to keep (ATOM#3866's ATOM_PD_SEND_PROCESS).
    toks = {
        t: v
        for t, v in toks.items()
        if not (v[0] == "changed" and t in edits and not edits[t]["old"])
    }
    if not toks:
        return []
    hunks = {p: fd.new_ranges() for p, fd in files.items()}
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
    if unparsed:
        names = sorted(unparsed)
        status = (
            f"STATUS: partial -- {len(names)} Python file(s) did not parse, so text "
            f"in them was not read ({', '.join(names[:5])})"
        )
    else:
        status = "STATUS: complete"
    out = [status]
    if not unparsed and not claims:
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
    """`staletext <diff> <git-root> <pr-base-sha> <head-sha>`, the PR's base being the
    commit GitHub diffs it against (pr_meta.json's baseRefOid). A failure it can name
    (missing objects, an unreadable diff, a missing argument) is the artifact's
    `not-run` status; anything else exits non-zero, which fetch.sh's forensic() also
    writes as `not-run` before it carries on to derive rules."""
    try:
        diff_path, root, pr_base, head = args[:4]
        with open(diff_path, errors="replace") as fh:
            diff_text = fh.read()
        reader = Reader(root, pr_merge_base(root, pr_base, head), head)
        text = render(stale_text(diff_text, reader), reader.unparsed)
    except (NotRun, OSError, ValueError) as exc:
        text = not_run("text outside the diff", exc)
    print(text, end="")
    return 0
