# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The prompt, near-duplicate groups and the similar solved tickets quoted in a prompt."""

from __future__ import annotations

import itertools
import re
from collections import Counter, defaultdict

LOGS = "log findings (error lines and codes read from the attached logs)"
FILED = "--- ticket as filed ---\n"
MAX_ITEM, MAX_ALL, MAX_LOGS = 6000, 16000, 4000
TEMPLATE = """You are triaging a firmware bug report at the moment it was filed. \
Decide which component team owns the fix.

Candidate components (choose only from these): {candidates}
Jira project at filing time: {project}
What each component covers:
{covers}
{similar}
Symptom (first report):
{title}

Evidence available at filing time:
{evidence}{tail}"""
TAIL = """

Answer with one JSON object and nothing else:
{"ranking": ["<most likely component>", "<second>", "..."], \
"confidence": "high|medium|low", \
"evidence": ["<exact line copied from the evidence above>", "..."], \
"reason": "<one or two sentences>"}
Quote evidence only by copying it exactly from the input above."""
SIMILAR = (
    "Tickets that were already resolved when this one was filed and have the most similar text "
    "(their cause may be different), as [project] component that owned the fix: "
    "start of the report:"
)
QUOTE = 300


def evidence(text, logs=""):
    """The ticket text and, when there are any, lines read from its logs, each cut to length."""
    out, used = [], 0
    items = [("ticket as filed", text)] + ([(LOGS, logs[:MAX_LOGS])] if logs else [])
    for n, (name, body) in enumerate(items):
        if len(body) > MAX_ITEM:
            left = len(body) - MAX_ITEM
            body = f"{body[:MAX_ITEM]}\n[... {left} more characters cut]"
        block = f"--- {name} ---\n{body}"
        if used + len(block) > MAX_ALL:
            out.append(f"[... {len(items) - n} more evidence items cut]")
            break
        out.append(block)
        used += len(block)
    return "\n".join(out)


def prompt(row, covers):
    """``row``: project, title, evidence, similar; ``covers``: {candidate team: one sentence}."""
    lines = "".join(f"\n{s}" for s in row["similar"])
    return TEMPLATE.format(
        candidates=", ".join(covers),
        project=row["project"],
        covers="\n".join(f"- {t}: {text}" for t, text in covers.items()),
        similar=f"{SIMILAR}{lines}\n" if lines else "",
        title=row["title"] or "(none)",
        evidence=row["evidence"],
        tail=TAIL,
    )


def body(row):
    """What two tickets are compared by, and what is quoted from a solved one."""
    return row["evidence"].split(FILED, 1)[1] + TAIL


def quote(row):
    """One line about a solved ticket.

    A short ticket runs on into the answer form (``body``). The original models were trained on
    that text, so it stays.
    """
    skip = ("Symptom (first report):", "Evidence available at filing time:")
    skip += ("Answer with one JSON object and nothing else:",)
    keep = [x for x in body(row).split("\n") if x.strip() not in skip]
    t = re.sub(r"\s+", " ", " ".join(keep)).strip()
    if len(t) > QUOTE:
        t = t[:QUOTE].rsplit(" ", 1)[0] + " ..."
    return f"- [{row['project']}] {' / '.join(row['teams'])}: {t}"


# ---- near duplicates -------------------------------------------------------------------------


def shingles(text, n=5):
    w = re.findall(r"[a-z0-9_]+", text.lower())
    return {" ".join(w[i : i + n]) for i in range(max(1, len(w) - n + 1))}


class Near:
    """Finds the earlier texts that share at least half of their five-word runs with a new one."""

    def __init__(self, least=0.5):
        self.least, self.size, self.at = least, {}, defaultdict(list)

    def add(self, key, text):
        s = shingles(text)
        self.size[key] = len(s)
        for x in s:
            self.at[x].append(key)

    def find(self, text):
        s = shingles(text)
        n = Counter(k for x in s for k in self.at.get(x, ()))
        return {
            k for k, c in n.items() if c / (len(s) + self.size[k] - c) >= self.least
        }


def joined(keys, pairs):
    """{key: name of its group}: keys connected through ``pairs`` share a group."""
    up = {k: k for k in keys}

    def top(k):
        while up[k] != k:
            up[k] = up[up[k]]
            k = up[k]
        return k

    for a, b in pairs:
        if a in up and b in up:
            a, b = sorted((top(a), top(b)))
            up[b] = a
    return {k: top(k) for k in keys}


# ---- similar solved tickets --------------------------------------------------------------------


def words(text):
    w = re.findall(
        r"[a-z][a-z0-9_]{1,}|[0-9]+[a-z]+[0-9a-z]*", text.lower().replace("-", " ")
    )
    return set(w) | {f"{a}_{b}" for a, b in itertools.pairwise(w)}


def most_similar(rows, usable, new=None, k=5):
    """For each row the up to ``k`` most similar rows (by index) that were already solved.

    ``new``: other rows to answer for instead; the words are still weighted by ``rows``.

    Similarity is the cosine of tf-idf weighted words and word pairs. A row is never given itself,
    one of its own group, one that was solved after it was filed, or one not in ``usable``.
    """
    import numpy as np
    import scipy.sparse as sp

    bags = [words(body(r)) for r in rows]
    n, df = len(bags), Counter(w for b in bags for w in b)
    at = sorted(w for w, c in df.items() if 2 <= c <= 0.3 * n)
    at = {w: i for i, w in enumerate(at)}

    def matrix(bags):
        ptr, col, val = [0], [], []
        for b in bags:
            known = sorted(w for w in b if w in at)
            z = np.array([np.log(n / df[w]) for w in known])
            col += [at[w] for w in known]
            val += list(z / (np.linalg.norm(z) or 1)) if known else []
            ptr.append(len(col))
        return sp.csr_matrix((val, col, ptr), shape=(len(bags), len(at)))

    m = matrix(bags)
    ask = rows if new is None else new
    other = m if new is None else matrix([words(body(r)) for r in new])
    near = np.asarray((other @ m.T).todense())
    out = []
    for i, r in enumerate(ask):
        got = []
        for j in np.argsort(-near[i], kind="stable"):
            if near[i, j] <= 0 or len(got) == k:
                break
            o = rows[j]
            solved = o["resolved"] is not None and o["resolved"] < r["created"]
            if solved and usable[j] and o is not r and o["group"] != r["group"]:
                got.append(int(j))
        out.append(got)
    return out
