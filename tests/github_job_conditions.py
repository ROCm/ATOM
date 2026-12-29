# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""When GitHub Actions runs a job, as far as reading the workflow can tell.

A job's `if` and `runs-on` are evaluated in three values (true, false,
UNKNOWN) under a scenario that fixes the event and works out each job's
result and outputs from its needs; everything else (inputs, refs, matrix,
variables) is unknown. GitHub's rules followed:

- a job's `if` without a status function (always, success, failure,
  cancelled) is `success() && (if)`: it runs only when every job it needs
  succeeded;
- a needed job that did not run (or failed before setting an output) gives
  empty outputs;
- `a && b` / `a || b` give an operand, as in JavaScript; strings compare
  case-insensitively.

Anything outside that subset evaluates to UNKNOWN, so a job is taken as
possibly running unless its condition is shown false.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


class _Unknown:
    def __repr__(self) -> str:
        return "UNKNOWN"


UNKNOWN = _Unknown()


@dataclass(frozen=True)
class OneOf:
    """A value known to be one of several: a job's possible results."""

    values: frozenset

    @staticmethod
    def of(*values) -> object:
        return values[0] if len(values) == 1 else OneOf(frozenset(values))


@dataclass(frozen=True)
class JobOutcome:
    result: object  # "success" / "failure" / "skipped", a OneOf, or UNKNOWN
    outputs_empty: bool  # every output is '' (else unknown)


SKIPPED = JobOutcome("skipped", True)

_TOKEN = re.compile(
    r"\s*(?:(?P<str>'(?:[^']|'')*')|(?P<num>\d+(?:\.\d+)?)"
    r"|(?P<op>&&|\|\||==|!=|<=|>=|[!()<>,])"
    r"|(?P<id>[A-Za-z_][\w.\-*]*))"
)
_STATUS_FUNCTIONS = ("always", "success", "failure", "cancelled")


def _tokens(text: str) -> list[tuple[str, str]]:
    found, position = [], 0
    text = text.strip()
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None or match.end() == position:
            return [("bad", text)]
        kind = match.lastgroup
        found.append((kind, match.group(kind)))
        position = match.end()
    return found


def truth(value) -> object:
    """A value's truthiness: True, False or UNKNOWN."""
    if value is UNKNOWN or isinstance(value, OneOf):
        return UNKNOWN
    return value not in (False, 0, "", None)


def _equal(a, b) -> object:
    if isinstance(a, OneOf) or isinstance(b, OneOf):
        one, other = (a, b) if isinstance(a, OneOf) else (b, a)
        if other is UNKNOWN:
            return UNKNOWN
        hits = {_equal(v, other) for v in one.values}
        return hits.pop() if len(hits) == 1 else UNKNOWN
    if a is UNKNOWN or b is UNKNOWN:
        return UNKNOWN
    if isinstance(a, str) and isinstance(b, str):
        return a.lower() == b.lower()
    if type(a) is type(b):
        return a == b
    return UNKNOWN  # GitHub's loose coercion: not modelled


class _Evaluator:
    def __init__(self, tokens, context):
        self.tokens = tokens
        self.at = 0
        self.context = context  # name -> value; functions in context.call

    def peek(self):
        return self.tokens[self.at] if self.at < len(self.tokens) else ("end", "")

    def take(self):
        token = self.peek()
        self.at += 1
        return token

    def expression(self):
        value = self.conjunction()
        while self.peek() == ("op", "||"):
            self.take()
            right = self.conjunction()
            t = truth(value)
            value = (
                value
                if t is True
                else (
                    right
                    if t is False
                    else (UNKNOWN if truth(right) is not False else value)
                )
            )
        return value

    # GitHub's precedence, tightest first: ( ), !, comparisons, &&, ||.
    def conjunction(self):
        value = self.comparison()
        while self.peek() == ("op", "&&"):
            self.take()
            right = self.comparison()
            t = truth(value)
            if t is True:
                value = right
            elif t is UNKNOWN:
                value = False if truth(right) is False else UNKNOWN
        return value

    def comparison(self):
        value = self.negation()
        kind, op = self.peek()
        if kind == "op" and op in ("==", "!=", "<", ">", "<=", ">="):
            self.take()
            right = self.negation()
            if op in ("==", "!="):
                equal = _equal(value, right)
                return equal if equal is UNKNOWN or op == "==" else not equal
            return UNKNOWN
        return value

    def negation(self):
        """`!` takes the term right after it: `!a == b` is `(!a) == b`."""
        if self.peek() == ("op", "!"):
            self.take()
            t = truth(self.negation())
            return UNKNOWN if t is UNKNOWN else not t
        return self.primary()

    def primary(self):
        kind, text = self.take()
        if kind == "str":
            return text[1:-1].replace("''", "'")
        if kind == "num":
            return float(text)
        if kind == "op" and text == "(":
            value = self.expression()
            self.take()  # ')'
            return value
        if kind == "id":
            if self.peek() == ("op", "("):
                self.take()
                args = []
                while self.peek() != ("op", ")") and self.peek()[0] != "end":
                    args.append(self.expression())
                    if self.peek() == ("op", ","):
                        self.take()
                self.take()  # ')'
                return self.context.call(text, args)
            return {"true": True, "false": False, "null": None}.get(
                text, self.context.lookup(text)
            )
        return UNKNOWN


def _unwrapped(text: str) -> str:
    """An expression without its `${{ }}`, which a job's `if` may omit."""
    stripped = text.strip()
    if stripped.startswith("${{") and stripped.endswith("}}"):
        return stripped[3:-2].strip()
    return stripped


def evaluate(text: str, context) -> object:
    """An expression's value (`${{ }}` optional); UNKNOWN if not modelled."""
    tokens = _tokens(_unwrapped(text))
    if tokens and tokens[0][0] == "bad":
        return UNKNOWN
    evaluator = _Evaluator(tokens, context)
    value = evaluator.expression()
    return value if evaluator.at == len(tokens) else UNKNOWN


def _value(template, context) -> object:
    """A field's value: a literal, a whole `${{ }}` expression, or (any other
    interpolation) UNKNOWN."""
    if not isinstance(template, str):
        return template if not isinstance(template, (dict, list)) else UNKNOWN
    stripped = template.strip()
    if "${{" not in stripped:
        return stripped
    if (
        stripped.startswith("${{")
        and stripped.endswith("}}")
        and stripped.count("${{") == 1
    ):
        return evaluate(stripped, context)
    return UNKNOWN


class _JobContext:
    def __init__(self, event_name: str, needs: dict[str, JobOutcome], ancestors):
        self.event_name = event_name
        self.needs = needs
        self.ancestors = ancestors

    def lookup(self, name: str) -> object:
        if name == "github.event_name":
            return self.event_name
        parts = name.split(".")
        if parts[0] == "needs" and len(parts) >= 3 and parts[1] in self.needs:
            outcome = self.needs[parts[1]]
            if parts[2] == "result" and len(parts) == 3:
                return outcome.result
            if parts[2] == "outputs":
                return "" if outcome.outputs_empty else UNKNOWN
        return UNKNOWN

    def call(self, name: str, args) -> object:
        results = [o.result for o in self.ancestors]
        if name == "always":
            return True
        if name == "cancelled":
            return False  # the scenario is a run nobody cancelled
        if name == "success":
            return _all(_equal(r, "success") for r in results)
        if name == "failure":
            return _any(_equal(r, "failure") for r in results)
        return UNKNOWN


class _PullRequestRun:
    """A suite's run for a PR on main: its event and ref are known; whether
    earlier jobs or steps succeeded is not."""

    def __init__(self, event_name: str):
        self.event_name = event_name

    def lookup(self, name: str) -> object:
        known = {
            "github.event_name": self.event_name,
            "github.ref": "refs/pull/0/merge",
            "github.base_ref": "main",
        }
        return known.get(name, UNKNOWN)

    def call(self, name: str, args) -> object:
        return {"always": True, "cancelled": False}.get(name, UNKNOWN)


def may_run_on_pull_request(condition) -> bool:
    """Whether a job's or step's `if` can hold in a run for a PR (a
    pull_request or pull_request_review event)."""
    text = str(condition).strip() if condition not in (None, "") else "true"
    return any(
        truth(evaluate(text, _PullRequestRun(event))) is not False
        for event in ("pull_request", "pull_request_review")
    )


def _all(values) -> object:
    values = list(values)
    if any(v is False for v in values):
        return False
    return True if all(v is True for v in values) else UNKNOWN


def _any(values) -> object:
    values = list(values)
    if any(v is True for v in values):
        return True
    return False if all(v is False for v in values) else UNKNOWN


def needs_of(job: dict) -> list[str]:
    needs = job.get("needs") or []
    return [needs] if isinstance(needs, str) else list(needs)


def job_runs(job: dict, event_name: str, outcomes: dict[str, JobOutcome], ancestors):
    """Whether the job runs (True / False / UNKNOWN), its needs' outcomes known."""
    context = _JobContext(
        event_name, {n: outcomes[n] for n in needs_of(job)}, ancestors
    )
    condition = _unwrapped(str(job.get("if", "")))
    if not any(re.search(rf"\b{f}\s*\(", condition) for f in _STATUS_FUNCTIONS):
        condition = f"success() && ({condition})" if condition else "success()"
    return truth(evaluate(condition, context))


def runner(job: dict, event_name: str, outcomes: dict[str, JobOutcome]) -> object:
    """The job's `runs-on` value under the scenario (UNKNOWN when it depends
    on what the scenario leaves open)."""
    context = _JobContext(event_name, {n: outcomes[n] for n in needs_of(job)}, [])
    return _value(job.get("runs-on"), context)


def simulate(workflow: dict, event_name: str, fails_at_start) -> dict[str, tuple]:
    """Each job's (runs, outcome) in a run of the event. `fails_at_start(job)`
    says whether a job that runs fails at its first step, setting no output."""
    jobs = workflow["jobs"]
    outcomes: dict[str, JobOutcome] = {}
    runs: dict[str, object] = {}

    def ancestors(job_id: str) -> list[JobOutcome]:
        seen, stack, found = set(), list(needs_of(jobs[job_id])), []
        while stack:
            n = stack.pop()
            if n not in seen:
                seen.add(n)
                found.append(visit(n))
                stack.extend(needs_of(jobs[n]))
        return found

    def visit(job_id: str) -> JobOutcome:
        if job_id not in outcomes:
            job = jobs[job_id]
            for n in needs_of(job):
                visit(n)
            ran = job_runs(job, event_name, outcomes, ancestors(job_id))
            runs[job_id] = ran
            if ran is False:
                outcomes[job_id] = SKIPPED
            elif fails_at_start(job):
                # A job that may continue on error reads as a success.
                failed = (
                    ("failure",)
                    if job.get("continue-on-error", False) is False
                    else ("failure", "success")
                )
                skipped = () if ran is True else ("skipped",)
                outcomes[job_id] = JobOutcome(OneOf.of(*failed, *skipped), True)
            else:
                outcomes[job_id] = JobOutcome(UNKNOWN, False)
        return outcomes[job_id]

    for job_id in jobs:
        visit(job_id)
    return {job_id: (runs[job_id], outcomes[job_id]) for job_id in jobs}
