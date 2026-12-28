"""Pick and compare the 455-CI results in perf.csv and accuracy.csv.

A session is one day's run on an image built that day from ATOM main and aiter
main: Saturday tests all eight models (GSM8K and performance), Wednesday GSM8K
only. Sessions are keyed by their
test date (ISO, so string order is date order); the image_date column only
records which image a session used.

Rows are dicts as csv.DictReader yields them, so every value is a string. A
rerun appends rows: for a session and concurrency (perf) or a session
(accuracy) the last row in file order wins.
"""

import csv
import re
from dataclasses import dataclass

# Column order of the two history files (455-CI-guide.md §4.2 and §4.3).
PERF_COLUMNS = (
    "image_date",
    "test_date",
    "scenario",
    "model",
    "gpus",
    "parallel",
    "concurrency",
    "status",
    "tok_s_per_gpu",
    "interactivity",
    "itl_p50_ms",
    "tpot_mean_ms",
    "image",
    "base_image",
    "atom_branch",
    "atom_commit",
    "aiter_branch",
    "aiter_commit",
    "error",
    "note",
)
ACCURACY_COLUMNS = (
    "image_date",
    "test_date",
    "scenario",
    "model",
    "status",
    "gsm8k",
    "gsm8k_strict",
    "num_fewshot",
    "image",
    "base_image",
    "atom_branch",
    "atom_commit",
    "aiter_branch",
    "aiter_commit",
    "error",
    "note",
)
# Columns of followups.csv: the next step for each problem in the highlights
# (455-CI-guide.md §3.7).
FOLLOWUP_COLUMNS = ("test_date", "model", "action", "link", "problem", "note")
# Columns of pending_fixes.csv: unmerged PRs a model is known to need on main,
# all of `prs` together (455-CI-guide.md §3.7).
PENDING_COLUMNS = ("model", "prs", "note", "since")
# Columns of perf_target.csv: the target tok/s per GPU of a model's scenario
# and concurrency, the "% of target" column of the report (455-CI-guide.md §4.2).
TARGET_COLUMNS = ("model", "scenario", "concurrency", "tok_s_per_gpu", "source")
# Columns of pending_optimizations.csv: one unmerged optimization of a model per
# row, a PR or a branch without a PR yet (named by `label`), listed in the
# report's results (455-CI-guide.md §4.2).
OPTIMIZATION_COLUMNS = ("model", "link", "label", "note")
CONCURRENCIES = (4, 64)
# The second perf metric of a scenario: endpoint E2E interactivity, 8K/1K ITL P50.
SECOND = {"endpoint": "interactivity", "8k1k": "itl_p50_ms"}


@dataclass
class PerfCell:
    """One concurrency of one model in the session, and its history."""

    concurrency: int
    status: str  # "ok", "fail", or "missing" (no row, or ok without a number)
    value: float | None  # tok/s per GPU
    second: float | None  # endpoint: E2E avg interactivity; 8k1k: ITL P50 (ms)
    prev: (
        float | None
    )  # tok/s per GPU in the newest earlier session where this point succeeded
    prev_second: float | None
    prev_date: str | None
    prev_failed: bool  # the point failed in the newest earlier session that ran it
    error: str
    gpus: int | None
    parallel: str = ""  # e.g. tp8dcp8, from the recipe's server command
    # tok/s per GPU over every generated token, from the row's note (DeepSeek R1, guide §4.1)
    all_tokens: float | None = None
    prev_all_tokens: float | None = None

    @property
    def delta(self):
        return _ratio(self.value, self.prev)

    @property
    def by_all_tokens(self):
        """Whether both sessions recorded the speed over every generated token."""
        return self.all_tokens is not None and self.prev_all_tokens is not None

    @property
    def judged_delta(self):
        """The change a regression or a gain is judged by: over every generated
        token when both sessions recorded it (the client's tps follows the
        outputs, guide §4.1), otherwise `delta`."""
        if self.by_all_tokens:
            return _ratio(self.all_tokens, self.prev_all_tokens)
        return self.delta

    @property
    def delta_second(self):
        return _ratio(self.second, self.prev_second)


@dataclass
class AccCell:
    """GSM8K of one model in the session, and the newest earlier success."""

    status: str  # "ok", "fail", or "missing"
    value: float | None  # flexible-extract
    strict: float | None  # strict-match
    prev: float | None
    prev_date: str | None
    prev_failed: bool
    error: str
    shots: str = ""  # num_fewshot of this session's row

    @property
    def delta(self):
        """Change in score (0.01 = one point), not a ratio."""
        if self.value is None or self.prev is None:
            return None
        return self.value - self.prev


@dataclass
class AccuracyPoint:
    date: str  # session (test) date
    flexible: float | None  # None when the run failed
    strict: float | None
    shots: str = ""  # num_fewshot


def shots_text(counts):
    """'3-shot', '3- and 5-shot' or '3-, 4- and 5-shot' for a set of num_fewshot values;
    None when none is known."""
    n = sorted({int(c) for c in counts if str(c).strip().isdigit()})
    if not n:
        return None
    if len(n) == 1:
        return f"{n[0]}-shot"
    return ", ".join(f"{x}-" for x in n[:-1]) + f" and {n[-1]}-shot"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _ratio(now, then):
    if now is None or not then:
        return None
    return now / then - 1


ALL_TOKENS = re.compile(r"every generated token: ([0-9.]+) tok/s/GPU")


def _all_tokens(row):
    """tok/s per GPU over every generated token, as tools/every_token.py
    writes it into the row's note; None when the note has none."""
    m = ALL_TOKENS.search((row or {}).get("note") or "")
    return float(m.group(1)) if m else None


def _rows_up_to(rows, scenario, model, date):
    return [
        r
        for r in rows
        if r["scenario"] == scenario and r["model"] == model and r["test_date"] <= date
    ]


def _last_rows(rows, key):
    last = {}
    for r in rows:
        last[key(r)] = r
    return last


def _usable(row, column="tok_s_per_gpu"):
    return row["status"] == "ok" and _number(row.get(column)) is not None


def perf_cells(rows, scenario, model, date, concurrencies=CONCURRENCIES):
    """A PerfCell per concurrency for the session on `date`."""
    last = _last_rows(
        _rows_up_to(rows, scenario, model, date),
        lambda r: (r["test_date"], int(r["concurrency"])),
    )
    second = SECOND[scenario]
    cells = []
    for conc in concurrencies:
        now = last.get((date, conc))
        earlier = sorted(d for d, c in last if c == conc and d < date)
        good = [last[(d, conc)] for d in earlier if _usable(last[(d, conc)])]
        prev = good[-1] if good else None
        if now is None or (now["status"] == "ok" and not _usable(now)):
            status = "missing"
        else:
            status = "ok" if now["status"] == "ok" else "fail"
        recorded = [
            last[(d, conc)].get("parallel")
            for d in earlier
            if last[(d, conc)].get("parallel")
        ]
        parallel = ((now or {}).get("parallel") or "") or (
            recorded[-1] if recorded else ""
        )
        cells.append(
            PerfCell(
                concurrency=conc,
                status=status,
                value=_number(now["tok_s_per_gpu"]) if status == "ok" else None,
                second=_number(now.get(second)) if status == "ok" else None,
                prev=_number(prev["tok_s_per_gpu"]) if prev else None,
                all_tokens=_all_tokens(now) if status == "ok" else None,
                prev_all_tokens=_all_tokens(prev) if prev else None,
                prev_second=_number(prev.get(second)) if prev else None,
                prev_date=prev["test_date"] if prev else None,
                prev_failed=bool(earlier)
                and last[(earlier[-1], conc)]["status"] != "ok",
                error=(now or {}).get("error", "") if status == "fail" else "",
                gpus=(
                    int(now["gpus"])
                    if now and now.get("gpus")
                    else (int(prev["gpus"]) if prev and prev.get("gpus") else None)
                ),
                parallel=parallel,
            )
        )
    return cells


def perf_trend(rows, scenario, model, conc, date, max_sessions=12):
    """(session date, tok/s per GPU or None) for the `max_sessions` newest
    sessions up to `date` in which the model ran at any concurrency."""
    mine = _rows_up_to(rows, scenario, model, date)
    last = _last_rows(mine, lambda r: (r["test_date"], int(r["concurrency"])))
    sessions = sorted({r["test_date"] for r in mine})[-max_sessions:]
    trend = []
    for d in sessions:
        r = last.get((d, conc))
        trend.append((d, _number(r["tok_s_per_gpu"]) if r and _usable(r) else None))
    return trend


def acc_cell(rows, scenario, model, date):
    last = _last_rows(
        _rows_up_to(rows, scenario, model, date), lambda r: r["test_date"]
    )
    now = last.get(date)
    earlier = sorted(d for d in last if d < date)
    good = [last[d] for d in earlier if _usable(last[d], "gsm8k")]
    prev = good[-1] if good else None
    if now is None or (now["status"] == "ok" and not _usable(now, "gsm8k")):
        status = "missing"
    else:
        status = "ok" if now["status"] == "ok" else "fail"
    return AccCell(
        status=status,
        value=_number(now["gsm8k"]) if status == "ok" else None,
        strict=_number(now.get("gsm8k_strict")) if status == "ok" else None,
        prev=_number(prev["gsm8k"]) if prev else None,
        prev_date=prev["test_date"] if prev else None,
        prev_failed=bool(earlier) and last[earlier[-1]]["status"] != "ok",
        error=(now or {}).get("error", "") if status == "fail" else "",
        shots=((now or {}).get("num_fewshot") or "").strip(),
    )


def accuracy_history(rows, scenario, model, date, max_sessions=12):
    """GSM8K per session, for the `max_sessions` newest sessions up to
    `date`; a failed session stays in as a gap (scores None)."""
    last = _last_rows(
        _rows_up_to(rows, scenario, model, date), lambda r: r["test_date"]
    )
    hist = []
    for day in sorted(last)[-max_sessions:]:
        r = last[day]
        ok = r["status"] == "ok"
        hist.append(
            AccuracyPoint(
                day,
                _number(r["gsm8k"]) if ok else None,
                _number(r.get("gsm8k_strict")) if ok else None,
                (r.get("num_fewshot") or "").strip(),
            )
        )
    return hist


# The test matrix of 455-CI-guide.md §1: (slug, display name) per scenario.
MODELS = {
    "endpoint": [
        ("deepseek-r1", "DeepSeek R1"),
        ("deepseek-v4.1-flash", "DeepSeek-V4.1-Flash"),
        ("kimi-k3", "Kimi-K3 (2.8T)"),
        ("qwen-35b-a3b", "Qwen-35B-A3B"),
        ("qwen3.6-35b-a3b", "Qwen3.6-35B-A3B"),
    ],
    "8k1k": [
        ("deepseek-v4-pro", "DeepSeek-V4-Pro"),
        ("glm-5.2", "GLM-5.2"),
        ("minimax-m3", "MiniMax-M3 (428B)"),
        ("qwen-3.8-flash", "Qwen-3.8 Flash"),
    ],
}
LABEL = {"endpoint": "MLPerf Endpoint", "8k1k": "8K/1K"}


# A model that replaced another: new slug -> old slug. A session lists the old one until the
# new one has a result on or before its date, so a rebuilt older report keeps its model.
REPLACES = {"qwen3.6-35b-a3b": "qwen-35b-a3b"}


def models(scenario, date, rows):
    """MODELS[scenario] as of the session on `date`; `rows`: perf.csv and accuracy.csv rows."""
    started = {r["model"] for r in rows if r["test_date"] <= date}
    gone = {old if new in started else new for new, old in REPLACES.items()}
    return [m for m in MODELS[scenario] if m[0] not in gone]
