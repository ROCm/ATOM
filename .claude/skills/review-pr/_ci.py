# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The head's CI evidence, fetched by the runner, outside every agent's sandbox (K5).

An agent's sandbox reaches GitHub at api.github.com:443 alone (_sandbox_net.py). An
Actions artifact (the JUnit report K5 reads) and a job's log are not served there: the
API answers 302 to a signed URL on a storage host of its own (blob.core.windows.net,
a name that rotates). So fetch.sh (ci_evidence, _fetch_lib.sh) fetches them here, with
the runner's gh, into $WORK/ci/, which every agent's sandbox binds read-only (_run_lib.sh
READ_TREES), and the agents read that:

- the runs GitHub lists for the head (`actions/runs?head_sha=`, every page);
- for each run that has completed: when it is K5's workflow (WORKFLOW), the artifacts
  K5 names (ARTIFACTS), each a zip of at most MAX_ZIP bytes, unpacked to at most
  MAX_UNPACKED bytes; and the log of each job that failed (FAILED), its last MAX_LOG
  bytes, at most MAX_FAILED_JOBS a run; all of it within MAX_TOTAL bytes;
- a run not completed is listed as in progress, and nothing of it is fetched;
- a replay (pr_meta.json's `asOf`, _asof.py) keeps only the runs GitHub last updated at
  or before its cutoff (a run's `updated_at` is at or after its completion), and only
  counts the others: what CI said after the head is the answer being scored.

What was fetched, and what was not and why, is ci/manifest.json (MANIFEST). Nothing
here fails the review: a listing, a download or a log GitHub does not give, and an
artifact or log the filesystem refuses (a member that is a file and a directory, a name
too long, a partial write), is a line in the manifest, `not_available`, with gh's own
exit code and last line of error or the OS's reason; it costs that one piece alone, and
leaves none of its files behind (each lands under a temporary name, renamed into place
once whole).

    python3 _ci.py fetch <work> <owner/repo> <head sha>
"""

import collections
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import zipfile
import zlib

# `python3 -I` puts no script directory on the path; a replay's dates are read as
# _asof.py reads them.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _asof import kept, when

# K5's workflow (Pre Checkin), as the runs API names it (`path`), and the artifact
# K5 reads from its runs: every shard's JUnit XML on current runs, the one report on
# older ones.
WORKFLOW = ".github/workflows/pre-checks.yaml"
ARTIFACTS = ("unit-test-report",)
# A job's conclusions that are a failure to read the log of.
FAILED = ("failure", "timed_out", "startup_failure")
# Where it all goes, under $WORK, and what says what is there.
CI_DIR = "ci"
MANIFEST = "manifest.json"
# The bounds.
MAX_ZIP = 16 << 20
MAX_UNPACKED = 64 << 20
MAX_LOG = 512 << 10
MAX_FAILED_JOBS = 10
MAX_TOTAL = 256 << 20
CHUNK = 1 << 16
# The commands an agent cannot run any more (they reach a storage host, not
# api.github.com); check_prompts.py holds every rule and prompt to it.
SANDBOX_UNREACHABLE = ("gh run download", "gh run view")


class Unavailable(Exception):
    """GitHub did not give this piece, or the filesystem did not take it; the message
    says why."""


# The compressions unpack reads: a member compressed any other way (bzip2, lzma, ...)
# is refused before anything is extracted, so no decompressor but zlib's ever runs.
UNPACKED_COMPRESSIONS = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)

# What zipfile raises for a zip of those compressions it cannot unpack: no zip, a member
# whose bytes are not its header's (BadZipFile, as a CRC or size mismatch), a member
# flagged with strong encryption (NotImplementedError), an encrypted member
# (RuntimeError), a truncated stream (EOFError), a corrupt deflate stream (zlib.error).
BAD_ZIP = (zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError, zlib.error)


def os_reason(exc):
    """Why the OS refused, in its words: strerror, else the exception's own text (an
    OSError raised with no errno, as some library code does, has no strerror)."""
    return exc.strerror or str(exc)


def gh_json(*args):
    """`gh api --paginate --slurp <args>`: GitHub's pages, as one JSON array."""
    proc = subprocess.run(
        ["gh", "api", "--paginate", "--slurp", *args],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise Unavailable(gh_error(proc.returncode, proc.stderr))
    try:
        pages = json.loads(proc.stdout)
    except ValueError as exc:
        raise Unavailable(f"gh api {args[0]}: not JSON ({exc})") from exc
    if not isinstance(pages, list) or not all(isinstance(p, dict) for p in pages):
        raise Unavailable(f"gh api {args[0]}: not a list of pages")
    return pages


def gh_error(code, stderr):
    lines = stderr.decode("utf-8", "replace").strip().splitlines()
    return f"gh exited {code}: {lines[-1] if lines else 'no message'}"


def items(pages, key):
    out = []
    for page in pages:
        got = page.get(key)
        if not isinstance(got, list):
            raise Unavailable(f"a page holds no {key!r} list")
        out.extend(r for r in got if isinstance(r, dict))
    return out


class Budget:
    """The bytes left of MAX_TOTAL."""

    def __init__(self, total):
        self.left = total

    def take(self, n):
        if n > self.left:
            raise Unavailable("the CI evidence budget is spent")
        self.left -= n


def stream(args, limit, keep_tail):
    """gh's stdout for `args`: the first `limit` bytes (more is Unavailable), or with
    keep_tail its last `limit` bytes; (bytes, whether any were dropped)."""
    proc = subprocess.Popen(
        ["gh", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    kept, size, dropped = collections.deque(), 0, False
    try:
        while True:
            data = proc.stdout.read(CHUNK)
            if not data:
                break
            kept.append(data)
            size += len(data)
            while size > limit:
                if not keep_tail:
                    raise Unavailable(f"larger than {limit} bytes")
                dropped = True
                head = kept.popleft()
                size -= len(head)
                if size < limit:
                    kept.appendleft(head[len(head) - (limit - size) :])
                    size = limit
    finally:
        if proc.poll() is None:
            proc.kill()
        err = proc.stderr.read()
        proc.wait()
    if proc.returncode != 0:
        raise Unavailable(gh_error(proc.returncode, err))
    return b"".join(kept), dropped


def unpack(blob, dest, budget):
    """The zip `blob` into `dest`, each member no larger than its header says and the
    whole at most MAX_UNPACKED; the files' paths under `dest`, each once. Unpacked into
    a temporary sibling of `dest` and renamed to it only once every member is out, so a
    zip or a filesystem that fails part way leaves nothing."""
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = pathlib.Path(tempfile.mkdtemp(prefix=f".{dest.name}.", dir=dest.parent))
    except OSError as exc:
        raise Unavailable(f"not unpacked: {os_reason(exc)}") from exc
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            members = [m for m in zf.infolist() if not m.is_dir()]
            refused = [
                m for m in members if m.compress_type not in UNPACKED_COMPRESSIONS
            ]
            if refused:
                raise Unavailable(
                    f"{refused[0].filename!r} is compressed with method"
                    f" {refused[0].compress_type}, which is not stored or deflate"
                )
            total = sum(m.file_size for m in members)
            if total > MAX_UNPACKED:
                raise Unavailable(f"unpacks to {total} bytes, more than {MAX_UNPACKED}")
            budget.take(total)
            out = [pathlib.Path(zf.extract(m, tmp)).relative_to(tmp) for m in members]
        os.rename(tmp, dest)
    except BAD_ZIP as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        raise Unavailable(f"not a zip: {exc}") from exc
    except OSError as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        raise Unavailable(f"not unpacked: {os_reason(exc)}") from exc
    except Unavailable:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    under = dest.relative_to(dest.parent.parent)
    return [str(under / rel) for rel in dict.fromkeys(out)]


def write_whole(path, data):
    """`data` at `path`, written under a temporary name and renamed into place, so a
    write that fails part way leaves nothing; an OS refusal is Unavailable."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    except OSError as exc:
        raise Unavailable(f"not written: {os_reason(exc)}") from exc
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.rename(tmp, path)
    except OSError as exc:
        pathlib.Path(tmp).unlink(missing_ok=True)
        raise Unavailable(f"not written: {os_reason(exc)}") from exc


def artifacts(repo, run, out, budget):
    """K5's artifacts of `run`, into out/<name>/."""
    found = {
        a.get("name"): a
        for a in items(
            gh_json(f"repos/{repo}/actions/runs/{run['id']}/artifacts?per_page=100"),
            "artifacts",
        )
    }
    got = []
    for name in ARTIFACTS:
        art, entry = found.get(name), {"name": name}
        try:
            if art is None:
                raise Unavailable("the run uploaded no artifact of this name")
            if art.get("expired"):
                raise Unavailable("expired")
            size = art.get("size_in_bytes")
            if type(size) is not int or size > MAX_ZIP:
                raise Unavailable(f"{size} bytes, more than {MAX_ZIP}")
            budget.take(size)
            blob, _ = stream(
                ["api", f"repos/{repo}/actions/artifacts/{art['id']}/zip"],
                MAX_ZIP,
                keep_tail=False,
            )
            entry["files"] = unpack(blob, out / name, budget)
        except Unavailable as exc:
            entry["not_available"] = str(exc)
        got.append(entry)
    return got


def failed_logs(repo, run, out, budget):
    """The last MAX_LOG bytes of each failed job's log of `run`, into out/jobs/."""
    jobs = items(
        gh_json(f"repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100"), "jobs"
    )
    got = []
    for job in [j for j in jobs if j.get("conclusion") in FAILED]:
        entry = {
            "id": job.get("id"),
            "name": job.get("name"),
            "conclusion": job["conclusion"],
        }
        try:
            if len(got) >= MAX_FAILED_JOBS:
                raise Unavailable(f"past the first {MAX_FAILED_JOBS} failed jobs")
            if type(job.get("id")) is not int:
                raise Unavailable("no job id")
            text, dropped = stream(
                ["api", f"repos/{repo}/actions/jobs/{job['id']}/logs"],
                MAX_LOG,
                keep_tail=True,
            )
            budget.take(len(text))
            log = out / "jobs" / f"{job['id']}.log"
            write_whole(log, text)
            entry.update(log=str(log.relative_to(out.parent)), truncated=dropped)
        except Unavailable as exc:
            entry["not_available"] = str(exc)
        got.append(entry)
    return got


def as_of(work):
    """A replay's cutoff (pr_meta.json asOf.cutoff, _asof.py), "" for a replay whose
    asOf holds no cutoff string (which no time reads: visible withholds every run), or
    None live (no asOf)."""
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    if "asOf" not in meta:
        return None
    held = meta["asOf"]
    cutoff = held.get("cutoff") if isinstance(held, dict) else None
    return cutoff if isinstance(cutoff, str) else ""


def visible(runs, cutoff):
    """(the runs a review may read, how many are withheld): live every run; a replay
    those GitHub last updated at or before the cutoff (_asof.kept: an undated one is
    withheld), and none when the cutoff itself is no time _asof.when reads."""
    if cutoff is None:
        return runs, 0
    limit = when(cutoff)
    shown = [] if limit is None else kept(runs, "updated_at", limit)
    return shown, len(runs) - len(shown)


def distinct(runs):
    """`runs` with a run GitHub listed twice (a page shifting under the listing) kept
    once, at its first place; a run without an id is kept as listed."""
    seen, out = set(), []
    for r in runs:
        rid = r.get("id")
        if type(rid) is int:
            if rid in seen:
                continue
            seen.add(rid)
        out.append(r)
    return out


def one_run(repo, run, ci, budget):
    entry = {
        k: run.get(k)
        for k in ("id", "name", "path", "event", "run_attempt", "status", "updated_at")
    }
    if run.get("status") != "completed":
        entry["not_available"] = f"in progress ({run.get('status')}): no conclusion yet"
        return entry
    entry["conclusion"] = run.get("conclusion")
    if type(run.get("id")) is not int:
        entry["not_available"] = "no run id"
        return entry
    out = ci / str(run["id"])
    # Each piece on its own: artifacts that cannot be listed cost those artifacts, not
    # the failed jobs' logs.
    if run.get("path") == WORKFLOW:
        try:
            entry["artifacts"] = artifacts(repo, run, out, budget)
        except Unavailable as exc:
            why = f"the run's artifacts were not listed: {exc}"
            entry["artifacts"] = [{"name": n, "not_available": why} for n in ARTIFACTS]
    try:
        entry["failed_jobs"] = failed_logs(repo, run, out, budget)
    except Unavailable as exc:
        entry["not_available"] = f"the run's jobs were not listed: {exc}"
    return entry


def fetch(work, repo, head):
    """$WORK/ci/ and its manifest; the manifest."""
    work = pathlib.Path(work)
    ci = work / CI_DIR
    ci.mkdir()
    cutoff = as_of(work)
    manifest = {"head": head, "as_of": cutoff, "workflow": WORKFLOW, "runs": []}
    try:
        runs = items(
            gh_json(f"repos/{repo}/actions/runs?head_sha={head}&per_page=100"),
            "workflow_runs",
        )
    except Unavailable as exc:
        manifest["not_available"] = f"the head's runs were not listed: {exc}"
        runs = []
    runs, manifest["withheld_after_as_of"] = visible(distinct(runs), cutoff)
    budget = Budget(MAX_TOTAL)
    manifest["runs"] = [one_run(repo, r, ci, budget) for r in runs]
    (ci / MANIFEST).write_text(
        json.dumps(manifest, indent=1, ensure_ascii=True) + "\n", encoding="ascii"
    )
    return manifest


def summary(manifest):
    runs = manifest["runs"]
    done = [r for r in runs if "conclusion" in r]
    line = (
        f"CI evidence: {len(runs)} run(s) at the head, {len(done)} completed, "
        f"{len(runs) - len(done)} not"
    )
    if manifest.get("as_of") is not None:
        line += f"; {manifest['withheld_after_as_of']} updated after {manifest['as_of']!r} withheld"
    if manifest.get("not_available"):
        line += f"; {manifest['not_available']}"
    return line


def main(argv):
    if len(argv) != 4 or argv[0] != "fetch":
        print(__doc__, file=sys.stderr)
        return 2
    print(summary(fetch(*argv[1:])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
