# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Download the diag-<model> artifact of a recent run whose accuracy job for
the same model passed, as the known-good side for diff_state_checksums.py.

Prefers runs on main; otherwise the newest passing run of any branch. Reads
GH_TOKEN, GITHUB_REPOSITORY and GITHUB_RUN_ID. Prints the chosen run id, or
nothing if none was found. Reporting only; exits 0.
"""

import argparse
import io
import json
import os
import sys
import urllib.error
import urllib.request
import zipfile

API = "https://api.github.com"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _get(url, raw=False):
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
            "Accept": "application/vnd.github+json",
        },
    )
    if not raw:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.load(resp)
    # The artifact zip redirects to blob storage, which rejects the bearer
    # header: follow the redirect by hand without it.
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(req, timeout=60) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        if e.code not in (301, 302, 303, 307, 308):
            raise
        with urllib.request.urlopen(e.headers["Location"], timeout=600) as resp:
            return resp.read()


def _job_passed(repo, run_id, model_name):
    jobs = _get(f"{API}/repos/{repo}/actions/runs/{run_id}/jobs?per_page=100")
    prefix = f"Accuracy ({model_name},"
    return any(
        j["name"].startswith(prefix) and j.get("conclusion") == "success"
        for j in jobs.get("jobs", [])
    )


def main():
    # [Diag] K31: this always() step runs before Clean Up on the Kimi DSpark
    # arms, so it puts the GPU perf level back to auto (k31_perf_runner.sh
    # does nothing unless this job changed it). Its log goes to stderr: the
    # caller captures stdout.
    k31 = os.path.join(os.path.dirname(__file__), "diag", "k31_perf_runner.sh")
    if os.path.exists(k31):
        import subprocess

        subprocess.run(["bash", k31, "restore"], stdout=sys.stderr, check=False)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--candidates", type=int, default=15)
    args = ap.parse_args()

    repo = os.environ["GITHUB_REPOSITORY"]
    this_run = int(os.environ.get("GITHUB_RUN_ID", "0"))
    name = f"diag-{args.model_name}"
    try:
        listing = _get(
            f"{API}/repos/{repo}/actions/artifacts?per_page=50"
            f"&name={urllib.request.quote(name)}"
        )
        passing = []
        for a in listing.get("artifacts", []):
            run = a.get("workflow_run") or {}
            if a.get("expired") or run.get("id") in (None, this_run):
                continue
            if len(passing) >= args.candidates:
                break
            if _job_passed(repo, run["id"], args.model_name):
                passing.append(a)
        if not passing:
            print(f"fetch_diag_baseline: no passing run with {name}", file=sys.stderr)
            return 0
        on_main = [a for a in passing if a["workflow_run"].get("head_branch") == "main"]
        chosen = (on_main or passing)[0]
        data = _get(chosen["archive_download_url"], raw=True)
        zipfile.ZipFile(io.BytesIO(data)).extractall(args.out)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
        print(f"fetch_diag_baseline: {e}", file=sys.stderr)
        return 0
    run = chosen["workflow_run"]
    print(f"{run['id']} {run.get('head_branch', '')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
