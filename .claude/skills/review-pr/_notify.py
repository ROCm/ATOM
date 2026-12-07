"""Route a failed review to the owner of that CLASS of failure and post one PR comment.

Called by the workflow's notify step as `python3 _notify.py <pr>`. Reads
`.atom-review-status` (run_one.sh writes "<class>\t<message>"). OWNERS is the one
class -> owner map; check_prompts.py asserts every class run_one.sh emits is known here
and that the standalone notifiers page the same owners.
"""

import http.client
import json
import os
import sys
import urllib.request

import _identity

# class -> (login, what is wrong). No repo-variable override: a change of owner is a commit.
OWNERS = {
    "flow": ("zufayu", "the review pipeline itself (bot logic / prompts)"),
    "env": ("zufayu", "the runner environment (gh, token, git, disk)"),
    "model": ("yhl-amd", "the model backend serving the review agent"),
    "atom": ("valarLip", "the ATOM serving framework"),
    "machine": ("gyohuangxin", "the machine (GPU, disk, network, OS)"),
}


def owner_for(cls):
    """An unknown class routes to the bot owner (flow) rather than to nobody."""
    return OWNERS.get(cls, OWNERS["flow"])[0]


def mark_notified():
    """Tell the report job this PR has been told; called only once a post landed, since
    the report job (lost_review.py) stays quiet when this flag is set."""
    out = os.environ.get("GITHUB_OUTPUT")
    if not out:
        return
    with open(out, "a", encoding="utf-8") as fh:
        fh.write("notified=true\n")


def post_comment(repo, pr, body, tok):
    """POST one comment; -> (created comment id or None, failure detail or None).

    The id, not the status, says it landed: urllib turns a POST into a GET across a
    301/302, so a moved repository answers 200 with the comment list and creates nothing.
    """
    url = f"https://api.github.com/repos/{repo}/issues/{pr}/comments"
    req = urllib.request.Request(
        url,
        data=json.dumps({"body": body}).encode(),
        headers={
            "Authorization": f"token {tok}",
            "Accept": "application/vnd.github+json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            status = getattr(resp, "status", None)
            landed = getattr(resp, "url", url)
            try:
                data = json.load(resp)
            except ValueError:
                data = None
    except (OSError, ValueError, http.client.HTTPException) as e:
        return None, f"POST {url} raised: {e}"

    cid = data.get("id") if isinstance(data, dict) else None
    if cid is None:
        # Say which of the two shapes this was, because they need different fixes: a
        # redirect means the repo moved, a 2xx without an id means the API changed.
        moved = "" if landed == url else f"; request was redirected to {landed}"
        kind = type(data).__name__
        return None, (
            f"POST {url} -> HTTP {status} but no comment was created "
            f"(response was {kind}{moved})"
        )
    return cid, None


def main():
    if len(sys.argv) < 2:
        print("usage: _notify.py <pr>")
        return 2
    pr = sys.argv[1]
    path = os.path.join(os.environ.get("GITHUB_WORKSPACE", "."), ".atom-review-status")
    if not os.path.exists(path):
        return 0  # the review succeeded -> nothing to report
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()
    cls, _, msg = raw.strip().partition("\t")
    cls = cls if cls in OWNERS else "flow"
    owner = owner_for(cls)
    domain = OWNERS[cls][1]
    body = (
        f"⚠️ **{_identity.login()}** — this review could not complete: a problem with **{domain}**, "
        f"not with this PR.\n\n> {msg}\n\n@{owner} — please take a look."
    )
    if cls == "model":
        body += (
            f"\n\n<sub>Triage: if the model backend serves but its output is malformed it may be the ATOM "
            f"framework (@{owner_for('atom')}); if the box, GPU, disk or network is unhealthy "
            f"it may be the machine (@{owner_for('machine')}).</sub>"
        )
    body += "\n\nRe-comment `atom-bot review` once it is resolved."

    tok = os.environ.get("ATOM_BOT_TOKEN")
    repo = os.environ.get("GITHUB_REPOSITORY")
    if not tok or not repo:
        print("no ATOM_BOT_TOKEN / GITHUB_REPOSITORY -- would post:\n" + body)
        return 0

    cid, detail = post_comment(repo, pr, body, tok)
    if cid is None:
        # Stay silent about having notified: the report job on hosted infra is the last
        # thing that can speak, and it only speaks while this flag is unset.
        print(f"notify failed: {detail}")
        return 0
    mark_notified()
    print(f"reported [{cls}] -> @{owner} (comment {cid})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
