"""Which GitHub account this bot speaks as (ATOM_BOT_LOGIN), and the credential it
speaks with.

is_self() is the self-trigger guard (queue_gate.py): the bot's own comments contain the
trigger phrase, so a request from any login it has ever spoken as (KNOWN) or speaks as
now is refused. KNOWN is never a trust list; what the bot trusts (_scope.py, _publish.py)
is login() alone, compared by is_bot().
"""

import os
import pathlib
import shlex
import subprocess
import sys

DEFAULT = "aiter-bot"

# Every login this bot has published under. Append only: dropping one re-enables
# self-triggering on that login's comments still on open PRs.
KNOWN = ("aiter-bot", "rocm-atom-bot", "atom-bot")


def login():
    """The account to speak as now. ATOM_BOT_LOGIN must match ATOM_BOT_TOKEN's owner."""
    return (os.environ.get("ATOM_BOT_LOGIN") or DEFAULT).strip()


def is_bot(who):
    """Whether a GitHub login is login(): GitHub's logins are case-insensitive."""
    return isinstance(who, str) and who.casefold() == login().casefold()


def is_self(who):
    """Whether a GitHub login is one this bot has spoken as: KNOWN, or login() now,
    compared as GitHub compares logins. queue_gate.py refuses a request from one."""
    if not isinstance(who, str):
        return False
    return who.casefold() in {k.casefold() for k in (*KNOWN, login())}


class CredentialError(Exception):
    """git found no credential for the host in the store; the message says why."""


def credential(path, host="github.com"):
    """The token (`password`) that `git credential fill` gives for https://`host` with
    the store at `path` as its only helper: no system, global or repository config and
    no inherited GIT_* variable takes part, and git never prompts. git runs the helper
    through a shell, so the path is quoted. CredentialError, naming the store and git's
    reason, when git gives no password."""
    store = pathlib.Path(path)
    if not store.is_file():
        raise CredentialError(f"no git credential store at {store}")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.pop("SSH_ASKPASS", None)
    env.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_TERMINAL_PROMPT="0",
        LC_ALL="C",
    )
    proc = subprocess.run(
        ["git", "-c", "credential.helper=", "-c", "core.askPass="]
        + ["-c", f"credential.helper=store --file={shlex.quote(str(store))}"]
        + ["credential", "fill"],
        input=f"protocol=https\nhost={host}\n\n",
        capture_output=True,
        text=True,
        env=env,
        cwd="/",
        check=False,
    )
    answer = dict(
        line.partition("=")[::2] for line in proc.stdout.splitlines() if "=" in line
    )
    if proc.returncode != 0 or not answer.get("password"):
        why = proc.stderr.strip().splitlines() or [f"exit {proc.returncode}"]
        raise CredentialError(
            f"git found no https://{host} credential in {store}: {why[-1]}"
        )
    return answer["password"]


if __name__ == "__main__":
    # credential <git credential store>: print its github.com token.
    if len(sys.argv) != 3 or sys.argv[1] != "credential":
        sys.exit("usage: _identity.py credential <git credential store>")
    try:
        print(credential(sys.argv[2]))
    except CredentialError as exc:
        sys.exit(f"_identity.py: {exc}")
