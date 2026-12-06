"""Which GitHub account this bot speaks as, and the credential it speaks with.

This was a constant in _publish.py marked "fixed identity, not configuration", and
nine files copied the literal. That held until the account it named was suspended by
GitHub seven days after it was created, and the only way to keep reviewing was to speak
as a different one. An identity that can be taken away from you by a third party is
configuration whether or not you modelled it that way.

Self-triggering. The bot's own cards, queue notices and failure reports arrive as
issue_comment events, and the workflow must ignore them. If the guard names one account
and the token belongs to another, every card the bot posts starts a run that posts a
card. A card's body contains the trigger phrase, so this is certain, and it has happened
here before (eighteen reviews, thirty-six runs competing with themselves). So the gate
(queue_gate.py, is_self) refuses a request from every account this bot has EVER spoken
as, KNOWN, and the login it speaks as now; the gate job's `if:` only saves a runner.

KNOWN is that fail-safe and nothing else, never a trust list: an entry may be an
account this bot no longer owns. What the bot trusts -- the rounds a review counts, the
findings it carries over and whether a head is already reviewed (_scope.py, which
_publish.py asks too) -- is what login() wrote, compared by is_bot().
"""

import os
import pathlib
import sys
import urllib.parse

DEFAULT = "aiter-bot"

# Every login this bot has published under. Append, never replace: each entry is a claim
# about history, and dropping one silently re-enables self-triggering for whatever is
# still on an open PR.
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


def credential(path, host="github.com"):
    """The token a git credential store holds for `host`: the password of the last
    `https://<user>:<token>@<host>` line, read as a URL. '' when there is none."""
    try:
        lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    found = ""
    for line in lines:
        try:
            url = urllib.parse.urlsplit(line.strip())
            if url.scheme == "https" and url.hostname == host and url.password:
                found = urllib.parse.unquote(url.password)
        except ValueError:
            continue
    return found


if __name__ == "__main__":
    # credential <git credential store>: print its github.com token.
    if len(sys.argv) != 3 or sys.argv[1] != "credential":
        sys.exit("usage: _identity.py credential <git credential store>")
    tok = credential(sys.argv[2])
    if not tok:
        sys.exit(1)
    print(tok)
