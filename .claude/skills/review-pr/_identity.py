# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which GitHub account this bot speaks as: ATOM_BOT_LOGIN, the owner of ATOM_BOT_TOKEN.
The bot's own reviews (the rounds _scope.py counts, the marker _panel.py writes) are that
login's alone."""

import os

DEFAULT = "aiter-bot"


def login():
    """The account to speak as now."""
    return (os.environ.get("ATOM_BOT_LOGIN") or DEFAULT).strip()


def is_bot(who):
    """Whether a GitHub login is login(): GitHub's logins are case-insensitive."""
    return isinstance(who, str) and who.casefold() == login().casefold()
