# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Take credentials, people, addresses, machine names and ticket numbers out of ticket text.

``Credentials`` always runs. ``Masker`` runs unless the build is asked for the unmasked file. Both
replace a value with a placeholder that still says what stood there. Patterns can miss: look
through the masked file before it goes to anyone who may not read the tickets.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter

SECRET, NAME = "[REDACTED-CREDENTIAL]", "[NAME]"
KNOWN_FORMS = re.compile(
    r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|gh[ousr]_[A-Za-z0-9]{20,}|"
    r"AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9_-]{20,}|xox[abpr]-[A-Za-z0-9-]{10,}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:(?:\\[nr]|[A-Za-z0-9+/=\s:,.-])*?"
    r"-----END [A-Z ]*PRIVATE KEY-----|[A-Za-z0-9+/=\s]*)|"
    r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|"
    r"(?i:(?:api[_-]?key|x-api-key|authorization|password|passwd|secret|token)"
    r"\s*[:=]\s*['\"]?[A-Za-z0-9_./+=-]{16,})|"
    r"https?://[^\s/:@]+:[^\s/@]+@)"
)
PW = "password|passwd|pwd|passphrase|passcode"


def credential_patterns(admins, users, known):
    """Group 2 is the value. ``admins``/``users``: login names that often stand before one."""
    a, u = "|".join(map(re.escape, admins)), "|".join(map(re.escape, users))
    forms = [
        # curl -u user:value, ipmitool ... -P value, sshpass -p value
        r"((?<![\w-])(?:-[a-z]*u|--user)(?:\s|=|\\\n)*['\"]?[A-Za-z][\w.@-]*:['\"]?)([^\s'\"]{3,})",
        r"(\b(?:ipm\w*|racadm|snmp\w*|\S*cli)\b[^\n]{0,300}?\s(?-i:-P)\s*['\"]?)([^\s'\"]+)",
        r"((?-i:-U)\s*\S+\s+(?-i:-P)\s*['\"]?)([^\s'\"]+)",
        r"(sshpass\s+-p\s*['\"]?)([^\s'\"]+)",
        # "password": "value", password: value, password is value, a table cell, the next line
        rf"(\b\w*(?:{PW})\\?['\"]\s*[:=,]\s*\\?['\"])([^'\"\\]{{3,}})",
        (
            rf"(\b\w*(?:{PW}|pw|psw)\b[ \t*_`]*(?:is\b|are\b|[:=|]|->|=>|-(?=\s))+[ \t*_`'\"]*)"
            r"([^\s'\",;]{4,})"
        ),
        (
            r"(\b(?:password|passwd|pwd|passcode|pw)\b[ \t*_`|:=-]*\n[\s*|`'\"]*)"
            r"((?=[^\s'\"|]*\d)(?=[^\s'\"|]*[A-Za-z])[^\s'\"|]{5,})"
        ),
        r"(\b(?:password|passwd|pwd|pw)\s+['\"]?(?=[^\s'\"]*[\d@#$!]))([^\s'\",;]{5,})",
        # user: name / password: value, admin / value
        (
            r"(\b(?:username|user|user ?name|credentials?|creds)\b\s*[:=/-]*\s*\S+\s*[/,; ]\s*"
            r"(?:password|pass|pwd|pw)\b\s*[:=/]\s*['\"]?)([^\s'\"]{4,})"
        ),
        (
            rf"((?<![\w/.\\-])(?:{a})\s*(?:/|:|,|\|)\s*['\"`]?)"
            r"((?=[^\s'\"/]*\d)(?=[^\s'\"/]*[A-Za-z])[^\s,;'\"`/]{6,})(?![/\w])"
        ),
        (
            rf"((?<![\w/.\\-])(?:{u})\s?/\s?)"
            r"((?=[^\s'\"/]*\d)(?=[^\s'\"/]*[A-Za-z])[^\s,;'\"`/.]{6,})(?![/\w.])"
        ),
        # scheme://user:value@host, Bearer value
        r"([a-z][a-z0-9+]*://[^\s/:@\"'<>]+:)([^\s/@\"'<>]+)(?=@)",
        r"(\b(?:bearer|basic)\s+)([A-Za-z0-9+/._-]{12,}={0,2})(?![A-Za-z0-9+/=])",
    ]
    forms += [rf"()({re.escape(k)})" for k in known]
    return [re.compile(f, re.IGNORECASE) for f in forms]


# what stands where a password would, but is none
PLACEHOLDER = re.compile(
    r"^(?:<|\$[({]|\$[A-Za-z_]+$|\[[^\]]*\]?$|\{|\(|%s|\*+$|x+$|/|~|https?:|[\d.]+$|"
    r"0x[0-9a-f]+$)|REDACTED|^\W+$|^[\w.-]+@[\w.-]+:|\*\*\*|"
    r"\.(?:img|bin|log|txt|py|sh|tar|t?gz|zip|json|pdf|iso|rpm|deb|efi|cap)\b|"
    r"^(?:true|false|null|none|fail|failed|pass|passed|expired|authentication|required|"
    r"incorrect|prompt|login|reset|change\w*|not|the|and|for|to|from|with|is|as|in|on)"
    r"[\s.,;:)!?]*$",
    re.IGNORECASE,
)


class Credentials:
    """Passwords and tokens. One found in any ticket is then removed from all of them."""

    def __init__(self, cfg):
        self.forms = credential_patterns(
            cfg.get("admin_logins") or ["root", "admin", "administrator"],
            cfg.get("user_logins") or ["ubuntu", "test", "user"],
            cfg.get("known_passwords") or [],
        )
        self.values, self.seen = {}, {}

    def learn(self, text):
        for form in self.forms:
            for m in form.finditer(text):
                if PLACEHOLDER.search(m[2]):
                    continue
                v = m[2].strip("`,.;:)\\|*'\"")
                plain = len(v) < 6 or not re.search(r"[A-Za-z]", v)
                plain = plain or not re.search(r"[\d@#$!%^&]", v)
                plain = plain or re.search(r"[/=(]|^\d+\w?$", v)
                if not plain and not PLACEHOLDER.search(v):
                    self.values[v] = re.compile(
                        rf"(?<![A-Za-z0-9]){re.escape(v)}(?![A-Za-z0-9])"
                    )

    def hide(self, text):
        text = KNOWN_FORMS.sub(SECRET, text)
        for form in self.forms:
            at = 0
            while m := form.search(text, at):
                if PLACEHOLDER.search(m[2]):
                    at = m.start(2) + 1
                    continue
                text = text[: m.start(2)] + SECRET + text[m.end(2) :]
                at = m.start(2) + len(SECRET)
        for v in sorted(self.values, key=len, reverse=True):
            if v in text:
                text = self.values[v].sub(SECRET, text)
        return text


# ---- people, addresses, machines, ticket numbers -----------------------------------------------


def people_in(data):
    """Every (display name, e-mail address) in saved Jira answers, apps left out."""
    out = set()

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("displayName"), str) and x.get("accountType") != "app":
                out.add((x["displayName"], x.get("emailAddress") or ""))
            if x.get("field") in ("assignee", "reporter"):
                out.update((x[k], "") for k in ("fromString", "toString") if x.get(k))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(data)
    return out


OCTET = r"(?:\d{1,3}|[xX*]{1,3})"
LINK = re.compile(
    r"(?i)\b(?:https?|ftps?|sftp|ssh|git|smb|file|svn|tftp|scp|vnc|rdp)(?:%3a|:)"
    r"(?://|%2f%2f|\\/\\/)[^\s<>\"'`|\])}]+"
)
LOCAL = re.compile(r"(?i)^(?:\$|<|\{|%3c|localhost\b|127\.0\.0\.1\b)")
TOP = r"(?:com|net|org|io|edu|gov|info|dev|[a-z]{2})"
DOT = r"\\{0,2}\."
PRIVATE = (  # the ranges for private networks: whole addresses, or the last part left out
    rf"(?:(?:10|127)(?:{DOT}{OCTET}){{3}}|(?:172{DOT}(?:1[6-9]|2\d|3[01])|192{DOT}168|169{DOT}254"
    rf"|100{DOT}(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))(?:{DOT}{OCTET}){{1,2}})"
)
ADDRESSES = [
    (
        "[USER]",
        (
            r"\[~[^\]\s]+\]|\baccountid:[\w:-]{10,}|\b\d{6}:[0-9a-f]{8}-[0-9a-f-]{20,}"
            r"|\b[0-9a-f]{24}\b"
        ),
    ),
    (
        SECRET,
        (
            r"(?<![\w+=])(?=[a-z0-9+]*[A-Z])(?=[A-Z0-9+]*[a-z])(?=[A-Za-z+]*\d)"
            r"[A-Za-z0-9+]{40,}={0,2}(?![\w+=])"
        ),
    ),
    (
        SECRET,
        (
            r"(?<![\w+/=])(?=[a-z0-9+/]*[A-Z])(?=[A-Z0-9+/]*[a-z])(?=[A-Za-z+/]*\d)"
            r"[A-Za-z0-9+/]{100,}={0,2}(?![\w+/=])"
        ),
    ),
    (
        "[EMAIL]",
        (
            r"(?i)(?:mailto:)?(?<![\w.+-])[a-z0-9][\w.+-]*@(?!odata|redfish|message)"
            rf"(?:[\w-]+\.)+{TOP}\b"
        ),
    ),
    ("[SHARE]", r"(?<!\\)\\\\[A-Za-z][\w.-]*\\(?!\\)[^\s\"'|\])}]*"),
    (
        "[MAC]",
        r"(?i)(?<![0-9a-z:-])[0-9a-f]{2}([:-])(?:[0-9a-f]{2}\1){4}[0-9a-f]{2}(?![0-9a-z:-])",
    ),
    (
        "[IPV6]",
        r"(?i)(?<![0-9a-z:.])(?:[0-9a-f]{1,4}:){5,7}[0-9a-f]{1,4}(?![0-9a-z:])",
    ),
    (
        "[IPV6]",
        (
            r"(?i)(?<![0-9a-z:.])(?:fe80|fd[0-9a-f]{2}|2[0-9a-f]{3})(?::[0-9a-f]{0,4}){2,7}"
            r"(?![0-9a-z:])"
        ),
    ),
    ("[IP]", rf"(?<![\d.vV])(?!127\.0\.0\.1(?!\d)){PRIVATE}(?![\da-zA-Z]|\.\d)"),
    ("[IP]", r"(?<![\d.-])10(?:-\d{1,3}){3}(?![\d-])"),
    (
        "[PHONE]",
        r"(?<![\d.\w-])(?:\+?1[ .-])?\(?[2-9]\d{2}\)?[ .-][2-9]\d{2}[ .-]\d{4}(?![\d\w.-])",
    ),
]
ADDRESSES = [(tag, re.compile(p)) for tag, p in ADDRESSES]
PLAIN_MAC = re.compile(r"(?i)(?<![0-9a-z])[0-9a-f]{12}(?![0-9a-z])")
NAMED_MAC = re.compile(
    rf"(?i)\bmac(?:[ _-]?addr(?:ess(?:es)?)?)?\b\W{{1,5}}(?:{PLAIN_MAC.pattern[4:]}\W{{0,3}})+"
)
# a login at a machine, not a unit of systemd (name@1.service) or a device-tree node (mux@70)
AT_HOST = re.compile(
    r"(?<![\w.])([a-z][a-z0-9.-]+|\[NAME\])@(?!vmkernel|[\w.-]*\.(?:service|timer)\b)"
    r"(?:\[HOST\]|(?=[A-Za-z0-9.-]*[g-zG-Z-])[A-Za-z0-9][A-Za-z0-9.-]*)"
    r"(?:-?\[HOST\])*"
)
FULL_HOST = re.compile(
    r"(?i)(?<![\w.@/-])(?:[a-z0-9-]+\.){2,}(?:com|net|org|io|corp|local|internal)\b"
)
HOME = re.compile(
    r"(?i)((?:/(?:home|users|proj)|\\users\\?)[/\\])(?!(?:admin|root|ubuntu|user|public)\b)"
    r"(?![$<{%\[])([\w.-]+)"
)
SERIAL = re.compile(
    r"(?i)\b(serial(?:[ _-]?(?:number|no\.?|num))?|s/?n)\b([\"'* |]*[:=#]*[\"'* |]*)"
    r"(?!\[)(?=[\w-]*\d)([A-Z0-9][\w-]{7,})"
)
TICKET = re.compile(
    r"\b((?!CWE|DDR|CVE|JESD|JEP|SHA)[A-Z]{3,15})-(\d{4,8})\b(?!-\d|\.\d)"
)
LINKED_TICKET = re.compile(r"[A-Z][A-Z0-9]+-(\d{4,8})(?!\d)")
RACK = re.compile(r"(?i)\b(racks?[ :#=_*-]{1,4})([a-k]\d\d)(?![a-z0-9])")
INITIAL = re.compile(r"\[NAME\],? [A-Z]\.(?=[\s,)]|$)")
VALUE = re.compile(r"(?<![\w-])[A-Za-z0-9][\w-]{7,}")
NUMBER = re.compile(r"(?<![\w.])\d{4,8}(?!\w|\.\d)")
PLACE = re.compile(r"(?<![A-Za-z0-9-])[A-Ka-k]\d\d(?![A-Za-z0-9])")
GREETING = re.compile(r"(?i)\b(hi|hello|dear|thanks|cc)([ ,:]+)([a-z]{3,})(?![\w-])")
LETTER = r"[^\W\d_]"
WORD = re.compile(rf"(?<![^\W_]){LETTER}{LETTER}+(?!{LETTER})")
MANY = re.compile(
    r"(?:\bO['’])?\[NAME\](?:(?:, ?|[ ._'’-])(?:[A-Z]\.? |O['’])?\[NAME\])*"
)
BESIDE = re.compile(
    r"\[NAME\],?[ '’-](?P<a>[A-Z][a-z]+)(?![\w-])|(?<![\w-])(?P<b>[A-Z][a-z]+),?[ '’-]\[NAME\]"
)


class Masker:
    """``people``: (display name, e-mail) pairs; ``texts``: used to tell a name from a word.

    ``more``: other texts that will be masked, read for serial numbers only; ``projects``: the
    Jira projects whose ticket numbers are taken out whatever their length.
    """

    def __init__(self, cfg, people, texts, more=(), projects=()):
        self.count = Counter()
        lower = Counter(
            w
            for t in texts
            for w in set(re.findall(r"(?<![\w.@/-])[a-z]{3,}(?![\w@])", t))
        )
        keep = {w.lower() for w in cfg.get("not_names") or []}
        usual = {w for w, n in lower.items() if n >= cfg.get("usual_word", 3)} | keep
        self.pairs, self.parts, self.logins, tokens = set(), set(), set(), set()
        extra = [(name, "") for name in cfg.get("people") or []]
        for name, mail in {*people, *extra}:
            w = re.split(
                r"[\s,.'’-]+",
                re.sub(r"\s*[(\[].*?[)\]]", "", name).strip(" ,.").lower(),
            )
            w = [x for x in w if x.isalpha()]
            if 2 <= len(w) <= 5:
                self.pairs |= {(w[0], w[-1]), (w[-1], w[0]), (w[0], w[1]), (w[1], w[0])}
                self.parts |= set(w)
                tokens |= {x for x in w if len(x) >= 3}
                self.logins |= {w[-1] + w[0][0], w[-1][0] + w[0]}
                # most logins are the start of the first name and the start of the last one
                for a, b in ((w[0], w[-1]), (w[-1], w[0])):
                    for n in range(1, len(a) + 1):
                        for k in range(3, len(b) + 1):
                            if n + k >= 8 or k == len(b):
                                self.logins.add(a[:n] + b[:k])
            self.logins.add(mail.split("@")[0].lower())
            if name and " " not in name.strip():
                self.logins.add(name.strip().lower())
        self.names = (tokens - usual) | {w.lower() for w in cfg.get("names") or []}
        self.logins = {x for x in self.logins if len(x) >= 5 and x not in usual}
        self.logins |= {w.lower() for w in cfg.get("logins") or []}
        self.hosts = [re.compile(p) for p in cfg.get("hosts") or []]
        self.serials = [re.compile(p) for p in cfg.get("serials") or []]
        self.values = {}
        for t in (*texts, *more):
            for form in (SERIAL, *self.serials):
                for m in form.finditer(t):
                    v = m[3] if form is SERIAL else m[0]
                    if len(set(v)) > 3:
                        self.values.setdefault(v, set()).add(t)
        # a value found in many tickets is the name of a part, not one machine's number
        self.values = {v for v, n in self.values.items() if len(n) <= 10}
        self.numbers, self.places = set(), set()
        self.forms = [re.compile(p) for p in cfg.get("name_forms") or []]
        self.secrets = [re.compile(p) for p in cfg.get("secrets") or []]
        self.sites = [re.compile(p) for p in cfg.get("sites") or []]
        self.projects = [re.compile(p) for p in cfg.get("tickets") or []]
        if projects:
            names = "|".join(sorted(map(re.escape, projects), key=len, reverse=True))
            self.projects.append(
                re.compile(rf"(?i)(?<![a-z0-9])({names})-(\d+)(?!\d|\.\d)")
            )
        self.shared = {"admin", "administrator", "root", "syslogd", "ubuntu"} | {
            w.lower() for k in ("admin_logins", "user_logins") for w in cfg.get(k) or []
        }
        self.paths = tuple(cfg.get("keep_paths") or ["/redfish/"])

    def put(self, form, tag, text):
        text, n = form.subn(tag, text)
        self.count[re.sub(r"^(?:\\\d)+-?", "", tag)] += n
        return text

    def link(self, m):
        u = m[0]
        end = re.search(r"[.,;:]*$", u)[0]
        head, _, rest = u.partition("//")
        _host, slash, path = rest.partition("/")
        if LOCAL.match(rest):
            return u
        self.count["[LINK]"] += 1
        self.numbers.update(LINKED_TICKET.findall(path))
        if (slash + path).lower().startswith(self.paths):
            return f"{head}//[HOST]{slash}{path}"
        return "[LINK]" + end

    def at_host(self, m):
        """``user@host``: only the names of shared accounts stay."""
        self.count["user@[HOST]"] += 1
        who = m[1].lower()
        own = who.isalpha() and len(who) >= 5 and who not in self.shared
        return ("[USER]" if own else m[1]) + "@[HOST]"

    def people(self, text):
        out, at, words = [], 0, list(WORD.finditer(text))
        for a, b in itertools.pairwise(words):
            if a.start() < at or (a[0].lower(), b[0].lower()) not in self.pairs:
                continue
            gap = text[a.end() : b.start()]
            near = gap and re.fullmatch(r"\s?,?[ ._'’-]?|[ ][A-Z]\.?[ ]|[ ]O['’]", gap)
            capital = a[0][0].isupper() and b[0][0].isupper()
            if near and (capital or gap in "._"):
                out += [text[at : a.start()], NAME]
                at = b.end()
                self.count["full name"] += 1
        text = "".join(out) + text[at:]

        def one(m):
            w = m[0].lower()
            # RAM or PEI is no person, whoever is called so
            written = m[0][0].isupper() and not (m[0].isupper() and len(w) < 5)
            known = w in self.names and (written or len(w) >= 6)
            if known or w in self.logins:
                self.count["name or login"] += 1
                return NAME
            return m[0]

        def login(m):
            w = m[0].rstrip(".-_").lower()
            if w not in self.logins and w.rstrip("0123456789") not in self.logins:
                return m[0]
            self.count["name or login"] += 1
            return NAME + m[0][len(w) :]

        text = re.sub(r"(?<![A-Za-z0-9])[A-Za-z][\w.-]{3,}", login, text)
        text = MANY.sub(NAME, WORD.sub(one, text))

        def beside(m):
            w = m["a"] or m["b"]
            if w.lower() not in self.parts:
                return m[0]
            self.count["beside a name"] += 1
            return NAME

        # a name that is also a word, or an initial, next to one that was found
        return INITIAL.sub(NAME, BESIDE.sub(beside, text))

    def __call__(self, text):
        for form in self.secrets:
            text = self.put(form, SECRET, text)
        text = LINK.sub(self.link, text)
        for tag, form in ADDRESSES:
            text = self.put(form, tag, text)
        text = NAMED_MAC.sub(lambda m: self.put(PLAIN_MAC, "[MAC]", m[0]), text)
        for form in self.sites:
            text = self.put(form, "[LINK]", text)
        for form in self.serials:
            text = self.put(form, "[SN]", text)
        text = self.put(SERIAL, r"\1\2[SN]", text)
        text = VALUE.sub(self.known_serial, text)
        text = RACK.sub(self.rack, text)
        for form in self.hosts:
            text = self.put(form, "[HOST]", text)
        text = self.put(FULL_HOST, "[HOST]", text)
        text = AT_HOST.sub(self.at_host, text)
        text = HOME.sub(self.home, text)
        for form in self.forms:
            text = self.put(form, NAME, text)
        text = GREETING.sub(self.greeting, self.people(text))
        for form in (*self.projects, TICKET):
            text = form.sub(self.ticket, text)
        return text

    def known_serial(self, m):
        if m[0] not in self.values:
            return m[0]
        self.count["[SN]"] += 1
        return "[SN]"

    def home(self, m):
        if m[2].lower() in self.shared:
            return m[0]
        self.count["[USER]"] += 1
        return m[1] + "[USER]"

    def rack(self, m):
        self.count["[HOST]"] += 1
        self.places.add(m[2].upper())
        return m[1] + "[HOST]"

    def greeting(self, m):
        known = m[3][0].isupper() and m[3].lower() in self.parts
        return f"{m[1]}{m[2]}{NAME}" if known else m[0]

    def ticket(self, m):
        self.count["[N]"] += 1
        self.numbers.add(m[2])
        return f"{m[1]}-[N]"

    def row(self, title, evidence, similar):
        """The three parts of one prompt.

        A ticket number or a place in a rack is also taken out where it stands alone.
        """
        self.numbers, self.places = set(), set()
        parts = [self(title), self(evidence), *map(self.quote, similar)]
        alone = {n for n in self.numbers if len(n) > 3}

        def last(text):
            text = NUMBER.sub(lambda m: "[N]" if m[0] in alone else m[0], text)
            text = re.sub(r"\[N\]/\d{3,8}(?!\w)", "[N]/[N]", text)
            places = self.places
            return PLACE.sub(
                lambda m: "[HOST]" if m[0].upper() in places else m[0], text
            )

        title, evidence, *similar = map(last, parts)
        return title, evidence, similar

    def quote(self, line):
        """A line about a solved ticket: its project and team stay."""
        head, sep, text = line.partition("]")
        team, colon, text = text.partition(": ")
        return head + sep + team + colon + self(text)
