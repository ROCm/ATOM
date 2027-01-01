# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Serves the made-up tickets of tickets.jsonl the way Jira does, so the whole data path runs here.

python3 example/fake_jira.py --port 8089
"""

from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

TICKETS = Path(__file__).with_name("tickets.jsonl")
PAGE = 1  # changes per page, small so that paging is used


def server(port=0):
    tickets = {}
    for line in TICKETS.read_text().splitlines():
        t = json.loads(line)
        tickets[t["issue"]["key"]] = t

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            m = re.fullmatch(r"/rest/api/3/issue/([\w-]+)(/changelog)?", url.path)
            t = tickets.get(m[1]) if m else None
            if not self.headers.get("Authorization"):
                return self.answer(401, {})
            if t is None:
                return self.answer(404, {})
            if not m[2]:
                return self.answer(200, t["issue"])
            at = int(parse_qs(url.query)["startAt"][0])
            rows = t["changelog"][at : at + PAGE]
            last = at + PAGE >= len(t["changelog"])
            page = {"values": rows, "total": len(t["changelog"]), "isLast": last}
            return self.answer(200, page)

        def answer(self, code, data):
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8089)
    server(p.parse_args().port).serve_forever()
