#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# A replay's agents reach the model endpoint and nothing else (_sandbox.sh SBX_MODEL,
# _sandbox_net.py), in a real sandbox: a stub model server on the host's loopback,
# named by ANTHROPIC_BASE_URL as the runner's .env names a local one, answers from
# inside; github.com, by name and by address, and another service on the host's
# loopback do not; the sandbox's environment holds no proxy variable. The host itself
# reaches github.com, so the refusal inside is the sandbox's. A live review's sandbox
# shares the host's network and reaches it. Every check prints its line, held or not.
# On a runner that cannot open a bounded sandbox every case fails; it does not skip.
# Usage: bash _net_test.sh <skill dir>; exit 0 when every case holds.
set -uo pipefail
S="$1"
# Sandboxes are opened in a run's slice: this runs as one (_run.sh).
[ -n "${REVIEW_PR_RUN:-}" ] || exec bash "$S/_run.sh" bash "${BASH_SOURCE[0]}" "$@"
T=$(mktemp -d)
. "$S/_sandbox.sh"
sandbox_env || { echo "  ❌ no sandbox environment"; exit 1; }

# Two stub services on the host's loopback, the model and another; their ports are
# printed once both listen, and they run until this test ends (exec: SRV_PID is the
# server itself, which the kill below ends, not a shell it would outlive).
coproc SRV {
  exec python3 - 2>/dev/null <<'PY'
import http.server, threading
def server(body):
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_address[1]
print(server(b"model-ok"), server(b"not-the-model"), flush=True)
threading.Event().wait()
PY
}
read -r MODEL OTHER <&"${SRV[0]}"

PROBE="
import json, os, socket, urllib.request
def get(url):
    try:
        return urllib.request.urlopen(url, timeout=5).read().decode()
    except Exception as exc:
        return type(exc).__name__
def connect(host, port):
    try:
        socket.create_connection((host, port), timeout=5).close()
        return 'connected'
    except OSError as exc:
        return type(exc).__name__
print(json.dumps({
    'model': get(os.environ['ANTHROPIC_BASE_URL'] + '/v1/x'),
    'other': get('http://127.0.0.1:$OTHER/'),
    'github': connect('github.com', 443),
    'github_ip': connect('140.82.112.3', 443),
    'proxy': sorted(k for k in os.environ if k.lower().endswith('_proxy')),
    'hosts': open('/etc/hosts').read(),
}))"

run() {  # <case> <SBX_MODEL or ''>: the probe's JSON line to T/<case>.json, the sandbox's
  # outcome (sandbox_outcome) to T/<case>.rc
  local own="$T/$1.own"; mkdir -p "$own"
  SBX_MODEL="$2" sandbox_argv "$own" "$T" 60
  "${SBX[@]}" python3 -I -c "$PROBE" > "$T/$1.json" 2> "$T/$1.err"
  sandbox_outcome "$SBX_STATUS" > "$T/$1.rc"
}
export ANTHROPIC_BASE_URL="http://localhost:$MODEL" https_proxy=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9
sandbox_env
if sandbox_model; then
  run replay "$SBX_MODEL"
else
  echo setup > "$T/replay.rc"; : > "$T/replay.json"
fi
# An endpoint on a port under 1024 (https's 443): _sandbox_run.py listens on it for the sandbox.
mkdir -p "$T/low.own"
SBX_MODEL="localhost 443" sandbox_argv "$T/low.own" "$T" 60
"${SBX[@]}" python3 -I -c 'import json; print(json.dumps({"started": True}))' \
  > "$T/low.json" 2> "$T/low.err"
sandbox_outcome "$SBX_STATUS" > "$T/low.rc"
unset https_proxy HTTPS_PROXY
sandbox_env
run live ""

python3 - "$T" "$S" <<'PY'
import json, pathlib, socket, sys

T = pathlib.Path(sys.argv[1])
sys.path.insert(0, sys.argv[2])
import _sandbox_net
fails = 0


def facts(case):
    rc = (T / f"{case}.rc").read_text().strip()
    text = (T / f"{case}.json").read_text().strip()
    return rc, (json.loads(text) if text else {})


def check(name, ok, case):
    global fails
    if ok:
        print(f"  ✅ {name}")
        return
    fails = 1
    rc, got = facts(case) if (T / f"{case}.json").exists() else (None, {})
    err = (T / f"{case}.err").read_text()[-600:] if (T / f"{case}.err").exists() else ""
    print(f"  ❌ {name}: outcome {rc}, reported {got}, stderr: {err!r}")


try:
    socket.create_connection(("github.com", 443), timeout=5).close()
    host = True
except OSError:
    host = False
check("control: the host itself reaches github.com:443", host, "live")
rc, got = facts("replay")
check("replay: the model endpoint ANTHROPIC_BASE_URL names answers from inside",
      rc == "agent:0" and got.get("model") == "model-ok", "replay")
check("replay: github.com:443 is unreachable by name",
      rc == "agent:0" and got.get("github") not in (None, "connected"), "replay")
check("replay: github.com's address is unreachable",
      rc == "agent:0" and got.get("github_ip") not in (None, "connected"), "replay")
check("replay: another service on the host's loopback is unreachable",
      rc == "agent:0" and got.get("other") not in (None, "not-the-model"), "replay")
check("replay: no proxy variable reaches the sandbox", rc == "agent:0" and got.get("proxy") == [], "replay")
check("replay: the sandbox's /etc/hosts points the endpoint's name at its loopback",
      rc == "agent:0" and got.get("hosts") == _sandbox_net.hosts("localhost"), "replay")
rc, got = facts("low")
check("replay: an endpoint on a port under 1024 (443) is served inside",
      rc == "agent:0" and got == {"started": True}, "low")
rc, got = facts("live")
check("live: a live review's sandbox shares the host's network and resolver (github.com:443)",
      rc == "agent:0" and got.get("github") == "connected", "live")
sys.exit(fails)
PY
rc=$?
{ kill "$SRV_PID"; wait "$SRV_PID"; } 2>/dev/null
rm -rf "$T"
exit "$rc"
