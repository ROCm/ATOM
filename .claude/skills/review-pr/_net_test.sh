#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Every agent's sandbox reaches its exits and nothing else (_sandbox.sh SBX_EXITS,
# _sandbox_net.py), in a real sandbox. A replay's one exit is the model endpoint: a stub
# model server on the host's loopback, named by ANTHROPIC_BASE_URL as the runner's .env
# names a local one, answers from inside. A live review's exits are that and
# api.github.com:443, which answers over TLS under its own name and certificate. From
# either: github.com and a storage host GitHub redirects artifacts and logs to
# (BLOB), by name and by address, another service on the host's loopback and an
# abstract UNIX socket the host listens on do not answer; the environment holds no
# proxy variable; the hosts file is the exits' alone and the host's resolver file is
# not there. The host itself reaches github.com and the storage host, so each refusal
# inside is the sandbox's. Every check prints its line, held or not. On a runner that
# cannot open a bounded sandbox every case fails; it does not skip.
# Usage: bash _net_test.sh <skill dir>; exit 0 when every case holds.
set -uo pipefail
S="$1"
# Sandboxes are opened in a run's slice: this runs as one (_run.sh).
[ -n "${REVIEW_PR_RUN:-}" ] || exec bash "$S/_run.sh" bash "${BASH_SOURCE[0]}" "$@"
T=$(mktemp -d)
. "$S/_sandbox.sh"
sandbox_env || { echo "  ❌ no sandbox environment"; exit 1; }
# A storage host GitHub's API redirects an artifact's zip and a job's log to
# (actions/artifacts/<id>/zip, actions/jobs/<id>/logs: 302 to productionresultssa<N>).
BLOB=productionresultssa0.blob.core.windows.net

# Two stub services on the host's loopback, the model and another, and an abstract UNIX
# socket; their ports and the socket's name are printed once all listen, and they run
# until this test ends (exec: SRV_PID is the server itself, which the kill below ends,
# not a shell it would outlive).
coproc SRV {
  exec python3 - 2>/dev/null <<'PY'
import http.server, os, socket, threading
def server(body):
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_address[1]
name = f"review-pr-net-test-{os.getpid()}"
abstract = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
abstract.bind("\0" + name)
abstract.listen(4)
print(server(b"model-ok"), server(b"not-the-model"), name, flush=True)
threading.Event().wait()
PY
}
read -r MODEL OTHER ABSTRACT <&"${SRV[0]}"
# The addresses, as the host resolves them: the sandbox is asked to reach them by number.
read -r GITHUB_IP BLOB_IP < <(python3 -c '
import socket, sys
print(*(socket.gethostbyname(h) for h in sys.argv[1:]))' github.com "$BLOB")

PROBE="
import json, os, socket, ssl, urllib.request
def get(url):
    try:
        return urllib.request.urlopen(url, timeout=10).read().decode()
    except Exception as exc:
        return type(exc).__name__
def tls(host):
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection((host, 443), timeout=10) as raw:
            with ctx.wrap_socket(raw, server_hostname=host) as s:
                s.sendall(('GET /zen HTTP/1.1\r\nHost: %s\r\nUser-Agent: review-pr-net-test\r\nConnection: close\r\n\r\n' % host).encode())
                return s.recv(12).decode()
    except Exception as exc:
        return type(exc).__name__
def connect(host, port):
    try:
        socket.create_connection((host, port), timeout=5).close()
        return 'connected'
    except OSError as exc:
        return type(exc).__name__
def abstract(name):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect('\0' + name)
        return 'connected'
    except OSError as exc:
        return type(exc).__name__
    finally:
        s.close()
print(json.dumps({
    'model': get(os.environ['ANTHROPIC_BASE_URL'] + '/v1/x'),
    'api': tls('api.github.com'),
    'other': get('http://127.0.0.1:$OTHER/'),
    'github': connect('github.com', 443),
    'github_ip': connect('$GITHUB_IP', 443),
    'blob': connect('$BLOB', 443),
    'blob_ip': connect('$BLOB_IP', 443),
    'abstract': abstract('$ABSTRACT'),
    'proxy': sorted(k for k in os.environ if k.lower().endswith('_proxy')),
    'hosts': open('/etc/hosts').read(),
    'resolver': os.path.exists('/etc/resolv.conf'),
}))"

run() {  # <case> <mode>: the probe's JSON line to T/<case>.json, the sandbox's outcome
  # (sandbox_outcome) to T/<case>.rc, its exits to T/<case>.exits
  local own="$T/$1.own"; mkdir -p "$own"
  if ! sandbox_exits "$2" 2> "$T/$1.err"; then
    echo setup > "$T/$1.rc"; : > "$T/$1.json"; echo '[]' > "$T/$1.exits"; return
  fi
  printf '%s' "$SBX_EXITS" > "$T/$1.exits"
  sandbox_argv "$own" "$T" 60
  "${SBX[@]}" python3 -I -c "$PROBE" > "$T/$1.json" 2> "$T/$1.err"
  sandbox_outcome "$SBX_STATUS" > "$T/$1.rc"
}
export ANTHROPIC_BASE_URL="http://localhost:$MODEL" https_proxy=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9
sandbox_env
run replay replay
run live live
# An exit on a port under 1024 (https's 443): _sandbox_run.py listens on it for the sandbox.
mkdir -p "$T/low.own"
SBX_EXITS='[["localhost", 443]]' sandbox_argv "$T/low.own" "$T" 60
"${SBX[@]}" python3 -I -c 'import json; print(json.dumps({"started": True}))' \
  > "$T/low.json" 2> "$T/low.err"
sandbox_outcome "$SBX_STATUS" > "$T/low.rc"

python3 - "$T" "$S" "$GITHUB_IP" "$BLOB" "$BLOB_IP" "$MODEL" <<'PY'
import json, os, pathlib, socket, sys

T = pathlib.Path(sys.argv[1])
sys.path.insert(0, sys.argv[2])
import _sandbox_net
GITHUB_IP, BLOB, BLOB_IP = sys.argv[3:6]
MODEL = int(sys.argv[6])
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


def reaches(host, addr):
    try:
        socket.create_connection((addr, 443), timeout=5).close()
        return True
    except OSError:
        return False


check("control: the host itself reaches github.com:443", reaches("github.com", GITHUB_IP), "live")
check(f"control: the host itself reaches {BLOB}:443", reaches(BLOB, BLOB_IP), "live")
# The host's resolver file, where it is a link out of /etc (systemd-resolved's stub under
# /run): nothing binds it into a sandbox, whose names are its hosts file's alone.
outside = not os.path.realpath("/etc/resolv.conf").startswith("/etc/")
for case in ("replay", "live"):
    rc, got = facts(case)
    ran = rc == "agent:0"
    exits = _sandbox_net.checked(json.loads((T / f"{case}.exits").read_text()))
    check(f"{case}: the model endpoint ANTHROPIC_BASE_URL names answers from inside",
          ran and got.get("model") == "model-ok", case)
    check(f"{case}: github.com:443 is unreachable by name",
          ran and got.get("github") not in (None, "connected"), case)
    check(f"{case}: github.com's address is unreachable",
          ran and got.get("github_ip") not in (None, "connected"), case)
    check(f"{case}: GitHub's storage host {BLOB} is unreachable by name",
          ran and got.get("blob") not in (None, "connected"), case)
    check(f"{case}: GitHub's storage host's address is unreachable",
          ran and got.get("blob_ip") not in (None, "connected"), case)
    check(f"{case}: another service on the host's loopback is unreachable",
          ran and got.get("other") not in (None, "not-the-model"), case)
    check(f"{case}: an abstract UNIX socket the host listens on is unreachable",
          ran and got.get("abstract") not in (None, "connected"), case)
    check(f"{case}: no proxy variable reaches the sandbox", ran and got.get("proxy") == [], case)
    check(f"{case}: the sandbox's /etc/hosts names its exits alone",
          ran and got.get("hosts") == _sandbox_net.hosts(exits), case)
    check(f"{case}: the host's resolver file is not in the sandbox"
          + ("" if outside else " (the host's is in /etc: the hosts file decides)"),
          ran and (got.get("resolver") is False or not outside), case)
MODEL_EXIT = ("localhost", MODEL)
rc, got = facts("replay")
check("replay: its one exit is the model endpoint",
      _sandbox_net.checked(json.loads((T / "replay.exits").read_text())) == [MODEL_EXIT],
      "replay")
# An HTTP status line, whatever the status, is GitHub answering over a verified TLS
# connection; anything else is the exception that stopped it.
check("replay: api.github.com is unreachable",
      rc == "agent:0" and got.get("api") not in (None, "") and not got["api"].startswith("HTTP/"),
      "replay")
rc, got = facts("live")
check("live: its exits are the model endpoint and api.github.com:443",
      _sandbox_net.checked(json.loads((T / "live.exits").read_text()))
      == [MODEL_EXIT, _sandbox_net.GITHUB_API], "live")
check("live: api.github.com answers over TLS, under its own name and certificate",
      rc == "agent:0" and got.get("api", "").startswith("HTTP/1.1 "), "live")
rc, got = facts("low")
check("an exit on a port under 1024 (443) is served inside",
      rc == "agent:0" and got == {"started": True}, "low")
sys.exit(fails)
PY
rc=$?
{ kill "$SRV_PID"; wait "$SRV_PID"; } 2>/dev/null
rm -rf "$T"
exit "$rc"
