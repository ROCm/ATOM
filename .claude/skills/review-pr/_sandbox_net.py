# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The one way out of a sandbox with no network: the model backend's endpoint.

A replay's agents (_sandbox.sh, SBX_MODEL) run in a network namespace of their own,
which holds a loopback and nothing else: no route to GitHub, to the host's loopback
or to anything on the network. The model backend is reached through two relays that
copy bytes and read none of them:

- outside, in _sandbox_run.py (the host's network): `forward` listens on a unix socket
  in the agent's private filesystem and connects each connection it takes to the
  model endpoint, host and port, and to nothing else;
- inside, as the sandbox's first process (`bridge`): it listens on the endpoint's port
  at the loopback addresses the endpoint's host name resolves to in the sandbox (its
  /etc/hosts, `hosts`, names it the loopback), connects each connection to that unix
  socket, and runs the agent; its exit code is the agent's.

So ANTHROPIC_BASE_URL is unchanged inside, and TLS, when the endpoint speaks it, runs
end to end between the agent and the endpoint, the endpoint's own name and
certificate. An endpoint given as an IP address other than a loopback one has no name
to point at the loopback, and is refused.

    python3 -I _sandbox_net.py endpoint <url>     -> "<host> <port>", or exit 1
    python3 -I _sandbox_net.py bridge <socket> <host> <port> -- <command...>

The bridge's exit code is the command's; a bridge that cannot listen is 125, the
sandbox's own failure (_sandbox_run.py), never one the run reads as the agent's.
"""

import ipaddress
import os
import socket
import subprocess
import sys
import threading
import urllib.parse

DEFAULT_PORT = {"http": 80, "https": 443}
CHUNK = 1 << 16
SETUP_FAILED = 125
# The loopback addresses a host name points at in the sandbox (hosts()).
LOOPBACK = ("127.0.0.1", "::1")


class NetError(Exception):
    """The endpoint cannot be reached this way; the message says why."""


def endpoint(url):
    """(host, port) of an http(s) URL, as urllib.parse reads it."""
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port or DEFAULT_PORT.get(parts.scheme)
    except ValueError as exc:
        raise NetError(f"{url!r} is not a URL: {exc}") from exc
    if parts.scheme not in DEFAULT_PORT or not parts.hostname or not port:
        raise NetError(f"{url!r} names no http(s) host and port")
    return parts.hostname, port


def listen_at(host):
    """The addresses the bridge listens at for `host`: a loopback address as it is, a
    name at every LOOPBACK address (hosts() points the name there)."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return LOOPBACK
    if not ip.is_loopback:
        raise NetError(
            f"the model endpoint {host} is an address no name can point at the "
            "sandbox's loopback; name it by a host name, or a loopback address"
        )
    return (str(ip),)


def hosts(host):
    """The sandbox's /etc/hosts: localhost and the endpoint's name at the loopback."""
    names = " ".join(dict.fromkeys(("localhost", host)))
    return "".join(f"{addr} {names}\n" for addr in LOOPBACK)


def pump(src, dst):
    """Copy src to dst until src ends, then end dst's writing side."""
    try:
        while True:
            data = src.recv(CHUNK)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass  # a reset on either side ends this connection, as an end of data does
    finally:
        for sock, how in ((dst, socket.SHUT_WR), (src, socket.SHUT_RD)):
            try:
                sock.shutdown(how)
            except OSError:
                pass


def splice(a, b):
    """Two pumps, one each way; both sockets closed once both are done."""
    one = threading.Thread(target=pump, args=(a, b), daemon=True)
    two = threading.Thread(target=pump, args=(b, a), daemon=True)
    one.start()
    two.start()

    def close():
        one.join()
        two.join()
        a.close()
        b.close()

    threading.Thread(target=close, daemon=True).start()


def relay(listener, connect):
    """Accept on `listener` for ever, each connection spliced to a new `connect()`; a
    connection that cannot be made closes the one taken."""
    while True:
        try:
            taken, _ = listener.accept()
        except OSError:
            return
        try:
            other = connect()
        except OSError:
            taken.close()
            continue
        splice(taken, other)


def forward(directory, name, host, port):
    """Outside: a unix socket `name` in `directory` whose every connection goes to
    host:port. Returns the listening socket (stop() it); the relay runs in a thread.
    Bound by its name from within the directory: a socket's path is at most 107 bytes,
    and the agent's directory on a runner may be deeper than that."""
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    here = os.open(".", os.O_RDONLY)
    try:
        os.chdir(directory)
        listener.bind(name)
        os.chmod(name, 0o600)
    finally:
        os.fchdir(here)
        os.close(here)
    listener.listen(64)
    threading.Thread(
        target=relay,
        args=(listener, lambda: socket.create_connection((host, port))),
        daemon=True,
    ).start()
    return listener


def stop(listener):
    """Close a relay's listening socket, waking the accept it waits in."""
    try:
        listener.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    listener.close()


def unix(path):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(path)
    return sock


def bridge(path, host, port, command):
    """Inside: listen on host:port at the loopback, relay to the unix socket `path`,
    run `command`; its exit code, or 125 when it cannot listen."""
    try:
        listen(path, host, port)
    except (NetError, OSError) as exc:
        print(f"sandbox network: {exc}", file=sys.stderr)
        return SETUP_FAILED
    return subprocess.run(command, check=False).returncode


def listen(path, host, port):
    """The bridge's listeners, each relayed to the unix socket `path` in a thread."""
    for addr in listen_at(host):
        family = socket.AF_INET6 if ":" in addr else socket.AF_INET
        listener = socket.socket(family, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((addr, port))
        except OSError:
            if family == socket.AF_INET6:
                continue  # a kernel without IPv6 in the namespace: no ::1 to serve
            raise
        listener.listen(64)
        threading.Thread(
            target=relay, args=(listener, lambda: unix(path)), daemon=True
        ).start()


def main(argv):
    if len(argv) >= 6 and argv[0] == "bridge" and argv[4] == "--":
        if not argv[3].isdigit():
            print(f"sandbox network: port {argv[3]!r}", file=sys.stderr)
            return SETUP_FAILED
        return bridge(argv[1], argv[2], int(argv[3]), argv[5:])
    if len(argv) == 2 and argv[0] == "endpoint":
        try:
            host, port = endpoint(argv[1])
            listen_at(host)
        except NetError as exc:
            print(f"sandbox network: {exc}", file=sys.stderr)
            return 1
        print(host, port)
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
