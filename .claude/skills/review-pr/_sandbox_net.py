# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The only ways out of an agent's sandbox: its exits, each a host and port.

Every agent (_sandbox.sh, SBX_EXITS) runs in a network namespace of its own,
_sandbox_run.py's, which holds a loopback and nothing else: no route, no resolver, and
no abstract UNIX socket of the host's (those belong to a network namespace). Its exits
(`exits`) are the model endpoint -- the one ANTHROPIC_BASE_URL names, else the agent's
default, DEFAULT_MODEL_URL -- and, for a live review, api.github.com:443 (GITHUB_API:
PR state, K1; the CI evidence that GitHub serves from other hosts the runner fetches
before, _ci.py). _sandbox_run.py relays them, copying
bytes and reading none of them, from its own process, outside the sandbox:

- a `Dialer` an exit, started before its main thread leaves the host's network, makes
  every connection to that host and port, from a thread on the host's network (a
  socket belongs to the namespace of the thread that made it), and to nothing else;
- `listen`, on the main thread once it is in the new namespace, binds each exit's port
  at the loopback addresses its host name resolves to in the sandbox (`addresses`: a
  loopback address of its own a name, which the sandbox's /etc/hosts, `hosts`, gives
  it; there is no other resolver); `relay` hands each connection taken there to its
  exit's Dialer. _net_test.sh shows, from a live and a replay sandbox, each exit
  answering and every other host -- by name and by address, a storage host GitHub
  redirects to, a host service, an abstract socket -- out of reach.

So ANTHROPIC_BASE_URL and gh's host are unchanged inside, and TLS runs end to end
between the agent and the exit, under the exit's own name and certificate. An exit
given as an IP address other than a loopback one has no name to point at the loopback,
and is refused.

    python3 -I _sandbox_net.py exits live|replay <model url, empty for the default>
        -> the exits as JSON ([[host, port], ...]), or exit 1
"""

import ipaddress
import json
import queue
import socket
import sys
import threading
import urllib.parse

DEFAULT_PORT = {"http": 80, "https": 443}
CHUNK = 1 << 16
# localhost's addresses in the sandbox, as on the host.
LOOPBACK = ("127.0.0.1", "::1")
# The loopback network every other name of an exit gets an address of its own in.
NAMED = ipaddress.ip_network("127.0.0.0/8")
# A live review's exit besides the model: GitHub's API, which gh reads PR state from.
GITHUB_API = ("api.github.com", 443)
# The endpoint Claude Code (the default agent) talks to when ANTHROPIC_BASE_URL is unset.
DEFAULT_MODEL_URL = "https://api.anthropic.com"
MODES = ("live", "replay")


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


def exits(mode, url):
    """A sandbox's exits, [host, port] each: the model endpoint `url` names (an empty
    `url`, ANTHROPIC_BASE_URL unset: DEFAULT_MODEL_URL's), and for a live review
    GITHUB_API."""
    if mode not in MODES:
        raise NetError(f"{mode!r} is not one of {', '.join(MODES)}")
    found = [list(endpoint(url or DEFAULT_MODEL_URL))]
    if mode == "live":
        found.append(list(GITHUB_API))
    addresses(found)  # an exit no name can serve: refused now
    return found


def checked(given):
    """`given` (JSON-decoded) as a list of (host, port) exits, or NetError."""
    if not isinstance(given, list):
        raise NetError(f"the exits {given!r} are not a list")
    out = []
    for exit_ in given:
        if (
            not isinstance(exit_, list)
            or len(exit_) != 2
            or not isinstance(exit_[0], str)
            or not exit_[0]
            or type(exit_[1]) is not int
            or not 0 < exit_[1] < 1 << 16
        ):
            raise NetError(f"the exit {exit_!r} is not [host, port]")
        out.append((exit_[0], exit_[1]))
    return out


def addresses(given):
    """{host: the loopback addresses its listeners take} for each host of `given`: a
    loopback address as it is, localhost at LOOPBACK, and every other name an address
    of NAMED of its own (hosts() points it there), none an exit's own address."""
    taken, out = set(LOOPBACK), {}
    for host, _ in given:
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            continue
        if not ip.is_loopback:
            raise NetError(
                f"the exit {host} is an address no name can point at the sandbox's "
                "loopback; name it by a host name, or a loopback address"
            )
        out[host] = (str(ip),)
        taken.add(str(ip))
    free = (str(a) for a in NAMED.hosts() if str(a) not in taken)
    for host, _ in given:
        if host not in out:
            out[host] = LOOPBACK if host == "localhost" else (next(free),)
    return out


def hosts(given):
    """The sandbox's /etc/hosts, its only resolver: localhost, and each exit's name at
    its own address (addresses)."""
    names = {"localhost": LOOPBACK}
    for host, addrs in addresses(given).items():
        try:
            ipaddress.ip_address(host)
        except ValueError:
            names[host] = addrs
    return "".join(f"{a} {host}\n" for host, addrs in names.items() for a in addrs)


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


class Dialer:
    """Connections to host:port, each made by a thread on the network this Dialer was
    made on: its own thread starts every connecting thread, and a thread is on the
    network of the thread that started it."""

    def __init__(self, host, port):
        self._address = (host, port)
        self._taken = queue.Queue()
        threading.Thread(target=self._serve, daemon=True).start()

    def put(self, taken):
        """Splice the connection `taken` to a new one to the endpoint."""
        self._taken.put(taken)

    def _serve(self):
        while True:
            taken = self._taken.get()
            threading.Thread(target=self._connect, args=(taken,), daemon=True).start()

    def _connect(self, taken):
        try:
            other = socket.create_connection(self._address)
        except OSError:
            taken.close()
            return
        splice(taken, other)


def relay(listener, hand):
    """Accept on `listener` until it is stopped, each connection handed to `hand`."""
    while True:
        try:
            taken, _ = listener.accept()
        except OSError:
            return
        hand(taken)


def listen(addrs, port):
    """A listening socket at each of `addrs` on `port`, on the network of the calling
    thread; an IPv6 address a kernel without IPv6 there cannot take is passed over, so
    the list may be empty (the caller refuses that)."""
    listeners = []
    for addr in addrs:
        family = socket.AF_INET6 if ":" in addr else socket.AF_INET
        listener = socket.socket(family, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((addr, port))
        except OSError:
            listener.close()
            if family == socket.AF_INET6:
                continue
            for taken in listeners:
                taken.close()
            raise
        listener.listen(64)
        listeners.append(listener)
    return listeners


def stop(listener):
    """Close a relay's listening socket, waking the accept it waits in."""
    try:
        listener.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    listener.close()


def main(argv):
    if len(argv) == 3 and argv[0] == "exits":
        try:
            found = exits(argv[1], argv[2])
        except NetError as exc:
            print(f"sandbox network: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(found))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
