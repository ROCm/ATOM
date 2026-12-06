# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The one way out of a sandbox with no network: the model backend's endpoint.

A replay's agents (_sandbox.sh, SBX_MODEL) run in a network namespace of their own,
_sandbox_run.py's, which holds a loopback and nothing else. _sandbox_run.py relays it,
copying bytes and reading none of them, from its own process, outside the sandbox:

- `Dialer`, started before its main thread leaves the host's network, makes every
  connection to the model endpoint, host and port, from a thread on the host's network
  (a socket belongs to the namespace of the thread that made it), and to nothing else;
- `listen`, on the main thread once it is in the new namespace, binds the endpoint's
  port at the loopback addresses the endpoint's host name resolves to in the sandbox
  (its /etc/hosts, `hosts`, names it the loopback); `relay` hands each connection taken
  there to the Dialer. _net_test.sh shows, from a replay's sandbox, the endpoint
  answering and GitHub (by name and address) and another host service out of reach.

So ANTHROPIC_BASE_URL is unchanged inside, and TLS, when the endpoint speaks it, runs
end to end between the agent and the endpoint, the endpoint's own name and
certificate. An endpoint given as an IP address other than a loopback one has no name
to point at the loopback, and is refused.

    python3 -I _sandbox_net.py endpoint <url>     -> "<host> <port>", or exit 1
"""

import ipaddress
import queue
import socket
import sys
import threading
import urllib.parse

DEFAULT_PORT = {"http": 80, "https": 443}
CHUNK = 1 << 16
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
    """The addresses the sandbox's listeners take for `host`: a loopback address as it
    is, a name at every LOOPBACK address (hosts() points the name there)."""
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
