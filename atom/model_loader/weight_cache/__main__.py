# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""python -m atom.model_loader.weight_cache status|shutdown"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import sys
import time

from atom.model_loader.weight_cache.preload import (
    _hold_unused,
    forget_uncacheable,
    launch_engine,
    stop_daemon,
)
from atom.model_loader.weight_cache.transport import (
    _ping,
    daemon_state,
    running_daemons,
    socket_dir,
)


def _running_daemons() -> dict:
    """{main pid: [(a GPU's name, its state), ...]} of this user's daemons
    here."""
    launches: dict = {}
    for path in running_daemons():
        st = daemon_state(path) or {}
        launches.setdefault(
            st.get("daemon_pid") or f"? (process {st.get('pid')})", []
        ).append((path, st))
    return launches


def _age(seconds: float) -> str:
    return str(datetime.timedelta(seconds=max(int(seconds), 0)))


def _status(launches: dict) -> None:
    now = time.time()
    for main_pid, gpus in launches.items():
        st0 = gpus[0][1]
        print(f"daemon pid {main_pid}: {st0.get('model', '?')}")
        print(
            f"  up {_age(now - st0.get('started', now))}, exits after "
            f"{st0.get('idle_timeout_s', '?')}s idle; log {st0.get('log') or '-'}"
        )
        for path, st in sorted(gpus, key=lambda g: str(g[1].get("name"))):
            line = f"  {st.get('name', '?')}: {st.get('state', '?')}"
            if st.get("state") == "serving":
                try:
                    r = _ping(path, timeout=5)
                    line += f", {st.get('bytes', 0) / (1 << 30):.1f} GiB, {r.get('clients', '?')} server(s) connected"
                    if r.get("clients") == 0:
                        line += f", idle {_age(r.get('idle_s', 0))}"
                    if r.get("filling"):
                        line += ", PLACEHOLDERS (its first load is being written)"
                    if r.get("poisoned"):
                        line += ", WEIGHTS NOT AS LOADED (a load under way or failed, or a server wrote them): not given out"
                    if r.get("stopped"):
                        line += ", STOPPED (until a load or a restore)"
                    if r.get("unfollowed"):
                        line += ", A SERVER COULD NOT GO ON (load the checkpoint again)"
                except Exception as e:  # noqa: BLE001
                    line += f", not answering ({e})"
            else:
                line += f" for {_age(now - st.get('since', now))}"
            print(f"{line}; gpu {st.get('gpu', '?')}")


def _shutdown(launches: dict, force: bool) -> int:
    rc = 0
    for main_pid, gpus in launches.items():
        servers = 0  # each server connects once per GPU
        for path, _ in gpus:
            with contextlib.suppress(Exception):
                servers = max(servers, _ping(path, timeout=5).get("clients", 0))
        if servers and not force:
            # Their mappings outlive the daemon in practice, but HIP does not
            # promise that for memory whose exporter has exited.
            print(
                f"daemon pid {main_pid}: {servers} running server(s) use its weights; "
                "stop them first, or pass --force"
            )
            rc = 1
            continue
        holds = []
        try:
            if not force:
                # Held, so no server takes the weights before the stop.
                for path, _ in gpus:
                    conn, why = _hold_unused(path, wait_s=0)
                    holds.append(conn)
                    if why:
                        raise RuntimeError(f"{why}, or pass --force")
            for path, _ in gpus:
                stop_daemon(path)  # the first one stops the whole launch
        except Exception as e:  # noqa: BLE001
            print(f"daemon pid {main_pid}: {e}")
            rc = 1
            continue
        finally:
            for conn in holds:
                if conn is not None:
                    conn.close()
        note = (
            f"; {servers} running server(s) keep its weights until they exit"
            if servers
            else ""
        )
        print(f"stopped daemon pid {main_pid} ({len(gpus)} GPU(s)){note}")
    return rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m atom.model_loader.weight_cache",
        description="Show or stop this user's ATOM weight cache daemons on this machine.",
    )
    # daemon <launch file>: how a launch starts one, with what it recorded.
    parser.add_argument(
        "command",
        choices=("status", "shutdown", "daemon"),
        metavar="{status,shutdown}",
    )
    parser.add_argument("launch", nargs="?", help=argparse.SUPPRESS)
    parser.add_argument(
        "--force",
        action="store_true",
        help="shutdown: also the daemons that running servers use",
    )
    args = parser.parse_args(argv)
    if args.command == "daemon" and args.launch is None:
        parser.error("daemon takes the file a launch recorded (ATOM_PRELOAD)")
    if args.command != "daemon" and args.launch is not None:
        parser.error(f"unrecognized arguments: {args.launch}")
    if args.command == "daemon":
        # The GPU stack is behind it: `status` and `shutdown` run without.
        from atom.model_loader.weight_cache.daemon import run_daemon

        engine = launch_engine(args.launch)
        run_daemon(engine, engine.placeholders)
        return 0
    if args.command == "shutdown" and forget_uncacheable():
        print("forgot the loads found uncacheable")
    launches = _running_daemons()
    if not launches:
        print(f"no weight cache daemon running (in {socket_dir()})")
        return 0
    if args.command == "status":
        _status(launches)
        return 0
    return _shutdown(launches, args.force)


if __name__ == "__main__":
    sys.exit(main())
