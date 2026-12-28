#!/usr/bin/env python3
"""Manage the 1217l host's 2 MiB huge pages on an exclusively held tray.

Use the same local STATE_DIR throughout. Check and ready are read-only.
Reserve precedes launch. Restore follows shutdown, after all pages are free.
Only the wrapper is responsible for fencing other users and containers.
"""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile


TARGET = {"p": [410112, 410112], "d": [190195, 169229]}
POOLS = [Path(f"/sys/devices/system/node/node{i}/hugepages/hugepages-2048kB")
         for i in (0, 1)]
BOOT = Path("/proc/sys/kernel/random/boot_id")
NUMA = Path("/proc/sys/kernel/numa_balancing")
MEMINFO = Path("/proc/meminfo")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def identity(role):
    return dict(host=socket.gethostname(), boot=BOOT.read_text().strip(),
                role=role, target=TARGET[role])


def inspect_pools(headroom=None):
    counts = [int((p / "nr_hugepages").read_text()) for p in POOLS]
    free = [int((p / "free_hugepages").read_text()) for p in POOLS]
    mem = {k: int(v.split()[0]) for k, v in
           (line.split(":", 1) for line in MEMINFO.read_text().splitlines())}
    require(mem["Hugepagesize"] == 2048 and mem["HugePages_Total"] == sum(counts),
            "Expected 2 MiB pages on nodes 0 and 1 only. Inspect the tray configuration.")
    require(free == counts and not mem["HugePages_Rsvd"] and not mem["HugePages_Surp"],
            "Huge pages are in use, reserved or surplus. Wait for a fully idle tray.")
    if headroom is not None:
        require(all(n <= t for n, t in zip(counts, headroom)),
                "Existing pool exceeds the target. Refusing to shrink it.")
        need = 150 * 1024**2 + 2048 * (sum(headroom) - sum(counts))
        require(mem["MemAvailable"] >= need,
                f"Need {need / 1024**2:.1f} GiB available including 150 GiB headroom.")
    return counts


def save(path, state):
    # Publish a complete checkpoint before and after every kernel write.
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def verify(state, role, ready=False):
    require(all(state[k] == v for k, v in identity(role).items()),
            "State belongs to another host, boot, role or target. Inspect it manually.")
    before, expected = state["before"], state["expected"]
    require(len(before) == len(expected) == 2 and type(state["numa"]) is int
            and 0 <= state["numa"] <= 3 and all(
                type(b) is int and type(e) is int and 0 <= b <= e <= t
                for b, e, t in zip(before, expected, TARGET[role])), "Invalid saved settings.")
    phase = state["phase"]
    require(phase in ("reserving", "ready", "restoring"), "Invalid reservation phase.")
    require(phase != "ready" or (expected == TARGET[role] and state["moving"] is None),
            "Saved reservation does not match the full target. Inspect pages.json.")
    counts = inspect_pools(TARGET[role] if ready else None)
    # If interrupted after tee but before checkpointing, accept the exact endpoint
    # only for the marked node. Unknown intermediate values need manual review.
    if state["moving"] is not None and counts != expected:
        i = state["moving"]
        require(i in (0, 1) and phase != "ready", "Invalid saved transition.")
        expected = expected.copy()
        expected[i] = (before if phase == "restoring" else TARGET[role])[i]
    require(counts == expected, "Pool counts changed unexpectedly. Inspect before restoring.")
    state["expected"] = counts
    numa = int(NUMA.read_text())
    require(numa == state["numa"] or (not ready and phase == "ready" and numa == 0),
            "NUMA balancing changed unexpectedly. Inspect before proceeding.")
    if ready:
        require(phase == "ready", "Incomplete reservation. Run restore after shutdown.")
    return numa


def resize(path, state, goal):
    for i, target in enumerate(goal):
        if state["expected"][i] == target:
            continue
        verify(state, state["role"])
        state["moving"] = i
        save(path, state)
        knob = POOLS[i] / "nr_hugepages"
        try:
            subprocess.run(["sudo", "-n", "tee", str(knob)], input=f"{target}\n",
                           text=True, stdout=subprocess.DEVNULL, check=True)
        finally:
            # The kernel can grant fewer pages even if tee exits successfully.
            state["expected"][i] = int(knob.read_text())
            state["moving"] = None
            save(path, state)
        require(state["expected"][i] == target,
                f"Node {i} did not reach {target} pages. Check memory availability.")
    verify(state, state["role"])


def restore(path, state, role):
    current = verify(state, role)
    if current != state["numa"]:
        subprocess.run(["sudo", "-n", "sysctl", "-w",
                        f"kernel.numa_balancing={state['numa']}"], check=True)
        require(int(NUMA.read_text()) == state["numa"], "NUMA restore failed.")
    state.update(phase="restoring", moving=None)
    save(path, state)
    resize(path, state, state["before"])
    path.unlink()
    print(f"Restored pages {state['before']} and NUMA balancing {state['numa']}.")


def run(action, role, directory):
    path = directory / "pages.json"
    if path.exists():
        state = json.loads(path.read_text())
        if action == "restore":
            return restore(path, state, role)
        verify(state, role, ready=True)
    elif action == "restore":
        print("No saved reservation. Nothing to restore.")
        return
    else:
        require(action != "ready", "Missing pages.json. Reserve first on this host.")
        counts = inspect_pools(TARGET[role])
        state = dict(**identity(role), before=counts, expected=counts.copy(),
                     numa=int(NUMA.read_text()), phase="reserving", moving=None)
        if action == "check":
            print(f"Check passed. Free pages {counts}, target {TARGET[role]}, NUMA {state['numa']}.")
            return
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        save(path, state)
        try:
            resize(path, state, TARGET[role])
            state["phase"] = "ready"
            verify(state, role, ready=True)
            save(path, state)
        except (Exception, KeyboardInterrupt):
            restore(path, json.loads(path.read_text()), role)
            raise
    print(f"Ready. Free 2 MiB pages {TARGET[role]} on {state['host']}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "reserve", "ready", "restore"))
    parser.add_argument("role", choices=TARGET)
    parser.add_argument("directory", type=Path, metavar="STATE_DIR")
    args = parser.parse_args()
    try:
        run(args.action, args.role, args.directory)
    except (Exception, KeyboardInterrupt) as exc:
        parser.exit(1, f"pages.py failed ({exc or 'interrupted'}). Check permissions and host state. "
                       "Keep pages.json for restore after shutdown if present.\n")
