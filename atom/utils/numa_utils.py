# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors
# Copyright (c) 2026 ATOM Project Contributors

"""CPU placement for GPU worker processes: NUMA binding and the ATen thread cap.

Pin each GPU worker to the CPU cores and preferred memory of its GPU's local
NUMA node: the node sysfs gives the PCI address HIP reports for the worker's
device (``pci_topology.gpu_pci_bdf``). HIP numbers GPUs in KFD order, not in
the PCI order system tools (amdsmi, rocm-smi, ``/sys/class/drm``) list them
in, and its visible-device masks renumber them again, so the node is never
derived from an ordinal. A GPU sysfs names no node for is left unbound, with
the reason; an explicit per-device node list overrides the lookup.

Public entry points: :func:`numa_bind_to_node` and :func:`cap_worker_threads`,
called once at worker start. The binding's knobs live in :mod:`atom.utils.envs`
(``ATOM_NUMA_BIND``, ``ATOM_NUMA_NODE``, ``ATOM_NUMA_BIND_L3``: one L3 domain of
the node a GPU). The thread cap runs whether or not
the worker is bound; the launcher's ``OMP_NUM_THREADS`` / ``MKL_NUM_THREADS``
override it.
"""

import ctypes
import logging
import os
import re
from pathlib import Path

import torch

from atom.utils import envs
from atom.utils.pci_topology import PCI_SYSFS_ROOT, gpu_pci_bdf

logger = logging.getLogger("atom")

TASKS_DIR = Path("/proc/self/task")
CPU_SYSFS_ROOT = Path("/sys/devices/system/cpu")

# ATen intra-op threads of a worker that shares its host with other ranks
# (`cap_worker_threads`).
WORKER_INTRA_OP_THREADS = 4


def _parse_cpulist(s: str) -> set[int]:
    """Parse a sysfs cpulist string (e.g. ``"0-63,128-191"``) into a set."""
    out: set[int] = set()
    for part in s.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def _node_cpus(node: int) -> set[int]:
    """CPUs belonging to NUMA ``node`` (kernel-reported, no topology guessing)."""
    with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
        return _parse_cpulist(f.read())


def pci_numa_node(bdf: str) -> int | None:
    """The NUMA node sysfs gives PCI device ``bdf``; None where the platform
    reports none (``-1``). Raises where sysfs cannot be read."""
    path = PCI_SYSFS_ROOT / bdf / "numa_node"
    try:
        node = int(path.read_text())
    except (OSError, ValueError) as e:
        raise RuntimeError(f"cannot read the NUMA node of {bdf} ({path}): {e}") from e
    return node if node >= 0 else None


def _place_on_node(bdf: str) -> int:
    """``bdf``'s place, by PCI address, among the PCI functions of its vendor
    and class that sysfs puts on its NUMA node: the node's GPUs, numbered the
    same in every process on the host, whatever its visible-device mask."""

    def key(device: Path) -> tuple[str, ...]:
        return tuple(
            (device / name).read_text().strip()
            for name in ("vendor", "class", "numa_node")
        )

    mine = key(PCI_SYSFS_ROOT / bdf)
    peers = []
    for device in PCI_SYSFS_ROOT.iterdir():
        try:
            if key(device) == mine:
                peers.append(device.name)
        except OSError:  # a function without these attributes is no GPU
            continue
    return sorted(peers).index(bdf)


def _l3_domain(cpus: set[int], index: int) -> set[int]:
    """The ``index``-th L3 domain among ``cpus`` (domains ordered by their
    lowest CPU, ``index`` wrapping), its CPUs in ``cpus``; all of ``cpus``
    where sysfs names no L3 (``cache/index3``, the L3 on x86)."""
    domains: dict[int, set[int]] = {}
    for cpu in cpus:
        path = CPU_SYSFS_ROOT / f"cpu{cpu}" / "cache" / "index3" / "shared_cpu_list"
        try:
            key = min(_parse_cpulist(path.read_text()))
        except (OSError, ValueError):
            return cpus
        domains.setdefault(key, set()).add(cpu)
    return domains[sorted(domains)[index % len(domains)]]


def _explicit_nodes() -> list[str]:
    """The ``ATOM_NUMA_NODE`` list, one node a local GPU index; empty unset."""
    return [x for x in envs.ATOM_NUMA_NODE.split(",") if x.strip() != ""]


def _resolve_node(gpu_id: int) -> int | None:
    """Explicit ``ATOM_NUMA_NODE`` wins; else the node of the GPU's PCI
    address (``pci_numa_node``). None where the platform reports no node."""
    explicit = _explicit_nodes()
    if explicit:
        idx = gpu_id if gpu_id < len(explicit) else len(explicit) - 1
        return int(explicit[idx])
    return pci_numa_node(gpu_pci_bdf(gpu_id))


def _bind_threads(cpus: set[int]) -> tuple[int, dict[int, OSError]]:
    """Every thread of this process onto ``cpus``: those HIP started when the
    device was read (``gpu_pci_bdf``) too; a later thread inherits the mask of
    the thread that starts it. Each thread on its own: -> (threads bound,
    thread id -> why for each one left unbound); a thread that exited
    meanwhile is neither."""
    bound, failed = 0, {}
    for task in TASKS_DIR.iterdir():
        tid = int(task.name)
        try:
            os.sched_setaffinity(tid, cpus)
        except ProcessLookupError:
            continue
        except OSError as e:
            failed[tid] = e
        else:
            bound += 1
    return bound, failed


def _set_preferred_memory(node: int) -> None:
    """Best-effort memory binding via libnuma ``numa_set_preferred``.

    If libnuma is absent, first-touch on the pinned CPUs still lands memory on
    the local node, so this is an optimization, not a requirement.
    """
    try:
        libnuma = ctypes.CDLL("libnuma.so.1")
        if libnuma.numa_available() < 0:
            return
        libnuma.numa_set_preferred(ctypes.c_int(node))
    except (OSError, AttributeError) as e:  # no libnuma, or not its symbols
        logger.debug(f"numa_set_preferred({node}) skipped: {e}")


def numa_bind_to_node(gpu_id: int, label: str = "") -> None:
    """Bind the current process to its GPU's NUMA-local cores and memory.

    No-op unless ``ATOM_NUMA_BIND`` is enabled. ``gpu_id``: the device's
    ordinal in this process (under its visible-device masks). Runs before any
    large allocation so Linux first-touch places memory on the node; every
    thread already running is bound, and later ones inherit the mask. The
    node's CPUs are intersected with the current affinity so an existing
    container cpuset is respected. A GPU the platform reports no node for is
    left unbound (logged). Threads some of which could not be bound are
    reported by id with the reason, the preferred memory set for the bound
    ones; where none could be, or anything else fails, it warns and leaves
    the worker unbound, its memory preference unset: binding is locality,
    never correctness.
    """
    if not envs.ATOM_NUMA_BIND:
        return
    tag = f" ({label})" if label else ""
    try:
        node = _resolve_node(gpu_id)
        if node is None:
            logger.info(
                f"NUMA bind{tag}: gpu={gpu_id} left unbound: the platform "
                f"reports no NUMA node for it"
            )
            return
        cpus = _node_cpus(node) & os.sched_getaffinity(0)
        if not cpus:
            raise RuntimeError(
                f"NUMA node {node} has no CPUs allowed by the current affinity"
            )
        if envs.ATOM_NUMA_BIND_L3 and _explicit_nodes():
            # a GPU's place is counted on the node sysfs gives it, which an
            # explicit ATOM_NUMA_NODE overrides: keep the whole node
            logger.info(f"NUMA bind{tag}: ATOM_NUMA_NODE is set, so no L3 domain")
        elif envs.ATOM_NUMA_BIND_L3:
            cpus = _l3_domain(cpus, _place_on_node(gpu_pci_bdf(gpu_id)))
        bound, failed = _bind_threads(cpus)
        why = ", ".join(f"thread {tid}: {e}" for tid, e in sorted(failed.items()))
        if not bound:
            raise RuntimeError(f"no thread could be bound ({why})")
        _set_preferred_memory(node)
        if failed:
            logger.warning(
                f"NUMA bind{tag}: gpu={gpu_id} -> node {node} ({len(cpus)} cores) "
                f"for {bound} threads, {len(failed)} left unbound: {why}"
            )
            return
        logger.info(f"NUMA bind{tag}: gpu={gpu_id} -> node {node} ({len(cpus)} cores)")
    except Exception as e:  # noqa: BLE001 -- binding is locality only
        logger.warning(
            f"NUMA bind{tag} failed for gpu {gpu_id}, left unbound: {e}. In "
            f"docker add --cap-add SYS_NICE, or set ATOM_NUMA_NODE explicitly."
        )


def _positive_int(value: str | None) -> bool:
    """Whether OpenMP takes ``value`` as a thread count: the first entry of
    its comma list, ASCII digits with an optional ``+``, above zero."""
    m = re.fullmatch(r"\s*\+?([0-9]+)\s*", (value or "").split(",")[0])
    return m is not None and int(m.group(1)) > 0


def cap_worker_threads(config) -> None:
    """Cap this worker's ATen intra-op threads at ``WORKER_INTRA_OP_THREADS``
    when the deployment runs more than one GPU worker (TP x PCP x PP x DP, x2
    under RapidServe, counted for the whole deployment, not per host) and the launcher set no
    thread count (``OMP_NUM_THREADS`` or ``MKL_NUM_THREADS``, either of which
    torch takes its default from).

    By default every worker runs one thread per core it may use (118 on an
    MI355X node under the NUMA bind), and ATen's parallel copy behind
    ``pin_memory()`` (``upload_numpy`` past 512 KB) then cost 31-41 ms a call
    with 8 ranks at once, against 0.05-0.6 ms at 4 threads (0.5-16 MB, copy to
    the GPU included). A count the launcher set wins; an empty or invalid one,
    which OpenMP ignores, does not; a worker torch already runs on fewer threads
    keeps them. A thread keeps the team of its first ATen call, so this runs
    before the worker makes one."""
    ranks = (
        config.tp_world_size
        * config.pcp_group_size
        * config.pipeline_parallel_size
        * config.parallel_config.data_parallel_size
        # RapidServe runs a prefill and a decode worker set on the same GPUs.
        * (2 if config.enable_rapidserve else 1)
    )
    if ranks < 2 or any(
        _positive_int(os.environ.get(name))
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
    ):
        return
    threads = torch.get_num_threads()
    if threads > WORKER_INTRA_OP_THREADS:
        torch.set_num_threads(WORKER_INTRA_OP_THREADS)
        logger.info(
            f"worker intra-op threads {threads} -> {WORKER_INTRA_OP_THREADS} "
            f"({ranks} GPU workers; OMP_NUM_THREADS sets another count)"
        )
