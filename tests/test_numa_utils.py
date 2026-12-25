# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``atom.utils.numa_utils``: a worker's NUMA node is the one sysfs gives the
PCI address HIP reports for its device, never one derived from its ordinal.

The fake box is this one's (MI355X, 2026-12-03): HIP numbers the GPUs in KFD
order, buses 0x75, 0x05, 0x65, 0x15, 0xF5, 0x85, 0xE5, 0x95, while sysfs and
rocm-smi list them by bus. Its sockets are rebuilt here so that a PCI-sorted
list and HIP's order put GPUs on different nodes (a box where the two orders
cross sockets): the first four buses in PCI order on node 0 would be 0x05,
0x15, 0x65, 0x75; here node 0 holds 0x05, 0x15, 0x85, 0x95 instead.
"""

import pytest

from atom.utils import numa_utils

HIP_BUSES = (0x75, 0x05, 0x65, 0x15, 0xF5, 0x85, 0xE5, 0x95)
NODE_OF_BUS = {
    0x05: 0, 0x15: 0, 0x85: 0, 0x95: 0,
    0x65: 1, 0x75: 1, 0xE5: 1, 0xF5: 1,
}  # fmt: skip
NODE_CPUS = {0: {0, 1, 2, 3}, 1: {4, 5, 6, 7}}
TIDS = (100, 101, 102)


def bdf(bus: int) -> str:
    return f"0000:{bus:02x}:00.0"


@pytest.fixture
def box(tmp_path, monkeypatch):
    """The fake sysfs and process: ``bound`` collects each sched_setaffinity
    call (tid, cpus); HIP's device ordinals map to ``HIP_BUSES`` (masks
    applied by HIP itself, ``visible``: the ordinals this process sees)."""
    pci = tmp_path / "pci"
    for bus, node in NODE_OF_BUS.items():
        (pci / bdf(bus)).mkdir(parents=True)
        (pci / bdf(bus) / "numa_node").write_text(f"{node}\n")
        (pci / bdf(bus) / "vendor").write_text("0x1002\n")
        (pci / bdf(bus) / "class").write_text("0x120000\n")
    # a NIC on node 0, first in PCI order: no GPU, so it takes no L3 place
    (pci / bdf(0x01)).mkdir()
    for name, value in (
        ("numa_node", "0"),
        ("vendor", "0x15b3"),
        ("class", "0x020700"),
    ):
        (pci / bdf(0x01) / name).write_text(f"{value}\n")
    tasks = tmp_path / "task"
    for tid in TIDS:
        (tasks / str(tid)).mkdir(parents=True)
    state = {"visible": list(range(len(HIP_BUSES))), "bound": []}
    monkeypatch.setattr(numa_utils, "PCI_SYSFS_ROOT", pci)
    monkeypatch.setattr(numa_utils, "TASKS_DIR", tasks)
    monkeypatch.setattr(
        numa_utils, "gpu_pci_bdf", lambda i: bdf(HIP_BUSES[state["visible"][i]])
    )
    monkeypatch.setattr(numa_utils, "_node_cpus", lambda node: NODE_CPUS[node])
    monkeypatch.setattr(numa_utils, "_set_preferred_memory", lambda node: None)
    monkeypatch.setattr(numa_utils.os, "sched_getaffinity", lambda pid: set(range(8)))
    monkeypatch.setattr(
        numa_utils.os,
        "sched_setaffinity",
        lambda tid, cpus: state["bound"].append((tid, frozenset(cpus))),
    )
    monkeypatch.setenv("ATOM_NUMA_BIND", "1")
    monkeypatch.delenv("ATOM_NUMA_NODE", raising=False)
    monkeypatch.delenv("ATOM_NUMA_BIND_L3", raising=False)  # the L3 cases set it
    state["pci"] = pci
    return state


def bound_node(state) -> int | None:
    """The node every thread was bound to (None: no thread bound); every
    thread of the process alike."""
    if not state["bound"]:
        return None
    assert sorted(tid for tid, _ in state["bound"]) == sorted(TIDS)
    (cpus,) = {cpus for _, cpus in state["bound"]}
    (node,) = [n for n, c in NODE_CPUS.items() if c == cpus]
    return node


@pytest.mark.parametrize("gpu", range(len(HIP_BUSES)))
def test_each_gpu_binds_to_the_node_of_its_own_pci_address(box, gpu):
    numa_utils.numa_bind_to_node(gpu)
    assert bound_node(box) == NODE_OF_BUS[HIP_BUSES[gpu]]


@pytest.mark.parametrize(
    "visible, env",
    [
        ([1, 0, 5, 4], {"HIP_VISIBLE_DEVICES": "1,0,5,4"}),
        # ROCR filters first, HIP's mask indexes what is left: GPU 4 alone
        ([4], {"ROCR_VISIBLE_DEVICES": "0,4", "HIP_VISIBLE_DEVICES": "1"}),
        ([6, 2], {"CUDA_VISIBLE_DEVICES": "6,2"}),
    ],
)
def test_masks_are_hips_alone_the_node_follows_the_device(
    box, monkeypatch, visible, env
):
    """Under any visible-device mask the ordinal is HIP's to resolve
    (``gpu_pci_bdf``); numa_utils reads no mask, so none can renumber it."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    box["visible"] = visible
    for gpu, physical in enumerate(visible):
        box["bound"].clear()
        numa_utils.numa_bind_to_node(gpu)
        assert bound_node(box) == NODE_OF_BUS[HIP_BUSES[physical]]


def test_a_gpu_the_platform_gives_no_node_is_left_unbound(box):
    (box["pci"] / bdf(HIP_BUSES[0]) / "numa_node").write_text("-1\n")
    numa_utils.numa_bind_to_node(0)
    assert bound_node(box) is None


def test_an_unreadable_node_warns_and_leaves_the_worker_unbound(box, caplog):
    (box["pci"] / bdf(HIP_BUSES[0]) / "numa_node").unlink()
    numa_utils.numa_bind_to_node(0, "rank 0")
    assert bound_node(box) is None
    assert "NUMA bind (rank 0) failed for gpu 0, left unbound" in caplog.text


def test_the_explicit_list_wins_and_its_last_entry_covers_the_rest(box, monkeypatch):
    monkeypatch.setenv("ATOM_NUMA_NODE", "1,0")
    numa_utils.numa_bind_to_node(0)
    assert bound_node(box) == 1
    box["bound"].clear()
    numa_utils.numa_bind_to_node(5)  # past the list: its last entry
    assert bound_node(box) == 0


def test_binding_off_touches_nothing(box, monkeypatch):
    monkeypatch.setenv("ATOM_NUMA_BIND", "0")
    numa_utils.numa_bind_to_node(0)
    assert bound_node(box) is None


def test_pci_numa_node_reads_sysfs(box):
    assert numa_utils.pci_numa_node(bdf(0xF5)) == 1
    (box["pci"] / bdf(0x05) / "numa_node").write_text("-1\n")
    assert numa_utils.pci_numa_node(bdf(0x05)) is None
    with pytest.raises(RuntimeError, match="cannot read the NUMA node"):
        numa_utils.pci_numa_node(bdf(0x42))


def test_a_thread_that_exits_while_binding_is_skipped(box, monkeypatch):
    def setaffinity(tid, cpus):
        if tid == TIDS[1]:
            raise ProcessLookupError(tid)
        box["bound"].append((tid, frozenset(cpus)))

    monkeypatch.setattr(numa_utils.os, "sched_setaffinity", setaffinity)
    numa_utils.numa_bind_to_node(0)
    assert sorted(tid for tid, _ in box["bound"]) == [TIDS[0], TIDS[2]]


def refusing(box, refused):
    """A ``sched_setaffinity`` refusing the threads ``refused`` (EPERM)."""

    def setaffinity(tid, cpus):
        if tid in refused:
            raise PermissionError(1, "Operation not permitted")
        box["bound"].append((tid, frozenset(cpus)))

    return setaffinity


def test_a_thread_refused_is_reported_and_the_others_stay_bound(
    box, monkeypatch, caplog
):
    preferred = []
    monkeypatch.setattr(numa_utils, "_set_preferred_memory", preferred.append)
    monkeypatch.setattr(numa_utils.os, "sched_setaffinity", refusing(box, {TIDS[0]}))
    numa_utils.numa_bind_to_node(0, "rank 0")
    node = NODE_OF_BUS[HIP_BUSES[0]]
    assert sorted(tid for tid, _ in box["bound"]) == [TIDS[1], TIDS[2]]
    assert preferred == [node]
    assert (
        f"NUMA bind (rank 0): gpu=0 -> node {node} (4 cores) for 2 threads, "
        f"1 left unbound: thread {TIDS[0]}: [Errno 1]" in caplog.text
    )
    assert "failed for gpu 0" not in caplog.text


def test_every_thread_refused_leaves_the_worker_unbound(box, monkeypatch, caplog):
    preferred = []
    monkeypatch.setattr(numa_utils, "_set_preferred_memory", preferred.append)
    monkeypatch.setattr(numa_utils.os, "sched_setaffinity", refusing(box, set(TIDS)))
    numa_utils.numa_bind_to_node(0, "rank 0")
    assert bound_node(box) is None
    assert preferred == []
    assert "NUMA bind (rank 0) failed for gpu 0, left unbound" in caplog.text
    assert all(f"thread {tid}: [Errno 1]" in caplog.text for tid in TIDS)


def l3_domains(monkeypatch, tmp_path, width):
    """L3 domains of ``width`` CPUs (CPUs 0-3 on node 0, 4-7 on node 1)."""
    cpu_root = tmp_path / "cpu"
    for cpu in range(8):
        cache = cpu_root / f"cpu{cpu}" / "cache" / "index3"
        cache.mkdir(parents=True)
        first = cpu - cpu % width
        cache.joinpath("shared_cpu_list").write_text(f"{first}-{first + width - 1}\n")
    monkeypatch.setattr(numa_utils, "CPU_SYSFS_ROOT", cpu_root)
    monkeypatch.setenv("ATOM_NUMA_BIND_L3", "1")


@pytest.fixture
def l3(box, monkeypatch, tmp_path):
    """One CPU an L3 domain: as many domains as GPUs on each node."""
    l3_domains(monkeypatch, tmp_path, 1)
    return box


def bound_cpus(box, gpu) -> set[int]:
    box["bound"].clear()
    numa_utils.numa_bind_to_node(gpu)
    (cpus,) = {c for _, c in box["bound"]}
    return set(cpus)


def test_l3_gives_each_gpu_of_a_node_its_own_domain(l3):
    """A node's GPUs take its domains in PCI order: node 0 holds buses 0x05,
    0x15, 0x85, 0x95 (HIP ordinals 1, 3, 5, 7), node 1 buses 0x65, 0x75,
    0xE5, 0xF5 (ordinals 2, 0, 6, 4). Counted over the host instead of the
    node, bus 0x85 would be the fifth GPU and take CPU 0."""
    node0 = {1: {0}, 3: {1}, 5: {2}, 7: {3}}
    node1 = {2: {4}, 0: {5}, 6: {6}, 4: {7}}
    want = node0 | node1
    assert {gpu: bound_cpus(l3, gpu) for gpu in want} == want


def test_without_the_switch_each_gpu_binds_its_whole_node(l3, monkeypatch):
    """The same L3 caches, ATOM_NUMA_BIND_L3 unset: the node bind alone."""
    monkeypatch.delenv("ATOM_NUMA_BIND_L3")
    for gpu, bus in enumerate(HIP_BUSES):
        assert bound_cpus(l3, gpu) == NODE_CPUS[NODE_OF_BUS[bus]]


def test_l3_wraps_when_a_node_has_fewer_domains_than_gpus(box, monkeypatch, tmp_path):
    l3_domains(monkeypatch, tmp_path, 2)  # two domains a node for its four GPUs
    want = {1: {0, 1}, 3: {2, 3}, 5: {0, 1}, 7: {2, 3}}
    assert {gpu: bound_cpus(box, gpu) for gpu in want} == want


@pytest.mark.parametrize("visible", [[3], [5, 7], [7, 5]])
def test_l3_place_ignores_the_visible_device_mask(l3, visible):
    """Servers that share a node, each under its own mask, still take the
    domains of their GPUs' PCI places: bus 0x15 (HIP 3) the second, 0x85 and
    0x95 (HIP 5, 7) the third and fourth, in either mask order."""
    l3["visible"] = visible
    by_hip = {3: {1}, 5: {2}, 7: {3}}
    got = [bound_cpus(l3, ordinal) for ordinal in range(len(visible))]
    assert got == [by_hip[hip] for hip in visible]


def test_l3_with_explicit_nodes_keeps_the_whole_node(l3, monkeypatch, caplog):
    """ATOM_NUMA_NODE overrides the node sysfs gives, by which a place is
    counted: the worker keeps its whole (explicit) node."""
    l3["visible"] = [1, 2]  # buses 0x05 (node 0) and 0x65 (node 1)
    monkeypatch.setenv("ATOM_NUMA_NODE", "0")
    assert bound_cpus(l3, 1) == NODE_CPUS[0]
    assert "ATOM_NUMA_NODE is set, so no L3 domain" in caplog.text


def test_l3_without_sysfs_caches_keeps_the_whole_node(box, monkeypatch, tmp_path):
    monkeypatch.setattr(numa_utils, "CPU_SYSFS_ROOT", tmp_path / "none")
    monkeypatch.setenv("ATOM_NUMA_BIND_L3", "1")
    numa_utils.numa_bind_to_node(1)
    assert bound_node(box) == 0
