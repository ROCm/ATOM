# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The two-server rendezvous on CPU: 4 owner ranks (TP shards, gloo group)
and 4 guest ranks (PP stages) of a toy model, arenas in shared files standing
in for CUDA IPC. The guest's own parameters read its layers after a switch
to it, the owner's read theirs after the switch back."""

import itertools
import os
import socket
import sys

import pytest

torch = pytest.importorskip("torch")
dist = torch.distributed
mp = torch.multiprocessing
from torch import nn

R = 4


def _models(role, rank):
    sys.path.insert(0, os.path.dirname(__file__))
    from test_parallel_switch_pairing import LAYERS, _layer, _proc, _shard

    root = nn.Module()
    root.layers = nn.ModuleList()
    expect = {}
    for l in range(LAYERS):
        m = nn.Module()
        mine = role == "owner" or l // (LAYERS // R) == rank
        for name, (full, parts, dim) in _layer(l).items():
            if not mine:
                continue
            t = (
                _proc(full)
                if role == "guest"
                else _proc(_shard(full, parts, dim, rank))
            )
            setattr(m, name, nn.Parameter(t.clone(), requires_grad=False))
            expect[f"layers.{l}.{name}"] = t.clone()
        if mine:
            # processing that depends on the layout: not a permutation of the
            # owner's shards (the guest keeps its own; the owner's survive)
            g = torch.Generator().manual_seed(1000 + l)
            full = torch.randint(-128, 128, (64, 64), dtype=torch.int8, generator=g)
            t = full ^ 0x55 if role == "guest" else full.chunk(R, 0)[rank]
            m.register_buffer("swz", t.contiguous().clone())
            expect[f"layers.{l}.swz"] = t.clone()
        root.layers.append(m)
    # one buffer every stage holds (a shared rope cache, say): the first
    # stage's is made of the owner's, the others keep theirs
    rope = torch.arange(256, dtype=torch.float32)
    root.register_buffer("rope", rope.clone())
    expect["rope"] = rope
    if role == "guest":
        root.register_buffer(f"guest_only{rank}", torch.full((8,), float(rank)))
        expect[f"guest_only{rank}"] = torch.full((8,), float(rank))
    return root, expect


def _alloc(d, rank):
    def alloc(n):
        return torch.from_file(
            os.path.join(d, f"mem{rank}"), shared=True, size=n, dtype=torch.uint8
        )

    return alloc


def _run(role, rank, port, d, q, dp=False):
    try:
        _body(role, rank, port, d, q, dp)
    except BaseException:  # surface it to the test, not a hang
        import traceback

        q.put((role, rank, traceback.format_exc()))
        raise


def _owner_group(rank, dp):
    """The owner's switch group as `attach_runner` finds it: TP ranks, or
    (``dp``) DP attention engines, one a GPU, whose own TP group is 1 wide."""
    from types import SimpleNamespace

    from atom.parallel_switch import runtime as rt

    def coordinator(r, n):
        return lambda: SimpleNamespace(
            rank_in_group=r, world_size=n, device_group=dist.group.WORLD
        )

    pc = SimpleNamespace(
        data_parallel_size=R if dp else 1,
        data_parallel_size_local=R if dp else 1,
    )
    config = SimpleNamespace(parallel_config=pc, tensor_parallel_size=1 if dp else R)
    tp = coordinator(0, 1) if dp else coordinator(rank, R)
    return rt.owner_group(config, tp, coordinator(rank, R) if dp else None)


def _body(role, rank, port, d, q, dp):
    from atom.parallel_switch import runtime as rt

    model, expect = _models(role, rank)

    def check():
        got = dict(model.named_parameters()) | dict(model.named_buffers())
        return all(torch.equal(got[n], t) for n, t in expect.items())

    if role == "owner":
        dist.init_process_group(
            "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=R
        )
        g = _owner_group(rank, dp)
        st = rt.owner_after_load(
            nn.ModuleList([model]),
            torch.device("cpu"),
            g.rank_in_group,
            g.world_size,
            d,
            g.device_group,
            export_arena=lambda a: (os.path.join(d, f"mem{rank}"), a.numel()),
            alloc_arena=_alloc(d, rank),
        )
        assert (st.rank, st.world) == (rank, R)
        ok0 = check()
        rt.owner_switch(st, rt.GUEST)
        assert rt.owner_switch(st, rt.GUEST) == 0.0  # a repeat moves nothing
        assert rt.check_layout(st, rt.GUEST) == []
        dist.barrier()  # rank 0 writes the layout file after its switch
        assert rt.read_text(d, rt.LAYOUT_FILE) == rt.GUEST
        dist.barrier()
        torch.save(True, os.path.join(d, f"on_guest{rank}"))
        rt._wait(d, [f"guest_checked{i}" for i in range(R)])
        rt.owner_switch(st, rt.OWNER)
        assert rt.check_layout(st, rt.OWNER) == []
        q.put((role, rank, ok0 and check()))
        dist.destroy_process_group()
    else:
        st = rt.guest_after_load(
            nn.ModuleList([model]),
            torch.device("cpu"),
            rank,
            R,
            d,
            import_arena=lambda m: torch.from_file(
                m[0], shared=True, size=m[1], dtype=torch.uint8
            ),
        )
        assert not st.unswitchable, st.unswitchable
        rt._wait(d, [f"on_guest{i}" for i in range(R)])
        ok = check()
        torch.save(ok, os.path.join(d, f"guest_checked{rank}"))
        q.put((role, rank, ok))


@pytest.mark.parametrize("dp", [False, True], ids=["tp_owner", "dp_owner"])
def test_owner_guest_switch(tmp_path, dp):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_run, args=(role, r, port, str(tmp_path), q, dp))
        for role in ("owner", "guest")
        for r in range(R)
    ]
    for p in procs:
        p.start()
    res = sorted((q.get(timeout=120) for _ in procs), key=str)
    for p in procs:
        p.join(timeout=60)
    assert res == sorted(
        (role, r, True) for role in ("owner", "guest") for r in range(R)
    )


def test_a_dp_owner_needs_one_engine_a_gpu_on_one_node():
    from types import SimpleNamespace

    from atom.parallel_switch.runtime import owner_group

    def config(dp, local, tp):
        pc = SimpleNamespace(data_parallel_size=dp, data_parallel_size_local=local)
        return SimpleNamespace(parallel_config=pc, tensor_parallel_size=tp)

    tp_group, dp_group = (lambda: "tp"), (lambda: "dp")
    assert owner_group(config(1, 1, 4), tp_group, dp_group) == "tp"
    assert owner_group(config(4, 4, 1), tp_group, dp_group) == "dp"
    for bad in (config(4, 4, 2), config(8, 4, 1)):
        with pytest.raises(ValueError, match="one engine a GPU"):
            owner_group(bad, tp_group, dp_group)


def test_a_second_guest_takes_the_owners_next_ranks():
    from types import SimpleNamespace

    from atom.parallel_switch.runtime import guest_rank

    def config(group):
        return SimpleNamespace(
            pipeline_parallel_size=4,
            tensor_parallel_size=1,
            parallel_switch_group=group,
        )

    assert [guest_rank(config(0), p) for p in range(4)] == [0, 1, 2, 3]
    assert [guest_rank(config(1), p) for p in range(4)] == [4, 5, 6, 7]


def test_shards_bigger_than_the_tensor_lay_out_without_overlap():
    from atom.parallel_switch.pairing import joint_layout
    from atom.parallel_switch.runtime import _p_specs

    # "dup": equal shards repeating some bytes (4 x 320 B for 1024 B); "odd":
    # unequal shards that do not add up; "w" splits
    t_specs = [{"sizes": {"dup": 320, "w": 256, "odd": 100 + r}} for r in range(R)]
    g_specs = [{"sizes": {"dup": 1024, "w": 1024, "odd": 64}}] + [{"sizes": {}}] * (
        R - 1
    )
    specs, own = _p_specs(t_specs, g_specs)
    assert {s.name: s.kind for s in specs} == {"dup": "split_dup", "w": "split"}
    assert own[0][:2] == (0, "odd")
    t_off, _, _ = joint_layout(specs, {r: t_specs[r]["sizes"] for r in range(R)})
    for r in range(R):  # nothing overlaps on any rank
        iv = sorted((o, o + t_specs[r]["sizes"][n]) for n, o in t_off[r].items())
        assert all(a[1] <= b[0] for a, b in itertools.pairwise(iv))
