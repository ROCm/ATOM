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


def _dp_tp_models(role, rank, dp_side, odd=False):
    """A toy MoE layer stack laid out by DP attention (``dp_side``: whole
    non-expert tensors on every rank) or by TP (their shards: a merged
    column split, a row split, a vocab split); the experts EP-split alike
    (a TP server with expert parallel), the norms whole on both. ``odd``:
    also TP shards that are not the whole tensor's bytes once: a QKV whose
    2 KV heads two TP ranks each repeat, a scale each shard pads."""
    sys.path.insert(0, os.path.dirname(__file__))
    from test_parallel_switch_pairing import _proc

    g = torch.Generator().manual_seed(5)

    def w(*s):
        return torch.randint(-128, 128, s, dtype=torch.int8, generator=g)

    root = nn.Module()
    expect = {}
    tensors = {"embed": (w(256, 64), 0)}
    for l in range(4):
        q, k, v = w(128, 64), w(64, 64), w(64, 64)
        tensors[f"l{l}.qkv"] = ((q, k, v), 0)
        tensors[f"l{l}.o"] = (w(64, 128), 1)
        tensors[f"l{l}.w13"] = (w(8, 64, 32), "ep")
        tensors[f"l{l}.norm"] = (w(512), None)
        if odd:
            q, k, v = w(128, 64), w(32, 64), w(32, 64)
            tensors[f"l{l}.qkvr"] = ((q, k, v), "kv2")
            tensors[f"l{l}.scale"] = (w(48, 64), "pad")
    for name, (full, dim) in tensors.items():
        if dim == "kv2":  # 2 KV heads of 16 rows over 4 TP ranks
            q, k, v = full
            t = (
                torch.cat(full)
                if dp_side
                else torch.cat(
                    [
                        q.chunk(R, 0)[rank],
                        k.chunk(2, 0)[rank // 2],
                        v.chunk(2, 0)[rank // 2],
                    ]
                )
            )
            t = _proc(t)
        elif dim == "pad":  # 12 rows a shard, padded to 16
            t = (
                full
                if dp_side
                else torch.cat(
                    [full.chunk(R, 0)[rank], torch.full((4, 64), 127, dtype=torch.int8)]
                )
            )
        elif dim is None:
            t = full
        elif dim == "ep":
            t = _proc(full.chunk(R, 0)[rank])
        elif dp_side:
            t = _proc(torch.cat(full) if isinstance(full, tuple) else full)
        elif isinstance(full, tuple):
            t = _proc(torch.cat([p.chunk(R, 0)[rank] for p in full]))
        else:
            t = _proc(full.chunk(R, dim)[rank].contiguous())
        mod = root
        for part in name.split(".")[:-1]:
            if not hasattr(mod, part):
                setattr(mod, part, nn.Module())
            mod = getattr(mod, part)
        setattr(mod, name.split(".")[-1], nn.Parameter(t.clone(), requires_grad=False))
        expect[name] = t.clone()
    return root, expect


def _expert_models(role, rank, ep_side):
    """MXFP4-like fused experts (packed fp4 bytes, e8m0 scales a 32-group)
    laid out by EP (``ep_side``: each rank its experts whole) or by TP (each
    rank every expert's slice of the intermediate dim: w13's gate and up
    rows, w2's packed K), each rank's processed as aiter shuffles it."""
    sys.path.insert(0, os.path.dirname(__file__))
    from test_parallel_switch_mega import shuffle_scale, shuffle_weight

    g = torch.Generator().manual_seed(9)
    E, I, H = 8, 1024, 256

    def u8(*s):
        return torch.randint(0, 256, s, dtype=torch.uint8, generator=g)

    def tp_rows(t):  # gate and up rows, each its slice
        gate, up = t.chunk(2, 1)
        return torch.cat([gate.chunk(R, 1)[rank], up.chunk(R, 1)[rank]], 1)

    def mine(t, rows):
        if ep_side:
            return t.chunk(R, 0)[rank].contiguous()
        return (tp_rows(t) if rows else t.chunk(R, 2)[rank]).contiguous()

    root = nn.Module()
    expect = {}
    for l in range(2):
        m = nn.Module()
        w13, s13 = mine(u8(E, 2 * I, H // 2), True), mine(u8(E, 2 * I, H // 32), True)
        w2, s2 = mine(u8(E, H, I // 2), False), mine(u8(E, H, I // 32), False)
        e = w13.shape[0]
        params = {
            "w13_weight": shuffle_weight(w13, False, True),
            "w13_weight_scale": shuffle_scale(
                s13.reshape(-1, s13.shape[-1]), e, False, True
            ),
            "w2_weight": shuffle_weight(w2, False, False),
            "w2_weight_scale": shuffle_scale(
                s2.reshape(-1, s2.shape[-1]), e, False, False
            ),
        }
        for n, t in params.items():
            setattr(m, n, nn.Parameter(t.clone(), requires_grad=False))
            expect[f"l{l}.{n}"] = t.clone()
        setattr(root, f"l{l}", m)
    return root, expect


def _models_for(role, rank, layout):
    if layout in ("tp_owner", "dp_owner"):
        return _models(role, rank)
    if layout in ("dep_puretp", "puretp_dep"):
        return _expert_models(role, rank, (role == "owner") == (layout == "dep_puretp"))
    # "dep_tp": a DEP owner, a TP guest; "tp_dep": the other way round
    dp_side = (role == "owner") == (layout == "dep_tp")
    return _dp_tp_models(role, rank, dp_side, odd=layout == "dep_tp")


def _run(role, rank, port, d, q, layout="tp_owner"):
    try:
        _body(role, rank, port, d, q, layout)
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


def _body(role, rank, port, d, q, layout):
    from atom.parallel_switch import runtime as rt

    model, expect = _models_for(role, rank, layout)
    dp = layout in ("dp_owner", "dep_tp", "dep_puretp")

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
            1 if layout in ("tp_dep", "puretp_dep") else R,  # DP: an engine a GPU
            d,
            import_arena=lambda m: torch.from_file(
                m[0], shared=True, size=m[1], dtype=torch.uint8
            ),
            tp=R if layout in ("dep_tp", "dep_puretp") else 1,
        )
        assert not st.unswitchable, st.unswitchable
        rt._wait(d, [f"on_guest{i}" for i in range(R)])
        ok = check()
        torch.save(ok, os.path.join(d, f"guest_checked{rank}"))
        q.put((role, rank, ok))


@pytest.mark.parametrize(
    "layout",
    ["tp_owner", "dp_owner", "dep_tp", "tp_dep", "dep_puretp", "puretp_dep"],
)
def test_owner_guest_switch(tmp_path, layout):
    """``tp_owner`` / ``dp_owner``: a TP4 or DEP4 owner and a PP4 guest;
    ``dep_tp``: a DEP4 owner and a TP4 guest (experts EP-split on both);
    ``tp_dep``: the other way round; ``dep_puretp`` / ``puretp_dep``: the
    same with the TP4 side's experts TP-split (an all-to-all)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_run, args=(role, r, port, str(tmp_path), q, layout))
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


def test_import_arena_finds_the_gpu_by_uuid(monkeypatch):
    """A guest that sees the owner's GPUs in another order (its own half
    first) maps an arena on the GPU with the exporter's UUID, not on the
    exporter's ordinal; a GPU it cannot see is an error, not another GPU."""
    from atom.parallel_switch import runtime as rt

    order = ["u4", "u5", "u6", "u7", "u0", "u1", "u2", "u3"]  # this process
    monkeypatch.setattr(rt.torch.cuda, "device_count", lambda: len(order))
    monkeypatch.setattr(rt, "device_uuid", lambda d: order[d])
    opened = []

    def new_shared(*args):
        opened.append(args)
        return torch.UntypedStorage(16)

    monkeypatch.setattr(rt.torch.UntypedStorage, "_new_shared_cuda", new_shared)
    meta = {
        "share_cuda_args": (5, b"h", 16, 0),  # the exporter's ordinal 5 is u5
        "dtype": torch.uint8,
        "shape": (16,),
        "stride": (1,),
        "storage_offset": 0,
        "uuid": "u5",
    }
    assert rt._import_arena(meta).numel() == 16
    assert opened[-1] == (1, b"h", 16, 0)
    rt._import_arena({**meta, "uuid": None})  # no UUID: the ordinal as given
    assert opened[-1][0] == 5
    with pytest.raises(RuntimeError, match="not visible"):
        rt._import_arena({**meta, "uuid": "u9"})
