# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Two ATOM servers on one GPU group, one weight arena a GPU: the runtime side.

The "owner" server (e.g. TP4) and the "guest" server (e.g. PP4) run on the
same GPUs; one serves while the other is stopped (``weights_stopped``). Each
GPU holds one arena, allocated by the owner and mapped by the guest over CUDA
IPC; a switch re-lays it out from one server's layout to the other's
(``pairing``), run by the owner's ranks over its device group.

They meet in a directory (``--parallel-switch-dir``), one file a step:

1. after its load, every rank of both writes its weight storages
   (``spec_{owner|guest}{i}.pt``: names, bytes, device uuid);
2. owner rank 0 lays both out together (``joint_layout``) -> ``layout.pt``;
3. each owner rank moves its weights into its arena at its offsets and
   exports the arena (``arena{i}.pt``);
4. each guest rank maps every owner arena, finds how each of its tensors is
   made of the owner's (replicated, or split with a block map), rebinds its
   weights to its arena at its offsets without copying, and writes that
   (``made{i}.pt``); its own weights are freed;
5. on the first switch owner rank 0 plans both directions (``pair``) ->
   ``plan.pt``.

Rank i of the owner and rank i of the guest must hold the same GPU (checked by
device uuid). The arena starts in the owner's layout: the guest's weights are
valid only after a switch to it (it must not run before).
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch import nn

from atom.parallel_switch.arena import _module_tensors, adopt, plan_table
from atom.parallel_switch.pairing import (
    PSpec,
    PTensor,
    SwitchPlan,
    joint_layout,
    pair,
)
from atom.parallel_switch.reshard import (
    MapCache,
    deal_parts,
    find_runs,
    locate,
    locate_part,
    merge_located,
    placed,
    reshard_moves,
    tiles,
)

logger = logging.getLogger("atom")

OWNER, GUEST = "owner", "guest"
CHUNK_BYTES = 16 << 20
SCRATCH_SLOTS = 2


def _prefetch_slots() -> int:
    """The most prefetch slots a plan takes of the re-shard buffer
    (``ATOM_PARALLEL_SWITCH_PREFETCH_SLOTS``)."""
    from atom.utils import envs

    return max(0, int(envs.ATOM_PARALLEL_SWITCH_PREFETCH_SLOTS))


def _sync_every() -> int:
    from atom.utils import envs

    return max(1, int(envs.ATOM_PARALLEL_SWITCH_SYNC_ROUNDS))


def _peer_chunks() -> int:
    """Chunks a rank sends to (and takes from) one peer in a round
    (``ATOM_PARALLEL_SWITCH_PEER_MIB``, default 64 MiB)."""
    from atom.utils import envs

    return max(1, (int(envs.ATOM_PARALLEL_SWITCH_PEER_MIB) << 20) // CHUNK_BYTES)


def _path(d: str, name: str) -> str:
    return os.path.join(d, name)


def _write(d: str, name: str, obj) -> None:
    tmp = _path(d, f".{name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, _path(d, name))  # readers never see a partial file


def _wait(d: str, names: list[str], timeout_s: float = 3600.0) -> list:
    t0 = time.monotonic()
    while not all(os.path.exists(_path(d, n)) for n in names):
        if time.monotonic() - t0 > timeout_s:
            missing = [n for n in names if not os.path.exists(_path(d, n))]
            raise TimeoutError(f"parallel switch: no {missing} in {d}")
        time.sleep(0.2)
    return [torch.load(_path(d, n), weights_only=False) for n in names]


def _process_start() -> float:
    import psutil

    return psutil.Process().create_time()


def _check_fresh(d: str) -> None:
    """Refuse a directory holding an earlier run's files: a stale layout,
    arena handle or plan would be read as this run's. Only the ``spec`` files
    may predate this process (the other server writes them first)."""
    t0 = _process_start() - 5.0
    for name in os.listdir(d):
        if name.startswith(("spec_", ".")):
            continue
        if os.path.getmtime(_path(d, name)) < t0:
            raise RuntimeError(
                f"parallel switch: {d} holds {name} from an earlier run; start "
                "both servers on an empty directory"
            )


def read_text(d: str, name: str, default: str = "") -> str:
    try:
        with open(_path(d, name)) as f:
            return f.read().strip()
    except FileNotFoundError:
        return default


def write_text(d: str, name: str, text: str) -> None:
    tmp = _path(d, f".{name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, _path(d, name))


# Which server's layout the arenas hold ("owner" until the first switch; "broken"
# after a switch that failed half way), and whether each server serves.
LAYOUT_FILE = "layout_now"


def serving_file(role: str) -> str:
    return f"serving_{role}"


# Present while a parallel switch retires the pair's P/D producer (the
# connector's ``ATOM_PD_RETIRE_FILE``): it gives up what no decode asked for.
RETIRE_FILE = "pd_retire"


def retire_path(d: str) -> str:
    return _path(d, RETIRE_FILE)


def _export_arena(t: torch.Tensor) -> dict:
    """``ipc_utils._export_tensor`` plus the GPU's UUID: the exporter's device
    ordinal names another GPU in a process that sees the GPUs in another order
    (a guest on half of a DEP8 owner's GPUs)."""
    from atom.model_engine.ipc_utils import _export_tensor

    meta = _export_tensor(t)
    meta["uuid"] = device_uuid(t.device)
    return meta


def _local_ordinal(uuid: str) -> int:
    for i in range(torch.cuda.device_count()):
        if device_uuid(i) == uuid:
            return i
    raise RuntimeError(
        f"parallel switch: GPU {uuid} is not visible here; a guest must see "
        "every GPU of the owner (HIP_VISIBLE_DEVICES may reorder, not hide them)"
    )


def _import_arena(meta: dict) -> torch.Tensor:
    """Map an owner's arena from its CUDA IPC handle, on the GPU it lives on
    (``ipc_utils._import_tensor`` builds on the current one), found by UUID."""
    args = tuple(meta["share_cuda_args"])
    if meta.get("uuid") is not None:
        args = (_local_ordinal(meta["uuid"]),) + args[1:]
    storage = torch.UntypedStorage._new_shared_cuda(*args)
    t = torch.empty(0, dtype=meta["dtype"], device=storage.device)
    return t.set_(storage, meta["storage_offset"], meta["shape"], meta["stride"])


def fingerprint(data: torch.Tensor) -> int:
    """A checksum of a flat uint8 tensor (each 8-byte word times a position
    weight, summed with int64 wrap-around), in chunks."""
    total = 0
    n8 = data.numel() // 8 * 8
    step = 64 << 20
    for a in range(0, n8, step):
        w = data[a : min(a + step, n8)].view(torch.int64)
        k = torch.arange(a // 8, a // 8 + w.numel(), device=w.device) % 65521 + 1
        total = (total + int((w * k).sum())) & ((1 << 64) - 1)
    if n8 < data.numel():
        total = (total + int(data[n8:].to(torch.int64).sum())) & ((1 << 64) - 1)
    return total


def storage_specs(modules: nn.Module, device):
    """Each weight storage on ``device`` by its canonical (smallest) name: its
    bytes; and the (name, tensor) pairs they come from. ``modules``: one
    ``nn.ModuleList`` of what holds weights (the model, then a drafter), so
    both servers name a tensor alike. Parameters only: buffers and plain
    tensor attributes may be state a forward writes (in the arena such a write
    lands in the other server's bytes); they stay each server's own."""
    tensors = [
        (n, t)
        for n, t in _module_tensors(modules)
        if isinstance(t, nn.Parameter) and t.device == device and t.numel()
    ]
    table, _ = plan_table(tensors)
    return {min(r.names): r.nbytes for r in table.regions}, tensors


def device_uuid(device) -> str:
    if torch.device(device).type != "cuda":
        return str(device)  # CPU tests
    return str(torch.cuda.get_device_properties(device).uuid)


def _member(tensors):
    ids = {id(t) for _, t in tensors}
    return lambda _name, t: id(t) in ids


@dataclass
class SwitchState:
    role: str
    rank: int
    world: int
    directory: str
    arena: torch.Tensor
    group: dist.ProcessGroup | None = None
    plan: SwitchPlan | None = None
    # planning's outcome when it failed or was refused (planned once: every
    # later switch is refused alike, on every rank, not planned again)
    plan_refused: str | None = None
    plan_digest: str = ""
    switches: int = 0  # the last switch attempt this rank joined (`_agree_on_plan`)
    # the re-shard permutations' buffer, allocated before the KV pool is sized
    tmp: torch.Tensor | None = None
    scratch: list[torch.Tensor] = field(default_factory=list)
    unswitchable: list[str] = field(default_factory=list)
    layout_now: str = OWNER
    # the owner's paged KV pool, mapped (a guest sharing it), else None
    kv_pool: torch.Tensor | None = None
    # name -> (offset, bytes, fingerprint) of this rank's tensors in each layout
    check: dict = field(default_factory=dict)
    # an owner rank's peers' arenas mapped here (CUDA IPC) and every rank's
    # arena address: the moves then copy over the GPUs' links, not NCCL
    peer_arenas: list = field(default_factory=list)
    peers: dict[int, int] | None = None


def _p_specs(t_specs: list[dict], g_specs: list[dict]) -> tuple[list[PSpec], list]:
    """Guest storages as made of owner storages, by name and size alone; and
    the names left the guest's own (with why). Guest ranks come in groups of
    a guest's ``world`` (several guests on the owner's GPUs, `attach_runner`):
    a later group's tensors are copies of the first's."""
    out, own, seen, first = [], [], set(), set()
    width = g_specs[0].get("world", len(g_specs)) if g_specs else 1
    tp = g_specs[0].get("tp", 1) if g_specs else 1
    for p, gs in enumerate(g_specs):
        # a stage's TP ranks each hold their own part of a name
        group = (p // width, p % width % tp)
        for name, nbytes in gs["sizes"].items():
            shards = [ts["sizes"].get(name) for ts in t_specs]
            copy = group[0] > 0 and name in first
            if any(n is None for n in shards):
                own.append((p, name, "guest only"))
            elif (group, name) in seen:
                # one owner tensor makes one guest tensor (a buffer every stage
                # holds is the first stage's; the others keep theirs)
                own.append((p, name, "held by an earlier stage too"))
            elif all(n == nbytes for n in shards):
                out.append(
                    PSpec(p, name, nbytes, "replicated", tuple(enumerate(shards)), copy)
                )
            elif sum(shards) == nbytes:
                out.append(
                    PSpec(p, name, nbytes, "split", tuple(enumerate(shards)), copy)
                )
            elif len(set(shards)) == 1 and nbytes < shards[0]:
                # a part of a tensor the owner holds whole on every rank (a TP
                # guest's shard of a DP owner's copy)
                out.append(
                    PSpec(p, name, nbytes, "slice", tuple(enumerate(shards)), copy)
                )
            elif sum(shards) > nbytes and len(set(shards)) == 1:
                # equal shards repeating some bytes (a part every rank holds)
                out.append(
                    PSpec(p, name, nbytes, "split_dup", tuple(enumerate(shards)), copy)
                )
            else:
                # e.g. a per-rank padding: the shards are not the tensor's bytes
                own.append((p, name, f"shards {shards} B vs {nbytes} B"))
            seen.add((group, name))
            if group[0] == 0 and out and out[-1].name == name and out[-1].rank == p:
                first.add(name)
    # a name whose parts are fewer bytes than the owner's copy cannot carry it
    # through a switch: the guest keeps its own, the copies stay the owner's
    have: dict[tuple, int] = {}
    for sp in out:
        if sp.kind == "slice":
            k = (sp.name, sp.copy)
            have[k] = have.get(k, 0) + sp.nbytes
    short = {
        k
        for k, n in have.items()
        if n < next(sp.sources[0][1] for sp in out if (sp.name, sp.copy) == k)
    }
    for sp in [sp for sp in out if sp.kind == "slice" and (sp.name, sp.copy) in short]:
        out.remove(sp)
        own.append((sp.rank, sp.name, "its parts are fewer bytes than the owner's"))
    return out, own


def _agree_on_slices(
    directory: str,
    rank: int,
    world: int,
    layout: dict,
    made: list,
    own: list,
    unswitchable: list | None = None,
    whole_of=None,
) -> None:
    """Every guest rank of a ``slice`` name takes its part from the owner's
    bytes, or none does (each keeps its own, the parts carry the owner's):
    each part located, and the parts the owner's copy's bytes once (not with
    a TP layout's repeated KV heads or per-shard padding).

    The ``reshard`` parts' maps go along (a few KiB each, as runs): where they
    do not place the owner's parts' bytes once (equal blocks two parts both
    took), every rank deals them alike (`reshard.deal_parts`, on the owner's
    parts, ``whole_of(t)``) and keeps its own, so the owner plans on maps
    that are one permutation and nothing else (no per-block classes)."""
    found = {t.name for t in made if t.kind == "slice" and not t.private}
    # by name: a DP guest's ranks are "copies" by name only, each its own part
    maps = {t.name: t.located for t in made if t.kind == "reshard"}
    _write(directory, f"located{rank}.pt", {"slice": found, "reshard": maps})
    located = _wait(directory, [f"located{i}.pt" for i in range(world)])
    for t in made:
        if t.kind != "slice" or t.private:
            continue
        parts = [
            sp
            for sp in layout["specs"]
            if sp.name == t.name and sp.copy == t.copy and sp.kind == "slice"
        ]
        whole = t.sources[0][2]
        if sum(sp.nbytes for sp in parts) != whole or any(
            t.name not in located[sp.rank]["slice"] for sp in parts
        ):
            t.private, t.located = True, None
            own.append(f"{t.name}: its parts are not the owner's copy's bytes once")
    checked: dict[tuple, bool] = {}
    dealt_before: dict[tuple, list] = {}
    for t in [t for t in made if t.kind == "reshard"]:
        ranks = [i for i, loc in enumerate(located) if t.name in loc["reshard"]]
        mine = ranks.index(rank)
        parts = [located[i]["reshard"][t.name] for i in ranks]
        total = sum(n for _, _, n in t.sources)
        ids = tuple(id(m) for m in parts)
        if ids not in checked:
            checked[ids] = tiles(parts, total)
        if checked[ids] or whole_of is None:
            continue  # the owner refuses parts that are not one permutation
        whole = whole_of(t)
        sizes = (tuple(n for _, _, n in t.sources), tuple(m.nbytes for m in parts))
        dealt = deal_parts(whole, parts, dealt_before.setdefault(sizes, []))
        del whole
        if dealt is None:
            made.remove(t)
            if unswitchable is not None:
                unswitchable.append(
                    f"{t.name}: the guest parts are not the owner parts' bytes once"
                )
        else:
            t.located = dealt[mine].to_host()  # idempotent on a shared one


def _map_peer_arenas(
    directory: str, rank: int, world: int, arena: torch.Tensor
) -> tuple[list, dict[int, int] | None]:
    """Every other owner rank's arena mapped in this process, on its own GPU
    (ATOM_PARALLEL_SWITCH_PEER_COPY); none when off or not possible."""
    from atom.utils import envs

    if world < 2 or not arena.is_cuda or not envs.ATOM_PARALLEL_SWITCH_PEER_COPY:
        return [], None
    metas = _wait(directory, [f"arena{i}.pt" for i in range(world)])
    mapped, peers = [], {rank: arena.data_ptr()}
    try:
        for i, meta in enumerate(metas):
            if i == rank:
                continue
            peer = _import_arena(meta)
            if peer.device == arena.device:
                raise RuntimeError(f"rank {i}'s arena maps on this rank's GPU")
            mapped.append(peer)
            peers[i] = peer.data_ptr()
    except Exception as e:  # noqa: BLE001 - the NCCL moves still work
        logger.warning(
            f"parallel switch: owner rank {rank} cannot map its peers' arenas "
            f"({type(e).__name__}: {e}); the weight moves go over NCCL"
        )
        return [], None
    return mapped, peers


def owner_after_load(
    modules: nn.ModuleList,
    device,
    rank: int,
    world: int,
    directory: str,
    group: dist.ProcessGroup | None = None,
    export_arena=None,
    alloc_arena=None,
) -> SwitchState:
    """Steps 1-3 on an owner rank: returns its state, the weights now in its
    arena (before anything takes views of them). ``export_arena(arena)``: what
    a guest maps it from (default: a CUDA IPC handle); ``alloc_arena(bytes)``
    makes the arena (default: ``adopt``'s own allocation)."""
    if export_arena is None:
        export_arena = _export_arena
    _check_fresh(directory)
    sizes, tensors = storage_specs(modules, device)
    _write(
        directory, f"spec_owner{rank}.pt", {"sizes": sizes, "uuid": device_uuid(device)}
    )
    if rank == 0:
        t_specs = _wait(directory, [f"spec_owner{i}.pt" for i in range(world)])
        g_specs = _wait(directory, [f"spec_guest{i}.pt" for i in range(world)])
        for i, (t, g) in enumerate(zip(t_specs, g_specs)):
            if t["uuid"] != g["uuid"]:
                raise RuntimeError(
                    f"parallel switch: owner rank {i} and guest rank {i} are on "
                    f"different GPUs ({t['uuid']} vs {g['uuid']})"
                )
        specs, own = _p_specs(t_specs, g_specs)
        t_off, p_off, arena_bytes = joint_layout(
            specs, {i: t["sizes"] for i, t in enumerate(t_specs)}
        )
        _write(
            directory,
            "layout.pt",
            {
                "t_off": t_off,
                "p_off": p_off,
                "arena_bytes": arena_bytes,
                "specs": specs,
                "t_sizes": {i: t["sizes"] for i, t in enumerate(t_specs)},
                "own": own,
                "world": world,
            },
        )
    (layout,) = _wait(directory, ["layout.pt"])
    arena, _ = adopt(
        modules,
        device=device,
        arena_bytes=layout["arena_bytes"],
        offsets=layout["t_off"][rank],
        include=_member(tensors),
        arena=alloc_arena(layout["arena_bytes"]) if alloc_arena else None,
    )
    _write(directory, f"arena{rank}.pt", export_arena(arena))
    need = max(
        (sp.nbytes for sp in layout["specs"] if sp.rank == rank and sp.kind == "split"),
        default=0,
    )
    tmp = torch.empty(need, dtype=torch.uint8, device=arena.device)
    # the moves' chunk buffers too, before the KV pool is sized (a plan needs
    # one or two; more are allocated at the switch)
    scratch = [
        torch.empty(CHUNK_BYTES, dtype=torch.uint8, device=arena.device)
        for _ in range(SCRATCH_SLOTS)
    ]
    if group is not None:
        from atom.parallel_switch.executor import connect_peers

        connect_peers(group, arena.device)
    peer_arenas, peers = _map_peer_arenas(directory, rank, world, arena)
    if group is not None:
        # every rank copies over the links, or none does
        both = torch.tensor([int(peers is None)], device=arena.device)
        dist.all_reduce(both, group=group)
        if both.item():
            peer_arenas, peers = [], None
    logger.info(
        f"parallel switch: owner rank {rank} weights in a "
        f"{arena.numel() / 2**30:.2f} GiB arena, {need / 2**30:.2f} GiB re-shard buffer"
    )
    if rank == 0:
        write_text(directory, LAYOUT_FILE, OWNER)
    owner_fp = {
        n: fingerprint(arena[o : o + sizes[n]])
        for n, o in layout["t_off"][rank].items()
        if n in sizes
    }
    return SwitchState(
        OWNER,
        rank,
        world,
        directory,
        arena,
        group,
        tmp=tmp,
        scratch=scratch,
        check={"owner_fp": owner_fp},
        peer_arenas=peer_arenas,
        peers=peers,
    )


def guest_after_load(
    modules: nn.ModuleList,
    device,
    rank: int,
    world: int,
    directory: str,
    import_arena=None,
    tp: int = 1,
) -> SwitchState:
    """Steps 1 and 4 on a guest rank. ``import_arena(meta)`` maps an owner's
    exported arena (default: CUDA IPC). ``world``: this guest's ranks, ``tp``
    of a stage; with several guests on the owner's GPUs, ``rank`` is
    ``group * world`` + its own (`attach_runner`) and the switch spans the
    owner's ranks."""
    if import_arena is None:
        import_arena = _import_arena
    _check_fresh(directory)
    sizes, tensors = storage_specs(modules, device)
    spec = {"sizes": sizes, "uuid": device_uuid(device), "world": world, "tp": tp}
    _write(directory, f"spec_guest{rank}.pt", spec)
    (layout,) = _wait(directory, ["layout.pt"])
    world = layout.get("world", world)
    metas = _wait(directory, [f"arena{i}.pt" for i in range(world)])
    arenas = [import_arena(m) for m in metas]
    t_off = layout["t_off"]
    by_name = {}
    for n, t in tensors:
        by_name.setdefault(n, t)
    made: list[PTensor] = []
    unswitchable: list[str] = []  # a switch would lose owner bytes: refused
    own: list[str] = []  # the guest keeps its own copy
    cache = MapCache()
    parts_seen: dict[tuple, list] = {}  # kind "reshard": maps by sizes
    for sp in layout["specs"]:
        if sp.rank != rank:
            continue
        full = by_name[sp.name]
        full_b = torch.empty(0, dtype=torch.uint8, device=device).set_(
            full.untyped_storage()
        )
        srcs = [(s, t_off[s][sp.name], n) for s, n in sp.sources]
        shards = [arenas[s][o : o + n].to(device) for s, o, n in srcs]
        if sp.kind == "replicated":
            if all(torch.equal(x, full_b) for x in shards):
                made.append(
                    PTensor(rank, sp.name, sp.nbytes, "replicated", srcs, copy=sp.copy)
                )
            elif torch.equal(shards[rank % len(shards)], full_b) and not all(
                torch.equal(x, shards[0]) for x in shards[1:]
            ):
                # the owner rank on this GPU holds it as is (an expert range
                # both layouts shard alike): made of that one, moved nowhere
                srcs = [srcs[rank % len(srcs)]]
                made.append(
                    PTensor(rank, sp.name, sp.nbytes, "replicated", srcs, copy=sp.copy)
                )
            elif all(torch.equal(x, shards[0]) for x in shards[1:]):
                # processed otherwise by the guest (the owner's copies agree):
                # the guest keeps its own, one owner copy rides through its place
                own.append(f"{sp.name}: replicated, processed otherwise")
                made.append(
                    PTensor(
                        rank,
                        sp.name,
                        sp.nbytes,
                        "replicated",
                        srcs,
                        private=True,
                        copy=sp.copy,
                    )
                )
            else:
                # each layout splits it its own way (experts whole by EP rank,
                # or every expert's TP slice): its blocks among the owner's
                whole = torch.cat(shards)
                # a layer's map is the one of the layers before it of these
                # sizes, when that places its bytes (one object: pickled once)
                key = (whole.numel(), full_b.numel())
                got = next(
                    (m for m in parts_seen.get(key, ()) if placed(whole, full_b, m)),
                    None,
                )
                if got is None:
                    got = locate_part(whole, full_b)
                    if got is not None:
                        parts_seen.setdefault(key, []).append(got.to_host())
                del whole
                if got is None:
                    unswitchable.append(
                        f"{sp.name}: owner parts differ and this part is not "
                        "made of their bytes (blocks of 8 B or more)"
                    )
                else:
                    made.append(
                        PTensor(
                            rank,
                            sp.name,
                            sp.nbytes,
                            "reshard",
                            srcs,
                            copy=sp.copy,
                            located=got,
                        )
                    )
            continue
        if sp.kind == "slice":
            if not all(torch.equal(x, shards[0]) for x in shards[1:]):
                unswitchable.append(f"{sp.name}: a part of owner parts that differ")
                continue
            # where this part is in the owner's copy on this GPU; nowhere:
            # the guest keeps its own, the part carries the owner's bytes
            got = locate(shards[rank % len(shards)], full_b)
            if got is None:
                own.append(f"{sp.name}: not a part of the owner's copy")
            made.append(
                PTensor(
                    rank,
                    sp.name,
                    sp.nbytes,
                    "slice",
                    srcs,
                    private=got is None,
                    copy=sp.copy,
                    located=got.to_host() if got is not None else None,
                )
            )
            continue
        if sp.kind == "split_dup":
            runs = find_runs(full_b, shards)
            if runs is None:
                unswitchable.append(
                    f"{sp.name}: shards repeat bytes that cannot be placed by runs"
                )
            else:
                made.append(
                    PTensor(
                        rank, sp.name, sp.nbytes, "runs", srcs, runs=runs, copy=sp.copy
                    )
                )
            continue
        bmap = cache.find(full_b, shards)
        if bmap is None:
            # processing that depends on the layout: the guest keeps its own
            # copy; the owner's shards still go to (and come back from) this
            # tensor's place, so the owner's bytes survive a round trip
            own.append(
                f"{sp.name}: {tuple(full.shape)} {full.dtype} is not a permutation "
                "of the owner's shards"
            )
            made.append(
                PTensor(
                    rank, sp.name, sp.nbytes, "split", srcs, private=True, copy=sp.copy
                )
            )
            continue
        made.append(
            PTensor(rank, sp.name, sp.nbytes, "split", srcs, bmap, copy=sp.copy)
        )

    def whole_of(t):  # the T parts back to back, of a reshard tensor
        return torch.cat([arenas[s][o : o + n].to(device) for s, o, n in t.sources])

    _agree_on_slices(directory, rank, world, layout, made, own, unswitchable, whole_of)
    own += [f"{n}: {why}" for p, n, why in layout["own"] if p == rank]
    for t in made:
        if t.bmap is not None:
            t.bmap.to_host()
    # the bytes a switch to this server must give back, to check it
    fps = {}
    for t in made:
        if not t.private:
            st = by_name[t.name].untyped_storage()
            fps[t.name] = fingerprint(
                torch.empty(0, dtype=torch.uint8, device=device).set_(st)
            )
    _write(
        directory,
        f"made{rank}.pt",
        {"made": made, "unswitchable": unswitchable, "own": own, "fp": fps},
    )
    # only what a switch writes moves into the arena; the rest (guest-only,
    # or not made of the owner's bytes) stays this server's own
    table, _ = plan_table(tensors)
    canonical = {n: min(r.names) for r in table.regions for n in r.names}
    made_names = {t.name for t in made if not t.private}
    arena, _ = adopt(
        modules,
        device=device,
        arena=arenas[rank],
        offsets=layout["p_off"][rank],
        copy=False,
        include=_member([(n, t) for n, t in tensors if canonical[n] in made_names]),
    )
    own_bytes = sum(n for name, n in sizes.items() if name not in made_names)
    logger.info(
        f"parallel switch: guest rank {rank}: {len(made_names)} storages from "
        f"the arena, {len(sizes) - len(made_names)} kept as its own "
        f"({own_bytes / 2**30:.2f} GiB), {len(cache.maps)} block map shapes"
    )
    if own:
        logger.warning(f"parallel switch: guest rank {rank} keeps its own: {own[:8]}")
    if unswitchable:
        logger.warning(
            f"parallel switch: guest rank {rank}: {len(unswitchable)} tensors "
            f"cannot be switched to: {unswitchable[:8]}"
        )
    return SwitchState(GUEST, rank, world, directory, arena, None, None, unswitchable)


def _slice_maps(state: SwitchState, layout: dict, p_tensors: list) -> list[str]:
    """Each ``slice`` tensor's permutation of the owner's copy (its parts
    back to back), on the first part; what cannot be made so."""
    parts: dict[tuple, list] = {}
    for t in p_tensors:
        if t.kind == "slice":
            parts.setdefault((t.name, t.copy), []).append(t)
    bad = []
    for (name, _), ts in parts.items():
        ts.sort(key=lambda t: t.rank)
        if all(t.private for t in ts):
            continue  # every guest rank keeps its own; the parts carry bytes
        o = layout["t_off"][state.rank][name]
        n = layout["t_sizes"][state.rank][name]
        bmap = None
        if not any(t.private for t in ts):
            located = [t.located for t in ts]
            bmap = merge_located(state.arena[o : o + n], located)
        if bmap is None:
            bad.append(f"{name}: its parts do not make the owner's copy")
        else:
            ts[0].bmap = bmap.to_host()
    return bad


def _reshard_maps(p_tensors: list) -> list[str]:
    """Each ``reshard`` tensor's all-to-all (`reshard.reshard_moves`), on its
    parts; what cannot be made so. Layers whose parts share their maps (one
    object each, `guest_after_load`) share it."""
    parts: dict[str, list] = {}
    for t in p_tensors:
        if t.kind == "reshard":
            parts.setdefault(t.name, []).append(t)
    bad = []
    done: dict[tuple, tuple] = {}
    for name, ts in parts.items():
        ts.sort(key=lambda t: t.rank)
        t_bytes = [n for _, _, n in ts[0].sources]
        key = (tuple(id(t.located) for t in ts), tuple(t_bytes))
        try:
            if key not in done:
                done[key] = reshard_moves([t.located for t in ts], t_bytes)
            moves, p_maps, t_maps = done[key]
        except ValueError as e:
            bad.append(f"{name}: {e}")
            continue
        for t, mv, m in zip(ts, moves, p_maps):
            t.moves, t.bmap = mv, m
        ts[0].t_maps = t_maps
    return bad


def _make_plan(state: SwitchState) -> dict:
    d = state.directory
    (layout,) = _wait(d, ["layout.pt"])
    made = _wait(d, [f"made{i}.pt" for i in range(state.world)])
    p_tensors = [t for m in made for t in m["made"]]
    bad = [u for m in made for u in m["unswitchable"]]
    bad += _slice_maps(state, layout, p_tensors)
    bad += _reshard_maps(p_tensors)
    if bad:
        return {"plan": None, "unswitchable": bad}  # refused, not planned
    t_off = {
        r: {n: (o, layout["t_sizes"][r][n]) for n, o in offs.items()}
        for r, offs in layout["t_off"].items()
    }
    # a rank sends to and receives from every peer in a round (a full mesh),
    # up to PEER_CHUNKS chunks over each link: few, large rounds (each ends
    # in a device synchronize), contiguous chunks merged into one transfer
    links = max(state.world - 1, 1)
    peer = _peer_chunks()
    # the re-shard buffer is idle while the moves run: prefetch slots in it
    tmp_bytes = [
        max(
            (
                sp.nbytes
                for sp in layout["specs"]
                if sp.rank == r and sp.kind == "split"
            ),
            default=0,
        )
        for r in range(state.world)
    ]
    prefetch = min(min(tmp_bytes) // CHUNK_BYTES, _prefetch_slots())
    plan = pair(
        t_off,
        p_tensors,
        layout["p_off"],
        layout["arena_bytes"],
        CHUNK_BYTES,
        max_sends=links * peer,
        max_recvs=links * peer,
        peer_chunks=peer,
        stage_all=True,
        coalesce=True,
        prefetch_slots=prefetch,
    )
    for name, p in (("to guest", plan.to_p), ("to owner", plan.to_t)):
        ops = sum(len(r) for r in p.rounds)
        logger.info(f"parallel switch: plan {name}: {p.summary()}, {ops} ops")
    if plan.t_uncovered:
        # owner bytes no guest tensor carries sit where no guest tensor is
        # (joint_layout); nothing to refuse, but say what they are
        logger.info(f"parallel switch: owner-only storages: {plan.t_uncovered[:8]}")
    return {"plan": plan, "unswitchable": bad}


def plan_digest(plan: SwitchPlan) -> str:
    """A digest of everything a switch runs: both directions' rounds and ops,
    and the permutes (rank, offset, map)."""
    import hashlib

    h = hashlib.sha256()
    for moves in (plan.to_p, plan.to_t):
        h.update(repr((moves.scratch_slots, moves.prefetch_slots)).encode())
        h.update(repr((moves.chunk_bytes, len(moves.rounds))).encode())
        for ops in moves.rounds:
            h.update(repr([dataclasses.astuple(op) for op in ops]).encode())
    for pm in plan.permutes:
        m = pm.bmap
        h.update(repr((pm.rank, pm.offset, pm.t_side, m.block, m.nbytes)).encode())
        h.update(m.inner.to("cpu", torch.int64).numpy().tobytes())
        h.update(m.outer.to("cpu", torch.int64).numpy().tobytes())
    return h.hexdigest()[:16]


def owner_plan(state: SwitchState) -> SwitchPlan:
    """Step 5, once (`before_kv_sizing`): both directions, from every guest
    rank's ``made``. Owner rank 0 plans and writes ``plan.pt``, once; every
    rank takes that one file, so every rank runs the same plan. A refusal or
    a failure is kept: a later call raises it again, it does not plan anew
    (rank 0 re-planning while the others read the earlier file left them out
    of the switch's collectives)."""
    if state.plan is not None:
        return state.plan
    if state.plan_refused is not None:
        raise RuntimeError(state.plan_refused)
    d = state.directory
    if state.rank == 0 and not os.path.exists(_path(d, "plan.pt")):
        t0 = time.perf_counter()
        try:
            got = _make_plan(state)
        except Exception as e:  # noqa: BLE001 - every rank fails alike
            got = {"error": f"{type(e).__name__}: {e}"}
        _write(d, "plan.pt", got)
        logger.info(f"parallel switch: planned in {time.perf_counter() - t0:.1f}s")
    (got,) = _wait(d, ["plan.pt"])
    if "error" in got:
        state.plan_refused = f"parallel switch: planning failed: {got['error']}"
    elif got["unswitchable"]:
        state.unswitchable = got["unswitchable"]
        state.plan_refused = (
            f"parallel switch refused: {len(state.unswitchable)} guest tensors "
            f"cannot be made by moving bytes: {state.unswitchable[:8]}"
        )
    if state.plan_refused is not None:
        raise RuntimeError(state.plan_refused)
    plan = got["plan"]
    for p in plan.permutes:
        p.bmap.to_host()  # int32 on the host; streamed a chunk at a time
    state.plan_digest = plan_digest(plan)
    state.plan = plan
    logger.info(
        f"parallel switch: owner rank {state.rank}: plan {state.plan_digest} "
        f"({len(plan.to_p.rounds)} rounds to guest, {len(plan.to_t.rounds)} "
        "to owner)"
    )
    return plan


def _verdict(d: str, attempt: int, text: str) -> str:
    """Attempt ``attempt``'s verdict: ``text`` if this call decides it, else
    the one already decided (created once, atomically: a hard link fails
    when the name exists, on NFS too)."""
    name = _path(d, f"verdict{attempt}.txt")
    tmp = _path(d, f".verdict{attempt}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        f.write(text)
    try:
        os.link(tmp, name)
    except FileExistsError:
        pass
    finally:
        os.unlink(tmp)
    with open(name) as f:
        return f.read()


def _agree_on_plan(state: SwitchState, to: str, timeout_s: float = 300.0) -> None:
    """Before a switch touches the arena: every owner rank has started this
    switch with the same plan, agreed through the directory (no collective a
    missing rank would leave hanging). Raises, the arena untouched, if a rank
    is missing or plans otherwise.

    An attempt is numbered one past the last decided one (``verdict{n}``),
    so ranks that missed or gave up an attempt meet again at the next. Each
    rank writes ``go{n}_{rank}``; rank 0, once it has every rank's, decides
    "go" (or "differ"), a rank that waited too long decides "abort": the
    first decision stands (`_verdict`) and every rank follows it, so no rank
    moves alone, not even past a stale attempt's files."""
    d = state.directory
    done = [
        int(n[len("verdict") : -len(".txt")])
        for n in os.listdir(d)
        if n.startswith("verdict") and n.endswith(".txt")
    ]
    n = max(done, default=0) + 1
    state.switches = n
    _write(d, f"go{n}_{state.rank}.pt", (to, state.plan_digest))
    if state.rank == 0:
        names = [f"go{n}_{i}.pt" for i in range(state.world)]
        try:
            got = _wait(d, names, timeout_s)
        except TimeoutError as e:
            verdict = _verdict(d, n, f"abort: not every owner rank came ({e})")
        else:
            ok = all(g == (to, state.plan_digest) for g in got)
            verdict = _verdict(
                d, n, "go" if ok else f"abort: the ranks differ (layout, plan): {got}"
            )
    else:
        t0 = time.monotonic()
        while not os.path.exists(_path(d, f"verdict{n}.txt")):
            if time.monotonic() - t0 > timeout_s + max(1.0, 0.1 * timeout_s):
                _verdict(d, n, "abort: no decision from owner rank 0")
                break
            time.sleep(0.2)
        verdict = _verdict(d, n, "abort")  # the decided one
    if verdict != "go":
        raise RuntimeError(f"parallel switch {n}: {verdict}; nothing moved")


def owner_switch(state: SwitchState, to: str, tmp: torch.Tensor | None = None) -> float:
    """Re-lay this owner rank's arena out to ``to`` ("guest" or "owner");
    every owner rank calls it together. Returns the seconds it took."""
    from atom.parallel_switch.executor import run_switch

    if state.role != OWNER:
        raise RuntimeError("only the owner's ranks run a switch")
    if to not in (OWNER, GUEST):
        raise ValueError(f"no layout {to!r}")
    if state.layout_now == "broken":
        raise RuntimeError(
            "parallel switch: an earlier switch failed half way; the weights "
            "are neither layout (restart both servers)"
        )
    if to == state.layout_now:
        return 0.0  # already there: a repeated request moves nothing
    plan = owner_plan(state)
    if state.peers is not None:
        from atom.parallel_switch.executor import check_pullable

        try:
            check_pullable(plan.to_p)
            check_pullable(plan.to_t)
        except ValueError as e:  # every rank has the same plan: all fall back
            logger.warning(f"parallel switch: {e}; the weight moves go over NCCL")
            state.peer_arenas, state.peers = [], None
    need = plan.to_p.scratch_slots if to == GUEST else plan.to_t.scratch_slots
    while len(state.scratch) < need:
        logger.warning("parallel switch: a scratch buffer past the preallocated ones")
        state.scratch.append(torch.empty_like(state.scratch[0]))
    _agree_on_plan(state, to)
    if state.arena.is_cuda:
        torch.cuda.synchronize(state.arena.device)
    t0 = time.perf_counter()
    state.layout_now = "broken"
    if state.rank == 0:
        write_text(state.directory, LAYOUT_FILE, "broken")
    took = run_switch(
        plan,
        state.arena,
        "p" if to == GUEST else "t",
        state.group,
        tmp if tmp is not None else state.tmp,
        state.scratch,
        _sync_every(),
        state.peers,
    )
    if state.arena.is_cuda:
        torch.cuda.synchronize(state.arena.device)
    t_barrier = time.perf_counter()
    dist.barrier(state.group)  # every rank's part is done
    state.layout_now = to
    if state.rank == 0:
        write_text(state.directory, LAYOUT_FILE, to)
    seconds = time.perf_counter() - t0
    moves = plan.to_p if to == GUEST else plan.to_t
    logger.info(
        f"parallel switch: rank {state.rank} moved to {to} in {seconds:.3f}s: "
        f"moves {took.get('moves', 0.0):.3f}s ({len(moves.rounds)} rounds, "
        f"{moves.moved_bytes / 2**30:.2f} GiB over all ranks, "
        f"{'peer copies' if state.peers is not None else 'NCCL'}), permutes "
        f"{took.get('permutes', 0.0):.3f}s, barrier "
        f"{time.perf_counter() - t_barrier:.3f}s"
    )
    return seconds


def check_layout(state: SwitchState, which: str) -> list[str]:
    """Names of this owner rank's tensors in layout ``which`` whose arena
    bytes differ from the ones that layout's server loaded."""
    if which not in state.check:
        d = state.directory
        (layout,) = _wait(d, ["layout.pt"])
        if which == OWNER:
            ref = state.check.setdefault("owner_fp", {})
            offs = {
                n: (o, layout["t_sizes"][state.rank][n])
                for n, o in layout["t_off"][state.rank].items()
            }
        else:
            (made,) = _wait(d, [f"made{state.rank}.pt"])
            ref = made["fp"]
            offs = {
                t.name: (layout["p_off"][state.rank][t.name], t.nbytes)
                for t in made["made"]
                if not t.private
            }
        state.check[which] = (offs, ref)
    offs, ref = state.check[which]
    a = state.arena
    return [n for n, (o, k) in offs.items() if fingerprint(a[o : o + k]) != ref[n]]


def owner_group(config, get_tp_group, get_dp_group):
    """The group an owner's switch ranks are: its TP group, or under DP
    attention (one engine a GPU, TP 1) its node's DP group, whose rank is the
    local DP rank."""
    pc = config.parallel_config
    if pc.data_parallel_size <= 1:
        return get_tp_group()
    if config.tensor_parallel_size != 1 or (
        pc.data_parallel_size_local != pc.data_parallel_size
    ):
        raise ValueError(
            "a parallel switch owner under DP runs one engine a GPU (TP 1, "
            "--enable-dp-attention) on one node"
        )
    return get_dp_group()


def guest_rank(config, local: int) -> int:
    """A guest rank's switch rank: its group's (``--parallel-switch-group``,
    one guest a group of the owner's GPUs) then its own rank in the guest."""
    world = config.pipeline_parallel_size * config.tensor_parallel_size
    return getattr(config, "parallel_switch_group", 0) * world + local


def attach_runner(runner) -> SwitchState:
    """A ModelRunner's part, after its model (and drafter) loaded and before
    anything takes views of the weights. The owner's ranks are its TP group
    (its DP group under DP attention, `owner_group`); a guest rank is
    ``pp_rank * tp_size + tp_rank`` of its own world."""
    from aiter.dist.parallel_state import get_dp_group, get_tp_group

    config = runner.config
    modules = [runner.model]
    drafter = getattr(runner, "drafter", None)
    if drafter is not None:
        modules.append(drafter.model)
    modules = nn.ModuleList(modules)
    tp = get_tp_group()
    before = torch.cuda.memory_allocated(runner.device)
    if config.parallel_switch_role == OWNER:
        if config.pipeline_parallel_size > 1:
            raise ValueError("the parallel switch owner runs without PP")
        group = owner_group(config, get_tp_group, get_dp_group)
        state = owner_after_load(
            modules,
            runner.device,
            group.rank_in_group,
            group.world_size,
            config.parallel_switch_dir,
            group.device_group,
        )
    elif config.parallel_switch_role == GUEST:
        pp_rank = config.parallel_config.pipeline_parallel_rank
        pc = config.parallel_config
        if pc.data_parallel_size > 1:
            # under DP attention one engine a GPU: its local DP rank, a guest
            # of its own (its tensors copies of the first's)
            rank, world = int(pc.data_parallel_rank_local or 0), 1
        else:
            local = pp_rank * tp.world_size + tp.rank_in_group
            rank = guest_rank(config, local)
            world = config.pipeline_parallel_size * tp.world_size
        state = guest_after_load(
            modules,
            runner.device,
            rank,
            world,
            config.parallel_switch_dir,
            tp=tp.world_size,
        )
    else:
        raise ValueError(
            f"--parallel-switch-role must be owner or guest, not "
            f"{config.parallel_switch_role!r}"
        )
    # What modules made of their weights at load (pointer tables, chains,
    # MoE prepare/finalize) points at the storages just freed: make it again
    # over the arena, as a weight-cache client does over mapped weights.
    from atom.model_loader.weight_cache.export import (
        _run_prepare_finalize,
        run_post_load_hooks,
    )

    for m in modules:
        _run_prepare_finalize(m)
        run_post_load_hooks(m)
    from atom.parallel_switch.arena import views_in_arena

    outside = views_in_arena(modules, state.arena) if state.role == OWNER else []
    if outside:
        logger.warning(
            f"parallel switch: {len(outside)} owner tensors are not in the arena "
            f"(left out of the walk): {outside[:8]}"
        )
    torch.cuda.empty_cache()
    # the adopt's transient double copy is not this server's working peak
    torch.cuda.reset_peak_memory_stats(runner.device)
    after = torch.cuda.memory_allocated(runner.device)
    if state.role == GUEST:
        _write(state.directory, f"attached{state.rank}.pt", True)
    logger.info(
        f"parallel switch: {state.role} rank {state.rank}: weights in the arena; "
        f"allocated {before / 2**30:.2f} -> {after / 2**30:.2f} GiB (a weight "
        "kept alive by an earlier view shows as no drop)"
    )
    return state


class SharedPoolMemory:
    """A guest's paged pool: the owner's on the same GPU, mapped (one pool, two
    layouts; a switch clears the index of the one leaving, the
    ``clear_kv_cache`` utility). A ``KVPoolMemory``."""

    counted_by_torch = False
    shares_blocks = False
    single_allocation = True

    def __init__(self, pool: torch.Tensor):
        self.pool = pool

    def allocate(self, nbytes: int, device) -> torch.Tensor:
        if nbytes > self.pool.numel():
            raise ValueError(
                f"the shared KV pool holds {self.pool.numel()} B, {nbytes} B asked"
            )
        return self.pool[:nbytes]

    def bind_layout(self, buf, block_regions, num_blocks) -> None:
        pass

    def writes_issued(self) -> None:
        pass

    def close(self) -> None:
        pass


def shared_kv_pool(state: SwitchState | None) -> torch.Tensor | None:
    """A guest sharing the owner's KV pool: map it (after the owner allocated
    it, `before_kv_sizing`) and return it; else None."""
    if state is None or state.role != GUEST:
        return None
    if state.kv_pool is None:
        (meta,) = _wait(state.directory, [f"kvpool{state.rank}.pt"])
        if meta is None:
            return None  # the owner does not share its pool
        state.kv_pool = _import_arena(meta)
        from atom.mono.runtime.hip_ipc import get_allocation_base

        # a P/D send process maps the pool by the owner's own handle (a mapped
        # allocation has none of its own to give)
        _SHARED_POOLS[get_allocation_base(state.kv_pool.data_ptr())] = bytes(
            meta["share_cuda_args"][1]
        )
    return state.kv_pool


# A guest's mapped shared pools: its allocation base -> the owner's IPC
# handle of that allocation.
_SHARED_POOLS: dict[int, bytes] = {}


def shared_pool_handle(base: int) -> bytes | None:
    """For the allocation at ``base``: the owner's IPC handle when it is a
    guest's mapping of an owner's KV pool, else None."""
    return _SHARED_POOLS.get(base)


def before_kv_sizing(state: SwitchState) -> None:
    """Size the KV pool against what the other server holds for good: the
    owner after every guest rank freed its own weights, a guest after the
    owner rank on its GPU allocated its pool (and captured its graphs)."""
    if state.role == OWNER:
        _wait(state.directory, [f"attached{i}.pt" for i in range(state.world)])
        # plan both directions now (every guest rank has written what its
        # tensors are made of), not on the first switch
        try:
            plan = owner_plan(state)
        except RuntimeError as e:
            logger.warning(f"parallel switch: switching refused: {e}")
        else:
            # the plan's scratch slots too, before the KV pool takes the
            # memory (not at the first switch)
            need = max(plan.to_p.scratch_slots, plan.to_t.scratch_slots)
            while state.scratch and len(state.scratch) < need:
                state.scratch.append(torch.empty_like(state.scratch[0]))
            # and the permutes' buffer (an owner copy's, `slice`)
            tmp = plan.tmp_bytes(state.rank)
            if state.tmp is not None and state.tmp.numel() < tmp:
                state.tmp = torch.empty(
                    tmp, dtype=torch.uint8, device=state.arena.device
                )
    else:
        _wait(state.directory, [f"owner_ready{state.rank}.pt"])


def owner_ready(state: SwitchState | None, kv_pool: torch.Tensor | None = None) -> None:
    """The owner rank's pool and graphs are in place (see before_kv_sizing);
    with ``kv_pool`` a guest shares it."""
    if state is not None and state.role == OWNER:
        meta = _export_arena(kv_pool) if kv_pool is not None else None
        _write(state.directory, f"kvpool{state.rank}.pt", meta)
        _write(state.directory, f"owner_ready{state.rank}.pt", True)
