# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The daemon (``ATOM_PRELOAD=daemon``): one process per GPU that builds
and loads its shard as a server does (``init_model_env``, ``get_model``, and
the drafter's own weights) and holds it, and a main process whose socket
serves them all. For a parallel first start a rank loads placeholders for the
model and hands them out, and `_fill` writes the checkpoint into them.

No engine, runner, scheduler or HTTP server: the daemon shares no port, store
or communicator with the servers that use it, and serving features need no
daemon mode."""

from __future__ import annotations

import contextlib
import copy
import gc
import glob
import json
import logging
import multiprocessing
import os
import pickle
import queue
import signal
import threading
import time
from types import SimpleNamespace

import torch
from aiter import destroy_dist_env
from torch import nn

from atom.config import local_device_index
from atom.kv_transfer.disaggregation import kv_config_has_producer
from atom.model_engine.engine_core_mgr import launch_ranks
from atom.model_engine.llm_engine import prepare_config
from atom.model_engine.model_setup import (
    build_model,
    construct_drafter,
    get_model,
    init_model_env,
    load_weights,
)
from atom.model_loader import loader
from atom.model_loader import weight_iterator as wi
from atom.model_loader.loading_core import verify_shard_files_present
from atom.model_loader.weight_cache.export import (
    DRAFT_PLACE,
    _leftover_meta,
    _maker,
    build_export,
    install,
    leave_out,
    plan_storages,
    process_export,
    process_snapshot,
    refill,
    share_storages,
    snapshot,
    split_objects,
)
from atom.model_loader.weight_cache.key import (
    _checkpoint_digest,
    _diff_key,
    _without_source,
    compute_key,
    exported_structure,
    structure,
)
from atom.model_loader.weight_cache.preload import (
    mark_uncacheable,
    prune_daemon_files,
    unsupported,
)
from atom.model_loader.weight_cache.transport import (
    _DaemonLock,
    _Holder,
    _Server,
    daemon_socket,
    gpu_identity,
    gpu_path,
)
from atom.model_loader.weight_cache.values import (
    _TAG,
    release_checksum_buffers,
)
from atom.model_loader.weight_utils import (
    local_model_dir,
    params_on_meta,
    swap_param,
    zeroed_like,
)
from atom.process_env import (
    pageable_copy_env,
    scoped_env,
    setup_weight_cache_rank_process,
)
from atom.utils import (
    enable_orphan_reaping,
    get_hf_text_config,
    set_process_title,
    shutdown_all_processes,
    worker_process_name,
)
from atom.utils.gc_utils import tune_gc
from atom.utils.numa_utils import numa_bind_to_node
from atom.utils.pci_topology import gpu_pci_bdf

logger = logging.getLogger("atom")

# Without a connected server: an idle daemon still holds every GPU's weights.
_IDLE_TIMEOUT_S = 3600
# What a parallel first start's ranks hold until `_fill` has written their
# checkpoint: the loader's dummy mode made to keep a forward finite
# (`initialize_dummy_weights`): the server warms up on them.
_PLACEHOLDERS = "xavier"


def _config_json(model: str) -> dict | None:
    """A checkpoint's config.json as it is written, read as data (nothing of
    the checkpoint runs for it), without what says where and how it was
    saved; None: it has none that can be read."""
    try:
        with open(os.path.join(local_model_dir(model), "config.json")) as f:
            said = json.load(f)
    except (OSError, ValueError):
        return None
    return _without_source(said) if isinstance(said, dict) else None


def _differs(held, model: str, holds: str, keys: list) -> list[str]:
    """Why the checkpoint at ``model`` is not one of the model this daemon
    holds ([]: it is), from its files as data and before any server stops:
    its config.json says what the daemon's own does, and its tensors have the
    names, shapes and dtypes of those of the checkpoint held (at ``holds``,
    under ``keys``), whatever shards they are in."""
    new = _config_json(model)
    if held.json is None or new is None:
        return [f"{holds if new else model} has no config.json that can be read"]
    # By name: what either file holds is not said to whoever asks.
    fields = [d.removesuffix(": ") for d in _diff_key(held.json, new, say="")]
    if fields:
        more = f" and {len(fields) - 5} more" if len(fields) > 5 else ""
        why = (
            f"its config.json differs in {', '.join(fields[:5])}{more}: the "
            "servers keep what they built from the one they started with "
            "(start them on it instead)"
        )
        return [why]
    try:
        tensors = wi.tensor_table(local_model_dir(model))
        if held.tensors is None:
            # Once, at the first load: of the files the weights held are from.
            root = local_model_dir(holds)
            if _checkpoint_digest(root) != keys[0]["checkpoint"]:
                return [f"{holds}, which the daemon holds, changed on disk"]
            held.tensors = wi.tensor_table(root)
    except Exception as e:  # noqa: BLE001 - told to whoever asked
        return [f"its tensors cannot be told from its files: {e!r}"]
    was = held.tensors
    said = [
        f"{what} {', '.join(names[:3])}"
        + (f" and {len(names) - 3} more" if len(names) > 3 else "")
        for what, names in (
            ("it lacks", sorted(set(was) - set(tensors))),
            ("it adds", sorted(set(tensors) - set(was))),
            (
                "another shape or dtype for",
                sorted(n for n in set(was) & set(tensors) if was[n] != tensors[n]),
            ),
        )
        if names
    ]
    if not said:
        return []
    return ["its tensors are not those of the checkpoint held: " + "; ".join(said)]


def _launch(held, model: str):
    """The daemon's launch with the checkpoint at ``model``: (its rank
    processes' rendezvous, every (rank, its engine's Config) as the engines
    would run them, the key a server launch's main process has for each if
    this daemon serves it (session)). From the Config the daemon started with
    (``held.config``), with that path: nothing of the checkpoint is read or
    run to make one, a `load` taking only one whose config.json says the
    same."""
    config = copy.deepcopy(held.config)
    spec = config.speculative_config
    if spec is not None and spec.model == config.model:
        # The launch gave its drafter no path of its own: the same arguments
        # on this checkpoint name it there too (the key says which).
        spec.model = model
    config.model = model
    if unsupported(config):
        raise ValueError(
            "the weight cache (ATOM_PRELOAD) does not support "
            + ", ".join(unsupported(config))
        )
    # As the engine's CoreManager hosts it.
    pc = config.parallel_config
    store = torch.distributed.TCPStore(
        pc.data_parallel_master_ip, 0, is_master=True, wait_for_workers=False
    )
    pc.data_parallel_base_port = store.port
    pc._managed_distributed_store = True
    ranks = launch_ranks(config)
    return store, ranks, [compute_key(cfg, rank) for rank, cfg in ranks]


def run_daemon(engine_args, placeholders: bool) -> None:
    """Called in place of starting an engine (by the API server under
    ``ATOM_PRELOAD=daemon``, and by ``python -m atom.model_loader.weight_cache
    daemon`` with a launch's record): open the daemon's socket, start one
    process per GPU of the launch, report when all hold their weights, and
    stop them on SIGINT/SIGTERM (``python -m atom.model_loader.weight_cache
    shutdown``), after the idle timeout or when one of them fails.
    ``placeholders``: the launch that starts it asked for a parallel first
    start (its record says so; one started by hand has no such launch)."""
    model = engine_args.model
    config, _ = prepare_config(model, **engine_args._get_engine_kwargs())
    # What a `load` lays another checkpoint out from and compares it with
    # (`tensors`: the held one's, read at the first load).
    held = SimpleNamespace(config=config, json=_config_json(model), tensors=None)
    store, ranks, keys = _launch(held, model)
    n = len(ranks)
    ctx = multiprocessing.get_context("spawn")
    ready, all_serving = ctx.Queue(), threading.Event()
    # The server asks each rank process for its weights over a pipe.
    pipes = [ctx.Pipe() for _ in ranks]
    procs = [
        ctx.Process(
            target=_serve_rank,
            args=(rank, cfg, ready, i, pipes[i][1], keys[i], placeholders),
            name=f"WeightCache{i}",
        )
        for i, (rank, cfg) in enumerate(ranks)
    ]
    # A flag, and no logging: a signal can land inside a lock or a log write.
    signaled, idle = [], []
    signal.signal(signal.SIGINT, lambda *_: signaled.append(1))
    signal.signal(signal.SIGTERM, lambda *_: signaled.append(1))
    t0 = time.monotonic()
    # Before the ranks take their GPUs: their state names it to servers.
    prune_daemon_files()
    # With EPLB the servers move the experts they map.
    moves = ranks[0][1].eplb_enable
    server = _Server(daemon_socket(os.getpid()), "daemon", ranks=n, moves=moves)
    server.model = model  # the checkpoint its weights are
    server.watch_idle(_IDLE_TIMEOUT_S, lambda: idle.append(1), all_serving)
    # The GPU each rank holds, and the processes of a `load` under way.
    gpus, loaders = [None] * n, []
    server.load = lambda model, only=None, said=None: _load(
        held, model, server, gpus, keys, loaders, only, said, fill=None
    )
    server.restore = lambda said: _restore(server, gpus, said)
    # A parallel first start: its ranks hand out placeholders, written meanwhile.
    server.filling = placeholders
    if placeholders:
        server._changing.acquire()  # before a rank holds any: `_fill` lets go
    # They copy the checkpoint to their GPUs as a model runner does.
    with scoped_env(**pageable_copy_env()):
        for p in procs:
            p.start()
    if placeholders:
        threading.Thread(
            target=_fill,
            args=(held, server, gpus, keys, loaders, all_serving),
            name="weight-cache-fill",
            daemon=True,
        ).start()
    serving: set[int] = set()
    exited = []
    while not (signaled or idle):
        with contextlib.suppress(queue.Empty):
            what, i, gpu = ready.get(timeout=1.0)
            if what == "holds":  # it has taken its GPU and loads
                gpus[i] = gpu
                server.add(gpu, pipes[i][0], keys[i])
                continue
            serving.add(i)
            server.serves(gpus[i])
            if len(serving) == n:
                all_serving.set()
                held_as = "placeholders" if placeholders else "weights"
                logger.info(
                    f"{_TAG} daemon ready: {n} rank(s) hold their {held_as} "
                    f"({time.monotonic() - t0:.0f}s)"
                )
        exited = [p for p in procs if p.exitcode is not None]
        if exited:
            break
    # A Ctrl-C reaches the ranks too: their exit is then no failure. Nor is
    # an exit with 0: that rank's load cannot be cached (_load_and_serve).
    gone = [] if signaled or idle else exited
    failed = [p.name for p in gone if p.exitcode != 0]
    if gone:
        say = logger.error if failed else logger.info
        names = [p.name for p in gone]
        say(f"{_TAG} daemon process(es) {names} exited; stopping the daemon")
    server.stopping = True  # no server gets weights that are about to go
    # A load's write processes are `_load`'s to reap: only ended from here.
    for p in loaders:
        with contextlib.suppress(ValueError):  # closed: it has reaped that one
            if p.pid:
                p.terminate()
    # Each lets go of its GPU and exits.
    shutdown_all_processes(procs, 60)
    server.close()
    del store
    logger.info(f"{_TAG} daemon stopped")
    if failed:
        raise SystemExit(1)


def _fill(held, server, gpus, keys, loaders, all_serving) -> None:
    """A parallel first start: write the checkpoint into the placeholders the
    ranks hand out, as a `load` writes one, under ``server._changing``
    (`run_daemon` took it). One that fails leaves them stopped for good."""
    try:
        why = _load(held, None, server, gpus, keys, loaders, fill=all_serving)
    except Exception as e:  # said with its traceback, and the weights stopped
        logger.exception(f"{_TAG} daemon: writing its checkpoint raised")
        why = [repr(e)]
    try:
        if why:
            logger.error(f"{_TAG} daemon: its weights stay placeholders: {why}")
            server.stop(firm=True)
    finally:  # whatever the stop does: the launch that waits is answered
        server.filling = False
        server._changing.release()


def _restore(server, gpus, said: dict) -> list[str]:
    """`restore`: the weights as their load left them. The servers hold
    their engines and undo what they did to them (EPLB moves its experts
    back); the groups of modules that hold a storage that then still differs
    from the load's checksums are written again from the checkpoint (all of
    them, if a server could not undo). ``said``: what it did (``unfit``: it
    left the weights not fit to use). Returns why it was not done ([]: it
    was)."""
    if None in gpus:
        return ["the daemon's ranks have not all taken their GPUs yet"]
    why = server.cannot_stop()
    if why:
        return why
    said["undone"], failed = server.undo()
    try:
        differs = {gpu: server._ask(gpu, "differs") for gpu in gpus}
        said["storages_differed"] = sum(map(len, differs.values()))
        said["bytes_rewritten"] = 0
        if not failed and not said["storages_differed"]:
            # What ran goes on: the same weights.
            return server.resume(changed=False)
        # An undo that failed leaves them anywhere: all of them are written.
        why = server.load(None, None if failed else differs, said)
    except Exception as e:  # noqa: BLE001 - the servers are held: let go below
        why = [f"restore failed: {e!r}"]
    if why and failed and not said.get("writing"):
        # Nothing was written after an undo that failed: they are not known
        # to be as their load left them, so no server goes on with them.
        why.insert(
            0,
            "the weights may not be as their load left them: the servers stay "
            "stopped until a load, or restart them",
        )
        why += server.stop(firm=True)
        said["unfit"] = True  # no refusal: a failure to whoever asked
    elif why and not server.stopped:
        # Refused with the undo done (nothing written), or written and a
        # server could not go on: those held for it are told to use them.
        why += server.resume(changed=False)
    return failed * bool(why) + why


def _load(
    held, model, server, gpus, keys, loaders, only=None, said=None, *, fill
) -> list[str]:
    """`load`: write the checkpoint at ``model`` into the storages this
    daemon's ranks hold, for the servers that have them and for launches to
    come: a group of modules at a time (_load_rank), with the servers stopped
    meanwhile. Returns why it was not done ([]: it was). ``held``: what the
    daemon started with (run_daemon); ``model`` None: the checkpoint it
    holds, written again where a load leaves it; ``only``: just the groups of
    modules these storages are in ({GPU: their keys}); ``said``: told that it
    began to write (``writing``) and how many bytes it wrote; ``fill``: `_fill`
    writes placeholders, held by every rank once it is set: no server is asked
    or stopped."""
    again, model = model is None, model or server.model
    if model != server.model and not (os.path.isabs(model) and os.path.isdir(model)):
        # Nothing but a local directory: no Hub lookup, and no path that
        # means another one to the daemon than to the server that was asked.
        why = f"{model} is not the absolute path of a directory here"
        return [f"{why}: a load takes a local checkpoint"]
    if None in gpus and not fill:
        return ["the daemon's ranks have not all taken their GPUs yet"]
    why = [] if fill else server.cannot_stop()
    if why:
        return why
    try:
        store, ranks, new = _launch(held, model)
    except Exception as e:  # noqa: BLE001 - told to whoever asked
        return [f"this daemon's launch cannot be laid out for it: {e!r}"]
    if again and only is not None and new != keys:
        # Some groups from these files beside the others' old values.
        return ["the checkpoint it holds changed on disk"]
    spec = held.config.speculative_config
    if new != keys and spec and spec.standalone_checkpoint():
        # Said before anything is started for it: a load does not write it.
        why = "this daemon's launch has a drafter from a checkpoint of its own"
        return [f"{why}: it takes no other checkpoint"]
    # Other files than the ones loaded: whether they are the same model's.
    why = _differs(held, model, server.model, keys) if new != keys else []
    if why:
        return ["it is not another checkpoint of the model this daemon holds:"] + why
    if (
        not again
        and new == keys
        and not any(server._ask(gpu, "poisoned") for gpu in gpus)
    ):
        # What the daemon holds: there is nothing to write, only to use again,
        # also by a server that could not go on when it was loaded, or that
        # could not take other weights.
        waits = server.stopped or server.unfollowed
        return server.resume(changed=False) if waits else []
    why = [] if fill else server.cannot_stop(rewrite=True)
    if why:
        return ["a server that has the weights cannot take others:"] + why
    t0 = time.monotonic()
    ctx = multiprocessing.get_context("spawn")
    pipes = [ctx.Pipe() for _ in ranks]
    conns = [conn for conn, _ in pipes]
    loaders += [
        ctx.Process(
            target=_load_rank, args=(rank, cfg, pipes[i][1]), name=f"WeightLoad{i}"
        )
        for i, (rank, cfg) in enumerate(ranks)
    ]
    try:
        with scoped_env(**pageable_copy_env()):
            for p in loaders:
                p.start()
        if server.stopping:  # started past its notice (run_daemon): reaped below
            return ["the daemon is shutting down"]
        # Theirs alone from here: one that dies ends its pipe, so no send to
        # it waits for good.
        for _, theirs in pipes:
            theirs.close()
        if fill:
            fill.wait()  # they started up while the ranks loaded their placeholders
        for gpu, conn in zip(gpus, conns):
            payload = server._ask(gpu, "payload")
            with contextlib.suppress(OSError):  # it has gone: _loaded says why
                conn.send(payload)
                conn.send(only and only[gpu])
        # Ready, only the writing is left: the groups each would write.
        why, needs = _loaded(loaders, conns)
        if why:
            return why
        # Every rank writes the same ones: a group's load may be collective.
        groups = None if only is None else sorted(set().union(*needs))
        t1 = time.monotonic()
        why = [] if fill or server.stopped else server.stop(load=model, restore=again)
        if why:
            return ["a server that has the weights cannot stop using them:"] + why
        if said is not None:
            said["writing"] = True  # from here a failure, no longer a refusal
        for gpu, conn in zip(gpus, conns):
            if not fill:
                server._tell(gpu, "writing")
            with contextlib.suppress(OSError):  # it has gone: _loaded says why
                conn.send(groups)  # the go
        # The keys they are under now, and the storages each wrote.
        why, written = _loaded(loaders, conns)
        written_by = list(zip(gpus, written))
        for gpu, (key, wrote) in written_by:
            why += server._ask(gpu, ("filled", key, model, wrote))
        if why:  # stays stopped: no server may go on with them
            return ["the weights are neither checkpoint's now, load again:"] + why
        keys[:] = new
        server.model = model
        if said is not None:
            said["bytes_rewritten"] = sum(
                server._ask(gpu, ("bytes", wrote)) for gpu, (_, wrote) in written_by
            )
        # The layers written are where a load leaves them, wherever EPLB had
        # their experts.
        server.settled(
            groups
            and set().union(
                *(server._ask(gpu, ("places", wrote)) for gpu, (_, wrote) in written_by)
            )
        )
        why = server.resume(changed=True, keys=dict(zip(gpus, new)), model=model)
        logger.info(
            f"{_TAG} daemon: loaded {model} into the weights it holds (ready in "
            f"{t1 - t0:.1f}s, {'written in' if fill else 'servers stopped for'} "
            f"{time.monotonic() - t1:.1f}s)"
        )
        if why:
            return ["the weights are loaded, but a server cannot go on:"] + why
        return []
    finally:
        shutdown_all_processes([p for p in loaders if p.pid], 10)
        del loaders[:], store


# A module this large loads by itself when a checkpoint is loaded into the
# weights a daemon holds; the smaller ones load together, first.
_GROUP_BYTES = 256 << 20


class _Groups:
    """`load_model`'s ``units`` for a load into the storages a daemon rank
    holds (``plan`` and ``make``: its export's): everything but the large
    children (`_GROUP_BYTES`) of the model's outermost ModuleLists first, then
    those one at a time. A parameter the daemon holds as the model builds it
    is loaded where it is held; another one has memory of its own until its
    group is written.

    Modules are processed in this order: those before the first group, each
    group in turn, then the modules of no group that come after the first
    group. Any load's order but for those last ones; and a group after the
    one being processed is not loaded yet: reading its weights fails (they
    are on meta), where any other load would have read them unprocessed.

    `select` has only some groups loaded (what a `restore` found changed):
    the others stay as the daemon holds them, mapped and not processed.

    ``weights_iterator``: what the load reads the checkpoint through, once a
    group."""

    REST = ""

    def __init__(self, model: nn.Module, plan: dict, make, device, *, weights_iterator):
        self.model, self.make, self.device = model, make, device
        self.weights_iterator = weights_iterator
        self._kept: list[str] = []  # the groups `select` left out
        self.written = 0
        # Where the time goes: reading the checkpoint into the groups, their
        # processing, writing them where the daemon holds them.
        self.seconds = {"read": 0.0, "process": 0.0, "write": 0.0}
        self._since = time.perf_counter()
        self.groups: dict[str, nn.Module] = {}
        for name, mod in model.named_modules():
            inside = any(name.startswith(g + ".") for g in self.groups)
            if isinstance(mod, nn.ModuleList) and not inside:
                for i, child in enumerate(mod):
                    held = sum(p.numel() * p.element_size() for p in child.parameters())
                    if held >= _GROUP_BYTES:
                        self.groups[f"{name}.{i}" if name else str(i)] = child
        self._of: dict[str, str] = {}
        # Each group's part of the plan, and its parameters as built:
        # (module, name, parameter, where the daemon holds it as built).
        self.plans: dict[str, dict] = {key: {} for key in self.order()}
        for path, item in plan.items():
            self.plans[self.of(path.partition("::")[0] + ".")][path] = item
        self.params: dict[str, list] = {key: [] for key in self.order()}
        for path, mod in model.named_modules():
            for k, p in mod._parameters.items():
                if p is None:
                    continue
                meta = plan.get(path, {}).get("params", {}).get(k) or {}
                there = (
                    isinstance(meta.get("storage"), int)
                    and tuple(meta["shape"]) == tuple(p.shape)
                    and meta["dtype"] == p.dtype
                )
                self.params[self.of(path + ".")].append(
                    (mod, k, p, meta if there else None)
                )

    def _lap(self, phase: str) -> None:
        torch.cuda.synchronize(self.device)  # what was started is that phase's
        now = time.perf_counter()
        self.seconds[phase] += now - self._since
        self._since = now

    def order(self) -> list[str]:
        return [k for k in (self.REST, *self.groups) if k not in self._kept]

    def of(self, name: str) -> str | None:
        key = self._of.get(name)
        if key is None:
            match = (g for g in self.groups if name.startswith(g + "."))
            key = self._of[name] = next(match, self.REST)
        return None if key in self._kept else key

    def storages(self, keys) -> set:
        """The storages (their keys) these groups' parts of the plan lie in."""
        return set().union(
            *(at for key in keys for at in plan_storages(self.plans[key]).values())
        )

    def needed(self, storages: set) -> list[str]:
        """The groups any of these storages lies in."""
        return [k for k in self.order() if self.storages([k]) & storages]

    def select(self, keys) -> None:
        """Load only these groups."""
        self._kept = [k for k in self.order() if k not in keys]
        for key in self._kept:
            install(self.model, self.plans[key], self.make)

    def keeps(self, name: str) -> bool:
        """Whether the module ``name`` is of a group left out: not processed."""
        return self.of(name + ".") is None

    def modules(self, key: str) -> list:
        self._lap("read")  # asked for once the group's tensors are in
        if key != self.REST:
            named = self.groups[key].named_modules()
            return [(f"{key}.{name}" if name else key, mod) for name, mod in named]
        # The ones before the first group; those after it are processed
        # after all the groups.
        before = []
        for name, mod in self.model.named_modules():
            if name in self.groups:
                break
            before.append((name, mod))
        return before

    def own_bytes(self, key: str) -> int:
        """What a group's parameters take beside the weights while it loads."""
        return sum(
            p.numel() * p.element_size()
            for _, _, p, there in self.params[key]
            if there is None
        )

    def begin(self, key: str) -> None:
        self._since = time.perf_counter()
        for _, k, p, there in self.params[key]:
            if not p.is_meta:
                continue  # tied to one that has memory
            data = None if there is None else self.make(there)
            if data is None or not data.is_contiguous():
                data = zeroed_like(p, self.device)
            new = nn.Parameter(data, requires_grad=p.requires_grad)
            # The object the loader has, with the attributes it reads. Not the
            # streamer's swap, which raises: this one names what cannot be given.
            if not swap_param(p, new, dict(vars(p))):
                raise RuntimeError(f"{key}.{k}: its parameter cannot be given memory")

    def end(self, key: str) -> None:
        if key != self.REST:  # that one: once all its modules are processed
            self.write(key)

    def write(self, key: str) -> None:
        """Write a loaded group where the daemon holds it, and have the model
        hold that from here on: the group's own memory is free again."""
        self._lap("process")
        self.written += refill(self.model, self.plans[key], self.make)
        install(self.model, self.plans[key], self.make)
        for mod, k, p, _ in self.params[key]:
            if mod._parameters.get(k) is not p:  # replaced: what was read
                p.data = torch.empty(0, dtype=p.dtype, device=p.device)
        torch.cuda.empty_cache()
        self._lap("write")


def _same_state_left(what: str, unshippable, unwritten, same_globals: bool) -> None:
    """Raise unless loading ``what`` (the model, its drafter) left the state
    the held load did: nothing the daemon cannot hold, every parameter that
    load wrote written, the same globals changed."""
    why = list(unshippable) + sorted(f"{n}: not written" for n in unwritten)
    if not same_globals:
        why.append("other globals")
    if why:
        raise RuntimeError(
            f"loading {what} leaves other state than the held: {why[:8]}"
        )


class _HeldLoad:
    """get_model's loader for a `load`: build on meta, and write the
    checkpoint into the storages the daemon's rank holds (``held``: their
    payload), a group of modules at a time (_Groups), once the main process
    says no server serves on them. So the model's weights are never there
    twice; its drafter's are, until `_write_draft` has written them.
    ``only``: write just the groups these storages lie in (the main process
    says which, once it has every rank's); ``wrote``: what was written then."""

    DRAFT = "<drafter>"  # among the groups: the drafter the daemon holds

    def __init__(self, rank: int, held: dict, conn, only=None):
        self.rank, self.held, self.conn = rank, held, conn
        self.only, self.wrote = only, None

    def _held_draft(self, config, device):
        """The drafter this write may have to write (its storages, how to
        rebuild its tensors); None: the daemon holds none, or it is a
        checkpoint of its own, which no write writes."""
        draft, spec = self.held["draft"], config.speculative_config
        theirs = set()
        if draft:
            process = draft["process"]
            theirs = set(draft["export"]["storages"]) | set(process["storages"])
        writes = self.only is None or self.only & theirs
        if spec and spec.standalone_checkpoint():
            if writes:
                raise RuntimeError(
                    "its drafter is a checkpoint of its own, whose weights a "
                    "load does not write"
                )
            return None
        if not draft:
            return None
        if writes and (process["storages"] or process["host"]):
            raise RuntimeError("loading its drafter creates tensors outside the model")
        make, _ = _maker(draft["export"], device)
        return SimpleNamespace(theirs=theirs, make=make)

    def _built_draft(self, config, device, target):
        """This write's drafter, built as the daemon's rank built its own, and
        the bytes that took on the device. Run before any server stops, so
        what it refuses leaves the weights as they are."""
        held = self.held["draft"]
        before = torch.cuda.memory_allocated(device)
        try:
            drafter = _build_draft(config, device, target, self.rank)
        except Exception as e:
            raise RuntimeError(f"its drafter cannot be built: {e!r}") from e
        built = exported_structure(structure(drafter.model), held["export"])
        why = _diff_key(held["structure"], built)
        if why:
            raise RuntimeError(
                f"it builds another drafter than the one held: {why[:8]}"
            )
        return drafter, torch.cuda.memory_allocated(device) - before

    def _write_draft(self, config, drafter, make) -> int:
        """Load ``drafter`` whole, after the model, as the daemon's rank loaded
        its own, and write it where that holds it. Returns the bytes written."""
        draft = self.held["draft"]
        try:
            rec = _load_draft(config, drafter)
        except Exception as e:
            raise RuntimeError(f"its drafter could not be loaded: {e!r}") from e
        _same_state_left(
            "its drafter",
            rec.export["unshippable"],
            set(draft["loaded"]) - set(rec.loaded),
            rec.process["changes"] == draft["process"]["changes"],
        )
        return refill(rec.model, draft["export"]["plan"], make)

    def __call__(self, config, model_class, device):
        held, label = self.held, worker_process_name(config, self.rank)
        if config.load_dummy:  # a whole load fills them before processing, this after
            raise RuntimeError("its weights are dummies (--load_dummy)")
        self.key = compute_key(config, self.rank)
        export, process = held["export"], held["process"]
        with params_on_meta():
            model = build_model(config, model_class, device)
        # A parameter built under several names (tied) is written under any.
        aliases: dict[int, set] = {}
        for name, p in model.named_parameters(remove_duplicate=False):
            aliases.setdefault(id(p), set()).add(name)
        why = _diff_key(held["structure"], exported_structure(structure(model), export))
        if why:
            raise RuntimeError(f"it builds another model than the one held: {why[:8]}")
        if any(hasattr(m, "get_streaming_deferred_modules") for m in model.modules()):
            raise RuntimeError("its modules combine each other's weights at load")
        if process["storages"] or process["host"]:
            raise RuntimeError("loading it creates tensors outside the model")
        draft = self._held_draft(config, device)
        make, _ = _maker(export, device)
        root = local_model_dir(config.model)
        # Said before any server stops: a load that reads nothing, or not every
        # shard, would write what is held back as another checkpoint's.
        verify_shard_files_present(root)
        groups = _Groups(
            model,
            export["plan"],
            make,
            device,
            weights_iterator=wi.indexed_weights_iterator(root),
        )
        # A group is installed by itself: said before any server stops.
        split = sorted(p for part in groups.plans.values() for p in split_objects(part))
        if split:
            raise RuntimeError(
                "an object its load creates is held from several groups of "
                f"modules: {split[:8]}"
            )
        drafter, beside = None, 0
        if draft:
            drafter, beside = self._built_draft(config, device, model)
        # A group's own memory twice (its processing), or as much again as the
        # built drafter, which loads whole after them; both sides count it.
        own = list(map(groups.own_bytes, groups.order()))
        asked = beside + max(own[0] + 2 * max(own), beside) + (2 << 30)
        free = beside + torch.cuda.mem_get_info(device)[0]
        if free < asked:
            raise RuntimeError(
                f"{free / (1 << 30):.2f} GiB free on its GPU, and its largest group "
                f"of modules or drafter takes about {asked / (1 << 30):.2f} GiB to load"
            )
        needs = None
        if self.only is None:
            # The loader's own prefetch reads behind the load, whole files: of
            # no use to a group's tensors once the servers are stopped.
            wi.read_ahead(root)
        else:
            needs = groups.needed(self.only)
            if draft and self.only & draft.theirs:
                needs.append(self.DRAFT)
        states = [process_snapshot(config)]
        self.conn.send((None, needs))  # ready
        chosen = self.conn.recv()  # the go: no server serves on the weights now
        if chosen is not None:
            groups.select(chosen)
            self.wrote = groups.storages(groups.order())
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        loaded = load_weights(model, config, units=groups)
        if groups.REST in groups.order():
            groups.write(groups.REST)
        states.append(process_snapshot(config))
        changed = process_export(states)
        # What the held load wrote and this one did not keeps the old values.
        lacks = set(held["loaded"]) - loaded
        lacks -= set().union(*(a for a in aliases.values() if a & loaded))
        _same_state_left(
            "it",
            _leftover_meta(model) + changed["unshippable"],
            (n for n in lacks if groups.of(n) is not None),
            # Some groups' loads leave only some of what the whole load does.
            chosen is not None or changed["changes"] == process["changes"],
        )
        peak = torch.cuda.max_memory_allocated(device)
        # Every rank its drafter, if one's differs: its load may be collective.
        if draft and (chosen is None or self.DRAFT in chosen):
            groups.written += self._write_draft(config, drafter, draft.make)
            peak = max(peak, torch.cuda.max_memory_allocated(device))
            if self.wrote is not None:
                self.wrote |= set(held["draft"]["export"]["storages"])
        torch.cuda.synchronize(device)
        took = ", ".join(f"{k} {s:.1f}s" for k, s in groups.seconds.items())
        logger.info(
            f"{_TAG} {label}: wrote {groups.written / (1 << 30):.2f} GiB into the "
            f"weights the daemon holds in {time.perf_counter() - t0:.1f}s ({took}), "
            f"{sum(k != groups.REST for k in groups.order())} module(s) by "
            "themselves, with at most "
            f"{peak / (1 << 30):.2f} GiB of its own "
            f"({asked / (1 << 30):.2f} GiB free asked)"
        )
        return model


def _rank_process(rank: int, config, title: str) -> torch.device:
    """What a daemon's rank process does to itself first, the one that holds
    a GPU's weights and the one that writes them for a `load` alike: its GPU."""
    enable_orphan_reaping()  # dies with the daemon's main process
    set_process_title(f"{title}_{worker_process_name(config, rank)}")
    setup_weight_cache_rank_process(
        master_addr=config.master_addr, master_port=str(config.port)
    )
    tune_gc()
    gpu = torch.device("cuda", local_device_index(config, rank))
    # a failure warns, as in the engine's workers (numa_bind_to_node)
    numa_bind_to_node(gpu.index, f"weight cache rank {rank}")
    return gpu


def _load_rank(rank: int, config, conn) -> None:
    """One GPU's process of a `load`: the daemon rank's payload comes on
    ``conn``; it says when it is ready to write, writes on the go, and sends
    the key the weights are under then."""
    _rank_process(rank, config, "WeightLoad")
    label = worker_process_name(config, rank)
    try:
        loader.MOE_PREPARE_FINALIZE = False
        device = _init_env(config, rank)
        load = _HeldLoad(rank, pickle.loads(conn.recv()), conn, conn.recv())
        get_model(config, device, load)
        conn.send((None, (load.key, load.wrote)))
    except Exception as e:  # told to the main process
        conn.send((f"{label}: {e!r}", None))
        raise
    signal.pause()


def _loaded(procs, conns) -> tuple[list[str], list]:
    """What a `load`'s rank processes send when they have loaded: (why one
    failed, each one's payload as it travels). The first failure ends the
    wait: the others may wait for that rank in a collective."""
    sent = [None] * len(procs)
    while None in sent:
        for i, (p, conn) in enumerate(zip(procs, conns)):
            if sent[i] is not None or not conn.poll(0.2):
                continue
            try:
                sent[i] = conn.recv()
            except (EOFError, OSError):  # it has gone without a word
                p.join(10)
                sent[i] = (f"{p.name} exited with {p.exitcode}", None)
        failed = [s[0] for s in sent if s and s[0]]
        if failed:
            return failed, []
    return [], [s[1] for s in sent]


def _serve_rank(
    rank: int, config, ready, index: int, conn, launch_key, placeholders: bool
) -> None:
    """One GPU's daemon process: load this rank's shard, then give it to the
    main process when that asks on ``conn``, until stopped. ``index``: this
    rank on ``ready``, where it reports the GPU it holds and that it serves;
    ``launch_key``: what a launch's main process knows this load by;
    ``placeholders``: a parallel first start's, which `_fill` writes."""
    gpu = _rank_process(rank, config, "WeightCache")
    t0 = time.perf_counter()
    # Hold the GPU first: until then servers and `shutdown` cannot see this daemon.
    path = gpu_path(gpu_identity(gpu))
    lock = _DaemonLock(
        path,
        name=worker_process_name(config, rank),
        model=config.model,
        gpu=gpu_identity(gpu),
        # The launch's main process: SIGTERM there stops the whole daemon,
        # and servers connect to its socket.
        daemon_pid=os.getppid(),
        socket=daemon_socket(os.getppid()),
        log=_log_file(),
        idle_timeout_s=_IDLE_TIMEOUT_S,
    )
    ready.put(("holds", index, os.path.basename(path)))
    # MoE communication setup is left to the servers that take the weights.
    loader.MOE_PREPARE_FINALIZE = False
    device = _init_env(config, rank)
    holder, pool = _load_and_serve(
        config, rank, device, conn, lock, t0, launch_key, placeholders
    )
    # A flag: a handler that takes a lock could land inside its holder.
    signaled = []
    signal.signal(signal.SIGTERM, lambda *_: signaled.append(1))
    signal.signal(signal.SIGINT, lambda *_: signaled.append(1))
    ready.put(("serves", index, None))
    holder.serve(lambda: bool(signaled))
    # Clients that mapped the weights keep them until they exit.
    lock.release()
    del pool  # held while the weights in it are served
    logger.info(f"{_TAG} {worker_process_name(config, rank)}: stopped serving")


def _log_file() -> str | None:
    """The file this process writes its output to (a daemon ATOM_PRELOAD
    started has one), for `status`."""
    with contextlib.suppress(OSError):
        out = os.readlink("/proc/self/fd/1")
        if os.path.isfile(out):
            return out
    return None


def _load_and_export(config, build, load) -> SimpleNamespace:
    """Build and load as a server does, and take what loading changed. The
    export is taken at once: nothing that runs later (the drafter) may show
    in it."""
    rec = SimpleNamespace(model=build())
    rec.built, before = structure(rec.model), snapshot(rec.model, config)
    # Around the load only: what constructing does, clients do.
    states = [process_snapshot(config)]
    rec.loaded = load(rec.model)
    states.append(process_snapshot(config))
    rec.export = build_export(rec.model, before, snapshot(rec.model))
    rec.process = process_export(states)
    rec.export["unshippable"] += rec.process["unshippable"]
    return rec


class _DaemonLoad:
    """get_model's loader in the daemon: the disk load and what it changed;
    then the drafter's own weights, apart (each client binds them to its own
    target). ``placeholders``: the model's load reads nothing and leaves
    those, laid out as the checkpoint's are."""

    def __init__(self, rank: int, placeholders: bool):
        self.rank, self.placeholders = rank, placeholders
        self.draft = None

    def __call__(self, config, model_class, device):
        self.key = compute_key(config, self.rank)
        dummy = config.load_dummy
        if self.placeholders:
            # After the key, the checkpoint's as the launch has it. On this
            # process's Config: what the model builds and loads by.
            config.load_dummy = _PLACEHOLDERS

        def load(model):
            # Placeholders overwrite every parameter: the fill, as any load after
            # it, writes each or fails.
            names = model.named_parameters() if self.placeholders else ()
            built = {name for name, _ in names}
            return load_weights(model, config) | built

        self.rec = _load_and_export(
            config, lambda: build_model(config, model_class, device), load
        )
        # The model's only: what a drafter loaded decides what it shares.
        config.load_dummy = dummy
        if config.speculative_config:
            try:
                drafter = _build_draft(config, device, self.rec.model, self.rank)
                self.draft = _load_draft(config, drafter)
            except Exception as e:
                logger.warning(
                    f"{_TAG} {worker_process_name(config, self.rank)}: the drafter "
                    f"is not cached ({e!r}); servers load it from disk",
                    exc_info=True,
                )
        return self.rec.model


def _init_env(config, rank: int):
    """`init_model_env` for a process that only loads: without the device
    communicators (several GiB per GPU)."""
    return init_model_env(config, rank, device_communicators=False)


def _build_draft(config, device, target, rank: int):
    """The drafter of ``target`` as ModelRunner builds it, without its weights."""
    # What building and attaching a drafter reads from its runner, as
    # ModelRunner sets it.
    rope = getattr(get_hf_text_config(config.hf_config), "rope_parameters", None)
    runner = SimpleNamespace(
        model=target,
        config=config,
        device=device,
        rank=rank,
        world_size=config.tensor_parallel_size,
        use_mrope="mrope_section" in (rope or {}),
        tokenID_processor=SimpleNamespace(
            is_pd_producer=kv_config_has_producer(config.kv_transfer_config or {})
        ),
    )
    return construct_drafter(config, device, runner)


def _load_draft(config, drafter) -> SimpleNamespace:
    """A built drafter's load, and what it changed."""
    rec = _load_and_export(
        config, lambda: drafter.model, lambda _: drafter.load_weights()
    )
    rec.drafter = drafter
    return rec


def _draft_payload(d, target, label: str) -> dict | None:
    """The drafter's part of the payload; None: servers load it from disk."""
    if d is None:
        return None
    why = d.export["unshippable"] or _leave_out_shared(d, target)
    if why:
        logger.warning(
            f"{_TAG} {label}: the drafter is not cached, servers load it from disk: "
            f"{why[:10]}"
        )
        return None
    return {
        "export": d.export,
        "process": d.process,
        "structure": exported_structure(d.built, d.export),
        "loaded": sorted(d.loaded),
    }


def _leave_out_shared(d, target) -> list[str]:
    """Each client's attach_to_target replaces some drafter modules with the
    target's (embed, lm_head); left out, the daemon holds no copies of them.
    Returns why the drafter cannot be cached."""
    before = dict(d.model.named_modules(remove_duplicate=False))
    try:
        d.drafter.attach_to_target(target, d.loaded)
    except Exception as e:  # noqa: BLE001 - only the drafter goes uncached
        return [f"attach_to_target failed: {e!r}"]
    after = dict(d.model.named_modules(remove_duplicate=False))
    lost = leave_out(d.export, {p for p, m in before.items() if after.get(p) is not m})
    # An object below a replaced module may be one a kept module holds too.
    return [
        f"{p}: changed by the load, below a module attaching replaces" for p in lost
    ]


def _own_vram(pdev: str, fdinfo: str = "/proc/self/fdinfo") -> int | None:
    """The memory this process holds on the GPU at PCI address ``pdev``, as
    the kernel counts it for the process (DRM fdinfo); None: it does not say."""
    units, held = {"KiB": 10, "MiB": 20}, []
    for path in glob.glob(os.path.join(fdinfo, "*")):
        with contextlib.suppress(OSError, ValueError, KeyError), open(path) as f:
            info = dict(line.split(":", 1) for line in f if ":" in line)
            if info["drm-pdev"].strip() == pdev:
                n, unit = info["drm-memory-vram"].split()
                held.append(int(n) << units[unit])
    return max(held, default=None)


def _own_device_memory(device) -> int:
    """What this process holds on ``device``: the device's total would count
    a server that starts beside a daemon started by hand. No less than the
    allocator holds, where the kernel does not say."""
    own = _own_vram(gpu_pci_bdf(device))
    return max(own or 0, torch.cuda.memory_reserved(device))


def _load_and_serve(config, rank, device, conn, lock, t0, launch_key, placeholders):
    """Load this rank's shard and export it: (what gives it to the main
    process on ``conn``, the pool that holds it). ``placeholders``: in place
    of the shard, handed out unchecked until `_fill` has written it."""
    label = worker_process_name(config, rank)
    load = _DaemonLoad(rank, placeholders)
    get_model(config, device, load)
    rec = load.rec
    export, process = rec.export, rec.process
    if export["unshippable"]:
        # The same load leaves the same state: no daemon is started for it
        # again (a launch's main process looks it up by its own key).
        mark_uncacheable(launch_key, export["unshippable"])
        logger.warning(
            f"{_TAG} {label}: loading created state that cannot be shared, so this "
            "daemon exits, and launches with these settings load from disk until "
            "python -m atom.model_loader.weight_cache shutdown: "
            f"{export['unshippable'][:10]}"
        )
        raise SystemExit(0)
    draft = _draft_payload(load.draft, rec.model, label)
    parts = [export, process] + ([draft["export"], draft["process"]] if draft else [])
    keys = [list(p["views"]) for p in parts]
    views = {k: v for p in parts for k, v in p.pop("views").items()}
    pool = _release_other_memory(views, device, label)
    handles = share_storages(views)
    for p, ks in zip(parts, keys):
        p["storages"] = {k: handles[k] for k in ks}
    total = sum(v.numel() for v in views.values())
    # What this process holds beside the weights (its runtime, the kernels it
    # loaded, gaps between the weights); a server's KV budget leaves it out.
    load_extra = max(_own_device_memory(device) - total, 0)
    payload = {
        "key": load.key,
        "structure": exported_structure(rec.built, export),
        "export": export,
        "process": process,
        "draft": draft,
        "load_extra": load_extra,
        # The parameters the load wrote: a `load` has to write each again.
        "loaded": sorted(rec.loaded),
    }
    places = plan_storages(export["plan"])
    if draft:  # EPLB moves the drafter's experts too (include_draft_layers)
        places.update(
            (f"{DRAFT_PLACE}.{p}" if p else DRAFT_PLACE, keys)
            for p, keys in plan_storages(draft["export"]["plan"]).items()
        )
    holder = _Holder(conn, payload, views, label, lock, places)
    if placeholders:
        holder.filling = True
    lock.set_state("serving", bytes=total)
    entries = sum(
        len(i["params"]) + len(i["buffers"]) + len(i["attrs"])
        for i in export["plan"].values()
    )
    logger.info(
        f"{_TAG} {label}: serving {entries} entries "
        f"{'and the drafter ' if draft else ''}({total / (1 << 30):.2f} GiB, and "
        f"{load_extra / (1 << 30):.2f} GiB beside them; loading changed "
        f"{len(process['changes'])} globals) "
        f"after {time.perf_counter() - t0:.1f}s"
    )
    return holder, pool


def _release_other_memory(views: dict, device, label: str) -> torch.cuda.MemPool:
    """Everything but the weights is a client's KV cache lost: free all
    other device memory this process holds, and the gaps between the
    weights (_compact). Returns the pool now holding the weights."""
    with contextlib.suppress(Exception):
        destroy_dist_env()
    if torch.distributed.is_initialized():
        with contextlib.suppress(Exception):
            torch.distributed.destroy_process_group()
    release_checksum_buffers()
    gc.collect()
    # The daemon runs nothing on the GPU but checksums of what it exports,
    # so every other storage still alive (tensors the clients build for
    # themselves, such as RoPE tables, wherever they are held) can go.
    shared = {v.untyped_storage().data_ptr() for v in views.values()}
    for obj in gc.get_objects():
        with contextlib.suppress(Exception):
            if isinstance(obj, torch.Tensor) and obj.is_cuda:
                storage = obj.untyped_storage()
                if storage.nbytes() and storage.data_ptr() not in shared:
                    storage.resize_(0)
    torch.cuda.empty_cache()
    pool = _compact(views, label)
    free, total = torch.cuda.mem_get_info(device)
    gib, weights = 1 << 30, sum(v.numel() for v in views.values())
    reserved = torch.cuda.memory_reserved()
    logger.info(
        f"{_TAG} {label}: device memory used {(total - free) / gib:.2f} GiB: "
        f"weights {weights / gib:.2f}, other allocated "
        f"{(torch.cuda.memory_allocated() - weights) / gib:.2f}, allocator reserved-but-free "
        f"{(reserved - torch.cuda.memory_allocated()) / gib:.2f}, outside the allocator "
        f"{(total - free - reserved) / gib:.2f}"
    )
    return pool


def _compact(views: dict, label: str) -> torch.cuda.MemPool:
    """Move the exported storages out of segments with free space in them,
    into a pool of their own, so those segments can be returned. Loading
    replaces construction-time tensors, and the replacements land in free
    parts of other segments (about 0.9 GiB per GPU on DeepSeek-V4-Pro)."""
    device = torch.cuda.current_device()
    gappy = set()
    for seg in torch.cuda.memory_snapshot():
        free = sum(b["size"] for b in seg["blocks"] if b["state"] == "inactive")
        # More than a segment's own rounding or packing leaves.
        if seg["device"] == device and free >= 20 << 20:
            gappy.update(
                b["address"] for b in seg["blocks"] if b["state"] == "active_allocated"
            )
    pool = torch.cuda.MemPool()
    for key, old in views.items():
        if old.untyped_storage().data_ptr() not in gappy:
            continue
        try:
            with torch.cuda.use_mem_pool(pool):
                views[key] = torch.empty_like(old).copy_(old)
        except torch.OutOfMemoryError:
            logger.warning(f"{_TAG} {label}: no device memory left to compact the rest")
            break
        old.untyped_storage().resize_(0)
    torch.cuda.empty_cache()  # outside the pool's context, which would only empty the pool
    return pool
