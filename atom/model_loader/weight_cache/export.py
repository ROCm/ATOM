# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What the daemon serves: the model state loading produced, found by
diffing the model before and after loading, exported as CUDA IPC handles and
applied to a client's meta-built model."""

from __future__ import annotations

import bisect
import contextlib
import importlib
import os
import sys
import types
import weakref
from typing import Any

import torch
from torch import nn

from atom.model_loader.weight_cache.values import (
    _MODULE_INTERNALS,
    _attrs,
    _entries,
    _fp,
    _import_qual,
    _is_plain,
    _recursable,
    _ref_name,
    _resolve,
    _Unshippable,
    _walk_objects,
    config_objects,
    safe_fp,
)
from atom.model_loader.weight_dispatch import LOAD_NAMES_ATTR
from atom.model_loader.weight_utils import swap_param

_DEEP_DEPTH = 6  # how far below a module the fingerprints of unwalked objects go
_STATE = ("atom", "aiter")  # the packages whose globals process_snapshot covers
# The place of a daemon's drafter among the places of its plan (its modules
# are at DRAFT_PLACE.<their path in the drafter>), which EPLB moves experts at.
DRAFT_PLACE = "<drafter>"


def _check_ipc_layout(t: torch.Tensor) -> None:
    # Both first export and checkpoint refill send bytes without the daemon's
    # address-keyed placement record. A refill reuses the old export plan.
    if t.is_cuda:
        from aiter.ops.flydsl.iod_locality import is_placed

        if is_placed(t):
            raise RuntimeError("weight cache cannot export IOD-placed MoE weights")


def snapshot(model: nn.Module, config=None) -> dict:
    """Everything loading can change in ``model``, with tensor contents
    (daemon only): what the walk exports, and fingerprints of the objects it
    does not reach, which loading must leave alone. ``held``: those objects
    and the config's, which a client has where no walk path leads."""
    walk = {}
    for path, obj, is_module in _walk_objects(model):
        attrs = _attrs(obj, is_module)
        fps = {k: _fp(v) for k, v in attrs.items()}
        entry = {
            "obj": obj,  # held, so no later object can pass for it by its id
            "attrs": fps,
            # Weakly: a freed one's address can come back as another object.
            "refs": {k: _weak(attrs[k]) for k, fp in fps.items() if _by_address(fp)},
        }
        if is_module:
            entry["type"] = f"{type(obj).__module__}.{type(obj).__qualname__}"
            # Parameters are always exported, so their identity is enough (not
            # held: loading frees the ones it replaces).
            entry["params"] = {
                k: None if p is None else weakref.ref(p)
                for k, p in obj._parameters.items()
            }
            entry["buffers"] = {k: _fp(b) for k, b in obj._buffers.items()}
        walk[path] = entry
    deep, held = _unwalked(model)
    held += [obj for _, obj in config_objects(config)] if config is not None else []
    return {"walk": walk, "deep": deep, "held": held}


def _by_address(fp) -> bool:
    """Whether ``_fp`` told this value from others by its address only."""
    return fp[0] == "O" or (fp[0] == "F" and len(fp) == 3)


def _weak(v):
    try:
        return weakref.ref(v)
    except TypeError:  # no weak references to it: its address has to do
        return None


def _unwalked(model: nn.Module) -> tuple[dict, list]:
    """Fingerprints of the attributes of objects the walk does not export
    (deeper than it goes, or held in containers), and those objects."""
    walked = {id(obj) for _, obj, _ in _walk_objects(model)}
    out, seen, held = {}, set(), []
    for mpath, mod in model.named_modules():
        queue = [
            (f"{mpath}::{k}", v, 1)
            for k, v in vars(mod).items()
            if k not in _MODULE_INTERNALS and not isinstance(v, nn.Module)
        ]
        while queue:
            path, v, depth = queue.pop()
            if depth > _DEEP_DEPTH or id(v) in seen:
                continue
            if isinstance(v, (list, tuple, dict)):
                seen.add(id(v))
                items = v.items() if isinstance(v, dict) else enumerate(v)
                queue += [(f"{path}[{k!r}]", x, depth + 1) for k, x in items]
            elif _recursable(v):
                seen.add(id(v))
                if id(v) not in walked:
                    held.append(v)
                for k, x in vars(v).items():
                    if id(v) not in walked:
                        out[f"{path}::{k}"] = _fp(x)
                    if not isinstance(x, (nn.Module, types.ModuleType)):
                        queue.append((f"{path}::{k}", x, depth + 1))
    return out, held


_MAX_HOST_BYTES = 256 << 20  # host tensors travel in the payload


class _Exporter:
    """What one export sends. Tensors as views of whole storages, so aliasing
    survives: device ones shared over IPC (``views``), host ones sent by
    value (``host``). And which objects a client has (``paths``, ``existed``)
    or gets (``created``)."""

    def __init__(self, paths: dict[int, str] | None = None, existed=None):
        self.views: dict[int, torch.Tensor] = {}  # device storages as uint8
        self.host: dict[str, tuple[torch.Tensor, bool]] = {}  # (bytes, pinned)
        self.host_bytes = 0
        self.int64s: list[torch.Tensor] = []  # may be tables of addresses
        # What a client has too, its own: the modules and objects loading
        # left at their walk paths (id -> path).
        self.paths = paths or {}
        # The other objects there were before loading (ids; None: unknown,
        # so no object counts as created by it), and those sent so far.
        self.existed = existed
        self.created: dict[int, int] = {}

    def creates(self, v) -> bool:
        """Loading created ``v``, and its attributes are all there is to it."""
        cls = type(v)
        return (
            self.existed is not None
            and id(v) not in self.existed
            and _recursable(v)
            and cls.__new__ is object.__new__
            and not any(getattr(c, "__slots__", None) for c in cls.__mro__)
        )

    def unshippable(self) -> list[str]:
        out = []
        if self.host_bytes > _MAX_HOST_BYTES:
            out.append(f"{self.host_bytes >> 20} MiB of host tensors")
        # An address in this process's memory means nothing in a client.
        spans = [(ptr, ptr + v.numel()) for ptr, v in self.views.items()]
        spans += [
            (int(k[len("host:") :]), int(k[len("host:") :]) + b.numel())
            for k, (b, _) in self.host.items()
        ]
        spans.sort()
        starts, end = [lo for lo, _ in spans], max((hi for _, hi in spans), default=0)
        for t in self.int64s if spans else ():
            inside = t[(t >= starts[0]) & (t < end)]
            if any(
                x < spans[bisect.bisect_right(starts, x) - 1][1]
                for x in inside.flatten().tolist()
            ):
                out.append(
                    f"an int64 tensor {tuple(t.shape)} holds addresses of the "
                    "daemon's memory"
                )
        return out

    def tensor(self, t: torch.Tensor) -> dict:
        _check_ipc_layout(t)
        t = t.detach()
        if t.dtype == torch.int64 and 0 < t.numel() <= 1 << 16:
            self.int64s.append(t)
        st = t.untyped_storage()
        if st.nbytes() == 0:
            # No allocation, so no IPC handle: rebuilt locally.
            return {
                "empty": "cuda" if t.is_cuda else "cpu",
                "shape": tuple(t.shape),
                "stride": tuple(t.stride()),
                "dtype": t.dtype,
            }
        whole = torch.empty(0, dtype=torch.uint8, device=t.device).set_(
            st, 0, (st.nbytes(),), (1,)
        )
        if t.is_cuda:
            key = st.data_ptr()
            self.views.setdefault(key, whole)
        else:
            key = f"host:{st.data_ptr()}"
            if key not in self.host:
                self.host_bytes += st.nbytes()
                if self.host_bytes > _MAX_HOST_BYTES:
                    return {"refused": True}  # too much to send: see unshippable
                pinned = torch.cuda.is_available() and t.is_pinned()
                self.host[key] = (whole.clone(), pinned)
        return {
            "storage": key,
            "offset": t.storage_offset(),
            "shape": tuple(t.shape),
            "stride": tuple(t.stride()),
            "dtype": t.dtype,
        }


def _pack(v: Any, ex: _Exporter, depth: int = 0):
    """``v`` as it travels: ("T", meta[, attributes]) a tensor, ("R", name) a
    module-level function or class, ("V", value) a plain value, ("P", path)
    the client's own object at a walk path, ("B", path, name) a bound method
    of one,
    ("O", class, n, attributes) an object loading created and ("M", n) that
    one again, ("C", is_tuple, items) and ("D", items) containers. Raises
    _Unshippable, and then nothing in ``v`` counts as sent."""
    sent = len(ex.created)
    try:
        return _packed(v, ex, depth)
    except _Unshippable:
        for created in list(ex.created)[sent:]:
            del ex.created[created]
        raise


def _packed(v: Any, ex: _Exporter, depth: int):
    if isinstance(v, torch.Tensor):
        # With the attributes loading gave it (a weight's layout flag), as a
        # parameter's travel; what cannot travel is the client's own.
        attrs = []
        for k, x in vars(v).items():
            with contextlib.suppress(_Unshippable):
                attrs.append((k, _pack(x, ex, depth + 1)))
        return ("T", ex.tensor(v), attrs) if attrs else ("T", ex.tensor(v))
    ref = _ref_name(v)
    if ref:
        return ("R", ref)  # a module-level function or class, by name
    if _is_plain(v):
        return ("V", v)
    if id(v) in ex.paths:
        return ("P", ex.paths[id(v)])  # the client's own, where it has it
    if (
        isinstance(v, types.MethodType)
        and id(v.__self__) in ex.paths
        and getattr(v.__self__, v.__name__, None) == v
    ):
        return ("B", ex.paths[id(v.__self__)], v.__name__)
    if id(v) in ex.created:
        return ("M", ex.created[id(v)])  # sent already: that one again
    # Not a tuple subclass: as a list, isinstance checks would go another way.
    if depth < 8 and (isinstance(v, list) or type(v) is tuple):
        return ("C", type(v) is tuple, [_pack(x, ex, depth + 1) for x in v])
    if depth < 8 and isinstance(v, dict) and all(_is_plain(k) for k in v):
        return ("D", [(k, _pack(x, ex, depth + 1)) for k, x in v.items()])
    cls = _ref_name(type(v))
    if depth < 8 and cls and ex.creates(v):
        # E.g. the method of experts quantized while loading. Numbered first:
        # its attributes, or another holder, may refer to it.
        ex.created[id(v)] = n = len(ex.created)
        items = [(k, _pack(x, ex, depth + 1)) for k, x in vars(v).items()]
        return ("O", cls, n, items)
    raise _Unshippable(f"{type(v).__module__}.{type(v).__qualname__}")


def _unpack(p, make, resolve=None, created=None):
    """``make``: a tensor from its meta; ``resolve``: the object at a path;
    ``created``: the objects rebuilt so far, by number."""
    kind = p[0]
    if kind == "T":
        t = make(p[1])
        for k, x in p[2] if len(p) > 2 else ():
            setattr(t, k, _unpack(x, make, resolve, created))
        return t
    if kind == "V":
        return p[1]
    if kind == "R":
        return _import_qual(*p[1].split(":"))
    if kind == "P":
        return resolve(p[1])
    if kind == "B":
        return getattr(resolve(p[1]), p[2])
    if kind == "M":
        return created[p[1]]
    if kind == "C":
        items = [_unpack(x, make, resolve, created) for x in p[2]]
        return tuple(items) if p[1] else items
    if kind == "D":
        return {k: _unpack(x, make, resolve, created) for k, x in p[1]}
    obj = created[p[2]] = object.__new__(_import_qual(*p[1].split(":")))
    vars(obj).update((k, _unpack(x, make, resolve, created)) for k, x in p[3])
    return obj


def _metas(p):
    """The tensors in a packed value."""
    if p[0] == "T":
        yield p[1]
        for _, x in p[2] if len(p) > 2 else ():
            yield from _metas(x)
    elif p[0] == "C":
        for x in p[2]:
            yield from _metas(x)
    elif p[0] in ("D", "O"):
        for _, x in p[-1]:
            yield from _metas(x)


def build_export(model: nn.Module, before: dict, after: dict) -> dict:
    """The tensors and attributes loading produced, as an import plan."""
    objects = {path: (obj, is_module) for path, obj, is_module in _walk_objects(model)}
    # What loading left where it was, a client has there. Anything else that
    # was there before, it has where the plan cannot point.
    ex = _Exporter(
        {
            id(obj): path
            for path, (obj, _) in objects.items()
            if before["walk"].get(path, {}).get("obj") is obj
        },
        {id(o) for o in before["held"]}
        | {id(e["obj"]) for e in before["walk"].values()},
    )
    plan: dict[str, dict] = {}
    deep0, deep1 = before["deep"], after["deep"]
    unshippable = [
        f"{p}: changed during load, out of the cache's reach"
        for p in sorted(set(deep0) | set(deep1))
        if deep0.get(p) != deep1.get(p)
    ]
    before, after = before["walk"], after["walk"]
    unshippable += [
        f"{p or '<root>'}: submodule removed during load"
        for p in before
        if "::" not in p and p not in after
    ]
    unshippable += [
        f"{p}: submodule created during load"
        for p in after
        if "::" not in p and p not in before
    ]
    by_id = {id(e["obj"]): e for e in before.values()}
    for path, entry in after.items():
        if path not in before:
            # A new object: the attribute holding it decides below. One that
            # was reached another way before has no path a client could use.
            if entry["attrs"] != by_id.get(id(entry["obj"]), entry)["attrs"]:
                unshippable.append(
                    f"{path}: changed during load, and held elsewhere before it"
                )
            continue
        obj, is_module = objects[path]
        prev = before[path]
        if not is_module and prev["obj"] is not obj:
            continue  # another object now: the attribute holding it sends it whole
        if prev.get("type") != entry.get("type"):
            unshippable.append(f"{path or '<root>'}: replaced by a {entry['type']}")
            continue
        item: dict[str, Any] = {"params": {}, "buffers": {}, "attrs": {}, "delete": []}
        if is_module:
            for k, p in obj._parameters.items():
                if p is None:
                    # Loading set it to None, or registered it empty.
                    if k not in prev["params"] or prev["params"][k] is not None:
                        item["params"][k] = None
                    continue
                meta = ex.tensor(p)
                meta["grad"] = p.requires_grad
                was = prev["params"].get(k)  # None: registered empty, or new
                meta["replaced"] = was is None or was() is not p
                meta["pattrs"] = {}
                for a, v in vars(p).items():
                    if a == LOAD_NAMES_ATTR:
                        continue  # the loader's, for its messages: by shard order
                    # What cannot travel (a loader closure) is the client's own.
                    with contextlib.suppress(_Unshippable):
                        meta["pattrs"][a] = _pack(v, ex)
                item["params"][k] = meta
            for k, b in obj._buffers.items():
                if prev["buffers"].get(k) != entry["buffers"].get(k):
                    item["buffers"][k] = None if b is None else ex.tensor(b)
            item["delete"] += [
                ("param", k) for k in prev["params"] if k not in entry["params"]
            ]
            item["delete"] += [
                ("buffer", k) for k in prev["buffers"] if k not in entry["buffers"]
            ]
        attrs = _attrs(obj, is_module)
        for k, fp in entry["attrs"].items():
            ref = prev["refs"].get(k)
            if prev["attrs"].get(k) == fp and (ref is None or ref() is attrs[k]):
                continue
            try:
                item["attrs"][k] = _pack(attrs[k], ex)
            except _Unshippable as e:
                unshippable.append(f"{path or '<root>'}.{k}: {e}")
        item["delete"] += [
            ("attr", k) for k in prev["attrs"] if k not in entry["attrs"]
        ]
        if any(item.values()):
            plan[path] = item
    return {
        "plan": plan,
        "views": ex.views,
        "host": ex.host,
        "unshippable": unshippable + ex.unshippable(),
    }


def plan_storages(plan: dict) -> dict[str, set]:
    """The storages (their keys) that what is at each of ``plan``'s places
    lies in."""
    out = {}
    for path, item in plan.items():
        packed = list(item["attrs"].values())
        keys = set()
        for meta in (*item["params"].values(), *item["buffers"].values()):
            if meta is not None:
                keys.add(meta.get("storage"))
                packed += meta.get("pattrs", {}).values()
        keys.update(m.get("storage") for p in packed for m in _metas(p))
        out[path] = keys - {None}
    return out


def leave_out(export: dict, paths: set[str]) -> list[str]:
    """Drop the modules at ``paths`` from ``export``, with the storages
    nothing left in it uses. Returns the objects below them whose changes
    went with them."""
    plan = export["plan"]
    dropped = [p for p in plan if p.partition("::")[0] in paths]
    lost = [p for p in dropped if "::" in p]
    for p in dropped:
        del plan[p]
    used = set().union(*plan_storages(plan).values())
    for kind in ("views", "host"):
        export[kind] = {k: v for k, v in export[kind].items() if k in used}
    return lost


def process_snapshot(config=None) -> dict:
    """What loading can change outside the model (daemon only): ATOM/AITER
    module globals, their classes' attributes, the attributes of the objects
    the globals hold, the config's objects and the environment."""
    own = __name__.rpartition(".")[0]  # this package's state is the daemon's
    modules, state = set(), {}
    for path, obj in config_objects(config) if config is not None else ():
        for a, x in list(vars(obj).items()):
            state[("config", path, a)] = safe_fp(_fp, x)
    for name, mod in list(sys.modules.items()):
        if mod is None or name.startswith(own) or name.split(".")[0] not in _STATE:
            continue
        modules.add(name)
        for k, v in list(vars(mod).items()):
            if k.startswith("__") or isinstance(v, types.ModuleType):
                continue
            if isinstance(v, type):
                if v.__module__ == name:  # by the name the module holds it under
                    for a, x in list(vars(v).items()):
                        if not a.startswith("__"):
                            state[("class", name, k, a)] = safe_fp(_fp, x)
                continue
            state[("global", name, k)] = safe_fp(_fp, v)
            if _recursable(v):
                for a, x in list(vars(v).items()):
                    state[("object", name, k, a)] = safe_fp(_fp, x)
    return {"modules": modules, "state": state, "env": os.environ.copy()}


def process_export(states: list[dict]) -> dict:
    """What loading changed outside the model, as changes a client applies:
    module globals and class attributes by value. ``states``:
    process_snapshot before and after each load. A module a load imported is
    left out: importing it again builds it again. An environment variable the
    load changed (a kernel library's lazy import may set one) makes the load
    unshippable: a client may write its environment only at its entrypoint
    (``atom.process_env``), not in the middle of loading, so it loads
    from disk instead."""
    changed, env = set(), set()
    for before, after in zip(states[::2], states[1::2]):
        s0, s1 = before["state"], after["state"]
        changed.update(
            k
            for k in set(s0) | set(s1)
            if (k[0] == "config" or k[1] in before["modules"])
            and s0.get(k) != s1.get(k)
        )
        e0, e1 = before["env"], after["env"]
        env.update(k for k in set(e0) | set(e1) if e0.get(k) != e1.get(k))
    ex = _Exporter()
    changes = []
    unshippable = [
        f"environment variable {name}: changed during load, a server cannot replay it"
        for name in sorted(env)
    ]
    for key in sorted(changed, key=str):
        kind, module, *rest = key
        where = f"{module}:{'.'.join(rest)}"
        if kind in ("object", "config"):
            unshippable.append(
                f"{where}: changed during load, out of the cache's reach"
            )
            continue
        owner = sys.modules[module]
        if kind == "class":
            owner = getattr(owner, rest[0])
        if rest[-1] not in vars(owner):
            changes.append((kind, module, rest, None))  # deleted
            continue
        try:
            changes.append((kind, module, rest, _pack(vars(owner)[rest[-1]], ex)))
        except Exception as e:  # noqa: BLE001 - what cannot be sent refuses the cache
            unshippable.append(
                f"{where}: {e if isinstance(e, _Unshippable) else repr(e)}"
            )
    return {
        "changes": changes,
        "views": ex.views,
        "host": ex.host,
        "unshippable": unshippable + ex.unshippable(),
    }


def share_storages(views: dict) -> dict:
    """IPC handles of the exported storages (``views``). Share last: torch
    never frees a shared storage in this process, even with no consumer."""
    return {key: v.untyped_storage()._share_cuda_() for key, v in views.items()}


def _install_param(obj, k: str, t: torch.Tensor, meta: dict, unpack, filled: dict):
    """Put ``t`` into parameter ``k``, swapping it into the Parameter object
    the model was built with (other references see it). ``filled``: objects
    swapped already; one tied to a parameter loading gave other data (it
    untied them) gets a Parameter of its own."""
    built = obj._parameters.get(k)
    where = (t.untyped_storage().data_ptr(), t.storage_offset(), t.shape, t.stride())
    tied = built is not None and id(built) in filled
    if tied and filled[id(built)] == where:
        return  # still tied: it holds this data already
    pattrs = {a: unpack(x) for a, x in meta["pattrs"].items()}
    # A Parameter loading replaced has only the attributes it was given.
    keep = {} if built is None or meta["replaced"] else vars(built)
    attrs = {**keep, **pattrs}
    new = nn.Parameter(t, requires_grad=meta["grad"])
    if not tied and swap_param(built, new, attrs):
        filled[id(built)] = where
        return
    new.__dict__.update(attrs)
    vars(obj).pop(k, None)
    obj._buffers.pop(k, None)
    obj._parameters[k] = new


def _maker(export: dict, device: torch.device):
    """(the function that rebuilds an exported tensor, bytes mapped)."""
    storages = {}
    for key, share in export["storages"].items():
        args = list(share)
        args[0] = device.index  # the daemon's index for this GPU may differ
        storages[key] = torch.UntypedStorage._new_shared_cuda(*args)
    mapped = sum(s.nbytes() for s in storages.values())
    for key, (data, pinned) in export["host"].items():
        storages[key] = (data.pin_memory() if pinned else data).untyped_storage()

    def make(meta: dict) -> torch.Tensor:
        if meta.get("empty"):
            return torch.empty_strided(
                meta["shape"],
                meta["stride"],
                dtype=meta["dtype"],
                device=device if meta["empty"] == "cuda" else "cpu",
            )
        st = storages[meta["storage"]]
        t = torch.empty(0, dtype=meta["dtype"], device=st.device)
        t.set_(st, meta["offset"], meta["shape"], meta["stride"])
        return t

    return make, mapped


def apply_process(export: dict, device: torch.device) -> int:
    """Make the changes ``process_export`` found. Returns bytes mapped."""
    make, mapped = _maker(export, device)
    for kind, module, rest, packed in export["changes"]:
        owner = importlib.import_module(module)
        if kind == "class":
            owner = getattr(owner, rest[0])
        if packed is None:
            with contextlib.suppress(AttributeError):
                delattr(owner, rest[-1])
            continue
        new, old = _unpack(packed, make), vars(owner).get(rest[-1])
        if type(old) is type(new) and isinstance(new, (dict, list, set)):
            # In place: other modules may hold the container itself.
            old.clear()
            (old.extend if isinstance(new, list) else old.update)(new)
        else:
            setattr(owner, rest[-1], new)
    return mapped


def apply_export(model: nn.Module, export: dict, device: torch.device) -> int:
    """Point ``model`` (built on meta) at the daemon's tensors. Returns bytes mapped."""
    make, mapped = _maker(export, device)
    install(model, export["plan"], make)
    return mapped


def _rewrite(meta: dict, t, make, where: str) -> int:
    """Write tensor ``t`` where the daemon holds the tensor ``meta`` names.
    Returns the bytes written."""
    is_tensor = isinstance(t, torch.Tensor)
    got = (tuple(t.shape), t.dtype) if is_tensor else type(t).__name__
    if got != (tuple(meta["shape"]), meta["dtype"]):
        raise ValueError(
            f"{where}: {got}, held as {tuple(meta['shape'])} {meta['dtype']}"
        )
    if meta.get("empty"):
        return 0
    if t.is_meta:
        raise ValueError(f"{where}: nothing was loaded there")
    _check_ipc_layout(t)
    held = make(meta)
    if isinstance(meta["storage"], str):
        # Servers have a host tensor by value: it cannot change under them.
        if not torch.equal(held, t.detach().to(held.device)):
            raise ValueError(f"{where}: a host tensor holds other values")
        return 0
    if held.data_ptr() != t.data_ptr():  # else loaded where it is held
        held.copy_(t.detach())
    return held.numel() * held.element_size()


def _objects(packed, made: set, used: set) -> None:
    """The objects loading created that a packed value carries (``made``,
    "O") and refers to again (``used``, "M"), by number."""
    kind = packed[0]
    if kind == "M":
        used.add(packed[1])
        return
    if kind == "O":
        made.add(packed[2])
    if kind == "C":
        inner = packed[2]
    elif kind in ("D", "O"):
        inner = [x for _, x in packed[-1]]
    elif kind == "T" and len(packed) > 2:
        inner = [x for _, x in packed[2]]
    else:
        return
    for x in inner:
        _objects(x, made, used)


def split_objects(plan: dict) -> list[str]:
    """The places of ``plan``, a part of an export's, that cannot be
    installed by themselves: they hold an object loading created that another
    part carries."""
    made, used = set(), {}
    for path, item in plan.items():
        metas = [m for m in item["params"].values() if m is not None]
        packs = [p for m in metas for p in m["pattrs"].values()]
        for packed in (*packs, *item["attrs"].values()):
            mine, refs = set(), set()
            _objects(packed, mine, refs)
            made |= mine
            used.setdefault(path, set()).update(refs)
    return sorted(p for p, refs in used.items() if refs - made)


def _rewrite_packed(packed, value, make, where: str) -> int:
    """`_rewrite` for a packed value (`_pack`) and what another load of the
    same model left in its place; raises where they are not alike."""
    kind = packed[0]
    if kind == "T":
        written = _rewrite(packed[1], value, make, where)
        for k, x in packed[2] if len(packed) > 2 else ():
            written += _rewrite_packed(x, vars(value).get(k), make, f"{where}.{k}")
        return written
    if kind == "V":
        # By fingerprint: arrays compare elementwise with `!=`.
        if type(value) is not type(packed[1]) or _fp(value) != _fp(packed[1]):
            raise ValueError(
                f"{where}: {str(value)[:60]}, held as {str(packed[1])[:60]}"
            )
    elif kind == "C":
        if not isinstance(value, (list, tuple)) or len(value) != len(packed[2]):
            raise ValueError(f"{where}: not the {len(packed[2])} items held")
        return sum(
            _rewrite_packed(p, v, make, f"{where}[{i}]")
            for i, (p, v) in enumerate(zip(packed[2], value))
        )
    elif kind in ("D", "O"):
        items = value if kind == "D" else vars(value)
        if not isinstance(items, dict) or set(items) != {k for k, _ in packed[-1]}:
            raise ValueError(f"{where}: other entries than the ones held")
        return sum(
            _rewrite_packed(p, items[k], make, f"{where}.{k}") for k, p in packed[-1]
        )
    return 0  # a name, a path or an object sent before: nothing of its own


def refill(model: nn.Module, plan: dict, make) -> int:
    """Write what ``model`` holds at ``plan``'s places into the tensors
    ``make`` gives for them: a daemon's, which serves another checkpoint of
    the model under that plan. Returns the bytes written. Raises ValueError
    where loading left anything but other values in device tensors."""
    written = 0
    for path, item in plan.items():
        obj = _resolve(model, path)
        where = path or "<root>"
        held = (
            {"param": obj._parameters, "buffer": obj._buffers}
            if isinstance(obj, nn.Module)
            else {}
        )
        for kind, k in item["delete"]:
            if k in held.get(kind, vars(obj)):
                raise ValueError(f"{where}.{k}: there, and not when it was held")
        for k, meta in item["params"].items():
            p = obj._parameters.get(k)
            if meta is None or p is None:
                if meta is not p:
                    raise ValueError(f"{where}.{k}: a parameter on one side only")
                continue
            written += _rewrite(meta, p, make, f"{where}.{k}")
            for a, packed in meta["pattrs"].items():
                written += _rewrite_packed(
                    packed, vars(p).get(a), make, f"{where}.{k}.{a}"
                )
        for k, meta in item["buffers"].items():
            b = obj._buffers.get(k)
            if meta is None or b is None:
                if meta is not b:
                    raise ValueError(f"{where}.{k}: a buffer on one side only")
                continue
            written += _rewrite(meta, b, make, f"{where}.{k}")
        for k, packed in item["attrs"].items():
            written += _rewrite_packed(packed, vars(obj).get(k), make, f"{where}.{k}")
    return written


def install(model: nn.Module, plan: dict, make) -> None:
    """Point ``model`` at the tensors ``make`` gives for ``plan``'s places."""
    created = {}

    def unpack(packed):
        return _unpack(packed, make, lambda path: _resolve(model, path), created)

    filled = {}  # id(Parameter the model was built with) -> where its data is
    for path, item in plan.items():
        obj = _resolve(model, path)
        is_module = isinstance(obj, nn.Module)
        d = vars(obj)
        for kind, k in item["delete"]:
            if kind == "param":
                obj._parameters.pop(k, None)
            elif kind == "buffer":
                obj._buffers.pop(k, None)
            else:
                d.pop(k, None)
        for k, meta in item["params"].items():
            if meta is None:
                obj._parameters[k] = None
                continue
            _install_param(obj, k, make(meta), meta, unpack, filled)
        for k, meta in item["buffers"].items():
            obj._buffers[k] = None if meta is None else make(meta)
        for k, packed in item["attrs"].items():
            if is_module and (
                k in obj._parameters or k in obj._buffers or k in obj._modules
            ):
                raise RuntimeError(
                    f"{path}.{k}: attribute shadows a parameter, buffer or submodule"
                )
            d[k] = unpack(packed)


def _leftover_meta(model: nn.Module) -> list[str]:
    left = []

    def check(name, v, depth=0):
        if isinstance(v, torch.Tensor):
            if v.is_meta:
                left.append(name)
        elif depth < 4 and isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                check(f"{name}[{i}]", x, depth + 1)
        elif depth < 4 and isinstance(v, dict):
            for k, x in v.items():
                check(f"{name}[{k!r}]", x, depth + 1)

    for path, _, _, k, v in _entries(model):
        check(f"{path}.{k}", v)
    return left


def has_post_load(mod: nn.Module) -> bool:
    """Whether a module has a ``post_load`` hook (`run_post_load_hooks`): what
    it makes of its weights there is the serving process's own."""
    return callable(getattr(type(mod), "post_load", None))


def post_load_refusal(model: nn.Module) -> str | None:
    """Why a write in place would leave what ``model``'s ``post_load`` hooks
    made (None: it would not): captured graphs read it where it was, so a
    hook's class must say ``post_load_in_place = True``. Nothing checks that."""
    left = sorted(
        {
            type(mod).__name__
            for mod in model.modules()
            if has_post_load(mod)
            and not getattr(type(mod), "post_load_in_place", False)
        }
    )
    if not left:
        return None
    return (
        "a module keeps what its post_load hook made of the weights: a load "
        f"leaves it (no post_load_in_place on {', '.join(left)})"
    )


def run_post_load_hooks(model: nn.Module) -> int:
    """Each module's ``post_load()``, once its weights are final, in the serving
    process only: after a checkpoint load (``ModelRunner._build_and_load_model``),
    after a weight-cache hit (the client), which never re-runs
    ``process_weights_after_loading``, and after a daemon's write in place
    (``ModelRunner.weights_changed``). Never inside the daemon's load: its
    process changes would be exported to every client."""
    n = 0
    # children first: a parent's hook sees what its children's hooks decided
    for mod in reversed(list(model.modules())):
        if has_post_load(mod):
            mod.post_load()
            n += 1
    return n


def _run_prepare_finalize(model: nn.Module) -> int:
    from atom.model_ops.moe import FusedMoEMethodBase

    n = 0
    for mod in model.modules():
        qm = getattr(mod, "quant_method", None)
        if isinstance(qm, FusedMoEMethodBase):
            qm.init_prepare_finalize(mod)
            n += 1
    return n
