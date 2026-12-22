# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tensors a mono runner derives from the model's weights once, at bind time, and how to rebuild them in place.

A rollout weight sync (``atom.rollout.weight_updater``) rewrites the model's parameters IN PLACE. A tensor a runner
derived from them (a relayout, a dtype copy, a gathered table) keeps the old values -- the kernel would read new
parameters next to old copies and answer wrongly, with no shape or address change to notice. So every such tensor is
made by ``Derived.derive``, which records the function and the source parameters, and ``Derived.rebuild`` reruns the
same function into the same storage (addresses unchanged, bytes those a cold bind of the new weights gives).

``StorageIndex`` classifies a pointer: inside a parameter / buffer storage (read in place), inside a derived product,
inside a registered constant -- a runner asserts at bind that every weight pointer it hands its kernel is one of them,
so a copy made outside ``derive`` is refused there instead of going stale after a sync.

``register_refresher`` / ``refresh_derived_weights``: the process-level hook ``rollout.install_rollout_hooks`` runs after a
complete sync (each live runner's refresh, weakly held)."""

import bisect
import logging
import time
import weakref

import torch

logger = logging.getLogger("atom")


def _outs(out) -> tuple:
    return tuple(out) if isinstance(out, (tuple, list)) else (out,)


def _span(t: torch.Tensor) -> tuple[int, int]:
    st = t.untyped_storage()
    return st.data_ptr(), st.data_ptr() + st.nbytes()


class Derived:
    """The derived tensors of one binding: ``derive`` (a product and its rebuild), ``const`` (a constant the kernel
    reads as a weight -- zero rows, a dummy buffer)."""

    def __init__(self) -> None:
        self.items: list[dict] = []  # name, fn, sources, out (tuple)
        self.consts: list[tuple[str, torch.Tensor]] = []

    @torch.no_grad()
    def derive(self, name: str, fn, *sources, out):
        """``fn(*sources, out=out)`` -- it writes every byte of ``out`` (a tensor or a tuple of them) from the sources
        only -- recorded for ``rebuild``; returns ``out``. Sources: the module's parameters / buffers themselves (not a
        copy: a rebuild reads what the sync wrote)."""
        fn(*sources, out=out)
        self.items.append({"name": name, "fn": fn, "sources": list(sources), "out": _outs(out)})
        return out

    def const(self, name: str, t: torch.Tensor) -> torch.Tensor:
        self.consts.append((name, t))
        return t

    @torch.inference_mode()
    def rebuild(self) -> int:
        """Every product again, in registration order, into its own storage; returns the bytes written. In inference
        mode: a product made inside it (a runner built in a forward, which runs in inference mode) is an inference
        tensor, which only inference mode may write in place; the rollout hook runs outside any forward."""
        n = 0
        for it in self.items:
            it["fn"](*it["sources"], out=it["out"] if len(it["out"]) > 1 else it["out"][0])
            n += sum(o.untyped_storage().nbytes() for o in it["out"])
        return n

    def product_bytes(self) -> int:
        seen = {}
        for it in self.items:
            for o in it["out"]:
                seen[o.untyped_storage().data_ptr()] = o.untyped_storage().nbytes()
        return sum(seen.values())


class StorageIndex:
    """Address ranges: the parameters and buffers of ``modules`` (by name), a ``Derived``'s products and constants."""

    def __init__(self, modules, derived: Derived | None = None) -> None:
        spans = {}
        self.by_name = {}
        for mod in modules:
            if mod is None or not isinstance(mod, torch.nn.Module):
                continue
            for name, t in [*mod.named_parameters(remove_duplicate=False), *mod.named_buffers(remove_duplicate=False)]:
                if t is None or t.device.type == "meta" or t.untyped_storage().nbytes() == 0:
                    continue
                self.by_name.setdefault(name, t)
                s, e = _span(t)
                spans.setdefault(s, (e, "param", name))
        if derived is not None:
            for i, it in enumerate(derived.items):
                for o in it["out"]:
                    s, e = _span(o)
                    spans.setdefault(s, (e, "derived", i))
            for name, t in derived.consts:
                s, e = _span(t)
                spans.setdefault(s, (e, "const", name))
        self._starts = sorted(spans)
        self._spans = [(s, *spans[s]) for s in self._starts]

    def classify(self, ptr: int):
        """``(kind, who, byte offset)`` of the range holding ``ptr`` (kind: param / derived / const), or None."""
        i = bisect.bisect_right(self._starts, int(ptr)) - 1
        if i < 0:
            return None
        s, e, kind, who = self._spans[i]
        return (kind, who, int(ptr) - s) if int(ptr) < e else None


_REFRESHERS: list = []


def register_refresher(method) -> None:
    """``method()`` (a bound method, held weakly: a runner that is gone is skipped) runs on every
    ``refresh_derived_weights``."""
    _REFRESHERS.append(weakref.WeakMethod(method))


def refresh_derived_weights() -> int:
    """After a complete weight sync on this process: every live runner rebuilds what it derived from the weights.
    Returns the number of runners refreshed."""
    live = [m() for m in _REFRESHERS]
    _REFRESHERS[:] = [weakref.WeakMethod(m) for m in live if m is not None]
    n = 0
    for m in live:
        if m is None:
            continue
        t0 = time.perf_counter()
        m()
        n += 1
        logger.info("derived weights refreshed: %s (%.3f s)", getattr(m, "__qualname__", m), time.perf_counter() - t0)
    return n
