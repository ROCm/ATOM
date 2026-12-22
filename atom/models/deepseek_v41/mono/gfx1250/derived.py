# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Tensors a mono runner derives from the model's weights once, at bind time.

Every such tensor (a relayout, a dtype copy, a gathered table) is made by ``Derived.derive``, which records the function
and the source parameters, so a pointer a runner hands its kernel can be traced to a parameter or a registered product.

``StorageIndex`` classifies a pointer: inside a parameter / buffer storage (read in place), inside a derived product,
inside a registered constant -- a runner asserts at bind that every weight pointer it hands its kernel is one of them,
so a copy made outside ``derive`` is refused there.
"""

import bisect
import logging

import torch

logger = logging.getLogger("atom")


def _outs(out) -> tuple:
    return tuple(out) if isinstance(out, (tuple, list)) else (out,)


def _span(t: torch.Tensor) -> tuple[int, int]:
    st = t.untyped_storage()
    return st.data_ptr(), st.data_ptr() + st.nbytes()


class Derived:
    """The derived tensors of one binding: ``derive`` (a product), ``const`` (a constant the kernel
    reads as a weight -- zero rows, a dummy buffer)."""

    def __init__(self) -> None:
        self.items: list[dict] = []  # name, fn, sources, out (tuple)
        self.consts: list[tuple[str, torch.Tensor]] = []

    @torch.no_grad()
    def derive(self, name: str, fn, *sources, out):
        """``fn(*sources, out=out)`` -- it writes every byte of ``out`` (a tensor or a tuple of them) from the sources
        only -- recorded; returns ``out``. Sources: the module's parameters / buffers themselves (not a copy).
        """
        fn(*sources, out=out)
        self.items.append(
            {"name": name, "fn": fn, "sources": list(sources), "out": _outs(out)}
        )
        return out

    def const(self, name: str, t: torch.Tensor) -> torch.Tensor:
        self.consts.append((name, t))
        return t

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
            for name, t in [
                *mod.named_parameters(remove_duplicate=False),
                *mod.named_buffers(remove_duplicate=False),
            ]:
                if (
                    t is None
                    or t.device.type == "meta"
                    or t.untyped_storage().nbytes() == 0
                ):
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
