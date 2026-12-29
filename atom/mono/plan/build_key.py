# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A kernel build's parameters, all of them in FlyDSL's JIT cache key.

FlyDSL keys a compiled kernel by the scalar values (int, float, bool, str, enum,
tuple) its launcher's closures capture; an object in a closure is not keyed, and
a parameter used only by build-time Python (a placement table, a layout) is in no
closure at all. Two builds differing only there would share one binary -- every
TP rank ran rank 3's kernel once that way. So a build's parameters are one frozen
dataclass of scalars (or of such dataclasses), ``key_tuple`` turns it into one
(name, value) tuple, and the launcher references that tuple: every field is
keyed, whatever the body uses.

The tuple also carries the model's kernel sources (``source_digest``): FlyDSL
keys a helper's source only when its walk reaches it, and it does not reach a
helper called inside a traced function's dynamic loop or branch (the rewriter
moves those bodies into nested functions it does not scan) nor one outside the
kernel's directory -- an edit there kept the old binary.
"""

import enum
import functools
import hashlib
import re
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import get_args, get_type_hints

from atom.mono import polling

_SCALARS = (int, float, bool, str, enum.Enum)
_ATOM = Path(__file__).resolve().parents[2]


@functools.cache
def source_digest(*paths: str) -> str:
    """sha256 of every ``.py`` file under ``paths`` (files or directories,
    relative to the ``atom`` package), each file's path and contents: one model's
    kernel sources, so an edit to another model's rebuilds none of these."""
    h = hashlib.sha256()
    for rel in paths:
        root = _ATOM / rel
        files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        if not files:
            raise FileNotFoundError(f"no kernel sources at {root}")
        for f in files:
            h.update(str(f.relative_to(_ATOM)).encode())
            h.update(f.read_bytes())
            if f.name == "polling.py":
                h.update(polling.CACHE_TAG)  # its value is from the environment
    return h.hexdigest()[:16]


def key_tuple(key, sources: str) -> tuple:
    """``key``'s (field name, value) pairs, every value a scalar, then
    ("sources", ``sources``): the model's ``source_digest``. A field that is
    a tuple of floats (conditional acceptance rates) is indexed by
    position. A dataclass of scalars (a layer's shape) is spread as
    ``field.name`` pairs; only fields declared optional may be omitted."""
    return (*_scalar_fields(key, ""), ("sources", sources))


def _scalar_fields(key, prefix: str) -> list:
    out = []
    for f in fields(key):
        value = getattr(key, f.name)
        name = prefix + f.name
        if value is None:
            annotation = f.type
            if isinstance(annotation, str):
                annotation = get_type_hints(type(key))[f.name]
            if type(None) in get_args(annotation):
                continue
        if is_dataclass(value):
            out.extend(_scalar_fields(value, name + "."))
            continue
        if isinstance(value, tuple) and all(isinstance(x, float) for x in value):
            out.append((name + ".length", len(value)))
            out.extend((f"{name}.{i}", x) for i, x in enumerate(value))
            continue
        if not isinstance(value, _SCALARS):
            raise TypeError(
                f"{type(key).__name__}.{f.name} = {value!r}: a build parameter must be"
                " a scalar to reach the JIT cache key"
            )
        out.append((name, value))
    return out


def kernel_symbol(stem, **params):
    """An Itanium-mangled ATOM symbol, without importing the GPU compiler.

    Match AITER kernel-signature rendering: keep parameter order, encode
    booleans as 0/1, and replace minus signs for the amdhsa assembler. Every
    other non-word character (the decimal point of a float such as 1e-4,
    rendered ``0.0001``) becomes ``_`` too, so the name is one word that
    ``launcher`` reads back.
    """
    signature = re.sub(
        r"\W",
        "_",
        "_".join(
            f"{key}{int(value) if isinstance(value, bool) else value}"
            for key, value in params.items()
        ),
    )
    name = f"{stem}_{signature}"
    return f"_ZN4atom{len(name)}{name}E"


def parallel_tag(tp: int, ep: int = 1, moe_tp: int = 1) -> dict:
    """The parallel strategy a kernel's code is built for, one ``kernel_symbol``
    parameter: the attention's TP or DP, then the MoE's TP or EP -- ``tp8``
    (TP attention, the MoE TP over the same ranks), ``dep8`` (DP attention,
    EP), ``tep8`` (TP attention, EP over the same ranks), ``dtp8`` (DP
    attention, the MoE TP over the DP ranks); none on one rank. DP attention
    is TP 1 attention (``deployment.common_refusals``): no attention TP spans
    fewer ranks than the MoE's. A kernel without a MoE gives its TP alone; one
    whose code depends on a rank count alone (the step begin, the LM head, the
    DSA indexer's local step) keeps that count's own parameter."""
    if ep > 1:
        assert tp in (1, ep), f"attention TP {tp} under EP {ep}"
        return {"dep": ep} if tp == 1 else {"tep": ep}
    if moe_tp > 1:
        assert tp == 1, f"attention TP {tp} under DP attention"
        return {"dtp": moe_tp}
    return {"tp": tp} if tp > 1 else {}


def symbol_params(key) -> dict:
    """The fields that name the kernel symbol (``metadata={"sym": short name}``),
    short name -> value, in field order."""
    return {
        f.metadata["sym"]: getattr(key, f.name)
        for f in fields(key)
        if "sym" in f.metadata
    }
