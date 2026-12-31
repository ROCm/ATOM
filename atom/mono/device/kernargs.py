# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kernel arguments read where a stage starts, by the stage's own table.

LLVM lowers a kernel's arguments as loads at its entry, merged into wide
runs: an argument then lives from there to its last use, whichever stage
that is in, and a persistent kernel's arguments (more dwords than it has
SGPRs) are held or spilled across every stage before. A
stage that reads its arguments itself, at its start, holds them only
through itself: each read is a load of its own, issued where the stage
traces it (volatile: LLVM neither merges, moves nor rematerializes it), and
nothing is held for it before it.

A context's ``arg_fields`` is where its arguments lie in the segment
(``arg_fields``); ``stage_args(c, table)`` is a stage's start: the names in
``table`` read afresh into its context's ``args``. A context without them (a
kernel whose arguments stay its parameters) keeps its arguments as they are.
A context's ``arg_views`` name values a stage reads as arguments that are
made of one (a region at an offset the build fixes off a buffer argument):
each made where the stage reads it, of its source read there.
"""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import Float32, T

from atom.mono.device.pointers import scalar_load


def kernarg_segment():
    """The kernarg segment's address: the segment register the kernel's own
    arguments are lowered off (``s[0:1]``), no copy of it held."""
    seg = llvm.call_intrinsic(
        ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.kernarg.segment.ptr", [], [], []
    )
    return fx.Int64(llvm.ptrtoint(T.i64, seg))


def kernarg_load(segment, offset: int, wide: bool):
    """The kernel argument at byte ``offset`` of the kernarg segment
    (``segment``: ``kernarg_segment``'s, or the address of a pointer table the
    host fills before the launch, read the same way), an Int64 if ``wide``
    else an Int32, loaded where it is traced (`pointers.scalar_load`): LLVM
    neither sinks it to the value's first use (its latency then on that use)
    nor hoists it to the kernel's entry (held from there)."""
    return scalar_load(segment + fx.Int64(offset), fx.Int64 if wide else fx.Int32)


def _typed(word, param):
    """A 4-byte argument's word as its parameter's type: a ``Float32``'s
    bits as one, an ``Int32`` as it is."""
    return word.bitcast(Float32) if isinstance(param, Float32) else word


def arg_fields(fields, params, args) -> dict:
    """A context's ``args`` -> their (offset, wide) in the kernel's segment
    (``fields``: ``abi.kernarg_fields``'s): those that are a kernel parameter
    (``params``, by name) as the context was given it. A value made from one
    (a view, a sum) is not one: it keeps the value it was given."""
    names = {id(value): name for name, value in params.items() if name in fields}
    return {n: fields[names[id(a)]] for n, a in args.items() if id(a) in names}


def stage_args(c, table) -> None:
    """A stage's start: ``table``'s arguments read here into ``c["args"]``
    (``c["arg_fields"]``), the others kept, off one segment copy. One the
    build fixes (a Python int in ``c["args"]``) has nothing to read: a table
    names a stage's arguments whichever a build fixes; nor has one made from
    a parameter (no field, ``arg_fields``), which keeps its value. A view of some rows
    (``c["own_rows"]``: an argument -> its bytes a row, from row
    ``c["own_lo"]`` on) moves those it reads as it moved its own. A view
    the table names (``c["arg_views"]``: a name -> (its source argument, the
    function making it of the source's value)) is made here of its source,
    read here once a table whatever its views."""
    fields = c.get("arg_fields")
    if fields is None:
        return
    views = c.get("arg_views", {})
    names = [n for n in table if n not in views]
    sources = dict.fromkeys(views[n][0] for n in table if n in views)
    names += [s for s in sources if s not in names]
    segment = kernarg_segment()
    loaded = {
        n: _typed(kernarg_load(segment, *fields[n]), c["args"][n])
        for n in names
        if not isinstance(c["args"][n], int) and n in fields
    }
    rows = c.get("own_rows", {})
    args = dict(c["args"])
    for n, value in loaded.items():
        args[n] = value + c["own_lo"] * rows[n] if n in rows else value
    for n in table:
        if n in views:
            source, view = views[n]
            args[n] = view(args[source])
    c["args"] = args


def read_stage_args(kernel, table) -> dict:
    """``table``'s arguments read here (`stage_args`) on a copy of
    the kernel's context: -> every argument by name."""
    view = dict(kernel)
    stage_args(view, table)
    return view["args"]
