# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``device.lane_max``'s whole-wave reductions run with the whole wave active:
checked on a built kernel's code (``runtime.isa``), not trusted to the source.

A 64-lane ``lane_max`` reads every lane, so a caller reaches it through
wave-uniform (scalar) branches only. ``partial_exec_folds`` follows the exec
mask through the code's control flow and lists every ``lane_max`` reduction it
may reach with part of the wave. ``check_full_wave`` holds a build to it and
to having found its reductions at all: at least as many in the code as its
trace called (``plan.trace``), each reached by the flow. Other whole-wave
scans and maxima (``ops.wave_prefix_dpp``, xor butterflies across 32 lanes)
are outside the rule.
"""

import hashlib
import os
import re
from collections.abc import Sequence

from atom.mono.runtime.compile import compile_recorded, kernel_resources
from atom.mono.runtime.isa import (
    LONG_BRANCH,
    Insn,
    disassemble,
    launcher_code_objects,
)

_PAIR = re.compile(r"^s\[(\d+):(\d+)\]$")
# the next instruction starts a block; the jumps also have no fall-through
_ENDS_BLOCK = re.compile(r"^s_(cbranch_\w+|branch|setpc_b64|endpgm\w*)$")
_JUMPS = ("s_branch", LONG_BRANCH)
_NARROW_SAVE = ("s_and_saveexec_b64", "s_andn2_saveexec_b64", "s_xor_saveexec_b64")
# the forms of ``device.lane_max``'s whole-wave reductions: the rotation by one
# lane its Int32 / amax / Float32 forms end their row steps with (no other
# code rotates by one), and its Uint32 asm, six steps a ``s_nop 1`` apart
_ROTATE_1 = "row_ror:1"
_UMAX_STEPS = ("row_shr:1", "row_shr:2", "row_shr:4", "row_shr:8")
_UMAX_STEPS += ("row_bcast:15", "row_bcast:31")


def _umax_asm_ends_at(insns: Sequence[Insn], i: int) -> bool:
    """Whether instruction i ends ``lane_max``'s Uint32 asm: its six
    ``v_max_u32_dpp v, v, v`` in order, each after a ``s_nop 1``."""
    first = i + 1 - 2 * len(_UMAX_STEPS)
    if first < 0:
        return False
    reg = None
    for k, ctrl in enumerate(_UMAX_STEPS):
        nop, step = insns[first + 2 * k], insns[first + 2 * k + 1]
        words = step.args.replace(",", " ").split()
        if (nop.op, nop.args) != ("s_nop", "1") or step.op != "v_max_u32_dpp":
            return False
        if ctrl not in words[3:] or len(set(words[:3])) != 1:
            return False
        if reg not in (None, words[0]):
            return False
        reg = words[0]
    return True


def _folds(insns: Sequence[Insn]) -> list[tuple[int, str]]:
    """Indices of ``lane_max``'s whole-wave reductions, by the forms they take
    (``device.lane_max``), each with what it is."""
    found = []
    for i, insn in enumerate(insns):
        if insn.op.endswith("_dpp") and _ROTATE_1 in insn.args.split():
            found.append((i, f"lane_max ({insn.op} {_ROTATE_1})"))
        elif _umax_asm_ends_at(insns, i):
            found.append((i, "lane_max u32 (row_shr / row_bcast asm)"))
    return found


def _sregs(operand: str) -> list[str]:
    """The 32-bit SGPRs of an operand (``s7`` / ``s[6:7]``, ``vcc`` as one);
    [] otherwise."""
    if operand == "vcc":
        return ["vcc"]
    m = _PAIR.match(operand)
    if m:
        return [f"s{i}" for i in range(int(m.group(1)), int(m.group(2)) + 1)]
    return [operand] if re.fullmatch(r"s\d+", operand) else []


def _kind(saved, operand: str):
    """The saved mask kind an operand holds (True partial, False whole), or
    True when it holds none known."""
    regs = _sregs(operand)
    kinds = {saved.get(r) for r in regs}
    return kinds.pop() if regs and len(kinds) == 1 and None not in kinds else True


def _put(saved, operand: str, kind):
    """``saved`` with the operand's SGPRs holding ``kind`` (None: forgotten)."""
    out = dict(saved)
    for r in _sregs(operand):
        out.pop(f"sub:{r}", None)
        out.pop(f"al:{r}", None)
        out.pop(f"cmp:{r}", None)
        if kind is None:
            out.pop(r, None)
        else:
            out[r] = kind
    return out


_WRITES_EXEC = ("_saveexec_", "v_cmpx")


def _is_snapshot(saved, operand: str) -> bool:
    regs = _sregs(operand)
    return len(regs) == 2 and all(f"snap:{r}" in saved for r in regs)


def _step(state, op, args, wave_aligned_compare=False):
    """``_step_rules`` with exec snapshots: an SGPR pair copied from exec
    (``s_mov_b64 sD, exec``) is exec in the scalar instructions that read it
    until exec or the pair is written (``snap:``), so a mask split off a copy
    (``s_and_b64 sC, sD, cond``; ``s_xor_b64 sE, sC, sD``) is tracked as if
    split off exec itself."""
    partial, saved = state
    parts = [p.strip() for p in args.split(",")]
    dst = parts[0] if parts else ""
    if op.startswith("s_") and len(parts) == 3 and dst != "exec":
        parts = [dst] + ["exec" if _is_snapshot(saved, p) else p for p in parts[1:]]
    partial, out = _step_rules(state, op, ", ".join(parts), wave_aligned_compare)
    if dst == "exec" or any(w in op for w in _WRITES_EXEC):
        return partial, {k: v for k, v in out.items() if not k.startswith("snap:")}
    written = {
        f"snap:{r}" for p in parts[: 2 if op.startswith("v_") else 1] for r in _sregs(p)
    }
    out = {k: v for k, v in out.items() if k not in written}
    if op == "s_mov_b64" and parts[1:] == ["exec"]:
        out |= {f"snap:{r}": True for r in _sregs(dst)}
    return partial, out


def _step_rules(state, op, args, wave_aligned_compare=False):
    """The exec state after one instruction: (partial, {sgpr or spill lane:
    the kind of saved mask it holds}). ``wave_aligned_compare``: a compare of
    v0 with a multiple of 64 (``_wave_aligned_compares``): while v0 is the
    thread id, its SGPRs (``cmp:``) take whole waves in or out, and a saveexec
    on them keeps a wave's mask."""
    partial, saved = state
    parts = [p.strip() for p in args.split(",")]
    dst = parts[0] if parts else ""
    if op.startswith("v_"):
        if wave_aligned_compare and saved.get("tid") is False:
            out = _put(saved, dst, None)
            return partial, out | {f"cmp:{r}": True for r in _sregs(dst)}
        # a vector op writes an SGPR as its destination or carry-out: the
        # condition held there is gone
        written = {f"cmp:{r}" for p in parts[:2] for r in _sregs(p)}
        saved = {k: v for k, v in saved.items() if k not in written}
        state = (partial, saved)
    if _writes_v0(op, args):  # v0 no longer the thread id
        return partial, _drop(saved, "tid")
    cond = _sregs(parts[1]) if len(parts) > 1 else []
    if op == "s_and_saveexec_b64" and cond and all(f"cmp:{r}" in saved for r in cond):
        out = _put(saved, dst, partial)
        return partial, out | {f"al:{r}": True for r in _sregs(dst)}
    # an if-else: ``s_xor_b64 sB, exec, sA`` turns the saved mask into the
    # else lanes and ``s_andn2_saveexec_b64 sD, sB`` / ``s_or_saveexec_b64
    # sD, sB`` switch to them, saving then's lanes in sD (sD may be sB);
    # ``exec | sD`` is the mask saved before the if again, so sD takes that
    # kind (and the else of a wave-aligned if takes whole waves too: ``al:``)
    aligned_src = [
        p for p in parts[1:] if _sregs(p) and all(f"al:{r}" in saved for r in _sregs(p))
    ]
    if (
        len(parts) == 2
        and op in ("s_andn2_saveexec_b64", "s_or_saveexec_b64")
        and parts[1] != "-1"
    ):
        held = _kind(saved, parts[1])
        out = saved if parts[1] == dst else _put(saved, dst, held)
        if aligned_src and parts[1] != dst:
            out = out | {f"al:{r}": True for r in _sregs(dst)}
        if op == "s_andn2_saveexec_b64" and not aligned_src:
            return True, out
        return held, out
    if dst == "exec" and op == "s_xor_b64" and aligned_src:
        return state
    if dst == "exec" and op == "s_xor_b64":
        return True, saved  # some of exec's lanes leave: an else's, a waterfall's rest
    if op == "s_xor_b64" and len(parts) == 3 and "exec" in parts[1:]:
        # sB = exec ^ sA right after sA saved the mask: the lanes the if left
        # out, so ``exec | sB`` is sA's mask again (sB may be sA itself); or
        # after sA = exec & cond (a saveexec split in two): ``exec | sB`` is
        # the mask of then
        src = parts[2] if parts[1] == "exec" else parts[1]
        regs = _sregs(src)
        if regs and all(r in saved for r in regs):
            out = _put(saved, dst, _kind(saved, src))
            if aligned_src:
                out.update({f"al:{r}": True for r in _sregs(dst)})
            return partial, out
        if regs and all(f"sub:{r}" in saved for r in regs):
            return partial, _put(saved, dst, saved[f"sub:{regs[0]}"])
    if op == "s_and_b64" and len(parts) == 3 and "exec" in parts[1:] and _sregs(dst):
        out = _put(saved, dst, None)
        return partial, out | {f"sub:{r}": partial for r in _sregs(dst)}
    if op in _NARROW_SAVE:
        return True, _put(saved, dst, partial)
    if op == "s_or_saveexec_b64":
        return (False if parts[1:2] == ["-1"] else partial), _put(saved, dst, partial)
    if dst == "exec":
        if op == "s_or_b64" and len(parts) == 3:
            src = parts[2] if parts[1] == "exec" else parts[1]
            return _kind(saved, src), saved
        if op == "s_mov_b64":
            return (False if parts[1] == "-1" else _kind(saved, parts[1])), saved
        return True, saved
    if op.startswith("v_cmpx"):
        return True, saved
    # a saved mask spilled to a VGPR lane and read back (SGPR spill code)
    if op == "v_writelane_b32" and len(parts) == 3:
        k = saved.get(parts[1])
        slot = f"{parts[0]}:{parts[2]}"
        return partial, (saved | {slot: k} if k is not None else _drop(saved, slot))
    if op == "v_readlane_b32" and len(parts) == 3:
        k = saved.get(f"{parts[1]}:{parts[2]}")
        return partial, _put(saved, dst, k)
    if not (_sregs(dst) and op.startswith(("s_", "v_readfirstlane"))):
        return state
    if op == "s_mov_b64" and parts[1:2] == ["exec"]:
        # the mask copied before a loop that narrows it (a waterfall loop):
        # ``s_mov_b64 exec, sD`` after it gives it back
        return partial, _put(saved, dst, partial)
    if op in ("s_mov_b64", "s_mov_b32") and parts[1:2] == ["0"]:
        # a loop's break mask cleared at its entry: ``s_or_b64 exec, exec, it``
        # after the loop gives back the entry's mask
        return partial, _put(saved, dst, partial)
    if op in ("s_mov_b64", "s_mov_b32") and parts[1:2] and _sregs(parts[1]):
        src = _sregs(parts[1])
        out = dict(saved)
        for d, s in zip(_sregs(dst), src):
            out = _put(out, d, saved.get(s))
        return partial, out
    if op == "s_or_b64" and dst in parts[1:] and _sregs(dst)[0] in saved:
        return state  # the break mask gathering the lanes that left
    return partial, _put(saved, dst, None)


def _drop(saved, key):
    return {k: v for k, v in saved.items() if k != key}


_CMP_ORDER = re.compile(r"^v_cmp_(gt|lt|ge|le)_(u32|i32)_e(32|64)$")
_COND_WINDOW = 12  # instructions back from a compare its constant is set within


def _const(insns, j, operand):
    """The integer an operand holds at instruction j: a literal, or an SGPR set
    from one by ``s_movk_i32`` / ``s_mov_b32`` within the window."""
    if re.fullmatch(r"-?(0x[0-9a-f]+|\d+)", operand):
        return int(operand, 0)
    for k in range(j - 1, max(-1, j - _COND_WINDOW), -1):
        op, args = insns[k].op, insns[k].args
        parts = [p.strip() for p in args.split(",")]
        if parts and parts[0] == operand:
            if op in ("s_movk_i32", "s_mov_b32") and len(parts) == 2:
                return _const(insns, k, parts[1])
            return None
    return None


_VWRITE = ("v_", "buffer_load", "global_load", "ds_read", "flat_load", "scratch_load")
_VNOWRITE = ("v_cmp", "v_readlane", "v_readfirstlane", "v_nop")


def _writes_v0(op: str, args: str) -> bool:
    dst = args.split(",")[0].strip()
    return (
        (dst == "v0" or dst.startswith("v[0:"))
        and op.startswith(_VWRITE)
        and not op.startswith(_VNOWRITE)
    )


def _wave_aligned_compares(insns) -> set[int]:
    """The compares of v0 with a multiple of 64 (whole waves true or false
    while v0 holds the thread id: ``_step`` tracks that and where the result
    lives)."""
    out = set()
    for j, insn in enumerate(insns):
        m = _CMP_ORDER.match(insn.op)
        parts = [p.strip() for p in insn.args.split(",")]
        if not m or len(parts) != 3 or "v0" not in parts[1:]:
            continue
        tid_first = parts[1] == "v0"
        k = _const(insns, j, parts[2] if tid_first else parts[1])
        if k is not None and _boundary(m.group(1), tid_first, k) % 64 == 0:
            out.add(j)
    return out


def _boundary(pred: str, tid_first: bool, k: int) -> int:
    """B with the compare true for tid < B (or for tid >= B): ``pred`` of
    (tid, k) when ``tid_first``, of (k, tid) otherwise."""
    if not tid_first:  # k <pred> tid  ==  tid <mirror> k
        pred = {"lt": "gt", "gt": "lt", "le": "ge", "ge": "le"}[pred]
    return {"lt": k, "ge": k, "le": k + 1, "gt": k + 1}[pred]


def _join(a, b):
    """Two paths' states at a block's entry: partial wins."""
    if a is None:
        return b
    keys = set(a[1]) & set(b[1])
    return a[0] or b[0], {k: a[1][k] or b[1][k] for k in keys}


def _branch_targets(insns: Sequence[Insn]) -> dict[int, int]:
    """{branch index: its target's index}; raises on a target that is not an
    instruction of the code."""
    index = {insn.addr: i for i, insn in enumerate(insns)}
    out = {}
    for i, insn in enumerate(insns):
        if insn.target is None:
            continue
        if insn.target not in index:
            raise RuntimeError(
                f"{insn.op} at {insn.addr:#x}: target {insn.target:#x} is no"
                " instruction of the code"
            )
        out[i] = index[insn.target]
    return out


def partial_exec_folds(insns: Sequence[Insn]) -> list[str]:
    """Every whole-wave reduction of a kernel's code the exec mask may reach
    with part of the wave (empty: every one runs with the whole wave); raises
    on one the control flow does not reach (a flow this solver lost) and on a
    branch whose target is no instruction."""
    if not insns:
        raise RuntimeError("no instruction to follow")
    targets = _branch_targets(insns)
    aligned = _wave_aligned_compares(insns)
    starts = {0, *targets.values()}
    for i, insn in enumerate(insns):
        if _ENDS_BLOCK.match(insn.op) and i + 1 < len(insns):
            starts.add(i + 1)
    order = sorted(starts)
    end = {
        s: (order[k + 1] if k + 1 < len(order) else len(insns))
        for k, s in enumerate(order)
    }
    entry = {s: None for s in order}
    entry[0] = (False, {"tid": False})  # whole wave; v0 the thread id
    at = {}
    work = [0]
    while work:
        s = work.pop()
        state = entry[s]
        for i in range(s, end[s]):
            at[i] = state if i not in at else _join(at[i], state)
            state = _step(state, insns[i].op, insns[i].args, i in aligned)
        last = end[s] - 1
        succ = [targets[last]] if last in targets else []
        if (
            insns[last].op not in _JUMPS
            and not insns[last].op.startswith("s_endpgm")
            and end[s] < len(insns)
        ):
            succ.append(end[s])
        for n in succ:
            joined = _join(entry[n], state)
            if joined != entry[n]:
                entry[n] = joined
                work.append(n)
    bad = []
    for i, kind in _folds(insns):
        if at.get(i) is None:
            raise RuntimeError(f"{kind} at {insns[i].addr:#x}: no flow reaches it")
        if at[i][0]:
            bad.append(f"{kind} at {insns[i].addr:#x}")
    return bad


def check_full_wave_code(insns: Sequence[Insn], traced: int, where: str) -> None:
    """Raise unless a kernel's code holds at least the ``traced`` whole-wave
    reductions its trace called (``plan.trace``) and the exec mask reaches
    each with the whole wave (``partial_exec_folds``); ``where`` names it."""
    found = len(_folds(insns))
    if found < traced:
        raise RuntimeError(
            f"{where}: {found} whole-wave reductions found in the code,"
            f" {traced} traced"
        )
    bad = partial_exec_folds(insns)
    if bad:
        raise RuntimeError(
            f"{where}: whole-wave reductions under a partial exec mask: "
            f"{', '.join(bad[:8])}" + (f" (+{len(bad) - 8})" if len(bad) > 8 else "")
        )


def compile_checked(launcher, abi) -> None:
    """``launcher`` compiled without a launch, then ``check_full_wave`` on the
    whole-wave reductions its trace called: a runner's build gate."""
    record = compile_recorded(launcher, abi)
    check_full_wave(launcher, record.whole_wave_reductions)


def check_full_wave(launcher, traced: int) -> None:
    """``check_full_wave_code`` on every code object a compiled ``launcher``
    holds, ``traced`` the whole-wave reductions its trace called
    (``Record.whole_wave_reductions``). With ``FULL_WAVE_DUMP=<dir>`` each
    code object is kept as ``<dir>/<kernel name>_<its hash>.co``, so a
    changed rule replays on the files (``isa.disassemble``) instead of
    building again."""
    dump = os.environ.get("FULL_WAVE_DUMP")
    for elf in launcher_code_objects(launcher):
        name = kernel_resources(elf)["name"]
        if dump:
            os.makedirs(dump, exist_ok=True)
            digest = hashlib.sha256(elf).hexdigest()[:12]
            with open(os.path.join(dump, f"{name}_{digest}.co"), "wb") as f:
                f.write(elf)
        check_full_wave_code(disassemble(elf), traced, name)
