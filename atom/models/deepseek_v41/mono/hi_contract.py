# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The hi programs' hand-off contracts and memory model, checked on their builds (compile-only, no GPU needed).

Composed outside ``hi.emit.compile.serving()``, every build of ``hi_compose.HiPrograms`` is traced and its trace
held to the hand-off contract (``hi.plan.check.check``: every poll waits on a region an earlier stage or the host
puts) and the memory model (``check_memory``), raising ``ContractError`` on a violation. The engine's builds at load
skip both (``serving``) and rely on this check of the same programs.

Usage: python -m atom.models.deepseek_v41.mono.hi_contract CONFIG.json [WIDTH ...] [--tp N] [--fits]
(``CONFIG.json``: the model's ``config.json``; widths default to every served one, ``hi_compose.ROWS``: the 108
programs and their fits, in every FP4 index layout the programs address, ``hi_gate.INDEX_LAYOUTS``: the index
sources' programs differ by layout, and the engine serves gfx950 with ATOM's default "mfma"; about 10 minutes a TP
size and layout on 8 CPUs; ``--tp``: one served TP size, ``hi_gate.SERVED_TPS``, default every one). The Linear
prefetch fits are derived and held to the frozen table (``hi.blocks.gfx950.linear_fits``); ``--fits`` prints the
table instead (to regenerate it: every fit of the TP sizes and layouts checked).
"""

from __future__ import annotations

import json
import os
import sys
import time
from types import SimpleNamespace

from atom.models.deepseek_v41.config import build_attention_topology
from atom.models.deepseek_v41.mono import hi_compose
from atom.models.deepseek_v41.mono.hi_gate import INDEX_LAYOUTS, MAX_CTX, SERVED_TPS
from atom.process_env import scoped_env


def config(path: str) -> SimpleNamespace:
    """The text config of a DeepSeek-V4.1 ``config.json``."""
    with open(path) as f:
        raw = json.load(f)
    return SimpleNamespace(**raw.get("text_config", raw))


def check(
    cfg, widths=None, tp: int = 4, fits: bool = True, index_layout: str = "preshuffle"
) -> hi_compose.HiPrograms:
    """Every hi program of ``widths`` (default ``hi_compose.ROWS``) at ``tp`` (one of ``SERVED_TPS``) built for gfx950
    compile-only on ATOM's FP4 index plane in ``index_layout``, its trace checked (module docstring); -> the
    composition. Raises ``ContractError`` on a violation, ``ValueError`` on a TP size the programs are not built for.
    ``fits``: the Linear prefetch fits derived by their probes, not read from the frozen table (``linear_fits``), and
    each held to the table's (``ContractError`` on a difference; a plan the table lacks: ``missing_fits``).
    """
    from .hi.blocks.gfx950 import linear, linear_fits

    if tp not in SERVED_TPS:
        raise ValueError(f"TP{tp}: the hi programs are built for TP {SERVED_TPS}")
    topology = build_attention_topology(cfg)[: cfg.num_hidden_layers]
    widths = list(hi_compose.ROWS) if widths is None else list(widths)
    frozen, linear.FROZEN = linear.FROZEN, not fits
    try:
        # FlyDSL's arch while the programs build: gfx950 unless the caller set one
        with scoped_env(
            ARCH=os.environ.get("ARCH", "gfx950"),
            FLYDSL_GPU_ARCH=os.environ.get("FLYDSL_GPU_ARCH", "gfx950"),
        ):
            progs = hi_compose.HiPrograms(
                cfg, topology, widths, MAX_CTX, tp, index_layout=index_layout
            )
    finally:
        linear.FROZEN = frozen
    if fits:
        from .hi.plan.check import ContractError

        bad = {d: (v, linear_fits.FITS[d]) for d, v in linear.DERIVED.items()
               if d in linear_fits.FITS and linear_fits.FITS[d] != v}  # fmt: skip
        if bad:
            raise ContractError(
                f"Linear fits differ from the frozen table (derived, frozen): {bad}"
            )
    return progs


def missing_fits() -> dict:
    """The fits derived in this process (``check``) that the frozen table lacks: plan digest -> depth."""
    from .hi.blocks.gfx950 import linear, linear_fits

    return {d: v for d, v in linear.DERIVED.items() if d not in linear_fits.FITS}


def fits_module(fits: dict) -> str:
    """``linear_fits.py``'s text for ``fits`` (plan digest -> depth), with this FlyDSL."""
    import importlib.metadata as md

    lines = [f"    {d!r}: {v!r}," for d, v in sorted(fits.items())]
    return "\n".join(
        [
            "# SPDX-License-Identifier: MIT",
            "# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.",
            '"""The gfx950 Linear prefetch depths the served compositions derive (``linear._fit``: the deepest that builds',
            "without spills, with its VGPR margin), frozen: the plan's digest (``linear.plan_digest``) -> depth (None: no",
            "depth builds). Derived by the probes with FlyDSL ``FLYDSL`` for MI355X; another FlyDSL derives its own. The",
            "contract check derives them again and holds them to this table; regenerate with",
            "``python -m atom.models.deepseek_v41.mono.hi_contract CONFIG.json --fits`` (every served TP size).",
            '"""',
            "",
            f"FLYDSL = {md.version('flydsl')!r}",
            "",
            "FITS: dict = {",
            *lines,
            "}",
            "",
        ]
    )


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    write = "--fits" in argv
    argv = [a for a in argv if a != "--fits"]
    tps = SERVED_TPS
    if "--tp" in argv:
        i = argv.index("--tp")
        if i + 1 >= len(argv) or argv[i + 1] not in {str(t) for t in SERVED_TPS}:
            print(f"--tp takes a served TP size, one of {SERVED_TPS}\n\n{__doc__}")
            return 2
        tps, argv = (int(argv[i + 1]),), argv[:i] + argv[i + 2 :]
    if not argv:
        print(__doc__)
        return 2
    cfg, widths = config(argv[0]), [int(w) for w in argv[1:]] or None
    # (one process: the derived fits of every TP size and layout)
    for tp in tps:
        for layout in INDEX_LAYOUTS:
            t0 = time.time()
            progs = check(cfg, widths, tp, index_layout=layout)
            if not write:
                print(f"TP{tp} {layout}: {len(progs.kernels())} hi programs built and checked in "
                      f"{time.time() - t0:.0f} s; {len(missing_fits())} fits not in the frozen table")  # fmt: skip
    if (
        write
    ):  # the frozen table, every fit of the compositions (the derived ones it lacked included)
        from .hi.blocks.gfx950 import linear

        print(fits_module(dict(linear.DERIVED)), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
