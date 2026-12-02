# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off
"""Row-count conventions of the step kernel for widths past one request (c2-1201). Pure functions of the build's target row
count TR; they equal the c1 constants for TR <= 8, and a TR <= 8 build must trace to the same IR as before (``rowoff`` returns
its argument for pass 0, not ``x + 0``)."""


def TGx(TR):
    """Token group width of the front: 8 up to 8 rows, else 16 (the WMMA tile's 16 rows; rows past TR stay zero)."""
    return 8 if TR <= 8 else 16 if TR <= 16 else 32


def PASSES(TR):
    """Passes of a wave = row (or thread = row x column) mapping: 1 up to 8 rows, else 2 (row = w + 8 * pass)."""
    return (TR + 7) // 8   # (c4: 3 passes at 17..24 rows; 1 / 2 up to 16, the c1 / c2 values)


def MRW(TR):
    """Row stride of the mix partials (part2 / part3 / engp): the token group width."""
    return TGx(TR)


def rowoff(x, p):
    """x + 8 * p for pass p (x itself for pass 0: no extra op in a TR <= 8 build)."""
    return x if p == 0 else x + 8 * p


def X8LS(TR):
    """LDS offset of the x8_self code rows: X8LO + TR rows x 5120 (c1: 250720). TR <= 14 only
    (codes + rstd end below RKEEP = 294912)."""
    return 220000 + max(min(TR, 14), 6) * 5120   # (a draft launch has TR = 5 rows: the c1 layout, 250720; past 14 rows the rows are global: f0_row's one LDS row only)


def RSTR(TR):
    """Row stride of the router's LDS scratch (per-wave square sums, per-(wave, expert) partial dots): 8 up to 8 rows, else 16
    (a stride of 8 let rows 8.. overwrite the next wave's / expert's rows 0..)."""
    return 8 if TR <= 8 else 16 if TR <= 16 else 32


def X8RS(TR):
    """Offset of the x8_self row rstd words ([TR] f32) from X8LS(TR): past the TR x 160 code bytes of the rows (c1 and up to 6
    rows: 1024, as before). With the rstd at a fixed 1024, the codes of rows 6.. wrote over it (row 6's bytes 960..1119) while
    rows 8.. still read it: their scale codes came out ~245 and the MoE's rows 8..11 went NaN (c2, 12-02)."""
    return max(1024, -(-(TR * 160) // 16) * 16)


def PAYB(TR):
    """First LDS byte past the TP payload ([TR][20] f32 = 80 TR B at sm + 0) for stages that start 'after the payload':
    roundup(80 TR + 32, 512) = 512 for TR <= 6 (c1 unchanged), 1024 at TR = 12, 1536 at TR = 16."""
    return -(-(80 * TR + 32) // 512) * 512


# ---- receive-buffer geometry (c4). One value per serve configuration, not per build: every width built in one process shares
# the receive buffer (its parity halves, the STOP word), so their layouts must agree. SERVE_MAX_ROWS is the widest step the
# runner builds (runner.MAX_STEP_ROWS must not exceed it). Up to 16 rows the TP slices keep their c1 / c2 size (every constant
# folds to the old number, TR <= 16 ELFs unchanged); past it they are 64K words (TR = 24: tp3 payload 256 x 80 words + Engram's
# 3 row octets x 12800 = 58880). Raising it changes the receive constants of EVERY width, so it moves only with c4 serving.
SERVE_MAX_ROWS = 12


def TPTG(TR=None):
    """Words (16 B each) a source rank's slice of a TP receive region."""
    return 40960 if SERVE_MAX_ROWS <= 16 else 65536


def RECV_HALF_FOR(TR=None):
    """Bytes a parity half of the receive buffer: 16 TP slices + the tail's 2 MB (sampling, Markov, ctx, Engram look)."""
    return 16 * TPTG() * 16 + (2 << 20)
