# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi-K3's attention residual with the closed banks summed once a block
(``ATOM_KIMI_K3_RES_BANKS=1``, beside ``ATOM_KIMI_K3_ATTN_RES_HIP=1``; the kernels
and the arithmetic are in ``res_banks.hip``).

A site scores every closed bank and its running prefix, and mixes them. The banks'
scores, and so their weighted sum, do not depend on the prefix, and a bank never
changes once closed. So one launch behind the close of a block makes these sums for
all the sites that read the banks up to the next close (24 in Kimi-K3.1), and a site
reads one row instead of up to eight. A site with one bank reads that bank.

``link`` tells a closing site its readers when the model is built. Once their score
weights are loaded they lie in one tensor, ``reader_weights`` of the closing site, and
each reader's ``score_weight`` is a row of it: a site finds its sum by that address.
The sums live in a workspace a stream, which the next close writes over. What they
stand for is noted beside them (``Made``), and a site they do not fit runs today's
launch over the banks, which stay as they are.
"""

import ctypes
import functools
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import torch

from . import ATTN_RES_MAX_BANKS, MAX_ROWS, _compile, _gfx950_256, _launch, _load

logger = logging.getLogger("atom")

_SRC = Path(__file__).with_name("res_banks.hip")
WAVES = 7
CUS = 256
SITES = (1, 2, 3, 4, 6)  # sites a workgroup of `bank_sums` can take
HELPED_ROWS = 112  # with more, a residual's second workgroups find no CU to themselves


class Readers:
    """The sites that read the banks as ``closer`` leaves them."""

    def __init__(self, closer, sites):
        self.closer, self.sites = closer, tuple(sites)
        self.banks = closer.num_blocks + 1
        for site in self.sites:
            site.readers = self

    def collect(self) -> None:
        """Once every site has its score weight: one tensor of them all."""
        weights = [site.score_weight for site in self.sites]
        if any(w is None for w in weights):
            return
        if any(site.eps != self.closer.eps for site in self.sites):
            refuse("the sites' epsilons differ")
            return
        stack = torch.stack(weights)
        for site, row in zip(self.sites, stack):
            site.score_weight = row
        self.closer.reader_weights = stack


def link(sites, hidden_size: int) -> list[Readers]:
    """``sites``: (site, whether it closes a block), in the order they run. The first
    block's sites have one bank, which is its own sum: nobody makes one for them."""
    groups, closer, readers = [], None, []
    for site, closes in [*sites, (None, True)]:
        if site is not None:
            readers.append(site)  # a closing site still reads the banks before it
        if closes:
            if closer is not None and closer.num_blocks > 0 and readers:
                groups.append(Readers(closer, readers))
            closer, readers = site, []
    logger.info(
        "ATOM_KIMI_K3_RES_BANKS: %d closes sum their banks for %d residuals",
        *(len(groups), sum(len(g.sites) for g in groups)),
    )
    if torch.cuda.is_available() and _gfx950_256() and _fits(hidden_size):
        build({g.banks for g in groups}, hidden_size)
    return groups


@functools.cache
def refuse(why: str) -> None:
    """One line for each reason some residuals read every bank."""
    logger.info("ATOM_KIMI_K3_RES_BANKS: residuals over the banks, %s", why)


def _fits(h: int) -> bool:
    return h % (512 * WAVES) == 0


def _sums_path(h: int, banks: int, sites: int) -> Path:
    defines = {"H": h, "WAVES": WAVES, "SUMS": 1, "NB": banks, "SITES": sites}
    return _compile(_SRC, f"bank_sums{h}x{banks}s{sites}", defines)


def _residual_path(h: int, adds: int, own: int) -> Path:
    defines = {"H": h, "WAVES": WAVES, "SUMS": 0, "ADDS": adds, "SELF": own}
    return _compile(_SRC, f"attn_res_sums{h}a{adds}o{own}", defines)


def build(banks, h: int) -> None:
    """Compile the kernels for these numbers of banks, before anything runs."""
    banks = [b for b in banks if b <= ATTN_RES_MAX_BANKS]
    with ThreadPoolExecutor(16) as pool:
        jobs = [pool.submit(_sums_path, h, b, s) for b in banks for s in SITES]
        jobs += [
            pool.submit(_residual_path, h, n, own) for n in range(3) for own in (0, 1)
        ]
        for job in jobs:
            job.result()


@functools.cache
def _sums_function(device: int, *key: int) -> ctypes.c_void_p:
    return _load(_sums_path(*key), b"bank_sums", device)


@functools.cache
def _residual_function(device: int, *key: int) -> ctypes.c_void_p:
    return _load(_residual_path(*key), b"attn_res_sums", device)


def sites_a_group(rows: int, sites: int, banks: int) -> int:
    """As few sites a workgroup as the CUs have room for: up to four banks leave a CU
    registers for a second workgroup. Measured at 7 to 126 rows of 24 sites."""
    room = CUS if banks > 4 else CUS * 8 // 5
    fits = [s for s in SITES if rows * -(-sites // s) <= room]
    return fits[0] if fits else 4


class Made(NamedTuple):
    """What the sums in a stream's workspace stand for."""

    bank: tuple  # address, strides, rows
    banks: int
    weights: int  # address of the readers' score weights
    sites: int
    sums: torch.Tensor  # [rows, sites, H] fp32, a row in the order of the lanes
    scores: torch.Tensor  # [sites, rows, 2] fp32: the largest score, the factors' sum


_made: dict[tuple[int, int], Made] = {}


@functools.cache
def _workspace(stream: int, device: torch.device, sites: int, h: int):
    from aiter.utility.graph_alloc import persistent_alloc

    with persistent_alloc(device):
        return tuple(
            torch.empty(sites * MAX_ROWS * n, dtype=torch.float32, device=device)
            for n in (h, 2)
        )


def _stream(device: torch.device) -> tuple[int, int]:
    index = device.index or 0
    return torch.cuda.current_stream(index).cuda_stream, index


def _identity(bank: torch.Tensor) -> tuple:
    return (bank.data_ptr(), bank.stride(0), bank.stride(1), bank.size(0))


def _why_not(bank, banks: int, weights) -> str | None:
    """Why ``bank_sums`` cannot run, None if it can. Passes of many rows (a prefill's)
    are not its business and give an empty reason."""
    t, _, h = bank.shape
    if t > MAX_ROWS:
        return f"more than {MAX_ROWS} decode rows" if t <= 256 else ""
    if weights is None:
        return "a closing site without its readers' weights"
    if not bank.is_cuda or not _gfx950_256():
        return "not a gfx950 with 256 CUs"
    if not 2 <= banks <= ATTN_RES_MAX_BANKS or not _fits(h):
        return f"no kernel for {banks} banks of {h}"
    if bank.dtype != torch.bfloat16 or bank.stride(-1) != 1:
        return "a bank that is not plain BF16"
    if bank.data_ptr() % 16 or any(s * 2 % 16 for s in bank.stride()[:2]):
        return "a bank whose rows are not 16-byte aligned"
    if weights.dtype != torch.float32 or weights.data_ptr() % 16:
        return "score weights that are not aligned fp32"
    return None


def close(
    bank: torch.Tensor, banks: int, weights: torch.Tensor | None, eps: float
) -> None:
    """Bank ``banks - 1`` of ``bank`` [T, B, H] was just written: sum the first
    ``banks`` for each row of ``weights`` [sites, H]. Always forgets the last sums."""
    if not bank.is_cuda:
        return
    key = _stream(bank.device)
    _made.pop(key, None)
    why = _why_not(bank, banks, weights)
    if why is not None:
        if why and banks > 1:
            refuse(why)
        return
    (sites, h), t = weights.shape, bank.size(0)
    space = _workspace(key[0], bank.device, max(sites, 24), h)
    sums = space[0][: t * sites * h].view(t, sites, h)
    scores = space[1][: sites * t * 2].view(sites, t, 2)
    values = [ctypes.c_void_p(x.data_ptr()) for x in (sums, scores, bank, weights)]
    values += [ctypes.c_uint64(s * 2) for s in bank.stride()[:2]]
    values += [ctypes.c_uint32(t), ctypes.c_uint32(sites), ctypes.c_float(eps)]
    each = sites_a_group(t, sites, banks)
    function = _sums_function(key[1], h, banks, each)
    _launch(function, bank.device, (t, -(-sites // each)), 64 * WAVES, values)
    _made[key] = Made(_identity(bank), banks, weights.data_ptr(), sites, sums, scores)


def find(bank: torch.Tensor, banks: int, score_weight: torch.Tensor):
    """The sums [T, H] and scores [T, 2] of the first ``banks`` banks for the site with
    this ``score_weight``, or None."""
    made = _made.get(_stream(bank.device))
    if made is None or made.banks != banks or made.bank != _identity(bank):
        refuse(f"no sums of the {banks} banks at a site")
        return None
    site, rest = divmod(score_weight.data_ptr() - made.weights, bank.size(2) * 4)
    if rest or not 0 <= site < made.sites:
        refuse("a site that is not among the readers of its banks")
        return None
    return made.sums[:, site], made.scores[site]


def residual(
    y: torch.Tensor,
    prefix_out: torch.Tensor | None,
    bank: torch.Tensor,
    prefix: torch.Tensor,
    adds: list[torch.Tensor],
    score_weight: torch.Tensor,
    out_norm_weight: torch.Tensor,
    banks: int,
    eps: float,
    out_eps: float,
) -> bool:
    """``stream_gemm.attn_res``, for a call it serves, over the sum of the banks; False,
    and nothing launched, where that sum was not made."""
    (t, h), device = prefix.shape, prefix.device
    if not _fits(h):
        refuse(f"no kernel for rows of {h}")
        return False
    if banks == 1:
        sums, scores, stride = bank, None, bank.stride(0) * 2
    else:
        found = find(bank, banks, score_weight)
        if found is None:
            return False
        (sums, scores), stride = found, found[0].stride(0) * 4
    add1, add2 = [*adds, prefix, prefix][:2]
    pointers = (y, prefix_out, sums, scores, prefix, add1, add2)
    pointers += (score_weight, out_norm_weight)
    values = [ctypes.c_void_p(0 if p is None else p.data_ptr()) for p in pointers]
    strides = [0 if prefix_out is None else prefix_out.stride(0)]
    strides += [r.stride(0) for r in (prefix, add1, add2)]
    values += [ctypes.c_uint64(s) for s in (stride, *(2 * s for s in strides))]
    values += [ctypes.c_float(eps), ctypes.c_float(out_eps), ctypes.c_uint32(t)]
    function = _residual_function(device.index or 0, h, len(adds), int(banks == 1))
    groups = -(-t // 8) * 8 + t if t <= HELPED_ROWS else t
    _launch(function, device, groups, 64 * WAVES, values)
    return True
