# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every Kimi-K3 mono build key a deployment runs, from the constants its
runner binds alone (``K3Plan``; a step's every build ``kernels``, each one the
forward launches by its own key method). Which steps are served at all is
``plan``'s, kept apart from the kernel modules this one imports."""

import functools
from dataclasses import dataclass
from types import MappingProxyType

from atom.models.kimi_k3.mono.kda_plan import gemv_staging
from atom.models.kimi_k3.mono.kernels import layer as k2
from atom.models.kimi_k3.mono.kernels.attention import kda as k1
from atom.models.kimi_k3.mono.kernels.stages import mla_post_plan
from atom.models.kimi_k3.mono.kernels.stages import mla_prep as k2pr
from atom.mono.dsa_indexer import kernel as kix
from atom.mono.runtime.consensus import MonoUnsupported


@dataclass(frozen=True)
class K1Constants:
    """A KDA layer's K1 build constants (``weights.KdaLayer``): its AttnRes
    block sources, the block it writes (-1: none), its norms' epsilons, the
    gate's lower bound and whether in_proj / f_b are FP8 (``w8``)."""

    layer_id: int
    nblocks: int
    write_idx: int
    eps: float
    out_eps: float
    onorm_eps: float
    lower_bound: float
    w8: bool


@dataclass(frozen=True)
class MlaPrepConstants:
    """The prep constants of the MLA layer after a K2 that runs its prep
    (``folds.MlaFolds._bind_mla_prep``): its seam's block sources and norms'
    epsilons, its q_a / kv_a norms' epsilons and its rope."""

    nblocks: int
    eps: float
    out_eps: float
    qa_eps: float
    kva_eps: float
    rope_neox: bool
    rope_maxpos: int


@dataclass(frozen=True)
class K2Constants:
    """A layer's K2 build constants (``weights.MoeLayer``): the MLP seam's
    block sources (its own block too where the layer writes one), its norms'
    epsilons and whether o_proj / the shared experts are FP8 (``w8``);
    ``mla_post``: it runs its own MLA tail (the MLA post fold), ``mla_prep``:
    the next layer's prep where it runs that (the MLA prep fold), both up to
    the stages' widths (``K3Plan.k2_keys``)."""

    layer_id: int
    nblocks: int
    eps: float
    out_eps: float
    ln_eps: float
    w8: bool
    mla_post: bool = False
    mla_prep: MlaPrepConstants | None = None


def k1_constants(plans) -> tuple[K1Constants, ...]:
    """K1's constants of the mono layers of ``weights.bind_model``'s
    ``plans``."""
    return tuple(
        K1Constants(
            layer_id=p.layer_id,
            nblocks=p.kda.blocks,
            write_idx=p.kda.write_idx,
            eps=p.kda.seam.eps,
            out_eps=p.kda.seam.out_eps,
            onorm_eps=p.kda.onorm_eps,
            lower_bound=p.kda.lower_bound,
            w8=p.kda.w_in_s is not None,
        )
        for p in plans
        if p.mono
    )


def k2_constants(plans) -> tuple[K2Constants, ...]:
    """K2's constants of every layer of ``plans`` with one."""
    return tuple(
        K2Constants(
            layer_id=p.layer_id,
            nblocks=p.moe.blocks + (p.moe.write_idx >= 0),
            eps=p.moe.seam.eps,
            out_eps=p.moe.seam.out_eps,
            ln_eps=p.moe.ln_eps,
            w8=p.moe.w_o_s is not None,
        )
        for p in plans
        if p.moe is not None
    )


@dataclass(frozen=True)
class K3Plan:
    """The build keys of every step of one runner, a step ``(rows, qlen)``:
    each KDA layer's K1, each K2, and the DSA layers' indexer where it
    serves the step (``indexer_keys``, one build for all of them).
    ``state_len``: the conv state's window; ``state16``: an fp16 recurrent
    state; ``replay_cap`` / ``replay_window``: ReplaySSM's record buffer
    and verify window (0: none); ``diag``: K2's bounded waits."""

    k1_layers: tuple[K1Constants, ...]
    k2_layers: tuple[K2Constants, ...]
    state_len: int
    state16: bool
    replay_cap: int
    replay_window: int
    diag: bool
    # the indexer's build at each (rows, qlen) it serves (``IndexerRunner.key``)
    indexer_keys: tuple[kix.IxBuild, ...] = ()

    def k1_keys(self, rows: int, qlen: int) -> MappingProxyType:
        """Layer id -> its K1 build at ``rows`` rows of ``qlen`` tokens a
        request; raises ``MonoUnsupported`` where a build's KDA stage does not
        fit the LDS (``kda.lds_refusal``)."""
        return _memoized(K3Plan._k1_keys_at, self, rows, qlen)

    def _k1_keys_at(self, rows: int, qlen: int) -> MappingProxyType:
        keys = {
            c.layer_id: k1.KdaPreBuild(
                tokens=rows,
                qlen=qlen,
                nblocks=c.nblocks,
                # every mono layer is handed the previous layer's FFN output
                delta=True,
                state_len=self.state_len,
                eps=c.eps,
                out_eps=c.out_eps,
                onorm_eps=c.onorm_eps,
                lower_bound=c.lower_bound,
                write_idx=c.write_idx,
                state16=self.state16,
                w8=c.w8,
                replay_cap=self.replay_cap,
                replay_window=self.replay_window,
                **gemv_staging(rows, qlen, c.w8),
            )
            for c in self.k1_layers
        }
        for key in set(keys.values()):
            why = k1.lds_refusal(key)
            if why:
                raise MonoUnsupported(why)
        return MappingProxyType(keys)

    def k2_keys(self, rows: int) -> MappingProxyType:
        """Layer id -> its K2 build at ``rows`` rows: with the MLA folds its
        constants name where they serve ``rows`` (``_fold_fields``)."""
        return _memoized(K3Plan._k2_keys_at, self, rows)

    def _k2_keys_at(self, rows: int) -> MappingProxyType:
        keys = {
            c.layer_id: k2.K2Build(
                tokens=rows,
                nblocks=c.nblocks,
                eps=c.eps,
                out_eps=c.out_eps,
                ln_eps=c.ln_eps,
                w8=c.w8,
                diag=self.diag,
                **_fold_fields(c, rows),
            )
            for c in self.k2_layers
        }
        return MappingProxyType(keys)

    def indexer_key(self, rows: int, qlen: int) -> kix.IxBuild | None:
        """The DSA indexer's build for the step, None where it does not
        serve it (the DSA layers run their own)."""
        return next(
            (k for k in self.indexer_keys if (k.tokens, k.qlen) == (rows, qlen)),
            None,
        )

    def kernels(self, step: tuple[int, int]) -> tuple:
        """Every build a ``(rows, qlen)`` step runs."""
        rows, qlen = step
        keys = [*self.k1_keys(rows, qlen).values(), *self.k2_keys(rows).values()]
        keys.append(self.indexer_key(rows, qlen))
        return tuple(key for key in dict.fromkeys(keys) if key is not None)


def _fold_fields(c: K2Constants, rows: int) -> dict:
    """K2(``c``)'s MLA fold fields at ``rows``: its own post stage up to the
    stage's width (a wider step runs the layer's attention tail unfused), and
    the next layer's prep up to its width, where its P0 sums fit K2's ``red``
    (e.g. not 16 rows on 7+ blocks: the build would refuse the whole step);
    past those the next layer keeps its own seam."""
    fields = {"mla_post": c.mla_post and rows <= mla_post_plan.MAX_ROWS}
    p = c.mla_prep
    if p is None or rows > k2pr.MAX_ROWS or not k2pr.red_fits(rows, p.nblocks + 1):
        return fields
    return {
        **fields,
        "mla_prep": True,
        "prep_nblocks": p.nblocks,
        "prep_eps": p.eps,
        "prep_out_eps": p.out_eps,
        "qa_eps": p.qa_eps,
        "kva_eps": p.kva_eps,
        "rope_neox": p.rope_neox,
        "rope_maxpos": p.rope_maxpos,
    }


@functools.cache
def _memoized(derive, plan: K3Plan, *args):
    """``derive(plan, *args)``, a plan's derivation for one step, taken once:
    a plan is frozen, so what it derives for a step never changes."""
    return derive(plan, *args)
