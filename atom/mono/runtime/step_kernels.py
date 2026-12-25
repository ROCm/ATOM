# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A runner's kernels, a set of build keys a step."""

import logging
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping

import torch.distributed as dist

from atom.distributed.group_agreement import group_agree, group_max
from atom.mono.runtime import kernels
from atom.mono.runtime.compile import compile_kernels
from atom.mono.runtime.consensus import MonoUnsupported

logger = logging.getLogger("atom")

# the first vote's verdicts, the worst any rank took winning
_BUILT, _REFUSED, _ENUMERATION_FAILED = 0, 1, 2


class StepLaunchers(Mapping):
    """A prepared step's launchers by build key: only the keys its
    ``kernels(step)`` named, every one past the gate. A key the step did not
    name raises ``KeyError``."""

    def __init__(self, launchers: dict) -> None:
        self._launchers = dict(launchers)

    def __getitem__(self, key):
        return self._launchers[key]

    def __iter__(self) -> Iterator:
        return iter(self._launchers)

    def __len__(self) -> int:
        return len(self._launchers)


class StepKernels:
    """``kernels(step)``: the build keys a step runs (``step`` any hashable
    the model keys its steps by), each built (``kernels.launcher``) and
    compiled on the step's first ``prepare``, without a launch: that step is
    a warmup forward before its graph capture, which then only records.

    Collective: every rank prepares the same step, and all agree they hold
    its kernels, so a rank whose build failed keeps the others from
    launching a kernel that would wait on it for ever. The keys are taken
    once each, in one order on every rank (by ``repr``), whatever order
    ``kernels`` names them in.

    Two votes. The first follows each rank's compile of its own share of the
    keys (``_share``): it is the barrier that puts every share in FlyDSL's
    disk cache before any rank loads the others, and it carries each rank's
    outcome -- built, refused (``MonoUnsupported`` from ``kernels(step)`` or
    a build, or a failed compile), or ``kernels(step)`` raising anything
    else, a fault in the enumeration that every rank then raises rather than
    take as a refusal. The second follows each
    rank's load of every key and its gate verdicts (``build_gate``: its code
    addressing no scratch), which a rank may reach alone (a build's ISA may
    differ between processes), so a refusal on any rank refuses the step on
    every one. A step refused once stays refused: its steps take the
    original path without building again.

    ``compiled_code`` reads a loaded key's compiled code: its gate verdict
    (``gate_refusal(key)``) and its kernels' names (``kernel_names(launcher)``)
    -- ``code_objects.COMPILED_CODE``.

    ``preloader`` (``aot_preload.AotPreloader``; ``aot_preload.NoPreload``
    where it did not start, which holds nothing yet takes the votes; or None)
    holds kernels built in the background: a step whose every key it holds
    past the gate on every rank is taken from it, without a build; one it
    refused on any rank is refused; else the step is built here."""

    def __init__(
        self,
        kernels_of: Callable[[Hashable], Iterable],
        group,
        what: str,
        compiled_code,
        preloader=None,
    ) -> None:
        self._kernels_of, self._group, self._what = kernels_of, group, what
        self._compiled_code = compiled_code
        self._preloader = preloader
        self._held: dict = {}
        self._refused: set = set()

    def prepare(self, step) -> bool:
        """Whether every rank holds ``step``'s kernels."""
        if step in self._held:
            return True
        if step in self._refused:
            return False
        held = self._preloaded(step)
        if held is None:
            held = self._gated(step)
        if held is None or held is False:
            self._refused.add(step)
            return False
        self._held[step] = held
        return True

    def __contains__(self, step: Hashable) -> bool:
        """Whether every rank already holds this step. Never starts a collective."""
        return step in self._held

    def __getitem__(self, step) -> StepLaunchers:
        return self._held[step]

    def _preloaded(self, step) -> StepLaunchers | bool | None:
        """``step``'s launchers from the preloader where every rank holds
        them past the gate, False where a gate refused one on any rank, None
        where a rank does not hold one (the step is then built on every rank,
        ``_gated``). Collective where there is a preloader."""
        if self._preloader is None:
            return None
        try:
            got = self._preloader.launchers(list(self._kernels_of(step)))
        except MonoUnsupported:
            got = None
        # held 0, not held 1, refused 2: the worst any rank took wins
        mine = 0 if got else 2 if got is False else 1
        agreed = group_max(mine, self._group)
        if agreed == 1:
            logger.warning(
                "%s: step %s not preloaded on every rank; built here",
                self._what,
                step,
            )
            return None
        if agreed == 2:
            return False
        logger.info(
            "%s: step %s kernels preloaded: %s",
            self._what,
            step,
            ", ".join(self._preloader.names(got)),
        )
        return StepLaunchers(got)

    def _keys(self, step) -> list:
        """``kernels(step)`` once each, by ``repr``; raises on a key whose type
        has no builder."""
        keys = sorted(set(self._kernels_of(step)), key=repr)
        for key in keys:
            kernels.abi(key)
        return keys

    def _gated(self, step) -> StepLaunchers | None:
        """``step``'s launchers where every rank built, compiled, loaded and
        read them and the gate passed every one; None where any of these
        failed or refused on any rank (collective)."""
        keys, verdict, fault = [], _BUILT, None
        try:
            keys = self._keys(step)
        except MonoUnsupported as why:  # a step the model names no build for
            logger.warning("%s: step %s refused: %s", self._what, step, why)
            verdict = _REFUSED
        except Exception as error:
            logger.exception("%s: naming step %s's kernels failed", self._what, step)
            verdict, fault = _ENUMERATION_FAILED, error
        else:
            verdict = self._build_share(step, keys)
        agreed = group_max(verdict, self._group)
        if agreed == _ENUMERATION_FAILED:
            if fault is not None:
                raise fault
            raise RuntimeError(
                f"{self._what}: naming step {step}'s kernels failed on another rank"
            )
        if agreed == _REFUSED:
            if verdict == _BUILT:
                self._refused_elsewhere(step)
            return None
        launchers, names = self._load(step, keys)
        if not group_agree(launchers is not None, self._group):
            if launchers is not None:
                self._refused_elsewhere(step)
            return None
        logger.info("%s: step %s kernels built: %s", self._what, step, ", ".join(names))
        return StepLaunchers(launchers)

    def _refused_elsewhere(self, step) -> None:
        """A step this rank held its kernels for and another rank refused:
        the refusal is logged there, its outcome here."""
        logger.warning("%s: step %s refused on another rank", self._what, step)

    def _build_share(self, step, keys: list) -> int:
        """Every key's launcher built, then this rank's share compiled: the
        first vote's verdict."""
        try:
            if not keys:
                raise MonoUnsupported("the step has no kernel")
            built = [(kernels.launcher(key), kernels.abi(key)) for key in keys]
            compile_kernels(self._share(built))
        except MonoUnsupported as why:  # a build that does not fit, named
            logger.warning("%s: step %s refused: %s", self._what, step, why)
            return _REFUSED
        except Exception:
            logger.exception("%s: building step %s's kernels failed", self._what, step)
            return _REFUSED
        return _BUILT

    def _load(self, step, keys: list) -> tuple[dict | None, list]:
        """Every key loaded and held to the gate: (key -> launcher, their
        kernels' names), or (None, []) where one is refused or fails here."""
        launchers, names = {}, set()
        try:
            for key in keys:
                why = self._compiled_code.gate_refusal(key)
                if why:
                    logger.warning(
                        "%s: build gate: %s: step %s takes the original path",
                        self._what,
                        why,
                        step,
                    )
                    return None, []
                launchers[key] = kernels.launcher(key)
                names.update(self._compiled_code.kernel_names(launchers[key]))
        except Exception:
            logger.exception(
                "%s: loading or checking step %s's kernels failed", self._what, step
            )
            return None, []
        return launchers, sorted(names)

    def _share(self, keys: list) -> list:
        """This rank's share of a step's keys to compile first (rank r: every
        ``world``-th from r). The ranks build the same binaries, so compiling
        them all in one order put every rank on one FlyDSL cache lock a kernel
        at a time; shared out, they compile side by side and each rank then
        loads the rest from the disk cache."""
        if self._group is None:
            return keys
        rank = dist.get_rank(self._group)
        return keys[rank :: dist.get_world_size(self._group)]
