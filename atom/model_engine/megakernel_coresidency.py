# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""aiter's MegaMoE megakernel and the GPU work that may not run beside it.

``AITER_MEGAKERNEL=1`` lets aiter's EP MegaMoE run a decode step's MoE layer as
one persistent kernel whose grid is every CU's worth of CTAs, all of them
resident at once: aiter ``aiter/ops/flydsl/kernels/mega_moe_gfx1250/megakernel/
__init__.py:12`` ("an all-resident grid") and ``:50-53`` ("No other kernel may
hold CUs while it runs; a wait traps after TIMEOUT_S"). Its dispatch splits the
routes over every wave statically (``megakernel/dispatch_slots.py:88``), so a
CTA that cannot become resident -- because another kernel holds part of its CU
-- leaves its routes unsent. The resident CTAs then spin on the plan and the
source flags without releasing their CUs, and every peer's kernel spins on this
rank's flags.

The DP engine core's RCCL state vote (``ATOM_DP_STATE_SYNC_BACKEND=rccl``) is
such a kernel: an all_reduce over the DP engine cores, launched by the engine
core's own process on its rank's first GPU
(``DPEngineCoreProc._init_state_rccl_group``). With deferred output a forward's
RPC returns while that forward still runs (``TokenIDProcessor`` returns the
previous step's tokens), so the next round's vote lands beside that forward's
megakernel launches. The vote waits for peers whose megakernels wait for this
rank's, and every rank spins until the kernel's 120 s trap (12-14 DEP8 D-only:
every rank's first decode step, ``design/mk7345_m31_local_1214.md`` sections
6.5 and 8).

So with the megakernel on and the vote on RCCL:

- busy rounds take no vote of their own: ``ATOM_DP_STATE_VOTE_PIGGYBACK=1`` (the
  flags ride the forward's DP metadata gather, which the model runner queues
  after the last step's cross-rank work and waits for before it launches the
  next forward, ``ubatching._device_all_gather``) with
  ``ATOM_DP_STATE_VOTE_PIGGYBACK_MAX_ROUNDS=0`` (no explicit vote every N busy
  rounds);
- every explicit vote that follows a launched forward -- the idle, hold,
  shutdown and utility-command rounds, and the first round after busy -> idle,
  whose forward was launched one round earlier -- first waits until that
  forward finished on the GPU (``DPEngineCoreProc._wait_launched_forward`` ->
  ``ModelRunner.wait_launched_steps``), so the vote's kernel never shares the
  GPU with the megakernel's grid.

``check_vote_coresidency`` refuses, at engine-core start, a configuration that
cannot give both: a capability check, not a fallback. A gloo vote launches no
GPU kernel and needs neither.

Not covered here (outside ATOM's process tree): a P/D decode node's UMBP
service launches its own fabric copy kernels on the D GPUs. They wait on no
peer, so they delay the megakernel's grid rather than deadlock it; that is for
a P/D run with the megakernel to confirm.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

#: The values aiter's ``megakernel.config.read_megakernel`` reads as on.
_MEGAKERNEL_ON = ("1", "true", "True")


class MegakernelCoresidencyError(ValueError):
    """The megakernel is on with an RCCL state vote that could run beside it."""


def megakernel_requested(environ: Mapping[str, str] | None = None) -> bool:
    """``AITER_MEGAKERNEL`` as aiter reads it (``read_megakernel``): whether
    aiter's EP MegaMoE may take its decode steps on the megakernel. The engine
    core has no MegaMoE of its own to ask, and the env is the one switch aiter
    itself consults."""
    env = os.environ if environ is None else environ
    return env.get("AITER_MEGAKERNEL", "0").strip() in _MEGAKERNEL_ON


def check_vote_coresidency(
    *,
    megakernel: bool,
    state_backend: str,
    piggyback: bool,
    max_rounds: int,
) -> bool:
    """Whether this engine core's explicit state votes must wait for the
    forward its last round launched (``_wait_launched_forward``): True with the
    megakernel on and the vote on RCCL.

    Raises ``MegakernelCoresidencyError`` when that combination would still put
    a vote kernel beside a running forward on busy rounds: without
    ``ATOM_DP_STATE_VOTE_PIGGYBACK=1`` every busy round votes, and a positive
    ``ATOM_DP_STATE_VOTE_PIGGYBACK_MAX_ROUNDS`` makes every N-th busy round
    vote (0 is no bound: ``busy_loop`` takes the forward's vote whenever
    ``_vote_pb_max_rounds == 0``). Waiting for the forward on every busy round
    would serialize the engine core with the GPU, so those are refused rather
    than slowed down."""
    if not megakernel or state_backend != "rccl":
        return False
    missing = []
    if not piggyback:
        missing.append("ATOM_DP_STATE_VOTE_PIGGYBACK=1")
    if max_rounds != 0:
        missing.append(f"ATOM_DP_STATE_VOTE_PIGGYBACK_MAX_ROUNDS=0 (got {max_rounds})")
    if missing:
        raise MegakernelCoresidencyError(
            "AITER_MEGAKERNEL=1 with ATOM_DP_STATE_SYNC_BACKEND=rccl needs "
            + " and ".join(missing)
            + ": aiter's megakernel is an all-resident grid that no other "
            "kernel may share the GPU with (aiter mega_moe_gfx1250/megakernel/"
            "__init__.py:12, :50-53), and the engine core's RCCL state vote is "
            "a kernel on the same GPU that a busy round would launch beside the "
            "forward still running (deferred output). Set both, or vote over "
            "gloo (ATOM_DP_STATE_SYNC_BACKEND=gloo), or turn the megakernel off."
        )
    return True
