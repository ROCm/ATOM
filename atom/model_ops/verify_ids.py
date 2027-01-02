# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A speculative verify from the ids a head picked itself (``verify_head``):
a step laid out as ``batch_size`` requests of ``num_tokens_per_req`` tokens
(``num_tokens_per_req - 1`` draft tokens then the bonus token), its output ids
[batch_size, num_tokens_per_req] and spec status [3, batch_size] (accepted
drafts, rejected drafts, the anchor row) as the rejection sampler lays them
out (``verify_kernels._verify_by_ids``), at fixed addresses a decode graph
records. A head's ids are greedy picks or, for a sampled token, samples
(``HeadTemperatureSampling``): exact match on them is the sampler's sample-and-match."""

from copy import copy
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from atom.model_ops.rejection_sampler import (
    _SYNTHETIC_RNG_BASE_SEED,
    _get_synthetic_cond_rates,
)
from atom.model_ops.verify_kernels import _verify_by_ids
from atom.sampling_params import SAMPLER_EPS
from atom.utils import envs


@triton.jit
def _verify_ids_kernel(
    out_ptr, spec_status_ptr, cu_ptr, input_ids_ptr, target_idx_ptr,
    bonus_idx_ptr, head_ids_ptr, cond_rates_ptr, launches_ptr, seed_base,
    num_spec_steps, next_ids_ptr, SP: tl.constexpr, SYNTHETIC: tl.constexpr,
):  # fmt: skip
    """Program ``req_idx``, request ``req_idx`` (``_verify_by_ids``); its last emitted
    token, the head's id at the anchor row, into ``next_ids_ptr`` too unless None.
    ``launches[0]``: the launch count every ``num_tokens`` shares (the same on every rank: each replays the same
    launches), the tag of the head's samples on this step's ids
    (``IdVerifiers.temperature_sampling``) and, ``SYNTHETIC``, of the uniforms (seeded
    ``seed_base`` + it); the launch's last program to arrive
    (``launches[1]``) then bumps it."""
    tag = tl.load(launches_ptr)
    anchor = _verify_by_ids(
        out_ptr, spec_status_ptr, cu_ptr, input_ids_ptr, target_idx_ptr,
        bonus_idx_ptr, head_ids_ptr, cond_rates_ptr, seed_base + tag,
        tl.program_id(0), num_spec_steps, SP=SP, SYNTHETIC=SYNTHETIC,
    )  # fmt: skip
    if next_ids_ptr is not None:
        last = tl.load(head_ids_ptr + anchor).to(tl.int32)
        tl.store(next_ids_ptr + tl.program_id(0), last)
    # every program read the count before its arrival
    if tl.atomic_add(launches_ptr + 1, 1) == tl.num_programs(0) - 1:
        tl.store(launches_ptr, tag + 1)
        tl.store(launches_ptr + 1, 0)


class VerifyOutput(NamedTuple):
    """A verify step's outputs as the rejection sampler lays them out."""

    # [batch_size, num_spec_steps + 1]: each request's accepted drafts, then
    # its correction or bonus token, then -1
    token_ids: torch.Tensor
    # [3, batch_size]: accepted drafts, rejected drafts, the anchor row
    spec_status: torch.Tensor
    # [batch_size]: each request's last emitted token (``ATOM_VERIFY_NEXT_IDS``);
    # None: the runner gathers it from ``token_ids``
    next_ids: torch.Tensor | None = None


HEAD_SAMPLING_SEED = 0x5EED_D4A3_0F1C_E5A7


class HeadTemperatureSampling(NamedTuple):
    """A verify head's sampling of its tokens' ids (the sampler's
    sample-and-match tokens), from the step's staged sampling: token
    ``token_idx`` of temperature T =
    ``temperatures[token_idx // num_tokens_per_req]`` > ``greedy_eps`` takes
    one sample of softmax(logits / T) (Gumbel-max) -- within its top-p
    (``top_ps[token_idx // num_tokens_per_req]``) where the head samples it --
    keyed by ``seed``, the step's ``tag`` (``launches[0]``, int64 on the
    device, the same on every TP rank), the token and the id; any other token
    its greedy id."""

    temperatures: torch.Tensor
    top_ps: torch.Tensor
    num_tokens_per_req: int
    tag: torch.Tensor
    seed: int
    greedy_eps: float


class IdVerifier:
    """The verify of a step of ``batch_size`` requests of
    ``num_tokens_per_req`` tokens each from its head's ids, its tokens' layout
    and outputs at fixed addresses (a captured graph replays them):
    ``launch(head_ids, input_ids)`` -> ``VerifyOutput``. ``cond_rates``
    (forced acceptance: the positions' conditional rates,
    ``rejection_sampler._get_synthetic_cond_rates``): its uniforms seeded from
    ``seed_base`` and ``launches`` (int64 [2] on the device:
    ``_verify_ids_kernel``'s), the launch count every ``num_tokens`` shares;
    without them the layout alone (a verify launched elsewhere: hi's
    post-verify)."""

    def __init__(
        self, batch_size: int, num_tokens_per_req: int, device, cond_rates=None,
        seed_base: int = 0, launches: torch.Tensor | None = None,
    ):  # fmt: skip
        i32 = {"dtype": torch.int32, "device": device}
        num_spec_steps = num_tokens_per_req - 1
        self.batch_size, self.num_tokens_per_req = batch_size, num_tokens_per_req
        self.cond_rates, self.seed_base, self.launches = cond_rates, seed_base, launches
        self.out = torch.zeros(batch_size, num_tokens_per_req, **i32)
        self.spec_status = torch.zeros(3, batch_size, **i32)
        self.next_ids = (
            torch.zeros(batch_size, **i32) if envs.ATOM_VERIFY_NEXT_IDS else None
        )
        self.cu = torch.arange(1, batch_size + 1, **i32) * num_spec_steps
        indices = torch.arange(batch_size * num_tokens_per_req, device=device).view(
            batch_size, num_tokens_per_req
        )
        self.target = indices[:, :-1].contiguous().view(-1)
        self.bonus = indices[:, -1].contiguous()

    def prefix(self, batch_size: int) -> "IdVerifier":
        """Contiguous views over the widest prepared verifier. Index prefixes
        agree because every request has the same slot count. Mutable output
        and status storage overlaps across widths. Its consumers must finish
        reading before the next verify writes it."""
        assert 0 < batch_size <= self.batch_size
        view = copy(self)
        view.batch_size = batch_size
        view.out = self.out[:batch_size]
        view.spec_status = self.spec_status.view(-1)[: 3 * batch_size].view(
            3, batch_size
        )
        if self.next_ids is not None:
            view.next_ids = self.next_ids[:batch_size]
        view.cu = self.cu[:batch_size]
        view.target = self.target[: batch_size * (self.num_tokens_per_req - 1)]
        view.bonus = self.bonus[:batch_size]
        return view

    def launch(self, head_ids: torch.Tensor, input_ids: torch.Tensor) -> VerifyOutput:
        synthetic = self.cond_rates is not None
        _verify_ids_kernel[(self.batch_size,)](
            self.out, self.spec_status, self.cu, input_ids, self.target,
            self.bonus, head_ids, self.cond_rates if synthetic else head_ids,
            self.launches, self.seed_base, self.num_tokens_per_req - 1, self.next_ids,
            SP=triton.next_power_of_2(self.num_tokens_per_req),
            SYNTHETIC=synthetic, num_warps=1,
        )  # fmt: skip
        return VerifyOutput(self.out, self.spec_status, self.next_ids)


class IdVerifiers:
    """A head's verifies from its ids, an ``IdVerifier`` a ``num_tokens`` it
    serves (whole requests of ``num_tokens_per_req`` tokens), made eagerly
    before a graph captures it. ``synthetic_rates`` (forced acceptance, the
    speculative config's): their conditional rates and one launch count every
    ``num_tokens`` shares, seeded as the rejection sampler's. ``temperatures``
    / ``top_ps``: the step's per-request sampling on the device (callables:
    the runner's staging buffers), that a head samples its tokens' ids by
    (``temperature_sampling``)."""

    def __init__(
        self, num_tokens_per_req: int, device, synthetic_rates, temperatures, top_ps
    ):
        self.num_tokens_per_req, self.device = num_tokens_per_req, device
        self.temperatures, self.top_ps = temperatures, top_ps
        self.cond_rates = (
            None
            if synthetic_rates is None
            else _get_synthetic_cond_rates(tuple(synthetic_rates), device)
        )
        # the launch count, then its programs' arrivals (``_verify_ids_kernel``)
        self.launches = torch.zeros(2, dtype=torch.int64, device=device)
        self.verifiers_by_num_tokens = {}

    @classmethod
    def from_spec(cls, spec, device, temperatures, top_ps) -> "IdVerifiers":
        """The verifies of ``spec``'s steps (``SpeculativeConfig``): a request
        of its drafts and the bonus token, its forced acceptance if any."""
        return cls(
            spec.num_speculative_tokens + 1, device,
            spec.synthetic_acceptance_rates, temperatures, top_ps,
        )  # fmt: skip

    def temperature_sampling(self) -> HeadTemperatureSampling:
        """What a head samples its ids by (``HeadTemperatureSampling``)."""
        return HeadTemperatureSampling(
            self.temperatures(), self.top_ps(), self.num_tokens_per_req,
            self.launches, HEAD_SAMPLING_SEED, SAMPLER_EPS,
        )  # fmt: skip

    def serves(self, num_tokens: int) -> bool:
        return num_tokens % self.num_tokens_per_req == 0

    def prepare(self, max_num_tokens: int) -> None:
        """Bind missing full-request widths as prefix views before capture.
        Existing verifiers keep their captured addresses."""
        stride = self.num_tokens_per_req
        requests = max_num_tokens // stride
        if requests:
            full = self.of(requests * stride)
            for batch_size in range(1, requests):
                width = batch_size * stride
                if width not in self.verifiers_by_num_tokens:
                    self.verifiers_by_num_tokens[width] = full.prefix(batch_size)

    def of(self, num_tokens: int) -> IdVerifier:
        """The verifier of a step of ``num_tokens`` tokens (``serves``), made
        on its first call."""
        verifier = self.verifiers_by_num_tokens.get(num_tokens)
        if verifier is None:
            verifier = self.verifiers_by_num_tokens[num_tokens] = IdVerifier(
                num_tokens // self.num_tokens_per_req, self.num_tokens_per_req,
                self.device, self.cond_rates, _SYNTHETIC_RNG_BASE_SEED,
                self.launches,
            )  # fmt: skip
        return verifier
