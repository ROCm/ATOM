# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Lossless sparse-q runtime state for native DFlash2."""

import logging
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore
from atom.model_ops.spec_sampling.verify.ratio_verify import RatioVerifySpec
from atom.models.dflash2.selector import DFlash2SamplingBinding
from atom.spec_decode.dspark_lossless import (
    DSparkLossless,
    _sampling_buffer,
    engine_lossless_unsupported_reason,
)
from atom.utils import envs

logger = logging.getLogger("atom")


@runtime_checkable
class DFlash2LosslessModel(Protocol):
    """Structural capability required by the DFlash2 sparse-q runtime."""

    supports_lossless_draft: bool
    supports_dflash2_lossless: bool
    candidate_selector: object

    def bind_dflash2_sampling(self, binding: DFlash2SamplingBinding) -> None: ...


class DFlash2Lossless(DSparkLossless):
    """DFlash2's selector state over DSpark's request-keyed q lifecycle."""

    @classmethod
    def arm(cls, drafter):
        """`DSparkLossless.arm` over the engine's checks alone
        (`engine_lossless_unsupported_reason`): where the engine cannot run
        the sampled draft, a warning and the greedy pair, which DFlash2's
        draft runs unbound (`DFlash2Model.head_and_sample`). Refuses to start
        under forced acceptance, which admits DFlash2's requests greedy
        (`SpeculativeConfig.synthetic_forces_greedy`), and with relaxed MTP."""
        if not envs.ATOM_SPEC_LOSSLESS_SAMPLING:
            return None
        if not drafter.model.supports_dflash2_lossless:
            raise AssertionError(
                "DFlash2Lossless requires the native DFlash2 lossless capability"
            )
        if drafter.speculative_config.synthetic_acceptance_rates is not None:
            raise ValueError(
                "DFlash2 lossless sampling and synthetic acceptance are "
                "mutually exclusive"
            )
        return super().arm(drafter)

    @staticmethod
    def unsupported_reason(drafter) -> str | None:
        # No Markov head: the selector samples on any engine that verifies.
        return engine_lossless_unsupported_reason(drafter)

    @staticmethod
    def _q_store(drafter, num_q_slots: int) -> SparseQStore:
        """The selector's q store: its top-k candidates a row. The tail of
        `max_num_seqs` blocks is a fixed graph sink: rows with q_row_base=-1
        still execute the publication stores but can never overwrite
        request-owned q."""
        num_q_blocks = num_q_slots + drafter.config.max_num_seqs
        return SparseQStore.allocate(
            num_q_blocks * drafter.draft_tokens_per_seq,
            int(drafter.model.candidate_selector.top_k),
            drafter.device,
        )

    def __init__(self, drafter):
        super().__init__(drafter)
        max_bs = drafter.config.max_num_seqs
        # Each request's proposal noise stream: its id, the Philox counter's
        # high part (`DFLASH2_DRAW_SEED` is the key).
        self.noise_stream_ids = _sampling_buffer(
            max_bs, drafter.device, dtype=torch.int64
        )
        drafter.metadata_buffers["draft_noise_stream_ids"] = self.noise_stream_ids
        self.binding = DFlash2SamplingBinding.allocate(
            batch=max_bs,
            length=drafter.draft_tokens_per_seq,
            top_k=int(drafter.model.candidate_selector.top_k),
            device=drafter.device,
        )
        self._logged_ratio_verify = False

    def bind_target(self, forward_vars, drafter) -> None:
        # The selector's q rows are verified token by token. Each rank samples
        # its own gathered candidates, not shown to agree, so the verified ids
        # are broadcast. `arm` refused forced acceptance, and the race draft is
        # DSpark's alone.
        self.ratio_spec = RatioVerifySpec(block=False, ids_agree=False)
        self.binding.temperatures = forward_vars["temperatures"].gpu
        self.binding.noise_stream_ids = self.noise_stream_ids.gpu
        self.binding.bind_sparse_q(self.q_store, self.q_row_base.gpu)
        drafter.model.bind_dflash2_sampling(self.binding)

    def stage(
        self,
        batch,
        bs: int,
        group,
        *,
        drafts_verifiable: bool,
        verifies: bool,
        running_bs: int,
    ) -> None:
        super().stage(
            batch,
            bs,
            group,
            drafts_verifiable=drafts_verifiable,
            verifies=verifies,
            running_bs=running_bs,
        )
        # Request identity alone selects the request's proposal noise stream;
        # with the draw-counter position and candidate token id it forms the
        # Philox counter in `atom.models.dflash2.selector`, so unrelated or
        # dummy staging epochs must not perturb it. `self.seed` remains the
        # ratio verifier's per-forward accept/residual stream and is
        # deliberately not folded in.
        request_ids = np.asarray(batch.req_ids[:bs], dtype=np.int64)
        self.noise_stream_ids.np[:bs] = request_ids
        group.set_counts({"draft_noise_stream_ids": bs or None})

    def verify_inputs(self, *args, **kwargs):
        if not self._logged_ratio_verify:
            logger.info("DFlash2 sparse-q ratio verification active")
            self._logged_ratio_verify = True
        return super().verify_inputs(*args, **kwargs)
