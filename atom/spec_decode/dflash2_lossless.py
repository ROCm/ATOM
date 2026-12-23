# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Lossless sparse-q runtime state for native DFlash2."""

import logging
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from atom.distributed.pcp_utils import get_pcp_world_size
from atom.model_ops.sampler import AITER_TOPK_TOPP_AVAILABLE
from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore
from atom.models.dflash2.selector import DFlash2SamplingBinding
from atom.spec_decode.draft_q_slots import DraftQSlots
from atom.spec_decode.draft_q_staging import DraftQStaging
from atom.spec_decode.dspark_lossless import DSparkLossless, _sampling_buffer
from atom.utils import CpuGpuBuffer, envs

_Q_SLOT_OVERSUBSCRIBE = 2
logger = logging.getLogger("atom")


@runtime_checkable
class DFlash2LosslessModel(Protocol):
    """Structural capability required by the DFlash2 sparse-q runtime."""

    supports_dflash2_lossless: bool
    candidate_selector: object

    def bind_dflash2_sampling(self, binding: DFlash2SamplingBinding) -> None: ...


class DFlash2Lossless(DSparkLossless):
    """DFlash2's selector state over DSpark's request-keyed q lifecycle."""

    @classmethod
    def arm(cls, drafter):
        if not envs.ATOM_SPEC_LOSSLESS_SAMPLING:
            return None
        if not drafter.model.supports_dflash2_lossless:
            raise AssertionError(
                "DFlash2Lossless requires the native DFlash2 lossless capability"
            )
        if drafter.draft_tokens_per_seq != drafter.mtp_k:
            raise ValueError("DFlash2 lossless sampling requires the full draft width")
        if not AITER_TOPK_TOPP_AVAILABLE:
            raise ValueError(
                "DFlash2 lossless sampling requires aiter top-k/top-p verification"
            )
        if drafter.config.pipeline_parallel_size > 1:
            raise ValueError("DFlash2 lossless sampling does not support PP")
        if get_pcp_world_size() > 1:
            raise ValueError("DFlash2 lossless sampling does not support PCP")
        if drafter.config.enable_mixed_prefill_decode:
            raise ValueError(
                "DFlash2 lossless sampling does not support mixed prefill/decode"
            )
        if envs.ATOM_ENABLE_RELAXED_MTP:
            raise ValueError(
                "DFlash2 lossless sampling and ATOM_ENABLE_RELAXED_MTP are "
                "mutually exclusive"
            )
        if drafter.speculative_config.synthetic_acceptance_rates is not None:
            raise ValueError(
                "DFlash2 lossless sampling and synthetic acceptance are "
                "mutually exclusive"
            )
        return cls(drafter)

    def __init__(self, drafter):
        max_bs = drafter.config.max_num_seqs
        width = drafter.draft_tokens_per_seq
        top_k = int(drafter.model.candidate_selector.top_k)
        device = drafter.device
        q_slots = _Q_SLOT_OVERSUBSCRIBE * max_bs
        # The tail is a fixed graph sink: rows with q_row_base=-1 still execute
        # the publication stores but can never overwrite request-owned q.
        self.q_store = SparseQStore.allocate((q_slots + max_bs) * width, top_k, device)
        self.seed = _sampling_buffer(1, device)
        self.q_row_base = _sampling_buffer(max_bs, device, idle=-1)
        self.verify_q_row_base = _sampling_buffer(max_bs, device, idle=-1)
        self.verify_noise_stream_ids = _sampling_buffer(
            max_bs, device, dtype=torch.int64
        )
        self.request_seeds = CpuGpuBuffer(
            max_bs,
            dtype=torch.int64,
            device=device,
            pin_memory=torch.device(device).type != "cpu",
            publication_group="sampling",
        )
        # DSpark's race draft never arms here (`bind_target` binds DFlash2's
        # own selector), but the inherited `stage` publishes its row bases
        # and `clear_destinations` / `after_ratio_verify` read its state.
        self.race_row_base = _sampling_buffer(max_bs, device, idle=-1)
        self.verify_race_row_base = _sampling_buffer(max_bs, device, idle=-1)
        self.race_work = None
        self.race_verify_work = None
        self.race_tp = None
        drafter.metadata_buffers.update(
            {
                "draft_seed": self.seed,
                "draft_q_row_base": self.q_row_base,
                "draft_verify_q_row_base": self.verify_q_row_base,
                "draft_verify_noise_stream_ids": self.verify_noise_stream_ids,
                "draft_race_row_base": self.race_row_base,
                "draft_verify_race_row_base": self.verify_race_row_base,
                "dflash_request_seeds": self.request_seeds,
            }
        )
        self.block_verify = False
        self.staging = DraftQStaging(
            DraftQSlots(q_slots, width),
            seed=self.seed.np,
            q_row_base=self.q_row_base.np,
            verify_q_row_base=self.verify_q_row_base.np,
        )
        self.binding = DFlash2SamplingBinding.allocate(
            batch=max_bs,
            length=width,
            top_k=top_k,
            device=device,
        )
        self._logged_ratio_verify = False

    def bind_target(self, forward_vars, drafter) -> None:
        self.binding.temperatures = forward_vars["temperatures"].gpu
        self.binding.seeds = self.request_seeds.gpu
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
        # Request identity alone selects the request's proposal stream. The
        # draw-counter position and candidate token id form the Philox counter
        # in dflash2_selector, so unrelated/dummy staging epochs must not
        # perturb this value. `self.seed` remains the ratio verifier's per-
        # forward accept/residual stream and is deliberately not folded in.
        request_ids = np.asarray(batch.req_ids[:bs], dtype=np.int64)
        self.request_seeds.np[:bs] = request_ids
        group.set_counts({"dflash_request_seeds": bs or None})

    def verify_inputs(self, *args, **kwargs):
        if not self._logged_ratio_verify:
            logger.info("DFlash2 sparse-q ratio verification active")
            self._logged_ratio_verify = True
        return super().verify_inputs(*args, **kwargs)
