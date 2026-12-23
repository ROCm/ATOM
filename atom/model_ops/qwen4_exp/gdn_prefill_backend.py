# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Qwen3.8-Flash-Next's GDN prefill backend: the gfx950 Gluon chunk prefill
(`gdn_prefill_gluon_gfx950`), bound to each GDN layer as
`GatedDeltaNet.gdn_prefill_backend` by `Qwen4ExpMetadataBuilder`."""

import numpy as np

from atom.utils import envs

# The Gluon prefill's chunk length (`GDN_CHUNK_PREFILL_CHUNK_SIZE`).
_CHUNK = 64


class GluonGDNPrefill:
    """Runs a step's non-spec prefill rows through the Gluon chunk prefill.

    Its per-step plan (`plan`, in `gdn_metadata.prefill_backend_plan`) is the
    sequences' host 64-token chunk counts, so the walk is planned without
    reading the device. The walk stores no per-chunk `h`, so it declines
    (None; Triton runs) a step without a plan, one that publishes every
    chunk-boundary state, one whose interior checkpoint targets read that `h`
    instead of planned snapshots, and shapes `supports` rejects."""

    def __init__(self, kernels):
        self.kernels = kernels

    @staticmethod
    def plan(query_lens: np.ndarray) -> list[int]:
        return (-(-query_lens // _CHUNK)).tolist()

    def __call__(
        self, q, k, v, g, beta, ssm_state, cu_seqlens, gdn_metadata, h_snap, out
    ):
        seq_chunks = gdn_metadata.prefill_backend_plan
        if seq_chunks is None or gdn_metadata.keep_intermediate_states:
            return None
        ckpt = gdn_metadata.ssm_checkpoints
        if (
            ckpt is not None
            and "snap_idx" not in ckpt
            and any(ckpt.get("interior_host", (True,)))
        ):
            return None
        kernels = self.kernels
        if not kernels.supports(q, k, v):
            return None
        initial_state = ssm_state.index_select(
            0, gdn_metadata.non_spec_state_indices_in_i64
        )
        initial_state.masked_fill_(gdn_metadata.no_initial_state.view(-1, 1, 1, 1), 0)
        # The walk stores the planned interior snapshots K-last into `h_snap`,
        # read back through its transpose. End targets read the runtime slot,
        # so without interior targets the checkpoint copy reads no `h` (any
        # KV-strided tensor).
        snapshots = None
        if h_snap is not None:
            h_vk = h_snap.view(
                h_snap.shape[0], h_snap.shape[1], h_snap.shape[3], h_snap.shape[2]
            )
            snapshots = (ckpt["snap_idx"], gdn_metadata.ssm_chunk_offsets, h_vk)
            h = h_vk.transpose(-1, -2)
        else:
            h = ssm_state[:1]
        o, final_state = kernels.chunk_gated_delta_rule_gfx950(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            cu_seqlens,
            seq_chunks=seq_chunks,
            o=(
                None
                if out is None
                else out[: gdn_metadata.num_actual_tokens].unsqueeze(0)
            ),
            snapshots=snapshots,
        )
        return o, final_state, h


def select_gdn_prefill_backend():
    """`GluonGDNPrefill` where its switch, a prefill backend other than
    `triton` and the arch allow it, else None; resolved once per builder."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    from atom.model_ops.fla_ops.gdn_flydsl import backend

    if not (
        envs.ATOM_GDN_PREFILL_GLUON
        and backend("prefill") != "triton"
        and get_gfx_runtime() == "gfx950"
    ):
        return None
    from atom.model_ops.fla_ops import gdn_prefill_gluon_gfx950

    return GluonGDNPrefill(gdn_prefill_gluon_gfx950)
