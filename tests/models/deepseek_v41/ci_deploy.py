# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The CI deployment over the V4.1 fixture config: a deployment's ranks
(``DEPLOYS``) on the pool and context CI serves V4.1 with -- an FP8 KV pool,
the FP4 MFMA index plane, a 1M context, the config's DSpark taps and drafted
tokens -- and its target or DSpark draft plan, its scratch placed.

``m`` holds what a caller imported its own way (the CPU suite under
``aiter_stub.atom_without_aiter``): the build plan module (``bp``), the FP4
MFMA index layout (``fp4_mfma``) and the fixture config (``config``)."""

MAX_MODEL_LEN = 1 << 20
# a deployment's ranks: TP, or DP attention with the experts parallel on MegaMoE
DEPLOYS = {
    "tp4": {"tp": 4},
    "tp8": {"tp": 8},
    "dep8": {"tp": 1, "dp": 8, "ep_on": True, "mega": True},
}


def deploy(m, ranks: dict):
    """The CI deployment of ``ranks`` over the fixture."""
    return m.bp.Deploy(
        kv_fp8=True,
        index_fp4=True,
        index_layout=m.fp4_mfma,
        max_model_len=MAX_MODEL_LEN,
        aux_ids=tuple(m.config.dspark_target_layer_ids),
        num_speculative_tokens=m.config.dspark_block_size,
        **ranks,
    )


def plan(m, ranks: dict, draft: bool):
    """The deployment's target (or DSpark draft) plan."""
    of = m.bp.of_draft_config if draft else m.bp.of_target_config
    return of(m.config, deploy(m, ranks)).with_scratch_placed()
