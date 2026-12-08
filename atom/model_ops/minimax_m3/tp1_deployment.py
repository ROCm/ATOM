# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Whether a launch is a MiniMax-M3 TP1 P/D prefill producer, the switch of
``tp1_prefill``'s path, from the config alone. The weight cache key asks it in a
launch's main process (``models.registry.weight_cache_key_factors``), so this module imports neither aiter nor Triton / Gluon
(``tp1_prefill`` does at import; preload.py keeps the GPU runtime out of that
process)."""

from atom.utils import envs


def deployment(atom_config) -> bool:
    """The switch is on for a MiniMax-M3 TP1 P/D prefill producer."""
    from atom.config import _is_minimax_m3_config
    from atom.kv_transfer.disaggregation.pd_producer import pd_producer_configured

    return (
        bool(envs.ATOM_M3_TP1_PREFILL)
        and atom_config.tensor_parallel_size == 1
        and _is_minimax_m3_config(atom_config.hf_config)
        and pd_producer_configured(atom_config)
    )


def weight_cache_key_factors(atom_config) -> dict:
    """MiniMax-M3's weight-cache key factors. On, the path keeps a preshuffled
    copy of its linears' weight scales (MiniMaxM3DecoderLayer.
    process_weights_after_loading). The switch, not ``path_enabled``: that asks
    the GPU; a daemon and its servers share the node's GPU and Triton."""
    return {"tp1_prefill": deployment(atom_config)}
