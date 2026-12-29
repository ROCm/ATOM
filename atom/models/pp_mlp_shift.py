# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_PP_MLP_SHIFT``: pipeline stage borders inside a layer.

A border between two stages lies between two layers (`get_pp_indices`), and a layer is
a coarse unit: on Kimi-K3.1 PP8 the MoE half of one takes 10 of a stage's 290 ms a pass
and 15 GiB of weights. The switch has one entry for each border, 0 or 1. At a 1 the MLP
half of the last layer in front of the border runs on the stage behind it.

The attention half stays where `get_pp_indices` puts it. KV, index and recurrent state,
their transfer, the offload tier's keys and the head's bookkeeping follow the attention
layers, so none of them knows of the switch.

The hand-over between stages stays as well. A stage hands on the residual stream, and
between a layer's attention and its MLP that is the prefix with the attention's output
added.
"""

import logging
import os
from itertools import pairwise

from atom.models.utils import get_pp_indices
from atom.plugin.prepare import is_plugin_mode
from atom.utils import envs

logger = logging.getLogger("atom")


def _attention_borders(num_hidden_layers: int, pp_size: int) -> list[int]:
    """Each stage's first attention layer, then the layer count."""
    starts = [get_pp_indices(num_hidden_layers, r, pp_size)[0] for r in range(pp_size)]
    return [*starts, num_hidden_layers]


def _mlp_borders(num_hidden_layers: int, pp_size: int) -> list[int]:
    """Each stage's first MLP layer under the switch, then the layer count."""
    value = envs.ATOM_PP_MLP_SHIFT
    shifts = value.split(",")
    if len(shifts) != pp_size - 1 or not set(shifts) <= {"0", "1"}:
        raise ValueError(
            f"ATOM_PP_MLP_SHIFT={value!r}: expected {pp_size - 1} comma-separated "
            f"entries of 0 or 1, one for each border between {pp_size} pipeline stages"
        )
    borders = _attention_borders(num_hidden_layers, pp_size)
    for pp_rank, (start, end) in enumerate(pairwise(borders)):
        if start == end:
            raise ValueError(
                f"ATOM_PP_MLP_SHIFT={value!r}: pipeline stage {pp_rank} has no layer, "
                "so its borders have none to cut"
            )
    for border, shift in enumerate(shifts, 1):
        borders[border] -= int(shift)
    return borders


def pp_mlp_layers(num_hidden_layers: int) -> range:
    """The layers whose MLP half this pipeline stage runs under the switch.
    `get_pp_indices` gives those whose attention half it runs."""
    from aiter.dist.parallel_state import get_pp_group

    if is_plugin_mode():
        raise ValueError("ATOM_PP_MLP_SHIFT is for ATOM's own server only")
    pp = get_pp_group()
    rank, size = pp.rank_in_group, pp.world_size
    start, end = get_pp_indices(num_hidden_layers, rank, size)
    layers = range(*_mlp_borders(num_hidden_layers, size)[rank : rank + 2])
    logger.info(
        "PP stage %d/%d runs the attention of layers %d-%d and the MLP of %s "
        "(ATOM_PP_MLP_SHIFT=%s)",
        rank,
        size,
        start,
        end - 1,
        f"layers {layers[0]}-{layers[-1]}" if layers else "none",
        envs.ATOM_PP_MLP_SHIFT,
    )
    return layers


def check_pp_mlp_shift(config) -> None:
    """Refuse the switch where a border cannot lie inside a layer, before any weight is
    read; where it can, log what each stage gets."""
    from atom.models.registry import pp_mlp_shift_architectures

    value, pp_size = envs.ATOM_PP_MLP_SHIFT, config.pipeline_parallel_size
    architectures = getattr(config.hf_config, "architectures", None) or ()
    # A layer on a TP group reduces its attention's partial sum in its MoE half, and
    # nobody has run half a layer under the other splits of a stage.
    sizes = {
        "tensor_parallel_size": config.tensor_parallel_size,
        "prefill_context_parallel_size": config.prefill_context_parallel_size,
        "decode_context_parallel_size": config.decode_context_parallel_size,
        "sequence_parallel_size": config.sequence_parallel_size,
        "data_parallel_size": config.parallel_config.data_parallel_size,
    }
    split = ", ".join(f"{name}={size}" for name, size in sizes.items() if size != 1)
    reason = None
    if pp_size <= 1:
        reason = "pipeline_parallel_size is 1, there is no border between stages"
    elif not any(a in pp_mlp_shift_architectures for a in architectures):
        reason = (
            f"{', '.join(architectures) or 'this model'} cannot build half a layer, "
            f"only {', '.join(sorted(pp_mlp_shift_architectures))} can"
        )
    elif split:
        reason = f"it needs one GPU a pipeline stage, not {split}"
    elif not config.enforce_eager:
        reason = (
            "it needs --enforce-eager, pipeline stages replay no recorded graph "
            "(but the prefill graphs of ATOM_PP_PREFILL_GRAPHS)"
        )
    if reason is not None:
        raise ValueError(f"ATOM_PP_MLP_SHIFT={value!r}: {reason}")

    num_hidden_layers = config.hf_config.num_hidden_layers
    attention, mlp = (
        [end - start for start, end in pairwise(borders(num_hidden_layers, pp_size))]
        for borders in (_attention_borders, _mlp_borders)
    )
    logger.info(
        "ATOM_PP_MLP_SHIFT=%s: half layers a stage %s (attention %s, MLP %s)",
        value,
        *(
            ",".join(map(str, counts))
            for counts in (map(sum, zip(attention, mlp)), attention, mlp)
        ),
    )


def compile_cache_factor() -> tuple:
    """What a compiled stage depends on beside its config: which halves it runs."""
    return (
        "pp_mlp_shift",
        envs.ATOM_PP_MLP_SHIFT,
        os.getenv("VLLM_PP_LAYER_PARTITION"),
    )
