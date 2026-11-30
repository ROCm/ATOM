# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""What a rollout weight sync needs from the single-launch step, installed on the runner from here (no public file
carries it): ``install_rollout_hooks`` shadows two methods of the ModelRunner instance.

* ``_relayout_rewritten_experts`` (``WeightUpdaterMixin._complete_sync``'s first step, every complete sync) also
  rebuilds the step's derived weights (``derived.refresh_derived_weights``), before the KV clear and before serving
  resumes. A sync rewrites the parameters in place; the step holds relayouts / dtype copies of them
  (``derived.Derived``) and ``process_weights_after_loading`` cannot be rerun (``_finalize_expert_weight_sync``).
* ``clear_kv_cache``: the RLHF runner's own zeroes ``runner.kv_cache``, which V4.1 never takes (the builder allocates
  its own pool, ``PagedAttentionCache``), so a sync's KV clear raised AttributeError. This zeroes every allocation of
  that pool and the runner's shared paged pool if it has one.
"""

import torch

from atom.models.deepseek_v41.mono.gfx1250 import derived


def clear_kv_cache(builder) -> bool:
    """Zero every allocation of ``builder``'s pool (``PagedAttentionCache.allocations``) and the runner's shared paged
    pool if it has one. In inference mode: an allocation made inside it is an inference tensor."""
    with torch.inference_mode():
        for buf in builder.cache.allocations:
            buf.zero_()
        shared = getattr(builder.model_runner, "kv_cache", None)
        if shared is not None:
            shared.zero_()
    if builder.cache.backing.is_cuda:
        torch.cuda.synchronize(builder.cache.backing.device)
    return True


def install_rollout_hooks(builder) -> bool:
    """Shadow the two methods on ``builder.model_runner``; False (nothing changed) for a runner without the weight
    updater's ``_relayout_rewritten_experts``."""
    runner = builder.model_runner
    relayout = getattr(runner, "_relayout_rewritten_experts", None)
    if relayout is None:
        return False

    def relayout_and_refresh() -> None:
        relayout()
        derived.refresh_derived_weights()

    runner._relayout_rewritten_experts = relayout_and_refresh
    runner.clear_kv_cache = lambda: clear_kv_cache(builder)
    return True
