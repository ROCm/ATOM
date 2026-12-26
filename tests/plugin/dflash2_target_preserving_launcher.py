# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Test-only vLLM launcher for target-preserving forced acceptance.

Synthetic acceptance normally commits arbitrary draft tokens, so it cannot
serve as a state-correctness oracle. This probe leaves the synthetic accept
mask intact but replaces its draft IDs with the target's greedy IDs before the
rejection sampler runs. Forced lengths still exercise commit/rollback paths,
while committed output remains the target's exact greedy sequence.
"""

from __future__ import annotations

import functools


def target_preserving_rejection_sample(
    original,
    draft_token_ids,
    num_draft_tokens,
    max_spec_len,
    cu_num_draft_tokens,
    draft_probs,
    target_logits,
    bonus_token_ids,
    sampling_metadata,
    *,
    synthetic_mode=False,
    **kwargs,
):
    replacement = draft_token_ids
    if synthetic_mode:
        target_ids = target_logits.argmax(dim=-1).to(draft_token_ids.dtype)
        replacement = target_ids[: draft_token_ids.numel()].clone()
    return original(
        replacement,
        num_draft_tokens,
        max_spec_len,
        cu_num_draft_tokens,
        draft_probs,
        target_logits,
        bonus_token_ids,
        sampling_metadata,
        synthetic_mode=synthetic_mode,
        **kwargs,
    )


def main() -> None:
    from vllm.entrypoints.cli.main import main as vllm_main
    from vllm.v1.sample import rejection_sampler

    original = rejection_sampler.rejection_sample
    rejection_sampler.rejection_sample = functools.partial(
        target_preserving_rejection_sample, original
    )
    vllm_main()


if __name__ == "__main__":
    main()
