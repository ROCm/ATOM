# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The purposes keying a lossless step's Philox draws (key (step, purpose)),
one each: the drafts' noise (top-n and race, key (step, 0)), the ratio
verify's accept and residual uniforms (`philox_uniform`) and the race
verify's accept coins and residual races. `tests/gpu/test_race_verify_noise_ids.py`
checks the race verify's words at their key and counter."""

from atom.model_ops.spec_sampling.verify import (
    chain_speculative_sampling_from_renorm as chain,
)
from atom.model_ops.spec_sampling.verify import race_verify


def test_every_philox_consumer_of_a_step_has_its_own_key():
    purposes = [
        0,
        chain.ACCEPT_TEST_PURPOSE,
        chain.RESIDUAL_SAMPLE_PURPOSE,
        race_verify.ACCEPT_PURPOSE,
        race_verify.RESIDUAL_PURPOSE,
    ]
    assert len(set(purposes)) == len(purposes), purposes
