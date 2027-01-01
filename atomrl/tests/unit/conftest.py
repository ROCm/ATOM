# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared fixtures for the AtomRL unit tests."""

from __future__ import annotations

import os

import pytest

_SCORING_ENV = ("ATOMRL_CONSISTENT", "ATOMRL_TRAIN_VOCAB_MASK")


@pytest.fixture(autouse=True)
def _restore_sampled_logprob_scoring_env():
    """Undo what a test's trainer setup wrote to the process environment.

    ``configure_sampled_logprob_vocab`` exports ``ATOMRL_TRAIN_VOCAB_MASK`` and
    the scoring path caches it, so a test that builds a trainer would otherwise
    change how every later test in the process scores log-probs.
    """
    saved = {name: os.environ.get(name) for name in _SCORING_ENV}
    yield
    changed = False
    for name, value in saved.items():
        if os.environ.get(name) != value:
            changed = True
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    if changed:
        from atomrl.engine.training.packing import reset_env_cache

        reset_env_cache()
