# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An offline LLMEngine raises the open-file soft limit before it starts any
engine process, so that every rank inherits the raised limit (the API server
does the same at its start). No engine is started: the config step stops the
constructor once the limit has been read."""

import resource

import pytest

from atom.model_engine import llm_engine


class _Stop(Exception):
    pass


@pytest.fixture
def low_soft_limit():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    low = min(1024, hard)
    resource.setrlimit(resource.RLIMIT_NOFILE, (low, hard))
    try:
        yield low, hard
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_llm_engine_raises_soft_nofile_before_config(monkeypatch, low_soft_limit):
    low, hard = low_soft_limit
    if hard != resource.RLIM_INFINITY and hard <= low:
        pytest.skip("the hard open-file limit leaves no room to raise the soft one")
    seen = []

    def prepare_config(model, tokenizer=None, **kwargs):
        seen.append(resource.getrlimit(resource.RLIMIT_NOFILE)[0])
        raise _Stop

    monkeypatch.setattr(llm_engine, "prepare_config", prepare_config)
    with pytest.raises(_Stop):
        llm_engine.LLMEngine("no-model")
    want = 65535 if hard == resource.RLIM_INFINITY else min(65535, hard)
    assert seen == [want]
