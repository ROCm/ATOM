# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Sampling a request leaves out comes from the model's generation_config."""

from types import SimpleNamespace as NS

import pytest

from atom.entrypoints.openai import api_server
from atom.entrypoints.openai.protocol import ChatCompletionRequest, CompletionRequest

MODEL = NS(temperature=0.6, top_k=20, top_p=0.95)


def sampled(monkeypatch, model, request):
    monkeypatch.setattr(
        api_server, "_get_engine_config", lambda: model and NS(generation_config=model)
    )
    params = api_server.request_sampling_params(request)
    return params.temperature, params.top_k, params.top_p


@pytest.mark.parametrize("kind", [ChatCompletionRequest, CompletionRequest])
@pytest.mark.parametrize(
    "given, expected",
    [
        ({}, (0.6, 20, 0.95)),
        ({"temperature": 0.2}, (0.2, 20, 0.95)),
        ({"temperature": 0}, (0, 20, 0.95)),
        ({"top_k": -1, "top_p": 1.0}, (0.6, -1, 1.0)),
        ({"temperature": None, "top_k": None, "top_p": None}, (0.6, 20, 0.95)),
    ],
)
def test_left_out_sampling_is_the_models(monkeypatch, kind, given, expected):
    assert sampled(monkeypatch, MODEL, kind(**given)) == expected


@pytest.mark.parametrize(
    "model", [None, NS(), NS(temperature=None, top_k=None, top_p=None)]
)
def test_without_a_generation_config_the_defaults_stay(monkeypatch, model):
    assert sampled(monkeypatch, model, ChatCompletionRequest()) == (1.0, -1, 1.0)
