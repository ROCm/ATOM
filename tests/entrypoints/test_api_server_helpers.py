# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Unit tests for helpers in ``atom.entrypoints.openai.api_server`` that do
not require a GPU or a running engine.

The ``api_server`` module pulls in transformers + uvicorn + fastapi + an
engine-ready ``atom`` package at import time. The repo's ``tests/conftest.py``
already stubs several heavy imports; here we only test small pure-python
helpers, so if any transitive dependency is unavailable we skip the module
rather than block the rest of the suite.
"""

from __future__ import annotations

import array
import ast
import asyncio
import inspect
import os
import sys
import textwrap
import threading
import types
from types import SimpleNamespace

import pytest
from import_guard import skip_if_dependency_missing


def _install_api_server_stubs() -> list[str]:
    """Ensure attribute access ``atom.SamplingParams`` works under the stubbed
    ``atom`` package that ``tests/conftest.py`` installs, and stub any heavy
    transitive deps (``aiter``-backed engine core manager and its argparse
    helper) that ``api_server`` would otherwise drag in at import time.

    Stubs are only installed when the corresponding real module cannot be
    imported in this environment (e.g. Windows without ``aiter``). Any
    module we inject here is recorded and torn down in a module-level
    fixture so we don't leak stubs into tests that run later and expect
    the real implementation (notably ``tests/test_arg_utils_spec.py``).
    """
    import importlib

    from atom.sampling_params import SamplingParams  # real implementation

    atom_pkg = sys.modules.get("atom")
    if atom_pkg is not None and not hasattr(atom_pkg, "SamplingParams"):
        atom_pkg.SamplingParams = SamplingParams  # type: ignore[attr-defined]

    injected: list[str] = []

    def _try_import_else_stub(mod_name: str, attr_name: str, stub_cls) -> None:
        if mod_name in sys.modules:
            return
        try:
            importlib.import_module(mod_name)
        except Exception:  # noqa: BLE001 - optional deps may fail in any way
            stub = types.ModuleType(mod_name)
            setattr(stub, attr_name, stub_cls)
            sys.modules[mod_name] = stub
            injected.append(mod_name)

    class _StubCoreManager:
        def __init__(self, *a, **kw):
            pass

        def add_request(self, reqs):
            return None

    class _StubEngineArgs:
        @classmethod
        def add_cli_args(cls, parser):
            return parser

        @classmethod
        def from_cli_args(cls, args):
            return cls()

        def create_engine(self, tokenizer=None, **kwargs):
            return None

    _try_import_else_stub(
        "atom.model_engine.engine_core_mgr", "CoreManager", _StubCoreManager
    )
    _try_import_else_stub("atom.model_engine.arg_utils", "EngineArgs", _StubEngineArgs)
    return injected


_injected_modules: list[str] = []  # set in try; kept defined for `finally`
try:
    _injected_modules = _install_api_server_stubs()
    import importlib

    api_server = importlib.import_module("atom.entrypoints.openai.api_server")
except ImportError as exc:  # pragma: no cover - environment-dependent skip
    # Re-raises unless a third-party dependency is what is missing. It used to
    # skip on anything, so a syntax error in `api_server.py` silenced this
    # whole module and the suite still reported a clean run.
    skip_if_dependency_missing(exc, "api_server import unavailable")
    api_server = None  # type: ignore[assignment]
    _import_error = exc
    # NB: do NOT reset _injected_modules here. When api_server import fails
    # (e.g. PIL absent on the non-GPU runner), the stubs injected by
    # _install_api_server_stubs() must still be torn down in `finally`;
    # clearing the list here would leak them into sys.modules and pollute
    # tests collected later (notably tests/test_arg_utils_spec.py, which then
    # sees a stub EngineArgs instead of the real one).
else:
    _import_error = None
finally:
    # Remove any stubs we injected so tests collected *after* this module
    # (notably ``tests/test_arg_utils_spec.py``) can still import the real
    # ``atom.model_engine.arg_utils`` / ``engine_core_mgr``. ``api_server``
    # already bound the names it needed at module import time.
    for _mod_name in list(_injected_modules):
        sys.modules.pop(_mod_name, None)
    _injected_modules = []


pytestmark = pytest.mark.skipif(
    api_server is None,
    reason=f"api_server import unavailable: {_import_error!r}",
)


def _run_bounded(coro, timeout=5.0):
    """Drive a coroutine that must end by cancellation, and fail if it does not.

    Bare `asyncio.run` on a `while True` turns "the guard swallowed the
    cancellation" into a suite that hangs and a CI job that reports a timeout
    with no failing assertion. That is the same defect these tests exist to
    pin, so the bound is not optional here.
    """
    try:
        asyncio.run(asyncio.wait_for(coro, timeout))
    except asyncio.CancelledError:
        return
    except TimeoutError:
        pytest.fail(f"still running after {timeout}s; a guard swallowed the cancel")
    pytest.fail("returned on its own; this must run until cancelled")


def _boom(*_args, **_kwargs):
    """A step that fails. Named so the loop's warning names something real."""
    raise RuntimeError("boom")


@pytest.mark.parametrize("state,expected", [(None, 503), (False, 503), (True, 200)])
def test_health_reports_worker_readiness(monkeypatch, state, expected):
    from fastapi.testclient import TestClient

    from atom.model_engine.recapture import EngineRecapture

    value = (
        None
        if state is None
        else SimpleNamespace(
            _recapture=EngineRecapture(),
            core_mgr=SimpleNamespace(is_healthy=lambda: state, latest_metrics={}),
        )
    )
    monkeypatch.setattr(api_server, "engine", value)
    # No lifespan: this test supplies the engine and does not load a model.
    response = TestClient(api_server.app).get("/health")
    assert response.status_code == expected


@pytest.mark.parametrize(
    "faults,expected", [(["", "wedged"], 503), (["failed", ""], 200)]
)
def test_health_is_unavailable_while_a_recapture_left_an_engine_wedged(
    monkeypatch, faults, expected
):
    """Wedged engines are held and need a restart; ones that serve eagerly still serve."""
    from fastapi.testclient import TestClient

    from atom.model_engine.recapture import EngineRecapture

    monkeypatch.setenv("ATOM_ENABLE_RECAPTURE", "1")
    monkeypatch.setattr(
        api_server,
        "engine",
        SimpleNamespace(
            _recapture=EngineRecapture(),
            core_mgr=SimpleNamespace(
                is_healthy=lambda: True,
                latest_metrics={i: {"graphs_fault": f} for i, f in enumerate(faults)},
            ),
        ),
    )
    response = TestClient(api_server.app).get("/health")
    assert response.status_code == expected
    assert ("wedged" in response.text) == (expected == 503)


class TestMultimodalInputs:
    @pytest.mark.parametrize(
        "part",
        [
            {"type": "video_url", "video_url": {"url": "unused.mp4"}},
            {"type": "audio_url", "audio_url": {"url": "unused.wav"}},
            {"type": "input_audio", "input_audio": {"data": "YWJj", "format": "wav"}},
        ],
    )
    def test_audio_and_video_reach_validation_instead_of_text_only_path(
        self, monkeypatch, part
    ):
        from atom.entrypoints.openai.protocol import ChatMessage

        messages = [ChatMessage(role="user", content=[part])]
        config = SimpleNamespace(hf_config=SimpleNamespace(architectures=None))
        monkeypatch.setattr(api_server, "_get_engine_config", lambda: config)
        monkeypatch.setattr(api_server, "_get_multimodal_processor", lambda: None)
        assert api_server._has_multimodal_content(messages)
        with pytest.raises(ValueError, match="supported modalities: image"):
            api_server._prepare_multimodal_inputs(messages, {})

    @pytest.mark.parametrize(
        "architecture",
        [
            "Qwen3_5ForConditionalGeneration",
            "KimiK3ForConditionalGeneration",
        ],
    )
    def test_online_and_offline_image_inputs_match(self, monkeypatch, architecture):
        import base64
        import io

        import numpy as np

        from atom.entrypoints.openai.protocol import ChatMessage
        from atom.multimodal.processing import prepare_multimodal_inputs

        image_module = pytest.importorskip("PIL.Image")
        image = image_module.new("RGB", (2, 2), "red")
        encoded = io.BytesIO()
        image.save(encoded, format="PNG")
        data_url = (
            "data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode()
        )

        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                return "<|image_pad|> prompt"

            def __call__(self, **kwargs):
                images = kwargs.get("images")
                if images is None:
                    images = [item["image"] for item in kwargs["medias"]]
                return {
                    "input_ids": np.array([[9, 42, 8]]),
                    "pixel_values": np.stack([np.asarray(image) for image in images]),
                    "image_grid_thw": np.array([[1, 2, 2]]),
                    "grid_thws": np.array([[1, 2, 2]]),
                }

        config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[architecture]),
            multimodal_config=SimpleNamespace(
                media_placeholder_token_id=42,
                vision_config=SimpleNamespace(merge_kernel_size=2),
            ),
        )
        processor = Processor()
        monkeypatch.setattr(api_server, "_get_engine_config", lambda: config)
        monkeypatch.setattr(api_server, "_get_multimodal_processor", lambda: processor)
        online = [
            ChatMessage(
                role="user",
                content=[
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "describe"},
                ],
            )
        ]
        offline = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "describe"},
                ],
            }
        ]
        online_ids, online_data = api_server._prepare_multimodal_inputs(online, {})
        offline_ids, offline_data = prepare_multimodal_inputs(
            config, processor, offline, {"image": image}
        )
        assert isinstance(online_ids, array.array)
        assert list(online_ids) == offline_ids == [9, 42, 8]
        assert online_data.keys() == offline_data.keys()
        for key in online_data:
            np.testing.assert_array_equal(online_data[key], offline_data[key])


class TestCoerceN:
    """``_coerce_n`` normalizes the request ``n`` before engine fan-out."""

    def test_none_becomes_one(self):
        assert api_server._coerce_n(None, 0.8) == 1

    def test_zero_becomes_one(self):
        assert api_server._coerce_n(0, 0.8) == 1

    def test_negative_becomes_one(self):
        assert api_server._coerce_n(-2, 0.8) == 1

    def test_non_int_string_becomes_one(self):
        assert api_server._coerce_n("not-a-number", 0.8) == 1  # type: ignore[arg-type]

    def test_n_passes_through_when_temperature_positive(self):
        assert api_server._coerce_n(4, 0.7) == 4

    def test_n_collapses_to_one_under_greedy_sampling(self):
        # temperature==0 => greedy, so n>1 would produce identical siblings.
        assert api_server._coerce_n(4, 0.0) == 1

    @pytest.mark.parametrize("temperature", [1e-12, 1e-10])
    def test_n_collapses_to_one_at_or_below_the_greedy_temperature(self, temperature):
        # (0, SAMPLER_EPS] is greedy wherever it is judged (`is_greedy`).
        assert api_server._coerce_n(4, temperature) == 1

    def test_n_passes_through_just_above_the_greedy_temperature(self):
        assert api_server._coerce_n(4, 1e-6) == 4

    def test_n_collapses_to_one_when_temperature_missing(self):
        assert api_server._coerce_n(4, None) == 1

    def test_n_one_with_greedy_stays_one(self):
        assert api_server._coerce_n(1, 0.0) == 1


class TestBuildSamplingParams:
    """``_build_sampling_params`` threads ``n`` into SamplingParams."""

    def test_default_n_is_one(self):
        sp = api_server._build_sampling_params(
            temperature=0.8,
            max_tokens=16,
            stop_strings=None,
            ignore_eos=False,
        )
        assert sp.n == 1

    def test_n_greater_than_one_propagates(self):
        sp = api_server._build_sampling_params(
            temperature=0.8,
            max_tokens=16,
            stop_strings=None,
            ignore_eos=False,
            n=4,
        )
        assert sp.n == 4

    def test_invalid_n_rejected_by_sampling_params(self):
        with pytest.raises(ValueError, match="n must be >= 1"):
            api_server._build_sampling_params(
                temperature=0.8,
                max_tokens=16,
                stop_strings=None,
                ignore_eos=False,
                n=0,
            )


class TestDPSessionAffinityHeaders:
    def test_disabled_drops_session_metadata(self, monkeypatch):
        monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", "0")
        request = SimpleNamespace(
            headers={
                "x-dynamo-session-id": "child",
                "x-dynamo-parent-session-id": "parent",
            }
        )
        assert api_server._get_dp_session_affinity_ids(request) == (None, None)

    def test_extracts_dynamo_session_lineage(self, monkeypatch):
        monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", "1")
        request = SimpleNamespace(
            headers={
                "x-dynamo-session-id": "child",
                "x-dynamo-parent-session-id": "parent",
                "x-correlation-id": "fallback",
            }
        )
        assert api_server._get_dp_session_affinity_ids(request) == (
            "child",
            "parent",
        )

    def test_mlperf_session_id_header(self, monkeypatch):
        monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", "1")
        request = SimpleNamespace(
            headers={"x-session-id": "conv", "x-correlation-id": "fallback"}
        )
        assert api_server._get_dp_session_affinity_ids(request) == ("conv", None)

    def test_dynamo_session_id_wins_over_session_id(self, monkeypatch):
        monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", "1")
        request = SimpleNamespace(
            headers={"x-dynamo-session-id": "child", "x-session-id": "conv"}
        )
        assert api_server._get_dp_session_affinity_ids(request) == ("child", None)

    def test_correlation_id_is_session_fallback(self, monkeypatch):
        monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", "true")
        request = SimpleNamespace(headers={"x-correlation-id": "session"})
        assert api_server._get_dp_session_affinity_ids(request) == (
            "session",
            None,
        )


class TestAnthropicSamplingParams:
    def test_request_overrides_model_then_neutral_defaults(self, monkeypatch):
        captured = {}
        build_sampling_params = api_server._build_sampling_params

        def capture_sampling_params(**kwargs):
            captured.update(kwargs)
            return build_sampling_params(**kwargs)

        async def fake_nonstream(*_args, **_kwargs):
            return {"text": "", "num_cached_tokens": 0}

        monkeypatch.setattr(
            api_server,
            "engine",
            SimpleNamespace(
                config=SimpleNamespace(
                    generation_config=SimpleNamespace(
                        temperature=1.0,
                        top_p=0.95,
                        top_k=None,
                    ),
                    max_model_len=4096,
                )
            ),
        )
        monkeypatch.setattr(
            api_server, "tokenizer", SimpleNamespace(encode=lambda _text: [1])
        )
        monkeypatch.setattr(api_server, "model_name", "test")
        monkeypatch.setattr(api_server, "apply_chat_template", lambda *_a, **_kw: "")
        monkeypatch.setattr(
            api_server, "_build_sampling_params", capture_sampling_params
        )
        monkeypatch.setattr(
            api_server, "_run_nonstream_with_disconnect", fake_nonstream
        )

        request = api_server.AnthropicMessagesRequest(
            model="test",
            messages=[{"role": "user", "content": "Hi"}],
            temperature=0.0,
        )
        asyncio.run(api_server.anthropic_messages(request, None))

        assert captured["temperature"] == 0.0
        assert captured["top_p"] == 0.95
        assert captured["top_k"] == -1


# The function as imported, for a route's capture to call after a test has
# patched it in place (a test admits several requests).
_BUILD_SAMPLING_PARAMS = getattr(api_server, "_build_sampling_params", None)


def _admitted_fields(sampling) -> tuple:
    """What a route's SamplingParams holds of the request's sampling fields."""
    return (
        sampling.temperature,
        sampling.top_k,
        sampling.top_p,
        sampling.n,
        sampling.max_tokens,
        sampling.max_tokens_is_default,
        sampling.stop_strings,
        sampling.ignore_eos,
    )


# What messages and responses admitted before the override, recorded from
# the handlers as they were: (request, served model's generation-config
# temperature) -> (temperature, top_k, top_p, n, max_tokens,
# max_tokens_is_default, stop_strings, ignore_eos). The model's own top_p
# (0.9) and top_k (40) are what a request without them falls back to.
_ADMITTED_BEFORE_THE_OVERRIDE = {
    "messages": [
        ({}, 0.6, (0.6, 40, 0.9, 1, 4096, True, None, False)),
        ({"temperature": 0.0}, 0.6, (0.0, 40, 0.9, 1, 4096, True, None, False)),
        (
            {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
            0.6,
            (0.7, 20, 0.8, 1, 4096, True, None, False),
        ),
        ({"top_p": 0.5}, None, (1.0, 40, 0.5, 1, 4096, True, None, False)),
        (
            {"temperature": 1.3, "stop": ["END"], "cap": 32},
            0.6,
            (1.3, 40, 0.9, 1, 32, False, ["END"], False),
        ),
    ],
    "responses": [
        ({}, 0.6, (0.6, 40, 0.9, 1, 4096, True, None, False)),
        ({"temperature": 0.0}, 0.6, (0.0, 40, 0.9, 1, 4096, True, None, False)),
        (
            {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
            0.6,
            (0.7, 20, 0.8, 1, 4096, True, None, False),
        ),
        ({"top_p": 0.5}, None, (1.0, 40, 0.5, 1, 4096, True, None, False)),
        (
            {"temperature": 1.3, "stop": ["END"], "cap": 32},
            0.6,
            (1.3, 40, 0.9, 1, 32, False, ["END"], False),
        ),
    ],
}


class TestGreedyAdmission:
    """A Muse model runs every generation route greedy -- completions, chat,
    messages and responses -- and any other model's messages and responses
    admit what they did before the override."""

    ROUTES = ("completions", "chat", "messages", "responses")

    @staticmethod
    def _serve(monkeypatch, model_type, *, model_temperature=0.6):
        """Serve a model of ``model_type`` (None: a config without one)."""
        hf_config = (
            None if model_type is None else SimpleNamespace(model_type=model_type)
        )
        monkeypatch.setattr(
            api_server,
            "engine",
            SimpleNamespace(
                config=SimpleNamespace(
                    generation_config=SimpleNamespace(
                        temperature=model_temperature, top_p=0.9, top_k=40
                    ),
                    max_model_len=4096,
                    hf_config=hf_config,
                )
            ),
        )
        monkeypatch.setattr(api_server, "model_name", "test")
        monkeypatch.setattr(
            api_server,
            "tokenizer",
            SimpleNamespace(
                encode=lambda _text: [1], apply_chat_template=lambda *_a, **_kw: ""
            ),
        )
        monkeypatch.setattr(api_server, "apply_chat_template", lambda *_a, **_kw: "")
        monkeypatch.setattr(api_server, "_greedy_sampling_logged", False)

    @staticmethod
    def _admit(monkeypatch, route, **sampling):
        """The SamplingParams ``route`` admits a request with ``sampling`` (the
        request's own spelling of temperature, top_p, top_k, stop and cap) with.

        Messages and responses are the real handlers, stopped once they have
        built the SamplingParams; completions and chat build theirs in
        ``request_sampling_params``, which their handlers call."""
        from atom.entrypoints.openai.protocol import (
            ChatCompletionRequest,
            CompletionRequest,
        )

        admitted = []

        def capture(**kwargs):
            admitted.append(_BUILD_SAMPLING_PARAMS(**kwargs))
            raise ValueError("admitted")  # the handler answers it with a 400

        monkeypatch.setattr(api_server, "_build_sampling_params", capture)
        stop = sampling.pop("stop", None)
        cap = sampling.pop("cap", None)
        try:
            if route == "completions":
                request = CompletionRequest(
                    model="test", prompt="Hi", stop=stop, max_tokens=cap, **sampling
                )
                api_server.request_sampling_params(request)
            elif route == "chat":
                request = ChatCompletionRequest(
                    model="test",
                    messages=[{"role": "user", "content": "Hi"}],
                    stop=stop,
                    max_tokens=cap,
                    **sampling,
                )
                api_server.request_sampling_params(request)
            elif route == "messages":
                fields = {"stop_sequences": stop} if stop else {}
                if cap is not None:
                    fields["max_tokens"] = cap
                request = api_server.AnthropicMessagesRequest(
                    model="test",
                    messages=[{"role": "user", "content": "Hi"}],
                    **fields,
                    **sampling,
                )
                asyncio.run(api_server.anthropic_messages(request, None))
            else:
                body = {"model": "test", "input": "Hi", **sampling}
                if stop:
                    body["stop"] = stop
                if cap is not None:
                    body["max_output_tokens"] = cap

                class Request:
                    async def json(self):
                        return body

                asyncio.run(api_server.responses_create(Request()))
        except ValueError:
            pass  # `capture` from request_sampling_params
        assert admitted, f"{route} never built SamplingParams"
        return admitted[0]

    @pytest.mark.parametrize("model_type", ["muse_spark", "muse_spark_text"])
    @pytest.mark.parametrize("route", ROUTES)
    def test_a_muse_model_admits_every_route_at_temperature_zero(
        self, monkeypatch, route, model_type
    ):
        self._serve(monkeypatch, model_type)
        sampling = self._admit(
            monkeypatch,
            route,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            stop=["END"],
            cap=64,
        )
        assert _admitted_fields(sampling) == (
            0.0,
            20,
            0.8,
            1,
            64,
            False,
            ["END"],
            False,
        )

    @pytest.mark.parametrize("route", ["messages", "responses"])
    def test_a_muse_model_overrides_the_default_temperature_too(
        self, monkeypatch, route
    ):
        # No temperature in the request: the route fell back to the model's
        # generation config (0.6 here), which a greedy model does not follow.
        self._serve(monkeypatch, "muse_spark")
        assert self._admit(monkeypatch, route).temperature == 0.0

    def test_the_four_routes_admit_alike(self, monkeypatch):
        self._serve(monkeypatch, "muse_spark")
        fields = {
            route: _admitted_fields(
                self._admit(
                    monkeypatch,
                    route,
                    temperature=1.3,
                    top_p=0.5,
                    top_k=7,
                    stop=["a", "b"],
                    cap=100,
                )
            )
            for route in self.ROUTES
        }
        assert len(set(map(repr, fields.values()))) == 1, fields

    @pytest.mark.parametrize("route", ["completions", "chat"])
    def test_a_muse_model_collapses_n_on_the_routes_that_take_it(
        self, monkeypatch, route
    ):
        self._serve(monkeypatch, "muse_spark")
        assert self._admit(monkeypatch, route, temperature=0.7, n=4).n == 1

    @pytest.mark.parametrize("route", ["completions", "chat"])
    def test_another_model_keeps_n_and_the_requested_temperature(
        self, monkeypatch, route
    ):
        self._serve(monkeypatch, "llama")
        sampling = self._admit(monkeypatch, route, temperature=0.7, n=4)
        assert (sampling.temperature, sampling.n) == (0.7, 4)

    def test_the_greedy_backend_is_logged_once_for_all_four_routes(self, monkeypatch):
        logged = []
        monkeypatch.setattr(
            api_server.logger,
            "info",
            lambda message, *args: logged.append(message % args),
        )
        self._serve(monkeypatch, "muse_spark")
        for route in self.ROUTES:
            self._admit(monkeypatch, route, temperature=0.7)
        backend = [line for line in logged if "greedy sampling backend" in line]
        assert len(backend) == 1
        for route in ("completions", "chat", "messages", "responses"):
            assert route in backend[0]

    @pytest.mark.parametrize("route", ROUTES)
    def test_the_lossless_flag_lets_a_muse_model_admit_its_own_sampling(
        self, monkeypatch, route
    ):
        monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
        self._serve(monkeypatch, "muse_spark")
        sampling = self._admit(monkeypatch, route, temperature=0.7)
        assert sampling.temperature == 0.7

    @pytest.mark.parametrize("route", ["completions", "chat"])
    def test_the_lossless_flag_keeps_n_for_a_muse_model(self, monkeypatch, route):
        monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
        self._serve(monkeypatch, "muse_spark")
        assert self._admit(monkeypatch, route, temperature=0.7, n=4).n == 4

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_muse_model_stays_greedy_without_the_lossless_flag(
        self, monkeypatch, route
    ):
        monkeypatch.delenv("ATOM_SPEC_LOSSLESS_SAMPLING", raising=False)
        self._serve(monkeypatch, "muse_spark")
        assert self._admit(monkeypatch, route, temperature=0.7).temperature == 0.0

    def test_the_greedy_backend_is_not_logged_under_the_lossless_flag(
        self, monkeypatch
    ):
        logged = []
        monkeypatch.setattr(
            api_server.logger,
            "info",
            lambda message, *args: logged.append(message % args),
        )
        monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
        self._serve(monkeypatch, "muse_spark")
        for route in self.ROUTES:
            self._admit(monkeypatch, route, temperature=0.7)
        assert not [line for line in logged if "greedy sampling backend" in line]

    @pytest.mark.parametrize("model_type", [None, "llama", "deepseek_v4", "kimi_k3"])
    @pytest.mark.parametrize("route", ["messages", "responses"])
    def test_another_model_admits_messages_and_responses_as_before(
        self, monkeypatch, route, model_type
    ):
        for request, model_temperature, before in _ADMITTED_BEFORE_THE_OVERRIDE[route]:
            self._serve(monkeypatch, model_type, model_temperature=model_temperature)
            sampling = self._admit(monkeypatch, route, **dict(request))
            assert _admitted_fields(sampling) == before, (route, request)


class TestValidateContextLength:
    """Oversized OpenAI requests should fail before entering the scheduler."""

    def test_equal_to_max_model_len_is_allowed(self):
        api_server._validate_context_length(
            num_prompt_tokens=120,
            max_tokens=8,
            max_model_len=128,
        )

    def test_total_over_max_model_len_is_rejected(self):
        with pytest.raises(ValueError, match="maximum context length is 128"):
            api_server._validate_context_length(
                num_prompt_tokens=121,
                max_tokens=8,
                max_model_len=128,
            )

    def test_prompt_alone_over_max_model_len_is_rejected(self):
        with pytest.raises(ValueError, match="prompt contains at least 129"):
            api_server._validate_context_length(
                num_prompt_tokens=129,
                max_tokens=0,
                max_model_len=128,
            )

    def test_missing_max_model_len_skips_validation(self):
        api_server._validate_context_length(
            num_prompt_tokens=129,
            max_tokens=8,
            max_model_len=None,
        )


class TestARequestIsNotSerialisedForALogNobodyKeeps:
    """Building the log entry is the callee's job, not the caller's.

    ``_log_request_event`` returns immediately when request logging is off,
    but Python evaluates its arguments first, so
    ``_log_request_event("request", rid, request.model_dump())`` dumped every
    message and every tool schema on the event loop and threw the result away
    -- 20-26 us per request on an agent-shaped one, at all four call sites.
    The guard has to run before the dump, which is what
    ``_log_request_model`` is for.

    Asserted on whether ``model_dump`` ran, not on how long it took: the
    defect is an evaluation order, and an order is exactly observable.
    """

    class _Model:
        def __init__(self) -> None:
            self.dumps = 0

        def model_dump(self) -> dict:
            self.dumps += 1
            return {"big": "payload"}

    def test_nothing_is_dumped_while_request_logging_is_off(self, monkeypatch):
        monkeypatch.setattr(api_server, "_request_logger", None)
        model = self._Model()
        api_server._log_request_model("request", "req-1", model)
        assert model.dumps == 0, "the request was serialised for a log that is off"

    def test_it_is_dumped_once_when_request_logging_is_on(self, monkeypatch):
        written: list[str] = []
        monkeypatch.setattr(
            api_server, "_request_logger", SimpleNamespace(info=written.append)
        )
        model = self._Model()
        api_server._log_request_model("request", "req-1", model)
        assert model.dumps == 1
        assert written and "payload" in written[0], "the entry never reached the log"

    @staticmethod
    def _module_ast():
        return ast.parse(inspect.getsource(api_server))

    def _eager_sites(self):
        """Every ``_log_request_event(..., x.model_dump())`` outside the helper.

        ``_log_request_model``'s own body is that call, and there it is
        correct -- it runs after the guard. Excluding it by name rather than
        by weakening the pattern, because the pattern is the whole test.
        """
        tree = self._module_ast()
        helper = next(
            (
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "_log_request_model"
            ),
            None,
        )
        exempt = {id(n) for n in ast.walk(helper)} if helper is not None else set()
        return [
            f"line {node.lineno}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and id(node) not in exempt
            and getattr(node.func, "id", None) == "_log_request_event"
            for arg in node.args
            if isinstance(arg, ast.Call)
            and getattr(arg.func, "attr", None) == "model_dump"
        ]

    def test_the_scan_sees_the_endpoints(self):
        """The positive control: the endpoints must be using the helper.

        Without this the test passes on a module that stopped calling either
        function -- green, and reading nothing. The same silent retirement
        already happened once on this branch to the seeding scan.
        """
        tree = self._module_ast()
        used = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and getattr(n.func, "id", None) == "_log_request_model"
        ]
        assert len(used) >= 4, f"only {len(used)} call sites use the helper: {used}"

    def test_no_call_site_dumps_before_the_guard(self):
        """The four sites this was written for, checked where they live.

        A helper nothing calls fixes nothing, and these sites sit in async
        route handlers no unit test reaches -- so the source is read instead,
        and an endpoint added later that spells it the old way is caught the
        moment it is written.
        """
        eager = self._eager_sites()
        assert not eager, (
            "_log_request_event is being handed a model_dump() built before "
            f"the guard can decline it: {eager}. Use _log_request_model."
        )


class TestPeriodicOutlivesItsStep:
    """`_periodic` is the one implementation of "a background task must not die
    silently", which is the invariant a second copy is how you lose.

    Nothing awaits these tasks until shutdown, so an escaping exception leaves
    only asyncio's "never retrieved": `/metrics` answers from the last
    snapshot, `metrics_snapshot_available` still reads 1, and the dashboard
    looks alive while every engine-derived series is frozen.
    """

    @staticmethod
    def _drive(step, rounds=4):
        """Run the real loop until `step` has been called `rounds` times.

        `CancelledError` is the stop signal rather than a timer, and the
        interval is zero, so this waits on nothing -- and it doubles as the
        check that shutdown still works, since a guard wide enough to swallow
        it would hang here instead of returning.
        """
        calls = []

        async def counted():
            calls.append(1)
            if len(calls) >= rounds:
                raise asyncio.CancelledError
            await step()

        counted.__name__ = getattr(step, "__name__", "step")
        _run_bounded(api_server._periodic(0, counted))
        return len(calls)

    def test_a_raising_step_does_not_end_the_loop(self):
        """A logging handler raising while it formats a warning is enough, and
        so is `MemoryError` under exactly the load this exists to watch."""

        async def boom():
            raise RuntimeError("handler raised while formatting")

        assert self._drive(boom) == 4

    def test_no_handler_here_is_wide_enough_to_swallow_cancellation(self):
        """Shutdown cancels these tasks and awaits them in the lifespan's
        `finally`, so a handler that caught the cancellation would hang the
        process rather than fail anything.

        Read from the source, because there is nothing to exercise:
        `CancelledError` is a BaseException, so `except Exception` cannot see
        it and a runtime check passes against any guard correct today. What can
        change is someone widening the clause, and that is a fact about text.
        """
        tree = ast.parse(textwrap.dedent(inspect.getsource(api_server._periodic)))
        caught = [
            ast.unparse(handler.type) if handler.type else "bare except"
            for node in ast.walk(tree)
            if isinstance(node, ast.Try)
            for handler in node.handlers
        ]

        assert caught == [
            "Exception"
        ], f"a handler here would swallow CancelledError and hang shutdown: {caught}"


class TestTheStepsOwnTheirOwnFailures:
    """One counter, one meaning. `metrics_refresh_errors` says the exported
    series are stale, so only the refresh may raise it -- riding both jobs on
    one loop is what conflated them, and they are two tasks now."""

    def test_a_failed_refresh_is_counted_and_not_only_logged(self, monkeypatch):
        """A log line is not a signal; nobody greps the frontend log to find
        out why a Grafana panel went flat."""
        errors = []
        monkeypatch.setattr(
            api_server, "engine", SimpleNamespace(get_metrics_statistics=_boom)
        )
        monkeypatch.setattr(
            api_server._metrics_exporter,
            "record_refresh_error",
            lambda: errors.append(1),
        )

        asyncio.run(api_server._refresh_metrics_once())

        assert errors == [1]

    def test_publishing_is_inside_the_guard_the_read_is(self, monkeypatch):
        """`update()` used to sit in an `else:` outside it, so a malformed
        snapshot -- the likely case when the engine is unhealthy -- escaped to
        the loop uncounted."""
        errors = []
        monkeypatch.setattr(
            api_server, "engine", SimpleNamespace(get_metrics_statistics=dict)
        )
        monkeypatch.setattr(api_server._metrics_exporter, "update", _boom)
        monkeypatch.setattr(
            api_server._metrics_exporter,
            "record_refresh_error",
            lambda: errors.append(1),
        )

        asyncio.run(api_server._refresh_metrics_once())

        assert errors == [1]

    def test_a_failing_gc_watch_does_not_claim_the_snapshot_went_stale(
        self, monkeypatch
    ):
        """The two answer to different readers. A gc watch says nothing about
        the exported snapshot, so counting its failure there pages whoever owns
        that alert for the one event the counter cannot name."""
        errors = []
        monkeypatch.setattr(api_server, "reclaim_watch", _boom)
        monkeypatch.setattr(
            api_server._metrics_exporter,
            "record_refresh_error",
            lambda: errors.append(1),
        )

        with pytest.raises(RuntimeError):
            asyncio.run(api_server._reclaim_watch_once())

        assert errors == [], "a gc failure incremented the stale-snapshot counter"

    def test_the_refresh_step_does_only_the_refresh(self, monkeypatch):
        """The boundary itself. Asserting the counter from `_reclaim_watch_once`
        cannot see the watch being called from inside the refresh, which is the
        arrangement that conflated them -- so this asks the refresh directly."""
        watched = []
        monkeypatch.setattr(
            api_server, "engine", SimpleNamespace(get_metrics_statistics=dict)
        )
        monkeypatch.setattr(api_server._metrics_exporter, "update", lambda _s: None)
        monkeypatch.setattr(
            api_server, "reclaim_watch", lambda ctx: watched.append(ctx)
        )

        asyncio.run(api_server._refresh_metrics_once())

        assert watched == [], "the refresh is running the gc watch again"


class TestLifespanOwnsTheBackgroundTasks:
    """Nothing else starts or stops them, and until now nothing checked that it
    does -- the tasks above are only reachable through here."""

    @staticmethod
    def _run(monkeypatch, interval="3600"):
        started = []
        for name in ("tune_gc", "maybe_attach_gc_debug_callback", "freeze_gc_heap"):
            monkeypatch.setattr(api_server, name, lambda *a, **k: 0)
        monkeypatch.setattr(api_server, "arm_reclaim_watch", lambda: None)
        monkeypatch.setattr(api_server, "engine", None)
        # Long enough that neither step runs: this is about the tasks existing
        # and being cancelled, not about what they do.
        monkeypatch.setenv("ATOM_METRICS_UPDATE_INTERVAL_S", interval)
        monkeypatch.setattr(api_server, "_GC_WATCH_INTERVAL_SECONDS", 3600)

        async def drive():
            async with api_server.lifespan(api_server.app):
                started.extend(api_server._background_tasks)
                assert not any(t.done() for t in started)
            raise asyncio.CancelledError  # the loops above only end that way

        _run_bounded(drive())
        return started

    def test_both_jobs_get_a_task_of_their_own(self, monkeypatch):
        """Two cadences and two failure meanings, so two tasks. Riding one loop
        is what conflated the error counter."""
        tasks = self._run(monkeypatch)

        assert [t.get_name() for t in tasks] == [
            "_refresh_metrics_once",
            "_reclaim_watch_once",
        ]

    def test_shutdown_leaves_nothing_running(self, monkeypatch):
        """An uncancelled task keeps a reference to the whole app alive and
        goes on scraping an engine that is closing."""
        tasks = self._run(monkeypatch)

        assert all(t.cancelled() for t in tasks)
        assert api_server._background_tasks == []

    @pytest.mark.parametrize(
        "configured,expected", [("0.25", 0.25), ("0", 1.0), ("bad", 1.0)]
    )
    def test_metrics_refresh_uses_shared_interval(
        self, monkeypatch, configured, expected
    ):
        intervals = {}
        periodic = api_server._periodic

        def capture(interval, step):
            intervals[step.__name__] = interval
            return periodic(interval, step)

        monkeypatch.setattr(api_server, "_periodic", capture)
        self._run(monkeypatch, interval=configured)
        assert intervals == {
            "_refresh_metrics_once": expected,
            "_reclaim_watch_once": 3600,
        }


class TestTheCensusEndpointKeepsTheLoopFree:
    """`/debug/gc_census` walks every tracked object -- seconds at a serving
    heap -- on the one loop that delivers every open SSE stream."""

    def test_the_walk_does_not_run_on_the_event_loop(self, monkeypatch):
        """Inline, a single unauthenticated GET stalls token delivery for every
        stream in flight, on a server whose product is inter-token latency.

        The thread identity is the assertion, not the presence of the call: a
        later refactor that awaits the walk directly would keep the executor
        import and lose the property.
        """
        seen = {}

        def fake_census(top, types_per_owner):
            seen["walk_thread"] = threading.current_thread()
            seen["args"] = (top, types_per_owner)
            return {"by_type": []}

        monkeypatch.setattr(api_server, "gc_census", fake_census)

        async def call():
            seen["loop_thread"] = threading.current_thread()
            return await api_server.get_gc_census(top=7, types_per_owner=3)

        assert asyncio.run(call()) == {"by_type": []}
        assert (
            seen["walk_thread"] is not seen["loop_thread"]
        ), "the census ran on the event loop"
        # Named, not merely "some other thread": the default pool would satisfy
        # that too, and the default pool is the one this must not borrow.
        assert seen["walk_thread"].name.startswith("gc-census"), seen[
            "walk_thread"
        ].name
        assert seen["args"] == (7, 3), "the query parameters did not reach the walk"

    def test_the_census_thread_is_not_a_thread_that_serves_requests(self):
        """`run_in_executor(None, ...)` takes the loop's default pool, which is
        where every request's prompt preprocessing runs. Handing a seconds-long
        heap walk to those threads moves the stall from the loop into admission
        rather than out of the way, and this endpoint has no authentication and
        no rate limit, so a curl loop is enough to fill them.
        """

        async def call():
            loop = asyncio.get_running_loop()
            census = await loop.run_in_executor(
                api_server._gc_census_executor, threading.current_thread
            )
            default = await loop.run_in_executor(None, threading.current_thread)
            return census, default

        census_thread, default_thread = asyncio.run(call())

        assert census_thread is not default_thread
        assert census_thread.name.startswith("gc-census")

    def test_concurrent_walks_do_not_each_pin_a_snapshot(self):
        """One worker is the single-flight. Each walk holds a full gen-2
        snapshot alive for its duration, so N concurrent GETs must be N walks
        in sequence rather than N snapshots at once -- and a lock on top of
        `max_workers=1` would add nothing, which is why there is not one.

        A barrier rather than a clock: with two workers the pair meets and the
        wait returns, with one it can only ever time out. Both outcomes are
        decided by the pool, not by how fast this machine is.
        """
        barrier = threading.Barrier(2)

        def met() -> bool:
            try:
                barrier.wait(timeout=0.15)
            except threading.BrokenBarrierError:
                return False
            return True

        async def call():
            loop = asyncio.get_running_loop()
            return await asyncio.gather(
                *[
                    loop.run_in_executor(api_server._gc_census_executor, met)
                    for _ in range(2)
                ]
            )

        assert asyncio.run(call()) == [False, False], "two walks ran at once"


def test_tracing_initializes_off_event_loop_before_lifespan_yields(monkeypatch):
    events = []
    loop_thread = threading.get_ident()

    def initialize():
        assert threading.get_ident() != loop_thread
        events.append("initialize")

    for name in (
        "tune_gc",
        "maybe_attach_gc_debug_callback",
        "freeze_gc_heap",
        "arm_reclaim_watch",
    ):
        monkeypatch.setattr(api_server, name, lambda *a, **k: None)
    monkeypatch.setattr(api_server, "engine", None)
    monkeypatch.setattr(api_server, "initialize_tracing", initialize)
    monkeypatch.setattr(
        api_server, "shutdown_tracing", lambda: events.append("shutdown")
    )

    async def drive():
        async with api_server.lifespan(api_server.app):
            assert events == ["initialize"]
            events.append("serving")

    asyncio.run(drive())
    assert events == ["initialize", "serving", "shutdown"]


def test_shutdown_stops_grpc_before_closing_the_engine(monkeypatch):
    """A gRPC call still running when the engine closes waits forever."""
    events = []
    for name in (
        "tune_gc",
        "maybe_attach_gc_debug_callback",
        "freeze_gc_heap",
        "arm_reclaim_watch",
        "initialize_tracing",
        "shutdown_tracing",
    ):
        monkeypatch.setattr(api_server, name, lambda *a, **k: None)
    engine = SimpleNamespace(close=lambda: events.append("engine closed"))
    monkeypatch.setattr(api_server, "engine", engine)

    async def no_metrics():
        pass

    monkeypatch.setattr(api_server, "_refresh_metrics_once", no_metrics)
    monkeypatch.setattr(
        api_server, "_stop_grpc_server", lambda: events.append("grpc stopped")
    )

    async def drive():
        async with api_server.lifespan(api_server.app):
            pass

    asyncio.run(drive())
    assert events == ["grpc stopped", "engine closed"]


def test_host_kv_poller_attaches_on_hub_and_closes_on_shutdown(monkeypatch):
    """Hub startup attaches the host-KV poller; lifespan shutdown detaches and closes it."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    events = []
    for name in (
        "tune_gc",
        "maybe_attach_gc_debug_callback",
        "freeze_gc_heap",
        "arm_reclaim_watch",
        "initialize_tracing",
        "shutdown_tracing",
    ):
        monkeypatch.setattr(api_server, name, lambda *a, **k: None)

    async def no_metrics():
        pass

    monkeypatch.setattr(api_server, "_refresh_metrics_once", no_metrics)
    monkeypatch.setattr(api_server, "_stop_grpc_server", None)
    monkeypatch.setattr(
        api_server,
        "engine",
        SimpleNamespace(close=lambda: events.append("engine closed")),
    )
    monkeypatch.setattr(api_server, "_host_kv_poller", None)

    # HBM-only config attaches no poller and leaves host_kv_usage unset.
    api_server._attach_host_kv_poller(SimpleNamespace(kv_transfer_config={}))
    assert api_server._host_kv_poller is None
    assert api_server._metrics_exporter.host_kv_usage() is None

    # With a configured poller, hub attaches snapshot() and shutdown detaches + closes.
    fake_poller = SimpleNamespace(
        snapshot=lambda: (256, 1024),
        close=lambda: events.append("poller closed"),
    )
    monkeypatch.setattr(
        KVConnectorFactory,
        "create_host_metrics_poller",
        classmethod(lambda cls, cfg: fake_poller),
    )
    api_server._attach_host_kv_poller(SimpleNamespace(kv_transfer_config={}))
    assert api_server._host_kv_poller is fake_poller
    assert api_server._metrics_exporter.host_kv_usage() == (256, 1024)

    async def drive():
        async with api_server.lifespan(api_server.app):
            assert api_server._metrics_exporter.host_kv_usage() == (256, 1024)

    asyncio.run(drive())
    assert api_server._host_kv_poller is None
    assert api_server._metrics_exporter.host_kv_usage() is None
    assert events == ["poller closed", "engine closed"]


# ---- /kv_event_sources: where a router follows each DP rank's KV events ----


def _kv_events_engine(
    monkeypatch,
    parallel=None,
    *,
    enable_dp_attention=False,
    tp=1,
    kv_transfer_config=None,
    **events,
):
    """An engine with KV events configured as `events`, by default DP=2 on one
    node, serving the sources its CoreManager builds."""
    from atom.config import KVEventsConfig, ParallelConfig
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
    from atom.model_engine.engine_core_mgr import kv_event_sources

    config = SimpleNamespace(
        kv_events_config=KVEventsConfig(**events),
        parallel_config=parallel or ParallelConfig(data_parallel_size=2),
        enable_dp_attention=enable_dp_attention,
        tensor_parallel_size=tp,
        pipeline_parallel_size=1,
        kv_cache_block_size=16,
        decode_context_parallel_size=2,
        kv_transfer_config=kv_transfer_config,
        hf_config=SimpleNamespace(num_hidden_layers=4, model_type="glm_moe_dsa"),
        model="test-model",
        kv_cache_dtype="fp8",
        index_cache_dtype="fp8",
        quant_config=SimpleNamespace(online_quant_config_raw=None),
        speculative_config=None,
    )
    config.offload_min_load_tokens = KVConnectorFactory.resolve_min_load_tokens(config)
    monkeypatch.setattr(api_server, "model_name", "m")
    monkeypatch.setattr(
        api_server,
        "engine",
        SimpleNamespace(
            config=config,
            core_mgr=SimpleNamespace(kv_event_sources=kv_event_sources(config)),
        ),
    )
    return config


def _tcp_sources(ports):
    # 16-token KV blocks under DCP 2 hash 32 tokens per block.
    return {
        str(rank): {"endpoint": f"tcp://*:{port}", "topic": "kv", "block_size": 32}
        for rank, port in ports.items()
    }


def test_kv_event_sources_reports_every_dp_rank_publisher(monkeypatch):
    _kv_events_engine(monkeypatch, enable=True, endpoint="tcp://*:5557", topic="kv")
    sources = asyncio.run(api_server.kv_event_sources())
    assert sources == _tcp_sources({0: 5557, 1: 5558})
    assert "kv_event_sources" not in asyncio.run(api_server.server_info())


def test_kv_event_sources_keys_the_global_rank_on_a_later_node(monkeypatch):
    from atom.config import ParallelConfig

    # The second node of a DP=4 run: its engines are global ranks 2 and 3 and
    # bind their endpoints offset from rank 2, not from 0.
    parallel = ParallelConfig(
        data_parallel_size=4, data_parallel_size_local=2, data_parallel_rank=2
    )
    _kv_events_engine(
        monkeypatch, parallel, enable=True, endpoint="tcp://*:5557", topic="kv"
    )
    sources = asyncio.run(api_server.kv_event_sources())
    assert sources == _tcp_sources({2: 5559, 3: 5560})


@pytest.mark.parametrize("node_rank, first", [(0, 0), (2, 4)])
def test_kv_event_sources_lists_every_tp_rank_under_dp_attention(
    monkeypatch, node_rank, first
):
    from atom.config import ParallelConfig

    # DP-attention runs one engine, and so one publisher, per TP rank: DP=2
    # per node at TP=2 is four, numbered globally in TP units.
    parallel = ParallelConfig(
        data_parallel_size=2 + node_rank,
        data_parallel_size_local=2,
        data_parallel_rank=node_rank,
    )
    _kv_events_engine(
        monkeypatch,
        parallel,
        enable_dp_attention=True,
        tp=2,
        enable=True,
        endpoint="tcp://*:5557",
        topic="kv",
    )
    ranks = range(first, first + 4)
    sources = asyncio.run(api_server.kv_event_sources())
    assert sources == _tcp_sources({rank: 5557 + rank for rank in ranks})


def test_kv_event_sources_suffixes_ipc_endpoints_per_rank(monkeypatch):
    _kv_events_engine(monkeypatch, enable=True, endpoint="ipc:///tmp/kv")
    assert asyncio.run(api_server.kv_event_sources()) == {
        "0": {"endpoint": "ipc:///tmp/kv", "topic": "", "block_size": 32},
        "1": {"endpoint": "ipc:///tmp/kv_dp1", "topic": "", "block_size": 32},
    }


def test_kv_event_sources_offsets_the_replay_endpoint_per_rank(monkeypatch):
    _kv_events_engine(
        monkeypatch,
        enable=True,
        endpoint="tcp://*:5557",
        topic="kv",
        replay_endpoint="tcp://*:5600",
    )
    sources = asyncio.run(api_server.kv_event_sources())
    expected = _tcp_sources({0: 5557, 1: 5558})
    expected["0"]["replay_endpoint"] = "tcp://*:5600"
    expected["1"]["replay_endpoint"] = "tcp://*:5601"
    assert sources == expected


@pytest.mark.parametrize(
    "events", [{"enable": False}, {"enable": True, "publisher": "null"}]
)
def test_kv_event_sources_is_empty_without_a_publisher(monkeypatch, events):
    _kv_events_engine(monkeypatch, **events)
    assert asyncio.run(api_server.kv_event_sources()) == {}


@pytest.fixture
def fake_aiter(monkeypatch):
    """AITER's fp8 and arch as on gfx950: the Store namespace asks for both."""
    import torch

    package = types.ModuleType("aiter")
    package.dtypes = SimpleNamespace(d_dtypes={"fp8": torch.float8_e4m3fn})
    chip_info = types.ModuleType("aiter.jit.utils.chip_info")
    chip_info.get_gfx_runtime = lambda: "gfx950"
    for name, module in (
        ("aiter", package),
        ("aiter.jit", types.ModuleType("aiter.jit")),
        ("aiter.jit.utils", types.ModuleType("aiter.jit.utils")),
        ("aiter.jit.utils.chip_info", chip_info),
    ):
        monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.parametrize(
    "min_load, reported", [(None, 512), ("1024", 1024)], ids=["store-default", "env"]
)
def test_kv_event_sources_reports_the_store_keys_as_its_connector_builds_them(
    monkeypatch, fake_aiter, min_load, reported
):
    from atom.kv_transfer.offload.mooncake_store import keys

    if min_load is None:
        monkeypatch.delenv("OFFLOAD_MIN_LOAD_TOKENS", raising=False)
    else:
        monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", min_load)
    pools = {
        "rdma0": {"master": "10.0.0.1:50051", "metadata": "http://10.0.0.1:8080"},
        "rdma1": {"master": "10.0.0.1:50051", "metadata": "http://10.0.0.9:8080"},
        "rdma2": {"master": "10.0.0.3:50051", "metadata": "http://10.0.0.3:8080"},
    }
    store = {
        "kv_connector": "mooncake_store",
        "kv_role": "offload",
        "kv_connector_extra_config": {
            "mooncake_store.pools": pools,
            "mooncake_store.local_hostname": "10.0.0.2",
            "mooncake_store.chunk_tokens": 64,
        },
    }
    pd = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
    config = _kv_events_engine(
        monkeypatch,
        kv_transfer_config={"kv_connector": "multi", "connectors": [pd, store]},
        enable=True,
        endpoint="tcp://*:5557",
        topic="kv",
    )
    # The Store connector's own view of the config under `multi`.
    leaf = SimpleNamespace(**vars(config) | {"kv_transfer_config": store})
    expected = _tcp_sources({0: 5557, 1: 5558})
    for source in expected.values():
        source["offload"] = {
            "backend": "mooncake_store",
            "masters": ["10.0.0.1:50051", "10.0.0.3:50051"],
            "namespace": keys.store_namespace(leaf, 64),
            "chunk_tokens": 64,
            "world": 1,
            "min_load_tokens": reported,
            "chain_check": keys.chunk_hash_chain(range(64), 64).hex(),
        }
    assert asyncio.run(api_server.kv_event_sources()) == expected


def test_kv_event_sources_reports_the_pool_as_its_connector_shares_it(monkeypatch):
    from atom.kv_transfer.pool.umbp.pool import share_group_for
    from atom.kv_transfer.pool.umbp.settings import UmbpPoolSettings

    address = "unix:///tmp/umbp-l1/server.sock"
    pool = {
        "kv_connector": "umbp_pool",
        "kv_connector_extra_config": {"address": address, "share_ratio": 0.5},
    }
    config = _kv_events_engine(
        monkeypatch,
        kv_transfer_config=pool,
        enable=True,
        endpoint="tcp://*:5557",
        topic="kv",
    )
    # Every rank reports the pool alike, under the group its pool attaches to.
    settings = UmbpPoolSettings.from_transfer_config(pool)
    expected = _tcp_sources({0: 5557, 1: 5558})
    for source in expected.values():
        source["kv_pool"] = {
            "backend": "umbp_pool",
            "address": address,
            "group": share_group_for(config, settings),
            "transport": "ipc",
            "share_ratio": 0.5,
            "fetch": True,
        }
    assert asyncio.run(api_server.kv_event_sources()) == expected


# ---- --api-server-count: the worker side of api_server ----


def test_engine_routes_are_the_management_endpoints():
    # Registered with `_engine_route`: a worker relays exactly these to the
    # hub. Everything else, inference and /debug/gc_census included, is served
    # where it arrives, so a new route is local unless it says otherwise.
    assert api_server._ENGINE_ROUTES == {
        "/health",
        "/metrics",
        "/debug/mtp_stats",
        "/debug/cache_stats",
        "/debug/state_checksum",
        "/kv_transfer_info",
        "/kv_event_sources",
        "/server_info",
        "/model_weight/load",
        "/model_weight/stop",
        "/model_weight/restore",
        "/model_weight/status",
        "/start_profile",
        "/stop_profile",
        "/offload/lookups",
        "/recapture",
    }


def test_model_weight_routes_answer_what_the_launchs_daemon_says(monkeypatch):
    from fastapi.testclient import TestClient

    from atom.model_loader.weight_cache import session

    asked = []

    def change_weights(cmd, model, said):
        # What the daemon answers a `restore` with.
        said.update(undone=["EPLB"], storages_differed=0, bytes_rewritten=0)
        asked.append((cmd, model))
        return []

    monkeypatch.setattr(session, "change_weights", change_weights)
    client = TestClient(api_server.app)
    reply = client.post("/model_weight/restore").json()
    assert reply["success"] and reply["undone"] == ["EPLB"]
    assert (reply["storages_differed"], reply["bytes_rewritten"]) == (0, 0)
    assert client.post("/model_weight/stop").json()["success"]
    assert asked == [("restore", None), ("stop", None)]  # each route its own
    del asked[:]
    # Not a body that names a checkpoint: refused in the routes' own form.
    for body in (b"not json", b"[]", b'{"model_path": 3}'):
        reply = client.post("/model_weight/load", content=body)
        assert reply.status_code == 400 and reply.json()["success"] is False
    assert not asked
    reply = client.post("/model_weight/load", json={"model_path": "/b"})
    assert reply.status_code == 200 and reply.json()["success"]
    assert asked == [("load", "/b")]
    # Why the daemon did not load it is the answer, e.g. a server with a KV
    # connector, which takes no other weights: a refusal, 400, and the servers
    # are as they were.
    why = ["a server that has the weights cannot take others:", "a KV connector"]
    answered = {"stopped": False, "unfollowed": False, "failed": False}

    def not_done(cmd, model, said):
        said.update(answered)
        return why

    monkeypatch.setattr(session, "change_weights", not_done)
    refused = {"success": False, "message": "\n".join(why)}
    reply = client.post("/model_weight/load", json={"model_path": "/b"})
    assert reply.status_code == 400
    assert reply.json() == {**refused, "stopped": False, "server_not_resumed": False}
    # Not done after it began is no refusal: 500, and which servers serve
    # nothing until a load, as `status` says it.
    answered.update(stopped=True, unfollowed=True, failed=True)
    for route, body in (("load", {"model_path": "/b"}), ("restore", {}), ("stop", {})):
        reply = client.post(f"/model_weight/{route}", json=body)
        assert reply.status_code == 500
        assert reply.json() == {**refused, "stopped": True, "server_not_resumed": True}
    # Another stop or load under way is a conflict, to ask again: 409.
    answered.clear()
    answered.update(busy=True)
    reply = client.post("/model_weight/stop")
    assert reply.status_code == 409 and reply.json() == refused
    # A daemon that cannot be asked says nothing of its servers: 503, as
    # `status` answers then.
    answered.clear()
    answered.update(unreachable=True)
    reply = client.post("/model_weight/stop")
    assert reply.status_code == 503 and reply.json() == refused
    # A server whose weights are no daemon's: a refusal.
    answered.clear()
    reply = client.post("/model_weight/stop")
    assert reply.status_code == 400 and reply.json() == refused
    # A daemon that has gone is no server error of this route's.
    gone = {"error": "the daemon does not answer: FileNotFoundError()"}
    monkeypatch.setattr(session, "weights_status", lambda: gone)
    reply = client.get("/model_weight/status")
    assert reply.status_code == 503 and reply.json() == gone
    monkeypatch.setattr(session, "weights_status", lambda: None)
    assert client.get("/model_weight/status").status_code == 404
    held = {"model_path": "/c", "stopped": False, "servers": 1}
    monkeypatch.setattr(session, "weights_status", lambda: held)
    reply = client.get("/model_weight/status")
    assert reply.status_code == 200 and reply.json() == held


_APPLIED = {"applied": True, "enabled": False}


@pytest.mark.parametrize(
    "ranks,body,expected",
    [
        (None, {"enabled": False}, 503),
        ([_APPLIED] * 2, b"not json", 400),
        ([_APPLIED] * 2, {"enabled": "no"}, 400),
        (RuntimeError("rank 3 did not answer"), {"enabled": False}, 500),
        ([_APPLIED] * 2, {"enabled": False}, 200),
        ([_APPLIED, {"applied": False, "enabled": False}], {"enabled": False}, 409),
        ([_APPLIED, {"applied": True, "enabled": True}], {"enabled": False}, 409),
    ],
)
def test_offload_lookups_succeeds_only_when_every_rank_applied_it(
    monkeypatch, ranks, body, expected
):
    from fastapi.testclient import TestClient

    calls = []

    def switch(enabled):
        calls.append(enabled)
        if isinstance(ranks, Exception):
            raise ranks
        return ranks

    engine = None if ranks is None else SimpleNamespace(set_offload_lookups=switch)
    monkeypatch.setattr(api_server, "engine", engine)
    client = TestClient(api_server.app)
    if isinstance(body, bytes):
        reply = client.post("/offload/lookups", content=body)
    else:
        reply = client.post("/offload/lookups", json=body)
    assert reply.status_code == expected
    assert calls == ([False] if expected in (200, 409, 500) else [])
    if expected == 200:
        assert reply.json() == {"status": "success", "enabled": False, "ranks": ranks}
    if expected == 409:
        assert reply.json()["detail"] == {"enabled": False, "ranks": ranks}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Unix socket")
def test_worker_relays_engine_routes_to_the_hub_over_its_unix_socket(
    monkeypatch, tmp_path
):
    from aiohttp import web
    from fastapi.testclient import TestClient

    seen = []

    async def hub_handler(request):
        seen.append(
            (request.method, request.path, request.query_string, await request.read())
        )
        return web.json_response({"from": "hub"}, status=503)

    uds = str(tmp_path / "hub.sock")
    ready = threading.Event()
    stop = {}

    def serve():
        loop = asyncio.new_event_loop()
        hub = web.Application()
        hub.router.add_route("*", "/{tail:.*}", hub_handler)
        runner = web.AppRunner(hub)
        loop.run_until_complete(runner.setup())
        loop.run_until_complete(web.UnixSite(runner, uds).start())
        stop["loop"], stop["runner"] = loop, runner
        ready.set()
        loop.run_forever()
        loop.run_until_complete(runner.cleanup())
        loop.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    assert ready.wait(5)
    monkeypatch.setattr(api_server, "_frontend_hub_uds", uds)
    monkeypatch.setattr(api_server, "model_name", "m")
    client = TestClient(api_server.app)
    try:
        # Each TestClient call runs on a fresh loop; a worker has one.
        api_server._frontend_hub_session = None
        reply = client.get("/health?a=1&a=2")
        assert reply.status_code == 503 and reply.json() == {"from": "hub"}
        api_server._frontend_hub_session = None
        reply = client.post("/start_profile", content=b"x")
        assert reply.json() == {"from": "hub"}
        assert seen == [
            ("GET", "/health", "a=1&a=2", b""),
            ("POST", "/start_profile", "", b"x"),
        ]
        # Served by the worker itself, never relayed.
        api_server._frontend_hub_session = None
        assert client.get("/v1/models").json()["data"][0]["id"] == "m"
        assert client.get("/no/such/route").status_code == 404
        assert len(seen) == 2
    finally:
        api_server._frontend_hub_session = None
        stop["loop"].call_soon_threadsafe(stop["loop"].stop)
        thread.join(5)


def test_health_is_unavailable_once_a_frontend_worker_dies(monkeypatch):
    from fastapi.testclient import TestClient

    from atom.model_engine.recapture import EngineRecapture

    monkeypatch.setattr(
        api_server,
        "engine",
        SimpleNamespace(
            _recapture=EngineRecapture(),
            core_mgr=SimpleNamespace(is_healthy=lambda: True, latest_metrics={}),
        ),
    )
    dead = []
    monkeypatch.setattr(
        api_server, "_frontend_hub", SimpleNamespace(dead_workers=lambda: dead)
    )
    client = TestClient(api_server.app)
    assert client.get("/health").status_code == 200
    dead.append(2)
    reply = client.get("/health")
    assert reply.status_code == 503 and "[2]" in reply.json()["detail"]


def test_health_is_unavailable_once_the_weights_are_lost(monkeypatch):
    from fastapi.testclient import TestClient

    from atom.model_engine.recapture import EngineRecapture

    monkeypatch.setattr(
        api_server,
        "engine",
        SimpleNamespace(
            _recapture=EngineRecapture(),
            core_mgr=SimpleNamespace(is_healthy=lambda: True, latest_metrics={}),
        ),
    )
    lost = []
    session = api_server.weight_session
    monkeypatch.setattr(session, "lost", lambda: lost[0] if lost else None)
    client = TestClient(api_server.app)
    assert client.get("/health").status_code == 200
    # Stopped by its weight cache daemon, which then went: it serves no more.
    lost.append("its weight cache daemon has gone")
    reply = client.get("/health")
    assert reply.status_code == 503 and "has gone" in reply.json()["detail"]


def test_hub_flush_runs_even_when_the_local_flush_fails():
    # The engine output thread's flush with a hub. A failing local flush must
    # not keep the step's outputs from the workers' clients.
    calls = []

    def local():
        calls.append("local")
        raise RuntimeError("local flush")

    hub = SimpleNamespace(flush=lambda: calls.append("hub"))
    flush = api_server.chain_flush(local, hub.flush)
    with pytest.raises(RuntimeError):
        flush()
    assert calls == ["local", "hub"]
    calls.clear()
    api_server.chain_flush(None, hub.flush)()
    assert calls == ["hub"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Unix socket")
def test_relay_answers_503_while_the_hub_is_not_serving(monkeypatch, tmp_path):
    # Workers are serving before the hub binds its socket (and after it exits).
    from fastapi.testclient import TestClient

    monkeypatch.setattr(api_server, "_frontend_hub_uds", str(tmp_path / "none.sock"))
    api_server._frontend_hub_session = None
    try:
        reply = TestClient(api_server.app).get("/health")
    finally:
        api_server._frontend_hub_session = None
    assert reply.status_code == 503
    assert reply.json()["detail"] == "Engine hub is not serving"


class TestPreparePrompt:
    """`_prepare_prompt`: render and tokenize the engine's way, on the
    executor, for /v1/messages and /v1/responses. Never cut to the context."""

    @pytest.fixture
    def prepare(self, monkeypatch):
        from atom.model_engine.segment_tokenizer import PrefixEncoding

        encoded = {}

        def encode_prompt(text):
            # One id per character; with a block-hash chain when asked.
            ids = list(range(len(text)))
            return PrefixEncoding(ids, "chain") if encoded.get("chain") else ids

        monkeypatch.setattr(
            api_server,
            "engine",
            SimpleNamespace(
                config=SimpleNamespace(max_model_len=100),
                io_processor=SimpleNamespace(encode_prompt=encode_prompt),
            ),
        )
        monkeypatch.setattr(api_server, "custom_message_encoder", None)
        monkeypatch.setattr(
            api_server,
            "apply_chat_template",
            lambda _tok, _enc, messages, **kwargs: messages,
        )

        def run(prompt, chain=False):
            encoded["chain"] = chain
            return api_server._prepare_prompt(
                prompt, {}, tools=None, preserve_tool_call_arguments=False
            )

        return run

    def test_a_prompt_goes_to_the_engine_as_encoded(self, prepare):
        engine_input, text = prepare("x" * 50, chain=True)
        # The engine's own encoding, chain included, so preprocess reuses it.
        assert isinstance(engine_input.token_ids, array.array)
        assert list(engine_input.token_ids) == list(range(50))
        assert engine_input.block_hashes == "chain"
        assert text == "x" * 50

    def test_an_over_long_prompt_is_not_cut(self, prepare):
        # 100-token context: the prompt is left whole for admission to refuse.
        engine_input, text = prepare("x" * 150)
        assert list(engine_input) == list(range(150))
        assert text == "x" * 150


class TestDeploymentDefaultOutputCap:
    @pytest.mark.parametrize("explicit", [False, True])
    def test_small_deployment_distinguishes_default_from_explicit(
        self, monkeypatch, explicit
    ):
        from types import SimpleNamespace as NS

        monkeypatch.setattr(
            api_server, "_get_engine_config", lambda: NS(max_model_len=4096)
        )
        monkeypatch.setattr(api_server, "custom_message_encoder", None)
        kwargs = {
            "temperature": 1.0,
            "max_tokens": 8192,
            "stop_strings": None,
            "ignore_eos": False,
            "max_tokens_is_default": not explicit,
        }
        if explicit:
            with pytest.raises(ValueError, match="max_tokens must be <= 4096"):
                api_server._build_sampling_params(**kwargs)
            return
        sampling = api_server._build_sampling_params(**kwargs)
        assert sampling.max_tokens == 4096
        monkeypatch.setattr(api_server, "_get_engine_max_model_len", lambda: 4096)
        monkeypatch.setattr(api_server, "_get_engine_max_pool_tokens", lambda: None)
        seq = NS(num_prompt_tokens=100, max_tokens=sampling.max_tokens)
        api_server._validate_sequence_context_length(seq, sampling)
        assert seq.max_tokens == 3996

    @pytest.mark.parametrize("prompt", [4096, 4097])
    def test_full_prompt_is_not_given_zero_or_negative_output(
        self, monkeypatch, prompt
    ):
        from types import SimpleNamespace as NS

        monkeypatch.setattr(api_server, "_get_engine_max_model_len", lambda: 4096)
        with pytest.raises(ValueError, match="no context space"):
            api_server._validate_sequence_context_length(
                NS(num_prompt_tokens=prompt, max_tokens=4096),
                NS(max_tokens_is_default=True),
            )

    def test_explicit_cap_is_not_silently_reduced_after_tokenization(self, monkeypatch):
        from types import SimpleNamespace as NS

        monkeypatch.setattr(api_server, "_get_engine_max_model_len", lambda: 4096)
        seq = NS(num_prompt_tokens=4000, max_tokens=512)
        with pytest.raises(ValueError, match="maximum context length"):
            api_server._validate_sequence_context_length(
                seq, NS(max_tokens_is_default=False)
            )
        assert seq.max_tokens == 512


@pytest.mark.parametrize(
    "keeps, needs_strings, preserve",
    [(True, False, True), (False, True, True), (False, False, False)],
    ids=["kimi-k3", "concatenating-template", "mapping-template"],
)
def test_reasoning_and_tool_setup_publishes_every_module_global(
    monkeypatch, keeps, needs_strings, preserve
):
    # Front-end workers run this split-out part of main(); an assignment
    # without its `global` would set a local and leave the module default.
    names = (
        "reasoning_dialect",
        "model_starts_in_reasoning",
        "reasoning_toggle",
        "tool_call_parser_cls",
        "preserve_tool_call_arguments",
        "required_tool_channel",
        "mid_system_supported",
        "tool_results_sorted",
    )
    for name in names:
        monkeypatch.setattr(api_server, name, "unset", raising=False)
    dialect = SimpleNamespace(think_end_marker="</think>")
    stubs = {
        "chat_template_source": lambda *_a: "template",
        "resolve_dialect": lambda *_a: (dialect, True),
        "render_probe_prompt": lambda *_a, **_kw: "probe",
        "template_opens_reasoning_implicitly": lambda *_a: True,
        "resolve_reasoning_toggle": lambda *_a: ("thinking", False, True),
        "resolve_tool_call_parser": lambda *_a, **_kw: "parser",
        "template_keeps_tool_call_arguments": lambda *_a: keeps,
        "template_needs_tool_call_argument_strings": lambda *_a: needs_strings,
        "required_call_channel": lambda *_a: "channel",
        "template_takes_mid_system": lambda *_a: False,
        # Asked with the arguments in the form requests will carry them.
        "template_sorts_tool_results": lambda *_a, argument_strings: argument_strings,
    }
    for name, stub in stubs.items():
        monkeypatch.setattr(api_server, name, stub)
    monkeypatch.setattr(api_server, "tokenizer", object())
    monkeypatch.setattr(api_server, "custom_message_encoder", None)

    api_server._setup_reasoning_and_tools(
        SimpleNamespace(tool_call_parser="auto", model="m")
    )

    assert api_server.reasoning_dialect is dialect
    assert api_server.model_starts_in_reasoning is True
    assert api_server.reasoning_toggle == ("thinking", False, True)
    assert api_server.tool_call_parser_cls == "parser"
    assert api_server.preserve_tool_call_arguments is preserve
    assert api_server.required_tool_channel == "channel"
    assert api_server.mid_system_supported is False
    assert api_server.tool_results_sorted is preserve


# --api-server-count > 1: the front-end workers are spawned with jemalloc
# preloaded, and only they are.


@pytest.fixture
def no_preload(monkeypatch):
    monkeypatch.delenv("LD_PRELOAD", raising=False)


def test_preload_is_set_only_while_the_workers_are_spawned(monkeypatch, no_preload):
    monkeypatch.setattr(api_server, "_find_jemalloc", lambda: "libjemalloc.so.2")
    with api_server._frontend_allocator_env() as lib:
        assert lib == "libjemalloc.so.2"
        assert os.environ["LD_PRELOAD"] == "libjemalloc.so.2"
    assert "LD_PRELOAD" not in os.environ


def test_an_existing_preload_is_kept_behind_jemalloc_and_restored(monkeypatch):
    monkeypatch.setenv("LD_PRELOAD", "/lib/libother.so")
    monkeypatch.setattr(api_server, "_find_jemalloc", lambda: "libjemalloc.so.2")
    with api_server._frontend_allocator_env():
        assert os.environ["LD_PRELOAD"] == "libjemalloc.so.2:/lib/libother.so"
    assert os.environ["LD_PRELOAD"] == "/lib/libother.so"


def test_a_preload_that_already_has_jemalloc_is_left_alone(monkeypatch):
    monkeypatch.setenv("LD_PRELOAD", "/opt/libjemalloc.so.2")
    monkeypatch.setattr(
        api_server, "_find_jemalloc", lambda: pytest.fail("must not search")
    )
    with api_server._frontend_allocator_env() as lib:
        assert lib == "/opt/libjemalloc.so.2"
    assert os.environ["LD_PRELOAD"] == "/opt/libjemalloc.so.2"


def test_without_jemalloc_the_workers_keep_glibc(monkeypatch, no_preload, caplog):
    monkeypatch.setattr(api_server, "_find_jemalloc", lambda: None)
    with api_server._frontend_allocator_env() as lib:
        assert lib is None
        assert "LD_PRELOAD" not in os.environ
    assert "LD_PRELOAD" not in os.environ
    assert any("libjemalloc.so.2 not found" in r.message for r in caplog.records)


def test_the_preload_is_restored_when_a_spawn_fails(monkeypatch, no_preload):
    monkeypatch.setattr(api_server, "_find_jemalloc", lambda: "libjemalloc.so.2")
    with pytest.raises(RuntimeError), api_server._frontend_allocator_env():
        raise RuntimeError("spawn failed")
    assert "LD_PRELOAD" not in os.environ


def test_the_workers_are_started_with_jemalloc_preloaded(monkeypatch, no_preload):
    # The spawn loop must run inside _frontend_allocator_env: each worker
    # inherits LD_PRELOAD as it is when its start() runs.
    preload_at_start = []

    class FakeProcess:
        def __init__(self, **kwargs):
            self.pid = len(preload_at_start)

        def start(self):
            preload_at_start.append(os.environ.get("LD_PRELOAD"))

    class FakeHub:
        admin_uds = "/tmp/hub.sock"
        stats = None

        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        def connection_info(self, index):
            return {"index": index}

        def wait_for_workers(self, processes):
            pass

        def flush(self):
            pass

    from atom.entrypoints.openai import frontend_workers

    monkeypatch.setattr(frontend_workers, "FrontendHub", FakeHub)
    monkeypatch.setattr(
        "multiprocessing.get_context",
        lambda method: SimpleNamespace(Process=FakeProcess),
    )
    monkeypatch.setattr(
        api_server,
        "engine",
        SimpleNamespace(
            core_mgr=SimpleNamespace(_flush_stream_batch_fn=None),
            config=None,
            prepare_structured_request=None,
        ),
    )
    monkeypatch.setattr(
        api_server._metrics_exporter, "attach_frontend_board", lambda stats: None
    )
    monkeypatch.setattr(api_server, "_find_jemalloc", lambda: "libjemalloc.so.2")
    monkeypatch.setattr(api_server, "_frontend_hub", None)
    args = SimpleNamespace(api_server_count=2, host="0.0.0.0", server_port=8000)

    api_server._start_frontend_workers(args)

    assert preload_at_start == ["libjemalloc.so.2", "libjemalloc.so.2"]
    assert "LD_PRELOAD" not in os.environ


def test_the_loaded_allocator_is_read_from_the_process_maps(tmp_path):
    maps = tmp_path / "maps"
    libc = "7f00-7f01 r-xp 00000000 08:01 1 /usr/lib/x86_64-linux-gnu/libc.so.6\n"
    jemalloc = "7f02-7f03 r-xp 00000000 08:01 2 /usr/lib/libjemalloc.so.2\n"
    maps.write_text(libc + jemalloc)
    assert api_server._loaded_allocator(maps) == "/usr/lib/libjemalloc.so.2"
    maps.write_text(libc)
    assert api_server._loaded_allocator(maps) == "glibc malloc"
