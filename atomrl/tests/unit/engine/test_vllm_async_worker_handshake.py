# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``VLLMEngine`` and the online vLLM worker finish their FIFO handshake.

The trainer reads ``ready`` from the response FIFO before it opens the command
FIFO, so the worker must send ``ready`` before it blocks opening the command
FIFO. In the other order each side waits for the other and the rollout hangs
at worker start.

This runs the real ``VLLMEngine`` start path against the real
``vllm_async_worker.py`` subprocess over real FIFOs. The worker process gets
``torch`` and ``vllm`` stand-ins on ``PYTHONPATH``: no GPU, no vLLM install.
"""

from __future__ import annotations

import os
import signal
import tempfile
import textwrap

import pytest
from atomrl.core.config import VLLMConfig
from atomrl.engine.inference.vllm_engine import VLLMEngine

_TIMEOUT_S = 15

_STUBS = {
    "torch/__init__.py": """
        from types import SimpleNamespace

        cuda = SimpleNamespace(empty_cache=lambda: None)
    """,
    "vllm/__init__.py": """
        class SamplingParams:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
    """,
    "vllm/engine/__init__.py": "",
    "vllm/engine/arg_utils.py": """
        class AsyncEngineArgs:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
    """,
    "vllm/v1/__init__.py": "",
    "vllm/v1/engine/__init__.py": "",
    "vllm/v1/engine/async_llm.py": """
        class AsyncLLM:
            @classmethod
            def from_engine_args(cls, engine_args):
                return cls()

            async def collective_rpc(self, method, kwargs=None):
                return None

            async def reset_prefix_cache(self):
                return None

            def shutdown(self):
                pass
    """,
}


def _on_alarm(signum, frame):
    pytest.fail(
        f"no FIFO handshake with the vLLM worker within {_TIMEOUT_S}s: "
        "trainer and worker each wait for the other"
    )


def test_online_worker_handshake_completes(tmp_path, monkeypatch) -> None:
    stubs = tmp_path / "stubs"
    for rel, source in _STUBS.items():
        path = stubs / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source))
    pythonpath = [str(stubs), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in pythonpath if p))
    monkeypatch.setenv("LUMEN_VLLM_ASYNC", "1")
    # The FIFO pair goes under tmp_path.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    engine = VLLMEngine(config=VLLMConfig(), model_name="stub-model")
    # Blocking FIFO calls return with the alarm's failure instead of hanging.
    previous = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(_TIMEOUT_S)
    try:
        engine.wake_up()
        assert engine.is_awake
        # The command FIFO is open on both sides: a command round-trips.
        reply = engine._send_cmd({"cmd": "reload", "model_path": "stub-model"})
        assert reply == {"status": "ok"}
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        engine.shutdown()
