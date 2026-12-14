# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Pre-quantized FP8 over the colocated CUDA-IPC weight-sync path.

The separated RDMA path has had ``fp8_quantize`` since it was written; the
colocated IPC path did not, which made ``weight_sync.fp8_quantize=true``
unreachable on a single node. These pin the sender half.
"""

from __future__ import annotations

import sys
import typing
from types import ModuleType, SimpleNamespace

import pytest
import torch
from atomrl.workers.actor_worker import AtomActorWorker

# The IPC send puts the weights on the device to quantize them.
pytestmark = pytest.mark.gpu


class _Sender:
    """Captures the (name, tensor) stream instead of putting it on a socket."""

    captured: typing.ClassVar[list[tuple[str, torch.Tensor]]] = []
    last_kwargs: typing.ClassVar[dict] = {}

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _Sender.last_kwargs = kwargs
        # main folds the real sender's counters into the returned timing dict.
        self.stats: dict[str, float] = {}
        _Sender.captured = []

    async def async_send_weights(self, stream):
        for name, tensor in stream:
            _Sender.captured.append((name, tensor))
        return True


@pytest.fixture
def worker(monkeypatch):
    fake_ray = ModuleType("ray")
    fake_ray.get_runtime_context = lambda: SimpleNamespace(get_job_id=lambda: "job-0")
    monkeypatch.setitem(sys.modules, "ray", fake_ray)

    fake_transfer = ModuleType("atomrl.engine.inference.bucketed_weight_transfer")
    fake_transfer.BucketedWeightSender = _Sender
    monkeypatch.setitem(
        sys.modules,
        "atomrl.engine.inference.bucketed_weight_transfer",
        fake_transfer,
    )

    # One 128x128 block per tensor keeps the scale grid at (1, 1).
    params = [
        ("model.layers.0.self_attn.q_proj.weight", torch.randn(128, 128).bfloat16()),
        ("model.layers.0.input_layernorm.weight", torch.randn(128).bfloat16()),
    ]
    w = object.__new__(AtomActorWorker)
    w.rank = 0
    w.config = SimpleNamespace()
    # main's double-buffered IPC sender accumulates into this; the real worker sets
    # it in __init__, which this fake bypasses.
    w._peak_carry_alloc = 0.0
    w._peak_carry_reserved = 0.0
    w._engine = SimpleNamespace(
        get_per_tensor_param=lambda *a, **kw: (iter(params), None),
        largest_export_tensor_bytes=lambda keep_fp32=False: 0,
        is_param_offload_enabled=False,
    )
    return w


def test_ipc_send_offloads_params_once_the_stream_is_sent(worker) -> None:
    offloaded_after = []
    worker._engine.is_param_offload_enabled = True
    worker._engine.to = lambda device, **kwargs: offloaded_after.append(
        (device, kwargs, len(_Sender.captured))
    )

    worker.update_weights_ipc_send()

    assert offloaded_after == [
        ("cpu", {"model": True, "optimizer": False, "grad": False}, 2)
    ]


def test_ipc_send_quantizes_when_asked(worker) -> None:
    stats = worker.update_weights_ipc_send(fp8_quantize=True)
    assert isinstance(stats, dict) and "total_s" in stats
    sent = dict(_Sender.captured)

    weight = sent["model.layers.0.self_attn.q_proj.weight"]
    assert weight.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    # The dequant scale travels with it, or the rollout cannot use the weight.
    assert "model.layers.0.self_attn.q_proj.weight_scale_inv" in sent
    assert sent["model.layers.0.self_attn.q_proj.weight_scale_inv"].dtype == (
        torch.float32
    )
    # Norms stay BF16: quantizing them would be a correctness bug, not a saving.
    assert sent["model.layers.0.input_layernorm.weight"].dtype == torch.bfloat16


def test_ipc_send_to_a_rollout_loading_an_fp8_checkpoint_uses_its_layout(
    worker, tmp_path
) -> None:
    pytest.importorskip("atomrl.lumen.ops.quantize.blockwise2d_pow2")
    import json

    from safetensors.torch import save_file

    save_file(
        {
            "layers.0.attn.wq_a.weight": torch.zeros(128, 128).to(torch.float8_e4m3fn),
            "layers.0.attn.wq_a.scale": torch.ones(1, 1),
            "layers.0.ffn.gate.bias": torch.zeros(4),
        },
        str(tmp_path / "model.safetensors"),
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "fp8",
                    "fmt": "e4m3",
                    "weight_block_size": [128, 128],
                },
            }
        )
    )
    bias = torch.tensor([1e-3, -2.5e-4, 3.0, 1.0 + 2**-20])
    params = [
        ("layers.0.attn.wq_a.weight", torch.randn(128, 128).bfloat16()),
        ("layers.0.ffn.gate.bias", bias),
    ]
    worker.config = {
        "policy": {"model_name": str(tmp_path), "generation": {"vllm_cfg": {}}}
    }
    worker._engine = SimpleNamespace(
        get_per_tensor_param=lambda *a, **kw: (iter(params), None),
        is_param_offload_enabled=False,
    )

    worker.update_weights_ipc_send(fp8_quantize=True)
    sent = dict(_Sender.captured)

    assert set(sent) == {
        "layers.0.attn.wq_a.weight",
        "layers.0.attn.wq_a.scale",
        "layers.0.ffn.gate.bias",
    }
    assert sent["layers.0.attn.wq_a.weight"].dtype == torch.float8_e4m3fn
    assert sent["layers.0.attn.wq_a.scale"].dtype == torch.float32
    # The expert bias keeps its FP32 checkpoint dtype instead of the BF16 default.
    assert sent["layers.0.ffn.gate.bias"].dtype == torch.float32
    assert torch.equal(sent["layers.0.ffn.gate.bias"].cpu(), bias)


@pytest.mark.parametrize(
    "backend, rank, socket",
    [
        # ATOMRayServer._get_zmq_handle(rank % TP) of replica rank // TP.
        ("atom", 11, "replica-1-rank-3"),
        ("vllm", 11, "replica-11-rank-0"),
    ],
)
def test_ipc_send_addresses_the_tp_rank_of_the_backend_in_use(
    worker, backend, rank, socket
) -> None:
    worker.rank = rank
    worker._engine.get_per_tensor_param = lambda *a, **kw: ([], None)
    worker.config = {
        "policy": {
            "generation_backend": backend,
            "generation": {
                "atom_cfg": {"tensor_parallel_size": 8},
                "vllm_cfg": {"tensor_parallel_size": 1},
            },
        }
    }
    worker.update_weights_ipc_send()
    assert _Sender.last_kwargs["zmq_handle"] == (
        f"ipc:///tmp/lumen-colocate-zmq-job-0-{socket}.sock"
    )


def test_a_checkpoint_layouts_largest_sent_tensor_sizes_the_bucket() -> None:
    from atomrl.engine.inference.checkpoint_fp8_export import (
        CheckpointLayout,
        TensorSpec,
    )

    layout = CheckpointLayout(
        {
            "embed.weight": TensorSpec((2000, 64), torch.bfloat16),
            "layers.0.attn.wq_a.weight": TensorSpec((512, 128), torch.float8_e4m3fn),
            "layers.0.attn.wq_a.scale": TensorSpec((4, 1), torch.float32),
            # Not sent, so not what the bucket has to hold.
            "mtp.0.emb.weight": TensorSpec((4000, 64), torch.bfloat16),
        }
    )
    assert layout.max_sent_nbytes() == 2000 * 64 * 2


def test_an_atom_rollout_quantizing_online_is_not_sent_a_checkpoint_layout(
    worker,
) -> None:
    worker.config = {
        "policy": {
            "generation_backend": "atom",
            "model_name": "/no/such/checkpoint",
            "generation": {
                "atom_cfg": {
                    "online_quant_config": {"global_quant_config": "per_block_fp8"}
                },
                "vllm_cfg": {},
            },
        }
    }
    assert worker._rollout_fp8_checkpoint_layout() is None


def test_ipc_send_stays_bf16_by_default(worker) -> None:
    stats = worker.update_weights_ipc_send()
    assert isinstance(stats, dict) and "total_s" in stats
    sent = dict(_Sender.captured)

    assert sent["model.layers.0.self_attn.q_proj.weight"].dtype == torch.bfloat16
    assert not any(name.endswith("_scale_inv") for name in sent)
