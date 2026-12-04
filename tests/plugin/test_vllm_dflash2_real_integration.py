# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Real pinned-vLLM DFlash2 integration; opt in on a large gfx950 GPU."""

import os
import socket
import sys
import time

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv("ATOM_RUN_VLLM_DFLASH2_REAL_INTEGRATION") != "1",
    reason="set ATOM_RUN_VLLM_DFLASH2_REAL_INTEGRATION=1 on gfx950",
)


def _free_tcp_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def isolated_atom_imports():
    existing_modules = dict(sys.modules)
    existing_atom_namespaces = {
        name: dict(vars(module))
        for name, module in existing_modules.items()
        if name == "atom" or name.startswith("atom.")
    }
    quant_spec = existing_modules.get("atom.quant_spec")
    lazy_aiter_values = (
        {
            value: value._value
            for value in vars(quant_spec).values()
            if hasattr(value, "_attr") and hasattr(value, "_value")
        }
        if quant_spec is not None
        else {}
    )
    yield
    for name in list(sys.modules):
        if name not in existing_modules and (
            name == "atom"
            or name.startswith(("atom.", "aiter.", "triton.", "flydsl."))
        ):
            sys.modules.pop(name, None)
    sys.modules.update(existing_modules)
    for name, namespace in existing_atom_namespaces.items():
        module = existing_modules[name]
        vars(module).clear()
        vars(module).update(namespace)
    for lazy, value in lazy_aiter_values.items():
        lazy._value = value


def test_real_pinned_vllm_worker_constructs_loads_and_profiles(
    monkeypatch, isolated_atom_imports
):
    from vllm.config import (
        DeviceConfig,
        ModelConfig,
        ParallelConfig,
        SpeculativeConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.model_loader import utils as model_loader_utils
    from vllm.model_executor.models import registry
    from vllm.model_executor.models.interfaces import supports_eagle3
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    import atom.plugin.vllm.models.dflash2 as wrapper
    from atom.plugin.vllm.register import register_model

    assert torch.cuda.is_available()
    assert "gfx950" in torch.cuda.get_device_properties(0).gcnArchName
    torch.cuda.set_device(0)

    target = ModelConfig(
        model="Qwen/Qwen3.8-27B",
        skip_tokenizer_init=False,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=128,
    )
    parallel = ParallelConfig(tensor_parallel_size=1, pipeline_parallel_size=1)
    speculative = SpeculativeConfig(
        model="incoai/Qwen3.8-27B-DFlash2",
        method="dflash",
        num_speculative_tokens=7,
        target_model_config=target,
        target_parallel_config=parallel,
    )
    vllm_config = VllmConfig(
        model_config=target,
        parallel_config=parallel,
        speculative_config=speculative,
        device_config=DeviceConfig(device="cuda"),
    )

    register_model()
    # ModelConfig inspection happened before plugin registration in this
    # in-process test. Clear vLLM's architecture memo so load_model resolves
    # the registered ATOM target, exactly as a normal plugin-started worker does.
    model_loader_utils._MODEL_ARCH_BY_HASH.clear()
    registry._try_inspect_model_cls.cache_clear()
    assert (
        registry.ModelRegistry._try_inspect_model_cls("DFlash2DraftModel") is not None
    )

    start = time.perf_counter()
    free_before, total_memory = torch.cuda.mem_get_info()
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{_free_tcp_port()}",
            local_rank=0,
            backend="nccl",
        )
        initialize_model_parallel(1, 1)
        try:
            runner = GPUModelRunner(vllm_config, torch.device("cuda"))
            runner.load_model(load_dummy_weights=True)
            torch.cuda.synchronize()
            free_after_load, _ = torch.cuda.mem_get_info()

            assert type(runner.model).__module__.startswith(
                "atom.plugin.vllm.models.qwen3_5"
            )
            assert supports_eagle3(runner.model)
            target_language_model = runner.model.get_language_model()
            assert target_language_model.model.aux_hidden_state_layers == (
                6,
                20,
                34,
                48,
                62,
            )
            draft = runner.speculator.model
            assert isinstance(draft, wrapper.DFlash2Qwen3ForCausalLM)
            convolutions = [
                module
                for module in draft.modules()
                if isinstance(module, wrapper.ATOMDFlashGroupedConv)
            ]
            assert len(draft.model.layers) == 5
            assert len(convolutions) == 10

            first = convolutions[0]
            base = torch.full(
                first.base_kernel.shape,
                0.25,
                dtype=first.base_kernel.dtype,
            )
            projection = torch.full(
                first.kernel_projection.weight.shape,
                0.001,
                dtype=first.kernel_projection.weight.dtype,
            )
            draft.load_weights(
                iter(
                    [
                        ("layers.0.attention_conv.base_kernel", base),
                        (
                            "layers.0.attention_conv.kernel_projection.weight",
                            projection,
                        ),
                    ]
                )
            )
            assert torch.all(first.base_kernel == 0.25)
            expected_projection = torch.tensor(
                0.001,
                dtype=first.kernel_projection.weight.dtype,
                device="cuda",
            )
            assert torch.all(first.kernel_projection.weight == expected_projection)

            monkeypatch.setattr(
                torch.ops.vllm,
                "dflash2_grouped_conv",
                lambda *_args, **_kwargs: pytest.fail(
                    "torch.ops.vllm.dflash2_grouped_conv was called"
                ),
            )
            hidden = torch.randn(
                8,
                5120,
                dtype=torch.bfloat16,
                device="cuda",
            )
            executed_sites = 0
            for convolution in convolutions:
                prepared, coefficients = convolution.prepare(hidden)
                output = convolution.finish(prepared, coefficients)
                assert output.shape == hidden.shape
                executed_sites += 2
            assert executed_sites == 20

            target_outputs = []

            def capture_target_output(_module, _args, output):
                target_outputs.append(output)

            hook = runner.model.register_forward_hook(capture_target_output)
            try:
                runner.profile_run(randomize_inputs=True)
            finally:
                hook.remove()
            torch.cuda.synchronize()
            target_output = next(
                output
                for output in reversed(target_outputs)
                if isinstance(output, tuple)
                and len(output) == 2
                and isinstance(output[1], list)
            )
            final_hidden, taps = target_output
            assert final_hidden.ndim == 2
            assert len(taps) == 5
            assert all(tap.shape == final_hidden.shape for tap in taps)
            print(
                "DFlash2 real integration:",
                f"allocated_gib={(free_before - free_after_load) / 2**30:.2f}",
                f"total_gib={total_memory / 2**30:.2f}",
                f"elapsed_s={time.perf_counter() - start:.2f}",
                f"target={type(runner.model).__module__}.{type(runner.model).__name__}",
                f"draft={type(draft).__module__}.{type(draft).__name__}",
            )
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()
