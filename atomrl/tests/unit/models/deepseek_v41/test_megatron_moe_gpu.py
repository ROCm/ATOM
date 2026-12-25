# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""R3 through Megatron's own router, on one GPU: replaying the experts a forward picked gives
that forward bit for bit, and replaying others does not."""

import socket

import pytest
import torch


def _dsv4_megatron_missing() -> str | None:
    """Why this process has no Megatron-Core with the DeepSeek-V4 patch
    (atomrl.lumen.patches.source.dsv4), or None. Another test's stand-in for megatron in
    ``sys.modules`` counts as none."""
    try:
        from megatron.core import parallel_state
        from megatron.core.transformer.transformer_config import TransformerConfig
    except ImportError as e:
        return f"no megatron-core: {e}"
    if not hasattr(parallel_state, "initialize_model_parallel"):
        return "megatron.core here is another test's stand-in"
    if "activation_func_clamp_shared_expert" not in getattr(
        TransformerConfig, "__dataclass_fields__", {}
    ):
        return "megatron-core without the DeepSeek-V4 patch"
    return None


pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="builds Megatron's MoE on a GPU"
    ),
    pytest.mark.skipif(
        _dsv4_megatron_missing() is not None,
        reason=f"needs DeepSeek-V4's Megatron-Core ({_dsv4_megatron_missing()})",
    ),
]


@pytest.fixture(scope="module")
def one_rank():
    missing = _dsv4_megatron_missing()
    if missing is not None:
        pytest.skip(f"needs DeepSeek-V4's Megatron-Core ({missing})")
    import torch.distributed as dist
    from megatron.core import parallel_state as mpu
    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed

    if not dist.is_initialized():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        dist.init_process_group(
            "nccl", init_method=f"tcp://127.0.0.1:{port}", world_size=1, rank=0
        )
    torch.cuda.set_device(0)
    mpu.initialize_model_parallel(1, 1, expert_model_parallel_size=1)
    model_parallel_cuda_manual_seed(0)
    yield
    mpu.destroy_model_parallel()
    dist.destroy_process_group()


def test_replaying_the_picked_experts_reproduces_the_forward_and_other_experts_do_not(
    one_rank,
):
    from atomrl.models.deepseek_v41.megatron_moe import MegatronMoE, moe_config
    from megatron.core.transformer.moe.router_replay import (
        RouterReplay,
        RouterReplayAction,
    )

    from tests.unit.models.deepseek_v41.test_model_vs_reference import _config

    RouterReplay.clear_global_router_replay_instances()
    cfg = _config((600,))
    tfcfg = moe_config(
        cfg,
        ep=1,
        moe_enable_routing_replay=True,
        freeze_e_score_correction_bias=True,
        deterministic_mode=True,
        gradient_accumulation_fusion=False,
        perform_initialization=True,
    )
    moe = MegatronMoE(tfcfg, layer_number=3)
    x = torch.randn(1, 16, cfg.dim, device="cuda", dtype=torch.bfloat16)
    replay = moe.layer.router.router_replay
    try:
        replay.router_replay_action = RouterReplayAction.RECORD
        with torch.no_grad():
            natural = moe(x)
        picked = replay.recorded_topk_idx.clone()
        replay.router_replay_action = None
        with torch.no_grad():
            replayed = moe(x, picked.view(1, 16, -1))
            others = moe(x, ((picked + 1) % cfg.n_routed_experts).view(1, 16, -1))
        assert picked.shape == (16, cfg.n_activated_experts)
        assert torch.equal(replayed, natural)
        assert not torch.equal(others, natural)
    finally:
        RouterReplay.clear_global_router_replay_instances()
