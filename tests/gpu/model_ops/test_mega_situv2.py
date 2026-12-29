# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`MegaFusedExperts` on Kimi-K3's SiTUv2 experts at EP8 (8 GPUs, relaunched
under torchrun), synthetic MXFP4 weights: a small-input and a large-input step
against an fp32 SiTUv2 reference, two layers sharing the instance."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

MODEL_DIM, INTER_DIM, NUM_EXPERTS, TOP_K = 3584, 3072, 896, 16
BETA, LINEAR_BETA = 4.0, 25.0
CAPACITY = 2048
NUM_TOKENS = (64, 2048)
# MXFP8 activations against fp32 ones. The same reference with SiLU gating must
# be further away than SILU_BOUND, or the test could not tell the two apart.
BOUND, SILU_BOUND = 0.08, 0.3


@pytest.mark.multi_gpu(8)
@pytest.mark.arch("gfx950")
def test_mega_situv2_matches_the_fp32_reference_on_gfx950():
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=8",
        os.path.abspath(__file__),
    ]
    done = subprocess.run(
        cmd, check=False, capture_output=True, text=True, timeout=3600
    )
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    print(done.stdout[-4000:])  # the per-check lines, under pytest -s


# -- worker (one process per GPU) ----------------------------------------------


def _situv2(gate, up):
    import torch

    gate = BETA * torch.tanh(gate / BETA) * torch.sigmoid(gate)
    return gate * LINEAR_BETA * torch.tanh(up / LINEAR_BETA)


def _silu(gate, up):
    import torch

    return torch.nn.functional.silu(gate) * up


def _reference(weights, rank, x, topk_weights, topk_ids, activation):
    """This rank's rows of the fp32 MoE output over every rank's experts."""
    import torch
    import torch.distributed as dist
    from test_tp_mega_moe import _dequant4

    def gather(tensor):
        parts = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
        dist.all_gather(parts, tensor)
        return torch.cat(parts)

    num_tokens = x.shape[0]
    x, topk_weights, topk_ids = map(gather, (x, topk_weights, topk_ids))
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    w1, w1_scale, w2, w2_scale = weights
    for expert in range(w1.shape[0]):
        tokens, slots = (topk_ids == rank * w1.shape[0] + expert).nonzero(as_tuple=True)
        gate_up = _dequant4(w1[expert], w1_scale[expert], 2 * INTER_DIM, MODEL_DIM)[0]
        down = _dequant4(w2[expert], w2_scale[expert], MODEL_DIM, INTER_DIM)[0]
        gate, up = (x[tokens].float() @ gate_up.t()).chunk(2, dim=-1)
        hidden = activation(gate, up) @ down.t()
        out.index_add_(0, tokens, hidden * topk_weights[tokens, slots, None])
    dist.all_reduce(out)
    return out[rank * num_tokens : (rank + 1) * num_tokens]


def _worker():
    import torch
    import torch.distributed as dist
    from aiter import ActivationType
    from aiter.dist import parallel_state
    from mori import shmem
    from test_tp_mega_moe import _quant_experts

    from atom.model_ops.fused_moe import flydsl_mega_experts as mega
    from atom.utils import forward_context

    rank, ep_size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("cpu:gloo,cuda:nccl", device_id=device)
    torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)
    shmem.shmem_torch_process_group_init("default")
    # What `mega_route` reads of the EP group, and `_max_tokens_hint` of the step.
    manager = SimpleNamespace(rank=rank, world_size=ep_size)
    ep_group = SimpleNamespace(
        device_communicator=SimpleNamespace(all2all_manager=manager)
    )
    parallel_state.get_ep_group = lambda: ep_group
    step = SimpleNamespace(running_tokens=0, running_tokens_are_unified=True)
    forward_context.get_forward_context = lambda: SimpleNamespace(context=step)

    def rel_l2(out, reference):
        sums = torch.stack(
            [(out.float() - reference).square().sum(), reference.square().sum()]
        )
        dist.all_reduce(sums)
        return float((sums[0] / sums[1]).sqrt())

    local_num_experts = NUM_EXPERTS // ep_size
    layers = []
    for layer_id in range(2):
        seed = 10_000 * (1 + rank) + 1_000 * layer_id
        w1, w1_scale = _quant_experts(
            local_num_experts,
            2 * INTER_DIM,
            MODEL_DIM,
            MODEL_DIM**-0.25,
            seed,
            device,
        )
        w2, w2_scale = _quant_experts(
            local_num_experts,
            MODEL_DIM,
            INTER_DIM,
            INTER_DIM**-0.25,
            seed + 500,
            device,
        )
        w1_scale = w1_scale.view(local_num_experts, 2 * INTER_DIM, -1)
        w2_scale = w2_scale.view(local_num_experts, MODEL_DIM, -1)
        layer = SimpleNamespace(
            prefix=f"model.layers.{layer_id}.experts",
            activation=ActivationType.Situv2,
            activation_situ_beta=BETA,
            activation_situ_linear_beta=LINEAR_BETA,
            local_num_experts=local_num_experts,
            moe_parallel_config=SimpleNamespace(pcp_merge=False),
            _shared_in_expert=None,
            w13_weight=w1,
            w13_weight_scale=w1_scale,
            w2_weight=w2,
            w2_weight_scale=w2_scale,
        )
        mega.register_mega_layer(layer)
        mega.build_mega_weights(layer)
        experts = mega.MegaFusedExperts(
            layer, model_dim=MODEL_DIM, inter_dim=INTER_DIM, mtpr=CAPACITY
        )
        layers.append((experts, (w1, w1_scale, w2, w2_scale)))

    failed = False
    for num_tokens in NUM_TOKENS:
        step.running_tokens = num_tokens
        generator = torch.Generator(device=device).manual_seed(num_tokens + rank)
        x = torch.randn(
            (num_tokens, MODEL_DIM),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        scores = torch.randn(
            (num_tokens, NUM_EXPERTS), device=device, generator=generator
        )
        values, topk_ids = scores.topk(TOP_K, dim=-1)
        topk_weights = values.softmax(dim=-1).contiguous()
        for layer_id, (experts, weights) in enumerate(layers):
            out = experts(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids.contiguous(),
                global_num_experts=NUM_EXPERTS,
                activation=ActivationType.Situv2,
            ).clone()
            inputs = (weights, rank, x, topk_weights, topk_ids.contiguous())
            error = rel_l2(out, _reference(*inputs, _situv2))
            silu_error = rel_l2(out, _reference(*inputs, _silu))
            ok = error <= BOUND and silu_error >= SILU_BOUND
            failed |= not ok
            if rank == 0:
                print(
                    f"num_tokens={num_tokens} layer={layer_id} "
                    f"relL2 vs SiTUv2={error:.4f} (bound {BOUND}) "
                    f"vs SiLU={silu_error:.4f} (at least {SILU_BOUND}) "
                    f"{'ok' if ok else 'FAIL'}",
                    flush=True,
                )
    assert len(mega._MEGA_CACHE) == 1, "the two layers share one instance"
    dist.barrier()
    shmem.shmem_finalize()
    dist.destroy_process_group()
    sys.exit(int(failed))


if __name__ == "__main__":
    _worker()
