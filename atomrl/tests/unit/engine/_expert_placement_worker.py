# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""torchrun worker: a MoE GPTModel with experts placed by a permutation vs contiguous.

Not collected by pytest. EP = world size. Both models load the same HF weights;
the placed one must export the same HF tensors and give bit-identical logits and
gradients (expert gradients matched by expert id). Prints ``PLACEMENT_OK``.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, os.environ["ATOMRL_ROOT"])

from atomrl.engine.training import moe_expert_placement as mep
from atomrl.engine.training.bridges.core import expert_local_index
from atomrl.engine.training.bridges.gpt import GPTMoEDims, megatron_to_hf
from atomrl.engine.training.megatron_native_engine import (
    _LAYER_RE,
    MegatronNativeEngine,
)
from atomrl.engine.training.moe_expert_placement import (
    ExpertPlacement,
    install_router_hooks,
)
from megatron.core import parallel_state as mpu
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig

LAYERS = 2
HIDDEN = 128
HEADS = 4
HEAD_DIM = 32
VOCAB = 256
N_EXPERTS = 32
TOPK = 4
MOE_FFN = 64
SEQ = 256


def _build_model(ep: int) -> GPTModel:
    tfcfg = TransformerConfig(
        num_layers=LAYERS,
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        num_query_groups=HEADS,
        kv_channels=HEAD_DIM,
        ffn_hidden_size=MOE_FFN,
        gated_linear_unit=True,
        activation_func=F.silu,
        add_bias_linear=False,
        add_qkv_bias=False,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        qk_layernorm=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        use_cpu_initialization=True,
        num_moe_experts=N_EXPERTS,
        moe_ffn_hidden_size=MOE_FFN,
        moe_router_topk=TOPK,
        moe_grouped_gemm=True,
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_router_dtype="fp64",
        moe_permute_fusion=True,
        moe_token_dispatcher_type="alltoall",
        expert_model_parallel_size=ep,
        expert_tensor_parallel_size=1,
    )
    spec = get_gpt_decoder_block_spec(tfcfg, use_transformer_engine=True)
    model = GPTModel(
        config=tfcfg,
        transformer_layer_spec=spec,
        vocab_size=VOCAB,
        max_sequence_length=SEQ,
        position_embedding_type="rope",
        share_embeddings_and_output_weights=False,
        parallel_output=False,
    )
    return model.cuda()


def _engine(ep: int, placement: ExpertPlacement | None) -> MegatronNativeEngine:
    engine = MegatronNativeEngine.__new__(MegatronNativeEngine)
    engine.module = _build_model(ep)
    engine._num_experts = N_EXPERTS
    engine._expert_placement = placement
    engine._dims = GPTMoEDims(
        num_layers=LAYERS,
        hidden=HIDDEN,
        num_heads=HEADS,
        num_kv_groups=HEADS,
        head_dim=HEAD_DIM,
        ffn=MOE_FFN,
        vocab=VOCAB,
        num_experts=N_EXPERTS,
        moe_ffn=MOE_FFN,
    )
    return engine


def _export(engine) -> list[tuple[str, torch.Tensor]]:
    return [
        (n, t.detach().cpu().clone())
        for n, t in megatron_to_hf(
            engine._full_megatron_named_params_moe(), engine._dims
        )
    ]


def _step(engine, ids, pos, w):
    engine.module.zero_grad(set_to_none=True)
    logits = engine.module(input_ids=ids, position_ids=pos, attention_mask=None)
    (logits.float() * w).sum().backward()
    grads = {
        n: p.grad.detach().clone()
        for n, p in engine.module.named_parameters()
        if p.grad is not None
    }
    return logits.detach().clone(), grads


def _by_expert(engine, grads, ep: int) -> dict[tuple[int, str, int], torch.Tensor]:
    """Expert gradients of every EP rank keyed by (layer, fc, HF expert id)."""
    n_local = N_EXPERTS // ep
    out = {}
    for name in sorted(grads):
        exp = expert_local_index(name)
        if exp is None:
            continue
        local_e, fc = exp
        layer = int(_LAYER_RE.search(name).group(2))
        g = [torch.empty_like(grads[name]) for _ in range(ep)]
        dist.all_gather(
            g, grads[name].contiguous(), group=mpu.get_expert_model_parallel_group()
        )
        for j in range(ep):
            out[(layer, fc, engine._global_expert(layer, j * n_local + local_e))] = g[
                j
            ].cpu()
    return out


def main() -> None:
    rank = int(os.environ["RANK"])
    ep = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank % torch.cuda.device_count())
    dist.init_process_group(backend="nccl")
    mpu.initialize_model_parallel(
        expert_model_parallel_size=ep, expert_tensor_parallel_size=1
    )
    model_parallel_cuda_manual_seed(0)

    src = _engine(ep, None)
    hf = dict(_export(src))
    hf = {k: v.cuda() for k, v in hf.items()}
    g = torch.Generator().manual_seed(1234)
    perms = {
        layer: torch.randperm(N_EXPERTS, generator=g).tolist()
        for layer in range(LAYERS)
    }
    placement = ExpertPlacement(perms, N_EXPERTS)
    moved = sum(
        p[s] // (N_EXPERTS // ep) != s // (N_EXPERTS // ep)
        for p in perms.values()
        for s in range(N_EXPERTS)
    )
    assert (
        moved > N_EXPERTS // 2
    ), "the test permutation should move experts across ranks"

    a = _engine(ep, None)
    b = _engine(ep, placement)
    for e in (a, b):
        missing = e.module.load_state_dict(
            e._shard_hf_for_moe(e.module, hf), strict=False
        )
        assert not [k for k in missing.missing_keys if "_extra_state" not in k], missing
    hooked = install_router_hooks(b.module, 0, TOPK, placement)
    assert hooked == LAYERS, hooked

    exp_a, exp_b = dict(_export(a)), dict(_export(b))
    assert exp_a.keys() == exp_b.keys(), f"[rank{rank}] export names differ"
    for n, ta in exp_a.items():
        assert torch.equal(ta, exp_b[n]), f"[rank{rank}] exported {n} differs"

    gen = torch.Generator(device="cuda").manual_seed(100 + rank)
    ids = torch.randint(0, VOCAB, (1, SEQ), device="cuda", generator=gen)
    pos = torch.arange(SEQ, device="cuda")[None]
    w = torch.randn(1, SEQ, VOCAB, device="cuda", generator=gen)

    la1, ga1 = _step(a, ids, pos, w)
    la2, ga2 = _step(a, ids, pos, w)
    sort, sorts = mep.sort_row_id_map_by_expert, []
    mep.sort_row_id_map_by_expert = lambda *args: (sorts.append(1), sort(*args))
    lb, gb = _step(b, ids, pos, w)
    mep.sort_row_id_map_by_expert = sort
    assert (
        len(sorts) == LAYERS
    ), f"[rank{rank}] {len(sorts)} row_id_map re-sorts, not {LAYERS}"
    assert torch.equal(la1, la2) and all(
        torch.equal(ga1[k], ga2[k]) for k in ga1
    ), f"[rank{rank}] the contiguous model is not deterministic; bitwise comparison is moot"
    assert torch.equal(
        la1, lb
    ), f"[rank{rank}] logits differ: max {(la1 - lb).abs().max()}"
    for name in ga1:
        if expert_local_index(name) is None:
            assert torch.equal(ga1[name], gb[name]), f"[rank{rank}] grad {name} differs"
    ea, eb = _by_expert(a, ga1, ep), _by_expert(b, gb, ep)
    assert ea.keys() == eb.keys()
    for k in ea:
        assert torch.equal(ea[k], eb[k]), f"[rank{rank}] expert grad {k} differs"

    dist.barrier()
    if rank == 0:
        print(f"PLACEMENT_OK ep={ep} moved={moved} expert_grads={len(ea)}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
