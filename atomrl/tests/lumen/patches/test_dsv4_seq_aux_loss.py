# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSV4's sequence-wise balance loss on Megatron's router, with Lumen's DSV4 SOURCE patches.

Needs a Megatron tree carrying the patches on the path; runs on CPU in a one-process gloo group.
"""

import os
import sys
import types
from pathlib import Path

import pytest

if "atomrl.lumen" not in sys.modules:
    _lumen = types.ModuleType("atomrl.lumen")
    _lumen.__path__ = [
        str(Path(__file__).resolve().parents[2].parent / "atomrl" / "lumen")
    ]
    sys.modules["atomrl.lumen"] = _lumen

torch = pytest.importorskip("torch")
router_mod = pytest.importorskip("megatron.core.transformer.moe.router")
moe_utils = pytest.importorskip("megatron.core.transformer.moe.moe_utils")

NUM_EXPERTS, TOPK, SEQ, BSZ, VOCAB, COEFF, NUM_LAYERS = 8, 2, 16, 3, 50, 1e-4, 4


@pytest.fixture(scope="module")
def pg_collection():
    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.core.process_groups_config import ProcessGroupCollection

    if "tid2eid" not in Path(router_mod.__file__).read_text():
        pytest.skip("Megatron tree on the path does not carry the DSV4 patches")
    created = not dist.is_initialized()
    if created:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29541")
        dist.init_process_group("gloo", rank=0, world_size=1)
    parallel_state.initialize_model_parallel(1, 1)
    yield ProcessGroupCollection.use_mpu_process_groups()
    parallel_state.destroy_model_parallel()
    if created:
        dist.destroy_process_group()


@pytest.fixture(autouse=True)
def _eager():
    # Megatron's jit_fuser is torch.compile, which needs a C toolchain with Python headers.
    moe_utils.clear_aux_losses_tracker()
    with torch._dynamo.config.patch(disable=True):
        yield
    moe_utils.clear_aux_losses_tracker()


def _router(pg_collection, layer_number, is_mtp_layer=False):
    from megatron.core.transformer.transformer_config import TransformerConfig

    config = TransformerConfig(
        num_layers=NUM_LAYERS,
        mtp_num_layers=1,
        hidden_size=16,
        num_attention_heads=2,
        num_moe_experts=NUM_EXPERTS,
        moe_router_topk=TOPK,
        moe_router_score_function="sqrtsoftplus",
        moe_router_enable_expert_bias=True,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=COEFF,
        use_cpu_initialization=True,
    )
    config.dsv4_mode = True
    config.dsv4_n_hash_layers = 1
    config.vocab_size = VOCAB
    router = router_mod.TopKRouter(
        config=config,
        pg_collection=pg_collection,
        is_mtp_layer=is_mtp_layer,
        layer_number=layer_number,
    )
    router.train()
    return router


def _logged(layer_number):
    values = (
        moe_utils.get_moe_layer_wise_logging_tracker()
        .get("seq_load_balancing_loss", {})
        .get("values")
    )
    return None if values is None else values[layer_number - 1]


def _v3_sequence_balance_loss(logits):
    """DeepSeek-V3 eq. 17-20 on [s, b, E] logits, averaged over the b sequences."""
    scores = torch.nn.functional.softplus(logits.float()).sqrt()
    normalized = scores / scores.sum(-1, keepdim=True)
    chosen = torch.zeros_like(scores).scatter(
        -1, scores.topk(TOPK, dim=-1).indices, 1.0
    )
    f = NUM_EXPERTS / (TOPK * SEQ) * chosen.sum(0)  # [b, E]
    p = normalized.mean(0)  # [b, E]
    return (f * p).sum(-1).mean()


@pytest.mark.parametrize("is_mtp_layer", [False, True])
def test_sequence_balance_loss_matches_deepseek_v3(pg_collection, is_mtp_layer):
    # MTP layers are numbered from 1 inside the MTP block and logged after the decoder layers.
    router = _router(
        pg_collection, layer_number=1 if is_mtp_layer else 2, is_mtp_layer=is_mtp_layer
    )
    assert router.tid2eid is None and router.expert_bias is not None
    logits = torch.randn(
        SEQ,
        BSZ,
        NUM_EXPERTS,
        generator=torch.Generator().manual_seed(0),
        requires_grad=True,
    )
    probs, _ = router.routing(logits)
    # The loss rides on probs' backward; a zero main loss leaves only its gradient.
    (probs * 0).sum().backward()

    reference_logits = logits.detach().clone().requires_grad_(True)
    reference = _v3_sequence_balance_loss(reference_logits)
    (COEFF * reference).backward()
    logged_layer = NUM_LAYERS + 1 if is_mtp_layer else 2
    torch.testing.assert_close(
        _logged(logged_layer), reference.detach(), rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        logits.grad, reference_logits.grad, rtol=1e-4, atol=1e-10
    )
    assert logits.grad.abs().sum() > 0


def test_hash_layer_has_no_balance_loss(pg_collection):
    router = _router(pg_collection, layer_number=1)
    gen = torch.Generator().manual_seed(1)
    router.tid2eid.data.copy_(
        torch.stack(
            [torch.randperm(NUM_EXPERTS, generator=gen)[:TOPK] for _ in range(VOCAB)]
        )
    )
    input_ids = torch.randint(0, VOCAB, (BSZ, SEQ), generator=gen)
    logits = torch.randn(SEQ, BSZ, NUM_EXPERTS, generator=gen, requires_grad=True)
    probs, routing_map = router.routing(logits, input_ids=input_ids)
    (probs * 0).sum().backward()

    looked_up = torch.zeros(SEQ * BSZ, NUM_EXPERTS, dtype=torch.bool)
    looked_up.scatter_(
        1, router.tid2eid[input_ids.transpose(0, 1).reshape(-1)].long(), True
    )
    assert torch.equal(routing_map, looked_up)
    assert _logged(1) is None or _logged(1) == 0
    assert torch.count_nonzero(logits.grad) == 0
