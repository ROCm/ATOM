# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Real two-rank HF initialization, buffers, clipping and optimizer parity.

Run through pytest, or directly with torchrun --nproc_per_node=2 this_file.py.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist


@pytest.mark.multigpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_hf_broadcast_initialization(tmp_path):
    env = dict(os.environ, FSDP_TEST_DIR=str(tmp_path), LUMEN_DISABLE_HF_ATTN_PATCH="1")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            str(Path(__file__).resolve()),
        ],
        env=env,
        check=True,
        timeout=600,
    )


def run_distributed():
    from atomrl.dcp_weights import convert
    from atomrl.engine.training.fsdp_backend import FSDP2Backend
    from atomrl.engine.training.fsdp_engine import _clip_cpu_sharded_grad_norm_
    from atomrl.utils.fsdp_utils import fsdp2_clip_grad_norm_
    from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("cpu:gloo,cuda:nccl")
    device = torch.device("cuda", torch.cuda.current_device())
    root = Path(os.environ["FSDP_TEST_DIR"])
    try:
        for tied, use_lora, use_dcp in (
            (False, False, False),
            (True, False, False),
            (False, True, False),
            (False, False, True),
            (True, False, True),
        ):
            path = root / str(tied)
            dcp_path = path / "dcp"
            if dist.get_rank() == 0:
                torch.manual_seed(7)
                cfg = Qwen3Config(
                    vocab_size=37,
                    hidden_size=32,
                    intermediate_size=48,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    tie_word_embeddings=tied,
                    attention_dropout=0.0,
                )
                Qwen3ForCausalLM(cfg).save_pretrained(path, max_shard_size="8KB")
                if use_dcp:
                    convert(path, dcp_path, chunk_bytes=1024)
            dist.barrier()
            for offload in (False, True):
                # Different seeds expose unsynchronized random new parameters.
                torch.manual_seed(11 + dist.get_rank())

                def transform(model, tied=tied, use_lora=use_lora):
                    # Materialized source and meta non-source are checked before
                    # wrapping. Buffers intentionally have heterogeneous sizes.
                    assert all(p.is_meta for p in model.parameters()) == (
                        not tied and dist.get_rank() != 0
                    )
                    model.register_buffer(
                        "test_small", torch.tensor([3.0]), persistent=False
                    )
                    model.register_buffer(
                        "test_large", torch.arange(7.0), persistent=True
                    )
                    if use_lora:
                        from peft import LoraConfig, get_peft_model

                        torch.manual_seed(81 + dist.get_rank())
                        model.enable_input_require_grads()
                        model = get_peft_model(
                            model, LoraConfig(r=4, target_modules=["q_proj", "v_proj"])
                        )
                    return model

                model = FSDP2Backend.build_sharded_model(
                    str(path),
                    {"model_dtype": "fp32"},
                    {
                        "enabled": True,
                        "param_dtype": "fp32",
                        "param_offload": offload,
                        "dcp_path": str(dcp_path) if use_dcp else None,
                    },
                    model_transform=None if use_dcp else transform,
                )
                assert (
                    model.get_output_embeddings().weight
                    is model.get_input_embeddings().weight
                ) == tied
                assert all(
                    p.device.type == ("cpu" if offload else "cuda")
                    for p in model.parameters()
                )
                assert all(b.device.type == "cuda" for b in model.buffers())
                if not use_dcp:
                    torch.testing.assert_close(
                        model.test_small.cpu(), torch.tensor([3.0])
                    )
                    torch.testing.assert_close(
                        model.test_large.cpu(), torch.arange(7.0)
                    )
                reference = AutoModelForCausalLM.from_pretrained(
                    path, torch_dtype=torch.float32, attn_implementation="sdpa"
                ).to(device)
                if use_lora:
                    from peft import LoraConfig, get_peft_model

                    # Rank zero is authoritative for newly initialized adapters.
                    # Initialize on CPU to use the same RNG as the source factory.
                    torch.manual_seed(81)
                    reference = get_peft_model(
                        reference.cpu(),
                        LoraConfig(r=4, target_modules=["q_proj", "v_proj"]),
                    ).to(device)
                for name, param in model.named_parameters():
                    full = param.to(device).full_tensor()
                    torch.testing.assert_close(
                        full, dict(reference.named_parameters())[name], rtol=0, atol=0
                    )
                model.train()
                reference.train()
                inputs = torch.tensor([[1, 3, 7, 2, 5]], device=device)
                expected = reference(inputs, labels=inputs)
                actual = model(inputs, labels=inputs)
                torch.testing.assert_close(
                    actual.logits, expected.logits, rtol=1e-5, atol=1e-6
                )
                actual.loss.backward()
                expected.loss.backward()
                reference_norm = torch.nn.utils.clip_grad_norm_(
                    reference.parameters(), 0.5
                )
                norm = (
                    _clip_cpu_sharded_grad_norm_(model, 0.5, device, dist.group.WORLD)
                    if offload
                    else fsdp2_clip_grad_norm_(model.parameters(), 0.5)
                )
                if hasattr(norm, "full_tensor"):
                    norm = norm.full_tensor()
                torch.testing.assert_close(norm, reference_norm, rtol=1e-4, atol=1e-5)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
                ref_opt = torch.optim.AdamW(reference.parameters(), lr=1e-3)
                opt.step()
                ref_opt.step()
                for name, param in model.named_parameters():
                    torch.testing.assert_close(
                        param.to(device).full_tensor(),
                        dict(reference.named_parameters())[name],
                        rtol=1e-4,
                        atol=2e-6,
                    )
                dist.barrier()
                if dist.get_rank() == 0:
                    print(
                        f"PASS tied={tied} offload={offload} lora={use_lora} dcp={use_dcp}: weights/buffers/logits/clip/step",
                        flush=True,
                    )
                del model, reference, opt, ref_opt, actual, expected
                torch.cuda.empty_cache()
        run_consumers(root / "False", device)
    finally:
        dist.destroy_process_group()


def run_consumers(path, device):
    """Exercise real critic/async/OPD setup and optimizer ownership, without rollout."""
    from atomrl.core.config import AtomRLConfig
    from atomrl.trainer.async_trainer import AsyncRLTrainer, _local_tensor
    from atomrl.trainer.opd_trainer import OPDTrainer
    from atomrl.utils.fsdp_utils import clip_fsdp_model_grad_norm_
    from atomrl.workers.critic_worker import CriticWorker
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    # Ray worker imports select device zero for one-GPU actors. This test runs
    # those workers under torchrun, so restore the local rank's compute device.
    torch.cuda.set_device(device)
    if dist.get_rank() == 0:
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1})),
            unk_token="[UNK]",
            eos_token="[EOS]",
        )
        tokenizer.save_pretrained(path)
    dist.barrier()
    for offload in (False, True):
        for role in ("critic", "async", "opd"):
            if role == "critic":
                owner = CriticWorker(
                    dist.get_rank(),
                    dist.get_world_size(),
                    {
                        # No FSDP2 value model exists: allow the log-probs.
                        "critic": {"allow_log_prob_values": True},
                        "policy": {
                            "model_name": str(path),
                            "training": {"fsdp_cfg": {"param_offload": offload}},
                        },
                    },
                )
                owner.init_model()
                model, optimizer = owner._engine.module, owner._engine.optimizer
            else:
                config = AtomRLConfig()
                config.policy.model_name = str(path)
                config.policy.generation_backend = "hf"
                config.policy.training.fsdp_cfg = {"param_offload": offload}
                config.controller.ray.enabled = False
                config.algorithm.grpo.kl_coeff = 0.0
                config.algorithm.opd.lazy_logits = False
                owner = (AsyncRLTrainer if role == "async" else OPDTrainer)(config)
                owner.setup()
                model = owner._actor_model if role == "async" else owner._student_model
                optimizer = owner._optimizer
            if role == "opd":
                assert model.is_gradient_checkpointing
            assert model._atomrl_cpu_offload_policy == offload
            assert all(
                p.device.type == ("cpu" if offload else "cuda")
                for p in model.parameters()
            )
            # Diagnostics restricted to rank zero must not enter a collective.
            if dist.get_rank() == 0:
                assert not any(
                    _local_tensor(p).isnan().any() for p in model.parameters()
                )
            dist.barrier()
            inputs = torch.tensor([[1, 3, 7, 2, 5]], device=device)
            result = model(inputs, labels=inputs)
            assert torch.isfinite(result.loss)
            result.loss.backward()
            norm = clip_fsdp_model_grad_norm_(model, 0.5)
            assert torch.isfinite(norm)
            optimizer.step()
            if role == "async":
                if dist.get_rank() == 0:
                    owner._offload_optimizer_to_cpu()
                    owner._reload_optimizer_to_gpu()
                # A second update exercises the state restored after rollout.
                optimizer.step()
            for param, state in optimizer.state.items():
                assert state["exp_avg"].device == param.device
            optimizer.zero_grad(set_to_none=True)
            if offload and role == "async":
                param = next(model.parameters())
                if dist.get_rank() == 0:
                    param.grad = torch.full_like(param, 3.0)
                expected_sq = torch.tensor(
                    9.0 * param.to_local().numel() if dist.get_rank() == 0 else 0.0,
                    device=device,
                )
                dist.all_reduce(expected_sq)
                norm = clip_fsdp_model_grad_norm_(model, 0.5)
                torch.testing.assert_close(norm, expected_sq.sqrt())
                optimizer.zero_grad(set_to_none=True)
            dist.barrier()
            if dist.get_rank() == 0:
                print(
                    f"PASS consumer={role} offload={offload}: setup/forward/backward/clip/step",
                    flush=True,
                )
            del owner, model, optimizer, result
            torch.cuda.empty_cache()


if __name__ == "__main__":
    run_distributed()
