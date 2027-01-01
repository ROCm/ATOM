# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""The Triton kernels held to the pure-torch references on the GPU, on random
verification steps and on Kimi-K3's vocabulary. tests/test_required_channel_mask.py
checks the references' properties on the CPU."""

import random

import pytest
import torch
from sharded_logits import all2all_logits
from test_required_channel_mask import CH, CH_OPENS_AT_ONE, NEG_INF

from atom.model_ops.required_channel import (
    DeviceChannel,
    advance_states_reference,
    constrain_logits_reference,
)
from atom.model_ops.triton_required_channel import advance_states, constrain_logits
from atom.sampling_params import UNCONSTRAINED, RequiredChannel


def _random_step(
    rng,
    device,
    dtype,
    bs,
    max_drafts,
    channel=CH,
    vocab_size=300,
    num_vocab_shards=1,
):
    """A verification step with ragged drafts sampled mostly from the channel's
    own ids, so every state comes up; its logits ``num_vocab_shards`` vocab
    shards a token as the DP-sharded head's all2all lays them."""
    vocab = (2, 3, 10, 11, 12, 20, 21, 5)
    lens = [rng.randint(0, max_drafts) for _ in range(bs)]
    cu = torch.tensor(lens, dtype=torch.int32).cumsum(0).to(torch.int32)
    input_ids, target_idx, bonus_idx, pos = [], [], [], 0
    for n in lens:
        span = [rng.choice(vocab) for _ in range(n + 1)]
        target_idx += [pos + j for j in range(n)]
        bonus_idx.append(pos + n)
        input_ids += span
        pos += n + 1
    input_ids.append(0)
    choices = [UNCONSTRAINED, *range(channel.num_states)]
    states = [rng.choice(choices) for _ in range(bs)]
    num_prev = bs + 2
    carried_from = [rng.choice([-1, *range(num_prev)]) for _ in range(bs)]
    carried = [rng.choice(choices) for _ in range(num_prev)]

    def t(x):
        return torch.tensor(x, dtype=torch.int32, device=device)

    return {
        "states": t(states),
        "logits": all2all_logits(
            torch.randn(pos, vocab_size, device=device).to(dtype), num_vocab_shards
        ),
        "carried_from": t(carried_from),
        "carried_states": t(carried),
        "cu_num_draft_tokens": cu.to(device),
        "input_ids": t(input_ids),
        "target_logits_indices": t(target_idx),
        "bonus_logits_indices": t(bonus_idx),
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("channel", [CH, CH_OPENS_AT_ONE], ids=["own2", "own1"])
# One block; nine, the last ragged; twenty, more than a request's programs.
@pytest.mark.parametrize("vocab_size", [300, 9000, 20000])
# Contiguous logits; four vocab shards, each one's last block ragged, read
# where they lie.
@pytest.mark.parametrize("num_vocab_shards", [1, 4])
def test_kernels_match_reference(dtype, seed, channel, vocab_size, num_vocab_shards):
    rng = random.Random(seed)
    device_channel = DeviceChannel.of(channel, "cuda")
    for drafts in (False, True):
        step = _random_step(
            rng,
            "cuda",
            dtype,
            bs=9,
            max_drafts=4,
            channel=channel,
            vocab_size=vocab_size,
            num_vocab_shards=num_vocab_shards,
        )
        if not drafts:
            for k in (
                "cu_num_draft_tokens",
                "input_ids",
                "target_logits_indices",
                "bonus_logits_indices",
            ):
                step[k] = None
        ref = {k: (v.cpu().clone() if v is not None else None) for k, v in step.items()}

        base = constrain_logits(device_channel, **step)
        ref_base = constrain_logits_reference(channel, **ref)
        assert base.cpu().tolist() == ref_base.tolist()
        assert torch.equal(step["logits"].cpu(), ref["logits"])

        width = 5
        sampled = torch.tensor(
            [
                [rng.choice((10, 11, 12, 20, 21, 7)) for _ in range(width)]
                for _ in range(len(base))
            ],
            dtype=torch.int32,
        )
        for row in sampled:
            row[rng.randint(1, width) :] = -1
        out = advance_states(device_channel, base, sampled.cuda())
        assert (
            out.cpu().tolist()
            == advance_states_reference(channel, ref_base, sampled).tolist()
        )


# Kimi-K3's own ids and vocabulary: forced ids far past one `BLOCK_V` tile,
# rows wider than one, and no request carried over.
K3 = RequiredChannel(
    after=(163588, 12092, 163589),
    opening=(163587, 25385, 163589, 163587, 10257, 4453, 878),
    opens_at=3,
    end_ids=(163585, 163586),
)
K3_VOCAB = 163840


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
# Contiguous logits; the DP-sharded head's DP8 all2all, its peers' vocab
# shards apart.
@pytest.mark.parametrize("num_vocab_shards", [1, 8])
def test_kernels_match_reference_on_k3s_vocab_without_a_carry(dtype, num_vocab_shards):
    device_channel = DeviceChannel.of(K3, "cuda")
    states = [UNCONSTRAINED, *range(K3.num_states)]
    forced_end = len(K3.after) + len(K3.opening)
    contiguous = torch.randn(len(states), K3_VOCAB, device="cuda").to(dtype)
    # A forced id the model ruled out: its token's last forced state.
    contiguous[states.index(forced_end - 1), K3.opening[-1]] = NEG_INF
    logits = all2all_logits(contiguous, num_vocab_shards)
    ref = contiguous.cpu().clone()
    st = torch.tensor(states, dtype=torch.int32)

    base = constrain_logits(device_channel, st.cuda(), logits)
    ref_base = constrain_logits_reference(K3, st, ref.unsqueeze(1))
    assert base.cpu().tolist() == ref_base.tolist() == states
    assert torch.equal(logits.reshape(len(states), -1).cpu(), ref)
    assert torch.isfinite(logits.float()).flatten(1).any(dim=1).all()

    # Each row writes the id its state waits for or is forced to: every state
    # steps on, and the last forced one and the last own-start one open it.
    def next_id(s):
        if s < len(K3.after):
            return K3.after[s]
        if s < forced_end:
            return K3.opening[s - len(K3.after)]
        return K3.opening[s - forced_end + 1]

    sampled = torch.tensor(
        [[5]] + [[next_id(s)] for s in range(K3.num_states)], dtype=torch.int32
    )
    out = advance_states(device_channel, base, sampled.cuda()).cpu().tolist()
    assert out == advance_states_reference(K3, ref_base, sampled).tolist()
    assert out[states.index(forced_end - 1)] == UNCONSTRAINED
    assert out[-1] == UNCONSTRAINED
