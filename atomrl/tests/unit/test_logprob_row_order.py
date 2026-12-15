# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Log-prob forwards shard rows the way the update does, and hand them back in order."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from atomrl.core.protocol import DataProto
from atomrl.trainer.rl_trainer import RLTrainer

LENS = [3, 8, 1, 6, 5, 2, 7, 4]


def _mask(lens, width=8):
    return (torch.arange(width)[None] < torch.tensor(lens)[:, None]).long()


class FakeWorkerGroup:
    num_workers = 2

    def __init__(self):
        self.request = None

    def dispatch_and_call(self, _method, data, **_kwargs):
        self.request = data
        # a row's log-probs are its first token id, wherever it lands
        lp = data.tensors["input_ids"][:, :1].float().expand(-1, 8).clone()
        return DataProto(tensors={"log_probs": lp, "entropy": lp + 0.5})


def _trainer():
    trainer = object.__new__(RLTrainer)
    trainer._device = torch.device("cpu")
    role = SimpleNamespace(dispatch_mode="dp_compute_proto", lazy_dispatch_key=None)
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            generation=SimpleNamespace(vllm_cfg=SimpleNamespace(temperature=1.0)),
            max_token_len_per_gpu=4096,
        ),
        controller=SimpleNamespace(ray=SimpleNamespace(actor=role, ref=role)),
    )
    return trainer


def test_balanced_order_is_the_updates_order() -> None:
    mask = _mask(LENS)
    batch = DataProto(
        tensors={
            "input_ids": torch.arange(8)[:, None].repeat(1, 8),
            "attention_mask": mask,
        }
    )
    RLTrainer._balance_rows_across_workers(batch, 2)
    perm = RLTrainer._balanced_row_order(mask, 2)
    assert perm is not None and sorted(perm) == list(range(8))
    assert batch.tensors["input_ids"][:, 0].tolist() == perm
    loads = [sum(LENS[i] for i in perm[:4]), sum(LENS[i] for i in perm[4:])]
    assert loads == [18, 18]
    assert RLTrainer._balanced_row_order(mask, 9) is None
    assert RLTrainer._balanced_row_order(None, 2) is None


def test_balanced_order_with_uneven_shards() -> None:
    """8 rows over 3 workers: DataProto.split gives 2 / 3 / 3 rows."""
    mask = _mask([8, 7, 6, 5, 4, 3, 2, 1])
    perm = RLTrainer._balanced_row_order(mask, 3)
    assert perm is not None and sorted(perm) == list(range(8))
    shards = DataProto(tensors={"attention_mask": mask[perm]}).split(3)
    assert [s.batch_size for s in shards] == [2, 3, 3]
    loads = [int(s.tensors["attention_mask"].sum()) for s in shards]
    # longest-first into the lightest bin with room: 8+3 / 7+4+2 / 6+5+1
    assert loads == [11, 13, 12]
    # the rows as they came would have split 8+7 / 6+5+4 / 3+2+1
    assert max(loads) < 15


def test_logprob_dispatch_shards_like_the_update_and_restores_order() -> None:
    seqs = torch.arange(8)[:, None].repeat(1, 8)
    mask = _mask(LENS)
    wg = FakeWorkerGroup()
    logp, ent = _trainer()._compute_log_probs_with_worker_group(
        wg, seqs, role="actor", want_entropy=True, attention_mask=mask
    )
    sent = wg.request.tensors["input_ids"][:, 0].tolist()
    assert sent == RLTrainer._balanced_row_order(mask, 2)
    assert torch.equal(wg.request.tensors["attention_mask"], mask[sent])
    assert logp[:, 0].tolist() == list(range(8))
    assert torch.equal(ent, logp + 0.5)
