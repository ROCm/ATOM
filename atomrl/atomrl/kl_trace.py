# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Read-only taps of a LoRA optimizer step, one file per rank. No metric substitution."""

# import order kept as in the measured runs (I001)
import os  # noqa: I001
from pathlib import Path
import torch
from torch import distributed as dist

packs = []


def observe_pack(engine, rows, inputs):
    assert engine._dynamic_batch and engine._caps.pads_packed_sequences
    update = getattr(engine, "_kl_trace", None) is not None
    limit = engine._microbatch_budget(not update)
    assert limit == (10240 if update else 20480)
    lens = [int(x.numel()) for x in inputs]
    assert not rows or [int(r[2]) for r in rows] == lens
    assert len(lens) * max(lens) <= limit
    packs.append(
        {
            "update": update,
            "rows": [int(r[0]) for r in rows],
            "lengths": lens,
            "budget": limit,
        }
    )


class Observer:
    def __init__(self, engine, plan, step):
        self.step = step
        self.rank = dist.get_rank()
        self.t = plan.t
        self.rows = {}
        self.temperature = float(plan.temperature)
        assert self.temperature == 1.0 and not plan.skipped
        assert not plan.cfg("force_on_policy_ratio", False)
        assert not plan.cfg("old_log_prob_from_update", False)
        self.p, self.name = next(
            (p, n)
            for n, p in engine.module.named_parameters()
            if p.requires_grad and "lora_B" in n
        )
        self.before = self.p.detach().cpu().clone()

    @torch.no_grad()
    def add(self, r, start, token_lp, old_lp, rlp, mask):
        r = int(r)
        assert r not in self.rows and old_lp is not None and rlp is not None
        assert (
            token_lp.requires_grad
            and token_lp.shape == rlp.shape == old_lp.shape == mask.shape
        )
        ids = self.t["input_ids"][r]
        src = self.t["response_mask"][r]
        shift = int(src.shape[-1] == ids.shape[-1])
        m = mask[0].bool()
        assert int(m.sum()) == int(src.sum()) and torch.equal(
            src[start + shift : start + shift + len(m)].to(m.device).bool(), m
        )
        assert ((mask == 0) | (mask == 1)).all()
        tgt = ids[start + 1 : start + 1 + len(m)]
        assert len(tgt) == len(m)
        self.rows[r] = {
            "r": r,
            "start": int(start),
            "first_id": int(ids[start]),
            "token": tgt.detach().cpu().clone(),
            "mask": m.cpu().clone(),
            "update": token_lp[0].detach().cpu().clone(),
            "old": old_lp[0].detach().cpu().clone(),
            "rollout": rlp[0].detach().cpu().clone(),
        }

    def finish(self, success, grad_norm):
        assert len(self.rows) == len(self.t["input_ids"])
        out = (
            Path(os.environ["KL_TRACE"]) / f"step{self.step:02d}-rank{self.rank:02d}.pt"
        )
        assert not out.exists()
        after = self.p.detach().cpu()
        change = (self.before.float() - after.float()).abs()
        payload = {
            "step": self.step,
            "rank": self.rank,
            "temperature": self.temperature,
            "packs": list(packs),
            "grad_norm": float(grad_norm),
            "success": bool(success),
            "param": self.name,
            "changed": int(change.count_nonzero()),
            "max_change": float(change.max()),
            "rows": [self.rows[k] for k in sorted(self.rows)],
        }
        torch.save(payload, out.with_suffix(".partial"))
        os.replace(out.with_suffix(".partial"), out)
        packs.clear()
        print(
            "KL_EVIDENCE",
            self.step,
            self.rank,
            len(self.rows),
            self.name,
            payload["changed"],
            flush=True,
        )
