# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``RLTrainer`` without a rollout: a step trains on labels instead of responses.

The step's batch is teacher-forced (``rows.label_row``): the label is the
"response", every advantage is 1 and the old log-probs come from the weights
about to be updated, so the PPO ratio is 1 and the gradient of GRPO's and
DAPO's clipped loss is that of the mean negative log-likelihood of the label
tokens. Everything after the batch, the loss, the optimizers and the dispatch
included, is AtomRL's own. No rollout engine starts and nothing is validated;
the trained weights are written after the last step.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
from atomrl.trainer.rl_trainer import RLTrainer

from label_sft import rows

logger = logging.getLogger("atomrl.label_sft")

# The share of a GPU PyTorch may hold once the model is built. The rest is for
# the runtime and the collectives, whose allocations the allocator's cache
# would otherwise crowd out.
GPU_FRACTION = 0.93


class NoRollout:
    """Stands where the trainer keeps its rollout engine."""

    enable_sleep = False
    is_sleeping = False

    def sleep(self, level: int | None = None) -> None:
        """The loop puts the rollout to sleep before it trains."""

    def shutdown(self) -> None:
        """Nothing was started."""


class LabelSFTTrainer(RLTrainer):
    """AtomRL's Ray trainer on teacher-forced label rows."""

    # (token ids, label tokens at their end, label, ground truth) of the rows
    # that train, in the run's shuffled order.
    _label_rows: list[tuple[list[int], int, str, str]]
    _label_metrics: dict[str, float]

    def setup(self) -> None:
        self._refuse_what_would_not_train_labels()
        # Before the actors load the model, which takes minutes: a bad file stops here.
        self._setup_ray_rollout_engine(self.config.policy.model_name)
        self._load_dataset()
        self._label_rows = self._build_label_rows()
        super().setup()
        self._algorithm.compute_advantages = self._label_advantages
        self._label_metrics = {}
        done = self._actor_wg.execute_all_sync(
            "prepare_training", self.config.policy.model_name, GPU_FRACTION
        )
        logger.info("actors ready, rank 0: %s", done[0])

    def _refuse_what_would_not_train_labels(self) -> None:
        cfg = self.config
        needs = {
            "controller.ray.enabled=true": self._use_ray_controller,
            "val_before_train=false": not cfg.val_before_train,
            "val_steps=0": cfg.val_steps <= 0,
            "checkpointing.resume=false": not cfg.checkpointing.resume,
            "moe.r3.enabled=false": not cfg.moe.r3.enabled,
            "algorithm.loss_agg_mode=token-mean": cfg.algorithm.loss_agg_mode
            == "token-mean",
            # The training forward divides the logits by it.
            "policy.generation.vllm_cfg.temperature=1.0": cfg.policy.generation.vllm_cfg.temperature
            == 1.0,
        }
        missing = [name for name, ok in needs.items() if not ok]
        if missing:
            raise ValueError(f"label SFT needs {', '.join(missing)}")

    def _setup_ray_rollout_engine(self, model_name: str) -> None:
        """The original's tokenizer, and no engine: without a replica manager
        the weight syncs have nothing to do."""
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "left"
        self._ray_use_vllm, self._ray_use_atom = False, True
        self._ray_rollout_mgr = self._atom_engine = None
        self._ray_vllm_engine = NoRollout()

    def _build_label_rows(self) -> list[tuple[list[int], int, str, str]]:
        """Every row that trains, tokenized, in the run's shuffled order. A prompt
        that is too long or a label that does not tokenize on its own is an error."""
        data = self._dataset
        keep = rows.trainable(data["reward_model"])
        order = [i for i in (self._prompt_perm or range(len(data))) if keep[i]]
        if not order:
            raise ValueError("no training row has exactly one right label")
        prefix, suffix = rows.answer_format()
        limit = self._max_prompt_length()
        out, too_long = [], []
        for i in order:
            prompt, truth = self._extract_prompt_gt(data[i])
            ids = self._tokenizer(prompt, add_special_tokens=False)["input_ids"]
            if len(ids) > limit:
                too_long.append(i)
                continue
            label = rows.owners(data[i]["reward_model"])[0]
            out.append(
                (
                    *rows.label_row(self._tokenizer, ids, label, prefix, suffix),
                    label,
                    truth,
                )
            )
        if too_long:
            # The rollout would cut their end, where the ticket and the opening
            # of the answer are.
            raise ValueError(
                f"{len(too_long)} prompts are longer than policy.max_prompt_length="
                f"{limit} tokens, rows {sorted(too_long)[:8]}: shorten or drop them"
            )
        logger.info(
            "label SFT: %d of %d rows have one right label and train, longest %d tokens",
            len(out),
            len(data),
            max(len(r[0]) for r in out),
        )
        return out

    def _collect_rollout_batch(self, step: int, num_generations: int) -> tuple:
        """The next ``policy.train_global_batch_size`` rows, wrapping around."""
        n = int(self.config.policy.train_global_batch_size)
        order = self._label_rows
        batch = [order[(self._prompt_cursor + i) % len(order)] for i in range(n)]
        self._prompt_cursor += n
        self._last_rollout_prompts = None
        ids, mask = rows.left_pad([r[0] for r in batch], self._tokenizer.pad_token_id)
        prompt_lengths = [len(r[0]) - r[1] for r in batch]
        rewards = torch.ones(n, device=self._device)
        return (
            ids.to(self._device),
            mask.to(self._device),
            prompt_lengths,
            rewards,
            [r[2] for r in batch],
            [r[3] for r in batch],
            None,
            {},
        )

    def _label_advantages(self, batch: Any) -> Any:
        """Advantage 1 everywhere, and the step's loss from the old log-probs."""
        t = batch.tensors
        t["advantages"] = torch.ones_like(t["rewards"])
        mask = t["response_mask"]
        # The actors pad their log-probs to the sequences' width; column i is token i + 1, as in the mask.
        logp = t["old_log_probs"][..., : mask.shape[-1]]
        row = (logp * mask.to(logp.device, logp.dtype)).sum(-1)
        self._label_metrics = {
            "label_sft/nll": -row.mean().item(),
            "label_sft/p": row.exp().mean().item(),
            "label_sft/tokens": float(mask.sum()),
        }
        logger.info(
            "label SFT: rows=%d nll=%.4f p=%.4f tokens=%d",
            row.numel(),
            *self._label_metrics.values(),
        )
        return batch

    def _sync_weights_ipc(self) -> None:
        """No engine takes the weights. The loop logs the last sync's metrics
        with the step's, which is where the labels' loss goes."""
        self._last_weight_sync_metrics = dict(self._label_metrics)

    def _validate_at_step(
        self, step: int, total_steps: int, pipeline: Any, background_val: Any
    ) -> dict[str, float]:
        """The loop's last call of a step: after the last one, the weights are saved."""
        if step + 1 != total_steps:
            return {}
        out_dir = os.environ.get("LABEL_SFT_SAVE_DIR", "")
        if out_dir:
            done = self._actor_wg.execute_all_sync(
                "save_trained_weights", out_dir, step + 1
            )
            logger.info(
                "label SFT: step %d saved in %s: %d tensors, %.1f GB from %d ranks",
                step + 1,
                out_dir,
                sum(d["tensors"] for d in done),
                sum(d["bytes"] for d in done) / 1e9,
                sum(d["tensors"] > 0 for d in done),
            )
        else:
            logger.warning("label SFT: LABEL_SFT_SAVE_DIR is not set, nothing is saved")
        self._actor_wg.execute_all_sync("drop_optimizer_state")
        return {}
