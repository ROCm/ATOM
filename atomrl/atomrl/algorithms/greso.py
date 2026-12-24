# SPDX-License-Identifier: MIT
"""History-based DAPO selection. Inputs are dataset indices, never group UIDs."""

import random
from collections import Counter
from threading import RLock


class GRESOPrefilter:
    def __init__(self, config, seed: int):
        if not (
            0 < config.p_e_min <= config.p_e_init <= 1
            and 0 < config.p_e_step <= 1
            and 0 <= config.target_zero_var_ratio <= 1
        ):
            raise ValueError("Invalid GRESO exploration parameters")
        self.config = config
        self.rng = random.Random(seed)
        self.history = {}  # positive streak = all correct, negative = all wrong
        self.prob = {"easy": config.p_e_init, "hard": config.p_e_init}
        self.stats = Counter()
        self.lock = RLock()  # async submit/finish and trainer snapshots

    def select(self, sample_id: int, *, force=False) -> bool:
        with self.lock:
            z = self.history.get(sample_id, 0)
            kind = "easy" if z > 0 else "hard" if z else "new"
            self.stats["scanned"] += 1
            self.stats["seen_" + kind] += 1
            if force:
                self.stats["fallback"] += 1
                return True
            if z and self.rng.random() >= self.prob[kind] ** abs(z):
                self.stats["skip_" + kind] += 1
                return False
            return True

    def observe(self, sample_ids, accuracies):
        values = list(accuracies)
        g, extra = divmod(len(values), len(sample_ids))
        if extra or g < 2 or any(x not in (0, 1) for x in values):
            raise ValueError(
                "GRESO requires complete binary accuracy groups of size >= 2"
            )
        with self.lock:
            for i, key in enumerate(sample_ids):
                score = sum(values[i * g : (i + 1) * g])
                z = self.history.get(key, 0)
                self.stats["groups"] += 1
                if score == g:
                    self.history[key] = max(0, z) + 1
                    self.stats["easy"] += 1
                elif score == 0:
                    self.history[key] = min(0, z) - 1
                    self.stats["hard"] += 1
                else:
                    self.history.pop(key, None)

    def end_step(self):
        """Return window metrics and adjust exploration for the next window."""
        with self.lock:
            s, self.stats = self.stats, Counter()
            cfg = self.config
            total = s["easy"] + s["hard"]
            out = {
                "skipped_prompts": s["skip_easy"] + s["skip_hard"],
                "scanned_prompts": s["scanned"],
                "fallback_count": s["fallback"],
                "zero_var_ratio": total / max(1, s["groups"]),
            }
            for kind, p in self.prob.items():
                out["skip_ratio_" + kind] = s["skip_" + kind] / max(
                    1, s["seen_" + kind]
                )
                out["p_e_" + kind] = p
                # Equal shares of the overall budget, or a shared controller.
                count = 2 * s[kind] if cfg.separate_easy_hard else total
                target = cfg.target_zero_var_ratio * s["groups"]
                if count != target:
                    delta = cfg.p_e_step if count < target else -cfg.p_e_step
                    self.prob[kind] = min(1.0, max(cfg.p_e_min, p + delta))
            return {"prefilter/" + k: v for k, v in out.items()}

    def state_dict(self):
        with self.lock:
            return {
                "history": self.history.copy(),
                "prob": self.prob.copy(),
                "rng": self.rng.getstate(),
                "stats": dict(self.stats),
            }

    def load_state_dict(self, state):
        with self.lock:
            self.history = dict(state["history"])
            self.prob = dict(state["prob"])
            self.rng.setstate(state["rng"])
            self.stats = Counter(state["stats"])
