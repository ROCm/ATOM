# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM model runner for a teacher whose hidden states feed draft distillation.

Three adjustments to the stock ``RLHFModelRunner``:

**Each tap is read the way the draft reads it when served.** The stock hook
adds a layer's first two outputs. A Kimi K3 layer returns
``(prefix_sum, routed, shared, block_residual)`` and leaves both FFN branches
for the next layer to fold in, so that sum drops the shared experts. A layer
with that kind of bookkeeping defines ``aux_hidden_state(output)``, which is
what ATOM's DSpark drafter reads at serving time; this runner captures through
it, and keeps the stock rule for layers that do not define one.

**Hidden states go through AtomRL's transfer layer.** The stock runner writes
captured hidden states with TorchSpec's Mooncake store. This runner builds
``SegmentedEagleMooncakeStore`` instead, so the teacher and the trainer that
reads the tensors back share one implementation of the wire format.

**A tensor-parallel write guard.** Every TP rank runs ``_store_hidden_states``,
and under tensor parallelism the residual stream is replicated, so all ranks
would write byte-identical payloads to the same Mooncake key. Only rank 0
writes. The store connects on its first ``put``, so this also leaves exactly
one Mooncake client per engine rather than one per rank.

The guard covers the *store* only, never the forward path: every rank still
runs the same capture branch, so TP collectives stay in lockstep.

The runner is selected by passing ``runner_qualname`` to ``AsyncLLMEngine``.
"""

from __future__ import annotations

import torch

from atom.rollout.model_runner_ext import RLHFModelRunner
from atomrl.engine.inference.atom_teacher_engine import _KIMI_K31_PRO_TAPS
from atomrl.transfer.eagle_mooncake_store import SegmentedEagleMooncakeStore
from atomrl.transfer.mooncake_config import MooncakeConfig


class AtomRLModelRunner(RLHFModelRunner):
    """ATOM RLHF runner that writes hidden states with AtomRL's Mooncake store."""

    def _capture_layer_hidden_state(self, layer, output) -> torch.Tensor:
        """Capture through the layer's ``aux_hidden_state`` when it defines one."""
        if getattr(type(layer), "aux_hidden_state", None) is None:
            return super()._capture_layer_hidden_state(layer, output)
        hidden_states = layer.aux_hidden_state(output)
        if not isinstance(hidden_states, torch.Tensor):
            raise TypeError(
                f"{type(layer).__name__}.aux_hidden_state returned no hidden state"
            )
        # With nothing pending it returns the layer's own prefix tensor, which
        # later layers may update in place.
        if isinstance(output, tuple) and hidden_states is output[0]:
            hidden_states = hidden_states.clone()
        return hidden_states

    def _build_hidden_state_store(
        self, mooncake_config: dict
    ) -> SegmentedEagleMooncakeStore:
        """Build the store from the dict passed to ``configure_hidden_states``."""
        return SegmentedEagleMooncakeStore(MooncakeConfig(**mooncake_config))

    def _store_hidden_states(self, batch) -> None:
        """Write captured hidden states to Mooncake, from TP rank 0 only."""
        if getattr(self, "rank", 0) != 0:
            return
        super()._store_hidden_states(batch)


class KimiK31ProTeacherRunner(AtomRLModelRunner):
    """Hold K3.1 Pro to its five hooked taps, each read through ``aux_hidden_state``."""

    _snapshot_hidden_states = True

    def configure_hidden_states(self, aux_layer_ids, mooncake_config):
        if sorted(aux_layer_ids) != list(_KIMI_K31_PRO_TAPS):
            raise ValueError(f"{self.label}: expected Pro taps {_KIMI_K31_PRO_TAPS}")
        layers = self._find_decoder_layers_for_capture()
        if layers is None or self._model_forward_accepts_capture_arg():
            raise RuntimeError(f"{self.label}: expected Pro hook-based capture")
        for layer_idx in aux_layer_ids:
            if layer_idx >= len(layers) or not callable(
                getattr(layers[layer_idx], "aux_hidden_state", None)
            ):
                raise RuntimeError(
                    f"{self.label}: Pro layer {layer_idx} lacks aux_hidden_state(output)"
                )
        return super().configure_hidden_states(aux_layer_ids, mooncake_config)

    def _store_hidden_states(self, batch) -> None:
        missing = self._aux_layer_ids.difference(self._captured_hidden_states)
        if missing:
            raise RuntimeError(
                f"{self.label}: Pro hooks did not capture layers {sorted(missing)}"
            )
        super()._store_hidden_states(batch)


__all__ = ["AtomRLModelRunner", "KimiK31ProTeacherRunner"]
