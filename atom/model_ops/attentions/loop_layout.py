# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The layer schedule of a looped decoder: a prelude, a range of layers run
twice with the same weights, and a coda.

The first cycle is ordinary sparse MLA: an indexer selects each query's top-k
and the layer attends to them in its own KV. The second cycle selects nothing.
A layer attends, under one softmax, to the slots its own first cycle read, in
its first cycle's KV, and to the last `window` tokens in a KV of its second
cycle's own. So a looped layer keeps two KV rows and one selection is read by
both cycles.

Host arithmetic only (no torch, no AITER): the model, the metadata builder and
the CPU tests read the one schedule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LoopLayout:
    """`prelude + loop + coda` physical layers, the middle `loop` run twice."""

    prelude: int
    loop: int
    coda: int
    # The second cycle's own KV a query reads: its last `window` tokens, its
    # own included.
    window: int
    # For each looped layer in order, which of the loop's top-k selections it
    # reads: its own if it runs an indexer, else the last one before it.
    selection_of: tuple[int, ...]

    @property
    def loop_end(self) -> int:
        return self.prelude + self.loop

    @property
    def num_layers(self) -> int:
        return self.prelude + self.loop + self.coda

    @property
    def num_selections(self) -> int:
        return self.selection_of[-1] + 1

    def in_loop(self, layer: int) -> bool:
        return self.prelude <= layer < self.loop_end

    def starts_region(self, layer: int) -> bool:
        """Whether `layer` reads a whole hidden state rather than the previous
        layer's output and residual: the first of the prelude, the loop or the
        coda."""
        return layer in (0, self.prelude, self.loop_end)

    @classmethod
    def from_config(cls, config) -> LoopLayout:
        """`config`'s schedule, checked: every shape this refuses would load
        and serve wrong text."""
        prelude = int(config.loop_prelude_layers)
        loop = int(config.loop_layers)
        coda = int(config.loop_coda_layers)
        cycles = int(config.loop_cycles)
        window = int(config.loop_swa_window)
        kinds = list(config.indexer_types)
        if cycles != 2:
            raise ValueError(f"a looped decoder runs 2 cycles here, not {cycles}")
        if min(prelude, loop, coda, window) <= 0:
            raise ValueError(
                "a looped decoder needs a prelude, a loop, a coda and a window; got "
                f"{prelude} + {loop} + {coda} layers, window {window}"
            )
        if prelude + loop + coda != int(config.num_hidden_layers):
            raise ValueError(
                f"{prelude} + {loop} + {coda} looped-decoder layers are not the "
                f"config's num_hidden_layers {config.num_hidden_layers}"
            )
        if len(kinds) != prelude + loop + coda or set(kinds) - {"full", "shared"}:
            raise ValueError(
                "indexer_types must name every layer 'full' or 'shared'; got "
                f"{len(kinds)} entries of {sorted(set(kinds))}"
            )
        # A "shared" first layer would read the selection of the region before
        # it, which the loop's second cycle leaves behind for the coda.
        for name, first in (
            ("prelude", 0),
            ("loop", prelude),
            ("coda", prelude + loop),
        ):
            if kinds[first] != "full":
                raise ValueError(
                    f"the {name}'s first layer {first} must run its own indexer"
                )
        selection, selection_of = -1, []
        for kind in kinds[prelude : prelude + loop]:
            selection += kind == "full"
            selection_of.append(selection)
        return cls(prelude, loop, coda, window, tuple(selection_of))


def second_cycle_row_lengths(
    row_ends: np.ndarray, topk: int, window: int
) -> np.ndarray:
    """KV entries a second-cycle query row reads, for a row that sees
    `row_ends` tokens (its own included; 0 for a padding row): the first
    cycle's selection, then the window."""
    row_ends = np.maximum(np.asarray(row_ends, dtype=np.int64), 0)
    return np.minimum(row_ends, topk) + np.minimum(row_ends, window)


def loop_page_rows(hf_config) -> dict[str, list[int]]:
    """What an offloaded block's bytes depend on beyond the layer count: which
    layers have two KV rows. For the storage namespace."""
    layout = LoopLayout.from_config(hf_config)
    return {"two_row_layers": [layout.prelude, layout.loop_end]}
