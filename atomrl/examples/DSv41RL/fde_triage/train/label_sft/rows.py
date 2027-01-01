# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Training rows: the prompt, a fixed opening of the answer, and the label, the only supervised part.

Nothing here imports AtomRL, so the data tools and the tests use it as it is.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any

import torch

# The model answers in JSON, the best label first. The opening closes the
# reasoning the chat template opened, so the label is learned at the place
# where the model names it; the suffix is what the model writes next, and only
# fixes how the label's last token is cut.
PREFIX = '</think>{"ranking":["'
SUFFIX = '","'


def answer_format() -> tuple[str, str]:
    """The opening and the suffix of this run (LABEL_SFT_PREFIX, LABEL_SFT_SUFFIX)."""
    return (
        os.environ.get("LABEL_SFT_PREFIX", PREFIX),
        os.environ.get("LABEL_SFT_SUFFIX", SUFFIX),
    )


def owners(reward_model: Mapping[str, Any]) -> list[str]:
    """The right labels of a row, from its ``reward_model.ground_truth`` JSON."""
    return [str(x) for x in json.loads(reward_model["ground_truth"])["owners"]]


def trainable(reward_models: Sequence[Mapping[str, Any]]) -> list[bool]:
    """Which rows train: those with exactly one right label. The others stay in the
    file, since the shuffle is over every row of it."""
    return [len(owners(r)) == 1 for r in reward_models]


def label_row(
    tokenizer: Any,
    prompt_ids: Sequence[int],
    label: str,
    prefix: str = PREFIX,
    suffix: str = SUFFIX,
) -> tuple[list[int], int]:
    """(token ids of prompt + prefix + label, tokens of the label at their end).

    The label is tokenized between the text the model writes around it, then cut
    after its last token, so its tokens are the ones the model would generate.
    """
    enc = tokenizer(
        prefix + label + suffix, add_special_tokens=False, return_offsets_mapping=True
    )
    begin, end = len(prefix), len(prefix) + len(label)
    offsets = enc["offset_mapping"]
    span = [i for i, (a, b) in enumerate(offsets) if a < end and b > begin]
    if not span or offsets[span[0]][0] != begin or offsets[span[-1]][1] != end:
        raise ValueError(
            f"the tokens of label {label!r} do not start and end with it: a token "
            "spans its border with the prefix or the suffix"
        )
    return list(prompt_ids) + list(enc["input_ids"][: span[-1] + 1]), len(span)


def left_pad(
    rows: Sequence[Sequence[int]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(token ids [B, S], attention mask [B, S]) of rows padded on the left."""
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, width - len(r) :] = torch.tensor(r, dtype=torch.long)
        mask[i, width - len(r) :] = 1
    return ids, mask
