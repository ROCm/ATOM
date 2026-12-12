# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A cold control is valid only when the observed forward shape/content match."""

import copy

import pytest
import torch
from compare_qwen4_exp_pd_prefix_shape import (
    find_event,
    output_gap,
    shape_signature,
    state_differences,
)


def event():
    return {
        "rank": 0,
        "input_shape": [33],
        "query_start_loc": [0, 33],
        "rows": [
            {
                "rid": "cold",
                "prefix": 4992,
                "extend": 33,
                "slot": 2,
                "query_sha256": "same_tokens",
            }
        ],
    }


def test_control_can_use_different_physical_slots():
    cold = event()
    warm = copy.deepcopy(cold)
    warm["rows"][0].update(rid="warm", slot=19)
    assert shape_signature(cold) == shape_signature(warm)


@pytest.mark.parametrize(
    "field,value",
    [("prefix", 4928), ("extend", 32), ("query_sha256", "different_tokens")],
)
def test_same_concurrency_does_not_imply_a_matched_control(field, value):
    cold, warm = event(), event()
    warm["rows"][0][field] = value
    assert shape_signature(cold) != shape_signature(warm)


def test_padding_and_batch_layout_must_match():
    cold, warm = event(), event()
    warm["input_shape"] = [64]
    assert shape_signature(cold) != shape_signature(warm)
    warm = event()
    warm["rows"].append(
        {
            "rid": "other",
            "prefix": 4992,
            "extend": 2,
            "slot": 8,
            "query_sha256": "other_tokens",
        }
    )
    warm["input_shape"] = [35]
    warm["query_start_loc"] = [0, 33, 35]
    assert shape_signature(cold) != shape_signature(warm)


def test_missing_or_ambiguous_trace_is_not_accepted():
    e = event()
    assert find_event({"events": [e]}, "cold", 0, prefix=4992) == (e, 0)
    with pytest.raises(ValueError, match="got 0"):
        find_event({"events": [e]}, "cold", 0, prefix=0)
    with pytest.raises(ValueError, match="got 2"):
        find_event({"events": [e, e]}, "cold", 0, prefix=4992)


def test_equal_batch_sizes_still_require_the_same_row_order():
    cold = event()
    second = dict(cold["rows"][0], rid="other", query_sha256="other_tokens")
    cold["rows"].append(second)
    cold["input_shape"] = [66]
    cold["query_start_loc"] = [0, 33, 66]
    warm = copy.deepcopy(cold)
    warm["rows"].reverse()
    assert shape_signature(cold) != shape_signature(warm)


def test_state_copy_check_is_byte_exact_and_checks_layout():
    a = {"state": torch.tensor([0.0, 1.0])}
    assert state_differences(a, a)["state"]["same_bytes"]
    b = {"state": torch.tensor([-0.0, 1.0])}
    result = state_differences(a, b)["state"]
    assert not result["same_bytes"]
    assert result["max_abs"] == 0
    with pytest.raises(ValueError, match="layout differs"):
        state_differences(a, {"state": torch.zeros(3)})


def test_different_output_lengths_do_not_compare_only_common_tokens():
    def sample(tokens):
        return {"response": {"meta_info": {"output_token_logprobs": tokens}}}

    assert output_gap(sample([[-0.1, 7]]), sample([[-0.1, 7], [-0.2, 8]])) is None
