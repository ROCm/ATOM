# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The live requests of a DeepSeek-V4 graph, off SGLang's own replay view. What
is built from them is `tests/test_sglang_v4_graph_padding.py`'s, on CPU; this
module skips without SGLang."""

from unittest.mock import MagicMock

import pytest
import torch

pytest.importorskip("sglang", reason="the replay view is SGLang 0.5.23's")

from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    build_replay_fb_view,
)

from atom.plugin.sglang.deepseek_v4_bridge import graph_live_requests


@pytest.mark.parametrize("live_bs", [4, 3, 0], ids=["full", "padded", "idle"])
@pytest.mark.parametrize(
    "forward_mode, num_tokens_per_req",
    [(ForwardMode.DECODE, 1), (ForwardMode.TARGET_VERIFY, 4)],
    ids=["decode", "target_verify"],
)
def test_sglang_s_replay_view_tells_the_live_requests(
    forward_mode, num_tokens_per_req, live_bs
):
    batch_size = 4
    view = build_replay_fb_view(
        forward_batch=MagicMock(
            forward_mode=forward_mode if live_bs else ForwardMode.IDLE,
            seq_lens_sum=None,
            out_cache_loc=torch.zeros(live_bs * num_tokens_per_req, dtype=torch.int64),
            lora_ids=None,
        ),
        buffers=MagicMock(),
        bs=batch_size,
        raw_bs=live_bs,
        num_tokens=batch_size * num_tokens_per_req,
        global_num_tokens_cpu=None,
        seq_len_fill_value=1,
        capture_forward_mode=forward_mode,
        is_encoder_decoder=False,
    )
    assert view.batch_size == batch_size
    assert graph_live_requests(view, num_tokens_per_req) == live_bs
