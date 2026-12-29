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
@pytest.mark.parametrize("mode, q", [("DECODE", 1), ("TARGET_VERIFY", 4)])
def test_sglang_s_replay_view_tells_the_live_requests(mode, q, live_bs):
    bs, mode = 4, ForwardMode[mode]
    view = build_replay_fb_view(
        forward_batch=MagicMock(
            forward_mode=mode if live_bs else ForwardMode.IDLE,
            seq_lens_sum=None,
            out_cache_loc=torch.zeros(live_bs * q, dtype=torch.int64),
            lora_ids=None,
        ),
        buffers=MagicMock(),
        bs=bs,
        raw_bs=live_bs,
        num_tokens=bs * q,
        global_num_tokens_cpu=None,
        seq_len_fill_value=1,
        capture_forward_mode=mode,
        is_encoder_decoder=False,
    )
    assert view.batch_size == bs
    assert graph_live_requests(view, tokens_per_req=q) == live_bs
