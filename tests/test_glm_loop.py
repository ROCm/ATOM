# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GLM-5.4's looped decoder, host side: its layer schedule, what its second
cycle reads, and how its config is loaded, routed and refused. The second
cycle on the GPU is tests/gpu/attentions/test_loop_mla.py."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from atom.config import SpeculativeConfig, _looped_decoder_refusals, get_hf_config
from atom.kv_transfer.offload.config import build_page_namespace
from atom.model_ops.attentions.loop_layout import LoopLayout, second_cycle_row_lengths
from atom.utils import selector
from atom.utils.selector import Family, attn_family, has_mla_indexer

# GLM-5.4's: 0, 1, 2, then every fourth layer from 6.
FULL = {0, 1, 2, *range(6, 78, 4)}


def text_config(**changes) -> dict:
    layers = 78
    config = {
        "model_type": "glm_loop_text",
        "num_hidden_layers": layers,
        "num_nextn_predict_layers": 1,
        "loop_prelude_layers": 26,
        "loop_layers": 28,
        "loop_coda_layers": 24,
        "loop_cycles": 2,
        "loop_swa_window": 128,
        "layer_types": ["indexed_attention"] * layers,
        "indexer_types": ["full" if i in FULL else "shared" for i in range(layers)],
        "kv_lora_rank": 512,
        "index_topk": 2048,
        "first_k_dense_replace": 3,
        "rope_parameters": {
            "mrope_section": [8, 12, 12],
            "rope_theta": 8000000,
            "rope_type": "default",
        },
    }
    return config | changes


def layout(**changes) -> LoopLayout:
    return LoopLayout.from_config(SimpleNamespace(**text_config(**changes)))


class TestTheSchedule:

    def test_glm_5_4s(self):
        got = layout()

        assert (got.prelude, got.loop_end, got.num_layers) == (26, 54, 78)
        assert [i for i in range(78) if got.in_loop(i)] == list(range(26, 54))
        assert [i for i in range(78) if got.starts_region(i)] == [0, 26, 54]

    def test_a_looped_layer_reads_the_last_selection_before_it(self):
        got = layout()

        # Indexers at 26, 30, ..., 50, each read by its own layer and the next 3.
        assert got.num_selections == 7
        assert got.selection_of == tuple(i // 4 for i in range(28))

    @pytest.mark.parametrize(
        "changes, says",
        [
            ({"loop_cycles": 3}, "2 cycles"),
            ({"loop_layers": 27}, "num_hidden_layers"),
            ({"loop_swa_window": 0}, "a window"),
            ({"indexer_types": ["full"] * 77}, "77 entries"),
            ({"indexer_types": ["full"] * 77 + ["none"]}, "'full' or 'shared'"),
            *(
                (
                    {
                        "indexer_types": [
                            "shared" if i == first else "full" for i in range(78)
                        ]
                    },
                    f"first layer {first}",
                )
                for first in (0, 26, 54)
            ),
        ],
    )
    def test_a_schedule_it_would_serve_wrong_is_refused(self, changes, says):
        with pytest.raises(ValueError, match=says):
            layout(**changes)


def test_a_second_cycle_row_is_the_selection_and_the_window():
    # Padding, one token, the window's edges, the top-k's edges, past both.
    ends = np.array([0, 1, 127, 128, 129, 2047, 2048, 2049, 100000])

    assert second_cycle_row_lengths(ends, 2048, 128).tolist() == [
        0,
        2,
        254,
        256,
        257,
        2175,
        2176,
        2176,
        2176,
    ]


class TestTheConfig:

    @staticmethod
    def load(tmp_path, **changes):
        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "glm_loop",
                    "architectures": ["GlmLoopForConditionalGeneration"],
                    "text_config": text_config(**changes),
                    "vision_config": {"model_type": "glm_loop_vision"},
                    "quantization_config": {"quant_method": "quark"},
                }
            )
        )
        return get_hf_config(str(tmp_path))

    def test_the_text_config_is_what_the_shared_mla_code_reads(self, tmp_path):
        config = self.load(tmp_path)

        assert config.architectures == ["GlmLoopForConditionalGeneration"]
        assert config.quantization_config == {"quant_method": "quark"}
        # indexer_types is read under it.
        assert config.use_index_cache is True
        assert config.moe_layer_freq == 1
        assert LoopLayout.from_config(config) == layout()

    def test_text_positions_are_plain_rope(self, tmp_path):
        """The runner lays out [3, N] positions for a config with sections."""
        rope = self.load(tmp_path).rope_parameters

        assert "mrope_section" not in rope
        assert rope["rope_theta"] == 8000000

    def test_an_unknown_layer_kind_is_refused(self, tmp_path):
        kinds = ["indexed_attention"] * 77 + ["linear_attention"]

        with pytest.raises(ValueError, match="linear_attention"):
            self.load(tmp_path, layer_types=kinds)


class TestTheAttention:

    def test_its_family_is_its_own_mla(self):
        config = SimpleNamespace(**text_config())

        assert attn_family(config) is Family.LOOP_MLA
        assert Family.LOOP_MLA.is_mla
        assert has_mla_indexer(config)

    def test_its_draft_is_ordinary_mla(self):
        """The MTP layer runs once, after the coda."""
        draft = SimpleNamespace(**text_config(model_type="glm_loop_mtp"))

        assert attn_family(draft) is Family.MLA

    @pytest.mark.parametrize("engine", ["use_sglang", "use_vllm"])
    def test_the_plugins_are_refused(self, engine):
        flags = {"use_sglang": False, "use_vllm": False, engine: True}

        with pytest.raises(NotImplementedError, match="native ATOM"):
            selector._cached_get_attn_backend.__wrapped__(
                Family.LOOP_MLA, flags["use_sglang"], flags["use_vllm"]
            )

    def test_the_triton_decode_is_refused(self, monkeypatch):
        monkeypatch.setenv("ATOM_USE_TRITON_MLA", "1")

        with pytest.raises(ValueError, match="ATOM_USE_TRITON_MLA"):
            selector._cached_get_attn_backend.__wrapped__(Family.LOOP_MLA, False, False)


def test_the_draft_is_the_loops_own():
    config = SimpleNamespace(**text_config())
    config.architectures = ["GlmLoopForConditionalGeneration"]
    config.update = lambda values: vars(config).update(values)

    SpeculativeConfig.hf_config_override(config)

    assert config.model_type == "glm_loop_mtp"
    assert config.architectures == ["GlmLoopMTPModel"]
    assert config.n_predict == 1


def test_modes_that_split_the_loop_are_refused():
    config = SimpleNamespace(
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_tbo=False,
        enable_tbo_decode=False,
        kv_transfer_config={},
    )
    assert _looped_decoder_refusals(config) == []

    config.pipeline_parallel_size = 2
    config.prefill_context_parallel_size = 2
    config.decode_context_parallel_size = 2
    config.enable_tbo_decode = True
    config.kv_transfer_config = {"kv_connector": "mooncake"}
    assert _looped_decoder_refusals(config) == [
        "pipeline parallel",
        "prefill context parallel",
        "decode context parallel",
        "TBO",
        "KV transfer other than lmcache_offload",
    ]


@pytest.mark.parametrize(
    ("kv_transfer_config", "served"),
    [
        ({"kv_connector": "lmcache_offload", "kv_role": "offload"}, True),
        # One connector of a pair still describes one KV row a layer.
        (
            {
                "kv_connector": "multi",
                "connectors": [
                    {"kv_connector": "mooncake", "kv_role": "kv_producer"},
                    {"kv_connector": "lmcache_offload", "kv_role": "offload"},
                ],
            },
            False,
        ),
        ({"kv_connector": "lmcache_mp", "kv_role": "offload"}, False),
        ({"kv_connector": "mooncake_store", "kv_role": "offload"}, False),
        ({"kv_connector": "no-such-connector", "kv_role": "offload"}, False),
    ],
)
def test_only_lmcache_offload_carries_the_loops_kv_rows(kv_transfer_config, served):
    config = SimpleNamespace(
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_tbo=False,
        enable_tbo_decode=False,
        kv_transfer_config=kv_transfer_config,
    )
    refused = [] if served else ["KV transfer other than lmcache_offload"]
    assert _looped_decoder_refusals(config) == refused


def test_an_offloaded_block_is_named_by_which_layers_run_twice():
    """The layer count and indexer types alike, a block's KV rows are not."""

    def namespace(loop, coda):
        config = SimpleNamespace(
            model="glm",
            kv_cache_dtype="fp8",
            kv_cache_block_size=64,
            hf_config=SimpleNamespace(
                **text_config(loop_layers=loop, loop_coda_layers=coda)
            ),
        )
        return build_page_namespace(config, SimpleNamespace(chunk_size=256), 4)

    assert namespace(28, 24) == namespace(28, 24)
    assert namespace(28, 24) != namespace(24, 28)
