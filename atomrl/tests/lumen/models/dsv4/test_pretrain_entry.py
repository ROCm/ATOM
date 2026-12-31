# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSV4 pretrain, conversion and checkpoint entry points on CPU."""

import importlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from .dsv4_attention_cpu import load_module


@pytest.fixture(scope="module")
def entry(dsv4):
    return importlib.import_module("atomrl.lumen.models.dsv4.megatron.pretrain")


def _stage(*, first=True, mtp=False, hash_layer=1):
    model = torch.nn.Module()
    model.pre_process = first
    model.mtp_process = mtp
    if hash_layer is not None:
        model.mlp = torch.nn.Module()
        router = model.mlp.router = torch.nn.Module()
        router.layer_number = hash_layer
        router.register_buffer("tid2eid", torch.full((4, 2), -1, dtype=torch.int32))
        router.weight = torch.nn.Parameter(torch.zeros(4, 2))
    return model


@pytest.mark.parametrize("sharded", [True, False])
@pytest.mark.parametrize(
    "key", ["layers.1.ffn.gate.tid2eid", "model.layers.1.mlp.topk.tid2eid"]
)
def test_random_init_loads_only_local_hash_tables(
    entry, tmp_path, monkeypatch, sharded, key
):
    safetensors = pytest.importorskip("safetensors.torch")
    monkeypatch.setattr(entry, "print_rank_0", lambda msg: None)
    table = torch.arange(8).view(4, 2)
    filename = "part.safetensors" if sharded else "model.safetensors"
    safetensors.save_file(
        {key: table, "layers.1.ffn.gate.weight": torch.ones(4, 2)}, tmp_path / filename
    )
    if sharded:
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {key: filename}})
        )
    args = SimpleNamespace(load=None, dsv4_tid2eid_checkpoint=tmp_path)
    model = _stage(hash_layer=2)
    entry._init_hash_routing(model, args)
    torch.testing.assert_close(model.mlp.router.tid2eid, table.int())
    assert model.mlp.router.weight.count_nonzero() == 0


def test_hash_routing_checks_only_stages_that_use_tokens(entry):
    args = SimpleNamespace(load=None, pretrained_checkpoint=None)
    entry._init_hash_routing(_stage(first=False, hash_layer=None), args)
    with pytest.raises(ValueError, match="--dsv4-tid2eid-checkpoint"):
        entry._init_hash_routing(_stage(), args)
    for source in ("load", "pretrained_checkpoint"):
        args = SimpleNamespace(load=None, pretrained_checkpoint=None)
        setattr(args, source, "checkpoint")
        entry._init_hash_routing(_stage(), args)
        entry._init_hash_routing(_stage(first=False, mtp=True), args)
        with pytest.raises(ValueError, match="input IDs"):
            entry._init_hash_routing(_stage(first=False), args)


def test_converter_builds_before_bridge_loads(entry, monkeypatch):
    monkeypatch.delenv("LUMEN_DSV4_LINEAR_FP8", raising=False)
    monkeypatch.delenv("LUMEN_FUSED_SWIGLU_QUANT", raising=False)
    args = SimpleNamespace(
        reset_attention_mask=False,
        reset_position_ids=False,
        vocab_size=128,
        dsa_indexer_loss_coeff=None,
    )
    config = entry.dsv4_transformer_config_from_args(args, SimpleNamespace())
    assert config.dsv4_csa_mode == "sparse"
    assert config.dsa_indexer_loss_coeff == 0

    def provider(builder, **kwargs):
        assert builder is entry.dsv4_gpt_builder
        return _stage()

    monkeypatch.setitem(
        sys.modules, "model_provider", SimpleNamespace(model_provider=provider)
    )
    convert = load_module(
        "_dsv4_convert", "lumen/examples/dsv4/tools/megatron_convert.py"
    )
    model = convert.get_convert_model_provider(args)(pre_process=True)
    assert (model.mlp.router.tid2eid == -1).all()


def test_fnuz_is_rejected_before_model_allocation(entry, monkeypatch):
    monkeypatch.setenv("LUMEN_DSV4_LINEAR_FP8", "1")
    monkeypatch.setitem(
        sys.modules,
        "atomrl.lumen.quantize.config",
        SimpleNamespace(_get_float8_e4m3=lambda: torch.float8_e4m3fnuz),
    )
    provider = MagicMock()
    with pytest.raises(RuntimeError, match="OCP.*BF16"):
        entry.dsv4_model_provider(provider, None)
    provider.assert_not_called()


@pytest.mark.parametrize("node_local", [True, False])
def test_shared_checkpoints_keep_the_standard_embedding_key(
    entry, monkeypatch, node_local
):
    own_copy = MagicMock()
    monkeypatch.setitem(
        sys.modules,
        "atomrl.lumen.models.dsv4.megatron.mtp",
        SimpleNamespace(
            get_dsv4_mtp_block_spec=MagicMock(),
            checkpoint_dsv4_mtp_embedding_on_its_stage=own_copy,
        ),
    )
    monkeypatch.setattr(entry, "print_rank_0", MagicMock())
    monkeypatch.setattr(entry, "import_module", MagicMock())
    monkeypatch.setattr(entry, "dsv4_transformer_config_from_args", MagicMock())
    monkeypatch.setattr(entry, "GPTModel", MagicMock())
    args = MagicMock(mtp_num_layers=1, dsv4_node_local_checkpoint=node_local)
    model = entry.dsv4_gpt_builder(args, pre_process=False, post_process=True)
    if node_local:
        own_copy.assert_called_once_with(model)
    else:
        own_copy.assert_not_called()


def test_mtp_schedule_updates_the_unwrapped_virtual_chunk(entry, monkeypatch):
    from megatron import training
    from megatron.core import utils

    wrapper = MagicMock(
        config=SimpleNamespace(dsv4_sample_isolation=False, dsa_indexer_loss_coeff=0),
        vp_stage=1,
    )
    chunk = SimpleNamespace(
        mtp_process=True, config=SimpleNamespace(mtp_loss_scaling_factor=0.3)
    )
    monkeypatch.setattr(utils, "unwrap_model", lambda model: chunk)
    monkeypatch.setattr(entry, "get_args", lambda: SimpleNamespace(mtp_num_layers=1))
    monkeypatch.setattr(training, "get_timers", MagicMock())
    monkeypatch.setitem(
        sys.modules,
        "atomrl.lumen.models.dsv4.megatron.mtp",
        SimpleNamespace(dsv4_mtp_loss_scaling_factor=lambda args: 0.1),
    )
    monkeypatch.setitem(
        sys.modules,
        "pretrain_gpt",
        SimpleNamespace(
            get_batch=lambda data, vp: (None,) * 6,
            loss_func=lambda *a, **kw: None,
            stimer=MagicMock(),
        ),
    )
    entry.dsv4_forward_step(None, wrapper)
    assert chunk.config.mtp_loss_scaling_factor == 0.1
    assert not hasattr(wrapper.config, "mtp_loss_scaling_factor")
