# SPDX-License-Identifier: MIT

"""Qwen3.8's QSA cache rules: which caches a server keeps, and which KV
transfer may move them. No kernels, so these run without a GPU."""

from types import SimpleNamespace

import pytest
import torch

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.model_ops.qwen4_exp.qsa_cache_rules import (
    QSA_DRAFT_ROWS,
    QSA_ROWS,
    qsa_cache_formats,
    qsa_page_segments,
    qsa_paged_layout_id,
    qsa_raw_rows_per_page,
    qsa_row_space,
)
from atom.model_ops.qwen4_exp.qsa_kv_transfer import check_kv_transfer


@pytest.mark.parametrize(
    ("kv", "index", "expected"),
    [
        ("bf16", None, ("bf16", "bf16")),
        ("auto", None, ("bf16", "bf16")),
        ("fp8", None, ("fp8", "fp8")),
        ("fp8", "bf16", ("fp8", "bf16")),
        ("fp8", "fp4", ("fp8", "fp4")),
        ("bf16", "fp8", ("bf16", "fp8")),
    ],
)
def test_cache_formats_follow_the_kv_dtype(kv, index, expected):
    assert (
        qsa_cache_formats(SimpleNamespace(kv_cache_dtype=kv, index_cache_dtype=index))
        == expected
    )


@pytest.mark.parametrize(("kv", "index"), [("int8", None), ("fp4", None)])
def test_cache_formats_reject_unserved(kv, index):
    with pytest.raises(ValueError, match="Qwen QSA serves"):
        qsa_cache_formats(SimpleNamespace(kv_cache_dtype=kv, index_cache_dtype=index))


def _check(kv_transfer_config):
    check_kv_transfer(SimpleNamespace(kv_transfer_config=kv_transfer_config))


_PD = "disaggregated.*kv_connector={!r}"
_NO_IMAGE = "kv_connector={!r} does not read"


@pytest.mark.parametrize(
    "kv_transfer_config, backend, error",
    [
        ({"kv_connector": "mooncake", "kv_role": "kv_producer"}, "mooncake", _PD),
        ({"kv_connector": "moriio", "kv_role": "kv_consumer"}, "moriio", _PD),
        # No connector named: the factory defaults to moriio.
        ({"kv_role": "kv_producer"}, "moriio", _PD),
        (
            {
                "kv_connector": "multi",
                "connectors": [
                    {"kv_connector": "lmcache_offload", "kv_role": "offload"},
                    {"kv_connector": " MOONCAKE ", "kv_role": "kv_producer"},
                ],
            },
            "mooncake",
            _PD,
        ),
        (
            {
                "kv_connector": "multi",
                "connectors": [
                    {"kv_connector": "mooncake", "kv_role": "kv_producer"},
                    {"kv_connector": "lmcache_offload", "kv_role": "offload"},
                ],
            },
            "mooncake",
            _PD,
        ),
        # Checked by the canonical name the connector is built from.
        ({"kv_connector": "Mooncake", "kv_role": "kv_producer"}, "mooncake", _PD),
        ({"kv_connector": " moriio", "kv_role": "kv_consumer"}, "moriio", _PD),
        ({"kv_connector": "MoRIIO", "kv_role": "kv_consumer"}, "moriio", _PD),
        (
            {"kv_connector": "Mooncake_Store", "kv_role": "offload"},
            "mooncake_store",
            _NO_IMAGE,
        ),
    ],
)
def test_kv_transfers_that_drop_the_state_are_refused(
    kv_transfer_config, backend, error
):
    """A P/D peer or page-only tier would move QSA pages without GDN/PLE state."""
    with pytest.raises(ValueError, match=error.format(backend)):
        _check(kv_transfer_config)


@pytest.mark.parametrize("reads", [True, False])
def test_qwen38_runs_any_tier_that_declares_it_reads_page_images(monkeypatch, reads):
    """The knowledge lives on the registration, not in a Qwen3.8 list."""
    name = "page_image_tier_under_test"
    monkeypatch.setitem(KVConnectorFactory._registry, name, {})
    monkeypatch.setitem(KVConnectorFactory._aliases, name, name)
    monkeypatch.setitem(KVConnectorFactory._offload, name, True)
    monkeypatch.setitem(KVConnectorFactory._reads_page_images, name, reads)
    kv_transfer_config = {"kv_connector": name, "kv_role": "offload"}
    if reads:
        _check(kv_transfer_config)
    else:
        with pytest.raises(ValueError, match=f"kv_connector={name!r} does not"):
            _check(kv_transfer_config)


_IN_PROCESS = {"kv_connector": "LMCacheOffloadConnector", "kv_role": "offload"}
_MP = {"kv_connector": "lmcache_mp", "kv_role": "offload"}


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        None,
        _IN_PROCESS,
        _MP,
        {"kv_connector": "multi", "connectors": [_MP, _IN_PROCESS]},
    ],
    ids=["no_transfer", "in_process", "lmcache_mp", "multi"],
)
def test_qwen38_runs_without_transfer_and_on_every_page_image_tier(kv_transfer_config):
    _check(kv_transfer_config)


_MTP = SimpleNamespace(method="mtp", num_speculative_tokens=3)


@pytest.mark.parametrize(
    "kv_cache_dtype, index_cache_dtype, draft_env, spec, draft",
    [
        ("fp8", None, "1", _MTP, True),
        ("bf16", "fp4", "1", _MTP, True),  # a quantized index cache alone
        ("fp8", "fp8", "0", _MTP, False),
        ("bf16", None, "1", _MTP, False),  # nothing to keep in BF16
        ("auto", "bfloat16", "1", _MTP, False),
        (
            "fp8",
            "fp8",
            "1",
            SimpleNamespace(method="eagle3", num_speculative_tokens=3),
            False,
        ),
        ("fp8", "fp8", "1", None, False),
    ],
)
def test_the_draft_rows_and_the_page_namespace_read_one_rule(
    monkeypatch, kv_cache_dtype, index_cache_dtype, draft_env, spec, draft
):
    monkeypatch.setenv("ATOM_QSA_DRAFT_KV_BF16", draft_env)
    config = SimpleNamespace(
        kv_cache_dtype=kv_cache_dtype,
        index_cache_dtype=index_cache_dtype,
        multimodal_config=None,
        speculative_config=spec,
        kv_cache_block_size=64,
        hf_config=SimpleNamespace(indexer_compress_ratio=4),
    )
    assert qsa_page_segments(config)["draft_kv"] == ("bf16" if draft else "target")
    formats = qsa_cache_formats(config)
    if spec is _MTP:
        assert qsa_row_space(formats, 40, 40) == (QSA_DRAFT_ROWS if draft else QSA_ROWS)
    assert qsa_row_space(formats, 39, 40) == QSA_ROWS


_KV = ((4, 2, 8), torch.bfloat16)
_PLE = [("conv", (16, 10), torch.bfloat16), ("ngram", (3,), torch.int64)]


def test_the_layout_id_spells_the_storage_the_page_fields_and_the_ple_planes():
    layout = qsa_paged_layout_id(
        "gdn-paged-state-v1:base", "vk", [("k", *_KV), ("v", *_KV)], _PLE
    )
    kv = "(4,2,8),torch.bfloat16"
    assert layout == (
        f"gdn-paged-state-v1:base:ssm_storage=vk:page=k={kv};v={kv}"
        ":ple_conv=(16,10),torch.bfloat16:ple_ngram=(3,),torch.int64"
    )
    assert qsa_paged_layout_id("base", "kv", [("k", *_KV)], []) == (
        f"base:ssm_storage=kv:page=k={kv}"
    )


@pytest.mark.parametrize(
    "other",
    [
        [("k", (4, 2, 4), torch.bfloat16)],  # same name, other shape
        [("k", (4, 2, 8), torch.uint8)],  # same name, other dtype
        [("v", *_KV)],
    ],
)
def test_the_layout_id_tells_page_fields_apart(other):
    assert qsa_paged_layout_id("base", "kv", [("k", *_KV)], _PLE) != (
        qsa_paged_layout_id("base", "kv", other, _PLE)
    )


@pytest.mark.parametrize(
    "window, block_size, ratio, num_spec, raw_rows_per_page",
    [
        (None, 64, 4, 3, 16),  # the default window, MTP 3
        ("16", 64, 4, 0, 16),
        ("32", 64, 4, 3, 32),
        ("16", 128, 4, 3, 16),
        ("0", 64, 4, 3, 64),  # off: one row a token
        ("16", 16, 4, 0, 16),  # a page no larger than the window keeps every token
        ("64", 64, 4, 0, 64),
        ("128", 64, 4, 0, 64),
        ("32", 48, 4, 0, 48),  # a page the window does not tile keeps every token
        # The window holds a step's num_spec + 1 rows beside its open group's
        # ratio - 1.
        ("16", 64, 4, 12, 16),
        ("16", 64, 4, 13, 64),
        ("32", 64, 4, 13, 32),
        ("16", 128, 16, 0, 16),
        ("16", 128, 16, 1, 128),
        ("16", 64, 32, 0, 64),
    ],
)
def test_the_raw_key_window_rows_a_page(
    monkeypatch, window, block_size, ratio, num_spec, raw_rows_per_page
):
    if window is None:
        monkeypatch.delenv("ATOM_QSA_RAW_WINDOW", raising=False)
    else:
        monkeypatch.setenv("ATOM_QSA_RAW_WINDOW", window)
    assert qsa_raw_rows_per_page(block_size, ratio, num_spec) == raw_rows_per_page


@pytest.mark.parametrize(
    "window, raw_rows_per_page", [("16", 16), ("32", 32), ("0", None)]
)
def test_the_page_namespace_tells_raw_windows_apart(
    monkeypatch, window, raw_rows_per_page
):
    monkeypatch.setenv("ATOM_QSA_RAW_WINDOW", window)
    config = SimpleNamespace(
        kv_cache_dtype="fp8",
        index_cache_dtype="bf16",
        multimodal_config=None,
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=3),
        kv_cache_block_size=64,
        hf_config=SimpleNamespace(indexer_compress_ratio=4),
    )
    assert qsa_page_segments(config).get("raw_rows_per_page") == raw_rows_per_page


@pytest.mark.parametrize("window", ["8", "24", "48", "-16"])
def test_the_raw_key_window_must_be_a_power_of_two_of_at_least_16(monkeypatch, window):
    monkeypatch.setenv("ATOM_QSA_RAW_WINDOW", window)
    with pytest.raises(ValueError, match="ATOM_QSA_RAW_WINDOW"):
        qsa_raw_rows_per_page(64, 4)


def test_the_layout_id_tells_the_ssm_storage_and_the_ple_planes_apart():
    ids = {
        qsa_paged_layout_id("base", storage, [("k", *_KV)], planes)
        for storage in ("kv", "vk")
        for planes in (_PLE, _PLE[:1], _PLE[::-1], [])
    }
    assert len(ids) == 8
