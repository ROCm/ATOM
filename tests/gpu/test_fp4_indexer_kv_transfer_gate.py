# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""Which transports the FP4 sparse indexer refuses, and which it serves.

`--index_cache_dtype fp4` stores the indexer keys as two planes -- packed E2M1
and a separate e8m0 exponent plane. The P/D backends and the non-dense offload
layouts parse a single `INDEX_CACHE_ROLE` region per layer, so they cannot place
the second plane and are refused -- except Mooncake, which places it by its
`INDEX_SCALE_ROLE` (`moves_fp4_index_planes`). `lmcache_mp` is served: it groups regions by
per-block shape and copies whole blocks, so the scale plane is one more region
(`test_lmcache_mp_builder_views` pins what it publishes).

Dense offload does not read the region map at all: `DenseOffloadConnector
.register_kv_caches` takes `transfer_tensors` and ignores it, building its codec
from the `KVCacheTensor`s, which carry both planes. Refusing it as well -- which
a blanket `if config.kv_transfer_config` does -- costs FP4 the offload path for a
reason that is not about it.

"Offload" is not the line, though: the hybrid/m3/kimi_k3 layouts source their
PAGE bytes from `block_regions`. The line is whether the region map is read,
which `topology_uses_pd_staging` does not answer -- it is about compressor P/D
staging, and `lmcache_mp` declares that False. These pin the real predicate.

The gate is exercised as an unbound method on a stub supplying the three
attributes it reads before deciding, so the predicate under test is the shipped
predicate. `aiter_mla` imports aiter at load, so this file is in the GPU
suite.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from atom.model_ops.attentions.aiter_mla import AiterMLAMetadataBuilder
from atom.plugin.host_framework import HOST_FRAMEWORK_CONNECTOR


def _fp4_builder(kv_transfer_config, *, hf_config=None):
    """A stub carrying only what `get_kv_transfer_tensors` reads before the gate.

    `kv_pool` is a sentinel rather than a pool: reaching it would mean the gate
    fell through, and every later line needs a real one -- so an attribute error
    past this point is the test failing loudly rather than passing by accident.

    `hf_config` reaches `select_offload_layout`, which decides the offload family
    and so whether the regions are read. None is the dense layout.
    """
    return SimpleNamespace(
        model_runner=SimpleNamespace(
            config=SimpleNamespace(
                kv_transfer_config=kv_transfer_config,
                hf_config=hf_config,
            )
        ),
        kv_pool=object(),
        kv_format=None,
        _indexer_fp4=True,
        publishes_fp4_index_planes_for_pd=True,
    )


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        pytest.param({"kv_connector": "lmcache_offload"}, id="lmcache_offload"),
        pytest.param({"kv_connector": "LMCacheConnectorV1"}, id="lmcache-v1-alias"),
        pytest.param({}, id="no-connector"),
        pytest.param(None, id="unset"),
    ],
)
def test_fp4_indexer_serves_dense_offload(kv_transfer_config):
    """Dense offload never reads these regions, so FP4 hands it None, not a raise."""
    builder = _fp4_builder(kv_transfer_config)

    assert (
        AiterMLAMetadataBuilder.get_kv_transfer_tensors(builder) is None
    ), "an offload topology must not be refused the FP4 indexer"


@pytest.mark.parametrize(
    "connector",
    ["moriio", "multi"],
)
def test_fp4_indexer_refuses_region_map_transports(connector):
    """A transport that addresses the cache by region still cannot see plane two.

    The message has to say which transports it means: an operator reading it
    decides between dropping to FP8 and dropping the transport, and a bare "KV
    transfer ... unsupported" sent someone using only dense offload to FP8 for
    nothing.
    """
    builder = _fp4_builder({"kv_connector": connector})

    with pytest.raises(NotImplementedError, match="region map"):
        AiterMLAMetadataBuilder.get_kv_transfer_tensors(builder)


def _passes_the_gate(builder) -> bool:
    """True when the gate let the call through to the (sentinel) pool."""
    try:
        AiterMLAMetadataBuilder.get_kv_transfer_tensors(builder)
    except AttributeError:
        return True
    return False


def test_fp4_indexer_serves_lmcache_mp():
    """`lmcache_mp` reads the regions and is served: it carries both planes.

    Returning None would not do -- `_build_cache_views` raises "lmcache_mp
    requires KVTransferTensors" -- so the gate has to fall through to building
    the regions, which reaches the sentinel pool here.
    """
    assert _passes_the_gate(_fp4_builder({"kv_connector": "lmcache_mp"}))


@pytest.mark.parametrize("heads,rope", [(32, 0), (32, 64), (64, 64)])
@pytest.mark.parametrize(
    "connector",
    [None, "lmcache_mp", "lmcache_offload", "multi", HOST_FRAMEWORK_CONNECTOR],
)
def test_opus_constructor_admits_only_standalone_mp(
    monkeypatch, heads, rope, connector
):
    from atom.models import deepseek_v2

    class PastGate(Exception):
        pass

    def allocate(*args, **kwargs):
        raise PastGate

    monkeypatch.setattr(deepseek_v2, "sparse_indexer_fp4_enabled", lambda *a: True)
    monkeypatch.setattr(deepseek_v2, "ReplicatedLinear", allocate)
    config = SimpleNamespace(
        index_cache_dtype="fp4",
        index_cache_layout="mfma",
        plugin_config=None,
        kv_transfer_config={"kv_connector": connector} if connector else None,
    )
    hf = SimpleNamespace(
        index_topk=2048,
        index_n_heads=heads,
        index_head_dim=128,
        index_rope_dim=rope,
        qk_rope_head_dim=64,
    )

    def construct():
        return deepseek_v2.Indexer(config, hf, 128, 128, None, "fp8")

    with pytest.raises(PastGate if connector in (None, "lmcache_mp") else ValueError):
        construct()
    config.plugin_config = {"mode": "vllm"}
    with pytest.raises(ValueError, match="plugin routes"):
        construct()
    config.plugin_config = None
    config.index_cache_layout = "preshuffle"
    with pytest.raises(PastGate):
        construct()


def test_fp4_indexer_serves_multi_whose_only_region_reader_is_lmcache_mp():
    builder = _fp4_builder(
        {
            "kv_connector": "multi",
            "connectors": [
                {"kv_connector": "lmcache_offload", "kv_role": "offload"},
                {"kv_connector": "lmcache_mp", "kv_role": "offload"},
            ],
        }
    )

    assert _passes_the_gate(builder)


def test_fp4_indexer_refuses_lmcache_mp_beside_a_pd_backend():
    """The P/D sub would read the same regions, so the topology is refused."""
    builder = _fp4_builder(
        {
            "kv_connector": "multi",
            "connectors": [
                {"kv_connector": "lmcache_mp", "kv_role": "offload"},
                {"kv_connector": "moriio", "kv_role": "kv_producer"},
            ],
        }
    )

    with pytest.raises(NotImplementedError, match="region map"):
        AiterMLAMetadataBuilder.get_kv_transfer_tensors(builder)


def test_fp4_indexer_refuses_offload_layouts_that_read_regions():
    """The connector name is not the line; the offload LAYOUT is.

    `lmcache_offload` on a model with `compress_ratios` resolves to the hybrid
    family, whose codec sources its PAGE bytes from `block_regions`. Same name,
    opposite answer.
    """
    builder = _fp4_builder(
        {"kv_connector": "lmcache_offload"},
        hf_config=SimpleNamespace(compress_ratios=[1, 2], architectures=[]),
    )

    with pytest.raises(NotImplementedError, match="region map"):
        AiterMLAMetadataBuilder.get_kv_transfer_tensors(builder)


def test_fp4_indexer_serves_multi_wrapping_only_dense_offload():
    """A `multi` is whatever it wraps, not a name to refuse on sight.

    `MultiConnector.register_kv_caches` forwards `transfer_tensors` to each sub
    unchanged, so a `multi` holding only dense offload hands it to a connector
    that ignores it. Refusing the wrapper would deny a topology that works.
    """
    builder = _fp4_builder(
        {
            "kv_connector": "multi",
            "connectors": [{"kv_connector": "lmcache_offload", "kv_role": "offload"}],
        }
    )

    assert AiterMLAMetadataBuilder.get_kv_transfer_tensors(builder) is None


def test_fp4_indexer_refuses_multi_with_any_region_reader():
    """One region-reading sub is enough: they all get the same `None`."""
    builder = _fp4_builder(
        {
            "kv_connector": "multi",
            "connectors": [
                {"kv_connector": "lmcache_offload", "kv_role": "offload"},
                {"kv_connector": "moriio", "kv_role": "kv_producer"},
            ],
        }
    )

    with pytest.raises(NotImplementedError, match="region map"):
        AiterMLAMetadataBuilder.get_kv_transfer_tensors(builder)


def test_region_map_verdict_comes_from_the_registration():
    """A connector declares this where it is registered, not here.

    The default is "reads them", so a backend that never says otherwise is
    refused rather than quietly handed a `None` its `register_kv_caches` may
    not survive. A connector that consumes only `KVCacheTensor`s declares
    `reads_block_regions=False` at registration and is served without anyone
    editing the attention backend.
    """
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    KVConnectorFactory.register(
        "fp4gate_probe_tensors_only",
        worker_module="atom.kv_transfer.offload.connector",
        worker_class="LMCacheOffloadConnector",
        scheduler_module="atom.kv_transfer.offload.connector",
        scheduler_class="LMCacheOffloadConnectorScheduler",
        reads_block_regions=False,
    )
    KVConnectorFactory.register(
        "fp4gate_probe_default",
        worker_module="atom.kv_transfer.offload.connector",
        worker_class="LMCacheOffloadConnector",
        scheduler_module="atom.kv_transfer.offload.connector",
        scheduler_class="LMCacheOffloadConnectorScheduler",
    )
    try:
        served = _fp4_builder({"kv_connector": "fp4gate_probe_tensors_only"})
        assert AiterMLAMetadataBuilder.get_kv_transfer_tensors(served) is None

        refused = _fp4_builder({"kv_connector": "fp4gate_probe_default"})
        with pytest.raises(NotImplementedError, match="region map"):
            AiterMLAMetadataBuilder.get_kv_transfer_tensors(refused)
    finally:
        for name in ("fp4gate_probe_tensors_only", "fp4gate_probe_default"):
            KVConnectorFactory._registry.pop(name, None)
            KVConnectorFactory._requires_pd_staging.pop(name, None)
            KVConnectorFactory._reads_block_regions.pop(name, None)
            KVConnectorFactory._copies_whole_block_regions.pop(name, None)
            KVConnectorFactory._moves_fp4_index_planes.pop(name, None)
            KVConnectorFactory._reads_page_images.pop(name, None)


def test_fp4_service_comes_from_the_registration_not_the_name():
    """Serving FP4 to a region reader is declared as `copies_whole_block_regions`.

    A new whole-block copier is served without anyone adding its name to the
    attention backend, and one that does not declare it is refused -- even
    beside `lmcache_mp` in a `multi`.
    """
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    KVConnectorFactory.register(
        "fp4gate_probe_whole_blocks",
        worker_module="atom.kv_transfer.offload.mp.connector",
        worker_class="LMCacheMPConnector",
        scheduler_module="atom.kv_transfer.offload.mp.connector",
        scheduler_class="LMCacheMPConnectorScheduler",
        copies_whole_block_regions=True,
    )
    KVConnectorFactory.register(
        "fp4gate_probe_region_parser",
        worker_module="atom.kv_transfer.offload.mp.connector",
        worker_class="LMCacheMPConnector",
        scheduler_module="atom.kv_transfer.offload.mp.connector",
        scheduler_class="LMCacheMPConnectorScheduler",
    )
    try:
        assert _passes_the_gate(
            _fp4_builder({"kv_connector": "fp4gate_probe_whole_blocks"})
        )
        assert _passes_the_gate(
            _fp4_builder(
                {
                    "kv_connector": "multi",
                    "connectors": [
                        {"kv_connector": "fp4gate_probe_whole_blocks"},
                        {"kv_connector": "lmcache_mp", "kv_role": "offload"},
                    ],
                }
            )
        )
        refused = _fp4_builder(
            {
                "kv_connector": "multi",
                "connectors": [
                    {"kv_connector": "lmcache_mp", "kv_role": "offload"},
                    {"kv_connector": "fp4gate_probe_region_parser"},
                ],
            }
        )
        with pytest.raises(NotImplementedError, match="region map"):
            AiterMLAMetadataBuilder.get_kv_transfer_tensors(refused)
    finally:
        for name in ("fp4gate_probe_whole_blocks", "fp4gate_probe_region_parser"):
            KVConnectorFactory._registry.pop(name, None)
            KVConnectorFactory._requires_pd_staging.pop(name, None)
            KVConnectorFactory._reads_block_regions.pop(name, None)
            KVConnectorFactory._copies_whole_block_regions.pop(name, None)
            KVConnectorFactory._moves_fp4_index_planes.pop(name, None)
            KVConnectorFactory._reads_page_images.pop(name, None)


def test_fp4_gate_reads_the_shared_connector_predicate():
    """Pinned to the factory's own answer, not to a second list of names here.

    A connector registered later gets classified once, by the registry it
    declared `requires_pd_staging` to -- not by a copy of that judgement kept in
    the attention backend, which is how the two drift apart.
    """
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    # `lmcache_mp` reads the regions too but is served; see above.
    # So is `mooncake`, which places the scale plane by role; see below.
    for connector in ("lmcache_offload", "moriio", "multi"):
        cfg = {"kv_connector": connector}
        builder = _fp4_builder(cfg)
        refused = KVConnectorFactory.topology_reads_block_regions(
            builder.model_runner.config
        )
        if refused:
            with pytest.raises(NotImplementedError):
                AiterMLAMetadataBuilder.get_kv_transfer_tensors(builder)
        else:
            assert AiterMLAMetadataBuilder.get_kv_transfer_tensors(builder) is None


@pytest.mark.parametrize("connector", ["lmcache_mp"])
def test_fp4_indexer_serves_whole_block_offload_and_multi(connector):
    assert _passes_the_gate(_fp4_builder({"kv_connector": connector}))
    assert _passes_the_gate(
        _fp4_builder(
            {
                "kv_connector": "multi",
                "connectors": [
                    {"kv_connector": "lmcache_offload", "kv_role": "offload"},
                    {"kv_connector": connector, "kv_role": "offload"},
                ],
            }
        )
    )
    with pytest.raises(NotImplementedError, match="region map"):
        AiterMLAMetadataBuilder.get_kv_transfer_tensors(
            _fp4_builder(
                {
                    "kv_connector": "multi",
                    "connectors": [
                        {"kv_connector": connector, "kv_role": "offload"},
                        {"kv_connector": "moriio", "kv_role": "kv_producer"},
                    ],
                }
            )
        )


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        {"kv_connector": "mooncake", "kv_role": "kv_producer"},
        {"kv_connector": "mooncake", "kv_role": "kv_consumer"},
        {
            "kv_connector": "multi",
            "connectors": [
                {"kv_connector": "mooncake", "kv_role": "kv_producer"},
                {"kv_connector": "mooncake_store", "kv_role": "offload"},
            ],
        },
    ],
)
def test_fp4_indexer_serves_mooncake_pd(kv_transfer_config):
    """Mooncake declares `moves_fp4_index_planes`: it stages the data and the
    `INDEX_SCALE_ROLE` planes onto a DCP shard, so P/D is served -- but only
    for a builder that publishes them so (not Kimi-K3's)."""
    assert _passes_the_gate(_fp4_builder(kv_transfer_config))
    kimi = _fp4_builder(kv_transfer_config)
    kimi.publishes_fp4_index_planes_for_pd = False
    with pytest.raises(NotImplementedError, match="region map"):
        AiterMLAMetadataBuilder.get_kv_transfer_tensors(kimi)
