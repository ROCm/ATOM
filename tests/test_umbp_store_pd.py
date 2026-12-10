# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""umbp_store on a P/D prefill instance (CPU only).

`multi[moriio fabric producer, umbp_store]` is the prefill's topology: the
factory sees both leaves and the PAGE map is read.

Port note (k3-455-dev): the M3.1 branch's PP4 stage-publication tests and its
ATOM_M3_INDEX_SHARD refusal are left out; they build on the M3.1 stack's
`test_moriio_pp_fabric` fixtures and index-shard config, which this branch
does not have.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from test_umbp_store_offload import ADDRESS

CHUNK = 256  # umbp_store's default: two 128-token blocks

P_MULTI_UMBP = {
    "kv_connector": "multi",
    "connectors": [
        {
            "kv_connector": "moriio",
            "kv_role": "kv_producer",
            "moriio_backend": "fabric",
            "moriio_mode": "write",
            "handshake_port": 6301,
        },
        {
            "kv_connector": "umbp_store",
            "kv_role": "offload",
            "kv_connector_extra_config": {
                "umbp_store.address": ADDRESS,
                "umbp_store.chunk_tokens": CHUNK,
                "umbp_store.save_pool_mib": 4,
                "umbp_store.load_pool_mib": 4,
            },
        },
    ],
}


def test_the_prefill_topology_is_moriio_then_umbp_store():
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
    from atom.kv_transfer.disaggregation.multi.multi_connector import (
        validate_multi_config,
    )

    kv = json.loads(json.dumps(P_MULTI_UMBP))
    assert len(validate_multi_config(kv)) == 2
    cfg = SimpleNamespace(
        kv_transfer_config=kv,
        hf_config=SimpleNamespace(model_type="minimax_m3", architectures=[]),
    )
    leaves = KVConnectorFactory.leaf_connectors(cfg)
    assert [name for name, _ in leaves] == ["moriio", "umbp_store"]
    assert KVConnectorFactory.topology_reads_block_regions(cfg)
    # MoRIIO parses one region per role, so the builder keeps its P/D map.
    assert not KVConnectorFactory.topology_region_readers_copy_whole_blocks(cfg)
