# SPDX-License-Identifier: MIT
"""DP replicas share Store object ranks and have distinct profiling identities."""

import logging
import os
from types import SimpleNamespace

import test_mooncake_store_offload as offload

aiter_arch = offload.aiter_arch
cluster = offload.cluster
make_worker = offload.make_worker
_save_req = offload._save_req
_load_req = offload._load_req


def test_save_and_load_profiles_identify_dp_worker(make_worker, monkeypatch, caplog):
    worker, _gpu = make_worker()
    worker._config.parallel_config = SimpleNamespace(data_parallel_rank=1)
    monkeypatch.setattr(worker, "_profile_enabled", lambda: True)
    with caplog.at_level(logging.INFO, logger="atom"):
        worker._do_save_req(_save_req(9, 40))
        worker._do_load_req(
            _load_req(9, hbm=8, lmc=40, block_ids=list(range(100, 110)))
        )
    for marker in ("[OFFLOAD-SAVE-PROF]", "[OFFLOAD-LOAD-PROF]"):
        records = [r.getMessage() for r in caplog.records if marker in r.getMessage()]
        assert len(records) == 1
        assert "rank=0 " in records[0]
        assert f"dp_rank=1 pid={os.getpid()}" in records[0]
