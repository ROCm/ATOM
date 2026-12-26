# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A request's `array` tokens reach LMCache's keys without becoming a list."""

import subprocess
import sys
from array import array
from types import SimpleNamespace

import pytest

from atom.kv_transfer.offload.mp import lookup as mp_lookup
from atom.kv_transfer.offload.mp.native_state_scheduler import (
    NativeStateLMCacheMPConnectorScheduler,
)
from atom.kv_transfer.offload.mp.scheduler import LMCacheMPConnectorScheduler
from atom.kv_transfer.offload.mp.token_shipping import TokenPrefix
from atom.kv_transfer.offload.mp.worker import LMCacheMPConnector

KINDS = pytest.mark.parametrize(
    "kind", [list, lambda tokens: array("i", tokens)], ids=["list", "array"]
)


@KINDS
@pytest.mark.parametrize(
    "scheduler", [LMCacheMPConnectorScheduler, NativeStateLMCacheMPConnectorScheduler]
)
def test_a_lookup_keeps_the_prompts_type_and_owns_its_tokens(scheduler, kind):
    seq = SimpleNamespace(token_ids=kind([1, 2, 3, 4]), num_prompt_tokens=4)
    impl = scheduler.__new__(scheduler)
    impl.chunk_size = 1
    want = kind(seq.token_ids[: impl._lookup_len(seq)])
    tokens = impl._lookup_token_ids(seq)
    seq.token_ids.append(5)
    seq.token_ids[0] = 9
    assert type(tokens) is type(want) and tokens == want


@KINDS
def test_a_lock_release_names_the_tokens_looked_up(monkeypatch, kind):
    """In the type the caller gave, whatever it does to its own afterwards."""
    freed = []
    adapter = SimpleNamespace(
        maybe_submit_lookup_request=lambda _sid, _tokens: None,
        check_lookup_result=lambda _sid: 4,
        cleanup_lookup_result=lambda _sid: None,
        free_lookup_locks=lambda **kw: freed.append(kw["token_ids"]),
    )
    monkeypatch.setattr(mp_lookup, "_mp_session_id", lambda _config, sid: sid)
    client = mp_lookup._MPLookupClient(
        adapter, config=None, timeout=1.0, poll_interval=0.001
    )
    tokens = kind([1, 2, 3, 4])
    assert client.lookup(tokens, "7") == 4
    tokens[0] = 9
    client.clear_lookup_status("7")
    assert freed == [kind([1, 2, 3, 4])]


def test_a_transfer_takes_its_prefix_of_the_workers_array():
    held = array("i", [7, 300, 70_000, 5, 6])  # runs past the transfer
    request = SimpleNamespace(token_ids=TokenPrefix(held, 3))
    worker = LMCacheMPConnector.__new__(LMCacheMPConnector)
    tokens = worker._spec_prompt_fields(request, 3)["token_ids"]
    held[0] = 1
    held.append(8)
    assert tokens == array("i", [7, 300, 70_000])


_REAL_KEYS = """
from array import array

import msgspec

try:
    from lmcache.integration.atom import multi_process_adapter as mp
except ImportError as exc:
    raise SystemExit(f"skip: {exc}")

tokens = [0, 127, 128, 65_535, 65_536, 2**31 - 1]
for cls in (mp.AtomMPSchedulerAdapter, mp.AtomMPWorkerAdapter):
    adapter = cls.__new__(cls)
    adapter._model_name = "m"
    adapter._parallel = mp.AtomMPParallelConfig(2, 0, 2)
    adapter._hash_cache = None

    def key(tokens):
        if cls is mp.AtomMPSchedulerAdapter:
            return adapter._create_key(tokens, 0, len(tokens), "r", None)
        spec = mp.AtomMPTransferSpec(tokens, [[0]], 0, len(tokens))
        return adapter._create_key("r", spec)

    a, b = key(array("i", tokens)), key(tokens)
    assert a == b and hash(a) == hash(b), cls
    assert msgspec.msgpack.encode(a) == msgspec.msgpack.encode(b), cls
"""


def test_lmcaches_own_key_is_the_same_from_an_array_and_a_list():
    """The installed LMCache, not a double: equal keys, equal bytes on the wire.
    In its own process, since other tests replace LMCache's modules. The private
    fields it sets and `_create_key` were checked against LMCache v0.6.0rc1, the
    release image's (`LMCACHE_TAG` in docker/atom_release.dockerfile)."""
    pytest.importorskip("msgspec")
    done = subprocess.run(
        [sys.executable, "-c", _REAL_KEYS],
        check=False,
        capture_output=True,
        text=True,
    )
    if "skip: " in done.stderr:
        pytest.skip(done.stderr.strip())
    assert done.returncode == 0, done.stderr
