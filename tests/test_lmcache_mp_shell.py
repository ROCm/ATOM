# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Public contracts for the capability-selected LMCache MP connector."""

import inspect
from types import SimpleNamespace

import pytest
from conftest import with_min_load

from atom.kv_transfer.disaggregation.base import KVConnectorBase
from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.disaggregation.types import KVTransferTensors
from atom.kv_transfer.offload.mp import (
    native_state_scheduler,
    native_state_worker,
)
from atom.kv_transfer.offload.mp import scheduler as mp_scheduler
from atom.kv_transfer.offload.mp import worker as mp_worker
from atom.kv_transfer.offload.mp.connector import (
    LMCacheMPConnector,
    LMCacheMPConnectorScheduler,
)


def _config():
    return with_min_load(
        SimpleNamespace(
            decode_context_parallel_size=1,
            dcp_config=SimpleNamespace(interleave_size=1),
            kv_transfer_config={
                "kv_connector": "lmcache_mp",
                "kv_role": "offload",
            },
        )
    )


def test_public_connector_is_a_layout_neutral_shell():
    assert LMCacheMPConnector is not mp_worker.LMCacheMPConnector
    assert LMCacheMPConnectorScheduler is not mp_scheduler.LMCacheMPConnectorScheduler


def test_factory_registration_resolves_public_connectors(monkeypatch):
    entry = KVConnectorFactory._registry["lmcache_mp"]
    assert entry == {
        "worker_module": "atom.kv_transfer.offload.mp.connector",
        "worker_class": "LMCacheMPConnector",
        "scheduler_module": "atom.kv_transfer.offload.mp.connector",
        "scheduler_class": "LMCacheMPConnectorScheduler",
    }

    monkeypatch.setattr(
        LMCacheMPConnector,
        "__init__",
        lambda self, config: setattr(self, "config", config),
    )
    monkeypatch.setattr(
        LMCacheMPConnectorScheduler,
        "__init__",
        lambda self, config: setattr(self, "config", config),
    )
    config = _config()

    worker = KVConnectorFactory.create_connector(config, role="worker")
    scheduler = KVConnectorFactory.create_connector(config, role="scheduler")

    assert isinstance(worker, LMCacheMPConnector)
    assert isinstance(scheduler, LMCacheMPConnectorScheduler)
    assert worker.config is config
    assert scheduler.config is config
    assert KVConnectorFactory.canonical_name("LMCacheMPConnector") == "lmcache_mp"


def test_worker_selects_native_state_from_published_contract(monkeypatch):
    selected = []

    class NativeWorker:
        def __init__(self, config):
            selected.append(("native", config))

        def register_kv_caches(self, caches, tensors, num_blocks):
            self.registered = (caches, tensors, num_blocks)

    class PageWorker(NativeWorker):
        def __init__(self, config):
            selected.append(("page", config))

    monkeypatch.setattr(
        native_state_worker, "NativeStateLMCacheMPConnector", NativeWorker
    )
    monkeypatch.setattr(mp_worker, "LMCacheMPConnector", PageWorker)
    config = _config()
    worker = LMCacheMPConnector(config)
    tensors = SimpleNamespace(
        paged_state_checkpoint_spec=object(),
        execute_paged_state_copies=lambda stores, restores, descriptor_slot=0: None,
    )
    worker.register_kv_caches({}, tensors, 7)
    assert selected == [("native", config)]
    assert worker._impl.registered == ({}, tensors, 7)


@pytest.mark.parametrize("held", [True, False])
def test_worker_shell_asks_its_implementation_for_saves_behind_the_forward(held):
    shell = LMCacheMPConnector(_config())
    assert not shell.saves_behind_forward()  # nothing registered yet
    shell._impl = SimpleNamespace(
        after_forward=lambda: None, saves_behind_forward=lambda: held
    )
    assert shell.saves_behind_forward() is held


@pytest.mark.parametrize("some", [True, False])
def test_worker_shell_asks_its_implementation_for_copies_beside_the_forward(some):
    shell = LMCacheMPConnector(_config())
    assert shell.copies_beside_forward()  # nothing registered: nobody keeps the promise
    asked = []
    shell._impl = SimpleNamespace(
        copies_beside_forward=lambda before_next: asked.append(before_next) or some
    )
    assert shell.copies_beside_forward(print) is some
    assert asked == [print]


@pytest.mark.parametrize(
    "impl",
    [
        mp_worker.LMCacheMPConnector,
        native_state_worker.NativeStateLMCacheMPConnector,
    ],
)
def test_worker_shell_hides_no_method_of_its_implementation(impl):
    """`__getattr__` never sees a name the base class defines: the shell passes on each
    of those that an implementation answers in its own way."""
    own = {
        name
        for name, value in vars(KVConnectorBase).items()
        if inspect.isfunction(value)
        and not name.startswith("_")
        and inspect.getattr_static(impl, name) is not value
    }
    assert "saves_behind_forward" in own
    assert own <= set(vars(LMCacheMPConnector))


def test_scheduler_selects_native_state_from_block_manager(monkeypatch):
    selected = []

    class NativeScheduler:
        def __init__(self, config):
            selected.append(("native", config))

        def bind_block_manager(self, manager):
            self.manager = manager

    class PageScheduler:
        def __init__(self, config):
            selected.append(("page", config))

    monkeypatch.setattr(
        native_state_scheduler,
        "NativeStateLMCacheMPConnectorScheduler",
        NativeScheduler,
    )
    monkeypatch.setattr(mp_scheduler, "LMCacheMPConnectorScheduler", PageScheduler)
    config = _config()
    scheduler = LMCacheMPConnectorScheduler(config)
    manager = SimpleNamespace(paged_state_checkpoints=object())
    scheduler.bind_block_manager(manager)
    assert selected == [("native", config)]
    assert scheduler._impl.manager is manager


def test_scheduler_shell_forwards_block_lifecycle_hooks():
    calls = []
    scheduler = LMCacheMPConnectorScheduler(_config())
    scheduler._impl = SimpleNamespace(
        should_defer_free=lambda seq: seq == "held",
        send_finished=lambda req_id: calls.append(("sent", req_id)),
        source_blocks_released=lambda seq: calls.append(("released", seq)),
    )

    assert scheduler.should_defer_free("held") is True
    assert scheduler.should_defer_free("free") is False
    scheduler.send_finished("request-1")
    scheduler.source_blocks_released("request-2")
    assert calls == [("sent", "request-1"), ("released", "request-2")]


def test_page_only_refuses_per_request_state(monkeypatch):
    class PageWorker:
        def __init__(self, config):
            self.config = config

        def register_kv_caches(self, caches, tensors, num_blocks):
            raise AssertionError("PAGE-only must not register recurrent state")

    monkeypatch.setattr(mp_worker, "LMCacheMPConnector", PageWorker)
    worker = LMCacheMPConnector(_config())
    caches = {"layer_0": SimpleNamespace(per_request_state=True)}

    try:
        worker.register_kv_caches(caches, SimpleNamespace(), 7)
    except ValueError as exc:
        assert "per-request recurrent state" in str(exc)
    else:
        raise AssertionError("expected PAGE-only recurrent state to be refused")


def test_plain_page_layout_uses_generic_implementations(monkeypatch):
    selected = []

    class PageWorker:
        def __init__(self, config):
            selected.append("worker")

        def register_kv_caches(self, *_):
            pass

    class PageScheduler:
        def __init__(self, config):
            selected.append("scheduler")

    monkeypatch.setattr(mp_worker, "LMCacheMPConnector", PageWorker)
    monkeypatch.setattr(mp_scheduler, "LMCacheMPConnectorScheduler", PageScheduler)
    LMCacheMPConnector(_config()).register_kv_caches({}, SimpleNamespace(), 7)
    LMCacheMPConnectorScheduler(_config()).bind_block_manager(
        SimpleNamespace(paged_state_checkpoints=None)
    )
    assert selected == ["worker", "scheduler"]


def test_worker_rejects_paged_state_without_native_contract(monkeypatch):
    """A backend whose state is PAGE-copied but that publishes no native contract.

    `BlockManager` builds `paged_state_checkpoints` from the same
    `state_transfer().copies`, so the scheduler shell selects the native-state
    implementation. A PAGE-only worker would then store under a namespace the
    native scheduler never looks up: offload silently never hits.
    """
    import pytest

    selected = []

    class PageWorker:
        def __init__(self, config):
            selected.append("page")

        def register_kv_caches(self, *_):
            pass

    monkeypatch.setattr(mp_worker, "LMCacheMPConnector", PageWorker)
    builder = SimpleNamespace(
        state_transfer=lambda: SimpleNamespace(copies=True),
    )
    tensors = SimpleNamespace(state_backend=builder)

    with pytest.raises(NotImplementedError, match="paged_state_checkpoint_spec"):
        LMCacheMPConnector(_config()).register_kv_caches({}, tensors, 7)
    assert selected == []


def test_worker_keeps_page_only_path_for_forked_state(monkeypatch):
    selected = []

    class PageWorker:
        def __init__(self, config):
            selected.append("page")

        def register_kv_caches(self, *_):
            pass

    monkeypatch.setattr(mp_worker, "LMCacheMPConnector", PageWorker)
    builder = SimpleNamespace(
        state_transfer=lambda: SimpleNamespace(copies=False),
    )
    LMCacheMPConnector(_config()).register_kv_caches(
        {}, SimpleNamespace(state_backend=builder), 7
    )
    assert selected == ["page"]


def test_scheduler_rejects_disabled_paged_state_checkpoints(monkeypatch):
    """A coordinator exists whenever the backend copies PAGE-backed state, but
    it can hold a READY image only with prefix caching on. Neither transport
    is correct without it, so binding fails instead of silently offloading
    nothing (native) or restoring KV under stale state (PAGE-only)."""
    import pytest

    selected = []

    class NativeScheduler:
        def __init__(self, config):
            selected.append("native")

    monkeypatch.setattr(
        native_state_scheduler,
        "NativeStateLMCacheMPConnectorScheduler",
        NativeScheduler,
    )
    monkeypatch.setattr(
        mp_scheduler,
        "LMCacheMPConnectorScheduler",
        lambda config: selected.append("page"),
    )
    disabled = SimpleNamespace(paged_state_checkpoints=SimpleNamespace(enabled=False))
    with pytest.raises(ValueError, match="enable-prefix-caching"):
        LMCacheMPConnectorScheduler(_config()).bind_block_manager(disabled)
    assert selected == []

    enabled = SimpleNamespace(paged_state_checkpoints=SimpleNamespace(enabled=True))
    LMCacheMPConnectorScheduler(_config()).bind_block_manager(enabled)
    assert selected == ["native"]


def test_worker_takes_page_only_path_for_replayed_state(monkeypatch):
    """A `replay` state transfer rebuilds the state at every hit, so a PAGE-only
    load is resumable even with per-request state registered."""
    selected = []

    class PageWorker:
        def __init__(self, config):
            selected.append("page")

        def register_kv_caches(self, *_):
            pass

    monkeypatch.setattr(mp_worker, "LMCacheMPConnector", PageWorker)
    builder = SimpleNamespace(
        state_transfer=lambda: SimpleNamespace(copies=False, replays=True),
    )
    state = SimpleNamespace(per_request_state=True)
    LMCacheMPConnector(_config()).register_kv_caches(
        {"state": state}, KVTransferTensors(state_backend=builder), 7
    )
    assert selected == ["page"]
