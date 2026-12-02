# SPDX-License-Identifier: MIT
"""CPU tests for per-rail registration ownership and concurrent first use."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, current_thread
from unittest.mock import Mock, call

import pytest

from atom.kv_transfer.disaggregation.mooncake.rail_engine_pool import RailEnginePool


class FakeEngine:
    def __init__(self):
        self.device = None
        self.ip = None
        self.regions = []
        self.released = []
        self.fail_ptr = None
        self.init_result = 0

    def initialize(self, ip, metadata, protocol, device):
        assert metadata == "P2PHANDSHAKE"
        assert protocol == "rdma"
        self.device = device
        self.ip = ip
        return self.init_result

    def register_memory(self, ptr, size):
        if ptr == self.fail_ptr:
            return -202
        self.regions.append((ptr, size))
        return 0

    def unregister_memory(self, ptr):
        self.released.append(ptr)
        return 0

    def get_rpc_port(self):
        return 17000


@pytest.fixture
def pool_fixture():
    primary = FakeEngine()
    created = []

    def factory():
        engine = FakeEngine()
        created.append(engine)
        return engine

    pool = RailEnginePool(
        factory,
        primary,
        "ionic_2",
        ["ionic_2", "ionic_4", "ionic_6"],
        lambda device: "127.0.0.1",
    )
    pool.set_regions([1024, 2048, 3072], [64, 128, 256])
    return pool, primary, created


def test_concurrent_first_use_registers_one_engine_per_rail(pool_fixture):
    pool, primary, created = pool_fixture
    barrier = Barrier(16)

    def get_engine(index):
        barrier.wait(timeout=10)
        device = "ionic_4" if index % 2 else "ionic_6"
        return device, pool.get(device)

    with ThreadPoolExecutor(max_workers=16) as executor:
        results = list(executor.map(get_engine, range(16)))

    assert len(created) == 2
    for device in ("ionic_4", "ionic_6"):
        selected = [engine for rail, engine in results if rail == device]
        assert all(engine is selected[0] for engine in selected)
        assert selected[0] is not primary
        assert selected[0].device == device
        assert selected[0].regions == [(1024, 64), (2048, 128), (3072, 256)]
    assert pool.get("ionic_2") is primary
    assert not primary.regions  # The connector already registered this engine.


@pytest.mark.parametrize(
    "device", [None, "", "ionic_0", "ionic_2,ionic_6", ["ionic_6"]]
)
def test_invalid_peer_rail_never_falls_back(pool_fixture, device):
    pool, primary, created = pool_fixture
    with pytest.raises(ValueError, match="configured matching rail"):
        pool.get(device)
    assert not created
    assert pool.get("ionic_2") is primary


def test_registration_failure_rolls_back_in_reverse_and_is_not_retried():
    primary, failed = FakeEngine(), FakeEngine()
    failed.fail_ptr = 3072
    factory = Mock(return_value=failed)
    pool = RailEnginePool(
        factory, primary, "ionic_2", ["ionic_2", "ionic_6"], lambda device: "127.0.0.1"
    )
    pool.set_regions([1024, 2048, 3072], [64, 128, 256])

    with pytest.raises(RuntimeError, match="register_memory"):
        pool.get("ionic_6")
    assert failed.released == [2048, 1024]

    failed.fail_ptr = None
    with pytest.raises(RuntimeError, match="previously failed"):
        pool.get("ionic_6")
    factory.assert_called_once()
    assert pool.get("ionic_2") is primary


def test_initialize_failure_is_remembered_without_registering():
    primary, failed = FakeEngine(), FakeEngine()
    failed.init_result = -1
    factory = Mock(return_value=failed)
    pool = RailEnginePool(
        factory, primary, "ionic_2", ["ionic_2", "ionic_6"], lambda device: "127.0.0.1"
    )
    pool.set_regions([1024], [64])
    with pytest.raises(RuntimeError, match="initialize"):
        pool.get("ionic_6")
    assert not failed.regions
    with pytest.raises(RuntimeError, match="previously failed"):
        pool.get("ionic_6")
    factory.assert_called_once()


def test_rollback_continues_after_unregister_error():
    failed = FakeEngine()
    failed.fail_ptr = 3072
    failed.unregister_memory = Mock(side_effect=[RuntimeError("driver error"), 0])
    pool = RailEnginePool(
        lambda: failed,
        FakeEngine(),
        "ionic_2",
        ["ionic_2", "ionic_6"],
        lambda device: "127.0.0.1",
    )
    pool.set_regions([1024, 2048, 3072], [64, 128, 256])
    with pytest.raises(RuntimeError, match="register_memory"):
        pool.get("ionic_6")
    assert [call.args[0] for call in failed.unregister_memory.call_args_list] == [
        2048,
        1024,
    ]
    with pytest.raises(RuntimeError, match="previously failed"):
        pool.get("ionic_6")


def test_regions_must_be_ready_and_cannot_be_replaced():
    pool = RailEnginePool(
        FakeEngine, FakeEngine(), "ionic_2", ["ionic_2"], lambda device: "127.0.0.1"
    )
    with pytest.raises(RuntimeError, match="not ready"):
        pool.get("ionic_2")
    for ptrs, sizes in [([], []), ([1024], [])]:
        with pytest.raises(ValueError):
            pool.set_regions(ptrs, sizes)
    pool.set_regions([1024], [64])
    with pytest.raises(RuntimeError, match="Replacing live"):
        pool.set_regions([2048], [128])


def test_primary_must_be_a_configured_rail():
    with pytest.raises(ValueError, match="primary HCA"):
        RailEnginePool(
            FakeEngine, FakeEngine(), "ionic_2", ["ionic_6"], lambda device: "127.0.0.1"
        )


def test_each_rail_resolves_its_own_address_once():
    primary = FakeEngine()
    created = []

    def factory():
        engine = FakeEngine()
        created.append(engine)
        return engine

    addresses = {"ionic_4": "192.0.2.4", "ionic_6": "192.0.2.6"}
    resolver = Mock(side_effect=addresses.__getitem__)
    pool = RailEnginePool(
        factory,
        primary,
        "ionic_2",
        ["ionic_2", "ionic_4", "ionic_6"],
        local_ip_for_device=resolver,
    )
    pool.set_regions([1024], [64])

    assert pool.get("ionic_2") is primary
    resolver.assert_not_called()
    for device, ip in addresses.items():
        engine = pool.get(device)
        assert engine.device == device
        assert engine.ip == ip
        assert pool.get(device) is engine
    assert resolver.call_args_list == [call("ionic_4"), call("ionic_6")]
    assert len(created) == 2


def test_address_resolution_failure_is_cached_before_engine_creation():
    primary = FakeEngine()
    factory = Mock()
    resolver = Mock(side_effect=OSError("RDMA address unavailable"))
    pool = RailEnginePool(
        factory,
        primary,
        "ionic_2",
        ["ionic_2", "ionic_6"],
        local_ip_for_device=resolver,
    )
    pool.set_regions([1024], [64])

    with pytest.raises(OSError, match="RDMA address unavailable"):
        pool.get("ionic_6")
    with pytest.raises(RuntimeError, match="previously failed"):
        pool.get("ionic_6")
    factory.assert_not_called()
    resolver.assert_called_once_with("ionic_6")
    assert pool.get("ionic_2") is primary


@pytest.mark.parametrize("address", [None, ""])
def test_empty_rail_address_does_not_initialize_an_engine(address):
    factory = Mock()
    pool = RailEnginePool(
        factory,
        FakeEngine(),
        "ionic_2",
        ["ionic_2", "ionic_6"],
        local_ip_for_device=lambda device: address,
    )
    pool.set_regions([1024], [64])
    with pytest.raises(ValueError, match="No local address"):
        pool.get("ionic_6")
    factory.assert_not_called()


class BlockingEngine(FakeEngine):
    """An engine whose initialize() waits until the test releases it."""

    def __init__(self, entered, release):
        super().__init__()
        self._entered = entered
        self._release = release

    def initialize(self, ip, metadata, protocol, device):
        self._entered.set()
        assert self._release.wait(timeout=10), "test never released initialize()"
        return super().initialize(ip, metadata, protocol, device)


def test_ready_rails_are_not_blocked_by_another_rails_initialization():
    primary = FakeEngine()
    entered, release = Event(), Event()
    engines = {"ionic_4": FakeEngine(), "ionic_6": BlockingEngine(entered, release)}
    order = iter(["ionic_4", "ionic_6"])
    pool = RailEnginePool(
        lambda: engines[next(order)],
        primary,
        "ionic_2",
        ["ionic_2", "ionic_4", "ionic_6"],
        lambda device: "127.0.0.1",
    )
    pool.set_regions([1024], [64])
    ready = pool.get("ionic_4")

    with ThreadPoolExecutor(max_workers=3) as executor:
        slow = executor.submit(pool.get, "ionic_6")
        assert entered.wait(timeout=10)
        # While ionic_6 registers memory, the primary and an already
        # initialized rail must still be served immediately.
        assert executor.submit(pool.get, "ionic_2").result(timeout=2) is primary
        assert executor.submit(pool.get, "ionic_4").result(timeout=2) is ready
        assert not slow.done()
        release.set()
        assert slow.result(timeout=10) is engines["ionic_6"]
    assert pool.get("ionic_6") is engines["ionic_6"]


def test_cold_rails_initialize_concurrently():
    both_inside = Barrier(2)

    class RendezvousEngine(FakeEngine):
        def initialize(self, ip, metadata, protocol, device):
            # Fails with BrokenBarrierError if initializations are serialized.
            both_inside.wait(timeout=10)
            return super().initialize(ip, metadata, protocol, device)

    pool = RailEnginePool(
        RendezvousEngine,
        FakeEngine(),
        "ionic_2",
        ["ionic_2", "ionic_4", "ionic_6"],
        lambda device: "127.0.0.1",
    )
    pool.set_regions([1024], [64])
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {d: executor.submit(pool.get, d) for d in ("ionic_4", "ionic_6")}
        engines = {d: f.result(timeout=20) for d, f in futures.items()}
    assert engines["ionic_4"].device == "ionic_4"
    assert engines["ionic_6"].device == "ionic_6"
    assert engines["ionic_4"] is not engines["ionic_6"]


def _pool(factory, devices, primary=None):
    return RailEnginePool(
        factory,
        primary if primary is not None else FakeEngine(),
        "ionic_2",
        ["ionic_2", *devices],
        lambda device: "127.0.0.1",
    )


def test_initialize_rails_registers_every_rail_in_parallel():
    rails = ["ionic_4", "ionic_6", "ionic_8"]
    all_inside = Barrier(len(rails))
    created = []

    class RendezvousEngine(FakeEngine):
        def initialize(self, ip, metadata, protocol, device):
            # Fails with BrokenBarrierError unless all rails initialize at once.
            all_inside.wait(timeout=10)
            created.append(self)
            return super().initialize(ip, metadata, protocol, device)

    primary = FakeEngine()
    pool = _pool(RendezvousEngine, rails, primary)
    pool.set_regions([1024, 2048], [64, 128])
    assert pool.initialize_rails() == []

    assert sorted(engine.device for engine in created) == rails
    for engine in created:
        assert engine.regions == [(1024, 64), (2048, 128)]
        assert pool.get(engine.device) is engine
    assert pool.get("ionic_2") is primary
    assert primary.device is None and not primary.regions
    assert len(created) == len(rails)  # get() created nothing more


def test_initialize_rails_keeps_a_failed_rail_failed_and_serves_the_rest():
    class FailingOnSix(FakeEngine):
        def initialize(self, ip, metadata, protocol, device):
            if device == "ionic_6":
                return -1
            return super().initialize(ip, metadata, protocol, device)

    created = []

    def failing_factory():
        engine = FailingOnSix()
        created.append(engine)
        return engine

    primary = FakeEngine()
    pool = _pool(failing_factory, ["ionic_4", "ionic_6", "ionic_8"], primary)
    pool.set_regions([1024], [64])
    assert pool.initialize_rails() == ["ionic_6"]

    with pytest.raises(RuntimeError, match="previously failed"):
        pool.get("ionic_6")
    for device in ("ionic_4", "ionic_8"):
        assert pool.get(device).device == device
    assert pool.get("ionic_2") is primary
    assert len(created) == 3  # the failed rail is not retried


def test_initialize_rails_runs_thread_initializer_first_in_each_rail_thread():
    events = []

    class RecordingEngine(FakeEngine):
        def initialize(self, ip, metadata, protocol, device):
            events.append(("engine", current_thread().name))
            return super().initialize(ip, metadata, protocol, device)

    def thread_initializer():
        events.append(("init", current_thread().name))

    pool = RailEnginePool(
        RecordingEngine,
        FakeEngine(),
        "ionic_2",
        ["ionic_2", "ionic_4", "ionic_6"],
        lambda device: "127.0.0.1",
        thread_initializer=thread_initializer,
    )
    pool.set_regions([1024], [64])
    assert pool.initialize_rails() == []

    for device in ("ionic_4", "ionic_6"):
        name = f"rail-init-{device}"
        in_thread = [kind for kind, thread in events if thread == name]
        assert in_thread == ["init", "engine"]


def test_failed_thread_initializer_fails_only_that_rail_and_is_cached():
    created = []

    def factory():
        engine = FakeEngine()
        created.append(engine)
        return engine

    def thread_initializer():
        if current_thread().name == "rail-init-ionic_6":
            raise RuntimeError("set_device failed")

    pool = RailEnginePool(
        factory,
        FakeEngine(),
        "ionic_2",
        ["ionic_2", "ionic_4", "ionic_6"],
        lambda device: "127.0.0.1",
        thread_initializer=thread_initializer,
    )
    pool.set_regions([1024], [64])
    assert pool.initialize_rails() == ["ionic_6"]
    with pytest.raises(RuntimeError, match="previously failed: set_device failed"):
        pool.get("ionic_6")
    assert pool.get("ionic_4").device == "ionic_4"
    assert len(created) == 1  # the failed rail is never created


def test_initialize_rails_requires_regions():
    pool = _pool(FakeEngine, ["ionic_6"])
    with pytest.raises(RuntimeError, match="not ready"):
        pool.initialize_rails()


def test_saturated_executor_never_waits_on_registration_after_startup():
    # The 4-worker probe: requests for one cold rail fill every worker.
    workers = 4

    def lazy_pool():
        entered, release = Event(), Event()
        engines = iter([BlockingEngine(entered, release), FakeEngine()])
        pool = _pool(lambda: next(engines), ["ionic_4", "ionic_6"])
        pool.set_regions([1024], [64])
        return pool, entered, release

    # Without startup initialization, a ready rail waits behind the cold one.
    pool, entered, release = lazy_pool()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        cold = [executor.submit(pool.get, "ionic_6") for _ in range(workers)]
        assert entered.wait(timeout=10)
        primary = executor.submit(pool.get, "ionic_2")
        assert not primary.done()
        release.set()
        assert primary.result(timeout=10) is not None
        assert len({f.result(timeout=10) for f in cold}) == 1

    # After initialize_rails(), the same burst runs no registration at all.
    primary_engine = FakeEngine()
    pool = _pool(FakeEngine, ["ionic_4", "ionic_6"], primary_engine)
    pool.set_regions([1024], [64])
    assert pool.initialize_rails() == []
    ready = {device: pool.get(device) for device in ("ionic_4", "ionic_6")}

    def no_registration(device):
        raise AssertionError(f"registration on the request path for {device}")

    pool._initialize = no_registration
    with ThreadPoolExecutor(max_workers=workers) as executor:
        burst = [executor.submit(pool.get, "ionic_6") for _ in range(4 * workers)]
        other = executor.submit(pool.get, "ionic_4")
        prim = executor.submit(pool.get, "ionic_2")
        assert other.result(timeout=2) is ready["ionic_4"]
        assert prim.result(timeout=2) is primary_engine
        assert all(f.result(timeout=2) is ready["ionic_6"] for f in burst)
