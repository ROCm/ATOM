# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The weight cache for a launch whose DP ranks are on several nodes: each
node's daemon builds the shards of the ranks that node runs, every node uses
one or none does, and a `load` asked on its coordinator reaches the other
nodes' daemons through an engine of each (the whole load, with two daemons:
test_weight_cache.py)."""

import queue
import socket
import sys
import threading
from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter
from conftest import MockConfig
from test_pause_generation import _engine, _run

from atom.model_engine import engine_utility
from atom.model_engine.engine_utility import (
    WEIGHTS_IN_USE_CMD,
    WEIGHTS_NODE_CMD,
    WEIGHTS_STOPPED_CMD,
)
from atom.model_engine.scheduler import Scheduler
from atom.model_loader.weight_cache import client, key, relay, session, transport


def _daemon_module():
    with atom_without_aiter() as load:
        return load("atom.model_loader.weight_cache.daemon")


def _config(size, local, rank, rank_local, session=None):
    pc = SimpleNamespace(
        data_parallel_size=size,
        data_parallel_size_local=local,
        data_parallel_rank=rank,
        data_parallel_rank_local=rank_local,
    )
    return SimpleNamespace(
        parallel_config=pc, weight_cache_session=session, kv_transfer_config=None
    )


@pytest.mark.parametrize(
    "local, rank, across",
    [(2, 0, False), (1, 0, True), (1, 1, True)],
    ids=["one node", "the coordinator of two nodes", "the other node"],
)
def test_a_launch_notes_whether_its_ranks_are_on_several_nodes(
    monkeypatch, local, rank, across
):
    # (Which node's main process serves its daemon's notices is its
    # engine's to say: test_pause_generation.py.)
    for name, value in {
        "_session": None,
        "_across": not across,
        "_kv_connector": False,
        "unsupported": lambda config: [],
        "record_launch": lambda model, kwargs: "1_1.0",
        "_ranks": lambda config: [],
        "_find_or_start": lambda ranks, launch: {"launch": launch},
    }.items():
        monkeypatch.setattr(session, name, value)
    assert session.open_session(_config(2, local, rank, 0), "m", {}) is True
    assert session._across is across


# ── the daemon's ranks ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "launch, built, groups, told",
    [
        # 16 DP ranks of one GPU, 8 a node: rank 3 of the second node.
        (
            (16, 8, 11, 3),
            (8, 3),
            {"world": (3, 8), "dp": (3, 8), "ep": (3, 8)},
            {"world": (11, 16), "dp": (11, 16), "ep": (11, 16)},
        ),
        # 8 DP ranks of two GPUs, 4 a node: TP rank 1 of the second node's
        # third engine.
        (
            (8, 4, 6, 2),
            (4, 2),
            {"world": (5, 8), "dp": (2, 4), "ep": (5, 8)},
            {"world": (13, 16), "dp": (6, 8), "ep": (13, 16)},
        ),
    ],
)
def test_a_daemon_across_nodes_builds_in_its_nodes_groups(
    monkeypatch, launch, built, groups, told
):
    daemon = _daemon_module()
    config = _config(*launch)
    made = {
        name: SimpleNamespace(
            rank_in_group=rank, world_size=size, cpu_group="cpu", device_group="dev"
        )
        for name, (rank, size) in groups.items()
    }
    nodes, current = [], []

    def init(node, rank, device_communicators):
        pc = node.parallel_config
        nodes.append((pc.data_parallel_size, pc.data_parallel_rank))
        assert not device_communicators
        return "cuda:3"

    monkeypatch.setattr(daemon, "init_model_env", init)
    monkeypatch.setattr(daemon, "set_current_atom_config", current.append)
    for name in ("world", "dp", "ep"):
        monkeypatch.setattr(daemon, f"get_{name}_group", lambda g=made[name]: g)

    assert daemon._init_env(config, 0) == "cuda:3"

    # The groups are of this node's ranks alone; the model is built by the
    # launch's Config, and reads its rank's place in the launch's groups.
    assert nodes == [built] and current == [config]
    pc = config.parallel_config
    assert (pc.data_parallel_size, pc.data_parallel_rank) == launch[::2]
    assert {n: (g.rank_in_group, g.world_size) for n, g in made.items()} == told
    # The process groups of one whose other ranks are not here fail, loudly.
    for group in made.values():
        for process_group in (group.cpu_group, group.device_group):
            with pytest.raises(RuntimeError, match="a parallel group that spans"):
                process_group.size()


def test_a_daemon_of_one_node_builds_in_the_launchs_groups(monkeypatch):
    daemon = _daemon_module()
    config = _config(8, 8, 5, 5)
    asked = []
    monkeypatch.setattr(
        daemon, "init_model_env", lambda *a, **kw: asked.append((a, kw)) or "cuda:5"
    )
    for name in ("world", "dp", "ep"):
        told = lambda name=name: pytest.fail(f"asked for the {name} group")
        monkeypatch.setattr(daemon, f"get_{name}_group", told)

    assert daemon._init_env(config, 1) == "cuda:5"
    assert asked == [((config, 1), {"device_communicators": False})]


def test_a_ranks_place_in_the_parallel_groups(monkeypatch):
    names = ("world", "tp", "pcp", "dcp", "pp", "dp", "ep")
    state = SimpleNamespace(
        **{
            f"get_{name}_group": lambda i=i: SimpleNamespace(
                rank_in_group=i, world_size=i + 2
            )
            for i, name in enumerate(names)
        }
    )
    monkeypatch.setitem(sys.modules, "aiter", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "aiter.dist", SimpleNamespace(parallel_state=state)
    )
    places = key.group_places()
    assert places == {name: f"{i} of {i + 2}" for i, name in enumerate(names)}


# ── the servers' ranks ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "seen, agreed",
    [((0, 1), True), ((1, 0), True), ((1, 1), False)],
    ids=["every node", "no node", "some nodes"],
)
def test_every_node_of_a_launch_uses_a_daemon_or_none_does(monkeypatch, seen, agreed):
    asked = []
    monkeypatch.setattr(
        client, "group_max_each", lambda values, group: asked.append(values) or seen
    )
    for uses in (False, True):
        if agreed:
            client._same_on_every_node(uses, "world", "TP0")
        else:
            with pytest.raises(RuntimeError, match="only some nodes of this launch"):
                client._same_on_every_node(uses, "world", "TP0")
    assert asked == [(True, False), (False, True)]  # (without one, using one)


@pytest.mark.parametrize("seen", [(1, 0), (1, 1)], ids=["no node", "some nodes"])
def test_a_rank_without_a_daemon_decides_with_the_other_nodes_ranks(monkeypatch, seen):
    asked = []
    for name, value in {
        "_launch_group": lambda: "world",
        "worker_process_name": lambda config, rank: "TP0",
        "group_max_each": lambda *said: asked.append(said) or seen,
        # It takes nothing of the weight cache but the launch's own group.
        "_runner": lambda *a: pytest.fail("looked for its daemon"),
    }.items():
        monkeypatch.setattr(client, name, value)
    across = _config(4, 2, 2, 0)
    if seen == (1, 0):
        assert client.load_from_cache(across, None, None, rank=0) is None
    else:  # the others have one: it does not load from disk beside them
        with pytest.raises(RuntimeError, match="only some nodes of this launch"):
            client.load_from_cache(across, None, None, rank=0)
    assert asked == [((True, False), "world")]  # (without one, using one)
    # A launch of one node asks no group.
    monkeypatch.setattr(client, "_launch_group", lambda: pytest.fail("asked"))
    assert client.load_from_cache(_config(2, 2, 1, 1), None, None, rank=0) is None


def test_a_rank_with_a_daemon_says_so_before_it_takes_its_weights(monkeypatch):
    asked = []

    class Agreed(Exception):
        """It goes on to its daemon."""

    def runner(*a):
        raise Agreed

    for name, value in {
        "_launch_group": lambda: "world",
        "worker_process_name": lambda config, rank: "TP0",
        "group_max_each": lambda *said: asked.append(said) or (0, 1),
        "_runner": runner,
    }.items():
        monkeypatch.setattr(client, name, value)
    across = _config(4, 2, 2, 0, session={"launch": "2_1.0"})
    with pytest.raises(Agreed):
        client.load_from_cache(across, None, None, rank=0)
    assert asked == [((False, True), "world")]  # (without one, using one)


def test_a_rank_with_a_daemon_takes_its_place_in_the_groups(monkeypatch):
    for name, value in {
        "_launch_group": lambda: "world",
        "worker_process_name": lambda config, rank: f"TP{rank}",
        "gpu_identity": lambda device: f"id of {device}",
        "gpu_path": lambda identity: f"/x/{identity}.sock",
        "group_places": lambda: {"dp": "3 of 8"},
    }.items():
        monkeypatch.setattr(client, name, value)
    me = client._runner(None, "cuda:3", 1)
    assert me == ("TP1", "/x/id of cuda:3.sock", "cuda:3", "world", {"dp": "3 of 8"})


# ── a node's part of a load ────────────────────────────────────────────────


class _NodeDaemon:
    """A daemon's socket that answers one `load` as ``answer(request, conn)``
    says, on a thread."""

    def __init__(self, tmp_path, answer):
        self.path, self.requests = str(tmp_path / "daemon.sock"), []
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.bind(self.path)
        self.sock.listen(1)
        self.thread = threading.Thread(target=self._serve, args=(answer,), daemon=True)
        self.thread.start()

    def _serve(self, answer):
        conn, _ = self.sock.accept()
        with conn:
            self.requests.append(transport._recv(conn))
            answer(self.requests, conn)


def _wait(cond):
    done = threading.Event()
    for _ in range(500):
        if cond():
            return
        done.wait(0.01)
    pytest.fail("not in 5 s")


@pytest.mark.parametrize("go", [True, False])
def test_a_nodes_daemon_gets_ready_and_writes_once_told(tmp_path, monkeypatch, go):
    def answer(requests, conn):
        transport._send(conn, {"ready": True})
        requests.append(transport._recv(conn))
        transport._send(conn, {"why": [] if requests[-1]["go"] else ["given up"]})

    timeouts = []

    class Socket(socket.socket):
        def settimeout(self, value):
            timeouts.append(value)
            super().settimeout(value)

    daemon = _NodeDaemon(tmp_path, answer)
    monkeypatch.setattr(relay.socket, "socket", Socket)
    load = relay.NodeLoad({"socket": daemon.path, "launch": "2_1.0"}, "/b")
    assert load.said is None or load.said == {"ready": True}
    _wait(lambda: load.said == {"ready": True})
    # For its launch, whose servers another node stops.
    asked = {"v": transport.PROTOCOL, "cmd": "load", "model": "/b"}
    asked["stops_itself"] = "2_1.0"
    assert daemon.requests == [asked]
    load.go(go)
    load.go(not go)  # said once: the first word stands
    _wait(lambda: "why" in load.said)
    assert daemon.requests[1] == {"go": go}
    assert load.said == {"why": [] if go else ["given up"]}
    # Connected within 30 s; then it waits as long as a load takes.
    assert timeouts == [30, None]


def test_a_nodes_daemon_that_refuses_or_goes_is_said(tmp_path):
    refuses = lambda requests, conn: transport._send(conn, {"why": ["no room"]})
    daemon = _NodeDaemon(tmp_path, refuses)
    load = relay.NodeLoad({"socket": daemon.path, "launch": "2_1.0"}, "/b")
    _wait(lambda: load.said is not None)
    assert load.said == {"why": ["no room"]}
    # One that cannot be asked: nothing was asked of it.
    gone = relay.NodeLoad({"socket": str(tmp_path / "none.sock"), "launch": "x"}, "/b")
    _wait(lambda: gone.said is not None)
    assert gone.said["unreachable"] and "does not answer" in gone.said["why"][0]
    assert gone.said["gone"]


@pytest.mark.parametrize("told", [False, True], ids=["before go", "as go is said"])
def test_a_nodes_daemon_that_gave_up_waiting_is_heard_not_taken_for_gone(
    tmp_path, monkeypatch, told
):
    # The other nodes took longer to get ready than it waits: it has
    # answered why and hung up. Heard at once, before any server is stopped
    # for it; or, as `go` is said, in place of the `go` it no longer takes.
    gave_up = {"why": ["its launch did not say that its servers are stopped"]}
    closed = threading.Event()

    def answer(requests, conn):
        transport._send(conn, {"ready": True})
        transport._send(conn, gave_up)
        conn.close()
        closed.set()

    recv = relay._recv

    def ready_once_it_hung_up(sock):
        said = recv(sock)
        assert "why" in said or closed.wait(5)
        return said

    monkeypatch.setattr(relay, "_recv", ready_once_it_hung_up)
    daemon = _NodeDaemon(tmp_path, answer)
    load = relay.NodeLoad({"socket": daemon.path, "launch": "2_1.0"}, "/b")
    if told:
        load.go(True)
    _wait(lambda: load.said is not None and "why" in load.said)
    assert load.said == gave_up


@pytest.mark.parametrize("ready", [False, True])
def test_a_nodes_daemon_that_goes_once_asked_may_have_begun(tmp_path, ready):
    def answer(requests, conn):
        if ready:
            transport._send(conn, {"ready": True})

    daemon = _NodeDaemon(tmp_path, answer)  # it closes without an answer
    load = relay.NodeLoad({"socket": daemon.path, "launch": "2_1.0"}, "/b")
    load.go(True)
    _wait(lambda: load.said is not None and "why" in load.said)
    # Gone, and not for the route to say it was never asked (503).
    assert load.said["gone"] and not load.said["unreachable"]
    assert "does not answer" in load.said["why"][0]


def test_one_engine_of_each_other_node_asks_its_nodes_daemon(monkeypatch):
    made = []

    class Load:
        said = None

        def __init__(self, session, model):
            made.append((session, model))
            self.told = []

        def go(self, ok):
            self.told.append(ok)

    monkeypatch.setattr(relay, "NodeLoad", Load)
    monkeypatch.setattr(relay, "_load", None)
    there = {"socket": "/n1.sock", "launch": "2_1.0"}
    # The launch's coordinator, an engine that is not its node's first, or a
    # launch without a daemon.
    for config in (
        _config(4, 2, 0, 0, there),
        _config(4, 2, 3, 1, there),
        _config(4, 2, 2, 0),
    ):
        assert relay.node_load(config, "load", "/b", False) is None
    assert not made
    mine = _config(4, 2, 2, 0, there)
    assert relay.node_load(mine, "said", None, False) is None  # none asked yet
    assert relay.node_load(mine, "load", "/b", False) == {}
    first = relay._load
    assert made == [(there, "/b")]
    first.said = {"ready": True}
    assert relay.node_load(mine, "said", None, False) == {"ready": True}
    relay.node_load(mine, "go", None, True)
    assert first.told == [True]
    # Another load: the one before it, if it still waits, is given up.
    assert relay.node_load(mine, "load", "/c", False) == {}
    assert first.told == [True, False] and relay._load is not first


def test_an_engine_asks_its_nodes_daemon_itself(monkeypatch):
    # In the engine's own process, while it serves: no rank is asked.
    engine = _engine(Scheduler(MockConfig(num_kvcache_blocks=64)))
    asked = []
    said = lambda *a: asked.append(a) or {"ready": True}
    monkeypatch.setattr(engine_utility, "node_load", said)
    runners = SimpleNamespace(utility_rpc=lambda *a: pytest.fail("asked its ranks"))

    reply = _run(engine, WEIGHTS_NODE_CMD, {"do": "load", "model": "/b"}, runners)

    assert reply == {"cmd": WEIGHTS_NODE_CMD, "result": {"ready": True}}
    _run(engine, WEIGHTS_NODE_CMD, {"do": "go", "ok": True}, runners)
    config = engine.scheduler.config
    assert asked == [(config, "load", "/b", False), (config, "go", None, True)]


# ── the daemon, for a launch that stops its servers itself ─────────────────


def _server(**users):
    server = object.__new__(transport._Server)
    server._lock, server.launches, server.users = threading.Lock(), {}, users
    server._stops_itself = None
    return server


def test_a_daemon_across_nodes_has_one_launch_at_a_time():
    # A second one's main process on another node would hear no notice, and
    # every load would be refused for it.
    server = _server(**{"1_1.0": 2, "9_1.0": 0})
    server.moves, server.across = False, True
    assert "a launch across nodes has the daemon's weights" in server._taken("2_1.0")
    assert server._taken("1_1.0") is None  # the one that has them
    # Restarted at once on a node whose main process never attached (it
    # started this daemon, and serves no notices): the new launch asks again
    # while the old one's ranks go, unless a main process of it is here.
    server._mains = set()
    assert server._leaving("2_1.0")
    server.launches["conn"] = {"launch": "1_1.0"}
    assert not server._leaving("2_1.0")
    server.across, server.launches = False, {}
    assert server._taken("2_1.0") is None and not server._leaving("2_1.0")


def test_a_launch_that_stops_its_servers_itself_need_not_hear_the_daemon():
    # Another node's part of a launch: its main process attached and its
    # ranks have the weights, but no notice of this daemon reaches its engines.
    server = _server(**{"2_1.0": 3})
    assert "1 launch(es) that have them cannot be told" in server.cannot_stop()[0]
    server._stops_itself = ("2_1.0", None)
    assert server.cannot_stop() == []
    # Another launch on this daemon is still its own to tell.
    server.users["3_1.0"] = 1
    assert "1 launch(es) that have them cannot be told" in server.cannot_stop()[0]


def test_the_daemon_tells_such_a_launch_nothing(monkeypatch):
    # The coordinator's part: its main process serves this daemon's notices,
    # and stops and resumes its engines itself for this load.
    server = _server()
    server.stopped, server.keys = False, {}
    for name in ("1_1.0", "3_1.0"):
        server.launches[name] = {
            "launch": name,
            "peer": name,
            "replies": queue.Queue(),
            "serves": True,
            "rewrite": None,
            "kv_connector": False,
            "unfollowed": False,
        }
    told = []

    def send(conn, event):  # a launch's connection is its name here
        told.append((conn, event["event"]))
        server.launches[conn]["replies"].put({"why": None})

    monkeypatch.setattr(transport, "_send", send)
    server._stops_itself = ("1_1.0", None)

    assert server.stop(load="/b") == [] and server.stopped
    assert server.resume(changed=True, model="/b") == [] and not server.stopped
    assert told == [("3_1.0", "stop"), ("3_1.0", "use")]


@pytest.mark.parametrize("said", [{"go": True}, {"go": False}, None, "nothing"])
def test_a_load_for_such_a_launch_waits_until_it_says_its_servers_are_stopped(
    monkeypatch, said
):
    server = _server()
    assert server.stopped_by_launch() == []  # any other load: nothing to wait for
    ours, theirs = socket.socketpair()
    server._stops_itself = ("2_1.0", ours)
    monkeypatch.setattr(transport, "_NOTICE_TIMEOUT_S", 0.2)
    heard = []

    def launch():
        heard.append(transport._recv(theirs))
        if said is None:
            theirs.close()  # it has gone
        elif said != "nothing":  # else it is not heard of in time
            transport._send(theirs, said)

    threading.Thread(target=launch, daemon=True).start()
    why = server.stopped_by_launch()
    assert heard == [{"ready": True}]
    if said == {"go": True}:
        assert why == []
    else:
        assert why == ["its launch did not say that its servers are stopped"]
    ours.close(), theirs.close()


def test_a_load_names_the_launch_that_stops_its_servers_while_it_runs():
    server = _server()
    server._changing, server.stopped = threading.Lock(), False
    seen = []
    server.load = lambda model, only, said: seen.append(server._stops_itself) or []
    ours, theirs = socket.socketpair()

    asked = {"cmd": "load", "model": "/b", "stops_itself": "2_1.0"}
    server._change(ours, asked)

    assert seen == [("2_1.0", ours)] and server._stops_itself is None
    assert transport._recv(theirs)["why"] == [] and not server._changing.locked()
    # A load its daemon stops the servers for: none.
    server._change(ours, {"cmd": "load", "model": "/b"})
    assert seen[1] is None
    ours.close(), theirs.close()


# ── the launch's main process, on its coordinator ──────────────────────────


class _Node:
    """A node's daemon as `relay.NodeLoad` shows it: ready to write, or with
    ``ready`` a list why not ([]: it holds that checkpoint); told to go, it
    answers ``wrote`` (why it did not: [] done)."""

    def __init__(self, ready=True, wrote=()):
        self.said = {"ready": True} if ready is True else {"why": list(ready)}
        self.wrote, self.told = list(wrote), []

    def go(self, ok):
        if not self.told and "ready" in self.said:
            self.said = {"why": self.wrote if ok else ["given up"]}
        self.told.append(ok)


@pytest.fixture
def launch(monkeypatch):
    """The main process of a launch across two nodes whose engines do as
    told: ``told`` is what they were (``closed``: those of a stop that ends
    what comes later too), ``cannot`` the commands they refuse, ``asked``
    what the other node's first engine was."""
    state = SimpleNamespace(
        told=[], closed=[], cannot=set(), asked=[], here=_Node(), there=_Node()
    )

    def tell(cmd, **kw):
        if cmd == WEIGHTS_NODE_CMD:
            state.asked.append(kw["do"])
            if kw["do"] == "go":
                state.there.go(kw["ok"])
            return [{"result": None}, {"result": state.there.said}]
        state.told.append((cmd, kw.get("changed")))
        if kw.get("closed"):
            state.closed.append(kw["abort"])
        if cmd in state.cannot:
            raise RuntimeError(f"an engine cannot do {cmd}")
        return [{"aborted": (0, 0)}]

    for name, value in {
        "_held": lambda: {"socket": "/x.sock", "launch": "1_1.0", "paths": ["/g"]},
        "_across": True,
        "_tell": tell,
        "_stopped": False,
        "_owed": False,
        "_uneven": False,
        "_unfollowed": False,
        "_lost": None,
        "NodeLoad": lambda found, model: state.here,
        "_ask": lambda *a: pytest.fail("asked the daemon to stop the servers"),
    }.items():
        monkeypatch.setattr(session, name, value)
    return state


def test_every_nodes_daemon_writes_with_the_servers_stopped(launch):
    said = {}
    assert session._change("load", "/b", said) == []
    # Stopped once every node is ready; they go on once every node has written.
    assert launch.told == [(WEIGHTS_STOPPED_CMD, None), (WEIGHTS_IN_USE_CMD, True)]
    assert launch.here.told[0] is True and launch.there.told[0] is True
    assert said == {"stopped": False, "unfollowed": False, "failed": False}
    assert not session._stopped and not session._owed
    assert not session._loading.locked()


@pytest.mark.parametrize("here", [True, False], ids=["this node", "another node"])
@pytest.mark.parametrize("answered", [None, "busy", "unreachable"])
def test_a_node_that_cannot_get_ready_refuses_the_load(launch, here, answered):
    refuses = _Node(ready=["no room"])
    if answered:  # as its daemon answered: another change runs, or it has gone
        refuses.said[answered] = True
    if here:
        launch.here = refuses
    else:
        launch.there = refuses
    said = {}
    why = session._change("load", "/b", said)
    name = "this node" if here else "the node of DP rank 1"
    assert why == ["a node of this launch cannot load it:", f"{name}: no room"]
    assert {kind for kind in ("busy", "unreachable") if said.get(kind)} == (
        {answered} - {None}
    )
    # No server stopped, and the node that was ready is told to give up:
    # answered once it has, so the same load can be asked again at once.
    assert not launch.told and not said["failed"] and not said["stopped"]
    assert (launch.there if here else launch.here).told == [False]
    assert launch.asked[-2:] == ["go", "said"]


def test_a_server_that_cannot_stop_refuses_the_load(launch):
    launch.cannot.add(WEIGHTS_STOPPED_CMD)
    said = {}
    why = session._change("load", "/b", said)
    assert why[0] == "a node of this launch cannot load it:"
    assert "a server cannot stop using the weights" in why[1]
    # The engines that did stop go on; no node writes.
    assert launch.told == [(WEIGHTS_STOPPED_CMD, None), (WEIGHTS_IN_USE_CMD, False)]
    assert launch.here.told == [False] and launch.there.told == [False]
    assert not said["failed"] and not said["stopped"] and not session._stopped


def test_engines_that_stopped_and_cannot_go_on_fail_the_load(launch):
    # One refused the stop, and those that had stopped do not resume: not as
    # it was found, though no node writes.
    launch.cannot |= {WEIGHTS_STOPPED_CMD, WEIGHTS_IN_USE_CMD}
    said = {}
    why = session._change("load", "/b", said)
    assert why[0] == "a node of this launch cannot load it:" and len(why) == 3
    # Both reasons are kept: why it was refused, and what is left of it.
    assert "cannot stop using the weights" in why[1] and WEIGHTS_STOPPED_CMD in why[1]
    assert "did stop cannot go on" in why[2] and WEIGHTS_IN_USE_CMD in why[2]
    assert launch.here.told == [False] and launch.there.told == [False]
    # Said as a server not resumed; the next load stops them all before it writes.
    assert said == {"stopped": False, "unfollowed": True, "failed": True}
    # A load of the checkpoint every node holds has them try again.
    launch.cannot.clear()
    launch.here, launch.there = _Node(ready=[]), _Node(ready=[])
    del launch.told[:]
    assert session._change("load", "/b", said) == []
    assert launch.told == [(WEIGHTS_IN_USE_CMD, False)]
    assert said == {"stopped": False, "unfollowed": False, "failed": False}


def _status(monkeypatch, daemon_says):
    """`weights_status` where the coordinator's daemon answers a ping so."""
    monkeypatch.setattr(session, "_ask", lambda found, request: dict(daemon_says))
    monkeypatch.setattr(session, "daemon_state", lambda path: {"model": "/b"})
    status = session.weights_status()
    return status["stopped"], status["server_not_resumed"]


def test_a_node_whose_write_fails_leaves_the_servers_stopped(launch, monkeypatch):
    launch.there = _Node(wrote=["a shard cannot be read"])
    said = {}
    why = session._change("load", "/b", said)
    assert why == [
        "not every node holds that checkpoint now, load again:",
        "the node of DP rank 1: a shard cannot be read",
    ]
    assert launch.told == [(WEIGHTS_STOPPED_CMD, None)]
    assert said == {"stopped": True, "unfollowed": False, "failed": True}
    assert session._stopped and session._owed and session._uneven
    # Said by `status` too, whatever this node's daemon, which wrote, says.
    in_use = {"stopped": False, "unfollowed": False}
    assert _status(monkeypatch, in_use) == (True, False)
    # A load every node has done by now puts them to use, told of the change.
    launch.here, launch.there = _Node(ready=[]), _Node()
    del launch.told[:]
    assert session._change("load", "/b", said) == []
    assert launch.told == [(WEIGHTS_IN_USE_CMD, True)]
    assert said == {"stopped": False, "unfollowed": False, "failed": False}
    assert not session._uneven and _status(monkeypatch, in_use) == (False, False)


def test_a_notice_puts_no_server_to_use_while_a_node_is_unwritten(launch, monkeypatch):
    # After a load one node did not write, this node's daemon is in use: a
    # stop it takes back (its servers refuse) tells the launch to go on.
    launch.there = _Node(wrote=["a shard cannot be read"])
    session._change("load", "/b", {})
    del launch.told[:]
    events = iter([{"event": "use", "changed": False, "model": "/b"}])
    answers = []

    def recv(conn, limit):
        try:
            return next(events)
        except StopIteration:
            raise OSError("the test ends") from None

    monkeypatch.setattr(session, "_recv", recv)
    monkeypatch.setattr(session, "_send", lambda conn, said: answers.append(said))
    monkeypatch.setattr(session, "_control", None)  # the daemon has not gone

    session._listen("the daemon", session._tell)

    assert not launch.told and session._stopped and session._uneven
    assert answers == [{"why": session._UNEVEN, "undone": None}]


def test_servers_that_cannot_go_on_stay_stopped(launch, monkeypatch):
    launch.cannot.add(WEIGHTS_IN_USE_CMD)
    said = {}
    why = session._change("load", "/b", said)
    assert why[0] == "the weights are loaded, but a server cannot go on:"
    assert said == {"stopped": True, "unfollowed": True, "failed": True}
    assert session._stopped and session._owed and not session._uneven
    assert _status(monkeypatch, {"stopped": False}) == (True, True)
    assert session.lost() is None


def test_a_stop_of_a_launch_across_nodes_answers_with_its_own_state(
    launch, monkeypatch
):
    # After a load that left a node unwritten the coordinator's daemon is in
    # use, and notes this launch as not resumed when it refuses to go on.
    # Neither is the launch's state, which a refused stop leaves as it was.
    monkeypatch.setattr(session, "_stopped", True)
    monkeypatch.setattr(session, "_uneven", True)
    daemon = {"why": ["drain it"], "stopped": False, "unfollowed": True, "failed": True}
    monkeypatch.setattr(session, "_ask", lambda found, request, wait: dict(daemon))
    said = {}
    assert session._change("stop", None, said) == ["drain it"]
    assert (said["stopped"], said["unfollowed"], said["failed"]) == (True, False, False)

    # One during which the launch's state changed (its engines, told to go
    # on, could not) is a failure, whatever the daemon calls it.
    def stops(found, request, wait):
        monkeypatch.setattr(session, "_unfollowed", True)
        return {**daemon, "failed": False}

    monkeypatch.setattr(session, "_ask", stops)
    assert session._change("stop", None, said) == ["drain it"]
    assert (said["stopped"], said["unfollowed"], said["failed"]) == (True, True, True)


def test_a_notice_to_go_on_that_its_engines_follow_clears_what_a_load_left(
    launch, monkeypatch
):
    # Engines a refused load left stopped: its daemon's `use`, taken, has
    # them serve again, and they are no longer said not to.
    for name in ("_stopped", "_unfollowed"):
        monkeypatch.setattr(session, name, True)
    events = iter([{"event": "use", "changed": False, "model": "/b"}])

    def recv(conn, limit):
        try:
            return next(events)
        except StopIteration:
            raise OSError("the test ends") from None

    monkeypatch.setattr(session, "_recv", recv)
    monkeypatch.setattr(session, "_send", lambda conn, said: None)
    monkeypatch.setattr(session, "_control", None)  # the daemon has not gone

    session._listen("the daemon", session._tell)

    assert launch.told == [(WEIGHTS_IN_USE_CMD, False)]
    assert not session._stopped and not session._unfollowed


@pytest.mark.parametrize("stopped", [False, True])
def test_a_nodes_daemon_gone_while_the_servers_are_stopped_loses_them(
    launch, monkeypatch, stopped
):
    # Nothing can put their weights to use again: no request waits for it.
    monkeypatch.setattr(session, "_stopped", stopped)
    launch.there = _Node(ready=["its daemon does not answer"])
    launch.there.said.update(gone=True, unreachable=True)
    said = {}
    why = session._change("load", "/b", said)
    assert why[1] == "the node of DP rank 1: its daemon does not answer"
    assert said["unreachable"] and said["stopped"] is stopped
    assert not said["unfollowed"]  # nothing was loaded for them to go on with
    if stopped:
        assert session.lost() == session._ENDED_BY_LOSS
        ended = session.SERVER_ABORT_REASON + session._ENDED_BY_LOSS
        assert launch.closed == [ended]
        # And no later load puts them to use: its nodes are asked nothing.
        del launch.asked[:]
        assert session._change("load", "/b", {}) == [session._ENDED_BY_LOSS]
        assert not launch.asked
    else:  # they serve on with what they have
        assert session.lost() is None and not launch.told


def test_a_checkpoint_every_node_holds_changes_nothing(launch):
    launch.here, launch.there = _Node(ready=[]), _Node(ready=[])
    said = {}
    assert session._change("load", "/b", said) == []
    assert not launch.told and not said["failed"]


def test_a_restore_is_refused_for_a_launch_across_nodes(launch):
    (why,) = session._change("restore", None, {})
    assert "a restore reaches only this node's" in why


def test_one_load_across_nodes_at_a_time(launch):
    said = {}
    assert session._loading.acquire(blocking=False)
    try:
        assert session._change("load", "/b", said) == ["another load is under way"]
    finally:
        session._loading.release()
    assert said == {"busy": True} and not launch.here.told
