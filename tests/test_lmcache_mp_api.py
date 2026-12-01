# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The `lmcache_mp` backend protocol (`mp.api`) and how a backend is loaded."""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import pytest
import torch

from atom.kv_transfer.offload.kv_store.client import CallRefused
from atom.kv_transfer.offload.mp import _lmcache_backend as lmc_backend
from atom.kv_transfer.offload.mp import api, loading
from atom.kv_transfer.offload.mp.conformance import native_layout, page_layout


def test_api_imports_only_the_stdlib_torch_and_call_refused():
    tree = ast.parse(Path(api.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported.add(node.module)
    third_party = {
        name for name in imported if name.split(".")[0] not in sys.stdlib_module_names
    }
    assert third_party == {"torch", "atom.kv_transfer.offload.kv_store.client"}


def test_submission_refused_is_the_kv_store_call_refused():
    assert api.SubmissionRefused is CallRefused


@pytest.mark.parametrize(
    "ours,theirs,agreed",
    [(((1, 0),), ((1, 0),), (1, 0)), (((1, 0), (1, 1)), ((1, 1), (2, 0)), (1, 1))],
)
def test_the_highest_common_version_is_used(ours, theirs, agreed):
    assert api.negotiate_api_version(theirs, ours) == agreed


def test_no_common_version_stops_startup():
    with pytest.raises(ValueError, match="no common"):
        api.negotiate_api_version(((2, 0),))


@pytest.mark.parametrize(
    "world,tp,dcp,submitters",
    [
        (4, 1, 1, (0, 1, 2, 3)),
        (4, 4, 1, (0,)),
        (8, 4, 1, (0, 4)),
        (8, 4, 2, (0, 1, 4, 5)),
        (8, 8, 8, tuple(range(8))),
    ],
)
def test_submitters_follow_lmcache_owner_rule(world, tp, dcp, submitters):
    assert api.kv_submitters(world, tp, dcp) == submitters
    # LMCache's own enumeration (`get_kv_worker_ids`).
    assert list(submitters) == [
        first + shard for first in range(0, world, tp) for shard in range(dcp)
    ]
    for w in range(world):
        owner = api.kv_owner(w, tp, dcp)
        assert owner in submitters and owner % dcp == w % dcp


@pytest.mark.parametrize("tp,dcp", [(6, 4), (0, 1), (2, 0), (2, True)])
def test_bad_replication_factors_are_refused(tp, dcp):
    with pytest.raises(ValueError):
        api.validate_replication(tp, dcp)


def test_a_layout_needs_uniform_factors_unless_object_groups_are_separate():
    layout = page_layout()
    mixed = api.StoreLayout(
        tensors=layout.tensors,
        groups=(
            layout.groups[0],
            api.KernelGroup(
                tensor_names=layout.groups[1].tensor_names,
                engine_group_id=0,
                tokens_per_block=4,
                tp_replicas=2,
            ),
        ),
        num_blocks=layout.num_blocks,
    )
    with pytest.raises(ValueError, match="same \\(tp_replicas, dcp_shards\\)"):
        mixed.validate()
    mixed.validate(separate_object_groups=True)
    native_layout().validate()


@pytest.mark.parametrize(
    "groups,message",
    [
        ((("missing",),), "unknown tensor"),
        ((("page.0",), ("page.0", "page.1")), "is in kernel groups"),
        ((("page.0",),), "belong to no kernel group"),
    ],
)
def test_a_layout_names_every_tensor_exactly_once(groups, message):
    tensors = {f"page.{i}": torch.zeros(4, 1, 8, dtype=torch.uint8) for i in range(2)}
    layout = api.StoreLayout(
        tensors=tensors,
        groups=tuple(
            api.KernelGroup(tensor_names=names, engine_group_id=0, tokens_per_block=4)
            for names in groups
        ),
        num_blocks=4,
    )
    with pytest.raises(ValueError, match=message):
        layout.validate()


def test_engine_group_ids_must_be_dense():
    tensors = {"a": torch.zeros(4, 1, 8, dtype=torch.uint8)}
    layout = api.StoreLayout(
        tensors=tensors,
        groups=(api.KernelGroup(("a",), engine_group_id=1, tokens_per_block=4),),
        num_blocks=4,
    )
    with pytest.raises(ValueError, match="dense from 0"):
        layout.validate()


def test_native_block_ids_put_the_image_at_the_final_chunk():
    spec = native_layout(units=3).native_state
    assert spec.expand_block_ids([10, 11, 12, 13], (4, 2, 3), 2) == [
        [10, 11, 12, 13],
        [-1, 4],
        [-1, 2],
        [-1, 3],
    ]
    assert spec.expand_block_ids([10, 11], (), 1) == [[10, 11]]
    with pytest.raises(ValueError, match="needs 3 units"):
        spec.expand_block_ids([10], (4, 2), 1)
    with pytest.raises(ValueError, match="at least one chunk"):
        spec.expand_block_ids([], (4, 2, 3), 0)
    page_only = api.NativeStateSpec("x", 32, 80, 96, 3, images=False)
    with pytest.raises(ValueError, match="without images"):
        page_only.expand_block_ids([10], (4, 2, 3), 1)


def test_a_transfer_request_names_its_tokens_once_and_whole_hashes():
    api.TransferRequest(block_ids=(1,), start=0, end=4, token_ids=[0, 1, 2, 3])
    api.TransferRequest(block_ids=(1,), start=0, end=4, hashes=b"\0" * 32)
    with pytest.raises(ValueError, match="token_ids or hashes"):
        api.TransferRequest(block_ids=(1,), start=0, end=4)
    with pytest.raises(ValueError, match="whole number"):
        api.TransferRequest(block_ids=(1,), start=0, end=4, hashes=b"\0" * 31)
    with pytest.raises(ValueError, match="invalid transfer range"):
        api.TransferRequest(block_ids=(), start=8, end=4, token_ids=[])


def test_parallel_view_supports_pp1_only():
    with pytest.raises(ValueError, match="pipeline parallel"):
        api.ParallelView(world_size=2, worker_id=0, tp_size=2, pp_size=2)
    with pytest.raises(ValueError, match="outside"):
        api.ParallelView(world_size=2, worker_id=2, tp_size=2)


def test_in_repo_spec_is_a_protocol_backend():
    spec = lmc_backend.SPEC
    assert isinstance(spec, api.BackendSpec)
    caps = spec.static_caps(
        api.ConfigView(kv_role="offload", block_size=4, model_name="m")
    )
    # The registration `offload/__init__.py` makes for lmcache_mp, from caps.
    assert (caps.offload, caps.shared_tier, caps.copies_whole_block_regions) == (
        True,
        True,
        True,
    )


# -- loading -------------------------------------------------------------------


def test_the_in_repo_backend_is_the_default_for_now():
    assert loading.backend_path({}) == loading.INREPO_BACKEND
    loaded = loading.load_backend({})
    assert loaded.spec is lmc_backend.SPEC and loaded.api_version == (1, 0)


def test_external_selects_lmcache_module_by_default_or_a_configured_one():
    assert (
        loading.backend_path({loading.BACKEND_KEY: "external"})
        == loading.EXTERNAL_BACKEND
    )
    assert (
        loading.backend_path(
            {loading.BACKEND_KEY: "external", loading.BACKEND_MODULE_KEY: "a.b:SPEC"}
        )
        == "a.b:SPEC"
    )


@pytest.mark.parametrize(
    "extra,message",
    [
        ({loading.BACKEND_KEY: "auto"}, "inrepo"),
        ({loading.BACKEND_MODULE_KEY: "a.b:SPEC"}, "external"),
        ({loading.BACKEND_KEY: "external", loading.BACKEND_MODULE_KEY: "a.b"}, "ATTR"),
    ],
)
def test_ambiguous_backend_selection_is_refused(extra, message):
    with pytest.raises(ValueError, match=message):
        loading.backend_path(extra)


def test_a_missing_external_backend_does_not_fall_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "lmcache", None)
    with pytest.raises(RuntimeError, match="does not fall back"):
        loading.load_backend({loading.BACKEND_KEY: "external"})


def test_an_external_backend_is_version_checked(monkeypatch):
    module = types.ModuleType("conformance_external_backend")
    module.SPEC = api.BackendSpec(
        name="future",
        api_versions=((2, 0),),
        static_caps=lambda _cfg: api.StaticCaps(),
        make_lookup=None,
        make_transfer=None,
    )
    module.NOT_A_SPEC = object()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    extra = {loading.BACKEND_KEY: "external"}
    with pytest.raises(ValueError, match="no common"):
        loading.load_backend(
            {**extra, loading.BACKEND_MODULE_KEY: f"{module.__name__}:SPEC"}
        )
    with pytest.raises(TypeError, match="not an mp.api.BackendSpec"):
        loading.load_backend(
            {**extra, loading.BACKEND_MODULE_KEY: f"{module.__name__}:NOT_A_SPEC"}
        )


def test_a_full_external_connector_registers_through_the_factory(monkeypatch):
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    module = types.ModuleType("conformance_full_connector")

    def register(factory):
        factory.register(
            "conformance_full",
            worker_module="conformance_full_connector",
            worker_class="Worker",
            scheduler_module="conformance_full_connector",
            scheduler_class="Scheduler",
            offload=True,
        )

    module.register = register
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for registry in ("_registry", "_aliases", "_offload"):
        monkeypatch.setattr(
            KVConnectorFactory, registry, dict(getattr(KVConnectorFactory, registry))
        )
    KVConnectorFactory.register_external(f"{module.__name__}:register")
    assert KVConnectorFactory.canonical_name("conformance_full") == "conformance_full"
    assert KVConnectorFactory.is_offload_backend("conformance_full")
    with pytest.raises(ValueError, match="package.module:ATTRIBUTE"):
        KVConnectorFactory.register_external(module.__name__)
