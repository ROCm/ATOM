# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for the ATOM-side IntraNodeLL override.

aiter maps single-node ``low_latency`` to AsyncLL and never selects
IntraNodeLL. AsyncLL reserves a fixed slot per (peer, token), so its symmetric
heap does not shrink with routing -- and under paired rapidserve it is
allocated once per process, i.e. twice per GPU. IntraNodeLL packs dynamically
and additionally drops the cross-device barrier, which is the whole reason to
ask for an LL kernel intra-node.

What these pin is the narrowness of the rewrite: it must fire for AsyncLL and
for nothing else, and it must not disturb the kwarg filtering that
`_filter_all2all_kwargs` does off the CLASS signature.
"""

from types import SimpleNamespace

import pytest


class _Kinds:
    """Stand-in for mori.ops.EpDispatchCombineKernelType."""

    AsyncLL = "AsyncLL"
    IntraNodeLL = "IntraNodeLL"
    IntraNode = "IntraNode"
    InterNodeV1LL = "InterNodeV1LL"


class _Manager:
    """Minimal stand-in for aiter's MoriAll2AllManager."""

    def __init__(self, kernel_type, *, rdma=64, qp=2, block_num=80):
        self._kernel_type = kernel_type
        self._rdma = rdma
        self._qp = qp
        self._block_num = block_num
        self.calls = 0

    def _make_all2all_kwargs(self, *, rank, num_ep_ranks, gpu_per_node=1):
        self.calls += 1
        out = {
            "rank": rank,
            "world_size": num_ep_ranks,
            "kernel_type": self._kernel_type,
            "rdma_block_num": self._rdma,
            "block_num": self._block_num,
            "gpu_per_node": gpu_per_node,
        }
        if self._qp is not None:
            out["num_qp_per_pe"] = self._qp
        return out


@pytest.fixture
def moe(monkeypatch):
    mod = pytest.importorskip("atom.model_ops.moe")
    fake_mori = SimpleNamespace(ops=SimpleNamespace(EpDispatchCombineKernelType=_Kinds))
    monkeypatch.setitem(__import__("sys").modules, "mori", fake_mori)
    return mod


def _install(moe, monkeypatch, manager, enabled=True, blocks=None):
    monkeypatch.setattr(moe.envs, "ATOM_MORI_INTRANODE_LL", enabled, raising=False)
    monkeypatch.setattr(moe.envs, "ATOM_MORI_EP_BLOCK_NUM", blocks, raising=False)
    moe._install_mori_kwargs_overrides(manager)
    return manager


def _kwargs(manager):
    return manager._make_all2all_kwargs(rank=0, num_ep_ranks=8)


class TestRewrite:
    def test_asyncll_becomes_intranode_ll(self, moe, monkeypatch):
        m = _install(moe, monkeypatch, _Manager(_Kinds.AsyncLL))
        assert _kwargs(m)["kernel_type"] == _Kinds.IntraNodeLL

    def test_rdma_only_params_are_cleared(self, moe, monkeypatch):
        """IntraNodeLL has no RDMA path, and these feed the handle-cache key."""
        m = _install(moe, monkeypatch, _Manager(_Kinds.AsyncLL))
        out = _kwargs(m)
        assert out["rdma_block_num"] == 0
        assert "num_qp_per_pe" not in out

    def test_other_kwargs_pass_through(self, moe, monkeypatch):
        m = _install(moe, monkeypatch, _Manager(_Kinds.AsyncLL))
        out = _kwargs(m)
        assert out["rank"] == 0 and out["world_size"] == 8
        assert out["gpu_per_node"] == 1


class TestNarrowness:
    """Anything aiter did not route to AsyncLL must be left alone."""

    @pytest.mark.parametrize("kind", [_Kinds.IntraNode, _Kinds.InterNodeV1LL])
    def test_non_asyncll_untouched(self, moe, monkeypatch, kind):
        m = _install(moe, monkeypatch, _Manager(kind))
        out = _kwargs(m)
        assert out["kernel_type"] == kind
        assert out["rdma_block_num"] == 64, "RDMA params must survive"
        assert out["num_qp_per_pe"] == 2

    def test_disabled_is_a_no_op(self, moe, monkeypatch):
        m = _install(moe, monkeypatch, _Manager(_Kinds.AsyncLL), enabled=False)
        assert _kwargs(m)["kernel_type"] == _Kinds.AsyncLL
        assert not getattr(m, "_atom_mori_overrides_installed", False)

    def test_install_is_idempotent(self, moe, monkeypatch):
        """_resolve_all2all_manager runs per layer; wrapping must not stack."""
        m = _Manager(_Kinds.AsyncLL)
        for _ in range(5):
            _install(moe, monkeypatch, m)
        assert _kwargs(m)["kernel_type"] == _Kinds.IntraNodeLL
        assert m.calls == 1, "the inner method is called exactly once per build"


class TestBlockNumOverride:
    """ATOM_MORI_EP_BLOCK_NUM must work on EVERY path, LL or not.

    aiter reads its own MORI_EP_BLOCK_NUM only in the low_latency branch and
    hardcodes 80 for single-node IntraNode, so without this override the knob
    cannot be swept on the default config -- which is the one that matters,
    since both kernels gate on a grid-wide barrier whose cost is
    time-to-full-residency of gridDim.x workgroups.
    """

    def test_applies_without_the_ll_swap(self, moe, monkeypatch):
        m = _install(
            moe, monkeypatch, _Manager(_Kinds.IntraNode), enabled=False, blocks=16
        )
        out = _kwargs(m)
        assert out["block_num"] == 16
        assert out["kernel_type"] == _Kinds.IntraNode, "LL swap must stay off"

    def test_applies_together_with_the_ll_swap(self, moe, monkeypatch):
        m = _install(moe, monkeypatch, _Manager(_Kinds.AsyncLL), blocks=16)
        out = _kwargs(m)
        assert out["block_num"] == 16
        assert out["kernel_type"] == _Kinds.IntraNodeLL

    def test_unset_leaves_aiters_choice(self, moe, monkeypatch):
        m = _install(
            moe,
            monkeypatch,
            _Manager(_Kinds.IntraNode, block_num=80),
            enabled=False,
            blocks=None,
        )
        assert _kwargs(m)["block_num"] == 80
        assert not getattr(m, "_atom_mori_overrides_installed", False)

    def test_installs_when_only_block_num_is_set(self, moe, monkeypatch):
        """Neither override may require the other to be active."""
        m = _install(
            moe, monkeypatch, _Manager(_Kinds.IntraNode), enabled=False, blocks=32
        )
        assert getattr(m, "_atom_mori_overrides_installed", False)
        assert _kwargs(m)["block_num"] == 32

    def test_block_num_survives_a_mori_without_ll_types(self, moe, monkeypatch):
        """A build with no IntraNodeLL must still honour the block knob."""
        monkeypatch.setitem(
            __import__("sys").modules,
            "mori",
            SimpleNamespace(ops=SimpleNamespace()),
        )
        m = _install(moe, monkeypatch, _Manager(_Kinds.AsyncLL), blocks=16)
        out = _kwargs(m)
        assert out["block_num"] == 16
        assert out["kernel_type"] == _Kinds.AsyncLL, "LL swap correctly skipped"


class TestFilterCompatibility:
    """The patch must not break `_filter_all2all_kwargs`.

    That helper reads accepted parameter names off
    ``type(manager)._make_all2all_kwargs``. Patching the INSTANCE leaves the
    class signature intact; patching the class would have had to reproduce it.
    """

    def test_class_signature_is_unchanged(self, moe, monkeypatch):
        import inspect

        before = inspect.signature(_Manager._make_all2all_kwargs)
        m = _install(moe, monkeypatch, _Manager(_Kinds.AsyncLL))
        assert inspect.signature(type(m)._make_all2all_kwargs) == before

    def test_filter_still_drops_unaccepted_kwargs(self, moe, monkeypatch):
        m = _install(moe, monkeypatch, _Manager(_Kinds.AsyncLL))
        kept = moe._filter_all2all_kwargs(
            m, {"rank": 0, "num_ep_ranks": 8, "not_a_param": 1}
        )
        assert kept == {"rank": 0, "num_ep_ranks": 8}


class TestMissingMori:
    def test_absent_kernel_types_warn_and_no_op(self, moe, monkeypatch, caplog):
        """An older MoRI without IntraNodeLL must not take the engine down."""
        monkeypatch.setitem(
            __import__("sys").modules,
            "mori",
            SimpleNamespace(ops=SimpleNamespace()),
        )
        m = _Manager(_Kinds.AsyncLL)
        with caplog.at_level("WARNING", logger="atom"):
            _install(moe, monkeypatch, m)
        assert _kwargs(m)["kernel_type"] == _Kinds.AsyncLL
        assert "ATOM_MORI_INTRANODE_LL ignored" in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
