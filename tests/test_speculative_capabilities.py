# SPDX-License-Identifier: MIT

from types import SimpleNamespace

from atom.config import spec_uses_block_drafter, spec_uses_dflash


def test_modern_speculative_capabilities_are_authoritative():
    calls = []
    spec = SimpleNamespace(
        method="mtp",
        use_dflash=lambda: calls.append("dflash") or True,
        use_block_drafter=lambda: calls.append("block") or True,
        use_dspark=lambda: False,
    )

    assert spec_uses_dflash(spec)
    assert spec_uses_block_drafter(spec)
    assert calls == ["dflash", "block"]


def test_legacy_speculative_capabilities_fall_back_to_existing_contracts():
    dspark = SimpleNamespace(method="dspark", use_dspark=lambda: True)
    dflash = SimpleNamespace(method="dflash", use_dspark=lambda: False)
    mtp = SimpleNamespace(method="mtp", use_dspark=lambda: False)

    assert spec_uses_block_drafter(dspark)
    assert spec_uses_dflash(dflash)
    assert spec_uses_block_drafter(dflash)
    assert not spec_uses_dflash(mtp)
    assert not spec_uses_block_drafter(mtp)
    assert not spec_uses_dflash(None)
    assert not spec_uses_block_drafter(None)
