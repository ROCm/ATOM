import logging
from types import SimpleNamespace

from atom.config import (
    _resolve_sequential_drafter_max_spec,
    _warn_past_dspark_training_block,
)
from atom.spec_decode.dflash2_contract import DFLASH2_PROFILES, dflash2_max_proposals


def _spec(method="mtp", **draft_attrs):
    return SimpleNamespace(
        method=method,
        draft_model_hf_config=SimpleNamespace(**draft_attrs),
    )


def test_plain_mtp_defaults_to_mtp8_horizon():
    assert _resolve_sequential_drafter_max_spec(_spec()) == 8


def test_eagle3_keeps_historic_default_horizon():
    assert _resolve_sequential_drafter_max_spec(_spec(method="eagle3")) == 4


def test_checkpoint_declared_horizon_takes_precedence():
    assert _resolve_sequential_drafter_max_spec(_spec(max_speculative_tokens=12)) == 12


def test_dspark_past_its_training_block_warns(caplog):
    draft_cfg = SimpleNamespace(dspark_block_size=4)
    with caplog.at_level(logging.WARNING, logger="atom"):
        _warn_past_dspark_training_block(4, draft_cfg, None)
    assert not caplog.records
    with caplog.at_level(logging.WARNING, logger="atom"):
        _warn_past_dspark_training_block(7, draft_cfg, None)
    assert "DSpark draft's training block size (4)" in caplog.text


def test_dflash2_up_to_its_published_ceiling_does_not_warn(caplog):
    # Kimi's DFlash2 trains 5-token blocks (4 proposals) and its model card
    # serves the same weights at 8: 7 proposals is a published width.
    (profile,) = (p for p in DFLASH2_PROFILES if p.profile_id == "kimi_k31_pro")
    max_proposals = dflash2_max_proposals(profile)
    assert max_proposals > profile.block_size - 1
    geometry = SimpleNamespace(profile=profile, block_size=profile.block_size)
    # Even a draft config that names its training block stays quiet.
    draft_cfg = SimpleNamespace(dspark_block_size=profile.block_size - 1)
    with caplog.at_level(logging.WARNING, logger="atom"):
        _warn_past_dspark_training_block(max_proposals, draft_cfg, geometry)
    assert not caplog.records
