import logging
from types import SimpleNamespace

from test_draft_kv_dtype import _llama
from transformers import PretrainedConfig

from atom.config import SpeculativeConfig, _resolve_sequential_drafter_max_spec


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


def _dspark_launch(monkeypatch, num_speculative_tokens):
    """A real `Config` with a standalone DSpark draft trained on 4-token
    blocks."""
    draft = PretrainedConfig(
        architectures=["DSparkMiniMaxDraftModel"],
        model_type="minimax_m3",
        dspark_target_layer_ids=[1, 2],
        dspark_noise_token_id=0,
        dspark_block_size=4,
    )
    spec = SpeculativeConfig(
        method="dspark",
        model="draft",
        num_speculative_tokens=num_speculative_tokens,
        draft_model_hf_config=draft,
    )
    return _llama(monkeypatch, speculative_config=spec)


def test_dspark_past_its_training_block_warns(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger="atom"):
        _dspark_launch(monkeypatch, 4)
    assert "training block size" not in caplog.text
    with caplog.at_level(logging.WARNING, logger="atom"):
        _dspark_launch(monkeypatch, 7)
    assert "DSpark draft's training block size (4)" in caplog.text
