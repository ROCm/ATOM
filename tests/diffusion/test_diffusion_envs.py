# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The diffusion switches are registered in atom.utils.envs, documented, and
keep their meaning; diffusion code reads none of them from os.environ."""

import ast
import pathlib

import pytest

from atom.utils import envs

ROOT = pathlib.Path(__file__).resolve().parents[2]
OFF_BY_DEFAULT = (
    "ATOM_DIFFUSION_STEPS_ARE_UPDATES",
    "ATOM_H3_SNAP_AUDIO_TO_FRAMES",
    "ATOM_H3_SYNC_FREE_LOOP",
    "ATOM_H3_FUSED_ELEMENTWISE",
    "ATOM_H3_VAE_AITER_ATTN",
    "ATOM_H3_TEXT_ENCODER_RESIDENT",
)
ON_BY_DEFAULT = ("ATOM_DIFFUSION_ATTN_PAD_DROP", "ATOM_DIFFUSION_FLYDSL_STRIDED")
X264 = ("ATOM_DIFFUSION_X264_PRESET", "ATOM_DIFFUSION_X264_CRF")
SWITCHES = OFF_BY_DEFAULT + ON_BY_DEFAULT + X264
# Every switch but the request-contract one turns on for "1" alone.
ONLY_1_ENABLES = OFF_BY_DEFAULT[1:] + ON_BY_DEFAULT


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)


def test_every_switch_is_registered():
    assert [n for n in SWITCHES if n not in envs.environment_variables] == []


@pytest.mark.parametrize("name", OFF_BY_DEFAULT)
def test_off_by_default(name):
    assert getattr(envs, name) is False


@pytest.mark.parametrize("name", ON_BY_DEFAULT)
def test_on_by_default(name):
    assert getattr(envs, name) is True


@pytest.mark.parametrize("name", ONLY_1_ENABLES)
@pytest.mark.parametrize(
    "raw,expected", [("1", True), ("0", False), ("true", False), ("", False)]
)
def test_only_1_enables(monkeypatch, name, raw, expected):
    monkeypatch.setenv(name, raw)
    assert getattr(envs, name) is expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1", True),
        (" TRUE ", True),
        ("yes", True),
        ("on", True),
        ("0", False),
        ("", False),
        ("2", False),
    ],
)
def test_steps_are_updates_values(monkeypatch, raw, expected):
    monkeypatch.setenv("ATOM_DIFFUSION_STEPS_ARE_UPDATES", raw)
    assert envs.ATOM_DIFFUSION_STEPS_ARE_UPDATES is expected


@pytest.mark.parametrize("name", X264)
def test_x264_settings_pass_through_and_empty_is_unset(monkeypatch, name):
    assert getattr(envs, name) is None
    monkeypatch.setenv(name, "18")
    assert getattr(envs, name) == "18"
    monkeypatch.setenv(name, "")
    assert getattr(envs, name) is None


def test_every_switch_is_documented():
    text = (ROOT / "docs" / "environment_variables.md").read_text(encoding="utf-8")
    assert [n for n in SWITCHES if f"**{n}**" not in text] == []


def _literal_env_reads(tree):
    """(name, line) of each os.getenv / os.environ read with a literal key."""
    for node in ast.walk(tree):
        key = None
        if (
            isinstance(node, ast.Call)
            and node.args
            and ast.unparse(node.func) in ("os.getenv", "os.environ.get")
        ):
            key = node.args[0]
        elif (
            isinstance(node, ast.Subscript) and ast.unparse(node.value) == "os.environ"
        ):
            key = node.slice
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            yield key.value, node.lineno


def test_diffusion_code_reads_no_switch_from_os_environ():
    found = []
    for path in sorted((ROOT / "atom" / "diffusion").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found += [
            f"{path.relative_to(ROOT)}:{line} {name}"
            for name, line in _literal_env_reads(tree)
            if name in SWITCHES
        ]
    assert found == []
