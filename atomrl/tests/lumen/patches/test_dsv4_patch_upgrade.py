# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Offline upgrade tests for the default, torch-free Megatron SOURCE entry."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPTS = _ROOT / "lumen/examples/dsv4"
_ENTRY = _SCRIPTS / "patch_megatron_source.py"
_LAYER = "megatron/core/transformer/transformer_layer.py"
_REF = ".lumen_rocm_megatron_ref"
_PATCHES = ".lumen_rocm_megatron_patches"


@pytest.fixture
def upstream(tmp_path):
    """Minimal checkout with the required anchors for the default registry."""
    root = tmp_path / "upstream"
    sources = {
        "megatron/core/__init__.py": "",
        "megatron/core/transformer/transformer_config.py": "",
        "megatron/core/transformer/transformer_block.py": "",
        "megatron/core/transformer/moe/router.py": "class TopKRouter(Router):\n    pass\n",
        "megatron/core/transformer/moe/moe_layer.py": "",
        "megatron/core/transformer/moe/moe_utils.py": "",
        "megatron/core/transformer/moe/shared_experts.py": "",
        "megatron/core/distributed/finalize_model_grads.py": "",
        "megatron/core/dist_checkpointing/strategies/torch.py": "logger = getLogger(__name__)\n",
        "megatron/core/tensor_parallel/layers.py": "",
        "megatron/core/models/gpt/experimental_attention_variant_module_specs.py": "",
        "megatron/core/models/gpt/gpt_model.py": """\
                embedding=self.embedding,
                **(extra_block_kwargs or {}),
            )

        if not self.post_process:
""",
        "megatron/training/arguments.py": "    kw_args['batch_p2p_comm'] = not args.overlap_p2p_comm\n",
        _LAYER: """\
class TransformerLayer:
    def __init__(self, config):
        self.config = config
        self.mlp = build_module(submodules.mlp, config=self.config, **additional_mlp_kwargs)
        self.bias_dropout_add_exec_handler = torch.enable_grad
""",
    }
    for name, source in sources.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    return root


def _restore_zero_init(layer):
    # The old patch ended immediately after marking all six parameters FP32.
    # Retain dsv4_mode and the existing attention/MLP hooks.
    current = layer.read_text()
    marker = "                p._keep_fp32 = True\n"
    start = current.index(marker) + len(marker)
    end = current.index("\n        self.bias_dropout_add_exec_handler =", start)
    layer.write_text(current[:start] + current[end:])
    assert "nn.init.xavier_uniform_(fn)" not in layer.read_text()


@pytest.mark.parametrize("use_checkout", [False, True], ids=["fixture", "megatron"])
def test_default_entry_upgrades_zero_init_once(upstream, use_checkout):
    if use_checkout:
        # Exercise the full pinned files when available, without importing Megatron
        # or writing to the checkout on the Python path.
        root = next((Path(p) for p in sys.path if (Path(p) / _LAYER).is_file()), None)
        if root is None or "dsv4_mode" in (root / _LAYER).read_text():
            pytest.skip("Requires an unpatched ROCm Megatron checkout")
        for path in upstream.rglob("*.py"):
            source = root / path.relative_to(upstream)
            if not source.is_file():
                pytest.skip("Requires the ROCm Megatron source layout")
            shutil.copyfile(source, path)

    def apply():
        return subprocess.run(
            [sys.executable, "-B", str(_ENTRY), str(upstream)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    layer = upstream / _LAYER
    assert "PATCHED: dsv4_transformer_layer" in apply()
    current = layer.read_text()
    assert current.count("self.hc_attn_fn = nn.Parameter(") == 1
    assert current.count("nn.init.xavier_uniform_(fn)") == 1
    assert current.count("scale.fill_(gate)") == 1
    compile(current, str(layer), "exec")

    _restore_zero_init(layer)
    assert "PATCHED: dsv4_transformer_layer" in apply()
    assert layer.read_text() == current
    assert "skipped: dsv4_transformer_layer" in apply()
    assert layer.read_text() == current


@pytest.fixture
def prepare(tmp_path, monkeypatch, upstream):
    # Stub only the network-facing commands. Run the actual prepare script and
    # default patch registry from a private copy so edits cannot affect the repo.
    git = tmp_path / "git"
    git.write_text("""#!/usr/bin/env bash
case "$1" in
    clone) cp -R -- "$3" "$4" ;;
    -C) if [[ "$3" == rev-parse ]]; then echo fb45524; fi ;;
    *) exit 1 ;;
esac
""")
    git.chmod(0o755)
    monkeypatch.setenv(
        "PATH", f"{tmp_path}:{Path(sys.executable).parent}:{os.environ['PATH']}"
    )
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("MEGATRON_REPO", str(upstream))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("BOOTSTRAP_DIR", str(tmp_path / "bootstrap"))
    monkeypatch.setenv("LUMEN_DIR", str(tmp_path / "lumen"))
    monkeypatch.setenv("ATOMRL_DIR", str(tmp_path))
    monkeypatch.delenv("MEGATRON_ROCM_DIR", raising=False)
    monkeypatch.delenv("MEGATRON_ROCM_REF", raising=False)
    monkeypatch.delenv("LUMEN_DSV4_SKIP_OPTIONAL_NORMS", raising=False)
    entry = tmp_path / _ENTRY.relative_to(_ROOT)
    entry.parent.mkdir(parents=True)
    shutil.copyfile(_ENTRY, entry)
    patches = Path("atomrl/lumen/patches")
    shutil.copytree(
        _ROOT / patches,
        tmp_path / patches,
        ignore=shutil.ignore_patterns("__pycache__"),
    )

    def run(*, check=True):
        return subprocess.run(
            ["bash", str(_SCRIPTS / "prepare_rocm_megatron.sh")],
            capture_output=True,
            text=True,
            check=check,
        )

    return run


def test_prepare_rebuilds_legacy_and_changed_patches(tmp_path, prepare, monkeypatch):
    tree = tmp_path / "Megatron-LM-rocm-dev"
    assert "PATCHED: dsv4_transformer_layer" in prepare().stdout
    ref = (tree / _REF).read_text()
    stamp = tree / _PATCHES
    first = stamp.read_text()
    current = (tree / _LAYER).read_text()
    stamp.unlink()  # A legacy preparation stamped only the upstream ref.
    _restore_zero_init(tree / _LAYER)
    (tree / "local-change").touch()
    assert "PATCHED: dsv4_transformer_layer" in prepare().stdout
    assert (tree / _LAYER).read_text() == current
    assert stamp.read_text() == first
    assert next(tmp_path.glob("*.previous/local-change")).is_file()
    assert "already prepared" in prepare().stdout

    rocm = tmp_path / "atomrl/lumen/patches/source/rocm.py"
    rocm.write_text(rocm.read_text().replace("MEGATRON_NO_BATCH_P2P_COMM", "NEW_GATE"))
    assert "PATCHED: disable_batch_p2p_comm" in prepare().stdout
    assert (tree / _REF).read_text() == ref
    assert stamp.read_text() != first
    assert "NEW_GATE" in (tree / "megatron/training/arguments.py").read_text()
    assert "already prepared" in prepare().stdout

    checkpoint = tree / "megatron/core/dist_checkpointing/strategies/torch.py"
    assert "_LUMEN_OPTIONAL_MISSING_SUFFIXES" in checkpoint.read_text()
    monkeypatch.setenv("LUMEN_DSV4_SKIP_OPTIONAL_NORMS", "0")
    assert "skipped (disabled): dist_ckpt_skip_dsv4_norms" in prepare().stdout
    assert "_LUMEN_OPTIONAL_MISSING_SUFFIXES" not in checkpoint.read_text()


def test_ready_bootstrap_still_checks_source_patches(tmp_path, prepare):
    prepare()
    tree = tmp_path / "Megatron-LM-rocm-dev"
    bootstrap = tmp_path / "bootstrap"
    bootstrap.mkdir()
    (bootstrap / ".ready").touch()
    (bootstrap / "Megatron-LM").symlink_to(tree)
    shutil.copyfile(tree / _REF, bootstrap / ".megatron_rocm_ref")
    (tree / _PATCHES).unlink()
    _restore_zero_init(tree / _LAYER)

    result = subprocess.run(
        [
            "bash",
            "-euc",
            r"""
            SCRIPT_DIR=$1
            source "$SCRIPT_DIR/dsv4_paths.sh"
            source "$SCRIPT_DIR/dsv4_docker_common.sh"
            IMAGE=lumen/tests:latest
            dsv4_docker_bootstrap_setup
            DOCKER_MOUNTS=()
            dsv4_docker_append_pretrain_mounts
            printf '%s\n' "${DOCKER_MOUNTS[@]}"
            """,
            "_",
            str(_SCRIPTS),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert f"{tree}:/opt/dsv4-megatron-src:ro" in result.stdout
    assert f"{tmp_path}:/workspace/ATOM/atomrl:ro" in result.stdout
    layer = bootstrap / "Megatron-LM" / _LAYER
    assert "nn.init.xavier_uniform_(fn)" in layer.read_text()
    assert "already prepared" in prepare().stdout


def test_prepare_protects_unmanaged_and_failed_refresh(tmp_path, upstream, prepare):
    tree = tmp_path / "Megatron-LM-rocm-dev"
    shutil.copytree(upstream, tree)
    assert prepare(check=False).returncode != 0
    assert (tree / _LAYER).read_bytes() == (upstream / _LAYER).read_bytes()
    assert not (tree / _REF).exists()

    (tree / _REF).write_text("old-ref\n")
    (upstream / _LAYER).unlink()
    assert prepare(check=False).returncode != 0
    assert (tree / _LAYER).is_file()
    assert (tree / _REF).read_text() == "old-ref\n"
    assert not (tree / _PATCHES).exists()
