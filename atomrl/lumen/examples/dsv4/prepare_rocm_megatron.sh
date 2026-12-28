#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

# Clone ROCm/Megatron-LM (rocm_dev @ fb45524) and apply Lumen DSV4 patch.
#
# Usage:
#   bash examples/dsv4/prepare_rocm_megatron.sh
#
# List SOURCE patches (no PyTorch required):
#   PYTHONPATH="${ATOMRL_DIR}" python3 examples/dsv4/patch_megatron_source.py --list
#   PYTHONPATH="${ATOMRL_DIR}" python3 examples/dsv4/patch_megatron_source.py --list --tag dsv4
#   PYTHONPATH="${ATOMRL_DIR}" python3 examples/dsv4/patch_megatron_source.py --list --tag rocm
#
# Output: ${MEGATRON_ROCM_DIR} (default ${DATA_ROOT}/Megatron-LM-rocm-dev)
# Stale managed checkouts are retained alongside the new tree as *.previous.
#
# See examples/dsv4/PATCHES.md for the full patch registry guide.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=examples/dsv4/dsv4_paths.sh
source "${SCRIPT_DIR}/dsv4_paths.sh"

MEGATRON_REPO="${MEGATRON_REPO:-https://github.com/ROCm/Megatron-LM.git}"
MEGATRON_ROCM_REF="${MEGATRON_ROCM_REF:-fb4552449f9b33c6f72207a80e80045eadf5267e}"
MEGATRON_ROCM_DIR="${MEGATRON_ROCM_DIR:-${DATA_ROOT}/Megatron-LM-rocm-dev}"
MEGATRON_ROCM_DIR="${MEGATRON_ROCM_DIR%/}"
: "${MEGATRON_ROCM_DIR:?Refusing to prepare Megatron at the filesystem root}"
LUMEN_DIR="${LUMEN_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
if [[ -d /workspace/ATOM/atomrl/atomrl ]]; then
    _DEFAULT_ATOMRL_DIR=/workspace/ATOM/atomrl
else
    _DEFAULT_ATOMRL_DIR="$(cd "${LUMEN_DIR}/.." && pwd)"
fi
ATOMRL_DIR="${ATOMRL_DIR:-${_DEFAULT_ATOMRL_DIR}}"
PATCH_SCRIPT="${LUMEN_DIR}/examples/dsv4/patch_megatron_source.py"
REF_STAMP=".lumen_rocm_megatron_ref"
PATCH_STAMP=".lumen_rocm_megatron_patches"
export PYTHONPATH="${ATOMRL_DIR}:${PYTHONPATH:-}"

# Resolve the same host/container package as the torch-free entry point. Include
# the registry, SOURCE implementations and enabled defaults, not paths or mtimes.
patch_fingerprint="$(python3 - "${PATCH_SCRIPT}" <<'PY'
import hashlib
import runpy
import sys
from pathlib import Path

entry = Path(sys.argv[1])
runpy.run_path(str(entry))["_ensure_lumen_package_stub"]()
from atomrl.lumen.patches import PatchPhase, list_patches, source

root = Path(source.__file__).parent.parent
digest = hashlib.sha256(entry.read_bytes())
for path in sorted([*root.glob("*.py"), *root.glob("source/**/*.py")]):
    digest.update(path.relative_to(root).as_posix().encode() + b"\0")
    digest.update(path.read_bytes() + b"\0")
for spec in list_patches(PatchPhase.SOURCE):
    if spec.default and spec.enabled():
        digest.update(spec.name.encode() + b"\0")
print(digest.hexdigest())
PY
)"

refresh=false
if [[ -e "${MEGATRON_ROCM_DIR}" || -L "${MEGATRON_ROCM_DIR}" ]]; then
    if [[ -L "${MEGATRON_ROCM_DIR}" || -L "${MEGATRON_ROCM_DIR}/${REF_STAMP}" \
        || ! -f "${MEGATRON_ROCM_DIR}/${REF_STAMP}" \
        || ! -s "${MEGATRON_ROCM_DIR}/${REF_STAMP}" \
        || ! -f "${MEGATRON_ROCM_DIR}/megatron/core/__init__.py" ]]; then
        echo "[ERROR] Refusing to replace unmanaged path: ${MEGATRON_ROCM_DIR}" >&2
        exit 1
    fi
    if [[ "$(<"${MEGATRON_ROCM_DIR}/${REF_STAMP}")" == "${MEGATRON_ROCM_REF}" \
        && -f "${MEGATRON_ROCM_DIR}/${PATCH_STAMP}" \
        && "$(<"${MEGATRON_ROCM_DIR}/${PATCH_STAMP}")" == "${patch_fingerprint}" ]]; then
        echo "[rocm-megatron] already prepared at ${MEGATRON_ROCM_DIR} (${MEGATRON_ROCM_REF})"
        exit 0
    fi
    refresh=true
fi

if ! command -v git >/dev/null 2>&1; then
    echo "[ERROR] git is required to clone ROCm/Megatron-LM"
    exit 1
fi

# Rebuild stale or ref-only trees from clean sources: reapplying patches cannot
# undo removed or disabled patches. Leave the previous checkout intact on failure.
mkdir -p "$(dirname "${MEGATRON_ROCM_DIR}")"
stage_dir="$(mktemp -d -- "${MEGATRON_ROCM_DIR}.prepare.XXXXXXXX")"
backup_dir="${stage_dir}.previous"
cleanup() {
    if [[ -d "${backup_dir}" && ! -e "${MEGATRON_ROCM_DIR}" ]]; then
        mv -T -- "${backup_dir}" "${MEGATRON_ROCM_DIR}"
    fi
    rm -rf -- "${stage_dir}"
}
trap cleanup EXIT
tmp_dir="${stage_dir}/Megatron-LM"

echo "[rocm-megatron] cloning ${MEGATRON_REPO} @ ${MEGATRON_ROCM_REF}"
git clone --filter=blob:none "${MEGATRON_REPO}" "${tmp_dir}"
git -C "${tmp_dir}" checkout "${MEGATRON_ROCM_REF}"
git -C "${tmp_dir}" submodule update --init --recursive

echo "[rocm-megatron] applying DSV4 patch"
python3 "${PATCH_SCRIPT}" "${tmp_dir}"
printf '%s\n' "${MEGATRON_ROCM_REF}" > "${tmp_dir}/${REF_STAMP}"
printf '%s\n' "${patch_fingerprint}" > "${tmp_dir}/${PATCH_STAMP}"

if [[ "${refresh}" == true ]]; then
    # A managed checkout may still contain local edits or untracked data.
    mv -T -- "${MEGATRON_ROCM_DIR}" "${backup_dir}"
    echo "[rocm-megatron] saved previous checkout at ${backup_dir}"
fi
mv -T -- "${tmp_dir}" "${MEGATRON_ROCM_DIR}"
echo "[rocm-megatron] done: ${MEGATRON_ROCM_DIR} ($(git -C "${MEGATRON_ROCM_DIR}" rev-parse --short HEAD))"
