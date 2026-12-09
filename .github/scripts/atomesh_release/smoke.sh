#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Installs an atomesh wheel the way a recipe does and checks what it left
# behind. Runs inside the image it is meant for (a vLLM, SGLang or ATOM image,
# or a bare python one); it needs no network and no GPU.
#
#   smoke.sh <directory of wheels> <version> <commit>
#
# 1. `pip install atomesh==<version>` adds atomesh and changes no other
#    package: the image's `pip freeze` before and after differ by that line.
# 2. `atomesh --version` names the version and the commit, from a release
#    build of a clean tree.
# 3. `atomesh launch --help` knows every flag in launch_flags.txt.
# 4. The executable routes P/D requests (pd_smoke.py).
#
# An image whose Python is externally managed needs PIP_BREAK_SYSTEM_PACKAGES=1,
# as it does for any other pip install there.
set -euo pipefail

wheels="${1:?directory of wheels}"
version="${2:?version}"
commit="${3:?commit}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
scratch="$(mktemp -d)"
trap 'rm -rf "${scratch}"' EXIT

python3 -m pip freeze --all | LC_ALL=C sort > "${scratch}/before.txt"
python3 -m pip install --no-index --find-links "${wheels}" "atomesh==${version}"
python3 -m pip freeze --all | LC_ALL=C sort > "${scratch}/after.txt"
changed="$(diff "${scratch}/before.txt" "${scratch}/after.txt" | grep '^[<>]' || true)"
if [ "${changed}" != "> atomesh==${version}" ]; then
  echo "::error::installing atomesh ${version} changed more than atomesh:" >&2
  echo "${changed}" >&2
  exit 1
fi
echo "install: $(wc -l < "${scratch}/before.txt") packages before; the only change is +atomesh==${version}"

shown="$(atomesh --version)"
abbreviation="$(sed -n "s/^atomesh ${version//./\\.} (\([0-9a-f]\{7,40\}\))\$/\1/p" <<< "${shown}")"
if [ -z "${abbreviation}" ] || [ "${commit#"${abbreviation}"}" = "${commit}" ]; then
  echo "::error::\`atomesh --version\` prints '${shown}', not 'atomesh ${version} (<${commit}, abbreviated>)'" >&2
  exit 1
fi
verbose="$(atomesh --version-verbose)"
for line in "Build Mode: release" "Git Status: clean"; do
  if ! grep -qF "${line}" <<< "${verbose}"; then
    echo "::error::\`atomesh --version-verbose\` does not say '${line}':" >&2
    echo "${verbose}" >&2
    exit 1
  fi
done
echo "version: ${shown} at $(command -v atomesh)"

help="$(atomesh launch --help)"
missing=()
while read -r flag; do
  case "${flag}" in '' | '#'*) continue ;; esac
  grep -Eq -- "(^|[^[:alnum:]-])${flag}([^[:alnum:]-]|\$)" <<< "${help}" || missing+=("${flag}")
done < "${here}/launch_flags.txt"
if [ "${#missing[@]}" -ne 0 ]; then
  echo "::error::\`atomesh launch --help\` lacks: ${missing[*]}" >&2
  exit 1
fi
echo "flags: every flag of launch_flags.txt is known"

python3 "${here}/pd_smoke.py"
