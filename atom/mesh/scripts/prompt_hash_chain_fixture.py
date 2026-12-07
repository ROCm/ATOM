#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Record ATOM's prompt block-hash chains, for atomesh's port to match.

Hashes generated prompts with the engine's own functions
(`atom/model_engine/prefix_hash.py`: `chained_block_hashes`, the fingerprint) and writes
them to `tests/fixtures/prompt_hash_chain/chains.json`. atomesh's
`atom_engine::hash_chain` hashes the same prompts in its tests and must give the same
chains, since ATOM ships the chain atomesh sends in place of hashing the prompt. Run it
again whenever the Python hash changes:

    python3 atom/mesh/scripts/prompt_hash_chain_fixture.py [OUT]

It needs `xxhash` and `numpy`, and ATOM importable (PYTHONPATH).
"""

import array
import json
import sys
from pathlib import Path

from atom.model_engine import prefix_hash

OUT = (
    Path(__file__).resolve().parents[1] / "tests/fixtures/prompt_hash_chain/chains.json"
)

MULTIPLIER = 2654435761


def tokens(n: int, salt: int, modulus: int) -> array.array:
    """The prompt both sides generate: id i is (i * MULTIPLIER + salt) % modulus."""
    return array.array("i", ((i * MULTIPLIER + salt) % modulus for i in range(n)))


def case(n: int, block: int, salt: int, modulus: int) -> dict:
    ids = tokens(n, salt, modulus)
    return {
        "tokens": n,
        "salt": salt,
        "modulus": modulus,
        "block": block,
        # The seed of a text prompt (`Sequence.cache_seed`): no parent.
        "hashes": prefix_hash.chained_block_hashes(ids, block, 0, n // block, -1),
        "fingerprint": prefix_hash._xxh64(memoryview(ids)),
    }


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    cases = []
    for salt, block in enumerate((1, 2, 16, 128)):
        for n in (0, 1, block - 1, block, block + 1, 3 * block, 3 * block + 5):
            cases.append(case(max(n, 0), block, salt, 129280))
    # Ids up to int32's largest, and a long prompt (146k ids).
    cases.append(case(700, 128, 7, 1 << 31))
    cases.append(case(146203, 128, 11, 129280))
    body = {"multiplier": MULTIPLIER, "cases": cases}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(body, separators=(",", ":")) + "\n")
    print(f"{len(cases)} cases -> {out}")


if __name__ == "__main__":
    main()
