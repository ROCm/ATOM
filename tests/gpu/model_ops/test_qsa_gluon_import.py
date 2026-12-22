# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""qsa without a Triton the gfx950 Gluon QSA kernels run on: it still imports,
both Gluon gates stay closed and gfx950 says once why.

No arch marker: the guard matters on every arch. It is a GPU-suite test only
because importing qsa needs a device (aiter's FP8 dtype probe reached through
qsa_split_k asks Triton's active driver for the arch, and the compile-only
env leaves Triton with no active driver)."""

import subprocess
import sys

import pytest

_CHECK = """
import logging
from atom.model_ops.qwen4_exp.ops import qsa

assert not qsa.gluon_qsa_supports(*[None] * 7)
assert not qsa.gluon_indexer_supports(*[None] * 5)
assert qsa._GLUON_UNAVAILABLE
records = []
handler = logging.Handler()
handler.emit = records.append
logging.getLogger("atom").addHandler(handler)
qsa.get_gfx_runtime = lambda: "gfx950"
assert not qsa._gluon_on_gfx950()
assert not qsa._gluon_on_gfx950()
assert [r.levelno for r in records] == [logging.WARNING], records
"""

_BREAK = {
    # The modules fail to import at all: ImportError.
    "no_module": (
        "import sys\n"
        "for m in ('qsa_gluon_gfx950', 'qsa_indexer_gluon_gfx950'):\n"
        "    sys.modules['atom.model_ops.qwen4_exp.ops.' + m] = None\n"
    ),
    # Gluon imports but lacks a name the modules read at load: AttributeError.
    "no_cdna4": (
        "from triton.experimental.gluon.language import amd\n"
        "if hasattr(amd, 'cdna4'):\n"
        "    del amd.cdna4\n"
    ),
    # The modules import, but Gluon's CDNA4 API is older (GLUON_RUNTIME_OK False).
    "no_buffer": (
        "from triton.experimental.gluon.language.amd import cdna4\n"
        "if hasattr(cdna4, 'buffer'):  # Triton 3.8.0+git4cff872c has none\n"
        "    del cdna4.buffer\n"
    ),
}


@pytest.mark.parametrize("broken", sorted(_BREAK))
def test_qsa_imports_without_the_gluon_api(broken):
    subprocess.run([sys.executable, "-c", _BREAK[broken] + _CHECK], check=True)
