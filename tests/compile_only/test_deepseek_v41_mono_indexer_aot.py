# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The background build (``aot_preload``) reading FlyDSL's compiled artifact
(``code_objects``), which needs FlyDSL. The rest of the background build's host
tests are in tests/test_deepseek_v41_mono_indexer_aot.py."""

from types import SimpleNamespace

import pytest

from atom.mono.runtime import aot_preload as aot
from atom.mono.runtime import code_objects as co


def test_compiled_here_reads_the_compiled_artifact():
    assert aot._compiled_here(SimpleNamespace(_last_compiled=(1, "artifact")))
    assert not aot._compiled_here(SimpleNamespace(_last_compiled=None))
    with pytest.raises(co.CodeObjectError):
        co.compiled_artifact(SimpleNamespace(_last_compiled=None))
