# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Every ``@triton.jit`` kernel under ``atom/`` casts a runtime ``eps`` to FP32.

Eager Triton types a Python float argument FP32. Inside a compiled model,
Inductor launches a user Triton kernel with its float arguments typed FP64, so
``var + eps`` promotes the rest of the normalization to FP64: about one BF16
value in 1e5 rounds differently and the kernel runs FP64 math
(``tests/gpu/model_ops/test_triton_norm_eps_fp32.py`` shows both on a GPU). A cast
at the top of the kernel keeps both launchers on the same FP32 math; a
``tl.constexpr`` epsilon is baked in and needs none. This test reads the
sources only (no GPU, no Triton), so a new kernel without the cast fails here.
Gluon kernels (``@gluon.jit``) are not covered.
"""

import ast
import re
import sys
from pathlib import Path

ATOM = Path(__file__).resolve().parents[2] / "atom"
EPS_NAME = re.compile(
    r"(?i)(eps|epsilon|variance_epsilon|rms_eps|norm_eps|eps_\w+|\w+_eps)"
)


def _is_triton_jit(decorator) -> bool:
    func = decorator.func if isinstance(decorator, ast.Call) else decorator
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "jit"
        and isinstance(func.value, ast.Name)
        and func.value.id == "triton"
    )


def _casts(body: str, name: str) -> bool:
    return bool(
        re.search(
            rf"\b{name}\s*=\s*tl\.cast\(\s*{name}\s*,\s*tl\.float32\s*\)"
            rf"|\b{name}\s*=\s*{name}\.to\(\s*tl\.float32\s*\)",
            body,
        )
    )


def _uncast_eps():
    for path in sorted(ATOM.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.FunctionDef):
                continue
            if not any(_is_triton_jit(d) for d in node.decorator_list):
                continue
            body = ast.get_source_segment(source, node) or ""
            for arg in node.args.args:
                annotation = ast.unparse(arg.annotation) if arg.annotation else ""
                if (
                    EPS_NAME.fullmatch(arg.arg)
                    and "constexpr" not in annotation
                    and not _casts(body, arg.arg)
                ):
                    yield f"{path.relative_to(ATOM.parent)}:{node.lineno} {node.name}({arg.arg})"


def test_every_triton_kernel_casts_a_runtime_eps_to_fp32():
    missing = list(_uncast_eps())
    assert not missing, (
        "cast these at the top of the kernel, `eps = tl.cast(eps, tl.float32)`, "
        "or make them tl.constexpr:\n" + "\n".join(missing)
    )


def test_the_check_finds_an_uncast_eps(tmp_path, monkeypatch):
    """The scan is not vacuous: a kernel without the cast is reported, one
    with it or with a constexpr epsilon is not."""
    pkg = tmp_path / "atom"
    pkg.mkdir()
    (pkg / "k.py").write_text(
        "import triton\nimport triton.language as tl\n\n"
        "@triton.jit\ndef bad(x, eps):\n    return x + eps\n\n"
        "@triton.jit\ndef good(x, eps):\n"
        "    eps = tl.cast(eps, tl.float32)\n    return x + eps\n\n"
        "@triton.jit\ndef baked(x, EPS: tl.constexpr):\n    return x + EPS\n"
    )
    monkeypatch.setattr(sys.modules[__name__], "ATOM", pkg)
    assert [m.split(" ", 1)[1] for m in _uncast_eps()] == ["bad(eps)"]
