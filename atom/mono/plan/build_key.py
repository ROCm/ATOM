# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A kernel build's parameters, all of them in FlyDSL's JIT cache key.

FlyDSL keys a compiled kernel by the scalar values (int, float, bool, str, enum,
tuple) its launcher's closures capture; an object in a closure is not keyed, and
a parameter used only by build-time Python (a placement table, a layout) is in no
closure at all. Two builds differing only there would share one binary -- every
TP rank ran rank 3's kernel once that way. So a build's parameters are one frozen
dataclass of scalars (or of such dataclasses), ``key_tuple`` turns it into one
(name, value) tuple, and the launcher references that tuple: every field is
keyed, whatever the body uses.

The tuple also carries the model's kernel sources (``source_digest``): FlyDSL
keys a helper's source only when its walk reaches it, and it does not reach a
helper called inside a traced function's dynamic loop or branch (the rewriter
moves those bodies into nested functions it does not scan) nor one outside the
kernel's directory -- an edit there kept the old binary.

A kernel loaded from aiter's AOT cache is not traced at all, so its entry is
filed under the files of the ``atom`` and ``aiter`` modules its builder
modules import, as their text reads (``import_closure``): ATOM's kernel code
and the aiter FlyDSL helpers it is traced with (``kernels/dpp_utils.py``).
"""

import ast
import enum
import functools
import hashlib
import importlib.util
import re
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import get_args, get_type_hints

from atom.mono import polling, polling_env

_SCALARS = (int, float, bool, str, enum.Enum)
_ATOM = Path(__file__).resolve().parents[2]

# The packages whose modules an import closure follows: ATOM's, and aiter's,
# whose FlyDSL helpers ATOM's kernels are traced with. Each package itself is
# a host module (``is_host_module``): its ``__init__`` imports the plugins,
# every aiter op.
CLOSURE_PACKAGES = ("atom", "aiter")

# The packages a kernel module imports for host-side decisions only: the
# deployment's checks (``atom.config``, ``atom.plugin``,
# ``atom.model_engine``), the TP group's votes (``atom.distributed``), the
# environment switches and their scoping (``atom.utils``,
# ``atom.process_env``), and aiter's AOT cache itself (``aiter.aot``: what
# an entry is filed under, the snapshot of the sources a process imported).
# None of them generates kernel code, and through them an import closure
# reaches the whole engine (the KV transfer, the scheduler): every edit
# there would rebuild every mono kernel.
HOST_PACKAGES = (
    "aiter.aot",
    "atom.config",
    "atom.distributed",
    "atom.model_engine",
    "atom.plugin",
    "atom.process_env",
    "atom.utils",
)

# The variables a closure's files read where a build could depend on them,
# which a cache filed under the closure declares (aiter refuses to build an
# entry whose sources read one its cache does not): the ROCm install
# (``ROCM_PATH``; ``ROCM_HOME``, ``HIP_PATH`` and ``GPU_ENABLE_WGP_MODE``
# read by aiter's JIT helpers, ``aiter.jit.utils``, which V4.1's closure
# reaches) and the poll spacing the kernels bake (``polling_env.ENV``).
CLOSURE_ENV = (
    "ROCM_PATH",
    "ROCM_HOME",
    "HIP_PATH",
    "GPU_ENABLE_WGP_MODE",
    polling_env.ENV,
)


def is_host_module(name: str) -> bool:
    """Whether module ``name`` is a package of ``CLOSURE_PACKAGES`` itself
    or in ``HOST_PACKAGES``."""
    return name in CLOSURE_PACKAGES or any(
        name == package or name.startswith(package + ".") for package in HOST_PACKAGES
    )


def is_mono_module(name: str) -> bool:
    """Whether module ``name`` is mono kernel code: ``atom.mono`` or a
    model's ``mono`` package."""
    return "mono" in name.split(".")


@functools.cache
def _installed_dir(package: str) -> Path | None:
    """Installed package ``package``'s directory, from its import spec
    (nothing imported); None where it is not installed (the CPU suite's
    aiter)."""
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        return None
    locations = None if spec is None else spec.submodule_search_locations
    return Path(next(iter(locations))).resolve() if locations else None


def _package_dir(package: str) -> Path | None:
    """The directory of package ``package`` (``CLOSURE_PACKAGES``)."""
    return _ATOM if package == "atom" else _installed_dir(package)


def _module_file(name: str) -> Path | None:
    """Module ``name``'s file under its package of ``CLOSURE_PACKAGES`` (a
    package's ``__init__.py``), None where it names none (an attribute,
    another package's module, a package not installed)."""
    package, *parts = name.split(".")
    root = _package_dir(package) if package in CLOSURE_PACKAGES else None
    if root is None:
        return None
    path = root.joinpath(*parts)
    for file in (path.with_suffix(".py"), path / "__init__.py"):
        if file.is_file():
            return file
    return None


def _imports(name: str, file: Path) -> list[str]:
    """The modules of ``CLOSURE_PACKAGES`` module ``name`` (at ``file``)
    imports, read from its text: every one its import statements outside a
    function body name, and the mono modules (``is_mono_module``) those
    inside one name -- a builder may import kernel code when it is called
    (Kimi-K3's K2 builder its ``layer_folds``, which imports the builder's
    module); a function's other imports are host code's (a deployment
    check's). ``from m import x`` names ``m`` and ``m.x`` (``x`` may be a
    submodule)."""
    package = name if file.name == "__init__.py" else name.rpartition(".")[0]
    found = []
    nodes = [(node, False) for node in ast.parse(file.read_bytes()).body]
    while nodes:
        node, in_function = nodes.pop()
        named = []
        if isinstance(node, ast.Import):
            named = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = package.rsplit(".", node.level - 1)[0] if node.level else ""
            module = ".".join(part for part in (base, node.module) if part)
            named = [module, *(f"{module}.{alias.name}" for alias in node.names)]
        found += [n for n in named if not in_function or is_mono_module(n)]
        in_function |= isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        nodes.extend((child, in_function) for child in ast.iter_child_nodes(node))
    return [n for n in found if n.partition(".")[0] in CLOSURE_PACKAGES]


@functools.cache
def import_closure(*modules: str) -> tuple[str, ...]:
    """The files ``modules`` and their builders import, as absolute paths,
    sorted: each module, its packages' ``__init__``, and the ``atom`` and
    ``aiter`` modules they import, transitively (``_imports``: read from
    their text, nothing imported), short of the host modules
    (``is_host_module``). tests/mono_aot_cache_checks.py imports the
    modules, builds their launchers, and checks the closure holds every
    ``atom`` and ``aiter`` module they reach."""
    files, seen, todo = set(), set(), list(modules)
    for name in modules:
        if _module_file(name) is None:
            raise ModuleNotFoundError(f"no atom module {name}", name=name)
    while todo:
        name = todo.pop()
        if name in seen or is_host_module(name):
            continue
        seen.add(name)
        file = _module_file(name)
        if file is None:
            continue
        files.add(str(file))
        parts = name.split(".")
        todo += [".".join(parts[:i]) for i in range(2, len(parts))]
        todo += _imports(name, file)
    return tuple(sorted(files))


def _source_name(file: Path) -> str:
    """``file``'s name in a digest: its path under the ``atom`` package, or
    under the directory holding the package of ``CLOSURE_PACKAGES`` it is in
    (``aiter/...``)."""
    if file.is_relative_to(_ATOM):
        return str(file.relative_to(_ATOM))
    for package in CLOSURE_PACKAGES[1:]:
        root = _package_dir(package)
        if root is not None and file.is_relative_to(root):
            return str(file.relative_to(root.parent))
    raise ValueError(f"{file} is in no package of {CLOSURE_PACKAGES}")


@functools.cache
def source_digest(*paths: str) -> str:
    """sha256 of every ``.py`` file under ``paths`` (files or directories,
    relative to the ``atom`` package, or absolute in a package of
    ``CLOSURE_PACKAGES``), each file's path and contents: one model's kernel
    sources, so an edit to another model's rebuilds none of these."""
    h = hashlib.sha256()
    for rel in paths:
        root = _ATOM / rel
        files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        if not files:
            raise FileNotFoundError(f"no kernel sources at {root}")
        for f in files:
            h.update(_source_name(f).encode())
            h.update(f.read_bytes())
            if f.name == "polling.py":
                h.update(polling.CACHE_TAG)  # its value is from the environment
    return h.hexdigest()[:16]


def key_tuple(key, sources: str) -> tuple:
    """``key``'s (field name, value) pairs, every value a scalar, then
    ("sources", ``sources``): the model's ``source_digest``. A field that is
    a tuple of floats (conditional acceptance rates) is indexed by
    position. A dataclass of scalars (a layer's shape) is spread as
    ``field.name`` pairs; only fields declared optional may be omitted."""
    return (*_scalar_fields(key, ""), ("sources", sources))


def _scalar_fields(key, prefix: str) -> list:
    out = []
    for f in fields(key):
        value = getattr(key, f.name)
        name = prefix + f.name
        if value is None:
            annotation = f.type
            if isinstance(annotation, str):
                annotation = get_type_hints(type(key))[f.name]
            if type(None) in get_args(annotation):
                continue
        if is_dataclass(value):
            out.extend(_scalar_fields(value, name + "."))
            continue
        if isinstance(value, tuple) and all(isinstance(x, float) for x in value):
            out.append((name + ".length", len(value)))
            out.extend((f"{name}.{i}", x) for i, x in enumerate(value))
            continue
        if not isinstance(value, _SCALARS):
            raise TypeError(
                f"{type(key).__name__}.{f.name} = {value!r}: a build parameter must be"
                " a scalar to reach the JIT cache key"
            )
        out.append((name, value))
    return out


def kernel_symbol(stem, **params):
    """An Itanium-mangled ATOM symbol, without importing the GPU compiler.

    Match AITER kernel-signature rendering: keep parameter order, encode
    booleans as 0/1, and replace minus signs for the amdhsa assembler. Every
    other non-word character (the decimal point of a float such as 1e-4,
    rendered ``0.0001``) becomes ``_`` too, so the name is one word that
    ``launcher`` reads back.
    """
    signature = re.sub(
        r"\W",
        "_",
        "_".join(
            f"{key}{int(value) if isinstance(value, bool) else value}"
            for key, value in params.items()
        ),
    )
    name = f"{stem}_{signature}"
    return f"_ZN4atom{len(name)}{name}E"


def parallel_tag(tp: int, ep: int = 1, moe_tp: int = 1) -> dict:
    """The parallel strategy a kernel's code is built for, one ``kernel_symbol``
    parameter: the attention's TP or DP, then the MoE's TP or EP -- ``tp8``
    (TP attention, the MoE TP over the same ranks), ``dep8`` (DP attention,
    EP), ``tep8`` (TP attention, EP over the same ranks), ``dtp8`` (DP
    attention, the MoE TP over the DP ranks); none on one rank. DP attention
    is TP 1 attention (``deployment.common_refusals``): no attention TP spans
    fewer ranks than the MoE's. A kernel without a MoE gives its TP alone; one
    whose code depends on a rank count alone (the step begin, the LM head, the
    DSA indexer's local step) keeps that count's own parameter."""
    if ep > 1:
        assert tp in (1, ep), f"attention TP {tp} under EP {ep}"
        return {"dep": ep} if tp == 1 else {"tep": ep}
    if moe_tp > 1:
        assert tp == 1, f"attention TP {tp} under DP attention"
        return {"dtp": moe_tp}
    return {"tp": tp} if tp > 1 else {}


def symbol_params(key) -> dict:
    """The fields that name the kernel symbol (``metadata={"sym": short name}``),
    short name -> value, in field order."""
    return {
        f.metadata["sym"]: getattr(key, f.name)
        for f in fields(key)
        if "sym" in f.metadata
    }
