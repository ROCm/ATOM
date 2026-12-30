# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Import ATOM modules without a GPU AITER build: `stubbed_aiter` for engine
modules that bind a few `aiter.dist` names, `atom_under_stubs` /
`atom_without_aiter` for model code that needs AITER's enums and Triton."""

import importlib
import importlib.abc
import importlib.util
import sys
import types
from contextlib import contextmanager
from enum import Enum
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


def _gpu_stack_import_error() -> Exception | None:
    """What importing aiter and triton raises here, or None. Under an open
    `stubbed_external_modules` that serves aiter or triton they import as its
    stand-ins, which are no installed stack: a nested `atom_without_aiter` then
    opens its own."""
    if any(
        isinstance(finder, _ExternalModuleFinder)
        and any(prefix in finder.prefixes for prefix in ("aiter", "triton"))
        for finder in sys.meta_path
    ):
        return ImportError("aiter and triton are this process's stand-ins")
    try:
        importlib.import_module("aiter")
        importlib.import_module("triton")
    except Exception as e:  # noqa: BLE001 - any failure here means no stack
        return e
    return None


def gpu_stack_missing() -> str | None:
    """Why the aiter/triton GPU stack cannot run a kernel here, or None where
    it can: aiter and triton import AND a GPU is visible.

    `import aiter` alone does not answer it: an AITER build on a host with no
    GPU (a compile-only host, `HIP_VISIBLE_DEVICES=`) still imports, its arch
    probe deferred, and the submodule that binds a kernel then fails on the
    missing device. It lives here, not in conftest, because this module is
    also imported outside pytest (a test's subprocess imports
    `tests.aiter_stub`), where there is no conftest to import from.
    """
    error = _gpu_stack_import_error()
    if error is not None:
        return f"needs the aiter/triton stack, absent here: {error}"
    if not torch.cuda.is_available():
        return "needs a GPU: aiter probes the arch of one"
    return None


def importable(name: str) -> bool:
    """True if the package imports here, which `importlib.util.find_spec`
    does not tell: a package can be found and still fail to import (a
    package directory without its build)."""
    try:
        importlib.import_module(name)
    except ImportError:
        return False
    return True


@contextmanager
def stubbed_aiter(*extra: str):
    """Import engine modules against a fake ``aiter``, then drop the fake.

    ``extra`` names more modules to fake the same way, for import chains that
    reach past the ones below.

    ``async_proc`` needs a real AITER build at import time, which a CPU runner
    does not have. Leaving the stub in ``sys.modules`` would also make
    ``pytest.importorskip("aiter")`` succeed in every module collected
    afterwards, so it is removed as soon as the engine classes are bound.

    Dropping the stub is not enough on its own. Any ``atom`` module imported
    while it was installed has already bound ``MagicMock``s for whatever it
    took from ``aiter``, and it stays in ``sys.modules`` for every later test
    to import -- so a test that stubs here silently hands mocks to an
    unrelated test file that imports the same module against a real AITER.
    That is a cross-file failure with no connection to the test that caused
    it, so the ``atom`` modules first imported under the stub are dropped too
    and re-imported for real by whoever needs them next.

    Only the ones that actually took something, though. Dropping every
    ``atom`` module imported under the stub also drops the ones that never
    touched ``aiter``, and a caller still holding such a module gets the
    two-copies problem described in ``_drop`` -- from the other side. It bit
    ``test_scheduler_metrics``: ``engine_core_protocol`` has no AITER
    dependency, but it was dropped anyway, so pickling an enum member
    re-imported the module, got a different class, and raised
    ``PicklingError``.

    A stand-in a test put in ``sys.modules`` itself -- no file, no
    ``__getattr__`` -- holds only what that test needed (an
    ``aiter.dist.parallel_state`` with the two functions a connector looks
    up at call time). It is kept, and for the duration also serves every
    other name, as the stubs here do; a ``from ... import`` of one it lacks
    raised ImportError otherwise.

    AITER names `atom.quant_spec` resolves lazily and keeps are put back as
    they were too (`_lazy_aiter_names_kept`).
    """
    with _lazy_aiter_names_kept(), _aiter_modules_stubbed(extra):
        yield


@contextmanager
def _lazy_aiter_names_kept():
    """Put `atom.quant_spec`'s lazily resolved AITER names back as they were.

    `_LazyAiterAttr` keeps what its first read resolved for the life of the
    process, so a first read under a stand-in -- `QuantType.No` while a test's
    fake `aiter` is installed -- would serve the stand-in's object to every
    later test, and a test that needs the real one would pass or fail by
    whichever file ran first in its process. The other way round as well: a
    name resolved before against the real AITER is resolved again inside, so
    the modules a test imports under the stub and `atom.quant_spec` hand out
    the same `aiter` objects.
    """
    quant_spec = importlib.import_module("atom.quant_spec")
    resolved = {
        lazy: lazy._value
        for lazy in vars(quant_spec).values()
        if isinstance(lazy, quant_spec._LazyAiterAttr)
    }
    for lazy in resolved:
        lazy._value = None
    try:
        yield
    finally:
        for lazy, value in resolved.items():
            lazy._value = value


@contextmanager
def _aiter_modules_stubbed(extra: tuple[str, ...]):
    before = set(sys.modules)
    installed = []
    served = []
    # every object the stubs handed out, by identity: a module that bound one
    # is poisoned, a module that bound none is not.
    handed_out = []

    def _stub_attr(_attr, _sink=handed_out):
        mock = MagicMock()
        _sink.append(mock)
        return mock

    for name in (
        "aiter",
        "aiter.dist",
        "aiter.dist.communication_op",
        "aiter.dist.shm_broadcast",
        # Bound at import by the P/D connectors; the real module probes the
        # GPU arch through `rocminfo` on the way in.
        "aiter.dist.parallel_state",
        *extra,
    ):
        if name in sys.modules:
            stand_in = sys.modules[name]
            if getattr(stand_in, "__file__", None) is None and (
                "__getattr__" not in vars(stand_in)
            ):
                stand_in.__getattr__ = _stub_attr
                served.append(stand_in)
            continue
        module = types.ModuleType(name)
        module.__getattr__ = _stub_attr
        sys.modules[name] = module
        installed.append(name)
        handed_out.append(module)  # bound by a plain ``import aiter``
    try:
        yield
    finally:
        for name in installed:
            _drop(name)
        for stand_in in served:
            del stand_in.__getattr__
        # Only when this context actually stubbed something: with a real AITER
        # present nothing was poisoned, and dropping modules the caller still
        # holds references to is how two copies of one class appear.
        if installed or served:
            handed = {id(obj) for obj in handed_out}
            fresh = {
                name
                for name in set(sys.modules) - before
                if name == "atom" or name.startswith("atom.")
            }
            # Seed: modules that bound something a stub handed out.
            tainted = {
                name for name in fresh if _binds_any(sys.modules.get(name), handed)
            }
            # Closure: a module holding a class from a tainted module is just
            # as stale once that module is dropped and re-imported -- the
            # second copy lands in the holder, not in `sys.modules`, which is
            # what `conftest.atom_modules_are_imported_once` catches.
            # `engine_core` binds `async_proc.AsyncIOProcManager` and takes
            # nothing from AITER itself, so only the closure reaches it.
            while True:
                more = {
                    name
                    for name in fresh - tainted
                    if _binds_from(sys.modules.get(name), tainted)
                }
                if not more:
                    break
                tainted |= more
            for name in tainted:
                _drop(name)


def _binds_any(module, ids: set[int]) -> bool:
    """True if the module holds, at module level, one of these objects."""
    if module is None:
        return False
    return any(id(value) in ids for value in vars(module).values())


def _binds_from(module, modules: set[str]) -> bool:
    """True if the module holds something defined in one of these modules."""
    if module is None:
        return False
    return any(
        getattr(value, "__module__", None) in modules for value in vars(module).values()
    )


def _drop(name: str) -> None:
    """Remove a module from ``sys.modules`` *and* from its parent package.

    Popping ``sys.modules`` alone is not enough: the parent package keeps an
    attribute bound to the same module object, so a later
    ``import a.b.c`` rebuilds ``sys.modules["a.b.c"]`` while ``a.b.c`` as an
    attribute still resolves to the stubbed one. The process then holds two
    copies of every class in it, and a dotted-path monkeypatch can patch the
    copy the test is not holding.
    """
    sys.modules.pop(name, None)
    parent, _, child = name.rpartition(".")
    if parent:
        module = sys.modules.get(parent)
        if module is not None and hasattr(module, child):
            try:
                delattr(module, child)
            except AttributeError:
                pass


class ActivationType(Enum):
    Silu = 0
    Swiglu = 1
    Situv2 = 2


class QuantType(Enum):
    No = 0
    per_Tensor = 1
    per_Token = 2
    per_1x128 = 3
    per_1x32 = 4


class GateMode(Enum):
    INTERLEAVE = "interleave"
    SEPARATED = "separated"


class BaseSWAKVPool:
    """SGLang's, as a base class."""


class AttentionBackend:
    """SGLang's and vLLM's, as a base class."""


class AttentionLayerBase:
    """vLLM's, as a base class."""


class AttentionMetadataBuilder:
    """vLLM's, as a base class."""


def _identity_decorator(*_args, **_kwargs):
    return lambda function: function


def _triton_jit(function=None, **_options):
    """`triton.jit`, bare or with options (`@triton.jit(do_not_specialize=...)`)."""
    return function if function is not None else (lambda function: function)


def _external_module_attributes(name: str) -> dict[str, object]:
    dtypes = SimpleNamespace(
        bf16=torch.bfloat16,
        fp32=torch.float32,
        fp4x2=torch.uint8,
        fp8=torch.float8_e4m3fnuz,
        fp8_e8m0=torch.uint8,
        i4x2=torch.uint8,
        i8=torch.int8,
        d_dtypes={},
    )
    return {
        "aiter": {
            "ActivationType": ActivationType,
            "QuantType": QuantType,
            "dtypes": dtypes,
        },
        # The stand-in GPU is a gfx942, as ``dtypes.fp8`` above says: 64 KiB of
        # LDS, read at import by fla_ops' shared-memory gate.
        "aiter.jit.utils.chip_info": {
            "get_lds_capacity_bytes": lambda _gfx: 64 * 1024,
        },
        "aiter.jit.utils.torch_guard": {
            "torch_compile_guard": _identity_decorator,
        },
        # AITER's arch-family predicates, evaluated on the arch the test sets:
        # a MagicMock answer would be truthy for every arch.
        "aiter.jit.utils.build_targets": {
            "is_gfx1250_family": lambda gfx: str(gfx).removesuffix("-strict")
            == "gfx1250",
        },
        "aiter.jit.utils.asm_guard": {"is_gfx1250_asm_supported": lambda: True},
        "aiter.ops.flydsl.dep4": {"dsv41_flash_profile": lambda: None},
        "aiter.ops.flydsl.moe_common": {"GateMode": GateMode},
        "triton": {
            "jit": _triton_jit,
            "heuristics": _identity_decorator,
        },
        # An annotation, and `tl.constexpr(value)` at module scope.
        "triton.language": {"constexpr": lambda value=None: value},
        # Classes the plugin bridges derive from.
        "sglang.srt.layers.attention.base_attn_backend": {
            "AttentionBackend": AttentionBackend,
        },
        "sglang.srt.mem_cache.base_swa_memory_pool": {"BaseSWAKVPool": BaseSWAKVPool},
        "vllm.model_executor.layers.attention_layer_base": {
            "AttentionLayerBase": AttentionLayerBase,
        },
        "vllm.v1.attention.backend": {
            "AttentionBackend": AttentionBackend,
            "AttentionMetadataBuilder": AttentionMetadataBuilder,
        },
    }.get(name, {})


class _ExternalModuleLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module) -> None:
        module.__file__ = f"<test stub for {module.__name__}>"
        module.__path__ = []
        module.__dict__.update(_external_module_attributes(module.__name__))

        def resolve(attribute: str):
            value = MagicMock(name=f"{module.__name__}.{attribute}")
            setattr(module, attribute, value)
            return value

        module.__getattr__ = resolve


class _ExternalModuleFinder(importlib.abc.MetaPathFinder):
    def __init__(self, prefixes: tuple[str, ...]):
        self.prefixes = prefixes
        self.submodule_prefixes = tuple(f"{prefix}." for prefix in prefixes)

    def find_spec(self, fullname, path, target=None):
        if fullname in self.prefixes or fullname.startswith(self.submodule_prefixes):
            return importlib.util.spec_from_loader(
                fullname, _ExternalModuleLoader(), is_package=True
            )
        return None


@contextmanager
def stubbed_external_modules(
    prefixes: tuple[str, ...] = ("aiter", "triton", "flydsl"),
):
    """Serve the selected external packages from isolated module stand-ins.

    Names in `_external_module_attributes` are real; every other attribute is
    a MagicMock. Existing modules are restored when the context exits.
    """
    # Torch imports its own optional Triton integration lazily. Resolve that
    # first so this test's deliberately small Triton stub cannot affect it.
    if "triton" in prefixes:
        importlib.import_module("torch._dynamo.config")
        importlib.import_module("torch._inductor.compile_fx")

    finder = _ExternalModuleFinder(prefixes)
    saved = {
        name: module
        for name, module in sys.modules.items()
        if name in prefixes or name.startswith(finder.submodule_prefixes)
    }
    for name in saved:
        sys.modules.pop(name, None)

    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
        for name in list(sys.modules):
            if name in prefixes or name.startswith(finder.submodule_prefixes):
                sys.modules.pop(name, None)
        sys.modules.update(saved)


@contextmanager
def atom_under_stubs():
    """`importlib.import_module` against the stand-ins. ATOM modules first
    imported here are dropped again afterwards, and `atom.quant_spec`'s lazy
    AITER names put back, so no later test sees them."""
    existing_atom_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "atom" or name.startswith("atom.")
    }
    # A package imported before keeps what it picks up meanwhile (a lazily
    # cached export, a submodule attribute) unless its namespace is put back.
    namespaces = {name: dict(vars(m)) for name, m in existing_atom_modules.items()}
    with _lazy_aiter_names_kept(), stubbed_external_modules():
        try:
            yield importlib.import_module
        finally:
            for name in list(sys.modules):
                if (name == "atom" or name.startswith("atom.")) and (
                    name not in existing_atom_modules
                ):
                    sys.modules.pop(name, None)
            sys.modules.update(existing_atom_modules)
            for name, namespace in namespaces.items():
                vars(existing_atom_modules[name]).clear()
                vars(existing_atom_modules[name]).update(namespace)


@contextmanager
def atom_without_aiter():
    """`importlib.import_module`, against the stand-ins only where AITER
    cannot run here (the CPU job); a GPU host keeps the real kernels.

    `import aiter` alone does not answer that: an AITER build on a host with
    no GPU still imports, because its arch probe is deferred, and the
    submodule that binds a kernel then fails on the missing device. An ATOM
    module whose import chain reaches that submodule needs the stand-ins
    there too: the line `gpu_stack_missing` draws.

    Such a host (AITER installed, no GPU) skips instead: ATOM modules
    imported earlier in the process are bound to the real AITER's enums and
    dtypes, and the stand-ins would hand the modules imported here another
    AITER's, so a test would pass or fail by what its process imported
    first. The CPU job, with no AITER at all, runs these under the stand-ins.
    """
    missing = gpu_stack_missing()
    if missing is None:
        yield importlib.import_module
    elif _gpu_stack_import_error() is None:
        pytest.skip(
            f"AITER is installed but cannot run here ({missing}); the CPU job "
            "without AITER runs this under the stand-ins",
            allow_module_level=True,
        )
    else:
        with atom_under_stubs() as load:
            yield load


def _binds_flydsl_stand_in(module) -> bool:
    """Whether ``module`` holds a FlyDSL stand-in (a `flydsl` module served by
    `_FlydslFinder`, or a name read from one)."""
    for value in vars(module).values():
        if isinstance(value, MagicMock):
            return True
        if isinstance(value, types.ModuleType) and (
            value.__name__ == "flydsl" or value.__name__.startswith("flydsl.")
        ):
            return True
    return False


class _FlydslFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "flydsl" or fullname.startswith("flydsl."):
            return importlib.util.spec_from_loader(
                fullname, _ExternalModuleLoader(), is_package=True
            )
        return None


@contextmanager
def stubbed_flydsl():
    """Serve `flydsl` imports from MagicMock stand-ins where FlyDSL is not
    installed (the CPU job), for modules that only import FlyDSL kernels; a host
    with FlyDSL keeps it. The stand-ins are dropped again afterwards, and so is
    every ATOM or AITER module first imported under them (a consumer bound to
    a stand-in, e.g. an AITER FlyDSL kernel module an ATOM module imports), with
    its binding on its parent package, as `atom_under_stubs` does: on a host
    whose real AITER imports ATOM directly, nothing else would drop them, and a
    later import would reuse them and hide a missing FlyDSL."""
    if importlib.util.find_spec("flydsl") is not None:
        yield
        return
    before = set(sys.modules)
    finder = _FlydslFinder()
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
        for name in list(sys.modules):
            top = name.split(".")[0]
            if name in before or top not in ("flydsl", "atom", "aiter"):
                continue
            # An AITER module only when it bound a stand-in: dropping the rest
            # would re-import real AITER modules (and re-register their ops).
            if top == "aiter" and not _binds_flydsl_stand_in(sys.modules[name]):
                continue
            module = sys.modules.pop(name)
            parent_name, _, child = name.rpartition(".")
            parent = sys.modules.get(parent_name)
            if parent is not None and getattr(parent, child, None) is module:
                delattr(parent, child)
