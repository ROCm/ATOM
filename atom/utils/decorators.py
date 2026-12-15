# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
import logging
import os
import sys
import time
from abc import abstractmethod
from collections.abc import Callable
from contextlib import contextmanager
from functools import wraps
from types import CodeType
from typing import (
    Literal,
    Optional,
    ParamSpec,
    TypeVar,
)
from typing import (
    overload as _overload,
)
from unittest.mock import patch

import torch
from torch import nn
from torch._dynamo.symbolic_convert import InliningInstructionTranslator

from atom.config import CompilationConfig, CompilationLevel, Config
from atom.models.utils import IntermediateTensors
from atom.utils.graph_marker import graph_marker

# from atom.utils import start_monitoring_torch_compile

_T = TypeVar("_T", bound=type[nn.Module])
_P = ParamSpec("_P")
_R = TypeVar("_R")

context_manager = None
torch_compile_start_time: float = 0.0


def _resolve_record_span_name(
    func: Callable,
    args,
    kwargs,
    explicit_prefix: str | None = None,
):
    if explicit_prefix is not None:
        return str(explicit_prefix)

    span_name = func.__name__
    runtime_prefix = kwargs.get("prefix")
    if isinstance(runtime_prefix, str) and runtime_prefix:
        return runtime_prefix

    try:
        base_sig = inspect.signature(inspect.unwrap(func))
        bound = base_sig.bind_partial(*args, **kwargs)
        runtime_prefix = bound.arguments.get("prefix")
    except Exception:
        runtime_prefix = None

    if isinstance(runtime_prefix, str) and runtime_prefix:
        return runtime_prefix

    if args:
        trace_prefix_fn = getattr(args[0], "get_trace_prefix", None)
        if callable(trace_prefix_fn):
            try:
                trace_prefix = trace_prefix_fn(*args[1:], **kwargs)
                if isinstance(trace_prefix, str) and trace_prefix:
                    return trace_prefix
            except Exception:
                pass
        owner_prefix = getattr(args[0], "prefix", None)
        if isinstance(owner_prefix, str) and owner_prefix:
            return owner_prefix
    return span_name


def _decorate_record_function(func: Callable, prefix: str | None = None):
    @wraps(func)
    def _wrapped(*args, **kwargs):
        # Keep this decorator no-op unless mark-trace is enabled.
        from atom.utils.graph_marker import is_graph_marker_enabled

        if not is_graph_marker_enabled():
            return func(*args, **kwargs)

        span_name = _resolve_record_span_name(func, args, kwargs, prefix)
        with torch.profiler.record_function(f"{span_name}"):
            return func(*args, **kwargs)

    return _wrapped


def _graph_marker_first_tensor(obj, name: str):
    if torch.is_tensor(obj):
        return graph_marker(obj, name=name), True
    if isinstance(obj, tuple):
        out = []
        marked_any = False
        for v in obj:
            if marked_any:
                out.append(v)
                continue
            vv, marked_any = _graph_marker_first_tensor(v, name)
            out.append(vv)
        out_t = tuple(out)
        # namedtuple support
        if hasattr(obj, "_fields"):
            return obj.__class__(*out_t), marked_any
        return out_t, marked_any
    if isinstance(obj, list):
        out = []
        marked_any = False
        for v in obj:
            if marked_any:
                out.append(v)
                continue
            vv, marked_any = _graph_marker_first_tensor(v, name)
            out.append(vv)
        return out, marked_any
    if isinstance(obj, dict):
        out = {}
        marked_any = False
        for k, v in obj.items():
            if marked_any:
                out[k] = v
                continue
            vv, marked_any = _graph_marker_first_tensor(v, name)
            out[k] = vv
        return out, marked_any
    return obj, False


def _decorate_mark_trace_torch_compile(func: Callable, prefix: str | None = None):
    if getattr(func, "__mark_trace_wrapped__", False):
        return func

    from atom.utils.graph_marker import is_graph_marker_enabled

    owner_name = func.__qualname__.split(".")[0]
    try:
        unwrapped = inspect.unwrap(func)
        params = list(inspect.signature(unwrapped).parameters.values())
        skip_first_arg = bool(params) and params[0].name in {"self", "cls"}
    except (TypeError, ValueError):
        skip_first_arg = False

    @wraps(func)
    def wrapped(*args, **kwargs):
        # When mark-trace is disabled, bypass all wrapping logic entirely.
        if not is_graph_marker_enabled():
            return func(*args, **kwargs)

        marker_prefix = str(prefix) if prefix is not None else owner_name
        start_idx = 0
        if skip_first_arg and args:
            if prefix is None:
                marker_prefix = getattr(args[0], "prefix", owner_name)
            else:
                marker_prefix = str(prefix)
            start_idx = 1
        if prefix is None:
            runtime_prefix = kwargs.get("prefix")
            if isinstance(runtime_prefix, str) and runtime_prefix:
                marker_prefix = runtime_prefix

        # Mark only the first tensor across args/kwargs, keeping names stable.
        args_l = list(args)
        marked = False
        for i in range(start_idx, len(args_l)):
            if marked:
                break
            aa, marked = _graph_marker_first_tensor(args_l[i], f"{marker_prefix}_start")
            args_l[i] = aa
        if not marked:
            for k, v in list(kwargs.items()):
                if marked:
                    break
                vv, marked = _graph_marker_first_tensor(v, f"{marker_prefix}_start")
                kwargs[k] = vv

        y = func(*tuple(args_l), **kwargs)
        yy, _ = _graph_marker_first_tensor(y, f"{marker_prefix}_end")
        return yy

    wrapped.__mark_trace_wrapped__ = True
    return wrapped


def _is_torch_compiling() -> bool:
    try:
        compiler = getattr(torch, "compiler", None)
        if compiler is not None and bool(compiler.is_compiling()):
            return True
    except Exception:
        pass
    try:
        return bool(torch._dynamo.is_compiling())
    except Exception:
        return False


def _decorate_mark_trace_auto(func: Callable, prefix: str | None = None):
    compiled_wrapped = _decorate_mark_trace_torch_compile(func, prefix)
    record_wrapped = _decorate_record_function(func, prefix)

    @wraps(func)
    def wrapped(*args, **kwargs):
        if _is_torch_compiling():
            return compiled_wrapped(*args, **kwargs)
        return record_wrapped(*args, **kwargs)

    wrapped.__mark_trace_wrapped__ = True
    return wrapped


# Overloads preserve the decorated callable's signature for pyright.
# Without them, `@mark_trace` instances were inferred as plain `Callable`,
# and class instances whose `__call__` was wrapped (DualRMSNorm, LinearBase,
# ...) were flagged as "not callable" at the call site.
@_overload
def mark_trace(func: Callable[_P, _R], /) -> Callable[_P, _R]: ...
@_overload
def mark_trace(
    *,
    torch_compile: bool | Literal["auto"] = ...,
    prefix: str | None = ...,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]: ...
def mark_trace(
    func: Callable | None = None,
    *,
    torch_compile: bool | Literal["auto"] = "auto",
    prefix: str | None = None,
):
    """
    Unified trace decorator.

    - torch_compile=True: original graph_marker-based mark_trace behavior.
    - torch_compile=False: record_function behavior.
    - torch_compile="auto": graph_marker while Dynamo is compiling, otherwise
      record_function.
    """

    def _decorate(target: Callable):
        if torch_compile == "auto":
            return _decorate_mark_trace_auto(target, prefix)
        if torch_compile:
            return _decorate_mark_trace_torch_compile(target, prefix)
        return _decorate_record_function(target, prefix)

    # Support both @mark_trace and @mark_trace(...)
    if func is not None:
        return _decorate(func)
    return _decorate


# We remove it from utils/__init__.py to avoid circular import
def start_monitoring_torch_compile(vllm_config: Config):
    global torch_compile_start_time
    torch_compile_start_time = time.time()

    compilation_config: CompilationConfig = vllm_config.compilation_config
    if (
        compilation_config.level == CompilationLevel.PIECEWISE
        and compilation_config.debug_dump_path
    ):
        # Optional: `depyf` is not declared as a dependency and is absent from
        # some environments. Missing it used to surface as
        # `InternalTorchDynamoError: ModuleNotFoundError: No module named
        # 'depyf'` raised from inside the Dynamo compile of the model forward,
        # which reads as a compilation bug and kills warmup before the first
        # request. Degrade to "no dump" instead: the dump is a debugging aid,
        # and nothing downstream reads it.
        try:
            import depyf
        except ImportError:
            logging.getLogger("atom").warning(
                "debug_dump_path is set but `depyf` is not installed, so no "
                "computation graphs will be dumped. `pip install depyf` to "
                "enable them, or unset debug_dump_path to silence this."
            )
            return

        path = os.path.join(compilation_config.debug_dump_path, "rank_0")
        # f"rank_{vllm_config.parallel_config.rank}")
        global context_manager
        context_manager = depyf.prepare_debug(path)
        context_manager.__enter__()


def end_monitoring_torch_compile(vllm_config: Config):
    compilation_config: CompilationConfig = vllm_config.compilation_config
    if compilation_config.level == CompilationLevel.PIECEWISE:
        global context_manager
        if context_manager is not None:
            context_manager.__exit__(None, None, None)
            context_manager = None


def init_backend(config: Config):
    from .backends import VllmBackend

    return VllmBackend(config)


class TorchCompileWrapperWithCustomDispatcher:
    """
    A wrapper class for torch.compile, with a custom dispatch logic.
    Subclasses should:
    1. Implement the forward method
    2. Implement the dispatch logic in the __call__ method
        It can use `self.compiled_codes` to access the compiled bytecode,
        and `with self.dispatch_to_code(index):` to dispatch to
        the compiled code.
    3. Implement the `__init__` method to determine how to call
        `torch.compile` over the forward method.
    """

    def __init__(
        self,
        vllm_config: Config,
        compiled_callable: Callable | None = None,
        compilation_level: int = 0,
    ):
        self.vllm_config = vllm_config

        if compiled_callable is None:
            # default compilation settings
            # compiling the forward method
            options = None
            backend = init_backend(vllm_config)
            compiled_callable = torch.compile(
                self.forward,
                # fullgraph=True,
                backend=backend,
                # dynamic=True,
                options=options,
            )

        self.compiled_callable = compiled_callable
        self.original_code_object = self.__class__.forward.__code__
        self.compiled_codes: list[CodeType] = []
        torch._dynamo.convert_frame.register_bytecode_hook(self.bytecode_hook)

        # read the env var to determine whether to use the custom dispatcher
        # subclasses can use this to switch between the custom dispatcher
        # and the default Dynamo guard mechanism.
        self.use_custom_dispatcher: bool = (
            compilation_level >= CompilationLevel.DYNAMO_ONCE
        )

    def __call__(self, *args, **kwargs):
        """Implement the dispatch logic here, beyond the torch.compile level.
        NOTE: this function can have additional arguments beyond the forward
         method, for directly dispatching to the compiled code.
        """
        # print('compiled_callable=====================')
        return self.compiled_callable(*args, **kwargs)

    @abstractmethod
    def forward(self, *args, **kwargs): ...

    def bytecode_hook(self, old_code: CodeType, new_code: CodeType):
        """Hook to save the compiled bytecode for direct execution."""
        if old_code is not self.original_code_object:
            return
        # code borrowed from https://github.com/thuml/depyf/blob/f4ad79fadee27ea113b4c75202db1eb1a11c0dbc/depyf/explain/enable_debugging.py#L25
        frame = sys._getframe()
        while frame and frame.f_back:
            frame = frame.f_back
            code_name = frame.f_code.co_name
            file_name = frame.f_code.co_filename.split(os.path.sep)[-1]
            if code_name == "_compile" and file_name == "convert_frame.py":
                break
        frame = frame.f_locals["frame"]
        assert frame.f_code == old_code

        if frame.f_locals["self"] is not self:
            return
        # print("new_code", new_code)
        self.compiled_codes.append(new_code)
        debug_dump_dir = self.vllm_config.compilation_config.debug_dump_path
        if isinstance(debug_dump_dir, str) and debug_dump_dir != "":
            # rank = self.vllm_config.parallel_config.rank
            rank = 0
            decompiled_file = os.path.join(
                debug_dump_dir, f"rank_{rank}", "transformed_code.py"
            )
            if not os.path.exists(decompiled_file):
                try:
                    # usually the decompilation will succeed for most models,
                    # as we guarantee a full-graph compilation in Dynamo.
                    # but there's no 100% guarantee, since decompliation is
                    # not a reversible process.
                    import depyf

                    src = depyf.decompile(new_code)

                    with open(decompiled_file, "w") as f:
                        f.write(src)
                except Exception:
                    pass

        if (
            self.vllm_config.compilation_config.use_cudagraph
            and "update" in new_code.co_names
        ):
            # The decompiled source is an AID to this error, not the error.
            # `depyf` is optional and absent in some environments, and letting
            # its ImportError escape here replaces a precise diagnosis
            # ("something mutates a buffer during forward") with
            # "No module named 'depyf'", which points at the wrong problem
            # entirely. Raise the real error either way.
            try:
                import depyf

                clue = (
                    " The following code contains clues about which buffer is "
                    "being modified (please search for the usage of the "
                    "function `update`):\n" + depyf.decompile(new_code)
                )
            except Exception:  # noqa: BLE001 - diagnosis must not mask the error
                clue = (
                    " Install `depyf` to have the offending code decompiled "
                    "and shown here."
                )
            msg = (
                "Assigning / modifying buffers of nn.Module during forward pass is not allowed when using cudagraph inside the compiler because it will cause silent errors. Please use eager mode or fix the code."
                + clue
            )
            raise RuntimeError(msg)

    @contextmanager
    def dispatch_to_code(self, index: int):
        """Context manager to dispatch to the compiled code.
        Why does this work? Because Dynamo guarantees that the compiled
        bytecode has exactly the same arguments, cell variables, and free
        variables as the original code. Therefore we can directly switch
        the code object in the function and call it.

        See https://dev-discuss.pytorch.org/t/what-is-the-relationship-requirement-among-original-bytecode-transformed-bytecode-and-bytecode-returned-by-hooks-in-dynamo/1693/7 for more details.
        """
        self.__class__.forward.__code__ = self.compiled_codes[index]
        yield
        self.__class__.forward.__code__ = self.original_code_object


def support_torch_compile(
    cls: _T | None = None,
    *,
    dynamic_arg_dims: dict[str, int | list[int]] | None = None,
) -> Callable[[_T], _T] | _T:
    def cls_decorator_helper(cls: _T) -> _T:
        # helper to pass `dynamic_arg_dims`` to `_support_torch_compile``
        # to avoid too much indentation for `_support_torch_compile``
        if not hasattr(cls, "forward"):
            raise TypeError("decorated class should have a forward method.")
        sig = inspect.signature(cls.forward)
        inferred_dynamic_arg_dims = dynamic_arg_dims
        if inferred_dynamic_arg_dims is None:
            inferred_dynamic_arg_dims = {}
            for k, v in sig.parameters.items():
                if v.annotation in [
                    torch.Tensor,
                    Optional[torch.Tensor],
                ]:
                    inferred_dynamic_arg_dims[k] = 0

        if len(inferred_dynamic_arg_dims) == 0:
            raise ValueError(
                "No dynamic dimensions found in the forward method of "
                f"{cls}. Please provide dynamic_arg_dims explicitly."
            )

        for k in inferred_dynamic_arg_dims:
            if k not in sig.parameters:
                raise ValueError(
                    f"Argument {k} not found in the forward method of {cls}"
                )
        return _support_torch_compile(cls, inferred_dynamic_arg_dims)

    if cls is not None:
        # use `support_torch_compile` as a decorator without arguments
        assert isinstance(cls, type)
        return cls_decorator_helper(cls)

    return cls_decorator_helper


def _support_torch_compile(
    cls: _T,
    dynamic_arg_dims: dict[str, int | list[int]],
) -> _T:
    """
    A decorator to add support for compiling the forward method of a class.
    """
    if TorchCompileWrapperWithCustomDispatcher in cls.__bases__:
        # support decorating multiple times
        return cls
    # print("_support_torch_compile")
    # take care of method resolution order
    # make sure super().__init__ is called on the base class
    #  other than TorchCompileWrapperWithCustomDispatcher
    cls.__bases__ = cls.__bases__ + (TorchCompileWrapperWithCustomDispatcher,)

    old_init = cls.__init__
    # A model's step its compiled code does not serve runs the eager forward:
    # ``runs_eager(self, *args, **kwargs) -> bool``, asked once per call, only by a
    # model that defines it (MiniMax-M3: a captured decode step of its QKV chain).
    runs_eager = getattr(cls, "runs_eager", None)

    def __init__(self, atom_config: Config, **kwargs):
        old_init(self, atom_config=atom_config, **kwargs)
        self.atom_config = atom_config
        # for CompilationLevel.DYNAMO_AS_IS , the upper level model runner
        # will handle the compilation, so we don't need to do anything here.
        self.do_not_compile = atom_config.compilation_config.level in [
            CompilationLevel.NO_COMPILATION,
            CompilationLevel.DYNAMO_AS_IS,
        ]
        # print("self.do_not_compile",self.do_not_compile)
        if self.do_not_compile:
            return

        TorchCompileWrapperWithCustomDispatcher.__init__(
            self,
            vllm_config=atom_config,
            compilation_level=atom_config.compilation_config.level,
        )

    cls.__init__ = __init__

    def __call__(self, *args, **kwargs):
        # torch.compiler.is_compiling() means we are inside the compilation
        # e.g. TPU has the compilation logic in model runner, so we don't
        # need to compile the model inside.
        if (
            self.do_not_compile
            or torch.compiler.is_compiling()
            or (runs_eager is not None and runs_eager(self, *args, **kwargs))
        ):
            return self.forward(*args, **kwargs)

        # print("self.compiled_codes", self.compiled_codes)
        # the first compilation needs to have dynamic shapes marked
        if len(self.compiled_codes) < 1:
            sig = inspect.signature(self.__class__.forward)
            bound_args = sig.bind(self, *args, **kwargs)
            bound_args.apply_defaults()
            for k, dims in dynamic_arg_dims.items():
                arg = bound_args.arguments.get(k)
                if arg is not None:
                    dims = [dims] if isinstance(dims, int) else dims
                    if isinstance(arg, torch.Tensor):
                        # In case dims is specified with negative indexing
                        dims = [arg.ndim + dim if dim < 0 else dim for dim in dims]
                        # print(arg.shape)
                        # print(f"torch._dynamo.mark_dynamic({arg, dims})")
                        torch._dynamo.mark_dynamic(arg, dims)
                    else:
                        raise ValueError(
                            "Unsupported dynamic dimensions"
                            f" {dims} for argument {k} with type {type(arg)}."
                        )
            # PP non-first stages receive activations inside an
            # IntermediateTensors container, so the Tensor-typed arg inference
            # above never marks them; mark the token dim of each contained
            # tensor here so inductor keeps the general-shape graph dynamic.
            for arg in bound_args.arguments.values():
                if isinstance(arg, IntermediateTensors):
                    for t in arg.tensors.values():
                        if isinstance(t, torch.Tensor):
                            torch._dynamo.mark_dynamic(t, 0)
            # here, it is the starting point of the `torch.compile` process
            start_monitoring_torch_compile(self.atom_config)
            # print("Start compiling function %s",
            #              self.original_code_object)

        # if we don't use custom dispatcher, we can directly call the
        # compiled function and let torch.compile handle the dispatching,
        # with the overhead of guard evaluation and recompilation.
        if len(self.compiled_codes) < 1 or not self.use_custom_dispatcher:
            # it seems Dynamo reuse the compilation across instances,
            # while we need to make sure the compiled code is not reused.
            # we need to control all the compilation of the model.
            torch._dynamo.eval_frame.remove_from_cache(self.original_code_object)

            # collect all relevant files traced by Dynamo,
            # so that the compilation cache can trigger re-compilation
            # properly when any of these files change.

            # 1. the file containing the top-level forward function
            self.vllm_config.compilation_config.traced_files.add(
                self.original_code_object.co_filename
            )

            # 2. every time Dynamo sees a function call, it will inline
            # the function by calling InliningInstructionTranslator.inline_call
            # we hijack this function to know all the functions called
            # during Dynamo tracing, and their corresponding files
            inline_call = InliningInstructionTranslator.inline_call

            def patched_inline_call(
                parent, func, args, kwargs, *inline_args, **inline_kwargs
            ):
                code = func.get_code()
                self.vllm_config.compilation_config.traced_files.add(code.co_filename)
                return inline_call(
                    parent, func, args, kwargs, *inline_args, **inline_kwargs
                )

            with patch.object(
                InliningInstructionTranslator, "inline_call", patched_inline_call
            ):
                # print("self.compiled_callable to call torch compile")
                output = self.compiled_callable(*args, **kwargs)
            return output

        # usually, capturing the model once is enough, and then we can
        # dispatch to the compiled code directly, without going through
        # the Dynamo guard mechanism.
        with self.dispatch_to_code(0):
            model_output = self.forward(*args, **kwargs)
            return model_output

    cls.__call__ = __call__
    return cls
