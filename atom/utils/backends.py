# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
import dataclasses
import logging
import os
import pprint
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from typing import Any

import torch
from torch import fx
from torch._dispatch.python import enable_python_dispatcher

from atom.config import CompilationConfig, Config, CUDAGraphMode
from atom.utils import (
    compilation_counter,
    is_torch_equal_or_newer,
)

from .compiler_inferface import (
    CompilerInterface,
    InductorAdaptor,
    InductorStandaloneAdaptor,
)

logger = logging.getLogger("atom")


def make_compiler(compilation_config: CompilationConfig) -> CompilerInterface:
    # return InductorAdaptor()
    if compilation_config.use_inductor:
        if is_torch_equal_or_newer("2.8.0.dev"):
            logger.debug("Using InductorStandaloneAdaptor")
            return InductorStandaloneAdaptor()
        else:
            logger.debug("Using InductorAdaptor")
            return InductorAdaptor()
    # else:
    #     logger.info("Using EagerAdaptor")
    #     return EagerAdaptor()


class CompilerManager:
    """
    A manager to manage the compilation process, including
    caching the compiled graph, loading the compiled graph,
    and compiling the graph.

    The cache is a dict mapping
    `(runtime_shape, graph_index, backend_name)`
    to `any_data` returned from the compiler.

    When serializing the cache, we save it to a Python file
    for readability. We don't use json here because json doesn't
    support int as key.
    """

    def __init__(self, compilation_config: CompilationConfig):
        self.cache: dict[tuple[int | None, int, str], Any] = {}
        self.is_cache_updated = False
        self.compilation_config = compilation_config
        self.compiler = make_compiler(compilation_config)

    def compute_hash(self, vllm_config: Config) -> str:
        return self.compiler.compute_hash(vllm_config)

    def initialize_cache(
        self, cache_dir: str, disable_cache: bool = False, prefix: str = ""
    ):
        """
        Initialize the cache directory for the compiler.

        The organization of the cache directory is as follows:
        cache_dir=/path/to/hash_str/rank_i_j/prefix/
        inside cache_dir, there will be:
        - vllm_compile_cache.py
        - computation_graph.py
        - transformed_code.py

        for multiple prefixes, they can share the same
        base cache dir of /path/to/hash_str/rank_i_j/ ,
        to store some common compilation artifacts.
        """

        self.disable_cache = disable_cache
        self.cache_dir = cache_dir
        self.cache_file_path = os.path.join(cache_dir, "vllm_compile_cache.py")

        if not disable_cache and os.path.exists(self.cache_file_path):
            # load the cache from the file
            with open(self.cache_file_path) as f:
                # we use ast.literal_eval to parse the data
                # because it is a safe way to parse Python literals.
                # do not use eval(), it is unsafe.
                self.cache = ast.literal_eval(f.read())

        self.compiler.initialize_cache(
            cache_dir=cache_dir, disable_cache=disable_cache, prefix=prefix
        )

    def save_to_file(self):
        if self.disable_cache or not self.is_cache_updated:
            return
        printer = pprint.PrettyPrinter(indent=4)
        data = printer.pformat(self.cache)
        with open(self.cache_file_path, "w") as f:
            f.write(data)

    def load(
        self,
        graph: fx.GraphModule,
        example_inputs: list[Any],
        graph_index: int,
        runtime_shape: int | None = None,
    ) -> Callable | None:
        if (runtime_shape, graph_index, self.compiler.name) not in self.cache:
            return None
        handle = self.cache[(runtime_shape, graph_index, self.compiler.name)]
        compiled_graph = self.compiler.load(
            handle, graph, example_inputs, graph_index, runtime_shape
        )
        if runtime_shape is None:
            logger.debug(
                "Directly load the %s-th graph for dynamic shape from %s via handle %s",
                graph_index,
                self.compiler.name,
                handle,
            )
        else:
            logger.debug(
                "Directly load the %s-th graph for shape %s from %s via handle %s",
                graph_index,
                runtime_shape,
                self.compiler.name,
                handle,
            )
        return compiled_graph

    def compile(
        self,
        graph: fx.GraphModule,
        example_inputs,
        additional_inductor_config,
        compilation_config: CompilationConfig,
        graph_index: int = 0,
        num_graphs: int = 1,
        runtime_shape: int | None = None,
    ) -> Any:
        # print("runtime_shape", runtime_shape)
        if graph_index == 0:
            # before compiling the first graph, record the start time
            global compilation_start_time
            compilation_start_time = time.time()

        compilation_counter.num_backend_compilations += 1

        compiled_graph = None

        # try to load from the cache
        compiled_graph = self.load(graph, example_inputs, graph_index, runtime_shape)
        if compiled_graph is not None:
            if graph_index == num_graphs - 1:
                # after loading the last graph for this shape, record the time.
                # there can be multiple graphs due to piecewise compilation.
                now = time.time()
                elapsed = now - compilation_start_time
                if runtime_shape is None:
                    logger.info(
                        "Directly load the compiled graph(s) for dynamic shape "
                        "from the cache, took %.3f s",
                        elapsed,
                    )
                else:
                    logger.info(
                        "Directly load the compiled graph(s) for shape %s "
                        "from the cache, took %.3f s",
                        str(runtime_shape),
                        elapsed,
                    )
            return compiled_graph

        # no compiler cached the graph, or the cache is disabled,
        # we need to compile it
        if isinstance(self.compiler, InductorAdaptor):
            # Let compile_fx generate a key for us
            maybe_key = None
        else:
            maybe_key = f"artifact_shape_{runtime_shape}_subgraph_{graph_index}"
        compiled_graph, handle = self.compiler.compile(
            graph, example_inputs, additional_inductor_config, runtime_shape, maybe_key
        )

        assert compiled_graph is not None, "Failed to compile the graph"

        # store the artifact in the cache
        if handle is not None:
            self.cache[(runtime_shape, graph_index, self.compiler.name)] = handle
            compilation_counter.num_cache_entries_updated += 1
            self.is_cache_updated = True
            if graph_index == 0:
                # adds some info logging for the first graph
                if runtime_shape is None:
                    logger.info("Cache the graph for dynamic shape for later use")
                else:
                    logger.info(
                        "Cache the graph of shape %s for later use", str(runtime_shape)
                    )
            if runtime_shape is None:
                logger.debug(
                    "Store the %s-th graph for dynamic shape from %s via handle %s",
                    graph_index,
                    self.compiler.name,
                    handle,
                )
            else:
                logger.debug(
                    "Store the %s-th graph for shape %s from %s via handle %s",
                    graph_index,
                    runtime_shape,
                    self.compiler.name,
                    handle,
                )

        # When mark-trace is enabled, post-processing may rewrite generated
        # artifact sources. Force reloading from cache artifact so the current
        # process uses the rewritten artifact immediately.
        try:
            from atom.utils.graph_marker import is_graph_marker_enabled

            force_reload = is_graph_marker_enabled()
        except Exception:
            force_reload = False
        if force_reload and handle is not None and not self.disable_cache:
            try:
                reloaded_graph = self.load(
                    graph, example_inputs, graph_index, runtime_shape
                )
                if reloaded_graph is not None:
                    compiled_graph = reloaded_graph
                    logger.info(
                        "Force reloaded compiled graph from cache artifact "
                        "(graph_index=%s, runtime_shape=%s).",
                        graph_index,
                        runtime_shape,
                    )
            except Exception:
                logger.exception(
                    "Failed to force reload compiled graph from cache artifact; "
                    "falling back to in-memory compiled callable."
                )

        # after compiling the last graph, record the end time
        if graph_index == num_graphs - 1:
            now = time.time()
            elapsed = now - compilation_start_time
            compilation_config.compilation_time += elapsed
            if runtime_shape is None:
                logger.info("Compiling a graph for dynamic shape takes %.2f s", elapsed)
            else:
                logger.info(
                    "Compiling a graph for shape %s takes %.2f s",
                    runtime_shape,
                    elapsed,
                )

        return compiled_graph


@dataclasses.dataclass
class SplitItem:
    submod_name: str
    graph_id: int
    is_splitting_graph: bool
    graph: fx.GraphModule


# used to judge whether the node should be split or not
def _split_judge_func(node: fx.Node) -> bool:
    # ATOM use mark_spliting_op to mark the attn as splitting op
    if node.op == "call_function" and (
        hasattr(node.target, "spliting_op") and (node.target.spliting_op)
    ):
        return True

    return False


def split_graph(
    graph: fx.GraphModule, ops: list[str]
) -> tuple[fx.GraphModule, list[SplitItem]]:
    # split graph by ops
    subgraph_id = 0
    node_to_subgraph_id = {}
    split_op_graphs = []
    for node in graph.graph.nodes:
        if node.op in ("output", "placeholder"):
            continue
        if _split_judge_func(node):
            subgraph_id += 1
            node_to_subgraph_id[node] = subgraph_id
            split_op_graphs.append(subgraph_id)
            subgraph_id += 1
        else:
            node_to_subgraph_id[node] = subgraph_id

    # `keep_original_order` is important!
    # otherwise pytorch might reorder the nodes and
    # the semantics of the graph will change when we
    # have mutations in the graph
    split_gm = torch.fx.passes.split_module.split_module(
        graph, None, lambda node: node_to_subgraph_id[node], keep_original_order=True
    )

    outputs = []

    names = [name for (name, module) in split_gm.named_modules()]

    for name in names:
        if "." in name or name == "":
            # recursive child module or the root module
            continue

        module = getattr(split_gm, name)

        graph_id = int(name.replace("submod_", ""))
        outputs.append(SplitItem(name, graph_id, (graph_id in split_op_graphs), module))

    # sort by integer graph_id, rather than string name
    outputs.sort(key=lambda x: x.graph_id)

    return split_gm, outputs


compilation_start_time = 0.0


class PiecewiseCompileInterpreter(torch.fx.Interpreter):
    """Code adapted from `torch.fx.passes.shape_prop.ShapeProp`.
    It runs the given graph with fake inputs, and compile some
    submodules specified by `compile_submod_names` with the given
    compilation configs.

    NOTE: the order in `compile_submod_names` matters, because
    it will be used to determine the order of the compiled piecewise
    graphs. The first graph will handle logging, and the last graph
    has some special cudagraph output handling.
    """

    def __init__(
        self,
        module: torch.fx.GraphModule,
        compile_submod_names: list[str],
        vllm_config: Config,
        vllm_backend: "VllmBackend",
    ):
        super().__init__(module)
        from torch._guards import detect_fake_mode

        self.fake_mode = detect_fake_mode()
        self.compile_submod_names = compile_submod_names
        self.compilation_config = vllm_config.compilation_config
        self.vllm_config = vllm_config
        self.vllm_backend = vllm_backend
        # When True, it annoyingly dumps the torch.fx.Graph on errors.
        self.extra_traceback = False

    def run(self, *args):
        fake_args = [
            self.fake_mode.from_tensor(t) if isinstance(t, torch.Tensor) else t
            for t in args
        ]
        with self.fake_mode, enable_python_dispatcher():
            return super().run(*fake_args)

    def call_module(
        self,
        target: torch.fx.node.Target,
        args: tuple[torch.fx.node.Argument, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        assert isinstance(target, str)
        output = super().call_module(target, args, kwargs)

        if target in self.compile_submod_names:
            index = self.compile_submod_names.index(target)
            submod = self.fetch_attr(target)
            sym_shape_indices = [
                i for i, x in enumerate(args) if isinstance(x, torch.SymInt)
            ]
            global compilation_start_time
            compiled_graph_for_dynamic_shape = (
                self.vllm_backend.compiler_manager.compile(
                    submod,
                    args,
                    self.compilation_config.inductor_compile_config,
                    self.compilation_config,
                    graph_index=index,
                    num_graphs=len(self.compile_submod_names),
                    runtime_shape=None,
                )
            )
            # Lazy import here to avoid circular import
            from .cuda_piecewise_backend import PiecewiseBackend

            piecewise_backend = PiecewiseBackend(
                submod,
                self.vllm_config,
                index,
                len(self.compile_submod_names),
                sym_shape_indices,
                compiled_graph_for_dynamic_shape,
                self.vllm_backend,
            )

            # A compiled piece is graphed with the rest of the forward: a
            # `TokenGraph` records it inline, breaking only where a split op
            # calls an `eager_region`.
            self.module.__dict__[target] = piecewise_backend

            compilation_counter.num_piecewise_capturable_graphs_seen += 1

        return output


# the tag for the part of model being compiled,
# e.g. backbone/eagle_head
model_tag: str = "backbone"


@contextmanager
def set_model_tag(tag: str):
    """Context manager to set the model tag."""
    global model_tag
    assert (
        tag != model_tag
    ), f"Model tag {tag} is the same as the current tag {model_tag}."
    old_tag = model_tag
    model_tag = tag
    try:
        yield
    finally:
        model_tag = old_tag


VLLM_CACHE_ROOT = os.path.expanduser("~/.cache/atom")
# Cache dirs `VllmBackend` derived from the config and the first graph's
# traced code, as opposed to one the user set (`_graph_tag`).
_DERIVED_CACHE_DIRS: set[str] = set()


def _hash_traced_files(files) -> str:
    """md5 over the paths and contents of the files Dynamo traced; the code
    factor of a graph's compile-cache key."""
    import hashlib

    content = []
    for filepath in files:
        content.append(filepath)
        if filepath.startswith("<"):
            # Not a file: the function was dynamically generated (exec()'s
            # "<string>") or lives in a frozen stdlib module ("<frozen os>",
            # "<frozen genericpath>", ...). We can't actually check these.
            continue
        with open(filepath) as f:
            content.append(f.read())
    return hashlib.md5("\n".join(content).encode(), usedforsecurity=False).hexdigest()


def _hash_traced_graph(graph: fx.GraphModule, example_inputs) -> str:
    """md5 over the graph Dynamo traced: its code, the dtype, shape, strides
    and device of its inputs and of its `get_attr` tensors; the graph factor
    of its compile-cache key.

    The traced graph is the result of everything that shaped it, so this
    covers what no list of factors does: an environment flag read while the
    model was built or traced, by ATOM or by AITER, changes the code or an
    input, and the artifact compiled for one graph is never loaded for
    another. An input is described by the value Dynamo traced it as (its
    placeholder's ``example_value`` / ``val``), so a dynamic dim hashes as its
    symbol, not the size the first call happened to have; an input without
    one falls back to its example input.

    A user Triton kernel launched in traced code appears in the code only as
    two indexes into torch's kernel side table, numbered in the order this
    process met the kernels. The kernel and its constant arguments are hashed
    from that table instead (a flag that changes only a constexpr, ``num_warps``
    or a scalar of such a launch keys a graph of its own), and the indexes are
    left out of the code, so the same graph keys alike in every process.
    """
    import hashlib
    import operator
    import re

    from torch._higher_order_ops.triton_kernel_wrap import (
        kernel_side_table,
        triton_kernel_wrapper_functional,
        triton_kernel_wrapper_mutation,
    )

    def describe(value):
        if isinstance(value, torch.Tensor):
            return (value.dtype, tuple(value.shape), value.stride(), value.device.type)
        return value

    content = [re.sub(r"\b(kernel_idx|constant_args_idx) = \d+", r"\1 = _", graph.code)]
    placeholders = [n for n in graph.graph.nodes if n.op == "placeholder"]
    for i, node in enumerate(placeholders):
        value = node.meta.get("example_value", node.meta.get("val"))
        if value is None and i < len(example_inputs):
            value = example_inputs[i]
        content.append(f"{node.name}: {describe(value)}")
    for node in graph.graph.nodes:
        if node.op == "get_attr":
            value = operator.attrgetter(node.target)(graph)
            content.append(f"{node.target}: {describe(value)}")
        elif node.op == "call_function" and node.target in (
            triton_kernel_wrapper_mutation,
            triton_kernel_wrapper_functional,
        ):
            fn = kernel_side_table.get_kernel(node.kwargs["kernel_idx"])
            while hasattr(fn, "fn"):  # an Autotuner wraps a JITFunction wraps fn
                fn = fn.fn
            args = kernel_side_table.get_constant_args(node.kwargs["constant_args_idx"])
            content.append(
                f"{node.name}: {getattr(fn, '__module__', '')}."
                f"{getattr(fn, '__qualname__', repr(fn))} "
                f"{sorted(args.items(), key=lambda kv: kv[0])!r}"
            )
    return hashlib.md5("\n".join(content).encode(), usedforsecurity=False).hexdigest()


class VllmBackend:
    """The compilation backend for `torch.compile` with vLLM.
    It is used for compilation level of `CompilationLevel.PIECEWISE`,
    where we customize the compilation.

    The major work of this backend is to split the graph into
    piecewise graphs, and pass them to the piecewise backend.

    This backend also adds the PostGradPassManager to Inductor config,
    which handles the post-grad passes.
    """

    vllm_config: Config
    compilation_config: CompilationConfig
    _called: bool = False
    # the graph we compiled
    graph: fx.GraphModule
    # the stiching graph module for all the piecewise graphs
    split_gm: fx.GraphModule
    piecewise_graphs: list[SplitItem]
    returned_callable: Callable
    # Inductor passes to run on the graph pre-defunctionalization
    post_grad_passes: Sequence[Callable]
    sym_tensor_indices: list[int]
    input_buffers: list[torch.Tensor]
    compiler_manager: CompilerManager

    def __init__(
        self,
        vllm_config: Config,
        prefix: str = "",
    ):

        # if the model is initialized with a non-empty prefix,
        # then usually it's enough to use that prefix,
        # e.g. language_model, vision_model, etc.
        # when multiple parts are initialized as independent
        # models, we need to use the model_tag to distinguish
        # them, e.g. backbone (default), eagle_head, etc.
        self.prefix = prefix or model_tag

        # Passes to run on the graph post-grad.
        # self.post_grad_pass_manager = PostGradPassManager()

        self.sym_tensor_indices = []
        self.input_buffers = []

        self.vllm_config = vllm_config
        self.compilation_config = vllm_config.compilation_config

        self.compiler_manager: CompilerManager = CompilerManager(
            self.compilation_config
        )

        # `torch.compile` is JIT compiled, so we don't need to
        # do anything here

    # def configure_post_pass(self):
    #     config = self.compilation_config
    #     self.post_grad_pass_manager.configure(self.vllm_config)

    #     # Post-grad custom passes are run using the post_grad_custom_post_pass
    #     # hook. If a pass for that hook exists, add it to the pass manager.
    #     inductor_config = config.inductor_compile_config
    #     PASS_KEY = "post_grad_custom_post_pass"
    #     if PASS_KEY in inductor_config:
    #         # Config should automatically wrap all inductor passes
    #         if isinstance(inductor_config[PASS_KEY], PostGradPassManager):
    #             assert (inductor_config[PASS_KEY].uuid() ==
    #                     self.post_grad_pass_manager.uuid())
    #         else:
    #             assert isinstance(inductor_config[PASS_KEY], InductorPass)
    #             self.post_grad_pass_manager.add(inductor_config[PASS_KEY])
    #     inductor_config[PASS_KEY] = self.post_grad_pass_manager

    def _graph_tag(self) -> str:
        """This graph's cache subdirectory when another graph of the model
        derived the cache dir first.

        The derived dir hashes only the files the FIRST graph traced, after
        which `traced_files` is cleared. A later graph of the same model (the
        DSpark drafter, V4.1's late layers under bounded replay) would
        otherwise load a stale artifact after an edit to a file only it
        traces, so its own traced files key its subdirectory. A cache dir the
        user configured keeps the plain tag.
        """
        if self.compilation_config.cache_dir not in _DERIVED_CACHE_DIRS:
            return self.prefix
        files = sorted(self.compilation_config.traced_files)
        self.compilation_config.traced_files.clear()
        if not files:
            return self.prefix
        code = _hash_traced_files(files)[:10]
        return f"{self.prefix}-{code}"

    def __call__(self, graph: fx.GraphModule, example_inputs) -> Callable:

        vllm_config = self.vllm_config
        if not self.compilation_config.cache_dir:
            # no provided cache dir, generate one based on the known factors
            # that affects the compilation. if none of the factors change,
            # the cache dir will be the same so that we can reuse the compiled
            # graph.

            factors = []
            # 0. factors come from the env, for example, The values of
            # VLLM_PP_LAYER_PARTITION will affect the computation graph.
            # env_hash = envs.compute_hash()
            # factors.append(env_hash)

            # 1. factors come from the vllm_config (it mainly summarizes how the
            #    model is created)
            config_hash = vllm_config.compute_hash()
            factors.append(config_hash)

            # 2. factors come from the code files that are traced by Dynamo (
            #    it mainly summarizes how the model is used in forward pass)
            forward_code_files = sorted(self.compilation_config.traced_files)
            self.compilation_config.traced_files.clear()
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Traced files (to be considered for compilation cache):\n%s",
                    "\n".join(forward_code_files),
                )
            factors.append(_hash_traced_files(forward_code_files))

            # 3. compiler hash
            compiler_hash = self.compiler_manager.compute_hash(vllm_config)
            factors.append(compiler_hash)

            # combine all factors to generate the cache dir
            import hashlib

            hash_key = hashlib.md5(
                str(factors).encode(), usedforsecurity=False
            ).hexdigest()[:10]

            cache_dir = os.path.join(
                VLLM_CACHE_ROOT,
                "torch_compile_cache",
                hash_key,
                # "996ff366ca",
                # "e6292aa343",
            )
            self.compilation_config.cache_dir = cache_dir
            _DERIVED_CACHE_DIRS.add(cache_dir)
            graph_tag = self.prefix
        else:
            graph_tag = self._graph_tag()
        # Each graph's artifacts live under its own traced graph's hash: the
        # factors above key the directory, but a flag that changes the graph
        # without changing them (one the model reads from the environment)
        # would otherwise load the artifact compiled for the other graph.
        graph_tag = f"{graph_tag}-{_hash_traced_graph(graph, example_inputs)[:10]}"

        cache_dir = self.compilation_config.cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.compilation_config.cache_dir = cache_dir
        # rank = vllm_config.parallel_config.rank
        rank = torch.cuda.current_device()
        # dp_rank = vllm_config.parallel_config.data_parallel_rank
        local_cache_dir = os.path.join(cache_dir, f"rank_{rank}", graph_tag)
        os.makedirs(local_cache_dir, exist_ok=True)
        self.compilation_config.local_cache_dir = local_cache_dir

        disable_cache = False

        if disable_cache:
            logger.info("vLLM's torch.compile cache is disabled.")
        else:
            logger.info(
                "Using cache directory: %s for vLLM's torch.compile", local_cache_dir
            )

        self.compiler_manager.initialize_cache(
            local_cache_dir, disable_cache, graph_tag
        )

        # when dynamo calls the backend, it means the bytecode
        # transform and analysis are done
        compilation_counter.num_graphs_seen += 1
        from atom.utils.decorators import torch_compile_start_time

        dynamo_time = time.time() - torch_compile_start_time
        logger.info("Dynamo bytecode transform time: %.2f s", dynamo_time)
        self.compilation_config.compilation_time += dynamo_time

        # we control the compilation process, each instance can only be
        # called once
        assert not self._called, "VllmBackend can only be called once"

        self.graph = graph
        # self.configure_post_pass()

        self.split_gm, self.piecewise_graphs = split_graph(
            graph, self.compilation_config.splitting_ops
        )

        from torch._dynamo.utils import lazy_format_graph_code

        # depyf will hook lazy_format_graph_code and dump the graph
        # for debugging, no need to print the graph here
        lazy_format_graph_code("before split", self.graph)
        lazy_format_graph_code("after split", self.split_gm)

        compilation_counter.num_piecewise_graphs_seen += len(self.piecewise_graphs)
        submod_names_to_compile = [
            item.submod_name
            for item in self.piecewise_graphs
            if not item.is_splitting_graph
        ]

        # propagate the split graph to the piecewise backend,
        # compile submodules with symbolic shapes
        PiecewiseCompileInterpreter(
            self.split_gm, submod_names_to_compile, self.vllm_config, self
        ).run(*example_inputs)

        graph_path = os.path.join(local_cache_dir, "computation_graph.py")
        if not os.path.exists(graph_path):
            # code adapted from https://github.com/thuml/depyf/blob/dab831108a752d1facc00acdd6d4243891845c37/depyf/explain/patched_lazy_format_graph_code.py#L30
            # use `print_readable` because it can include submodules
            src = (
                "from __future__ import annotations\nimport torch\n"
                + self.split_gm.print_readable(print_output=False)
            )
            src = src.replace("<lambda>", "GraphModule")
            with open(graph_path, "w") as f:
                f.write(src)

            logger.info("Computation graph saved to %s", graph_path)

        self._called = True

        if (
            self.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
            or not self.compilation_config.cudagraph_copy_inputs
        ):
            return self.split_gm

        # if we need to copy input buffers for cudagraph
        from torch._guards import detect_fake_mode

        fake_mode = detect_fake_mode()
        fake_args = [
            fake_mode.from_tensor(t) if isinstance(t, torch.Tensor) else t
            for t in example_inputs
        ]

        # index of tensors that have symbolic shapes (batch size)
        # for weights and static buffers, they will have concrete shapes.
        # symbolic shape only happens for input tensors.
        from torch.fx.experimental.symbolic_shapes import is_symbolic

        self.sym_tensor_indices = [
            i
            for i, x in enumerate(fake_args)
            if isinstance(x, torch._subclasses.fake_tensor.FakeTensor)
            and any(is_symbolic(d) for d in x.size())
        ]

        # compiler managed cudagraph input buffers
        # we assume the first run with symbolic shapes
        # has the maximum size among all the tensors
        self.input_buffers = [
            example_inputs[x].clone() for x in self.sym_tensor_indices
        ]

        # this is the callable we return to Dynamo to run
        def copy_and_call(*args):
            list_args = list(args)
            for i, index in enumerate(self.sym_tensor_indices):
                runtime_tensor = list_args[index]
                runtime_shape = runtime_tensor.shape[0]
                static_tensor = self.input_buffers[i][:runtime_shape]

                # copy the tensor to the static buffer
                static_tensor.copy_(runtime_tensor)

                # replace the tensor in the list_args to the static buffer
                list_args[index] = static_tensor
            return self.split_gm(*list_args)

        return copy_and_call
