# Extensions

An extension is an out-of-tree Python package ATOM loads into its processes, the way
vLLM loads its general plugins. It is not a framework: it calls ATOM's own public
functions, each in the module that owns the thing it changes (a registry's
`register_*`, a hook list next to the code that runs it), and keeps its own
configuration (its own environment variable or file, read in `load()`). ATOM carries
none of it.

("Plugin" in ATOM already means ATOM running inside vLLM / SGLang: `atom/plugin/`,
`Config.plugin_config`, `ATOM_DISABLE_VLLM_PLUGIN`. Extensions are another thing.)

## Loading (`atom/extensions.py`)

```toml
[project.entry-points."atom.extensions"]
myextension = "mypackage.ext:load"
```

`load()` takes no argument and runs once per process.

`ATOM_EXTENSIONS` is an allow-list of entry point names, loaded in that order; `*` or
`all` loads every installed extension. Unset or empty loads nothing and does not scan
the installed packages. A named extension that is not installed, a name two packages
provide, and a `load` that raises refuse the start (`ExtensionLoadError`): processes
that run ATOM's `ModelRunner` (native LLM serving) never run without an extension that
was asked for.

`ATOM_EXTENSIONS` applies to processes that run ATOM's `ModelRunner` (**native LLM
serving**) only. It is **not** read by the diffusion server (`atom/diffusion/`, which
runs models through `PipelineRunner`) or in vLLM, SGLang, or RTP-LLM plugin mode
(`atom/plugin/`, where the model runs in the host framework's runner).

This differs from aiter's `AITER_PLUGINS`, which *disables* aiter's kernel plugins
when `0` (they are on by default). `ATOM_EXTENSIONS=0` names an extension called `0`
and refuses the start.

Processes are spawned and share only the environment, so each model runner loads the
extensions itself as the first statement of `ModelRunner.__init__` — **before** the
model is built and its weights loaded or mapped (so `register_*` calls take effect
before construction). Nothing else loads them: the API server's processes, the engine
core processes and a weight-cache daemon load none. An extension is controlled from
outside ATOM over HTTP, not through a route it adds to the server, and must be
installed on every node that runs a rank.

## Kernel modules (`atom/model_ops/ext_kernels.py`)

Some fused launches have their host hook in ATOM and their kernels in an extension: the
FlyDSL kernel modules and the launch wrappers the hook calls. The extension names each
module from `load()`:

```python
from atom.model_ops import ext_kernels

ext_kernels.register("minimax_m3.gfx1250.aq", "mypackage.gfx1250.aq")  # an importable module
```

A hook imports one with `ext_kernels.load(name)` where it would import an aiter file, and
declines on `ImportError` (no extension registered the name, or the module does not import
on this aiter): production's path runs. `ATOM_M3_CP_PA_EXCHANGE=1` and
`ATOM_M3_QKV_SCORE=1` ask for their modules, so these hooks raise instead. Nothing is
imported at registration. The names the
hooks ask for are listed in the module's docstring (MiniMax-M3's gfx1250 decode launches
and the DSpark draft launches). An extension that provides kernels sets a compile cache
factor (below) from a digest of their sources: they run inside traced and captured ops.

The optional `minimax_m3.gfx1250.sparse_pa` module supplies `pa_decode_m31` for
plan-free NVFP4 cluster decode. ATOM provides the same arguments, plan and scratch
as for aiter. An implementation must handle unsupported shapes by delegating to
aiter before launching any work. Without a registered, importable module ATOM
keeps aiter. Errors after dispatch propagate; a second launch is not attempted.

## aiter modules (`ext_kernels.aiter`, `take_aiter`, `bind_aiter`)

An extension may also carry an aiter module: its own build of a module the installed
aiter has in another version, or does not have. It registers the module under
`aiter.<module>` from `load()` and then binds, once, after its last `register` and before
it wraps any of ATOM's names:

```python
ext_kernels.register("aiter.ops.gemm_op_a8w8", "mypackage.aiter.ops.gemm_op_a8w8")
ext_kernels.bind_aiter(strict=True)
```

ATOM's modules reach aiter in two ways, and each then finds the extension's module:

- A use inside a function asks `ext_kernels.aiter("ops.shuffle")` where it would write
  `from aiter.ops.shuffle import ...`: the extension's module when one is registered, found
  once a process; the installed aiter's otherwise, the one `sys.modules` has at the call,
  as with the import (a test's stand-in there is the module found). A name that module
  lacks is an `AttributeError` where the import raised `ImportError`: a probe of a name
  catches both.
- A module that imports names from aiter as it is imported (before any extension is
  loaded) keeps that import and declares the names, in a statement of the module:
  `ext_kernels.take_aiter(globals(), "ops.gemm_op_a8w8", "gemm_a8w8", "name:local_name")`.
  `bind_aiter()` sets each declared name to the extension's object, and a module imported
  after it binds as it declares; a call through such a name costs what it did. A name
  whose import sits in a `try`, because the installed aiter may not have it, is declared
  the same way: until an extension provides it, using it raises an `ImportError` that
  names it. A value the module computes from such a name while it is imported (a probe of
  the op, a table of entries) is set by a function the module also hands to
  `ext_kernels.when_bound`, which runs it again at the bind.

Without an extension that registers aiter modules nothing changes: the imports are the
module's own and the declarations set nothing.

Only declared names are bound: a name a module imports from the same aiter module and
does not declare stays the installed aiter's object. `tests/test_ext_kernels_aiter.py`
holds every declaration to the module's own imports (the aiter module and the name it
names are the ones the module imports).

`bind_aiter(strict=True)` is for an extension that must not run on a mix of the two: a
registered module that does not import, a declared name nothing provides, and a declared
name a loaded ATOM module still holds as the installed aiter's object (it took the name
from the declaring module before the bind) are errors, at the bind or at the `aiter()`
call, where they are warnings otherwise. An extension's module that lacks a declared name
fails the bind either way. `ext_kernels.aiter_sources()` says where each module asked for
or declared came from (`extension <module>`, `aiter`, `missing`).

As for kernel modules, an extension that provides aiter modules sets a compile cache
factor (below) from a digest of their sources.

## Keys

The compile cache (`Config.compute_hash`) is keyed on an extension: it adds
`atom.extensions.compile_cache_key()`, the loaded extensions by name and version (an
extension's code may be traced), always, and the *factors* the extensions supplied. Without
either there is no entry, so the hash of a run without extensions is what it was.

The weight cache (`ATOM_PRELOAD`) is not keyed on extensions and a weight-cache daemon
loads none. `load()` runs before the model is built, and the daemon's structure check
(`atom/model_loader/weight_cache/client.py:_differs`) refuses a daemon whose module
types or parameter/buffer shapes and dtypes differ from the server's model. However,
ATOM does **not** check weight values or post-load weight processing, so an extension
that changes weight values or post-load weight transforms without changing structure
must **not** be run with `ATOM_PRELOAD` (see also `docs/weight_cache.md`, "What the
key does not see").

An extension whose own configuration (its env var or file, read in `load()`) changes
what ATOM compiles supplies a factor: `atom.extensions.set_compile_cache_factor(name,
digest)`, a digest of that configuration (a kernel backend, a graph shape, a decode path).

- Call it from `load()` and only there. The key is computed once and fixes the compile-cache
  directory too (artifacts are found by (shape, graph index) in it, not by the graph's
  content), so a factor that would change it afterwards raises `RuntimeError`.
