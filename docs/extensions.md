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

The optional `minimax_m3.gfx1250.wide_ar_rms` module serves the TP all-reduce + RMSNorm calls of 129 to
`ATOM_M3_WIDE_AR_MAX_ROWS` rows: `fused_ar_rms(x, residual, weight, eps, gemma_norm, mxfp8, sp=False)` returns
`(out, residual_out)`, or `(E4M3 out, residual_out, E8M0 scale)` with `mxfp8`, or None to decline. `sp=True` is
passed only for the sequence-parallel helpers' calls; an extension whose `fused_ar_rms` does not take it is
not asked for them.
A deferred MoE tail or a residual tap registered for `x` is the module's to take; a declined call leaves both to
aiter's entry, which ATOM then runs (`atom/model_ops/wide_ar_rms.py`).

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
