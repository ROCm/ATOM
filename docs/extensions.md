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
provide, and a `load` that raises refuse the start (`ExtensionLoadError`): native LLM
serving (`ModelRunner`) and vLLM, SGLang, and RTP-LLM plugin mode never run without an
extension that was asked for. `ATOM_EXTENSIONS` is **not** read by the diffusion server
(`atom/diffusion/`, which runs models through `PipelineRunner`).

This differs from aiter's `AITER_PLUGINS`, which *disables* aiter's kernel plugins
when `0` (they are on by default). `ATOM_EXTENSIONS=0` names an extension called `0`
and refuses the start.

Processes are spawned and share only the environment, so extensions are loaded before
model construction in every serving mode:

- **Native ATOM serving**: first statement of `ModelRunner.__init__` — **before** the
  model is built and its weights loaded or mapped (so `register_*` calls take effect
  before construction). Nothing else in native serving loads them: the API server's
  processes, the engine core processes and a weight-cache daemon load none.
- **Plugin mode** (`atom/plugin/`, with no modifications to host framework source):
  - **vLLM**: `atom/plugin/vllm/register.py::register_model` (`vllm.general_plugins`
    entry point: runs in the API server, model-inspection subprocess, EngineCore, and
    every worker before model build);
  - **SGLang**: `atom/plugin/sglang/register.py::register_plugin` and
    `atom/plugin/sglang/prepare.py::prepare_model`;
  - **RTP-LLM**: `atom/plugin/prepare.py::prepare_model`.
  - After weights load in vLLM, SGLang, and RTP-LLM plugin mode,
    `atom/plugin/prepare.py::load_and_install_model_in_plugin_mode` /
    `install_extension_model` runs any `mono_decode_installers[arch]` entry registered
    or replaced by an extension on the target model object that `forward()` calls
    (no-op when no extension is loaded, or when an architecture still points at ATOM's
    built-in native installer; draft-model wrappers skip it). In vLLM plugin mode, the
    loaded-weight record follows ``nn.Parameter`` object identity: installers should move
    or wrap the loaded ``Parameter`` objects rather than re-create them. A newly
    constructed ``Parameter`` drops out of that record. vLLM reports it as not
    initialized from the checkpoint only when its loaded-weight check runs (by default
    only for unquantized checkpoints); otherwise nothing reports it. Plugin installer
    contract: `drafter` is always `None` today and `metadata_builder` is `None` outside
    DeepSeek-V4.1 in vLLM plugin mode. In SGLang plugin mode, `load_weights()` runs
    before SGLang's deferred `postprocess_weights()` (which executes
    `quant_method.process_weights_after_loading()`), so SGLang extension installers
    should not cache pre-shuffled quantized weight addresses during `load_weights()`.
    Wrappers whose `forward()` or projection publication binds fixed inner-module
    names rather than a replaced top-level model instance (SGLang's Qwen3.5 and
    Qwen4Exp VLM adapters and RTP-LLM target wrappers) support in-place installers
    and refuse at startup if an installer returns a different instance. An extension that swaps DeepSeek-V4.1's
    `Attention` class in vLLM plugin mode is responsible for wrapping its custom
    `forward` with vLLM's breakable-CUDA-graph eager break when active.

An extension that runs a MoE layer's experts by a launch of its own lets EPLB place them:
see [the EPLB guide](eplb_guide.md#layers-an-extensions-launch-runs).

An extension is controlled from outside ATOM over HTTP, not through a route it adds to
the server, and must be installed on every node that runs a rank.

## Keys

The compile cache is keyed on loaded extensions (name and version, since their code may
be traced) and the *factors* they supplied via `set_compile_cache_factor`:

- **Native ATOM**: `Config.compute_hash` adds `atom.extensions.compile_cache_key()`
  only when non-empty, so a run without extensions keeps its hash.
- **vLLM plugin mode**: when at least one extension loads, `atom/plugin/vllm/register.py`
  wraps `VllmConfig.compute_hash` to fold `("extensions", compile_cache_key())` into its
  10-character digest (flag-off leaves `VllmConfig` untouched; an explicitly supplied
  `compilation_config.cache_dir` bypasses vLLM's own `compute_hash()`).
- **SGLang plugin mode**: when at least one extension loads,
  `atom/plugin/sglang/register.py` both scopes `TORCHINDUCTOR_CACHE_DIR` with a
  deterministic `ext_<10-hex>` subdirectory and wraps `InductorAdaptor.compute_hash` to
  fold `("extensions", compile_cache_key())` into SGLang's piecewise Inductor and Triton
  cache directories (flag-off leaves both untouched).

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
