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
provide, and a `load` that raises refuse the start (`ExtensionLoadError`): ATOM never
runs without an extension that was asked for.

This differs from aiter's `AITER_PLUGINS`, which *disables* aiter's kernel plugins
when `0` (they are on by default). `ATOM_EXTENSIONS=0` names an extension called `0`
and refuses the start.

Processes are spawned and share only the environment, so each loads the extensions
itself: a model runner (`ModelRunner.__init__`), a weight-cache rank (`_serve_rank`)
and the API server, its main process and each front-end worker
(`atom/entrypoints/openai/api_server.py`; a route an extension adds to `app` is
served there). The engine core processes load none. A program that uses `LLMEngine`
without the API server calls `atom.extensions.load_extensions()` itself. An extension
is installed on every node that runs a rank.

## Keys

Two caches are keyed on an extension: the compile cache (`Config.compute_hash`, scope
`"compile"`) and the weight cache (`weight_cache/key.py: compute_key`, scope
`"weights"`). Each adds `atom.extensions.cache_key(scope)`: the loaded extensions, always,
and the *factors* the extensions supplied for that scope. Without either there is no entry,
so the keys of a run without extensions are what they were.

The loaded extensions are keyed by name and version in the compile cache (an extension's
code may be traced), and by name only in the weight cache: rebuilding or upgrading an
extension does not change the weights a [weight-cache daemon](environment_variables.md)
holds and must not replace it. A different model or draft class is already refused by the
daemon's structure check, and an extension that changes what is loaded declares a
weights-scope factor (below).

An extension whose own configuration (its env var or file, read in `load()`) changes
what ATOM builds supplies a factor: `atom.extensions.set_cache_factor(name, digest,
scope=("compile", "weights"))`, a digest of that configuration.

- The default scope is both. A recipe that changes only what is traced or captured (a
  kernel backend, a graph shape, a decode path) names `scope=("compile",)`: the weights a
  [weight-cache daemon](environment_variables.md) holds are as they were, and a daemon
  must not be replaced for it. A factor that changes the model's weights, or what the
  daemon loads, takes the default or `("weights",)`.
- Call it from `load()` and only there. A key is computed once per scope and fixes it (the
  compile key also fixes the compile-cache directory: artifacts are found by (shape,
  graph index) in it, not by the graph's content), so a factor that would change a
  scope's key after that raises `RuntimeError`. A scope whose key has not been computed
  yet may still change; the check is per scope.
