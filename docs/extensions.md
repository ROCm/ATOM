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

The compile cache (`Config.compute_hash`) and the weight cache
(`weight_cache/key.py: compute_key`) both include the loaded extensions (name,
version), and nothing when there are none: the keys of a run without extensions are
what they were.

An extension whose configuration changes the traced graph supplies a factor,
`atom.config.set_compile_cache_factor(name, value)`: a digest of what it changes. Call
it from `load()` (the graphs are compiled later). `compute_hash` is evaluated once per
process, when the first graph compiles, and fixes the cache directory; artifacts are
found by (shape, graph index) in it, not by the graph's content. So a factor changed
*after* that (an extension that switches what it serves in process) forgets the
derived directory and the next compile derives a new one; with a directory the user
fixed it raises `ValueError`, because the new artifacts would share it with the old.
