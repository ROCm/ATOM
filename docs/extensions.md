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

Processes are spawned and share only the environment, so the process that builds the model loads the extensions itself: a model runner (`ModelRunner.__init__`), and nothing else. The API server's processes, the engine core processes and a weight-cache daemon load none: an extension acts on the model and the runner, after the model was built and its weights mapped, so the daemon (which builds and holds the weights) is none of its business, and it is controlled from outside ATOM over HTTP, not through a route it adds to the server. An extension is installed on every node that runs a rank.

## Keys

The compile cache (`Config.compute_hash`) is keyed on an extension: it adds
`atom.extensions.compile_cache_key()`, the loaded extensions by name and version (an
extension's code may be traced), always, and the *factors* the extensions supplied. Without
either there is no entry, so the hash of a run without extensions is what it was.

The weight cache is not keyed on extensions: a daemon builds and holds the weights without
loading any, an extension acts after the weights are mapped, and a class an extension swaps
is not one the daemon's weights depend on (the structure check in `client.py` refuses a
daemon whose modules differ from the server's model). An extension that changes the weights
themselves is not served by a weight-cache daemon.

An extension whose own configuration (its env var or file, read in `load()`) changes
what ATOM compiles supplies a factor: `atom.extensions.set_compile_cache_factor(name,
digest)`, a digest of that configuration (a kernel backend, a graph shape, a decode path).

- Call it from `load()` and only there. The key is computed once and fixes the compile-cache
  directory too (artifacts are found by (shape, graph index) in it, not by the graph's
  content), so a factor that would change it afterwards raises `RuntimeError`.
