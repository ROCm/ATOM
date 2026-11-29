# Extension points

A plugin is a Python package that extends ATOM through the points listed here
and nothing else: no ATOM source is patched, and ATOM's classes carry no field
or branch for any plugin. Without a plugin loaded ATOM does what it did before
(`ATOM_PLUGINS` unset: no scan, no import, no handler; every point is reached at
startup or capture time, never per step).

## Loading (`atom.extensions.load_plugins`)

A plugin declares an entry point in the group `atom.general_plugins`:

```toml
[project.entry-points."atom.general_plugins"]
myplugin = "mypackage.atom_ext:load"
```

`load(api)` receives an `ExtensionAPI` (`api.name`, `api.role`, `api.on(...)`).

`ATOM_PLUGINS` is an allow-list of entry point names, loaded in that order;
`*` or `all` loads every installed plugin. Unset or empty loads nothing. A name
that is not installed, a name two packages provide, a load function that raises
and a handler that raises refuse the start (`PluginLoadError`, `HookError`); ATOM
never falls back to running without the plugin.

Processes are spawned and inherit nothing from each other except the
environment, so each calls `load_plugins(role)` itself (a repeated call is a no-op):

| role | process | where |
| --- | --- | --- |
| `engine` | the process that builds the `Config` | `prepare_config` |
| `worker` | a model runner | first statement of `ModelRunner.__init__` |
| `daemon` | a weight-cache rank (`ATOM_PRELOAD`) | `_serve_rank` |

A plugin is installed on every node that runs a rank.

## Plugin config (`--plugin-config`, `Config.extension_config`)

`--plugin-config` takes a JSON object or the path of a JSON file holding one. ATOM
carries it to every process in `Config.extension_config` (a plain dict, pickled
with the `Config`) and never reads it. It is part of the compile-cache key
(`atom.extensions.cache_key`: a digest of the config and of the loaded plugins'
names and versions); with neither, the key is what it was without this feature.

The event `plugin_config_parsed` (a filter: `fn(extension_config, engine_kwargs)
-> extension_config`) runs in the process that builds the `Config`, before it
exists. A plugin validates its config there (a bad one refuses the start before
any worker exists), sets the environment the workers inherit, and returns the
normalized data every process will see (`None`: nothing, nothing is keyed).

## Events and the other extension points

Handlers run in registration order in the process that reaches the event. The
code that reaches an event declares it (`atom.extensions.declare_event`), so
`atom.extensions.EVENTS` lists exactly the events this ATOM has. This core has one:

| event | kind | reached | arguments |
| --- | --- | --- | --- |
| `plugin_config_parsed` | filter | `prepare_config`, before the `Config` exists | `extension_config`, engine kwargs |

Every other extension point is a module of its own, `atom.extensions.<point>`,
with its own page `docs/extensions_<point>.md`. It declares its events, adds its
methods to the `ExtensionAPI` a plugin receives (`atom.extensions.api_method`) and
the rollback of a failed load (`atom.extensions.register_owner_dropper`), so the
points share no table and are reviewed and merged one by one. `load_plugins`
imports them all before a plugin loads, so the plugin sees the methods of the
points this ATOM has (`api.<method>` raises an `AttributeError` that says so
otherwise).
