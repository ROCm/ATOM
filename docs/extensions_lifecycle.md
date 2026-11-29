# Extension point: the model runner's lifecycle

Events (declared by `atom.extensions.lifecycle`, all `fn(runner)`, in a model runner):

| event | reached | notes |
| --- | --- | --- |
| `post_model_build` | once the target and the drafter are built and loaded | before the forward buffers and the attention builder exist |
| `pre_warmup` | before warmup, and so before the memory profile that sizes the KV cache | what a plugin allocates here is counted in the KV sizing |
| `pre_capture` | start of `capture_cudagraph` (each call) | |
| `post_capture` | end of `capture_cudagraph` (each call: the engine's, and a recapture after the graphs were released) | |

`runner` is the model runner; the attributes a plugin may rely on are `model`,
`drafter` (`None` without one; `drafter.model`), `device`, `config` and
`attn_metadata_builder` (from `post_model_build` on).

A runner starts in this order: plugins load, `pre_get_model` (model classes),
target built and loaded, drafter built and loaded, `post_model_build`, forward
buffers and attention builder, TBO / sequence-parallel wrapping, the model-install
step, EPLB runtime, `pre_warmup`, warmup; then the engine asks for the KV size, the
KV cache and `capture_cudagraph` (`pre_capture` ... `post_capture`).

## The model-install step

`api.wrap_model_install(fn)`: `fn(native_install, model, config, drafter, **kwargs)
-> model` wraps what the runner installs on the built model (a model's own fused
decode where it has one: the *native* install). It may run `native_install`,
replace the model, or return it unchanged; `kwargs` carries `metadata_builder`.
Wrappers nest in registration order (a later one outside an earlier one); with none
registered the native install is called exactly as before. A wrapper that raises
refuses the start with the plugin named (`HookError`).
