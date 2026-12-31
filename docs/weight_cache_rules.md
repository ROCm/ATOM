# Weight cache rules for model code

With `ATOM_PRELOAD=1`, a daemon loads weights once and shares their GPU
storage with serving processes. On a restart, a server maps those weights.
A [`load`](weight_cache.md#load) via `POST /model_weight/load` writes another
checkpoint into the same storage. Model and kernel authors should follow
two rules.

1. **Treat mapped weights as read-only.** Writing through a view also changes
   the daemon's copy and every other server's weights. ATOM tracks expert
   moves made by [EPLB](weight_cache.md#eplb) separately.
2. **Refresh private copies at their original addresses.** After a `load`,
   inference should produce the same results as a fresh start on the new
   checkpoint. Captured graphs and kernel argument tables still hold the
   addresses from the first start.

A model can restart from shared weights even if it refuses a `load`.
Refusing a `load` does not protect the shared storage from writes.

## Where to prepare weights

| Stage | What runs on a cache hit | What runs after a checkpoint change |
| --- | --- | --- |
| Model construction | The server builds the model with parameters on the meta device. | The serving model stays in place. |
| Weight loaders and `process_weights_after_loading()` | The server maps the result of the daemon's load. | The daemon's loaders prepare the new weights and write them into existing storage. |
| Module `post_load()` | The server runs the hooks for the model and any drafter. | `ModelRunner.weights_changed()` runs the hooks again after resetting EPLB placement. |
| Kernel binding, first forward and graph capture | Each server sets up its own execution paths. | A `load` does not repeat these steps. |

### Construction and loading

- In `__init__`, declare parameters and initialize optional copies to `None`.
  Deriving a tensor from a parameter's device can leave it on the meta
  device after mapping and force a fallback to disk.
- Put layouts that all servers can share, such as shuffled weights or fused
  scales, in `process_weights_after_loading()`. Keep the result on the model
  as a parameter, buffer or module attribute. Preserve names, shapes and
  dtypes across checkpoints.
- Check that the daemon can [share the result](weight_cache.md#what-goes-through-the-daemon),
  including any new module attributes.
- Keep values that change with the checkpoint in device tensors. See the
  [limits on host tensors and plain attributes](weight_cache.md#known-limits).
- Include settings that change the loaded weights in the
  [cache key](weight_cache.md#cache-key).

### Server-side copies

Use a module's `post_load()` for copies that belong to a serving process.
See the [loading flow](model_support_guide.md#loading-flow) for hook order
and runner exceptions.

For example, assume `self.q` and `self.k` are linear layers and the module
initializes `self.qk = None` in `__init__`. This hook replaces the tensor
every time it runs. A captured graph can keep reading the old address.

```python
def post_load(self):
    self.qk = torch.cat((self.q.weight, self.k.weight), dim=0)
```

In the module class, allocate the private tensor once and refresh its
contents on later calls.

```python
post_load_in_place = True

@torch.inference_mode()
def post_load(self):
    fresh = torch.cat((self.q.weight, self.k.weight), dim=0)
    if self.qk is None:
        self.qk = fresh
    else:
        self.qk.copy_(fresh)
```

Set `post_load_in_place = True` on the class only after testing the hook.
ATOM trusts the declaration, including one inherited by a subclass.
Retest any override and check for [copies outside the hook](weight_cache.md#known-limits).

Define `post_load()` on the class and register the module before the
[hook check](weight_cache.md#load). All tensor-parallel ranks must agree
on whether they can take another checkpoint.

- If the first forward creates a copy, refresh it only if it already exists.
  Enter `torch.inference_mode()` in the hook to update inference tensors.
  Avoid an "already initialized" flag that skips the refresh.
- Preserve the execution path selected when the graph was captured. If the
  new weights require a different path, raise an error. If a hook uses a
  collective, every participating rank must enter it in the same order.
- Read weights shared with the target model on the drafter's first use.
  A cached drafter runs its initial hook before `attach_to_target()`.
  A drafter loaded from disk runs it after attachment, even when the
  target came from the cache.

`DeepseekV41DSpark` refreshes the copies its execution path created on
first use. `Qwen4ExpHyperConnection` refreshes the FP32 norm copy if its
MFMA path created one. For an example of a refusal, see
[MiniMax-M3](weight_cache.md#load).

### Mono kernels and other readers

Read parameters directly when possible. If a kernel needs a private layout,
allocate independent storage and apply the refresh rules above. A slice,
`detach()` or a no-op dtype conversion can still share the source storage.
Refresh cached conversions in `post_load()`. Using `data_ptr()` or a tensor
version as the cache key can miss writes from another process.

Read weights from the model. Reopening the startup checkpoint after a
`load` can mix old and new values. DeepSeek-V4.1's
[Engram tables](weight_cache.md#known-limits) stay as read at startup.
If they differ, restart on the new checkpoint.

Apply the same rules during mono kernel binding and first use. See
[`load` restrictions](weight_cache.md#load) for mono support.
Rollout weight sync uses a separate `after_weight_update()` hook.

## Validation

### Test the hook

Run the hook, exercise first use under inference mode and save each copy's
`data_ptr()`. Change the source parameters in place and call the hook again
from outside inference mode, as the runner does. Read the copies back from
the module and verify both their original addresses and the values a fresh
build would produce. Repeat with another set of values.

On gfx950, `test_weight_update_refreshes_the_f32_norm_copy` in
`tests/gpu/test_qwen4_exp_hc_mfma.py` checks both the address and the value.
Object identity alone cannot detect a change of storage via `.data`.

### Check sharing and restart

Use an isolated test deployment. The [weight routes](weight_cache.md#routes)
affect all servers sharing the daemon.

A cached target can still have a drafter loaded from disk. When testing
drafter sharing, look for `drafter from the cache, mapped` in the server's
INFO log on **both starts**. A disk fallback leaves drafter sharing
untested even if the target passes all the checks below.

1. Start with `ATOM_PRELOAD=1` and the kernel settings you intend to deploy.
   Check that [`GET /model_weight/status`](weight_cache.md#status) returns
   200 and record `daemon_pid`.
2. Exercise prefill and decode, including graph replay and batch sizes that
   select different kernels. Before any `load`, call `POST /model_weight/restore`.
   The daemon compares storage after undoing tracked changes such as EPLB moves.

   - **200 with `storages_differed == 0` and `bytes_rewritten == 0`** passes
     this check. Transient writes and stale private copies can still escape it.
   - **200 with a nonzero count** means the check failed even if the daemon
     repaired the weights.
   - **400 with `a server that has the weights cannot take others`** means
     `restore` needed to write and a server refused. The error omits the
     counts. Keep the original settings and investigate writes during
     binding, capture and inference. Turning off mono as the message suggests
     for `load` can skip the very path that wrote the weights.
   - For other errors, check the [route response](weight_cache.md#routes)
     before drawing conclusions about the weights.

3. After a clean check, restart the server with the same arguments and
   environment. Verify that status returns 200 with the same `daemon_pid`
   and repeat the requests.

### Check a change of checkpoint

Run this separately with `ATOM_MONO_ENABLE=0` in a
[supported configuration](weight_cache.md#load). Choose two compatible
checkpoints A and B with the same tokenizer, chat template and generation
config. A `load` keeps [all three](weight_cache.md#known-limits) from startup.
Check that the source weights for the copy under test differ between A and B.

1. Start A and B separately with `ATOM_PRELOAD=0`. Send the same set of
   non-streaming requests to `POST /v1/completions` with fixed prompt token
   IDs, `temperature=0` and a fixed token limit. Use prompts for which
   `choices[0].text` is stable across runs and differs between A and B.
2. Start A with `ATOM_PRELOAD=1`. Before switching, check that
   [`GET /model_weight/status`](weight_cache.md#status) returns 200 with
   A's `model_path`. For a bundled drafter, confirm the same cache mapping
   log as in the restart check. Repeat the requests to exercise the paths
   under test.
3. Call `POST /model_weight/load` with `{"model_path": "/absolute/path/to/B"}`.
   Require 200, verify B's `model_path` with `GET /model_weight/status`
   and compare responses with B's references.
4. Load A again and repeat the checks against A. A `load` of the checkpoint
   the daemon already holds can succeed without writing anything.

Exercise the same batch shapes before and after each `load`. Replay graphs
with capture buckets that select the kernel under test (see, for example,
[`ATOM_QWEN4_EXP_HC_MFMA`](environment_variables.md#qwen38-flash-next-qsa)).

Matching text can hide stale weights. Where supported, send identical
`POST /v1/chat/completions` requests with `logprobs=true`, `temperature=0`,
`top_p=1`, `top_k=-1` and a fixed `max_tokens`. Compare
[chat token logprobs](chat_logprobs.md) for the same token at the same
prefix against fresh runs, using the model's numerical tolerance.

These scores cover the target model. For a drafter, [test the hook](#test-the-hook)
for each copy its execution path creates. For `DeepseekV41DSpark`, these
can include fused KV weights and scales, stacked norms and a noise row.
When testing a fusion, first verify that it ran. Check each copy after
first use and after each update.
