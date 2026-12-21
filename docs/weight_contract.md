# Weight contract

For authors of models, layers, post-load hooks and mono kernels: what your
code must do so that a model's weights can be shared between processes and
written in place.

Beside a checkpoint load, two things happen to the weights of a running
server:

- **They are shared.** With `ATOM_PRELOAD` a daemon holds them and the servers
  map them ([weight_cache.md](weight_cache.md)).
- **They are written in place.** A daemon's `load` or `restore` writes a
  checkpoint into them.

No tensor moves in either: captured graphs and kernel argument tables hold
addresses. Every rule below follows from two:

- After a write, a server is in the state a fresh start on the new weights
  reaches, at the addresses of its own start.
- A server does not write the weights a daemon handed it. EPLB alone does: it
  moves experts in them and tells the daemon which
  ([weight_cache.md](weight_cache.md#eplb)).

Code that breaks one usually fails silently: the server answers on, from the
old weights.

A rollout sync (`atom/rollout`) writes the weights of its own server too,
without the cache and with a hook of its own. It is not this page's:
[weight_cache.md](weight_cache.md#not-in-this-version).

## Who makes what, and who makes it again

| Made in | Runs in | After a daemon's write |
| --- | --- | --- |
| Construction (`__init__`) | every server; on a cache hit with the Parameters on the meta device | not again |
| Loading: the weight loaders and `process_weights_after_loading` | the server; with the cache the daemon, once, and the servers map the result | again, into the same memory |
| `post_load()` of a module | a server of the native runner, once its weights are final (after a checkpoint load, after a cache hit); never the daemon | again, the model's and the drafter's (`ModelRunner.weights_changed`) |
| Later: mono install, first use, graph capture | every server | not again |

`post_load()` does not run where ATOM is inside another engine (plugin mode),
nor in the RapidServe decode runner, which takes its weights from the prefill
server: what a model needs there must not be made only in the hook.

## Construction

- **Make nothing from a Parameter in `__init__`**: not from its values, not
  on its device. On a cache hit the Parameters are on the meta device then, a
  tensor made from one stays there, and the launch loads from disk. Make it
  at loading, or in `post_load()`.

## Loading

- **Keep what loading makes on the model**: its parameters, buffers and the
  attributes of its modules. What loading leaves elsewhere is not cached, or
  takes no `load`:
  [weight_cache.md](weight_cache.md#what-goes-through-the-daemon) and its
  [`load`](weight_cache.md#load) say which.
- **Reach the same tensors for every checkpoint of the model**: same names,
  shapes and dtypes. A `load` writes into what the first load left.
- **Lay a weight out for its kernel here** (a shuffle, a pre-scaled copy). The
  daemon then holds the result, and its write makes it again.

## `post_load()` hooks

For what a server makes of the weights itself: what must not be shared, and
what is built on first use. A daemon's write runs the hooks again.

- **Make it again in the module's `post_load()`**, wherever it was first made
  (in the hook, at a bind, on first use): the hooks are what a server runs
  again after a daemon's write.
- **Make it again in the same memory.** Keep each tensor object and `copy_`
  into it; allocate once. Then say so on the class:
  `post_load_in_place = True`. A launch with a hook whose class does not say
  it takes no `load` ([weight_cache.md](weight_cache.md#load)).
- **The declaration is the owner's word.** No server checks it, and nothing
  else does: a test of the hook is the owner's to write (see
  [How to check](#how-to-check)).
- **No "already done" flag.** Every run starts from the weights as they are.
  What is built on first use and not built yet is left for its first use.

`DeepseekV41DSpark.post_load` (`atom/models/deepseek_v41/dspark.py`) is one:
the draft builds its copies on first use, and the hook copies into them.

## Mono kernels and other readers of weights

- **Do not write a weight you read.** A mapped weight is the daemon's and
  every other server's. The daemon compares its storages before it gives
  them to the next launch, and gives none out once one changed, the experts
  EPLB said it moved apart. A layout the kernel needs is made at loading, or
  in a copy.
- **Read the parameter where it is** where the kernel can: there is nothing
  to make again.
- **Make a copy again in place after every write**: a re-laid-out,
  requantized or dequantized one, one in another dtype. Register it with the
  parameters it is made from and rebuild it into the same storage.
  `atom/models/deepseek_v41/mono/weight_refresh.py` does this, for a rollout
  sync: `DerivedWeights.rebuild` fails when a buffer moved, and its audit
  names a weight pointer handed to a launch that lies neither in a
  parameter's storage nor in a registered buffer.
- **Take weights from the model**, not from the checkpoint directory of the
  start: after a `load` they are another checkpoint's.
- **Refuse what you cannot follow.** A mono path that keeps copies it does not
  rebuild takes no write. Under a daemon's `load` that is every mono path
  today: a server started with mono kernels on takes none
  ([weight_cache.md](weight_cache.md#load)).

## What goes wrong

| The code | What happens | Instead |
| --- | --- | --- |
| makes a tensor from a Parameter in `__init__` | with the cache, every launch loads from disk | make it at loading, or in `post_load()` |
| makes a new tensor on each run of a hook | after a `load`, captured graphs read the old one | `copy_` into the first |
| shuffles a mapped weight in place at a bind | the daemon gives its weights to no later launch | shuffle at loading, or a copy |
| keeps a copy made at a bind or on first use | old weights after a write, no error | make it again in place, or refuse the write |
| guards derived state with an "already done" flag | not made again after a write | make it on every run |
| reads weights from the start's checkpoint directory | another checkpoint's weights beside the loaded ones | read the model's |

## How to check

- **A hook that says `post_load_in_place = True`**: a test that builds the
  module, brings it to first use, writes other values into its weights in
  place and runs the hook again: each copy is the same tensor object, with
  the new values.
  `test_post_load_makes_the_first_use_copies_again_where_they_are` in
  `tests/models/deepseek_v41/test_dspark.py` is one.
- **A copy a mono path registers**: write other values into its sources,
  rebuild, and compare address and values the same way, as
  `test_a_rebuild_rederives_every_entry_in_place` in
  `tests/test_deepseek_v41_mono_hi_runner.py` does.
- **A launch**, on its GPUs, with `ATOM_PRELOAD=1`: start the server, send a
  few requests, and ask `POST /model_weight/restore` with no `load` before
  it: `storages_differed` is 0 (nothing has written the weights the server
  was handed). Stop it and start it again: `GET /model_weight/status`
  answers 200 on both starts, with the same `daemon_pid` (both have a
  daemon's weights, the second the same daemon's). A `load` of a second
  checkpoint and back shows that the launch takes one, not that every copy
  the server made of the weights followed.
