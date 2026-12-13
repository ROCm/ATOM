# Weight cache

Experimental, off by default. With `ATOM_PRELOAD=1` a daemon keeps a launch's
loaded weights (and its drafter's) on the GPUs:

- A restart of the server maps them over CUDA IPC instead of reading the
  checkpoint.
- A server that has them can write another checkpoint of the same model into
  them without a restart (`POST /model_weight/load`).

Checked on (MI355X, compile and graphs on):

- DeepSeek-V4-Flash, DP attention + EP with EPLB and TBO: a restart keeps the
  expert placement; a launch killed while EPLB moved experts (the daemon
  loads those layers again, and the next launch maps weights that a
  `restore` puts back equal to a disk load's); the same with the checkpoint's
  files changed meanwhile (the daemon loads nothing and the next launch
  replaces it); with `ATOM_MONO_ENABLE=0` also `load` of another checkpoint
  and back, `stop`, and `restore` under load; the daemon killed while the
  servers were stopped, and while a `restore` held them;
- DeepSeek-V4.1-Flash, TP4 with DSpark: restart, `stop`, `restore` (a `load`
  is refused).

Not run on this version: the acceptance rate of a drafter mapped from the
daemon; a `restore` that has to write (the daemon's own rewrite after a
launch was killed is the same write); a `stop` on a server with a KV
connector. Other models and settings are
untested. The server's log says when a daemon's weights cannot be used, and
why.

Not refused, and not run with the cache: mixed prefill-decode scheduling,
and mono kernels serving with EPLB. Several API server processes
(`--api-server-count`) were run on a
[parallel first start](#a-parallel-first-start) only.

## Switching it on

| `ATOM_PRELOAD` | Effect |
| --- | --- |
| `1` (or `true`, `yes`, `on`) | The launch starts a daemon with its engine's arguments if there is none, and maps its weights when the [cache key](#cache-key) matches. A daemon whose key does not match is replaced once; if that one cannot be used either, the launch loads from disk. |
| `parallel` | As `1`, and a daemon the launch starts hands its weights out before it has loaded them. For launches with `ATOM_MONO_ENABLE=0` and no drafter: see [A parallel first start](#a-parallel-first-start). |
| `daemon` | An API server launched so only loads the weights and serves them to `ATOM_PRELOAD=1` (or `parallel`) servers; it takes no requests. Only the API server reads this value: an engine built elsewhere runs as usual. |
| unset, `0`, `false`, `no`, `off` | Off. |

- The first launch waits for the daemon's load (with `parallel` it starts
  meanwhile). The restarts are what it speeds up.
- The daemon exits after an hour without a connected server.
- `python -m atom.model_loader.weight_cache status|shutdown [--force]` shows
  or stops this user's daemons. Their sockets and logs are in
  `/tmp/atom_weight_cache_<uid>`.

## A parallel first start

With `ATOM_PRELOAD=parallel` the daemon a launch starts loads placeholder
values, laid out as the checkpoint's are after their post-load processing,
and hands them to that launch's ranks at once. The server maps them and
starts as usual (what it reads from the checkpoint itself, its warm-up, its
KV pool, its graphs) while the daemon writes the checkpoint into them, as a
[`load`](#load) writes one. The server serves once that is done, however
long it takes, and it has followed it as it follows a `load`: the KV and
cached prefixes of its start are dropped.

Only the launch that starts the daemon starts this way. On a daemon it
finds, a launch is as with `1`, whatever its `ATOM_PRELOAD`: one that comes
while the checkpoint is written waits for it as for a `load`, 15 minutes at
most; then that launch fails (`ATOM_PRELOAD cannot use or replace the weight
cache daemon`: the launch that started it uses it).

Which launches it is for is a contract, and nothing checks it: until the
server serves, nothing in it may be made of the weights' values unless a
`load` makes it again. So set `ATOM_MONO_ENABLE=0` (mono kernels serve by
default), and use it with no drafter, module with a post-load hook, EPLB,
`--load_dummy` or KV offload tier, until those follow a `load`: such a
launch fails while the checkpoint is written or when it is followed, or
serves what it made of the placeholders. The checkpoint is
written by a `load`'s write processes: what they refuse of a checkpoint (for
example a model whose modules combine each other's weights at load) cannot
start this way, and the launch exits with that reason in the daemon's log.
What the servers would refuse of a `load` is not asked on a parallel first
start: what they make of the weights' values (mono kernels serving, a module
with a post-load hook) is the contract above, and what one reads from the
checkpoint itself (an attention backend's tables) is that same checkpoint's.
A parameter the checkpoint does not write keeps its placeholder value, and
what the load of a checkpoint sets on the model besides tensors (a flag a
weight loader sets) is, on the server, as the placeholders' load left it:
for that launch and for every later one on that daemon, whatever its
`ATOM_PRELOAD`.

Checked with `ATOM_MONO_ENABLE=0` and no drafter, every parameter of every
rank against a serial start's: DeepSeek-V4.1-Flash (TP), DeepSeek-V4-Flash
(DP attention with EP, no EPLB) and Qwen3-30B-A3B (TP, DP without EP,
prefill and decode context parallelism, non-streaming online quantization).
Other model families were not checked.

- If writing it fails, or the daemon goes while the launch starts (before
  the checkpoint is written, or after and before the launch's main process
  has attached to it), the launch exits, naming the daemon's log, and serves
  nothing; a daemon whose writing failed gives its weights to no launch, and
  stops once none is connected. The same when the launch's ranks could not
  use the daemon's weights (they stop it and load from disk). Start it again
  without `parallel`.
- The KV pool is sized while the writing processes hold memory of their own
  on each GPU: it is a little smaller than a serial start's.

## What goes through the daemon

The daemon holds what a model's load leaves, and the servers map it:

- The weights on the GPUs, after their post-load processing, and the
  drafter's.
- What a module computes from weight values in its post-load processing.

What a server reads from the checkpoint itself, or makes of the weights
later, is its own as without the cache: DeepSeek-V4.1's Engram tables, which
its attention backend reads when it is built, what a DSpark draft makes on
first use (DeepSeek-V4.1's, MiniMax-M3.1's), and what a module's post-load
hook makes once the weights are final (MiniMax-M3's QKV chain). Such a
server restarts on the daemon's weights and takes no `load` (see
[`load`](#load)).

A launch goes without the cache, with a warning, and loads from disk:

- with `--fake-eplb`, pipeline parallelism, sequence parallelism
  (`--sequence-parallel-size` above 1), streaming online quantization
  (`ATOM_ONLINE_QUANT_STREAMING=1`), multi-node DP or TP, or a custom runner
  (`ATOM_PRELOAD=daemon` fails instead; a daemon already on those GPUs stays
  until it is stopped by hand);
- when the server is its container's PID 1, whose exit stops the container and
  the daemon in it (give the container a long-lived command and start, or
  restart, the server inside it);
- when it cannot record its launch;
- for a second engine built in a process whose first one uses a daemon.

ATOM running inside another engine (plugin mode) never uses the cache, and
says nothing about it: `ATOM_PRELOAD` is not read there.

The server also falls back to a disk load:

- when no daemon can be started;
- when a daemon's weights turn out not to fit the server's model (the daemon
  is stopped, and the next launch starts its own);
- for a drafter the cache cannot give (if the daemon cached that drafter but a
  server cannot use it, the daemon keeps those weights on the GPU meanwhile);
- when a daemon found that the load leaves state the cache cannot share. The
  daemon records that and exits, and later launches with the same key load
  from disk at once, until the `shutdown` command.

The launch that started its daemon with `parallel` exits where its daemon's
weights cannot be used or its daemon has gone: see
[A parallel first start](#a-parallel-first-start).

Any other configuration whose launches all end on a disk load pays the
daemon's load before its own: run it without `ATOM_PRELOAD`.

The launch fails instead, with the reason:

- when a daemon that would have to be replaced has other servers connected or
  cannot be stopped;
- when applying the process state the daemon's load recorded, or setting up
  the model's MoE communication, fails after its weights were mapped;
- when the daemon was started by an ATOM whose weight cache speaks another
  version of its messages (stop that daemon by hand: `shutdown --force`).

A server's KV budget counts the daemon's weights as a disk load counts its
own. It leaves out what the daemon's process holds beside them (about 1 GiB on
DeepSeek-V4.1-Flash TP4); the `--gpu-memory-utilization` headroom holds that.

## Cache key

A server uses a daemon's weights when the cache key matches:

- the files loading reads from the checkpoint and the drafter's
  (`*.safetensors`, their index, `config.json`);
- the model's HF config (with `--hf-overrides`);
- the rank and parallel layout, and the quantization config;
- the launch options and environment variables listed in
  `atom/model_loader/weight_cache/key.py` (`_CONFIG_FIELDS`, `_ENV_VARS`).

What the key does not see:

- Code. After a change to weight-loading code (ATOM's or a kernel library's),
  or to a setting that is not on those lists, stop the daemon by hand. Add a
  setting to the list when loading starts to depend on it.
- Files that change during a load. They are taken as they are before it, so
  the launch that downloads a hub model, or the next one, loads from disk or
  replaces the daemon once.
- Extensions (`ATOM_EXTENSIONS`, see [extensions.md](extensions.md)). A
  weight-cache daemon loads no extensions; `client.py:_differs` refuses a
  module-type or tensor-shape/dtype difference, but ATOM does not check weight
  values, so an extension that changes weight values or post-load weight
  processing must not be run with `ATOM_PRELOAD`.

## Routes

An API server that has a daemon's weights takes requests about them. They
act on every server that has those weights.

| Route | Body | What it does |
| --- | --- | --- |
| `POST /model_weight/load` | `{"model_path": <checkpoint>}` | Writes another checkpoint of the same model into the weights. Answers once the servers serve it. |
| `POST /model_weight/stop` | none | The servers run nothing on the weights until a `load` or a `restore`. |
| `POST /model_weight/restore` | none | Gives the weights back as their load left them. |
| `GET /model_weight/status` | none | What the daemon holds. |

Answers of the three POSTs:

| Status | Body | Meaning |
| --- | --- | --- |
| 200 | `{"success": true, "message"}`; `restore` adds `undone`, `storages_differed`, `bytes_rewritten` | Done. |
| 400 | `{"success": false, "message", "stopped", "server_not_resumed"}` | Refused. Nothing was written and the servers are as they were (`stopped`: they were stopped before); `message` is the reason. |
| 409 | `{"success": false, "message"}` | Another `stop`, `load` or `restore` is under way: ask again. |
| 503 | `{"success": false, "message"}` | The daemon cannot be reached; nothing was asked of it. |
| 500 | as 400 | Failed after it began. `stopped` / `server_not_resumed` say which servers serve nothing until another `load` (but for a daemon that went meanwhile: see below). |

A 400 has only `success` and `message` when no daemon holds the server's
weights, and for a `load` without `model_path`.

Three cases to know:

- A refusal can come after some servers ended their requests: a `stop` or
  `load` that one engine, or one launch, refuses while another had already
  stopped. Those clients were told why (to send the request again, for a
  `load`; that the weights are stopped, for a `stop`), and the servers are as
  they were before the request (stopped, if they were).
- A daemon that goes away after it took the request answers nothing: that is
  a 500, with `server_not_resumed` false. A server it had stopped (`stopped`)
  serves nothing more and has to be restarted: it ends the requests that
  wait and every later one (see [Requests](#requests)), and its health
  check fails: `/health` answers 503, the gRPC HealthCheck says not healthy
  with the reason, and behind the Atomesh frontend `/health_generate` fails
  (its `/health` is the router's own and stays 200). A server that a
  `restore` was only holding, with nothing written yet, serves on with the
  weights it has. The 500 gives `stopped` as the server had it when it
  answered: the health check tells which of the two became of it.
- A `restore` whose undo fails on a server and whose rewrite is then refused
  is a 500 too: the weights are not known to be as their load left them, so
  the servers stay stopped until a `load` has written a checkpoint (also the
  one held), or a restart (a restart only, for a launch with a drafter).

Answers of `status`:

| Status | Body |
| --- | --- |
| 200 | `model_path` (the checkpoint held), `stopped`, `server_not_resumed` (a server could not go on with it), `servers` (how many have it), `daemon_pid` |
| 404 | No daemon holds this server's weights: it loaded them from disk, or its daemon had gone before it began to serve (it keeps the weights it took; its log says which). |
| 503 | `error`: the daemon has gone since. |

## `load`

1. The daemon checks the checkpoint from its files, read as data: its
   `config.json`, and the names, shapes and dtypes in its safetensors
   headers. One process a GPU then gets ready to write it. The servers serve
   on meanwhile.
2. The servers stop (see [Requests](#requests)).
3. The checkpoint is written into the weights in place, a group of modules at
   a time: each large child of the model's outermost module lists by itself.
   The model's weights are never there twice; a group takes memory of its own
   only for what loading reshapes. The servers are stopped for the whole
   write. With `ATOM_DISABLE_MMAP=true` the write reads the checkpoint with
   `read()` instead of mapping it, and they stay stopped longer.
4. The servers go on with the new weights, and the next launch of that
   checkpoint finds them.

The daemon and its writing processes keep the configuration they started
with, whatever checkpoint is loaded: of the new directory they read
`config.json` as JSON and the weight files. They build no configuration and
no tokenizer from it and run none of its code, also where the launch trusts
its own checkpoint's (`--trust-remote-code`).

A `load` of the checkpoint the daemon holds writes nothing. It has stopped
servers serve again. After a `restore` that failed as above it writes that
checkpoint whole instead (refused for a launch with a drafter).

A server that cannot go on after a load stays stopped; `load` says so, and a
`load` of the same checkpoint has it try again.

A `load` is refused:

- when `model_path` is not the absolute path of a directory on the daemon's
  machine, unless it is the name of the checkpoint it holds. A Hub name is
  not looked up (a `load` downloads nothing), and a relative path would mean
  the directory the daemon was started in, not the asked server's;
- when its `config.json`, compared as the files are written, differs in a
  field other than `_name_or_path`, `_commit_hash`, `transformers_version`
  and `use_cache`, or has a field the other lacks; the refusal names the
  fields, the dtype the model is built in among them. A checkpoint saved
  again by another transformers version can differ this way (a field
  renamed) and is then refused: start the servers on it. The servers keep
  what they built from the `config.json` they started with, so a fine-tuned
  checkpoint should keep the original one apart from those four;
- when its tensors are not those of the checkpoint held: one is missing or
  added, or has another shape or dtype (another quantization). They are
  compared by name, in whatever shards they are; the refusal names some. The
  held checkpoint's are read from its files at the first `load`: if those
  were replaced in place before it, every `load` is refused until the daemon
  is started again;
- when the model it builds is not the one held (another architecture);
- when the checkpoint's weight files are not all there;
- for a model with a module that leaves its weights to another one to
  combine at load (one that has `get_streaming_deferred_modules`), whose load
  creates tensors outside the model, or whose load creates an object that two
  groups of modules hold (a group is written by itself), and for dummy
  weights (`--load_dummy`);
- when a GPU has too little free memory for the largest group of modules;
- while the daemon, or a server that has the weights, is still starting;
- while the daemon is stopping;
- for a server started with mono kernels on (`ATOM_MONO_ENABLE`, the
  default): they may keep copies of the weights. Start the servers with
  `ATOM_MONO_ENABLE=0` to use `load`;
- for a server whose attention backend keeps tables it read from the
  checkpoint, which a `load` would leave as they are (DeepSeek-V4.1's Engram
  tables). So DeepSeek-V4.1 takes no `load` in this version;
- for a server whose model has a post-load hook (`post_load`): what it makes
  of the weights once they are final, in the serving process, a `load` would
  leave as it is (MiniMax-M3's QKV chain keeps a scale of its weights so);
- for a launch with a drafter (speculative decoding): a drafter's weights
  are not written in this version, whether the daemon holds them or a server
  loaded them from disk itself. Such a launch restarts on the daemon's
  weights and takes `stop` and `restore`. A `restore` that finds a
  drafter's weights changed is refused, and the servers serve on as they
  are; after one whose servers could not undo their changes (a 500, see
  above) no `load` writes either: start the servers again.

A server that takes no other weights still takes a `stop`, a `load` of the
checkpoint held, and a `restore` that writes nothing.

A server with a KV connector (P/D, an offload tier) takes no `stop` either:
the requests it would end are not told to the node it exchanges KV with, and
an offload tier cannot forget the KV of other weights. While one has a
daemon's weights, a `stop`, a `load` of another checkpoint and a `restore`
that has to write are refused for every server on that daemon. The `load`
is refused before any server is told. The `restore` is refused once the
servers have held their engines and undone their changes: no request ends,
and they go on. The `stop` is refused only once the other servers on that
daemon have ended their requests: they serve on, the requests they had are
gone. A `restore` that finds nothing to write is done: it holds the engines
and ends no request.

## Requests

- A server ends the requests it has when the weights stop: for a `stop`, for
  a `load` (once the checkpoint is ready to be written, not before) and for a
  `restore` that has to write. It finishes the forward step it is in first.
- Each ended request is answered 503 and which of the three ended it; a
  streaming one, whose 200 went out when it was taken, gets an error event in
  its API's form (on the chat and completions routes with the code
  `server_abort`). Behind the Atomesh frontend it is answered as an engine
  error (500 from its in-process bridge; a mesh that reaches ATOM over gRPC
  relays the 503); over gRPC, `Generate` answers an error with the status 503
  and a `Session` a `Rejected` item with the code `OVERLOADED`. Nothing a
  client got is continued on other weights. The server logs how many it
  ended. An offline `LLMEngine.generate` returns such a request's output
  with the finish reason `server_abort: <why>`, for its caller to send
  again.
- Requests that come while the weights are stopped wait, and run once they
  are in use again. If the daemon goes meanwhile, nothing will put them to
  use: the server ends those requests, and every one that comes later, the
  same way (503, `server_abort`), until it is restarted.
- After a `load` the server has forgotten its cached prefixes.

## `stop` and `restore`

`stop` takes the weights out of use without ending the servers or the
daemon, for whoever is about to change what they serve or wants them idle.
The servers run nothing until a `load` (one of the checkpoint held is enough)
or a `restore`. The daemon exits once no server is connected.

`restore` puts the weights back as their load left them without reading the
whole checkpoint again, for whatever was done to them since (experts EPLB
moved, a write that should not have happened):

1. The servers hold their engines. No request ends.
2. Each undoes what its components did (EPLB moves every expert back to its
   initial placement and forgets the load it has seen).
3. The daemon compares every storage with the checksum it took at the load.
4. The groups of modules that hold a storage that still differs are written
   again from the checkpoint held, in place, as a `load` writes (everything,
   if a server could not undo; and if that write is refused, the servers stay
   stopped): the requests end first, as for a `load`. If nothing differs,
   nothing is written and no request ends. A write of only some groups is
   refused when the files of the checkpoint held have changed since its
   load: `load` it instead.

It answers what was undone (`undone`), how many storages differed
(`storages_differed`) and how many bytes were written (`bytes_rewritten`).

## EPLB

With EPLB the servers move the expert weights they map.

- The daemon of such a launch serves that launch alone. Another launch on its
  GPUs fails, as with any daemon it cannot use; one that comes while the
  launch before is still going, or during a `load`, waits for it.
- The servers tell the daemon which layers' experts they are moving and where
  they have put them. The next launch starts EPLB from the placement the last
  one left; only layers that were being moved when it died are written again
  from the checkpoint, at their initial placement. If that write fails or is
  refused (the checkpoint's files have changed since), or a `stop` was under
  way when the launch went, the daemon gives its weights to no launch: the
  next one replaces it.
- After a `load` the servers start EPLB again from the placement a load
  leaves. A `load` of the checkpoint held changes nothing and keeps the
  placement.

## Not in this version

Each is refused or goes without the cache today, as said above, and is to
come by itself:

- `load` with mono kernels on;
- `load` for a launch with a drafter (its weights written too, and what a
  draft makes of them on first use made again);
- `load` for DeepSeek-V4.1 (its Engram tables held by the daemon and written
  by a `load`);
- `load` for a model with a post-load hook (the hook run again, and its
  graphs captured again, after the write);
- `stop` and `load` with a KV connector;
- the cache under pipeline parallelism and with streaming online
  quantization;
- other ways to treat the requests a server has at a `load` than ending
  them;
- one writer of served weights: an RL runner (`atom/rollout`) writes the
  tensors a trainer sends into its own weights, and goes without the cache;
  a `load` is the daemon's, from a checkpoint, for every server on it.

## Known limits

- **No rollback.** A `load` that fails after the servers stopped leaves
  weights of neither checkpoint, and the servers stopped until another `load`
  (status 500).
- **No timeout on a `load`.** It waits for its writing processes without one.
  If one hangs without exiting (a checkpoint on a mount that stopped
  answering), the call does not return, and once the servers have stopped
  they stay stopped: stop the daemon (`shutdown --force`) and start the
  servers again.
- **The memory check is an estimate, and a low one.** A group of modules
  takes memory of its own only for what loading reshapes; the rest is
  written where it is held. Before any server stops, each GPU must have free
  that much for the modules that load together first, twice that much for
  the largest group, and 2 GiB. On DeepSeek-V4-Flash, the one model it was
  looked at on, that is 2.10 GiB, and a writing process allocated up to
  2.97 GiB of its own (the log of a `load` says both figures). A GPU with
  less free than the write takes passes the check and fails in the write,
  as above.
- **What shows only while it is written.** A checkpoint whose load leaves
  another value in a host tensor or a plain attribute of a module that the
  first load set too, changes other globals than the held one's did or an
  environment variable, or writes nothing to a parameter the held one's
  wrote, is not refused: the write fails after the stop, as above. What its
  load sets where the first one set nothing is not seen: the servers keep
  what they have. A load that unties a parameter two groups of modules share
  is not looked for.
- **The Atomesh frontend.** A launch behind it follows a `stop` or a `load`
  asked of another server on its daemon, but has no `/model_weight/*` routes
  of its own.
- **Stopped servers look healthy.** Requests wait while the weights are
  stopped, and `/health` reports the engine processes, not the weights. Poll
  `GET /model_weight/status` (`stopped`, `server_not_resumed`). Only once the
  daemon has gone while they are stopped does `/health` answer 503.
- **Copies made after the load.** A copy of a weight that a module makes
  later, in a forward, stays the old checkpoint's, and nothing detects it.
  The ones known refuse a `load` (above); other models' modules have not been
  looked through.
- **Tokenizer and templates.** The tokenizer, chat template and generation
  config stay those of the checkpoint the server started with.
- **No authentication**, as on ATOM's other routes: whoever reaches the port
  can stop the weights or load any directory the daemon can read (read as
  data: none of its code runs).
- **One container.** A daemon and the servers that use it run in one
  container: its sockets are in that container's `/tmp`, and it is stopped by
  process id.
- **Two launches seconds apart.** A daemon is seen once it holds its GPUs. A
  second launch on the same GPUs that starts before that starts a daemon of
  its own, and one of the two launches then gets no daemon's weights (it
  loads from disk, or fails with the reason). Start the second once `status`
  shows the daemon.
- **The idle hour.** The daemon keeps its GPU and host memory for an hour
  after the last server has gone; the time is fixed. The `shutdown` command
  frees it at once.
