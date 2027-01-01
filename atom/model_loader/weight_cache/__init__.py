# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Keep a model's processed weights on the GPU across server restarts.

A daemon (daemon.py) loads each GPU's shard once in a process of its own; its
main process serves them all on one socket (transport.py). A server launch's
main process finds the daemon that serves it, or starts or replaces one, once
(session.py); its rank processes build their model on meta and map their
GPU's weights over CUDA IPC (client.py). The cache key (key.py) is the
checkpoint, the shard and the settings listed there as deciding the weights;
what loading produced is found by diffing before and after it (export.py).
preload.py holds what a launch and a daemon share: the launch's record,
starting and stopping a daemon. ``stop``, ``load`` and ``restore`` (a server
asks them of its daemon: ``session.change_weights``) act on the weights a
daemon holds: the servers that have them stop using them, and go on once
another checkpoint of the model is written into them, or once they are as
their load left them. The write in place is the daemon's (daemon.py: ``_load``,
``_restore``, a process a GPU that loads a group of modules at a time), and
transport.py holds the stopping and resuming of the servers around it. A
parallel first start (``ATOM_PRELOAD=parallel``) is that write on a daemon's
first load: its ranks hand out placeholders, and ``daemon._fill`` writes the
checkpoint into them while the launch that started it starts.

What the rest of ATOM calls: ``daemon.run_daemon``, ``session.change_weights``,
``weights_status``, ``server_state`` and ``lost`` (the API server),
``session.open_session`` (it records the launch: ``preload.record_launch``,
and leaves what it found in the engine's Config, ``weight_cache_session``,
for its ranks), ``serve_notices`` and ``close_session`` (the engine that
opened the session),
and from ``client`` (the model runner)
``load_from_cache`` and ``load_drafter_from_cache``: a rank's model and
drafter with the daemon's weights (None: the runner reads the checkpoint);
``daemon_load_extra``: what that daemon's process holds on the GPU beside
them; ``disk_drafter_refusal``; from ``preload`` ``mono_refusal``; and from
``export`` ``run_post_load_hooks`` and ``post_load_refusal`` (the modules'
``post_load`` hooks).

What it calls: a load from the daemon hands EPLB, if it runs, a move listener
that tells the daemon where the experts go, and the placement to start from
(``add_eplb_move_listener``, ``set_eplb_start_placement``).
"""
