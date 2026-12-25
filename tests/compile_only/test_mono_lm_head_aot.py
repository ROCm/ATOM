# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The mono LM head's background build (``atom.mono.lm_head.aot``) where
FlyDSL is real: its kernels and keys pickled into a build process
(``aot_preload._spawn_build``) by reference, functions included. The rest
of its host tests are in tests/test_mono_lm_head_ratio.py."""

import pickle
from unittest.mock import Mock

from atom.mono.lm_head import aot, plan, ratio_launch
from atom.mono.lm_head import kernel as lk
from atom.mono.lm_head.ratio_plan import filter_variant_builds
from atom.mono.runtime import aot_preload

# the V4.1-Flash head at TP8, a request of five drafts and its bonus
VOCAB_SHARD_SIZE, HIDDEN, TP, NUM_TOKENS_PER_REQ = 129280 // 8, 5120, 8, 6


def _key(ratio=None):
    num_tokens = 2 * NUM_TOKENS_PER_REQ
    plan_for_head = plan.VerifyHeadPlan(
        vocab_shard_size=VOCAB_SHARD_SIZE,
        hidden=HIDDEN,
        tp_size=TP,
        max_num_tokens=48,
        norm_eps=1e-6,
        num_tokens_per_req=NUM_TOKENS_PER_REQ,
        ratio_builds=() if ratio is None else (ratio,),
    )
    if ratio is None:
        return plan_for_head.picks.get(num_tokens)
    keys = plan_for_head.ratio.get(num_tokens)
    return keys[0] if keys else None


def test_the_kernels_reach_the_build_process():
    ratio = filter_variant_builds(NUM_TOKENS_PER_REQ, 1024, False)[-1]
    for key, abi in ((_key(), lk.ABI), (_key(ratio), ratio_launch.ABI)):
        spec = aot.cache_for(key)
        cache, sent = pickle.loads(pickle.dumps((spec, key)))
        assert cache == spec and sent == key
        assert cache.entry_key(sent) == spec.entry_key(key)
        assert cache.abi(sent) is abi


def _started(monkeypatch, tmp_path, keys, *, single=False, refused=False):
    monkeypatch.setattr(aot_preload.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        aot_preload, "launcher_for", lambda spec, key, device: spec.name
    )
    loader = (
        aot_preload.AotPreloader(aot.PICKS, keys) if single else aot.preloader(keys)
    )

    monkeypatch.setattr(aot_preload.torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(aot_preload.torch.cuda, "current_stream", lambda device: None)
    monkeypatch.setattr(aot_preload, "_builders", lambda: 1)
    child = Mock()
    child.wait.return_value = 0
    spawn = Mock(return_value=child)
    monkeypatch.setattr(aot_preload, "_spawn_build", spawn)
    monkeypatch.setattr(aot_preload, "_load", lambda handle, args: True)

    def path(spec, key):
        return tmp_path / (spec.name + str(key.num_tokens))

    monkeypatch.setattr(aot_preload, "_verdict_path", path)
    path(aot.PICKS, keys[0]).write_bytes(pickle.dumps((None, ["picks"])))
    if len(keys) > 1:
        why = "refused" if refused else None
        path(aot.RATIO, keys[1]).write_bytes(pickle.dumps((why, ["ratio"])))
    loader.start()
    assert loader._done.wait(5)
    spawn.assert_called_once_with(loader.spec, keys, 0)
    return loader


def test_single_cache_starts_its_worker(monkeypatch, tmp_path):
    key = _key()
    loader = _started(monkeypatch, tmp_path, [key], single=True)
    assert loader.launchers([key]) == {key: aot.PICKS.name}


def test_one_queue_routes_mixed_keys_to_their_own_cache(monkeypatch, tmp_path):
    picks = _key()
    ratio = _key(filter_variant_builds(NUM_TOKENS_PER_REQ, 1024, False)[0])
    keys = [picks, ratio]
    loader = _started(monkeypatch, tmp_path, keys)
    job = pickle.loads(pickle.dumps(loader.spec))
    assert loader.keys == keys
    assert [job.for_key(k) for k in keys] == [aot.PICKS, aot.RATIO]
    assert loader.launchers([picks]) == {picks: aot.PICKS.name}
    assert loader.launchers([ratio]) == {ratio: aot.RATIO.name}
    assert loader.names(keys) == ["picks", "ratio"]
    loader = _started(monkeypatch, tmp_path, keys, refused=True)
    assert loader.launchers([ratio]) is False
    assert loader.launchers([picks]) == {picks: aot.PICKS.name}
