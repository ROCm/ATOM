from types import SimpleNamespace

from atom.model_engine.model_runner import ModelRunner


class _Ev:
    def __init__(self):
        self.synced = 0

    def synchronize(self):
        self.synced += 1


def test_wait_deferred_output_waits_only_when_owed():
    ev = _Ev()
    owed = {"v": False}
    proc = SimpleNamespace(owes_prev_output=lambda: owed["v"], token_ids_cpu=[(None, ev, None)])
    runner = SimpleNamespace(tokenID_processor=proc)
    assert ModelRunner.wait_deferred_output(runner) is False
    assert ev.synced == 0
    owed["v"] = True
    assert ModelRunner.wait_deferred_output(runner) is True
    assert ev.synced == 1
    assert proc.token_ids_cpu  # not taken
