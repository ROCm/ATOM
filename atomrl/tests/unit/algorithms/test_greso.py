# SPDX-License-Identifier: MIT
import pytest
from atomrl.algorithms.greso import GRESOPrefilter
from atomrl.core.config import DAPOConfig, GRESOConfig


def test_disabled_default():
    assert not DAPOConfig().prefilter.enabled


def test_history():
    s = GRESOPrefilter(GRESOConfig(), 42)
    assert s.select(1)
    s.observe([1, 2], [1, 1, 0, 0])
    assert s.history == {1: 1, 2: -1}
    s.observe([1, 2], [0, 0, 1, 0])
    assert s.history == {1: -1}
    with pytest.raises(ValueError):
        s.observe([1], [0.5, 1])


def test_skip_and_restore():
    s = GRESOPrefilter(GRESOConfig(), 42)
    s.observe([1, 1], [1] * 4)
    state = s.state_dict()
    expected = [s.select(1) for _ in range(1000)]
    assert 200 < sum(expected) < 300
    s.load_state_dict(state)
    assert expected == [s.select(1) for _ in range(1000)]
    assert s.select(1, force=True)
    assert s.end_step()["prefilter/fallback_count"] == 1


@pytest.mark.parametrize("separate", [True, False])
def test_controller(separate):
    s = GRESOPrefilter(GRESOConfig(separate_easy_hard=separate), 42)
    s.observe([1], [0, 0])
    s.end_step()
    assert s.prob["easy"] == (0.51 if separate else 0.49)
    assert s.prob["hard"] == 0.49
    s.end_step()
    assert s.prob["hard"] == 0.49
