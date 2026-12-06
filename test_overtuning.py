"""Checks for the trajectory metrics and the search-space encoding."""
import math

import numpy as np

import overtuning as ot


def test_trajectory_hand_example():
    # validation keeps improving; test improves, then gets worse at the last incumbent
    val = [0.50, 0.40, 0.45, 0.30, 0.20]
    test = [0.50, 0.42, 0.10, 0.35, 0.44]
    inc, test_inc, over = ot.incumbent_trajectory(val, test)
    assert inc.tolist() == [0, 1, 1, 3, 4]
    assert np.allclose(test_inc, [0.50, 0.42, 0.42, 0.35, 0.44])
    assert np.allclose(over, [0, 0, 0, 0, 0.09])
    # gain over the first incumbent = 0.50 - 0.35 = 0.15; overtuning 0.09 -> 0.6
    assert math.isclose(ot.relative_overtuning(test_inc), 0.09 / 0.15)


def test_ties_keep_earlier_incumbent():
    inc, _, _ = ot.incumbent_trajectory([0.3, 0.3, 0.2], [1.0, 0.0, 0.5])
    assert inc.tolist() == [0, 0, 2]


def test_relative_overtuning_nan_without_gain():
    assert math.isnan(ot.relative_overtuning([0.3, 0.3, 0.3]))


def test_encode_decode_roundtrip():
    rng = np.random.default_rng(0)
    for learner in ot.LEARNERS:
        for _ in range(50):
            cfg = ot.decode(learner, rng.random(len(ot.SPACES[learner])))
            again = ot.decode(learner, ot.encode(learner, cfg))
            for k, v in cfg.items():
                if isinstance(v, float):
                    assert math.isclose(v, again[k], rel_tol=1e-9), (learner, k)
                else:
                    assert v == again[k], (learner, k)


def test_defaults_inside_space():
    for learner in ot.LEARNERS:
        u = ot.encode(learner, ot.DEFAULTS[learner])
        assert np.all((u >= 0) & (u <= 1))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all checks passed")
