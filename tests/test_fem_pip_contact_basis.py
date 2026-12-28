"""別の接触点の配分が同じ力になる場合、異なる場合、制約違反を分ける。"""

import runpy
from pathlib import Path

import numpy as np
import pytest

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/check-pip-contact-basis.py"))


def test_identical_power_for_different_multipliers():
    # 区間両端での節点反力を、中央の一点からも同じ比で与えられる。
    gradients = np.array([[-1.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 1.0], [-0.5, -0.5, 0.5, 0.5]])[:, :, None] * np.array(
        [0.0, 0.0, 1.0]
    )
    ids, B = api["scatter"](np.tile([1, 2, 4, 5], (3, 1)), gradients, 2)
    np.testing.assert_array_equal(ids, [1, 2, 4, 5])
    da = np.array([1.0, 1.0, -2.0])
    A = B.sum(1).reshape(3, -1)
    stats, null = api["decompose"](A, da)
    assert stats["rank"] == 2 and stats["nullity"] == 1
    assert stats["force_difference_N"] == 0 and stats["effective_N"] < 1e-14
    np.testing.assert_allclose(null, da)
    stats, null = api["decompose"](A, np.array([1.0, -1.0, 0.0]))
    assert stats["force_difference_N"] == 2 and np.linalg.norm(null) < 1e-14
    assert np.allclose(B.sum((1, 2)), 0)


def test_separate_tractions_and_checks():
    # 共有点に反対向きの力があれば、全節点では相殺しても別々の物体で検出できる。
    j = np.array([[3, 3], [3, 3]])
    q = np.array([[[1, 0, 0], [-1, 0, 0]], [[0, 1, 0], [0, -1, 0]]])
    ids, B = api["scatter"](j, q, 1)
    d = np.array([1.0, 2.0])
    assert api["decompose"](B.sum(1).reshape(2, -1), d)[0]["nullity"] == 2
    assert api["decompose"](B.reshape(2, -1), d)[0]["nullity"] == 0

    def verify(mask=(True, True), gap=(0.0, 0.0), force=0.0, mu=d):
        return api["test_multipliers"](B, ids, mu, np.array(gap), np.array(mask), np.zeros((4, 3)) + force)[1]

    assert verify()["accepted"]
    assert not verify(mask=(True, False))["accepted"]
    assert not verify(force=2e-9)["accepted"]
    assert not verify(gap=(1e-9, 0))["accepted"]
    assert not verify(mu=-d)["accepted"]
    with pytest.raises(ValueError):
        api["scatter"](j, q, 0)
    with pytest.raises(ValueError):
        api["decompose"](np.array([[np.nan]]), np.ones(1))


def test_surface_depth_change_uses_actual_tendon_layers():
    pair = api["peak"]["field"]["depth_pair"]
    a = dict(tip_depth=6, tendon_depth=0)
    b = dict(tip_depth=6, tendon_depth=4)
    assert pair(a, a) == (a, a)
    x, y = pair(a, b)
    assert x["tendon_depth"] == 6 and y["tendon_depth"] == 4
    assert a["tendon_depth"] == 0
