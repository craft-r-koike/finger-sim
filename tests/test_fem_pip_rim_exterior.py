"""接触候補に含めなかった中央索の面を、正の離隔で除外する。"""

import numpy as np
import pytest

from fingersim.fem.pip import rim_exterior as ex


def plate():
    return np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 3.0, 0.0], [0.0, 3.0, 0.0]])


def test_translated_panels_are_compared_at_the_same_time():
    a = np.array([[plate(), plate() + [1.0, 1.0, 10.0]]])
    for sign in (-1.0, 1.0):
        b = a + [0.0, 0.0, 0.2 * sign]
        r = ex.separation(a, b)
        assert r.separated and r.lower_mm == pytest.approx(0.2)
    e = a.copy()
    e[0, 0, :, 2] += 0.7
    e[0, 1, :, 2] -= 0.2
    assert ex.separation(a[:, :1], e[:, :1]).separated and ex.separation(a[:, 1:], e[:, 1:]).separated
    assert not ex.separation(a, e).separated


def test_oblique_faces_separated_with_overlapping_boxes():
    a = plate()
    a[:, 2] = a[:, 0]
    b = a + [0, 0, 0.2]
    z = ex.separation(a[None, None], b[None, None])
    assert z.separated and z.visited > 1 and z.lower_mm == pytest.approx(0.2 / np.sqrt(2.0))
    b[-1, 2] -= 1
    assert not ex.separation(a[None, None], b[None, None]).separated


def test_rotating_panels_need_more_than_one_separating_axis_in_time():
    a = plate()
    b = a[:, [0, 2, 1]] * [1, -1, 1]
    x = np.array([[a, b]])
    y = np.array([[a + [0, 0, 0.3], b + [0, -0.3, 0]]])
    assert not ex.separation(x, y, max_depth=0).separated
    r = ex.separation(x, y)
    assert r.separated and r.depth > 0 and 0 < r.lower_mm <= 0.3 / np.sqrt(2.0)


def test_all_rows_and_both_sides_are_included():
    grid = np.arange(24).reshape(1, 3, 8)
    mount = np.stack((grid[0, :, 4:] + 24, grid[0, :, 4:]))
    x = np.column_stack((np.arange(48) % 8, np.arange(48) // 8 % 3, np.arange(48) // 24))
    a, b = ex.outside(x, grid, mount, 2, 1)
    assert a.shape == (2, 4, 3) and b.shape == (8, 4, 3)
    np.testing.assert_array_equal(b[:, 0, 0], [0, 1, 5, 6] * 2)
    assert ex.inspect(x, grid, mount, 2, 1).pairs == 16
    assert not ex.inspect(x, grid, mount, 2, 0).separated
    info = ex.inspect(x, grid, mount, 4, 3)
    assert info.pairs == 0 and info.lower_mm is None and info.separated
    for f, t in ((5, 2), (2, 4), (0, 1), (1, -1), (1, True)):
        with pytest.raises(ValueError):
            ex.inspect(x, grid, mount, f, t)
