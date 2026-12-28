import numpy as np
import pytest

from fingersim.fem.pip import rim_extent
from fingersim.fem.pip.constitutive import CORNERS

X = (CORNERS + 1) / 2


def test_half_cube_edges_signs_and_degenerate_slopes():
    slope = [
        [0, 0, 0],
        [0, 0, 0],
        [-1, 0, 0],
        [1, 1, 0],
        [1, 1, -1],
        [1, 1, 1],
        [3, 1e-16, 1e-22],
        [1, 1, 0],
        [1, 0, 0],
    ]
    np.testing.assert_allclose(
        rim_extent.half_cube(slope, [0, 1, -0.25, 0.5, -0.5, 0.5, -0.75, 0, 0.5]),
        [0, 1, 0.25, 7 / 8, 1 / 6, 5 / 6, 0.25, 0.5, 1],
    )
    with pytest.raises(ValueError):
        rim_extent.half_cube([[np.inf, 0, 0]], [0])


def test_constant_and_positive_det():
    r = np.stack((X, X * 2, X))
    s = r.copy()
    s[:, :, 0] *= np.array([0.25, 0.125, 0.5])[:, None]
    a = rim_extent.extent(r, s, 0.25)
    assert a.boxes == 3 and a.level == 0
    np.testing.assert_allclose(a.reference, [[0, 0], [8, 8], [0, 0]])
    np.testing.assert_allclose(a.current, [[0, 0], [1, 1], [0, 0]])
    with pytest.raises(ValueError):
        rim_extent.extent(r, -s, 0.25)
    with pytest.raises(ValueError):
        rim_extent.extent(r, s, 0)


def _compare(ref, cur, initial, now):
    r = rim_extent.extent(ref[None], cur[None], 0.1, rtol=0.003)
    for bounds, expected in [(r.reference, initial), (r.current, now)]:
        a, b = bounds[0]
        assert a <= expected + 1.0e-13 and b >= expected - 1.0e-13
        assert b - a <= b * 0.003
    return r


def test_linear_and_nonuniform_weight():
    s = X.copy()
    s[:, 0] *= 0.05 + 0.2 * X[:, 2]
    _compare(X, s, 0.25, 0.01875)
    r = X.copy()
    r[:, 0] *= 0.9 + 0.1 * X[:, 2]
    z = 0.04 / 0.19
    _compare(r, s, 0.9 * z + 0.05 * z * z, 0.05 * z + 0.1 * z * z)


def test_curved_interface_and_precision_budget():
    s = X.copy()
    s[:, 0] *= 0.05 + 0.2 * X[:, 1] * X[:, 2]
    a = 0.25
    F = a * (1 - np.log(a))
    integral = a * a * (0.25 - 0.5 * np.log(a))
    _compare(X, s, F, 0.05 * F + 0.2 * integral)
    with pytest.raises(RuntimeError):
        rim_extent.extent(X[None], s[None], 0.1, max_level=0)
    with pytest.raises(RuntimeError):
        rim_extent.extent(X[None], s[None], 0.1, max_active=2)


def test_vertex_quadrature_preserves_volume_and_moments():
    from fingersim.fem.pip import rim_subcells

    p = rim_subcells.Partition(np.arange(2), np.zeros((2, 3)), np.ones((2, 3)), 0, 0.4)
    q = rim_subcells.refine_vertices(p, [0, 0], [[1, 0, 1], [0, 0, 0]], 3)
    assert len(q.element) == 2 + 7 + 2 * 2 * 7
    assert q.element[-1] == 1
    assert q.radius.min() == 1 / 8
    v = q.radius.prod(1)
    for d in range(3):
        np.testing.assert_allclose(np.bincount(q.element, weights=v * q.center[:, d]), 0, atol=1e-15)
        val = q.center[:, d] ** 2 + q.radius[:, d] ** 2 / 3
        np.testing.assert_allclose(np.bincount(q.element, weights=v * val), 1 / 3, atol=1e-15)
    for e, corner in [([0], [[1, 0.5, 1]]), ([2], [[0, 0, 0]]), ([1, 1], [[0, 0, 1], [0, 0, 1]])]:
        with pytest.raises(ValueError):
            rim_subcells.refine_vertices(p, e, corner, 1)


def test_inverted_only_counts_reference_and_reports_zero_sets_separately():
    r = np.stack((X, X, X, X))
    s = r.copy()
    s[1, :, 2] *= -1
    s[2, :, 2] *= X[:, 0] - 0.003
    s[3, :, 2] = 0
    inv = rim_extent.inverted(r, s)
    np.testing.assert_allclose(inv.reference, [[0, 0], [1, 1], [0.003, 0.003], [0, 0]], atol=1e-14)
    assert not hasattr(inv, "current")
    with pytest.raises(ValueError):
        rim_extent.inverted(r, s[:1])
    with pytest.raises(ValueError):
        rim_extent.extent(r, s, 0.05)


def test_inversion_weighted_by_initial_volume():
    r, s = X.copy(), X.copy()
    r[:, 2] *= 1 + X[:, 0]
    # y 方向に不変で、変形後の行列式が x − 0.2。反転した部分は初期体積 0.22。
    s[:, 2] *= X[:, 0] - 0.2
    a = rim_extent.inverted(r[None], s[None], rtol=1e-6)
    lo, hi = a.reference[0]
    assert lo <= 0.22 <= hi and hi - lo < 0.22e-6
    with pytest.raises(RuntimeError):
        rim_extent.inverted(r[None], s[None], rtol=1e-6, max_level=0)


def test_inverted_corner_exact_coordinates():
    from fractions import Fraction

    x = X.copy()
    x[:, 2] *= X[:, 0] - 1 / 128
    for y in range(2):
        for z in range(2):
            for i in range(2):
                assert rim_extent.corner_ratio(X, x, (i, y, z)) == i - Fraction(1, 128)
    with pytest.raises(ValueError):
        rim_extent.corner_ratio(X, x, [1, 2, 1])
    with pytest.raises(ValueError):
        rim_extent.corner_ratio(-X, x, [1, 0, 1])


def test_corner_change_permutation_and_translation():
    # 初期格子は単位立方体。局所 t 軸だけが反転から正に変わり、s 軸は伸びる。
    for side in ((0, 0, 0), (1, 0, 1), (1, 1, 1)):
        a = X * [1.0, 1.0, -0.25]
        b = X * [1.0, 3.0, 0.75] + [2, -5, 0.5]
        r = rim_extent.corner_changes(X, a, b, side)
        assert r["before_J"] == -0.25 and r["after_J"] == 2.25
        assert r["edge_r_J"] == 0 and r["edge_s_J"] == 0.5 and r["edge_t_J"] == 2.0
        assert r["edge_t_change_mm"] == 1.0


@pytest.mark.parametrize("axis", range(3))
def test_edge_fraction_finds_an_inversion_between_positive_corners(axis):
    u, v, w = X.T
    for a, b in ((0.375, 0.625), (0.5, 0.5), (0.5 - 2**-25, 0.5 + 2**-25)):
        # d=(v-a)(v-b)。初期体積比 1、端点はどちらも正。
        p = np.column_stack([u * (v - a), v, w * (v - b)])

        def roll(x):
            return np.roll(x, axis - 1, axis=-1)

        inds = [np.flatnonzero((X == q).all(axis=1))[0] for q in roll(X)]
        y = np.empty_like(X)
        y[inds] = roll(p)
        q = rim_extent.edge_ratio(X, y, roll([0.0, 0.5, 0.0]), axis)
        assert min(q["endpoints_J"]) > 0
        assert q["minimum_lower_J"] <= -((a - b) ** 2) / 4 <= q["minimum_upper_J"]
        assert q["minimum_upper_J"] - q["minimum_lower_J"] < 1.0e-14
        assert q["sample_J"] == -((a - b) ** 2) / 4
        assert q["negative_lower"] <= b - a <= q["negative_upper"]
        assert q["negative_upper"] - q["negative_lower"] < 1.0e-14
        with pytest.raises(ValueError):
            rim_extent.edge_ratio(y, X, roll([0.0, 0.5, 0.0]), axis)


def test_edge_fraction_accounts_for_reference_jacobian_and_reversed_axes():
    x = X.copy()
    x[:, 0] *= 1 + X[:, 1]
    for pos in (0.0, 0.375, 1.0):
        d = rim_extent.edge_ratio(x, X, [1, pos, 1])
        assert d["sample_J"] == pytest.approx(1 / (1 + pos))
        assert d["minimum_lower_J"] <= 0.5 <= d["minimum_upper_J"]
        assert d["negative_upper"] == 0
    assert rim_extent.edge_ratio(x, -X, [1, 0.5, 1])["negative_lower"] == 1
    with pytest.raises(ValueError):
        rim_extent.edge_ratio(X, x, [0.1, 0.2, 0.0])
    with pytest.raises(ValueError):
        rim_extent.edge_ratio(X, x, [0.0, 0.0, 0.0], 3)
