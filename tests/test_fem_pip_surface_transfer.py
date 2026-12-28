"""投影先の面積換算と法線力。圧力の判定には混ぜない。"""

from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip import surface_transfer as tr
from fingersim.fem.pip.edge_contact import quad_weights

source = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]])
n = np.array([[0.0, 0.0, 1.0]])
m = np.array([[0.6, 0.0, -0.8]])
uv = np.array([[0.5, 0.5]])
gap = np.array([0.02])
a = np.array([[0, 1, 2, 3]])
b = a + 4


def test_curved_target_area_from_projected_point_differences():
    y = source.copy()
    y[0, 2, 2] = 0.6
    u, v, _ = tr.tangents(y, uv)
    normal = np.cross(u, v)
    normal /= tr.norm(normal)[:, None]
    center = (quad_weights(*uv.T) @ y - gap[:, None] * normal).reshape(-1, 3)
    ratio = tr.projected_area(y, uv, gap, normal, m)

    def project(st):
        point = (quad_weights(*st.T) @ y).reshape(-1, 3)
        du, dv, _ = tr.tangents(y, st)
        axis = np.cross(du, dv)
        distance = tr.dot(point - center, m) / tr.dot(axis, m)
        return point - distance[:, None] * axis

    h = 1.0e-5
    U, V = [(project(uv + h * d) - project(uv - h * d)) / (2 * h) for d in np.eye(2)]
    np.testing.assert_allclose(ratio, tr.norm(np.cross(U, V)) / tr.norm(np.cross(u, v)), rtol=1e-9)
    assert abs(ratio[0] + 1 / tr.dot(normal, m)[0]) > 1e-6


def test_parallel_plane_differential_has_no_sliding_for_infinitesimal_rotation():
    x = np.vstack([source[0], source[0] - gap[0] * n])
    R = np.array([[0.0, -0.4, 0.1], [0.4, 0.0, -0.3], [-0.1, 0.3, 0.0]])
    motion = tr.Motion(x @ R.T + [0.2, 0.3, 0.4], 0.25, 0.02)
    f = motion.tangent(source, a, b, uv, uv, n, gap)
    np.testing.assert_allclose(f, 0, atol=1e-14)


def test_tilt_friction_and_area_change_sum_in_both_directions():
    dest = source[0].copy()
    dest[:, 2] = 0.75 * (dest[:, 0] - 0.5) - gap[0]
    x = np.vstack([source[0], dest[::-1]])
    d = np.zeros_like(x)
    d[:4, 0] = 0.03
    motion = tr.Motion(d, 0.2, 0.04)
    left = SimpleNamespace(compression=np.array([0.3]), normal=n)
    right = SimpleNamespace(compression=np.array([0.9]), normal=m)
    area, load = np.array([0.1]), np.array([0.15])
    result = tr.transfer(motion, x, a, b, uv, uv, area, load, gap, left, right)
    reverse = tr.transfer(motion, x, b, a, uv, uv, area, load, gap, right, left, rev=True)
    np.testing.assert_array_equal(result, np.hstack(np.split(reverse, 2, axis=1)[::-1]))
    original = dict(
        active_area_mm2=0.1,
        normal_N=0.15,
        primary_MPa=0.3,
        primary_abs_diff_MPa=1.2,
        secondary_MPa=0.9,
        secondary_abs_diff_MPa=0.6,
    )
    r = tr.summary(result[0], original)
    assert r["mapped_secondary_area_mm2"] == pytest.approx(0.125)
    assert r["mapped_secondary_tilt_N"] == pytest.approx(-0.03)
    assert r["mapped_secondary_friction_N"] == pytest.approx(-0.15 * 0.6 * 0.12)
    assert r["mapped_secondary_area_effect_N"] == pytest.approx(-0.025 * 0.9)
    assert r["mapped_secondary_load_N"] == pytest.approx(0.15 * (0.8 - 0.6 * 0.12))
    assert r["mapped_primary_mismatch_L1_N"] == pytest.approx(0.12)
    assert r["mapped_secondary_mismatch_L1_N"] == pytest.approx(abs(0.15 * (0.8 - 0.6 * 0.12) - 0.125 * 0.9))
    with pytest.raises(ValueError, match="再現"):
        tr.summary(result[0], original | {"normal_N": 0.16})


def test_no_silent_fallback_if_offset_surface_inverts_or_normal_not_opposed():
    for bad in (n, np.array([[0.0, 1.0, 0.0]]), -n * np.nan):
        with pytest.raises(ValueError, match="法線"):
            tr.projected_area(source, uv, gap, n, bad)
    warped = source.copy()
    warped[0, 2, 2] = 4.0
    with pytest.raises(ValueError, match="反転"):
        tr.projected_area(warped, uv * 0, np.array([0.5]), n, -n)
    for mu, r in ((-1, 1), (np.inf, 1), (0.1, 0)):
        with pytest.raises(ValueError):
            tr.Motion(source[0], mu, r)
