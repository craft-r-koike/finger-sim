"""接触の両側の要素辺・頂点への距離と二面角。"""

import runpy
import shutil
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip.contact_edges import Surface, statistics

here = Path(__file__).parents[1] / "tools"
api = runpy.run_path(str(here / "check-pip-contact-edges.py"))


def test_crease_changes_along_nonplanar_quad_and_excludes_open_edges():
    x = np.array([[-1.0, 0, 0], [0, 0, 0], [0, 1, 0], [-1, 1, 0], [1, 0, 0], [1, 1, -1]])
    f = np.array([[0, 1, 2, 3], [1, 4, 5, 2]])
    idx = np.array([0, 0, 1, 0])
    pt = np.array([[-0.04, 0.25, 0], [-0.05, 0.75, 0], [0.01, 0.5, -0.005], [-0.99, 0.4, 0]])
    for roll in range(4):
        s = Surface(x, np.roll(f, roll, axis=1))
        d, v, a = s.near(idx, pt)
        np.testing.assert_allclose(d, [0.04, 0.05, np.hypot(0.01, 0.005), 0.01])
        np.testing.assert_allclose(v[:2], [np.hypot(0.04, 0.25), np.hypot(0.05, 0.25)])
        np.testing.assert_allclose(a[:3], np.rad2deg(np.arctan([0.25, 0.75, 0.5])))
        assert np.isnan(a[-1])
        report = statistics(np.array([1.0, 1.0, 3.0, 5.0]), d, v, a)
        assert report["boundary_share"] == pytest.approx(0.5)
        assert report["convex_share"] == pytest.approx(0.5)
        assert report["edge_q90_mm"] == pytest.approx(0.04)
    for wrong in (np.stack([f[0], f[1, ::-1]]), f[[0, 1, 1]], np.array([[0, 1, 2, 2]])):
        with pytest.raises(ValueError):
            Surface(x, wrong)


@pytest.mark.skipif(not shutil.which("c++"), reason="接触の再積分に C++ が必要")
@pytest.mark.parametrize("triangles", [False, True])
def test_paired_and_single_projection_keep_face_pressure_and_distances(triangles):
    p = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    q = np.vstack([p, p - [0, 0, 0.03]])
    a = np.array([[0, 1, 2, 3]])
    b = np.array([[7, 6, 5], [7, 5, 4]]) if triangles else np.array([[7, 6, 5, 4]])
    t, e, z = api["distribution"](q, a, b, 1.0, np.array([10.0]), 8)
    assert e < 1e-12
    np.testing.assert_allclose(t[0], [1.0, 0.3, 0.09], atol=1e-12)
    r = api["describe"](z)
    assert r["first_boundary_share"] == pytest.approx(1.0)
    assert r["first_signed_mean_deg"] is None
    assert r["effective_mm2"] == pytest.approx(1.0)
    assert r["normal_N"] == pytest.approx(0.3)
    if triangles:
        assert r["first_mean_edge_mm"] > r["second_mean_edge_mm"]
        assert r["second_signed_mean_deg"] == pytest.approx(0.0)
    else:
        assert r["second_boundary_share"] == pytest.approx(1.0)
        assert r["first_mean_edge_mm"] == pytest.approx(r["second_mean_edge_mm"])
        np.testing.assert_allclose(z[:, 3], z[:, 6], atol=1e-12)
    q[4:, 2] = 0.01
    t, e, z = api["distribution"](q, a, b, 1.0, np.array([10.0]), 4)
    assert not t.any() and not api["describe"](z)["defined"]


def test_rank_face_samples_must_recover_both_load_and_area():
    viewer = runpy.run_path(str(here / "render-pip-pressure-scale.py"))
    sample = viewer["Cloud"](2)
    with pytest.raises(ValueError):
        sample.checked(0, 0, False)
    sample(np.array([1, 2]), np.array([[0.2, 0.3], [0.25, 0.1]]), np.array([0.6, 0.1]), np.array([1.0, 0.4]), 0)
    sample(np.array([2]), np.array([[0.5, 0.8]]), np.array([0.2]), np.array([0.15]), 1)
    with pytest.raises(ValueError):
        sample.checked(0.3, 0.54, True)
    np.testing.assert_allclose(sample.checked(0.3, 0.55, True), [[0.25, 0.9, 0.1, 0.4, 0], [0.5, 0.2, 0.2, 0.15, 1]])
    sample(np.array([2]), np.array([[0.5, 1.1]]), np.array([0.2]), np.array([0.15]), 1)
    with pytest.raises(ValueError):
        sample.checked(0.5, 0.7, False)


@pytest.mark.skipif(not shutil.which("c++"), reason="接触の再積分に C++ が必要")
def test_rank_face_sample_positions_and_reciprocal_projections_use_one_chart():
    viewer = runpy.run_path(str(here / "render-pip-pressure-scale.py"))
    # うち最初の20%のみが平行面と重なる。逆方向でも同一の主面へ戻す。
    p = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    q = np.vstack([p, p * [0.2, 1.0, 1.0] - [0, 0, 0.01]])
    sample = viewer["Cloud"](0)
    a, b = np.array([[0, 1, 2, 3]]), np.array([[7, 6, 5, 4]])
    t, _, _ = api["distribution"](q, a, b, 1.0, np.array([20.0]), 8, collect=sample)
    np.testing.assert_allclose(t[0, :2], [0.2, 0.04], rtol=1e-10)
    points = sample.checked(0.2, 0.04, False)
    for rev in (0, 1):
        r = points[points[:, -1] == rev]
        np.testing.assert_allclose(r[:, 2:4].sum(0), [0.1, 0.02], rtol=1e-10)
        assert r[:, 0].max() < 0.2
        np.testing.assert_allclose(np.average(r[:, :2], axis=0, weights=r[:, 2]), [0.1, 0.5], atol=1e-12)


def test_factorial_map_has_every_background_with_pressure_normalized_by_second_peak():
    mod = runpy.run_path(str(here / "render-pip-pressure-scale.py"))
    pairs = list(mod["labels"])
    table = []
    for key in pairs:
        for i, p in enumerate(pairs):
            for n in range(16):
                if n & (1 << i):
                    continue
                table.append(
                    dict(
                        start=n,
                        end=n + (1 << i),
                        axis=p,
                        quantity=key + "_p95_MPa",
                        reference_peak=2.0,
                        max_abs=0.6 if key == p else 0.01,
                        relative=0.3 if key == p else 0.005,
                        limit=0.1,
                        ok=str(key != p),
                        valid="True",
                        defined="True",
                        unmatched=0,
                    )
                )
    f = mod["factorial_curves"]
    t = f(table, pairs)
    for key in pairs:
        assert [r["failed"] for r in t[key]] == [8 * int(k == key) for k in pairs]
    bad = table[:-1]
    for z in (bad, bad + [table[0]], bad + [dict(table[-1], relative=0.2)], bad + [dict(table[-1], ok="True")]):
        with pytest.raises(ValueError):
            f(z, pairs)
