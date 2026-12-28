"""閉曲面の巻き数、距離と逆符号の判定を別の式で確認する。"""

import runpy
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip import surfaces

api = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-winding.py"))


def box():
    z, y, x = np.mgrid[:2, :2, :2]
    return np.stack((x, y, z), axis=-1).astype(float)


@pytest.mark.parametrize(
    "q,d,where",
    [
        ([1.2, 0.13, 0.42], 0.2, "face"),
        ([1.3, 1.4, 0.25], 0.5, "edge"),
        ([2, 3, 3], 3.0, "vertex"),
    ],
)
def test_outside_projection_uses_triangle_interior_edge_and_vertex(q, d, where):
    v, f, _ = surfaces.surface(box())
    distance, _, p, kind, aspect = api["nearest"](np.array(q), v[f])
    assert (distance, kind) == (pytest.approx(d), where)
    assert aspect >= 1
    np.testing.assert_allclose(p, np.minimum(q, 1.0))
    assert api["angular_sum"](q, v[f]) == pytest.approx(0.0)


def test_direct_winding_rejects_inconsistent_orientation_and_degenerate_face():
    v, f, _ = surfaces.surface(box())
    q = np.array([0.15, 0.45, 0.3])
    assert api["angular_sum"](q, v[f]) == pytest.approx(1.0)
    assert api["angular_sum"](q, v[f[:, ::-1]]) == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="退化"):
        api["nearest"](q, np.zeros((1, 3, 3)))


@pytest.mark.parametrize("within", [False, True])
def test_proof_checks_unsigned_distance_ray_counts_and_solid_angle(within):
    v, f, _ = surfaces.surface(box())
    p = np.array([0.13 if within else -0.13, 0.42, 0.46])
    d, j, near, _, _ = api["nearest"](p, v[f])
    raw = d if within else -d
    row = dict(
        source="inner",
        step=3,
        angle_deg=23,
        fraction=None,
        sample=2,
        inside=within,
        pseudonormal_mm=raw,
        winding=float(within),
        crossings=[int(within)] * 3,
    )
    args = ("outer", v[f], p, (raw, j, near, np.ones(3)))
    r = api["witness"](row, *args)
    assert r["signed_mm"] == pytest.approx(-raw)
    for k, t in (("winding", 0.5), ("pseudonormal_mm", 2 * raw), ("crossings", [1, 0, 1]), ("inside", not within)):
        with pytest.raises(ValueError):
            api["witness"](dict(row, **{k: t}), *args)
    with pytest.raises(ValueError, match="距離"):
        api["witness"](dict(row, pseudonormal_mm=raw * 1.1), *args[:-1], (raw * 1.1, j, near, np.ones(3)))


@pytest.mark.parametrize("medial", [False, True])
def test_sampling_uses_the_same_grid_order_and_excludes_the_target(medial):
    target = box()
    inner = np.stack([target[0], target.mean(axis=0), target[-1]]) * 0.2
    grids = {"a": inner + 0.2, "b": target, "c": inner + 0.5, "d": inner + 1.2}
    _, _, points, names = api["sample_frame"](grids, "b", medial)
    expected = inner[1].reshape(-1, 3) if medial else surfaces.surface(inner)[2]
    assert names == ["a"] * len(expected) + ["c"] * len(expected)
    np.testing.assert_allclose(points, np.vstack((expected + 0.2, expected + 0.5)))


def test_one_layer_attachment_swept_check_uses_average_of_both_faces():
    outer = box()
    support = 0.2 + outer * 0.5
    _, _, points, names = api["sample_frame"]({"central": outer, "interface": support}, "central", True)
    assert names == ["interface"] * 4
    np.testing.assert_allclose(points, support.mean(axis=0).reshape(-1, 3))
