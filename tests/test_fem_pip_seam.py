"""縫合位置と交差点の取り違え、表面の向き、材料座標の検査。"""

import runpy
from pathlib import Path

import numpy as np
import pytest

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/check-pip-seam.py"))


def test_material_coordinates_account_for_opposite_sides():
    expected = api["coordinates"]([2, 9, 3], [1, 6, 22.5], "retinaculum", "radial")
    assert expected == api["coordinates"]([1, 0, 22.5], [2, 1, 3], "band", "ulnar")
    assert expected["ret_from_palm"] == 1 and expected["band_from_seam"] == 0
    with pytest.raises(ValueError):
        api["coordinates"]([2, 1, 3], [1, 0, 22.5], "band", "none")


def test_closest_point_must_belong_to_triangle():
    t = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    np.testing.assert_allclose(api["barycentric"](t, [0.4, 0.2, 0]), [0.4, 0.4, 0.2])
    for p in ([0.8, 0.8, 0], [0.1, 0.4, 1]):
        with pytest.raises(ValueError):
            api["barycentric"](t, p)
    with pytest.raises(ValueError):
        api["barycentric"](t[[1, 1, 2]], [0.5, 0.5, 0])


def test_verified_penetration_at_outer_edge():
    pytest.importorskip("igl")
    z, y, x = np.indices((2, 2, 2), dtype=float)
    a = np.stack([x, y, z], axis=-1)
    f = api["witness"]
    params = dict(side="ulnar", organ="band")
    for offset in (1.1, 1.0, 1.0 - 5e-7):
        assert f(a + [offset, 0, 0], a, **params) is None
    data = f(a + [0.91, 0, 0], a, **params)
    assert data["depth_mm"] == pytest.approx(0.09)
    assert data["nearest_x_mm"] == pytest.approx(1.0)
    assert data["count"] == 1 and data["band_col"] == 0 and data["ret_col"] == 1
    assert all(int(s) % 2 for s in data["crossings"].split())
