"""付着部で不等分割した主面の P95。傾斜面で区画だけの差を確かめる。"""

import runpy
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip.rim_pressure import Surface, align, grid_transition, pressure_changes

section = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-quadrature.py"))["sections"]
cpp = pytest.mark.skipif(not shutil.which("c++"), reason="C++17 が必要です")


def sample(rows=(0, 1), columns=(0, 1), z=0.0):
    a, b = np.asarray(rows), np.asarray(columns)
    y, x = np.meshgrid(1.0 - a, b, indexing="ij")
    grid = np.stack([x, y, x * 0], axis=2)
    target = np.array([[0, 1, -0.1], [1, 1, -0.1], [1, 0, 0], [0, 0, 0]])[[[0, 1, 2], [0, 2, 3]]]
    return Surface(a, b, grid, grid + [0, 0, z], np.full((len(a) - 1) * (len(b) - 1), 10.0), target, 1.2)


@cpp
@pytest.mark.parametrize("order", [2, 4, 8])
def test_p95_partition_only_in_wedge(order):
    first = sample()
    second = sample((0, 1 / 8, 1 / 2, 1), (0, 1 / 2, 3 / 4, 1))
    result, rows = pressure_changes(first, second, order, section)
    assert result["first_MPa"] == pytest.approx(0.5)
    assert result["second_MPa"] == pytest.approx(15 / 16)
    assert result["group_MPa"] == pytest.approx(7 / 16)
    for term in ("integration_MPa", "detail_MPa", "common_MPa", "fixed_area_change_mm2", "fixed_load_change_N"):
        assert abs(result[term]) < 1e-12
    for row in rows:
        assert row["area_mm2"] == pytest.approx(1.0)
        assert row["normal_N"] == pytest.approx(0.5)


@cpp
def test_unloaded_paths_have_no_effect_estimate():
    q, paths = pressure_changes(sample(), sample((0, 0.5, 1), z=-0.11), 4, section)
    assert q["second_MPa"] is None and q["active_changes"] == 4
    assert "detail_MPa" not in q
    assert [r["active"] for r in paths if r["common"]] == [False] * 4


@cpp
def test_shared_and_new_rows_are_separated():
    a = sample()
    b = sample((0, 1 / 8, 1 / 2, 1), z=0.01)
    shared, _ = pressure_changes(a, b, 4, section)
    assert shared["common_MPa"] == pytest.approx(0.1)
    assert abs(shared["detail_MPa"]) < 1e-12
    b.current[1, :, 2] += 0.001
    combined, _ = pressure_changes(a, b, 4, section)
    assert abs(combined["detail_MPa"]) > 1e-5
    assert combined["common_MPa"] + combined["detail_MPa"] + combined["group_MPa"] == pytest.approx(
        combined["difference_MPa"]
    )


def test_align_keeps_exact_parent_cell_even_for_unequal_widths():
    x, y = sample((0, 0.5, 1), (0, 0.75, 1)), sample((0, 0.125, 0.25, 0.5, 1), (0, 0.5, 0.75, 1))
    ids, opts = align(x, y)
    np.testing.assert_array_equal(ids.reshape((4, 3)), [[0, 0, 1]] * 3 + [[2, 2, 3]])
    np.testing.assert_array_equal(opts[0, 0], opts[1, 1])
    for b in (
        replace(y, stiffness=y.stiffness * 2),
        replace(y, reference=y.reference + 0.01),
        replace(y, radius=0.9),
        replace(y, triangles=y.triangles - 0.001),
    ):
        with pytest.raises(ValueError):
            align(x, b)
    for a in ([0, 0.4, 1], [0, 0.5, 0.5, 1], [0, 0.5, 0.1, 1], [1, 2], [0, np.nan, 1]):
        with pytest.raises(ValueError):
            grid_transition([0, 0.5, 1], a)


@cpp
def test_pressure_map_checks_both_surfaces_and_width_direction():
    from fingersim.fem.pip.rim_pressure import pressure_map

    g = sample((0, 0.125, 0.5, 1.0), (0, 0.5, 0.875, 1))
    q = pressure_map(g, 4, section)
    assert np.all(q["error_mm"] < 1e-12)
    assert np.allclose(q["column"], q["tendon_x_mm"])
    assert np.allclose(1 - q["across"], q["tendon_y_mm"])
    assert np.allclose(q["pressure_MPa"], q["bone_y_mm"])
    assert q["area_mm2"].sum() == pytest.approx(1.0)
    assert q["normal_N"].sum() == pytest.approx(0.5)
    assert pressure_map(sample(z=-0.2), 4, section) == {}

    def invalid(*args, **kwargs):
        y = section(*args, **kwargs)
        if kwargs.get("mapping"):
            y[0, 3] += 0.1
        return y

    with pytest.raises(ValueError, match="法線貫入"):
        pressure_map(g, 4, invalid)


viewer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "render-pip-rim-pressure.py"))


def test_rim_map_groups_points_once_and_exports_face_ids():
    import json

    coarse = dict(width=1, interior=0, length=2, tip=4, contact_split=0)
    fine = dict(coarse, contact_split=2)
    pts = np.array([[0.99, 23.1, 0.05, 0.02, 0.4, 3], [0.97, 23.4, 0.15, 0.12, 0.8, 3]])
    old = dict(face_id=839, area_mm2=0.20, normal_N=0.14, p95_MPa=0.7, face_area_mm2=0.20, face_load_N=0.14)
    new = dict(old, face_id=863, p95_MPa=0.8, face_area_mm2=0.15, face_load_N=0.12)
    parent = viewer["measure"](pts, coarse, old, [839, 839])
    actual = viewer["measure"](pts, fine, new, [862, 863])
    assert len(parent["tiles"]) == 1 and len(actual["tiles"]) == 2
    assert json.loads(json.dumps(actual, allow_nan=False))["tiles"][1][0] == 863
    with pytest.raises(ValueError, match="番号"):
        viewer["measure"](pts, coarse, old, [839, 840])
    with pytest.raises(ValueError, match="一致"):
        viewer["measure"](pts, coarse, dict(old, p95_MPa=0.8))
    for v in [23, 23.25, 23.5, 32, 33, -1]:
        pts[1, 1] = v
        with pytest.raises(ValueError, match="一意"):
            viewer["measure"](pts, fine, new)


@pytest.mark.parametrize(
    "key,value", [("area_mm2", 0), ("target", 2.1), ("normal_N", 0.041), ("error_mm", 1e-5), ("column", np.nan)]
)
def test_invalid_rim_map_samples(key, value):
    r = dict(across=0.97, column=23.4, area_mm2=0.05, normal_N=0.04, pressure_MPa=0.8, target=12, error_mm=1e-14)
    assert viewer["positions"]([r])[0].tolist() == [0.97, 23.4, 0.05, 0.04, 0.8, 12]
    with pytest.raises(ValueError):
        viewer["positions"]([dict(r, **{key: value})])
