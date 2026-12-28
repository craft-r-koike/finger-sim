"""圧縮応力・面上の射影を、体積要素の直接計算と既知の面積分で検査。"""

import runpy
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip.constitutive import CORNERS, response
from fingersim.fem.pip.traction import Skin, accumulate, reduce_fields, square_rule


def example():
    X = ((CORNERS + 1) * 0.5)[None]
    return Skin(X, X * [1, 1, 0.9], np.array([[1, 0, 0]]), np.array([[6, 0.3, 144]]))


def test_homogeneous_full_face_pressure_matches_stress():
    skin = example()
    a, b, w, _ = square_rule(4)
    p = -(6 / 2.6 * (0.9**2 - 1) + 6 * 0.3 / (1.3 * 0.4) * np.log(0.9)) / 0.9
    r = reduce_fields(accumulate(skin, np.zeros_like(a, dtype=int), a, b, w, p * np.ones_like(w)))
    assert r["pressure_MPa"] == pytest.approx(p)
    assert r["compression_MPa"] == pytest.approx(p)
    assert r["coverage"] == pytest.approx(1)
    for key in ("q1", "full", "open", "active"):
        assert abs(r[key + "_residual_sq"]) < 2e-14


def test_known_piecewise_contact_includes_unloaded_part_in_fit():
    # p(x,y)=1 for x<1/2, 0 otherwise. Optimal Q1 fit is 1.25-1.5 x over the full square.
    skin = example()
    a, b, w, _ = square_rule(4)
    m = np.zeros_like(a, dtype=int)
    v = accumulate(skin, m, a / 2, b, w / 2, np.ones_like(w))
    r = reduce_fields(v, 0)
    assert r["coverage"] == pytest.approx(0.5)
    assert r["q1_residual_sq"] == pytest.approx(1 / 16)
    assert r["pressure_sq"] == pytest.approx(0.5)
    assert r["open_residual_sq"] == pytest.approx(r["compression_MPa"] ** 2 / 2)
    assert r["active_residual_sq"] == pytest.approx((r["compression_MPa"] - 1) ** 2 / 2)
    assert r["full_residual_sq"] == pytest.approx(r["open_residual_sq"] + r["active_residual_sq"])


@pytest.mark.parametrize("reverse", [True, False])
def test_warped_face_matches_full_cauchy_stress(reverse):
    rng = np.random.default_rng(433)
    n = 129
    X = np.broadcast_to((CORNERS + 1) * 0.5, (n, 8, 3)) + 0.03 * rng.normal(size=(n, 8, 3))
    x = X * [1, 1, 1.15] + 0.03 * rng.normal(size=X.shape)
    axis = rng.normal(size=(n, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    law = [6, 0.3, 144]
    u, v = rng.random((2, n))
    mask = slice(None, None, -1 if reverse else 1)
    skin = Skin(X[:, mask], x[:, mask], axis, np.tile(law, (n, 1)))
    s, da = skin.compressive(np.arange(n), u, v)
    coords = np.column_stack((u, 1 - v if reverse else v, np.full(n, int(not reverse)))) * 2 - 1
    factors = 1 + coords[:, None] * CORNERS
    diff = CORNERS * factors[:, :, [1, 2, 0]] * factors[:, :, [2, 0, 1]] / 8
    g = x.transpose(0, 2, 1) @ diff
    G = X.transpose(0, 2, 1) @ diff
    stress, _ = response((g @ np.linalg.inv(G))[:, None], axis, *law)
    normal = np.cross(g[:, :, 0], g[:, :, 1])
    np.testing.assert_allclose(da, 4 * np.linalg.norm(normal, axis=1), atol=1e-13)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    np.testing.assert_allclose(s, -np.einsum("qi,qij,qj->q", normal, stress[:, 0], normal), atol=1e-12, rtol=1e-12)


def test_invalid_surface_and_incomplete_contact_are_rejected():
    skin = example()
    skin.x[:, :, 2] *= -1
    with pytest.raises(ValueError, match="向き"):
        skin.compressive(np.array([0]), np.array([0.5]), np.array([0.5]))
    with pytest.raises(ValueError, match="求積点"):
        accumulate(skin, np.array([0]), *[np.array([0.0])] * 4)
    with pytest.raises(ValueError, match="積分次数"):
        square_rule(1)


def test_solid_angle_and_cell_separation_are_independent_of_pseudonormal():
    from fingersim.fem.pip.surfaces import surface

    closure = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-closure.py"))
    z, y, x = np.mgrid[:2, :2, :4]
    grid = np.stack((x, y, 0.1 * z + x), -1)
    v, f, _ = surface(grid)
    for point, w, gap in (([0.5, 0.5, 0.55], 1, 0), ([0.5, 0.5, 2.9], 0, 0.9)):
        assert closure["solid_angle"](v[f], point) == pytest.approx(w, abs=1e-12)
        assert closure["cell_clearance"](grid, point) >= gap


def traction_summary():
    return runpy.run_path(str(Path(__file__).parents[1] / "tools/summarize-pip-traction.py"))


def test_traction_aggregate_uses_sums_and_keeps_negative_open_diagnostics():
    ag = traction_summary()["aggregate"]

    def sample(area, pressure, trace, opening):
        return {
            "samples": "4",
            "all_face_area_mm2": 2 * area,
            "all_active_mm2": area,
            "all_load_N": pressure * area,
            "all_trace_N": trace * area,
            "all_full_trace_N": trace * area,
            "all_pressure_sq": pressure**2 * area,
            "all_q1_residual_sq": 0,
            "all_active_residual_sq": (pressure - trace) ** 2 * area,
            "all_open_residual_sq": opening,
            "all_full_residual_sq": (pressure - trace) ** 2 * area + opening,
        }

    a, b = sample(2, 3, 2, -1e-14), sample(1, 2, 0, 0.1)
    assert ag([{"samples": "0"}], "all") == {}
    total = ag([a, {"samples": "0"}, b], "all")
    assert total["all_open_negative_count"] == 1
    assert total["all_open_negative_sum"] == -1e-14
    assert total["all_coverage"] == 0.5
    assert total["all_pressure_MPa"] == pytest.approx(8 / 3)
    assert total["all_active_relative"] == pytest.approx(np.sqrt(6 / 22))
    assert total["all_full_relative"] == pytest.approx(np.sqrt(6.1 / 22))
    assert total["all_max_sign_diff_MPa"] == 2
    for k, bad in (("full_residual_sq", 7), ("pressure_sq", 0), ("load_N", np.nan)):
        with pytest.raises(ValueError, match="不整合"):
            ag([a, {**b, "all_" + k: bad}], "all")


def test_traction_history_verifies_pressure_area_face_and_solver():
    from types import SimpleNamespace

    summary = traction_summary()
    c = SimpleNamespace(angles=np.array([0, 90, 0]), times=np.arange(3), preload=0)
    source = dict(id="whole", xplt_sha256="hash")
    data = []
    for order in summary["ORDERS"]:
        for stage, deg in zip(("f0", "f90", "e0"), c.angles, strict=True):
            r = dict(
                **source,
                step=stage,
                angle_deg=deg,
                contact="p1_dorsal",
                order=order,
                whole_order=8,
                samples=0,
                face="",
                p95_MPa="",
                solver_face="",
                solver_p95_MPa="",
                solver_load_N=0,
                solver_area_mm2=0,
            )
            if deg:
                r.update(
                    samples=4,
                    face=1 if order == 4 else 2,
                    p95_MPa=2,
                    solver_face=1,
                    solver_p95_MPa="2",
                    solver_load_N=1,
                    solver_area_mm2=0.5,
                )
                for prefix in ("rank", "all"):
                    for k, v in zip(summary["FIELDS"], (1, 0.5, 1, 1, 1, 2, 0, 0, 0, 0), strict=True):
                        r[prefix + "_" + k] = v
            data.append(r)

    def check(rows):
        return list(summary["verify"](rows, source, c, ("p1_dorsal",)))

    a, b = check(data)
    assert a["touching"] == b["solver_common"] == 1
    assert a["q8_swaps"] == b["solver_swaps"] == 1
    assert a["solver_swaps"] == b["q8_swaps"] == 0
    with pytest.raises(ValueError, match="欠落"):
        check(data[1:])
    with pytest.raises(ValueError, match="屈曲"):
        check([data[2], data[1], data[0], *data[3:]])
    for k, bad in (
        ("p95_MPa", 3),
        ("rank_active_mm2", 0),
        ("face", 0),
        ("solver_p95_MPa", "inf"),
        ("samples", -1),
        ("xplt_sha256", "other"),
        ("whole_order", 4),
        ("solver_load_N", 0.6),
    ):
        with pytest.raises(ValueError):
            check([data[0], {**data[1], k: bad}, *data[2:]])
