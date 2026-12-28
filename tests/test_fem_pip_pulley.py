"""屈筋腱の運動で A3 を駆動する立体。動力学、材料軸、面圧、作用反作用と接線。"""

from __future__ import annotations

import runpy
import shutil
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip.mechanics import generalized_inertia
from fingersim.fem.pip.model import DENSITY

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-pulley.py"))
cpp = pytest.mark.skipif(not shutil.which("c++"), reason="C++17 が必要です")


def test_acceleration_predictor_matches_generalized_alpha_with_unequal_steps():
    t = np.array([0, 0.01, 0.01025, 0.011, 0.015, 0.02])
    x = np.random.default_rng(10).normal(size=(6, 2, 5, 3))
    v = a = np.zeros_like(x[0])
    expected = generalized_inertia(x, t)
    for i, dt in enumerate(np.diff(t), 1):
        pre = api["predictor"](x[i - 1], v, dt)
        v, a = api["update"](x[i], x[i - 1], v, a, dt)
        np.testing.assert_allclose(2 * (x[i] - pre) / dt**2, expected[i], rtol=1e-12)
    with pytest.raises(ValueError):
        api["update"](x[1], x[0], v, a, 0)


def sample():
    z, y, x = np.meshgrid([-0.33, 0], np.arange(3.0), np.arange(3.0), indexing="ij")
    return np.stack([x, y, z], axis=-1)


@cpp
@pytest.mark.parametrize("factors", [(1, 1, 1), (2, 1, 2), (1, 4, 2)])
def test_pulley_pressure_and_mass_on_partially_covered_face(factors):
    X = sample()
    q = api["Pulley"](X, np.full(4, 30.0), factors, mu=0.04, reg=0.1)
    t = q.X.reshape(q.shape)
    y = X[-1] * [0.65, 1.0, 1.0] + [0.1, 0, -0.01]
    q.drive(t, np.zeros_like(t), y, y - [0.003, 0, 0], 0.04)
    r = q.evaluate(t)
    assert r.volume[:, 0].min() == pytest.approx(1)
    assert q.M.sum() == pytest.approx(DENSITY * 4 * 0.33)
    assert np.linalg.norm(r.internal) < 1e-12
    assert r.pressure[:, 0].sum() == pytest.approx(1.3 * 2)
    load = 0.3 * 1.3 * 2
    assert r.pressure[:, 1].sum() == pytest.approx(load)
    assert r.pressure[:, 5].sum() == pytest.approx(load * 0.04 * 0.6)
    assert r.pressure[:, 6].sum() == pytest.approx(load * 0.04 * 0.6 * 0.003)
    np.testing.assert_allclose(r.contact.sum(0), [-load * 0.04 * 0.6, 0, load], atol=1e-12)
    np.testing.assert_allclose(r.contact.sum(0) + r.fdp.sum(0), 0, atol=1e-12)
    np.testing.assert_allclose(q.axis, np.tile([0, 1, 0], (len(q.cells), 1)), atol=1e-13)
    assert np.bincount(q.parent).tolist() == [factors[1] * factors[2]] * 4


@cpp
@pytest.mark.parametrize("mu", [0.0, 0.04])
def test_dynamic_contact_stiffness_matches_derivative_with_moving_foot(mu):
    X = sample()
    q = api["Pulley"](X, np.arange(4.0) + 29, mu=mu, reg=0.1, order=8)
    y = X[-1] * [0.6, 0.58, 1] + [0.15, 0.14, -0.009]
    y[..., 2] += 0.001 * y[..., 1] * y[..., 0]
    q.drive(X, np.zeros_like(X), y, y - [0.001, -0.0005, 0], 0.0001)
    rng = np.random.default_rng(3102)
    x = q.X.copy()
    x[q.movable] += rng.normal(size=(len(q.movable), 3)) * 0.00035
    dx = np.zeros_like(x)
    dx[q.movable] = rng.normal(size=(len(q.movable), 3))
    state = q.evaluate(x)
    h = 1.0e-8
    right, left = (q.evaluate(x + t * dx, tangent=False).residual for t in (h, -h))
    difference = (right - left) / (2 * h)
    analytic = state.tangent @ dx[q.movable].ravel()
    assert np.linalg.norm(analytic - difference) / np.linalg.norm(analytic) < 2e-6


def test_pulley_restriction_preserves_both_fdp_reference_surfaces():
    from dataclasses import replace

    from fingersim.fem.pip.model import baselines, make_pip

    c = replace(baselines()[1], fdp_length_factor=2, fdp_width_factor=4, fdp_section="facets")
    s = make_pip(c).sheets["fdp"]
    ids, X = api["driving_grid"](s, c, 2, 2)
    old = make_pip(replace(c, fdp_width_factor=2, fdp_length_factor=1)).sheets["fdp"]
    np.testing.assert_allclose(old.reference, X, atol=2e-11, rtol=0)
    np.testing.assert_array_equal(ids, s.nodes[:, ::2, ::2] - 1)
    for w, length in ((8, 2), (2, 4), (0, 1)):
        with pytest.raises(ValueError):
            api["driving_grid"](s, c, w, length)
    s.reference[0, 1, 1, 2] += 0.01
    with pytest.raises(ValueError):
        api["driving_grid"](s, c, 2, 2)


def test_contact_ledger_leaves_recoverable_normal_energy_out_of_criterion():
    rows = [
        dict(
            support_step_N_mm=0,
            fdp_step_N_mm=0,
            contact_step_N_mm=0,
            inertia_step_N_mm=0,
            elastic_N_mm=0,
            kinetic_N_mm=0,
            penalty_N_mm=0,
            loss_N_mm=0,
        )
    ]
    rows.append(
        dict(rows[0], fdp_step_N_mm=0.25, contact_step_N_mm=-0.22, elastic_N_mm=0.22, loss_N_mm=0.02, penalty_N_mm=0.01)
    )
    check = api["work"](rows)
    assert check["peak_work_fraction"] == pytest.approx(0.04)
    assert not check["ok"] and rows[1]["residual_N_mm"] == pytest.approx(0.01)
    assert rows[1]["contact_defect_N_mm"] == pytest.approx(0.01)
    rows[1].update(fdp_step_N_mm=0.24)
    assert api["work"](rows)["ok"]


summary = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "summarize-pip-pulley.py"))


def test_rank_of_grouped_faces_uses_active_areas_and_physical_forces():
    # 4% の高圧面。二つの面積を統合してから圧力を求める。
    raw = np.array(
        [
            [0.04, 0.4, 0.1, 0.02, 4.0, 0.0, 0.0],
            [0.96, 0.96, 0.01, 0.0048, 0.96, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    result = summary["properties"](raw, np.array([0, 0, 1]))
    assert result["p95_MPa"] == pytest.approx(1.0)
    assert result["grouped_p95_MPa"] == pytest.approx(1.36)
    assert result["grouped_area_mm2"] == pytest.approx(1.0)
    raw[2, 1] = 1
    with pytest.raises(ValueError):
        summary["properties"](raw, np.array([0, 0, 1]))


def test_rebalanced_fdp_motion_keeps_parent_replay_error_separate():
    from dataclasses import replace

    from fingersim.fem.pip.model import baselines

    base = baselines()[1]
    fine = replace(base, fdp_length_factor=2)

    def test_point(name, c, x, y, step=1):
        header = dict(
            width=1, length=1, depth=1, scale=1, order=4, stride_width=1, stride_length=step, parent_xplt=c.key
        )
        data = {k: np.array([x]) for k in summary["PROPERTIES"]}
        for k in ("load_N", "area_mm2", "p95_MPa"):
            data["whole_" + k] = np.array([y])
        return summary["Trace"](
            name, header, {}, data, dict(case=c, times=c.times), dict(control=step == 1, valid=True), [(0, 75)]
        )

    a = test_point("A", base, 1.1, 1.11)
    b = test_point("B", fine, 0.85, 0.87)
    t = test_point("T", fine, 1.35, 0.87, 2)
    p = next(r for r in summary["exchange"](a, b, t) if r["metric"] == "p95_MPa")
    assert p["common_motion"] == pytest.approx(0.25)
    assert p["added_motion"] == pytest.approx(-0.50)
    assert p["reproduction"] == pytest.approx(0.01)
    assert p["change"] == pytest.approx(-0.24)
    with pytest.raises(ValueError):
        list(summary["exchange"](a, b, b))


def test_pressure_split_distinguishes_common_motion_warp_and_averaging():
    p = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-pulley-pressure.py"))
    u, v = np.meshgrid([0.0, 1.0], [0.0, 1.0])
    start = np.stack((u, v, u * v * 0.17), -1)
    end = api["refine"](start[None], (1, 2, 4))[0]
    end[:, :, 2] += 0.041
    end[1, :, 2] += 0.012
    mixed = p["geometry"](start, end, 2, 4)
    np.testing.assert_allclose(mixed[0, 0][1, 2], [0.5, 0.5, 0.0425])
    np.testing.assert_allclose(mixed[1, 0][1, 2], [0.5, 0.5, 0.0425 + 0.041])
    np.testing.assert_allclose(mixed[0, 1][1, 2], [0.5, 0.5, 0.0425 + 0.012])
    assert np.array_equal(mixed[1, 1], end)
    a, b, c = np.indices((2, 2, 2))
    cube = 2 * a - b + 4 * c + 2 * a * b + 9 * a * b * c
    result = p["paths"](cube)
    # 交互作用は関係する成分で等分される。比率の丸めによる再配分はしない。
    assert result["shared_MPa"] == 6
    assert result["between_MPa"] == 3
    assert result["averaging_MPa"] == 7
    assert result["between_min_MPa"] == -1 and result["between_max_MPa"] == 10
    assert not p["paths"](np.full((2, 2, 2), np.nan))


@cpp
def test_subdivided_pressure_has_same_load_but_different_rank():
    p = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-pulley-pressure.py"))
    u, v = np.meshgrid([0.0, 1.0], [0.0, 1.0])
    start = np.stack((u, v, u * 0), -1)
    target = np.stack((u, v, -0.01 - 0.02 * u), -1)
    fine = api["refine"](start[None], (1, 1, 2))[0]
    details = {}
    cube = p["recompute"](
        p["geometry"](start, fine, 1, 2), target, np.array([100.0, 100.0]), 1.2, np.array([0, 0]), 4, details
    )
    np.testing.assert_allclose(cube[:, :, 0], 2, atol=1e-11)
    np.testing.assert_allclose(cube[:, :, 1], 2.5, atol=1e-11)
    assert details["normal_00_N"] == pytest.approx(2)
    assert details["area_00_mm2"] == pytest.approx(1.0)
    assert details["load_redistribution_N"] == pytest.approx(0)
    assert p["paths"](cube)["averaging_MPa"] == pytest.approx(0.5)


def test_pulley_viewer_packet_retains_metric_scale_and_rounding():
    import base64
    import gzip

    p = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "render-pip-pulley.py"))
    xyz = np.array([[-16.0, 3.0, -2.0], [15.9999, -3.14, -1.0]])
    encoded = p["encode_coordinates"](xyz)
    q = np.frombuffer(gzip.decompress(base64.b64decode(encoded)), dtype="<i2").reshape(xyz.shape)
    np.testing.assert_allclose(q.cumsum(0, dtype="<i2") * p["TICK"], xyz, atol=0.5 * p["TICK"], rtol=0)
    with pytest.raises(ValueError, match="描画用"):
        p["encode_coordinates"](xyz * 2)
    v, u = np.mgrid[-1:1:3j, -1:1:3j]
    face = np.stack((u, v, u * v), -1)[None]
    centre, T = p["frame"](face)
    np.testing.assert_allclose(centre, 0)
    np.testing.assert_allclose(T[0], np.eye(3))
    with pytest.raises(ValueError, match="順位面"):
        p["rank"](np.array([1.0, 1.0]), np.array([0.8, 0.5]), {"face_id": "2", "p95_MPa": "0.8"})
    with pytest.raises(ValueError, match="非接触"):
        p["rank"](np.zeros(2), np.zeros(2), {"face_id": "1", "p95_MPa": "0"})


history = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-pulley-history.py"))


@pytest.mark.parametrize("ratio", [(2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 4, 2)])
def test_nested_virtual_work_and_restriction(ratio):
    rng = np.random.default_rng(333)
    u = rng.normal(size=(3, 7, 4, 3))
    u[:, [0, -1]] = 0
    fine = api["refine"](u, ratio)
    f = rng.normal(size=fine.shape)
    restricted = history["restrict"](f, ratio)
    np.testing.assert_allclose(restricted.sum((0, 1, 2)), f.sum((0, 1, 2)), atol=1e-12)
    assert np.sum(fine * f) == pytest.approx(np.sum(u * restricted))
    with pytest.raises(ValueError):
        history["restrict"](f, (5, 1, 1))


def test_effects_of_previous_friction_and_inertia_can_cancel():
    q = history["changes"](0.40, 0.45, [[0.7, 0.8], [0.4, 0.7]])
    assert q["balance"] == pytest.approx(0.25)
    assert q["extension"] == pytest.approx(0.05)
    assert q["history"] == 0
    assert q["friction"] == pytest.approx(-0.2)
    assert q["inertia"] == pytest.approx(0.2)
    assert q["interaction"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        history["changes"](0.2, 0.3, [[1, 2], [3, np.nan]])


def test_switches_use_full_history_and_only_prescribed_poses():
    t = np.array([0, 0.01, 0.018, 0.02, 0.03])
    x = np.random.default_rng(38).normal(size=(5, 4, 4, 4, 3))
    result = list(history["before"](x, t, [2, 4]))
    acc = generalized_inertia(x, t)
    assert [s for s, _ in result] == [2, 4]
    for i, v in result:
        dt = t[i] - t[i - 1]
        np.testing.assert_allclose(2 * (x[i] - x[i - 1] - dt * v) / dt**2, acc[i], rtol=1e-12)
    rows = [dict(prescribed="True", phase="flexion", p95_MPa="1") for _ in t]
    rows[1].update(phase="preload")
    rows[2].update(prescribed="False")
    other = [r | dict(p95_MPa=p) for r, p in zip(rows, ["9", "7", "5", "2", "1"], strict=True)]
    assert history["peak"](rows, other) == 3
    with pytest.raises(ValueError):
        history["peak"](rows, other[:2])
