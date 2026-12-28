"""局所の力の釣り合いをひずみエネルギーの差分と整合質量で検算する。"""

from __future__ import annotations

import runpy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip.constitutive import CORNERS, element_values, gradients
from fingersim.fem.pip.mechanics import generalized_inertia, tissue_inertia
from fingersim.fem.pip.model import DENSITY, baselines, make_pip
from fingersim.fem.pip.pressure import (
    check_surface_axis,
    mean_pressure_effects,
    pressure_interval,
    sampling_pair,
    sampling_series,
)

module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-equilibrium.py"))
projected = module["projected"]


def test_pressure_sweep_preserves_the_reference_faces_and_changes_one_axis():
    c = baselines()[1]
    assert check_surface_axis(c, replace(c, penalty=2), "penalty") == "penalty"
    a = replace(c, solid_layers=4)
    assert check_surface_axis(a, replace(a, layer_spacing="graded"), "layer_spacing") == "layer_spacing"
    for other in (replace(c, penalty=2, load=0.5), replace(c, reverse=True), replace(c, level=1)):
        with pytest.raises(ValueError):
            check_surface_axis(c, other, "penalty")
    with pytest.raises(ValueError):
        check_surface_axis(replace(c, penalty=2), c, "penalty")
    with pytest.raises(ValueError):
        check_surface_axis(c, c, "solid_layers")


@pytest.mark.parametrize(
    ("force", "area", "pressure"), [(2, 2, 1), (2, 1, 2), (1, 2, 0.5), (2, 1, 1 + 1e-14), (0.9, 0.6, 1.8)]
)
def test_mean_pressure_split_sums_and_reverses(force, area, pressure):
    def parts(a, b):
        q = mean_pressure_effects(
            dict(
                first_normal_N=a[0],
                first_area_mm2=a[1],
                first_p95_MPa=a[2],
                second_normal_N=b[0],
                second_area_mm2=b[1],
                second_p95_MPa=b[2],
            )
        )
        return np.array([q[k + "_effect_MPa"] for k in ("normal", "total_area", "distribution")])

    a, b = (1, 1, 1), (force, area, pressure)
    r = parts(a, b)
    np.testing.assert_allclose(r, -parts(b, a), atol=1e-12)
    assert r.sum() == pytest.approx(pressure - 1, abs=1e-12)
    if force == area * pressure:
        assert r[-1] == pytest.approx(0, abs=1e-12)
    if pressure == 1:
        np.testing.assert_allclose(r, [np.log(2), -np.log(2), 0])


def sample_records():
    for i in ("A", "B"):
        for label, points, order in [
            ("solver", "", ""),
            ("section", "", "4"),
            ("section", "", "8"),
            ("fixed", "256", ""),
        ]:
            a = 1.001 if label == "fixed" and i == "B" else 1
            yield dict(
                id=i,
                xplt_sha256=i + ".xplt",
                contact="test",
                phase="extension",
                angle_deg="41",
                method=label,
                points=points,
                order=order,
                **pressure_interval([a, 20 - a], [0.2 * a, 0.1 * (20 - a)]),
            )


def test_rank_sampling_detects_a_switched_face_and_rejects_a_different_pose():
    data = sampling_series(sample_records())
    rank = dict(
        method="solver",
        first="A",
        second="B",
        first_xplt="A.xplt",
        second_xplt="B.xplt",
        contact="test",
        phase="extension",
        angle_deg="41",
        first_face="2",
        second_face="2",
        first_p95_MPa="0.1",
        second_p95_MPa="0.1",
        first_area_mm2="20",
        second_area_mm2="20",
        first_normal_N="2.1",
        second_normal_N="2.1",
    )
    series = sampling_pair(data, rank)
    assert [r[:2] for r in series] == [["solver", 0], ["section", 4], ["section", 8], ["fixed", 256]]
    assert [r[3][0] for r in series] == [2, 2, 2, 1]
    assert series[-1][3][2] == pytest.approx(0.001)
    assert sampling_pair(data, dict(rank, phase="flexion")) is None
    with pytest.raises(ValueError, match="出典"):
        sampling_pair(data, dict(rank, first_xplt="B.xplt"))
    with pytest.raises(ValueError, match="出典"):
        sampling_pair(data, dict(rank, second_face="1"))


def test_rank_sampling_rejects_inconsistent_area_or_partial_records():
    rows = list(sample_records())
    with pytest.raises(ValueError, match="重複"):
        sampling_series([*rows, rows[0]])
    for change in ({"distance_to_low_mm2": 0.4}, {"face_area_mm2": -1}, {"p95_MPa": "nan"}):
        with pytest.raises(ValueError, match="整合"):
            sampling_series([dict(rows[0], **change), *rows[1:]])
    with pytest.raises(ValueError, match="同一出典"):
        sampling_series(rows[:-1])
    with pytest.raises(ValueError, match="同一出典"):
        sampling_series([dict(rows[0], xplt_sha256="other"), *rows[1:]])


@pytest.mark.parametrize(("end", "ksi"), [(1, 144.0), (3, 144.0), (1, 0.0)])
def test_derivatives_match_internal_work_and_constitutive_tangent(end, ksi):
    rng = np.random.default_rng(4307)
    x = (CORNERS / 2 + 0.5) @ [[0.4, 0.1, 0.1], [-0.1, 0.3, 0.04], [-0.03, 0.04, 0.15]]
    x = x[None] + rng.normal(0, 0.009, (3, 8, 3))
    u = 0.04 * x + rng.normal(0, 0.002, x.shape)
    mask = rng.random((3, 8)) > 0.5
    params = (6.0, 0.3, ksi)
    f, K, _, fiber = projected(x, u, mask, 0, end, params)
    grad, dv = gradients(x)
    direction = x[:, end] - x[:, 0]
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)

    def energy(v):
        return element_values(grad, dv, v, direction, *params)[1].sum()

    h = 1.0e-7
    for e, value in zip(np.eye(3), f, strict=True):
        shift = h * mask[..., None] * e
        np.testing.assert_allclose((energy(u + shift) - energy(u - shift)) / (2 * h), value, atol=1e-9)
    # 任意の節点変位の増分に対する 3 成分の変化。線維方向は要素ごとに異なる。
    v = rng.standard_normal(u.shape)
    a, b = (projected(x, u + t * h * v, mask, 0, end, params)[0] for t in (1, -1))
    np.testing.assert_allclose(np.einsum("eaij,eaj->i", K, v), (a - b) / (2 * h), rtol=1e-8, atol=1e-8)
    matrix = projected(x, u, mask, 0, end, params[:2] + (0.0,))[0]
    np.testing.assert_allclose(fiber + matrix, f, atol=1e-14)
    if ksi:
        assert np.linalg.norm(fiber) > 1e-6


def test_element_translation_and_mass_are_exact():
    x = (CORNERS[None] + 1) * [0.3, 0.7, 0.2]
    f, K, M, _ = projected(x, x * 0.07, np.ones((1, 8)), 0, 1, (6, 0.3, 144))
    np.testing.assert_allclose(f, 0, atol=1e-14)
    np.testing.assert_allclose(K, 0, atol=1e-13)
    np.testing.assert_allclose(M, DENSITY * 0.6 * 1.4 * 0.4 / 8, rtol=1e-12)


def test_mass_projection_includes_intermediate_steps():
    # 格子上で計算した各節点の慣性力と、HEX8 の形状関数から求めた質量の投影。
    t = np.array([0.0, 0.01, 0.0125, 0.02, 0.03])
    rng = np.random.default_rng(783)
    x = (CORNERS + 1) * [0.3, 0.2, 0.05] + rng.normal(0, 0.005, (8, 3))
    u = rng.normal(0, 0.07, (len(t), 8, 3))
    u[0] = 0
    mask = np.array([1, 0, 1, 0, 0, 0, 1, 1], bool)
    coords = tuple(((CORNERS[:, ::-1] + 1) // 2).T)
    grid = np.zeros((len(t), 2, 2, 2, 3))
    grid[(slice(None), *coords)] = x + u
    force = tissue_inertia(grid, t)[(slice(None), *coords)][:, mask].sum(1)
    M = projected(x[None], u[:1], mask[None], 0, 1, (6, 0.3, 144))[2]
    accel = generalized_inertia(np.eye(len(t)), t)
    expected = np.einsum("ij,jak,a->ik", accel, u, M[0])
    np.testing.assert_allclose(force, expected, atol=1e-17)


def test_float_output_resolution_and_contact_rank():
    spacing = module["half_step"]
    np.testing.assert_array_equal(spacing(np.array([1, -2.0])), [2**-24, 2**-23])
    face = module["rank_face"]
    assert face(np.zeros((5, 2))) is None
    assert face(np.array([[0, 0], [1, 0.2], [19, 1.9]])) == 2
    assert face(np.array([[0, 0], [1.1, 0.2], [19, 1.9]])) == 1


def test_rank_distances_include_tied_weights_and_the_exact_five_percent_boundary():
    assert pressure_interval([0, 0], [0, 0]) is None
    # 上位の 1 mm² がちょうど 5% なら低い方の圧力を採る。
    a = pressure_interval([0, 1, 19], [0, 0.2, 1.9])
    assert a["face_id"] == 3
    assert a["distance_to_high_mm2"] == 0
    assert a["distance_to_low_mm2"] == 19
    assert a["next_high_MPa"] == 0.2
    assert a["next_low_MPa"] is None
    b = pressure_interval([1.001, 18.999], [0.2002, 1.8999])
    assert b["face_id"] == 1
    assert b["distance_to_low_mm2"] == pytest.approx(0.001)
    assert b["distance_to_high_mm2"] == pytest.approx(1)
    assert b["next_low_MPa"] == pytest.approx(0.1)
    ties = pressure_interval([1, 1, 18], [1, 1, 18])
    assert ties["p95_MPa"] == 1
    with pytest.raises(ValueError, match="面積"):
        pressure_interval([0], [1])


def test_shared_attachment_nodes_are_assembled_exactly_once():
    d = make_pip(
        replace(baselines()[0], solid_layers=2, central_mount="footprint", support_layers=2, support_modulus=6)
    )
    u = np.zeros((1, d.n, 3), np.float32)
    f = {("displacement", 0): u, ("fs front contact", 0): u * 0, ("reaction forces", 0): u * 0}
    m = SimpleNamespace(d=d, par={}, f=f, x=np.concatenate([p[0] for p in d.pieces.values()]))
    p = module["Balance"](m)
    rim, fixed = [ids for _, ids, _ in module["probes"](m, 0)]
    assert np.array_equal(rim, d.attachment.nodes[-1, :, 0] - 1)
    first = p.probe(0, rim)
    assert first["domains"] == "central interface"
    assert first["elements"] == 3 * (len(rim) - 1)
    assert first["residual_N"] < 1e-12
    u[0, rim, 0] = 0.0001
    second = p.probe(0, rim)
    assert second["residual_N"] > 1e-5
    assert second["central_N"] > 0 and second["interface_N"] > 0
    f["fs front contact", 0][0, rim[0]] = [second[f"elastic_{k}_N"] for k in "xyz"]
    third = p.probe(0, rim)
    assert third["residual_N"] <= third["rounding_N"]
    reaction = p.probe(0, fixed)
    f["reaction forces", 0][0, fixed[0]] = [-reaction[f"elastic_{k}_N"] for k in "xyz"]
    assert p.probe(0, fixed)["residual_N"] <= reaction["rounding_N"]
    with pytest.raises(ValueError, match="重複"):
        p.probe(0, rim[[0, 0]])
    with pytest.raises(ValueError, match="把持端"):
        p.probe(0, d.sheets["central"].nodes[0, :, 0] - 1)


def test_summary_checks_vector_components_and_residual_identity(tmp_path):
    report = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "summarize-pip-refinement.py"))
    case = report["refinement_models"]()["dorsal_bond_section4_two"]
    row = dict(
        id=case.key,
        xplt_sha256="abc",
        probe="central_rim",
        phase="flexion",
        angle_deg=90,
        face_id="",
        step=60,
        nodes=13,
    )
    for key, value in dict(
        elastic=3, fiber=2, matrix=1, inertia=1, residual=0, rounding=0, contact=0, boundary=4
    ).items():
        row[key + "_N"] = row[key + "_x_N"] = value
        row[key + "_y_N"] = row[key + "_z_N"] = 0
    summarize = report["equilibrium_summary"]
    src = tmp_path / "reactions.csv"
    report["save"](src, [row])
    assert list(summarize([src]))[0]["residual_above_rounding"] == 0
    with pytest.raises(ValueError, match="重複"):
        list(summarize([src, src]))
    for j, (field, message) in enumerate([("boundary_x_N", "成分"), ("boundary_x_N", "残差")]):
        dst = tmp_path / f"incorrect{j}.csv"
        report["save"](dst, [{**row, field: -4 if j else 2}])
        with pytest.raises(ValueError, match=message):
            list(summarize([dst]))
