"""接触域の端を横切る面、局所立体の境界、従来と同じ判定条件の検査。"""

from __future__ import annotations

import runpy
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip.comparison import Observation, criteria, evaluate, numerical_axis
from fingersim.fem.pip.interphase import Bond, bone_side, build, footprint_grid
from fingersim.fem.pip.model import PipCase, baselines, make_pip
from fingersim.fem.pip.pressure import verify_rules
from fingersim.fem.pip.study import plan
from fingersim.fem.pip.submodel import PARENT

TOOLS = Path(__file__).resolve().parents[1] / "tools"
api = runpy.run_path(str(TOOLS / "check-pip-quadrature.py"))
section = api["sections"]
PRIMARY = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, 1.0, 0], [0, 1.0, 0]])
cpp = pytest.mark.skipif(not shutil.which("c++"), reason="C++17 が必要です")


def rotation(angle):
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


@cpp
@pytest.mark.parametrize("order", [2, 4, 8])
@pytest.mark.parametrize("triangles", [False, True])
def test_cut_wedge_exact_force_area_and_first_moments(order, triangles):
    for angle in (0, 31, 90, 167):
        R = rotation(angle)
        for width in (0.0, 0.001, 0.05, 0.383, 1.0):
            t = PRIMARY[::-1].copy()
            t[:, 2] = (t[:, 0] - width) * 0.1
            t = t[[[0, 1, 2], [0, 2, 3]]] if triangles else t[None]
            v = section(PRIMARY[None] @ R, t @ R, order)[0]
            expected = [width, width**2 / 20, width**2 / 2, width / 2, width**3 / 60, width**2 / 40]
            np.testing.assert_allclose(v[[0, 1, 4, 5, 6, 7]], expected, atol=1e-12, rtol=1e-10)
            assert (v[3] > 0) == (width > 0)


@cpp
@pytest.mark.parametrize("angle", [0.0, 17.0, 54.0, 137.0])
def test_patch_strictly_inside_primary_without_touching_any_corner(angle):
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    mat = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    t = (PRIMARY[::-1] - 0.5) * [0.035, 0.028, 0] @ mat + [0.638, 0.509, -0.04]
    area = 0.035 * 0.028
    for r in range(4):
        v = section(PRIMARY[None], np.roll(t, r, axis=0)[None], 2)[0]
        np.testing.assert_allclose(
            v[[0, 1, 4, 5, 6, 7]], np.array([1, 0.04, 0.638, 0.509, 0.638 * 0.04, 0.509 * 0.04]) * area, atol=1e-12
        )
        assert np.all(section(PRIMARY[None], t[::-1][None], 4) == 0)
        assert np.all(section(PRIMARY[None], t[None], 4, 0.02) == 0)


@cpp
def test_nonplanar_opposing_surface_multiple_positive_intervals():
    target = PRIMARY[::-1].copy()
    target[:, 2] = 0.03 * (0.5 - target[:, 0]) * (target[:, 1] - 0.5)
    for r in range(4):
        a = np.roll(PRIMARY, r, axis=0)
        v = section(a[None], target[None], 2)[0]
        np.testing.assert_allclose(
            v[[0, 1, 4, 5, 6, 7]], [0.5, 0.03 / 32, 0.25, 0.25, 0.03 / 64, 0.03 / 64], atol=1e-13
        )
    # 形が同じ投影先を 3×5 に分割。重複のない面積と力が必要。
    sub = api["split_quads"](target[None], 3, 5)
    np.testing.assert_allclose(section(PRIMARY[None], sub, 4)[0, :2], v[:2], atol=1e-13)


@cpp
def test_warped_patch_against_independent_fixed_integration():
    a = PRIMARY.copy()
    a[:, 2] = [-0.03, 0.06, -0.04, 0.1]
    b = PRIMARY[::-1].copy() * [1.25, 1.25, 0] - [0.1, 0.1, 0]
    b[:, 2] = [-0.01, 0.085, -0.04, 0.025]
    ref = api["integrate"](a[None], b[None], 65536, tolerance=1e-12)
    v = section(a[None], b[None], 8)
    np.testing.assert_allclose(v[:, :2], ref[:, :2], rtol=2e-4, atol=2.0e-5)
    for i in range(4):
        w = section(np.roll(a, i, axis=0)[None], b[None], 8)
        np.testing.assert_allclose(w[:, :2], v[:, :2], rtol=1e-12, atol=1e-12)


def test_section_measure_is_logged_for_every_pair():
    v = replace(baselines()[1], section_order=4, tensor_penalty=True)
    d = make_pip(v)
    assert len(d.contacts) == 4
    assert all(el.findtext("fs_section_order") == "4" and el.find("fs_quad_points") is None for el in d.contact)
    log = "".join(
        f"fs_section_order = 4, quad4 faces = {a.size // 4}\nfs_tensor_penalty .... : yes (1)\n"
        for (a, _), _ in d.contacts.values()
    )
    verify_rules(d, log)
    with pytest.raises(ValueError):
        verify_rules(d, log.replace("order = 4", "order = 2", 1))
    with pytest.raises(ValueError):
        verify_rules(d, log.split("\n", 1)[1])
    with pytest.raises(ValueError):
        verify_rules(make_pip(replace(v, section_order=0)), log)
    assert numerical_axis(v, replace(v, section_order=2)) == "section_order"
    assert numerical_axis(v, replace(v, section_order=0, contact_points=89)) is None
    for opts in [dict(solid_layers=0), dict(section_order=3), dict(contact_points=16), dict(section_order=4.0)]:
        with pytest.raises(ValueError):
            replace(v, **opts)
    with pytest.raises(ValueError):
        PipCase(section_order=4, solid_layers=2, reverse=True)


def test_refinement_and_sections_use_full_curves_and_leave_missing_axes_unverified():
    for suite, count, ntests, nsweeps in (
        ("refinement", 129, 313, 56),
        ("sections", 53, 90, 26),
        ("full", 120, 135, 21),
    ):
        cases = plan(suite)
        assert len({c.key for c in cases.values()}) == count
        data = evaluate([Observation(c, dict(status="failed"), np.empty(0), {}) for c in cases.values()])
        assert not data["ok"] and not data["full_convergence"]
        assert len(data["pairs"]) == ntests and len(data["sweeps"]) == nsweeps
        assert all(not p["inputs_accepted"] for p in data["pairs"])
        if suite == "full":
            assert not data["candidate_scopes"]
        else:
            (scope,) = data["candidate_scopes"]
            assert len(scope["required"]) == 8 and not scope["ok"]
            assert (scope["required"]["shell_solid"] is None) == (suite == "sections")


def test_thickness_extension_keeps_the_original_final_pair_and_limit():
    series = plan("thickness")
    original = plan("sections") | plan("support") | plan("profiles")
    assert len({c.key for c in series.values()}) == 20
    for name, c in series.items():
        if c.layers == 16:
            assert replace(c, solid_layers=8) == original[name.replace("sixteen", "eight")]
            assert c.level == 0
        else:
            assert c == original[name]
    base = series["dorsal_section4_two"]
    angles = base.angles[base.preload :]
    tests, _ = criteria(base, True)
    assert tests["p1_dorsal_p95_MPa"] == (0.05, 0.001, "pressure")
    obs = []
    for layers, p in zip((2, 4, 8, 16), (1.5, 1.25, 1.01, 1), strict=True):
        c = replace(base, solid_layers=layers)
        data = {name: np.ones_like(angles) for name in tests}
        data["p1_dorsal_p95_MPa"] *= p
        obs.append(Observation(c, dict(status="completed"), angles, data))
    result = evaluate(obs)
    assert not result["ok"]
    assert [t["ok"] for t in result["sweeps"]] == [False, True]
    pairs = {(p["first"], p["second"]): p for p in result["pairs"]}
    for i in (1, 2):
        pair = pairs[obs[i].case.key, obs[i + 1].case.key]
        assert not pair["diagnostic_only"] and pair["ok"] == (i == 2)
    assert pairs[obs[0].case.key, obs[3].case.key]["diagnostic_only"]


@pytest.mark.parametrize("c", [Bond(2, 0, 0), Bond(4, 2, 6), Bond(8, 1, 12, stride=4)])
def test_layer_shares_nodes_and_only_prescribes_bottom_and_cut(c):
    grid = footprint_grid()[:, :, -65:-32]
    x = np.stack([grid, grid.copy(), grid.copy()])
    x[1, :, :, 0, 0] += 0.1
    ref = x, np.array([0.0, 90.0, 0.0]), np.arange(3.0), dict(columns=32, last_flexion_deg=90, contact_load_N=0)
    d, support, motion = build(ref, c)
    ids = d.sheets["central"].nodes
    np.testing.assert_array_equal(support[-1], ids[0, :, 32 // c.stride :])
    xyz = np.concatenate([part[0] for part in d.pieces.values()])
    if c.support:
        np.testing.assert_allclose(xyz[support[0] - 1], bone_side(xyz[support[-1] - 1]), atol=2e-10, rtol=0)
        assert not np.isin(ids, support[0]).any()
    prescribed = np.unique([i for group in d.mesh.findall("NodeSet") for i in map(int, group.text.split(","))])
    np.testing.assert_array_equal(prescribed, np.union1d(ids[:, :, 0], support[0]))
    np.testing.assert_allclose(motion[1, ..., 0], 0.1, atol=1e-11)
    assert not d.root.findall("Contact") and not d.root.findall("Loads")
    assert d.n == ids.size + c.support * support[0].size
    assert np.isfinite(xyz).all()
    assert (PARENT.solid_layers, PARENT.level) == (2, 2)


def test_reject_interphase_with_missing_motion_or_incompatible_parameters():
    for params in [(2, 0, 6), (4, 2, 0), (2, 2, 1), (3, 2, 6)]:
        with pytest.raises(ValueError):
            Bond(*params)
    with pytest.raises(ValueError, match="無接触"):
        build((None, None, None, dict(columns=32, last_flexion_deg=90, contact_load_N=0.1)), Bond(2, 2, 6))


@cpp
def test_recorded_quadrature_locations_reproduce_force_and_first_moment():
    other = PRIMARY[::-1].copy()
    other[:, 2] = 0.02 * (0.48 - other[:, 0])
    results = section(PRIMARY[None], other[None], 4)[0]
    points = section(PRIMARY[None], other[None], 4, samples=True)
    u, v, a, gap = points.T
    assert np.all((u >= 0) & (u <= 1) & (v >= 0) & (v <= 1) & (gap > 0))
    assert len(points) == results[3] > 0
    np.testing.assert_allclose(
        results[[0, 1, 2, 4, 5, 6, 7]],
        (a.sum(), a @ gap, gap.max(), a @ u, a @ v, (a * gap) @ u, (a * gap) @ v),
        rtol=1e-12,
        atol=1e-13,
    )
    with pytest.raises(ValueError):
        section(np.array([PRIMARY, PRIMARY]), other[None], 4, samples=True)


@cpp
@pytest.mark.parametrize("triangles", [True, False])
def test_mapping_returns_both_material_locations_and_original_integral(triangles):
    a = np.stack([PRIMARY, PRIMARY + [1, 0, 0]])
    b = a[:, ::-1].copy()
    b[..., 2] = -0.01 * (0.5 + b[..., 0])
    if triangles:
        b = b[:, [[0, 1, 2], [2, 3, 0]]].reshape(-1, 3, 3)
    u, v, wt, g, face, target, r, s = section(a, b, 4, mapping=True).T
    ix = face.astype(int)
    iy = target.astype(int)
    assert set(iy) == set(range(len(b)))
    assert (ix == (iy // 2 if triangles else iy)).all()
    # Primary normal +z; the hit is a distance g below the primary.
    x = np.column_stack((u + ix, v, -g))
    if triangles:
        N = np.column_stack((1 - r - s, r, s))
    else:
        N = np.column_stack(((1 - r) * (1 - s), r * (1 - s), r * s, (1 - r) * s))
    np.testing.assert_allclose(x, np.einsum("ni,nij->nj", N, b[iy]), atol=2e-14)
    result = section(a, b, 4)
    np.testing.assert_allclose(np.bincount(ix, wt), result[:, 0])
    np.testing.assert_allclose(np.bincount(ix, wt * g), result[:, 1])
    assert section(a, b + [0, 0, 0.1], 4, mapping=True).shape == (0, 8)


def test_pressure_quantile_decomposes_the_area_denominator_and_mass_threshold():
    decompose = runpy.run_path(str(TOOLS / "check-pip-rank.py"))["decomposition"]
    a = np.array([[1.0, 1], [0.1, 0.2], [0, 0]])
    b = np.array([[1.0, 1], [0.15, 0.2], [0.001, 0.0001]])
    r = decompose(a, b)
    assert not r["switched"]
    assert r["tracked_load_contribution_MPa"] == 0
    assert r["tracked_area_contribution_MPa"] == pytest.approx(-2 / 3)
    assert r["pressure_values_MPa"] == pytest.approx(-2 / 3)
    # 圧力を固定して面積の重みだけを変えると、分位点を決める面が変わる。
    c = np.array([[1.0, 1], [0.02, 0.04], [0, 0]])
    r = decompose(a, c)
    assert r["switched"]
    assert r["area_weights_MPa"] == pytest.approx(-1.0)
    assert r["pressure_values_MPa"] == 0
    assert r["face_switch_MPa"] == pytest.approx(-1.0)
    d = np.array([[1.0, 1], [0, 0], [0, 0]])
    assert decompose(a, d)["changed_set_MPa"] == pytest.approx(-1.0)
    assert np.isnan(decompose(d, np.zeros_like(d))["second_p95_MPa"])
    with pytest.raises(ValueError):
        decompose(a, np.array([[1.0, 1], [0, 0.1], [0, 0]]))


def test_frozen_pressure_split_is_additive_and_order_independent():
    split = runpy.run_path(str(TOOLS / "check-pip-rank.py"))["fixed_field_split"]
    a, b = (np.array([[2.0, force]]) for force in (8.0, 11.0))
    ap, bp = (np.array([[2.0, force]]) for force in (4.0, 12.0))
    ka, kb = np.array([10.0]), np.array([20.0])
    r = split(a, b, ap, bp, ka, kb)
    reverse = split(b, a, bp, ap, kb, ka)
    assert r["integration_MPa"] == -2.5
    assert r["direct_stiffness_MPa"] == 2.5
    assert r["equilibrated_shape_MPa"] == 1.5
    for col in ("integration_MPa", "direct_stiffness_MPa", "equilibrated_shape_MPa"):
        assert r[col] == -reverse[col]
    assert split(a, b, ap, bp, ka, ka)["direct_stiffness_MPa"] == 0
    assert split(a, b, ap, 0 * bp, ka, kb) == {}
    with pytest.raises(ValueError):
        split(a, b, ap, bp, ka, 0 * kb)


def test_pressure_profiles_keep_same_penalty_across_layers_and_pair_order():
    base = baselines()[1]
    p = plan("profiles")
    fixed = p["volar_section4_nominal_two"]
    for n in (2, 4, 8):
        c = replace(fixed, solid_layers=n)
        assert c in p.values()
        d = make_pip(c)
        assert [x.findtext("auto_penalty") for x in d.contact] == ["0"] * 4
        np.testing.assert_allclose(
            [float(x.findtext("penalty")) for x in d.contact], [108.0, 108.0, 13.5 * 12 / 0.33, 108.0]
        )
        assert all(x.find("fs_tensor_penalty") is None for x in d.contact)
        auto = replace(c, nominal_penalty=False, tensor_penalty=True)
        assert numerical_axis(auto, c) == "nominal_penalty"
        other = make_pip(auto)
        for s in d.sheets:
            np.testing.assert_array_equal(d.sheets[s].reference, other.sheets[s].reference)
    for changes in (dict(solid_layers=0), dict(variant="intact"), dict(tensor_penalty=True), dict(nominal_penalty=1)):
        with pytest.raises(ValueError):
            replace(base, **(dict(nominal_penalty=True) | changes))


def test_local_and_analytic_decks_keep_default_grids():
    module = runpy.run_path(str(TOOLS / "check-pip-insertion.py"))
    t = np.arange(3, dtype=float)
    x, y = np.meshgrid(np.arange(4), np.arange(3))
    top = np.stack([x, y, np.ones_like(x)], -1)
    reference = np.linspace(top - [0, 0, 0.62], top, 3)
    parent = (np.stack([reference] * 3), np.zeros_like(t), t, {})
    for name in ("hex2", "hex8", "eas", "ans", "standard"):
        d, _ = module["build"](parent, name, 1, 1)
        s = d.sheets["central"]
        np.testing.assert_allclose(s.reference, np.linspace(reference[0], reference[-1], len(s.reference)))
        assert b"central" in d.xml()
    patch = runpy.run_path(str(TOOLS / "check-pip-patch.py"))
    for flags in ({}, {"section": True}, {"sliding": True}, {"warped": True}):
        _, args = next(patch["cases"](**flags))
        d = patch["build"](*args)
        assert b"plane" in d.xml()
        assert float(d.contact[0].findtext("penalty")) == pytest.approx(6.75)


@pytest.mark.parametrize("threshold", [0.21, 0.12, 0.03, 0.001, 0, -0.007, -0.13, -0.45])
def test_analytic_saddle_contact_matches_independent_strip_integration(threshold):
    # x の分割を細かくした直交座標の積分。解析解は 4 象限に分けて u^p v^q を直接積分する。
    patch = runpy.run_path(str(TOOLS / "check-pip-patch.py"))
    cx, cy = patch["CX"], patch["CY"]
    roots = np.array([cx, cx - threshold / cy, cx + threshold / (1 - cy)])
    cuts = np.unique(np.r_[np.linspace(0, 1, 512), roots[(roots > 0) & (roots < 1)]])
    q, w = np.polynomial.legendre.leggauss(18)
    t = (q + 1) / 2
    x = (cuts[:-1, None] + np.diff(cuts)[:, None] * t).ravel()
    wx = (np.diff(cuts)[:, None] * w / 2).ravel()
    v0 = np.clip(cy + threshold / (x - cx), 0, 1)
    lo, hi = np.where(x < cx, 0, v0), np.where(x < cx, v0, 1)
    y = lo[:, None] + (hi - lo)[:, None] * t
    weights = wx[:, None] * (hi - lo)[:, None] * w / 2
    x = x[:, None]
    pressure = 405 * patch["AMPLITUDE"] * ((x - cx) * (y - cy) - threshold)
    nodal = [np.sum(weights * pressure * shape) for shape in ((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y)]
    exact_area, exact_nodal = patch["saddle"](threshold, 405)
    assert weights.sum() == pytest.approx(exact_area, abs=1e-12, rel=1e-12)
    np.testing.assert_allclose(nodal, exact_nodal, atol=1e-13, rtol=1e-12)


def test_additional_fdp_width_sweeps_preserve_both_geometry_series():
    batch = runpy.run_path(str(TOOLS / "prepare-pip-refinement.py"))
    existing = batch["union"](batch["WITH_ENTHESIS"])
    full = batch["union"](batch["WITH_WIDTHS"])
    assert existing.items() <= full.items()
    assert len(full) == len(existing) + 4
    cases = plan("widths")
    assert len(cases) == 10
    assert {key: value for key, value in cases.items() if value.fdp_width_factor <= 4}.items() <= plan(
        "profiles"
    ).items()
    by_key = {c.key: c for c in cases.values()}
    data = evaluate([Observation(c, dict(status="failed"), np.empty(0), {}) for c in cases.values()])
    assert not data["ok"] and not data["full_convergence"]
    assert len(data["pairs"]) == 20
    assert len(data["sweeps"]) == 6
    for sweep in data["sweeps"]:
        assert sweep["axis"] == "fdp_width_factor" and not sweep["ok"]
        a, b, c = (by_key[k] for k in sweep["ids"])
        assert c.fdp_width_factor == 2 * b.fdp_width_factor == 4 * a.fdp_width_factor
        assert b.fdp_section == c.fdp_section
        assert a.fdp_section == b.fdp_section or (a.fdp_section == "mesh" and b.fdp_section == "facets")
    from fingersim.fem.pip.model import fdp_section

    for key in ("facets", "analytic"):
        x, y = (fdp_section(cases[f"volar_section4_{key}_x{n}"]) for n in (8, 16))
        for coarse, fine in zip(x, y, strict=True):
            assert fine.shape == (321, 73, 3)
            np.testing.assert_allclose(fine[::2], coarse, rtol=0, atol=2e-12)
            mismatch = np.max(np.abs(fine[1::2] - (coarse[:-1] + coarse[1:]) / 2))
            assert mismatch < 2.0e-12 if key == "facets" else mismatch > 1.0e-6


def test_rank_threshold_conserves_face_weights_and_detects_a_pure_rank_change():
    margin = runpy.run_path(str(TOOLS / "check-pip-rank-margin.py"))["margin"]
    # 同じ二つの圧力。高圧側の面の面積が総面積の5%を跨ぐ。
    a = np.array([[0.04, 0.08], [0.96, 0.96]])
    b = np.array([[0.06, 0.12], [0.94, 0.94]])
    row, parts = margin(a, b)
    assert row["first_p95_MPa"] == 1 and row["second_p95_MPa"] == 2
    assert row["first_margin_mm2"] == pytest.approx(-0.01)
    assert row["second_margin_mm2"] == pytest.approx(0.01)
    assert row["same_high_set"] and row["pressure_mm2"] == row["contact_set_mm2"] == 0
    assert row["crossing_weight"] == pytest.approx(0.5)
    assert row["area_mm2"] == pytest.approx(0.02)
    assert sum(p["delta_mm2"] for p in parts) == pytest.approx(row["delta_mm2"])
    assert margin(a, a) is None
    assert margin(a * 0, b) is None


def test_rank_threshold_separates_contact_change_from_pressure_change():
    margin = runpy.run_path(str(TOOLS / "check-pip-rank-margin.py"))["margin"]
    a = np.array([[0.04, 0.08], [0.96, 0.96], [0, 0]])
    b = np.array([[0.04, 0.04], [0.96, 0.96], [0.08, 0.2]])
    row, parts = margin(a, b, cut=1.5)
    assert not row["same_high_set"] and row["crossing_weight"] is None
    assert row["crossing_count"] == row["changed_count"] == 1
    assert row["pressure_mm2"] == pytest.approx(-0.04)
    assert row["contact_set_mm2"] == pytest.approx(0.076)
    assert row["area_mm2"] == 0
    assert parts[0]["first_MPa"] is None and parts[0]["face_id"] == 3
    with pytest.raises(ValueError, match="主面"):
        margin(a[:-1], b)
    with pytest.raises(ValueError, match="境界"):
        margin(a, b, cut=np.nan)


def test_volar_thirty_two_layers_do_not_replace_earlier_failing_sweeps():
    cases = list(plan("volar_layers").values())
    assert [c.layers for c in cases] == [2, 4, 8, 16, 32]
    assert all(replace(c, solid_layers=2) == cases[0] for c in cases)
    assert cases[-2] == plan("thickness")["volar_section4_sixteen"]
    tests, _ = criteria(cases[0], True)
    assert tests["fdp_a3_p95_MPa"] == (0.05, 0.001, "pressure")
    obs = []
    for c, p in zip(cases, [1.25, 1.2, 1.13, 1.01, 1.0], strict=True):
        angles = c.angles[c.preload :]
        data = {name: np.ones_like(angles) for name in tests}
        data["fdp_a3_p95_MPa"] *= p
        obs.append(Observation(c, dict(status="completed"), angles, data))
    rows = evaluate(obs)
    assert not rows["ok"]
    assert [r["ok"] for r in rows["sweeps"]] == [False, False, True]
    ids = {c.key: c.layers for c in cases}
    assert {(ids[p["first"]], ids[p["second"]]) for p in rows["pairs"] if not p["diagnostic_only"]} == {
        (4, 8),
        (8, 16),
        (16, 32),
    }


def test_attachment_controls_start_from_same_corrected_solid_without_changing_thresholds():
    cases = plan("attachment_controls")
    assert len(cases) == len(set(cases.values())) == 12
    for c in cases.values():
        assert {2, 4, 8} == {v.layers for v in cases.values() if c.variant == v.variant}
        assert {v.variant for v in cases.values() if c.layers == v.layers} == {
            "intact",
            "central-release",
            "triangle-release",
            "transverse-release",
        }
        intact = replace(c, variant="intact")
        assert intact in plan("sections").values()
        assert criteria(c, True) == criteria(intact, True)
        assert c.angle == 90 and not c.dynamic and c.load == 1 and not c.support_layers
        assert c.section_order == 4 and c.tensor_penalty


def test_dorsal_thirty_two_layers_keep_five_distinct_support_and_grading_conditions():
    cases = plan("dorsal_layers")
    assert len(cases) == len(set(cases.values())) == 20
    base = plan("thickness") | plan("grading")
    assert {k: c for k, c in cases.items() if c.layers != 32}.items() <= base.items()
    for name, c in cases.items():
        assert not c.volar
        assert c.section_order == 4 and c.tensor_penalty
        assert criteria(c, True)[0]["p1_dorsal_p95_MPa"] == (0.05, 0.001, "pressure")
        if c.layers == 32:
            assert replace(c, solid_layers=16) == base[name.replace("_thirty_two", "_sixteen")]
        assert {4, 8, 16, 32} == {v.layers for v in cases.values() if replace(v, solid_layers=c.layers) == c}


def test_volar_grading_changes_only_spacing_and_thickness_and_retains_failed_interval():
    cases = plan("volar_grading")
    assert len(cases) == 8
    assert {k: c for k, c in plan("grading").items() if c.volar}.items() <= cases.items()
    obs = []
    for k, c in cases.items():
        same = plan("volar_layers")[k.replace("_graded_", "_")]
        assert c == same or c == replace(same, layer_spacing="graded")
        angles = c.angles[c.preload :]
        tests, _ = criteria(c, True)
        assert tests["fdp_a3_p95_MPa"] == (0.05, 0.001, "pressure")
        s = {name: np.ones_like(angles) for name in tests}
        if c.layers == 8 and c.layer_spacing == "graded":
            s["fdp_a3_p95_MPa"][80] = 1.08
        obs.append(Observation(c, dict(status="completed"), angles, s))
    result = evaluate(obs)
    assert not result["ok"]
    assert sorted(s["ok"] for s in result["sweeps"]) == [False, True, True, True]


def test_fdp_length_sweeps_are_separate_from_width_and_use_same_criteria():
    cases = plan("lengths")
    by_key = {c.key: c for c in cases.values()}
    assert len(by_key) == len(cases) == 10
    assert {k: c for k, c in cases.items() if c.fdp_length_factor == 1}.items() <= plan("widths").items()
    result = evaluate([Observation(c, dict(status="failed"), np.empty(0), {}) for c in cases.values()])
    assert not result["ok"] and not result["full_convergence"]
    assert len(result["pairs"]) == 21
    assert [r["axis"] for r in result["sweeps"]].count("fdp_width_factor") == 3
    assert [r["axis"] for r in result["sweeps"]].count("fdp_length_factor") == 4
    for sweep in result["sweeps"]:
        assert not sweep["ok"]
        a, b, c = (by_key[k] for k in sweep["ids"])
        axis = sweep["axis"]
        assert getattr(c, axis) == 2 * getattr(b, axis) == 4 * getattr(a, axis)
        assert numerical_axis(a, c) == numerical_axis(c, b) == axis
        assert criteria(c, True) == criteria(a, True)
    base = cases["volar_section4_two"]
    for opts in (dict(solid_layers=0), dict(fdp_length_factor=3), dict(fdp_length_factor=2.0), dict(volar_grid="fine")):
        with pytest.raises(ValueError):
            replace(base, **(dict(fdp_length_factor=2) | opts))
    with pytest.raises(ValueError):
        replace(baselines()[0], solid_layers=2, fdp_length_factor=2)


@pytest.mark.parametrize("width,length", [(1, 2), (2, 4), (4, 2), (1, 8)])
def test_fdp_length_preserves_reference_planes_grips_and_attachments(width, length):
    c = next(x for x in plan("lengths").values() if x.fdp_width_factor == width and x.fdp_length_factor == length)
    a, b = make_pip(replace(c, fdp_length_factor=1)), make_pip(c)
    assert a.sheets.keys() == b.sheets.keys()
    for key, old in a.sheets.items():
        new = b.sheets[key]
        if key != "fdp":
            np.testing.assert_array_equal(new.reference, old.reference)
            continue
        assert new.reference.shape == (3, 20 * width + 1, 72 * length + 1, 3)
        np.testing.assert_array_equal(new.reference[:, :, ::length], old.reference)
        for i in range(1, length):
            t = i / length
            expected = (1 - t) * old.reference[:, :, :-1] + t * old.reference[:, :, 1:]
            np.testing.assert_allclose(new.reference[:, :, i::length], expected, rtol=0, atol=1e-12)
    for (ai, ab, aw), (bi, bb, bw) in zip(a.grips, b.grips, strict=True):
        assert ab == bb and ai.shape == bi.shape
        np.testing.assert_array_equal(aw, bw)
    for (_, ab, ax, af, ad), (_, bb, bx, bf, bd) in zip(a.supports, b.supports, strict=True):
        assert (ab, af, ad) == (bb, bf, bd)
        np.testing.assert_array_equal(ax, bx)


def test_extended_batch_round_trip_checks_full_manifests_and_all_new_labels(tmp_path):
    import json

    batch = runpy.run_path(str(TOOLS / "prepare-pip-refinement.py"))
    known = {name: batch["manifest"](name) for name in batch["batches"]()[-1]}
    target = tmp_path / "pip-groups.json"
    assert {"volar_layers", "compression", "lengths", "distortion", "precision"} <= known.keys()
    for groups in batch["batches"]():
        target.write_text(json.dumps({n: known[n] for n in groups}))
        assert batch["groups_for"](tmp_path) == groups
    names = [next(reversed(known[n]["cases"])) for n in ("volar_layers", "compression", "lengths")]
    assert len(set(batch["resolve_names"](groups, names))) == 3
    assert len(batch["union"](batch["WITH_LENGTHS"])) == len(batch["union"](batch["WITH_COMPRESSION"])) + 8
    assert len(batch["union"](batch["WITH_DISTORTION"])) == len(batch["union"](batch["WITH_LENGTHS"])) + 20
    assert len(batch["union"](batch["WITH_PRECISION"])) == len(batch["union"](batch["WITH_DISTORTION"])) + 2
    assert len(batch["union"](batch["WITH_VOLAR_GRADING"])) == len(batch["union"](batch["WITH_PRECISION"])) + 1
    assert len(batch["union"](batch["WITH_DORSAL_LAYERS"])) == len(batch["union"](batch["WITH_VOLAR_GRADING"])) + 5
    assert (
        len(batch["union"](batch["WITH_ATTACHMENT_CONTROLS"])) == len(batch["union"](batch["WITH_DORSAL_LAYERS"])) + 9
    )
    assert len(batch["union"](batch["WITH_FDS_MARGIN"])) == len(batch["union"](batch["WITH_ATTACHMENT_CONTROLS"])) + 4
    assert len(batch["union"](batch["WITH_PRECISION_CONTROLS"])) == len(batch["union"](batch["WITH_FDS_MARGIN"])) + 4
    assert len(batch["union"](batch["WITH_PAIRED_LAYERS"])) == len(batch["union"](batch["WITH_PRECISION_CONTROLS"])) + 2
    assert len(batch["union"](batch["WITH_PAIRED_MARGIN"])) == len(batch["union"](batch["WITH_PAIRED_LAYERS"])) + 4
    old = batch["WITH_FOOTPRINT_LAYERS"]
    assert len(batch["union"](old)) == len(batch["union"](batch["WITH_PAIRED_MARGIN"])) + 5
    previous = batch["WITH_FDP_LENGTH"]
    assert len(batch["union"](previous)) == len(batch["union"](old)) + 1
    paired = batch["WITH_PAIRED_STEPS"]
    assert len(batch["union"](paired)) == len(batch["union"](previous)) + 10
    assert groups == batch["WITH_SECTION_COMPONENTS"] == paired + ("section_components",)
    assert len(batch["union"](groups)) == len(batch["union"](paired)) + 6
    fine = plan("fdp_length")
    assert {c.fdp_length_factor for c in fine.values()} == {4, 8, 16}
    for label, c in fine.items():
        if c.fdp_length_factor != 16:
            assert c == plan("lengths")[label]
        assert replace(c, fdp_length_factor=1) == plan("lengths")["volar_section4_two"]
    aliases = runpy.run_path(str(TOOLS / "summarize-pip-refinement.py"))["aliases"]()
    assert set(aliases) == set(batch["union"](groups))
    known["lengths"]["cases"][names[-1]] = "changed"
    target.write_text(json.dumps(known))
    with pytest.raises(ValueError):
        batch["groups_for"](tmp_path)


@pytest.mark.parametrize("spacing", ["uniform", "graded"])
def test_direct_footprint_check_at_64_layers_retains_16_to_32_failure(spacing):
    variants = plan("footprint_layers")
    assert len(set(variants.values())) == len(variants) == 15
    bases = [c for c in plan("dorsal_layers").values() if c.layers == 16]
    assert len(bases) == 5
    assert {replace(c, solid_layers=n) for c in bases for n in (16, 32, 64)} == set(variants.values())
    cases = [
        v
        for v in variants.values()
        if v.layer_spacing == spacing and v.central_mount == "footprint" and not v.support_layers
    ]
    assert [c.layers for c in cases] == [16, 32, 64]
    assert all(c.central_mount == "footprint" and not c.support_layers and not c.volar for c in cases)
    assert all(replace(c, solid_layers=16) == cases[0] for c in cases)
    prev = [c for c in plan("dorsal_layers").values() if replace(c, solid_layers=16) == cases[0]]
    assert {v.layers for v in prev} == {4, 8, 16, 32}
    checks, _ = criteria(cases[0], True)
    field = "p1_dorsal_p95_MPa"
    assert checks[field] == (0.05, 0.001, "pressure")
    obs = []
    for c, p in zip([*prev, cases[-1]], [1.11, 1.07, 1.06, 0.84, 0.83], strict=True):
        assert criteria(c, True) == criteria(cases[0], True)
        angles = c.angles[c.preload :]
        data = {name: np.ones_like(angles) for name in checks}
        data[field] *= p
        obs.append(Observation(c, dict(status="completed"), angles, data))
    result = evaluate(obs)
    assert not result["ok"]
    assert [v["ok"] for v in result["sweeps"]] == [True, False, True]
    required = {(v["first"], v["second"]) for v in result["pairs"] if not v["diagnostic_only"]}
    assert (cases[0].key, cases[1].key) in required
    assert (cases[1].key, cases[2].key) in required


def test_paired_step_and_thickness_controls_are_orthogonal_and_keep_common_times():
    cases = plan("paired_steps")
    baseline = plan("paired_layers")
    assert len(cases) == len({c.key for c in cases.values()}) == 15
    assert {name: cases[name] for name in baseline} == baseline
    for name, b in baseline.items():
        assert b.contact_tangent == "full" and b.position_correction and b.paired_contact
        for suffix, step, length in [("_two_degrees", 2.0, 109), ("_half_degree", 0.5, 409)]:
            c = cases[name + suffix]
            assert c == replace(b, increment=step)
            assert len(c.times) == length
            assert numerical_axis(b, c) == "increment"
            one, two = sorted((b, c), key=lambda x: len(x.times))
            # 2° は指定角度に合わせて端だけ短い。添字の間引きで比べない。
            _, i, j = np.intersect1d(np.rint(one.times * 180), np.rint(two.times * 180), return_indices=True)
            assert len(i) == len(one.angles)
            np.testing.assert_allclose(one.times[i], two.times[j], rtol=0.0, atol=1e-14)
            np.testing.assert_array_equal(one.angles[i], two.angles[j])
            np.testing.assert_allclose(one.forces[i], two.forces[j], rtol=0.0, atol=1e-14)
            assert numerical_axis(c, replace(c, solid_layers=4 if c.layers != 4 else 2)) == "solid_layers"
            assert numerical_axis(b, replace(c, solid_layers=4 if c.layers != 4 else 2)) is None


def test_fdp_thickness_direction_and_top_are_separate_and_all_intermediate_solids_are_valid():
    from fingersim.fem.pip.constitutive import CORNERS
    from fingersim.fem.pip.model import fdp_section
    from fingersim.fem.pip.volume import determinants

    cases = plan("section_components")
    base = plan("widths")
    assert len(cases) == len({c.key for c in cases.values()}) == 12
    assert {k: v for k, v in cases.items() if k in base} == {
        k: v for k, v in base.items() if v.fdp_width_factor in (4, 8, 16)
    }
    for factor in (4, 8, 16):
        ref = {c.fdp_section: c for c in cases.values() if c.fdp_width_factor == factor}
        shapes = {}
        for name, c in ref.items():
            assert replace(c, fdp_section="facets") == ref["facets"]
            assert numerical_axis(c, replace(c, fdp_width_factor=factor // 2)) == "fdp_width_factor"
            top, back = fdp_section(c)
            assert top.shape == back.shape == (20 * factor + 1, 73, 3)
            shapes[name] = (top, back - top)
            if name in ("analytic_profile", "analytic_offset"):
                assert numerical_axis(ref["facets"], c) is None
                with pytest.raises(ValueError):
                    replace(c, fdp_width_factor=1)
                # 棄却を判定する際と同じ基準配置の 27 係数。全体を見て、隅も検査する。
                grid = np.linspace(back.round(11), top.round(11), c.layers + 1)
                mesh = np.indices(np.subtract(grid.shape[:3], 1)).reshape(3, -1).T
                for start in range(0, len(mesh), 4096):
                    ids = mesh[start : start + 4096, None, :] + (1 + CORNERS[:, ::-1].astype(int)) // 2
                    coef, gauss = determinants(grid[tuple(ids.transpose(2, 0, 1))])
                    assert coef.min() > 0 and gauss.min() > 0
        a, b = shapes["facets"]
        x, y = shapes["analytic"]
        assert not np.allclose(a, x) and not np.allclose(b, y)
        np.testing.assert_allclose(shapes["analytic_profile"], (x, b), rtol=0, atol=3e-15)
        np.testing.assert_allclose(shapes["analytic_offset"], (a, y), rtol=0, atol=3e-15)
        np.testing.assert_allclose((a + b) + (x + y), (a + y) + (x + b), rtol=0, atol=5e-15)


def test_fdp_four_equilibria_use_common_pressure_peak_and_preserve_missing_values():
    from fingersim.fem.pip.section_components import SHAPES, tables

    records = {}
    for name, c in reversed(list(plan("section_components").items())):
        a = c.angles[c.preload :]
        tests, pairs = criteria(c, True)
        s = {n: np.ones_like(a) for n in tests}
        s["angle_deg"] = a.copy()
        for p in pairs:
            for k in ("normal_N", "area_mm2"):
                s[f"{p}_{k}"] = np.ones_like(a)
        case = SHAPES.index(c.fdp_section)
        s["fdp_a3_p95_MPa"][111] = (1.0, 2.0, 4.0, 7.0)[case]
        s["fdp_a3_normal_N"][111] = (2.0, 3.0, 5.0, 8.0)[case]
        s["fdp_a3_normal_N"][112] = 80.0 + case
        if case == 2:
            s["fds_radial_fdp_p95_MPa"][5] = np.nan
            s["fds_radial_fdp_area_mm2"][5] = 0
            s["fds_radial_fdp_normal_N"][5] = 0
        records[name] = Observation(
            c, dict(id=c.key, status=("completed" if c.fdp_width_factor == 16 or case != 3 else "rejected")), a, s
        )

    out = tables(records)
    assert len(out["section-geometry.csv"]) == 12
    g = out["section-geometry.csv"][-4:]
    assert g[0]["area_mm2"] == pytest.approx(8.230186356)
    assert g[3]["area_mm2"] == pytest.approx(8.582838842)
    assert g[0]["profile_max_mm"] == g[2]["profile_max_mm"] == 0
    assert g[3]["rotation_max_deg"] == pytest.approx(11.32335, abs=1e-5)
    assert g[1]["offset_max_mm"] < 1e-12 and g[2]["offset_max_mm"] > 0.2
    assert len(out["section-contrasts.csv"]) == 6 * 53
    peaks = {r["quantity"]: r for r in out["section-peaks.csv"] if r["contact"] == "fdp_a3"}
    p = peaks["fdp_a3_p95_MPa"]
    assert p["branch"] == "extension" and p["angle_deg"] == 69 and p["columns"] == 320
    assert p["difference"] == 6 and p["profile"] == 2 and p["offset"] == 4 and p["interaction"] == 2
    assert p["p95_relative"] == pytest.approx(6 / 7)
    assert peaks["fdp_a3_normal_N"]["case3"] == 8
    missing = [r for r in out["section-history.csv"] if r["available"] < 4]
    assert len(missing) == 1 and missing[0]["case2"] is None and missing[0]["difference"] == 0
    assert "profile" not in missing[0]
    a = records["volar_section4_analytic_offset_x16"]
    a.series["fds_radial_fdp_area_mm2"][5] = 1
    with pytest.raises(ValueError, match="接触面積"):
        tables(records)
    a.series["angle_deg"][0] = 1
    with pytest.raises(ValueError, match="角度列"):
        tables(records)
    a.row["id"] = "wrong"
    with pytest.raises(ValueError, match="試験計画"):
        tables(records)


def test_rank_margin_follows_the_old_boundary_even_when_both_pressures_are_equal():
    from types import SimpleNamespace

    api = runpy.run_path(str(TOOLS / "check-pip-rank-margin.py"))
    continuation = api["continuation"]
    a = np.array([[0.04, 0.08], [0.96, 0.96]])
    b = np.array([[0.06, 0.12], [0.94, 0.94]])
    c = np.array([[0.053, 0.106], [0.947, 0.947]])

    def trial(layers, z):
        return SimpleNamespace(
            d=SimpleNamespace(case=PipCase(solid_layers=layers, level=0)),
            info={"files": {"solve.xplt": str(layers)}},
            frames=lambda _: [("f62", 62), ("e62", 90)],
            x=np.zeros((2, 3)),
            par={"p1_dorsal": (None, [0, 1])},
            section=lambda key, i, n: z if i == 62 and n == 8 else a,
            calc=lambda key, i, n: z if i == 62 and n == 0 else a,
        )

    B, C = trial(4, b), trial(8, c)
    source, _ = api["margin"](a, b)
    row = dict(
        source,
        first="old",
        first_xplt="2",
        second=B.d.case.key,
        second_xplt="4",
        contact="p1_dorsal",
        axis="solid_layers",
        peak_pose="f62",
        pose="f62",
        method="solver",
    )
    kept = list(continuation(B, C, "solid_layers", [dict(row, pose="e62"), row, dict(row, method="frozen8")]))
    assert len(kept) == 2
    for t in kept:
        assert t["first_p95_MPa"] == t["second_p95_MPa"] == 2
        assert t["threshold_MPa"] == 1.5 and t["reference_margin_mm2"] == pytest.approx(-0.01)
        assert t["second_margin_mm2"] == pytest.approx(0.003)
    for modified in (
        [row, row],
        [dict(row, second_area_mm2=1.5)],
        [dict(row, second_xplt="wrong")],
        [dict(row, pose="e62")],
    ):
        with pytest.raises(ValueError):
            list(continuation(B, C, "solid_layers", modified))
    with pytest.raises(ValueError):
        list(continuation(B, trial(8, c * 0), "solid_layers", [row]))


def test_replay_prefix_keeps_every_consecutive_step_until_the_first_disagreement():
    from types import SimpleNamespace as Data

    prefix = runpy.run_path(str(TOOLS / "check-pip-insertion.py"))["shared_prefix"]

    def source(digest, times):
        row = dict.fromkeys(
            (
                "id",
                "input_sha256",
                "registration_sha256",
                "binary_sha256",
                "contact_patch_sha256",
                "solver",
                "threads",
                "system",
            ),
            "same",
        )
        row.update(libraries={"libfebioxml.so": digest, "other.so": "common"}, xplt_sha256=digest, status="failed")
        return Data(saved=np.array(times), case=Data(preload=1), trial=Data(row=row), negative=True)

    first = source("a", [0, 1, 1.25, 1.5, 2])
    second = source("b", [0, 1, 1.25, 1.5000001, 2])
    assert prefix(first, second) == prefix(second, first) == 3
    assert prefix(first, source("b", [0, 1, 1.25, 1.5])) == 4
    for seq in ([], [0, 1], [0, 1, 1.4], [0, 1, 1.25, 1.25], [0, 1, 1.25, np.nan]):
        with pytest.raises(ValueError):
            prefix(first, source("b", seq))
    for key in ("binary_sha256", "input_sha256", "system", "solver", "threads", "status", "xplt_sha256"):
        other = source("b", first.saved)
        other.trial.row[key] = "a"
        with pytest.raises(ValueError):
            prefix(first, other)
    for key, value in (("other.so", "diff"), ("extra.so", "new"), ("libfebioxml.so", "a")):
        other = source("b", first.saved)
        other.trial.row["libraries"][key] = value
        with pytest.raises(ValueError):
            prefix(first, other)
    second.negative = False
    with pytest.raises(ValueError):
        prefix(first, second)


def test_replay_load_is_checked_throughout_cut_and_excluded_load_remains_visible(monkeypatch):
    from types import SimpleNamespace as Data

    fields = runpy.run_path(str(TOOLS / "check-pip-insertion.py"))["replay_fields"]
    nodes = np.zeros((2, 3, 5))
    deck = Data(sheets={"central": Data(nodes=nodes)}, set_steps=lambda *args: None, angles=np.arange(5.0))
    data = {("fs normal load", i): np.zeros((5, 12, 1)) for i in (1, 3)}
    parent = Data(trial=Data(deck=deck), path=None, saved=np.arange(5.0))
    monkeypatch.setattr(fields.__globals__["xplt"], "read", lambda *args, **kw: data)
    monkeypatch.setitem(fields.__globals__, "history", lambda *args: {"central": np.zeros((5, 2, 3, 5, 3))})
    data["fs normal load", 1][:, 0, 0] = 1.0
    data["fs normal load", 3][4, [3, 6], 0] = 0.001
    x, t, info = fields(parent, 4, 2)
    assert x.shape == (4, 2, 3, 3, 3)
    np.testing.assert_array_equal(t, parent.saved[:4])
    assert info["excluded_peak_load_N"] == {"p1": 0.0, "p2": 0.002}
    for n, c in [(5, 2), (4, 4), (0, 1), (4, 0), (4, 5), (6, 2)]:
        with pytest.raises(ValueError):
            fields(parent, n, c)
    data["fs normal load", 3][1, 7, 0] = 1e-11
    with pytest.raises(ValueError, match="骨からの荷重"):
        fields(parent, 4, 2)
    data["fs normal load", 3][1, 7, 0] = 0.0
    data["fs normal load", 3][4, 6, 0] = np.nan
    with pytest.raises(ValueError, match="接触荷重が不正"):
        fields(parent, 4, 2)
