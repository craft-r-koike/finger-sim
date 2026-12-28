"""掌側 4 組織の力の測定と、既存の判定関数の共用。"""

from __future__ import annotations

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.contact_metrics import axial_fields
from fingersim.fem.solid import Solid

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-loop.py"))


def block():
    z, y, x = np.meshgrid([-1.0, 0.0, 1.0], [-0.5, 0, 0.5], [-2.0, -1.0, 0.0, 1.0, 2.0], indexing="ij")
    return np.stack([x, y, z], -1)


@pytest.mark.parametrize("transverse", [True, False])
def test_material_line_uses_current_tensor_direction(transverse):
    shape = block()
    rng = np.random.default_rng(203)
    moved = shape + rng.normal(size=shape.shape) * 0.025
    sigma = rng.normal(size=(2, 16, 6))
    field, strain = axial_fields(Solid(np.stack([shape, moved]), None), "sheath" if transverse else "fdp", sigma)
    a, b = [api["lengths"](g, transverse).reshape(-1, 3) for g in (shape, moved)]
    length = np.linalg.norm(b, axis=1)
    np.testing.assert_allclose(length / np.linalg.norm(a, axis=1) - 1, strain[1].ravel(), atol=1e-12)
    n = b / length[:, None]
    traction = api["mechanics"].project(sigma[1], n)
    np.testing.assert_allclose((traction * n).sum(1), field[1].ravel(), atol=1e-12)


def test_section_resultant_and_half_weight_at_cut():
    x = block()
    loads = np.zeros_like(x)
    loads[2, 1, 0, 0] = -1.0
    loads[0, 1, 2, 0] = 0.4
    loads[2, 1, 3, 0] = 10.0
    force, moment, tension, _ = api["section"](x, 0.0, loads, "fdp")
    assert tension == pytest.approx(0.8)
    np.testing.assert_allclose(force, [0.8, 0, 0])
    np.testing.assert_allclose(moment, [0, 1.2, 0])
    with pytest.raises(ValueError):
        api["section"](x, 0.0, loads, "fds_ulnar")
    with pytest.raises(ValueError):
        api["section"](x[:, :, [0, 3, 1, 2, 4]], 0.0, loads, "fdp")


def test_comparison_needs_one_dimension_and_same_parent():
    def rec(**options):
        d = dict(
            parent="p",
            steps=[0, 1],
            cycle=True,
            input="i",
            xplt="x",
            anchor="all",
            ff=[1, 1, 1],
            af=[1, 1, 1],
            sf=[1, 1, 1],
            order=4,
            scale=1.0,
        )
        d.update(options)
        return SimpleNamespace(info=d)

    assert api["compatible"](rec(), rec(sf=[2, 1, 1])) == ("fds_t", 1, 2)
    assert api["compatible"](rec(), rec(ff=[1, 1, 2], curved="fdp-length")) == ("fdp_l", 1, 2)
    a = rec(af=[1, 1, 2], ff=[1, 1, 2], curved="fdp-length", tie_sections="both-length")
    b = rec(af=[1, 1, 2], ff=[1, 1, 2], curved="both-length", tie_sections="both-length")
    assert api["compatible"](a, b) == ("curved", "fdp-length", "both-length")
    assert api["audit"]["reverse_comparison"]("curved", "both-length", "fdp-length")
    assert not api["audit"]["reverse_comparison"]("tie_sections", "a3-length", "both-length")
    assert api["compatible"](rec(), rec(af=[1, 2, 2])) is None
    u = rec(ff=[1, 2, 1], curved="fdp")
    assert api["compatible"](rec(), u) == ("fdp_w", 1, 2)
    assert api["compatible"](u, rec(ff=[1, 4, 1], curved="fdp")) == ("fdp_w", 2, 4)
    assert api["compatible"](u, rec(ff=[1, 4, 1])) is None
    assert api["compatible"](u, rec(ff=[1, 2, 1])) == ("curved", "fdp", "none")
    assert api["compatible"](u, rec(ff=[1, 2, 1], af=[1, 4, 1], curved="both")) == ("a3_c", 1, 4)
    assert api["compatible"](rec(), rec(ff=[1, 2, 1], af=[1, 2, 1], curved="both")) is None
    same_grid = dict(ff=[1, 2, 1], af=[1, 2, 1])
    for source, target in (("none", "both"), ("fdp", "a3")):
        assert api["compatible"](rec(**same_grid, curved=source), rec(**same_grid, curved=target)) is None
        with pytest.raises(ValueError):
            api["audit"]["reverse_comparison"]("curved", source, target)
    for source, target in (("none", "fdp"), ("none", "a3"), ("fdp", "both"), ("a3", "both")):
        assert not api["audit"]["reverse_comparison"]("curved", source, target)
        assert api["audit"]["reverse_comparison"]("curved", target, source)
    with pytest.raises(ValueError):
        api["align_case"](None, None, u.info)
    with pytest.raises(ValueError):
        api["compatible"](rec(), rec(xplt="other", scale=0.5))


def test_febio_refined_target_preserves_all_except_fdp_discretization():
    from dataclasses import replace

    from fingersim.fem.pip.model import PipCase

    p = PipCase(
        variant="flexors", solid_layers=2, increment=1.0, mu=0.04, tensor_penalty=True, section_order=4, dynamic=True
    )
    info = dict(anchor="all", order=4, scale=1.0, sf=(1, 1, 1), af=(1, 1, 1), ff=(1, 2, 1), cycle=True)
    candidate = replace(p, fdp_width_factor=2, fdp_section="facets")
    api["align_case"](p, candidate, info)
    api["align_case"](p, replace(p, fdp_length_factor=2), info | dict(ff=(1, 1, 2)))
    for c in (
        p,
        replace(candidate, fdp_section="analytic"),
        replace(candidate, load=2.0),
        replace(candidate, fdp_length_factor=2),
    ):
        with pytest.raises(ValueError):
            api["align_case"](p, c, info)
    for alt in (
        dict(af=(1, 1, 2)),
        dict(anchor="traction"),
        dict(order=8),
        dict(scale=2.0),
        dict(ff=(2, 2, 1)),
        dict(cycle=False),
    ):
        with pytest.raises(ValueError):
            api["align_case"](p, candidate, info | alt)


def test_material_axis_difference_without_change_in_solid_geometry():
    shape = block()
    shape[..., 2] += 0.01 * shape[..., 1] * shape[..., 0]
    ops = api["audit"]["api"]
    grid = ops["refine"](shape, (1, 2, 1))
    nodes = np.arange(grid.size // 3).reshape(grid.shape[:-1])
    sh = SimpleNamespace(reference=grid, nodes=nodes + 1)
    d = SimpleNamespace(
        times=[0, 1], angles=[0, 5], forces=[0, 1], base_indices=[0, 1], contacts=["fdp_a3"], sheets=dict(fdp=sh)
    )
    b = ops["material_axis"](shape, (1, 2, 1), 2)
    z = SimpleNamespace(
        d=d,
        grid=dict(fdp=nodes),
        X=grid.reshape(-1, 3),
        bodies={"fdp": (0, 0, 0, b)},
        factors={"fdp": (1, 2, 1)},
        fdp_axis="parent",
    )
    target = SimpleNamespace(deck=d)
    q = api["reference_match"](z, target)
    assert q["reference_max_mm"] == 0 and q["axis_max_deg"] > 0 and q["changed_axes"] == len(b) // 2
    z.fdp_axis = "grid"
    with pytest.raises(ValueError):
        api["reference_match"](z, target)
    z.bodies = {"fdp": (0, 0, 0, ops["material_axis"](grid, (1, 1, 1), 2))}
    assert api["reference_match"](z, target)["axis_max_deg"] == 0.0
    sh.reference = grid.copy()
    sh.reference[0, 0, 0, 0] += 0.01
    with pytest.raises(ValueError):
        api["reference_match"](z, target)


material = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-coupled-material.py"))


@pytest.mark.parametrize("transverse", [False, True])
def test_material_cell_lines_and_center_window(transverse):
    z = block()
    z[..., 0] = 2 * z[..., 0] + 0.1
    mask = material["mask"](z, transverse).reshape(2, 2, 4)
    assert mask.all() if transverse else ((~mask[:, :, 3]).all() and mask[:, :, :3].all())
    grid = np.arange(z[..., 0].size).reshape(z.shape[:-1])
    ids = material["pressure"]["api"]["strip"]["connectivity"](grid)[0]
    y = z + np.random.default_rng(123).normal(0, 0.03, z.shape)
    x = material["material_lines"](y.reshape(-1, 3)[ids], transverse)
    np.testing.assert_allclose(x, api["lengths"](y, transverse).reshape(-1, 3), atol=1e-13)


@pytest.mark.parametrize("stretch", [0.83, 1.02])
def test_gauss_stress_and_fiber_strain_after_rigid_rotation(stretch):
    n = np.array([[1.0, 0.0, 0.0]])
    R = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    f = R @ np.diag([stretch, 1.0, 1.0])
    F = np.broadcast_to(f, (1, 8, 3, 3))
    v = material["values"](F, n, (6.0, 0.3, 144.0), np.full((1, 8), 0.125), n @ f.T, np.ones(1))
    assert v["fiber_strain"][0] == pytest.approx(stretch - 1)
    assert v["tensile_fraction"][0] == float(stretch > 1)
    np.testing.assert_allclose(v["fiber_strain"], v["gp_fiber_strain"])
    np.testing.assert_allclose(v["axial_MPa"], v["gp_axial_MPa"])
    assert np.sign(v["axial_MPa"][0]) == np.sign(stretch - 1)


def test_material_exchange_keeps_original_sampling_and_window_separate():
    q, r, s = np.indices((2, 2, 2))
    terms = material["effects"](-1.0, 2 + q - 2 * r + 3 * s + q * s)
    assert terms["sampling"] == 3
    assert terms["common"] == 1.5
    assert terms["region"] == 3.5
    assert terms["detail"] == -2
    assert terms["fixed_difference"] == -1
    assert terms["difference"] == 6
    with pytest.raises(ValueError):
        material["effects"](1, np.ones((2, 2)))


def test_tissue_factorial_uses_complete_same_case_and_axis():
    obs = SimpleNamespace(case=SimpleNamespace(section_order=4), angles=np.arange(3))
    records = {}
    for i in reversed(range(8)):
        info = dict(parent="p", steps=[0, 1, 2], cycle=True, input="i", xplt="x", anchor="all", order=4, scale=1)
        info.update({k: [1, 1 + ((i >> j) & 1), 1] for j, k in enumerate(("af", "ff", "sf"))})
        records[str(i)] = (SimpleNamespace(info=info, trial={"accepted": True}), obs)
    assert api["factorial"](records, "width") == list("01234567")
    for mod in (dict(sf=[1, 1, 1]), dict(af=[1, 2, 2]), dict(scale=0.5), dict(xplt="y"), dict(release=2)):
        r = records["7"][0]
        with pytest.raises(ValueError):
            api["factorial"](records | {"7": (SimpleNamespace(info=r.info | mod, trial=r.trial), obs)}, "width")
    with pytest.raises(ValueError):
        api["factorial"](records, "length")


def test_tissue_effects_are_additive_with_mixed_terms_kept():
    values = np.array([9.0, 10.0, 11.0, 15.0, 13.0, 14.0, 15.0, 25.0])
    terms = api["joint_effects"](values, "a3_strain")
    assert (terms["independent"], terms["term3"], terms["term7"], terms["interaction"]) == (7, 3, 6, 9)
    assert (terms["a3"], terms["fdp"], terms["fds"]) == pytest.approx((4.5, 5.5, 6.0))
    values[1] = np.nan
    with pytest.raises(ValueError):
        api["joint_effects"](values, "a3_strain")
    missing = api["joint_effects"](values, "fdp_a3_p95_MPa")
    assert (
        missing["available"] == 7 and missing["difference"] == 16 and "a3" not in missing and missing["case1"] is None
    )
    values[-1] = np.nan
    assert "difference" not in api["joint_effects"](values, "fdp_a3_p95_MPa")


def test_fds_graded_mesh_distinguished_from_uniform_series():
    def info(n, kind):
        return dict(
            parent="p",
            steps=[0],
            xplt="x",
            input="k",
            cycle=True,
            af=(1, 1, 1),
            ff=(1, 1, 1),
            sf=(1, n, 1),
            anchor="all",
            order=4,
            scale=1.0,
            fds_spacing=kind,
        )

    a, b, c, d = [
        SimpleNamespace(info=info(n, k)) for n, k in ((1, "uniform"), (2, "edge3"), (4, "edge3"), (2, "uniform"))
    ]
    compatible = api["compatible"]
    assert compatible(a, b) == ("fds_w", 1, 2)
    assert compatible(b, c) == ("fds_w", 2, 4)
    assert compatible(d, c) is None
    assert compatible(d, b) == ("fds_spacing", "uniform", "edge3")
    assert compatible(a, d) == ("fds_w", 1, 2)
    e, f = (SimpleNamespace(info=info(n, "dyadic")) for n in (2, 4))
    assert compatible(a, e) is None
    assert compatible(e, f) == ("fds_w", 2, 4)


@pytest.mark.parametrize("outer, name", [(0, "fds_ulnar"), (-1, "fds_radial")])
def test_dyadic_section_keeps_station_and_all_forces(outer, name):
    from fingersim.fem.pip import edge_spacing as g

    parent = block()
    parent[..., 1] += -2 if outer == 0 else 2
    parent[..., 2] += 0.05 * parent[..., 0] * parent[..., 1]
    n = 4
    fine = g.refine_outer(parent, n, outer)
    j = g.uniform_nodes(2, n, outer)
    reference = fine[:, j]
    # 中央の材料点と全断面の力は異なる標本を使う。追加節点の荷重も含める。
    p = np.zeros_like(fine)
    p[0, 1, 0] = [1, 2, 3]
    p[1, -2, 0] = [-1, 2, 0]
    F, M, T, line = api["section"](fine, 0, p, name, j)
    _, _, _, ref = api["section"](reference, 0, np.zeros_like(reference), name)
    np.testing.assert_array_equal(line, ref)
    np.testing.assert_allclose(F, -p.sum(axis=(0, 1, 2)))
    np.testing.assert_allclose(M, -np.cross(fine, p).sum(axis=(0, 1, 2)))
    tangent = np.diff(reference, axis=2).mean(axis=(0, 1, 2))
    assert T == pytest.approx(F @ tangent / np.linalg.norm(tangent))


def test_match_paired_only_when_all_tissues_have_the_requested_thickness():
    from dataclasses import replace

    from fingersim.fem.pip.study import plan

    cases = plan("paired_layers")
    p = cases["volar_precision_two"]
    q = cases["volar_precision_four"]
    base = dict(anchor="all", cycle=True, scale=1, order=p.section_order)
    for ratio, d in ((1, p), (2, q)):
        info = dict(base, af=(ratio, 1, 1), sf=(ratio, 1, 1), ff=(ratio, 1, 1))
        api["align_case"](p, d, info)
    for x in [dict(cycle=False), dict(sf=(1, 1, 1)), dict(scale=0.5), dict(af=(2, 2, 1)), dict(release=1)]:
        with pytest.raises(ValueError):
            api["align_case"](p, q, info | x)
    unrefined = dict(base, af=(1, 1, 1), sf=(1, 1, 1), ff=(1, 1, 1))
    for k in (0.5, 2.0, 4.0, 8.0):
        api["align_case"](p, replace(p, penalty=k), unrefined | dict(scale=k))
        with pytest.raises(ValueError):
            api["align_case"](p, replace(q, penalty=k), info | dict(scale=k))
        with pytest.raises(ValueError):
            api["align_case"](p, p, unrefined | dict(scale=k))
    for candidate in (p, replace(q, mu=0), replace(q, position_correction=False)):
        with pytest.raises(ValueError):
            api["align_case"](p, candidate, info)


def test_one_thickness_axis_requires_all_tissues_and_same_fiber_setting():
    def case(n, how="parent", **changes):
        f = (n, 1, 1)
        info = dict(
            parent="a",
            xplt="x",
            steps=(0, 1, 2),
            input="i",
            cycle=True,
            af=f,
            ff=f,
            sf=f,
            order=4,
            anchor="all",
            scale=1.0,
            layer_axis=how,
        )
        return SimpleNamespace(info=info | changes)

    axis = api["compatible"]
    assert axis(case(1), case(2, "grid")) == ("all_layers_grid", 1, 2)
    assert axis(case(2, "grid"), case(4, "grid")) == ("all_layers_grid", 2, 4)
    assert axis(case(2), case(4)) == ("all_layers_parent", 2, 4)
    assert axis(case(2), case(4, "grid")) is None
    assert axis(case(1), case(2, sf=(4, 1, 1))) is None
    assert axis(case(1), case(2, ff=(2, 2, 1))) is None
    assert axis(case(2), case(2, "grid")) == ("layer_axis", "parent", "grid")


def test_comparison_with_paired_registered_edge_changes_fds_width_only():
    from dataclasses import replace

    from fingersim.fem.pip.study import plan

    p, q, *_ = plan("paired_margin").values()
    cfg = dict(
        anchor="all",
        cycle=True,
        scale=1,
        order=p.section_order,
        af=(1, 1, 1),
        ff=(1, 1, 1),
        sf=(1, 2, 1),
        fds_spacing="registered",
    )
    api["align_case"](p, q, cfg)
    for k in (
        dict(sf=(1, 4, 1)),
        dict(ff=(1, 1, 2)),
        dict(fds_spacing="dyadic"),
        dict(af=(2, 1, 1)),
        dict(scale=0.5),
        dict(layer_axis="grid"),
    ):
        with pytest.raises(ValueError):
            api["align_case"](p, q, cfg | k)
    for target in (p, replace(q, mu=0.02), replace(q, solid_layers=4)):
        with pytest.raises(ValueError):
            api["align_case"](p, target, cfg)


def test_matched_rank_distinguishes_switched_face_from_lost_contact():
    a = np.array([0.9, 0.06, 0.04])
    p = np.array([1.0, 2.0, 3.0])
    q = np.array([1.0, 3.0, 2.0])
    r = api["matched_rank"](a, a * p, a, a * q)
    assert r["face_change"] is False and not r["active_change"]
    assert r["local_p95_MPa"] == 2 and r["febio_p95_MPa"] == 3
    b = np.array([0.89, 0.055, 0.055])
    u = api["matched_rank"](b, b * p, b, b * q)
    assert u["face_change"] and not u["active_change"]
    assert (u["local_face"], u["febio_face"]) == (3, 2)
    assert u["local_on_other_face_MPa"] == u["febio_on_other_face_MPa"] == 2
    assert u["local_distance_to_low_mm2"] == pytest.approx(0.005)
    assert u["febio_distance_to_high_mm2"] == pytest.approx(0.05)
    v = api["matched_rank"](b, b * p, b * 0, b * 0)
    assert v["active_change"] and v["febio_on_other_face_MPa"] is None
    assert v["local_on_other_face_MPa"] is None
    assert v["febio_face"] is None and v["febio_p95_MPa"] is None
    with pytest.raises(ValueError):
        api["matched_rank"](a, a * p, b[1:], b[1:] * q[1:])


def test_force_area_and_pressure_order_are_distinct_and_reversible():
    from fingersim.fem.pip.pressure import localized_pressure, pressure_moments

    def surface(area, p):
        a = np.array(area)
        f = a * p
        return np.column_stack([a, f, 0.01 * a, np.zeros(3), 2 * f * p])

    a = surface([0.89, 0.055, 0.055], [1.0, 2.0, 3.0])
    b = surface([0.8, 0.1, 0.1], [1.5, 4.0, 2.0])
    x = pressure_moments(a)
    assert x["effective_mm2"] == pytest.approx(x["face_effective_mm2"] / 2)
    assert x["face_effective_mm2"] < x["area_mm2"]
    a2 = a.copy()
    a2[:, 4] *= 0.49
    with pytest.raises(ValueError):
        pressure_moments(a2)
    with pytest.raises(ValueError):
        localized_pressure(a, b[:2])
    r = localized_pressure(a, b)
    rev = localized_pressure(b, a)
    assert r["switched"] is True and r["shared"] is True
    assert r["selection_part_MPa"] == pytest.approx(0.5)
    assert r["delta_MPa"] == pytest.approx(1.0)
    keys = ("load_part_MPa", "area_part_MPa", "profile_part_MPa", "selection_part_MPa")
    for k in keys:
        assert r[k] == pytest.approx(-rev[k])
    assert sum(r[k] for k in keys) == pytest.approx(r["delta_MPa"])
    # 全面で面積・荷重が同率増加したときは平均圧力を固定したことになる。
    q = localized_pressure(a, a * 2)
    assert q["load_part_MPa"] == -q["area_part_MPa"]
    assert q["profile_part_MPa"] == q["selection_part_MPa"] == 0
    r = localized_pressure(a, b * 0)
    assert not r["defined"] and r["second_mean_MPa"] is None
    b[2, :] = 0
    r = localized_pressure(a, b)
    assert r["defined"] and not r["shared"] and "selection_part_MPa" not in r


def test_order_independent_scale_summary_finds_peak_and_checks_missing_contact():
    from fingersim.fem.pip.pressure import pressure_moments

    def record(name, k, data):
        rows = []
        for i, table in enumerate(data):
            m = pressure_moments(table)
            rows.append(dict(index=i, phase="flexion", angle_deg=i, load_N=m["normal_N"], **m))
        return SimpleNamespace(info=dict(scale=k), name=name, by_pair=lambda key: rows)

    u = np.ones((3, 2, 5))
    u[0] = 0
    v = u.copy()
    v[0] = 1
    v[1, :, 1] = 2.0
    v[1, :, 4] = 4.0
    a, b = record("a", 1, u), record("b", 2, v)
    score = dict(
        valid=True,
        points=3,
        defined=True,
        angle_deg=1,
        branch="flexion",
        relative=0.5,
        limit=0.1,
        max_abs=1.0,
        unmatched=1,
        ok=False,
    )
    results = api["scale_rows"](a, b, u, v, "fdp_a3", score)
    assert [r["peak"] for r in results] == [False, True, False]
    assert results[1]["curve_ok"] is False and not results[0]["defined"]
    assert results[1]["load_part_MPa"] == pytest.approx(1.0)
    for bad in (dict(angle_deg=2), dict(max_abs=0.9), dict(unmatched=0), dict(points=2)):
        with pytest.raises(ValueError):
            api["scale_rows"](a, b, u, v, "fdp_a3", score | bad)


@pytest.mark.parametrize("organ", ["a3", "fdp"])
def test_section_shape_interaction_keeps_contact_settings_and_all_four_solves(organ):
    ref = SimpleNamespace(case=SimpleNamespace(section_order=4), angles=np.arange(3))
    key = "af" if organ == "a3" else "ff"
    records = {}
    for i in range(3, -1, -1):
        info = dict(
            parent="p",
            steps=[0, 1, 2],
            cycle=True,
            input="i",
            xplt="x",
            anchor="all",
            order=4,
            scale=1 + (i >> 1),
            curved=organ if i & 1 else "none",
            af=[1, 1, 1],
            ff=[1, 1, 1],
        )
        info[key] = [1, 4, 1]
        records[str(i)] = (SimpleNamespace(info=info, trial={"accepted": True}), ref)

    def order(data):
        return api["section_factorial"](data, organ + "-section")

    assert order(records) == ["0", "1", "2", "3"]
    r = records["3"][0]
    for delta in [
        {"release": True},
        {"curved": "none"},
        {"order": 8},
        {"curved": "both"},
        {"parent": "q"},
        {"scale": 0.5},
        {"sf": [1, 2, 1]},
        {key: [1, 2, 1]},
    ]:
        with pytest.raises(ValueError):
            order(records | {"3": (SimpleNamespace(info=r.info | delta, trial=r.trial), ref)})
    with pytest.raises(ValueError):
        order({k: v for k, v in records.items() if k != "2"})
    r.trial["accepted"] = False
    with pytest.raises(ValueError):
        order(records)
    values = np.array([1.0, 2.0, 3.0, 7.0])

    def terms():
        return api["joint_effects"](values, "fdp_a3_p95_MPa", names=("section", "penalty"))

    e = terms()
    assert (e["term1"], e["term2"], e["term3"], e["interaction"]) == (1, 2, 3, 3)
    assert (e["section"], e["penalty"]) == (2.5, 3.5)
    values[1] = np.nan
    e = terms()
    assert e["available"] == 3 and e["difference"] == 6 and "interaction" not in e


def test_both_section_interpolations_require_same_grids_and_use_fdp_low_bit():
    ref = SimpleNamespace(case=SimpleNamespace(section_order=4), angles=np.arange(3))
    records = {}
    for i in reversed(range(8)):
        info = dict(
            parent="same",
            xplt="mask",
            input="one",
            steps=[0, 1, 2],
            cycle=True,
            anchor="all",
            order=4,
            scale=1 + (i >> 2),
            curved=("none", "fdp", "a3", "both")[i % 4],
            af=[1, 2, 1],
            ff=[1, 2, 1],
        )
        records[str(i)] = (SimpleNamespace(info=info, trial={"accepted": True}), ref)
    f = api["section_factorial"]
    assert f(records, "both-sections-penalty") == list("01234567")
    for ids in ("0123", "4567"):
        assert f({k: records[k] for k in ids[::-1]}, "both-sections") == list(ids)
    for delta in [dict(af=[1, 3, 1]), dict(ff=[1, 1, 1]), dict(scale=1.0), dict(curved="fdp"), dict(order=2)]:
        changed = SimpleNamespace(info=records["7"][0].info | delta, trial={"accepted": True})
        with pytest.raises(ValueError):
            f(records | {"7": (changed, ref)}, "both-sections-penalty")
    with pytest.raises(ValueError):
        f({k: records[k] for k in "0127"}, "both-sections")
    with pytest.raises(ValueError):
        f({k: records[k] for k in "0123"}, "fdp-section")


def test_change_of_kinematics_independent_of_shape_and_penalty():
    ref = SimpleNamespace(case=SimpleNamespace(section_order=4), angles=np.arange(4))
    masks = ("none", "fdp", "a3", "both")
    records = {}
    for j in reversed(range(4)):
        for i in reversed(range(4)):
            h = dict(
                steps=list(range(4)),
                parent="base",
                xplt="solid",
                input="h",
                cycle=True,
                anchor="all",
                order=4,
                scale=1,
                curved=masks[i],
                tie_sections=masks[j],
                af=(1, 2, 1),
                ff=(1, 2, 1),
            )
            records[str(i + 4 * j)] = (SimpleNamespace(info=h, trial={"accepted": True}), ref)
    f = api["section_factorial"]
    assert f(records, "both-sections-ties") == [str(i) for i in range(16)]
    for axis, orders in [
        ("both-sections-tied", [0, 1, 2, 3, 12, 13, 14, 15]),
        ("both-sections", [12, 13, 14, 15]),
        ("both-ties", [3, 7, 11, 15]),
    ]:
        keep = {str(i): records[str(i)] for i in reversed(orders)}
        assert f(keep, axis) == list(map(str, orders))
        keep[str(orders[0])] = records["8"]
        with pytest.raises(ValueError):
            f(keep, axis)
    target = records["2"][0]
    assert api["compatible"](target, records["6"][0]) == ("tie_sections", "none", "fdp")
    assert api["compatible"](target, records["14"][0]) is None
    assert api["compatible"](target, records["7"][0]) is None
    target.info["scale"] = 2
    with pytest.raises(ValueError):
        f(records, "both-sections-ties")
