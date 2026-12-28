"""面内細分で同じ材料区画に面圧を戻す検査と、幾何・係数を交換した差の検算。"""

from __future__ import annotations

import runpy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip.model import baselines, make_pip

scale = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-scale.py"))


def dummy(c):
    d = make_pip(c)
    return SimpleNamespace(
        d=d, par={key: (i, a.reshape(-1, 4) - 1) for i, (key, ((a, _), _)) in enumerate(d.contacts.items())}
    )


@pytest.mark.parametrize("volar", [False, True])
def test_fine_to_coarse_primary_faces_and_corners(volar):
    c = replace(baselines()[int(volar)], solid_layers=2, section_order=4, tensor_penalty=True)
    a, b = dummy(c), dummy(replace(c, level=1))
    ids = scale["corner_ids"](a.d, b.d)
    for key in a.par:
        q = scale["parent_ids"](a, b, key)
        assert np.array_equal(np.bincount(q[q >= 0]), np.full(len(a.par[key][1]), 4))
        # 中節骨の主面から除く付着側の一列は、幅が変わるため共通範囲を分ける。
        assert (q < 0).sum() == (24 if key == "fds_p2" else 0)
        primary = a.par[key][1]
        assert (ids[primary] >= 0).all()
        k = len(primary) // 3
        x = np.sort(ids[primary[k]])
        y = b.par[key][1][q == k].ravel()
        boundary, repetitions = np.unique(y, return_counts=True)
        np.testing.assert_array_equal(x, boundary[repetitions == 1])


@pytest.mark.parametrize("factor", [2, 4])
def test_pulley_only_subdivision(factor):
    c = baselines()[1]
    a, b = dummy(c), dummy(replace(c, a3_refinement=factor))
    for key in a.par:
        p = scale["parent_ids"](a, b, key)
        assert (p >= 0).all()
        assert (np.bincount(p) == (factor**2 if key == "fdp_a3" else 1)).all()


def test_grouping_does_not_change_load_or_divide_by_inactive_area():
    p = np.array([0, 0, 1, 1, -1])
    z = np.array([[0.0, 0], [2, 0.1], [3, 0.1], [0.1, 0.125], [1, 2]])
    g = scale["regroup"](z, p)
    np.testing.assert_allclose(g, [[2, 0.1], [3.1, 0.225]])
    assert scale["pressure"](g) == pytest.approx(0.225 / 3.1)
    assert scale["pressure"](z) == 2
    assert scale["pressure"](z[:-1]) == 0.05
    with pytest.raises(ValueError):
        scale["regroup"](z, p[:-1])
    with pytest.raises(ValueError):
        scale["sheet_ratios"]((3, 6, 9), (3, 8, 17))


def test_face_scale_terms_and_symmetric_common_geometry_exchange():
    p = dict(
        first=0.25,
        second=0.65,
        coarse_8=0.24,
        swap_ref=0.34,
        swap_u=0.27,
        corners=0.40,
        parent_k=0.53,
        grouped=0.54,
        restricted=0.69,
        fine_8=0.68,
    )
    t = scale["contributions"](p)
    swapped = scale["contributions"]({**p, "swap_u": p["swap_ref"], "swap_ref": p["swap_u"]})
    assert t["common_reference"] == pytest.approx(0.115)
    assert t["common_reference"] == pytest.approx(swapped["common_displacement"])
    assert t["averaging"] == pytest.approx(0.15)
    assert t["domain"] == pytest.approx(-0.01)
    assert sum(t.values()) == pytest.approx(0.40)
    assert np.isnan(scale["contributions"]({**p, "swap_ref": np.nan})["common_reference"])


def test_fixed_primary_and_secondary_material_nodes_survive_refinement():
    from fingersim.fem.pip.comparison import numerical_axis
    from fingersim.fem.pip.model import subdivide
    from fingersim.fem.pip.study import plan

    cases = plan("grids")
    assert len({c.key for c in cases.values()}) == 12
    for label in ("volar_section4", "volar_q89_tensor"):
        ref = cases[label + "_fine"]
        a, b = cases[label + "_sampled"], cases[label + "_sampled_medium"]
        assert numerical_axis(a, b) == numerical_axis(b, ref) == "level"
        assert numerical_axis(cases[label + "_medium"], a) is None
        assert numerical_axis(cases[label + "_medium"], b) == "volar_grid"
        assert replace(b, level=2) == ref and replace(b, level=2).key == ref.key
        assert "volar_grid" not in ref.input_parameters()
        with pytest.raises(ValueError):
            replace(b, solid_layers=0, section_order=0)
        with pytest.raises(ValueError):
            replace(b, fds_edges="rounded")
    a, b, f = (make_pip(c) for c in (a, b, ref))
    for name, tissue in f.sheets.items():
        np.testing.assert_array_equal(a.sheets[name].reference, tissue.reference[:, ::4, ::4])
        np.testing.assert_array_equal(b.sheets[name].reference, tissue.reference[:, ::2, ::2])
    assert a.sheets["fdp"].reference.shape == make_pip(cases["volar_q89_tensor"]).sheets["fdp"].reference.shape
    s = cases["volar_section4_subdivided_medium"]
    assert numerical_axis(replace(s, level=0), s) == "level"
    r, m = make_pip(replace(s, level=0)), make_pip(s)
    for name, tissue in r.sheets.items():
        expected = np.stack([subdivide(part, 2, both=True) for part in tissue.reference])
        current = m.sheets[name].reference
        if name.startswith("fds_"):
            np.testing.assert_array_equal(current[:, :, :-1], expected[:, :, :-1])
            np.testing.assert_array_equal(current[:, ::2, -1], expected[:, ::2, -1])
            np.testing.assert_allclose(np.diff(current[:, :, -1], axis=0), np.diff(expected[:, :, -1], axis=0))
        else:
            np.testing.assert_array_equal(current, expected)
    from fingersim.fem.pip.surfaces import validate_assembly

    validate_assembly(m)
    assert replace(s, level=0) == cases["volar_section4_two"]


@pytest.mark.parametrize(
    "volar,layers,swap", [(True, 0, False), (True, 2, True), (False, 0, False), (False, 2, False), (False, 2, True)]
)
def test_face_overlay_retains_material_side_active_ranks_and_unrounded_values(volar, layers, swap):
    import base64
    import gzip

    from fingersim.fem.pip.metrics import percentile95
    from fingersim.fem.pip.viewer import local_pressures

    c = replace(baselines()[int(volar)], angle=15, solid_layers=layers, reverse=swap)
    d = make_pip(c)
    fields, series = {}, {}
    trial = SimpleNamespace(deck=d, fields=fields)
    record = SimpleNamespace(series=series)
    for i, (name, ((q, _), _)) in enumerate(d.contacts.items()):
        n = q.size // q.shape[-1]
        force = np.zeros((len(c.times), n, 1), dtype="<f4")
        area = force.copy()
        area[-1, [0, -1], 0] = [0.2, 0.11]
        force[-1, [0, -1], 0] = [0.40, 0.035]
        fields["fs normal load", 2 * i + 1] = force
        fields["fs contact area", 2 * i + 1] = area
        series[name + "_p95_MPa"] = percentile95(
            force[c.preload :, :, 0].astype(float), area[c.preload :, :, 0].astype(float)
        )
    result = local_pressures(trial, record)
    if swap and not volar:
        assert not result
        return
    assert result.keys() == d.contacts.keys()
    if volar:
        assert result["fds_p2"]["parts"] == [("fds_radial", False, 1), ("fds_ulnar", False, 1)]
        assert result["fdp_a3"]["parts"] == ([("fdp", True, 0)] if swap else [("a3", False, 0)])
    else:
        assert result["p1_dorsal"]["parts"][0] == ("central", True, 0)
    for item in result.values():
        assert item["offsets"][-2:] == [0, 2] and item["ranks"][-2:] == [None, 0]
        raw = gzip.decompress(base64.b64decode(item["data"]))
        x = np.frombuffer(raw, dtype="<f4").reshape(-1, 3)
        np.testing.assert_array_equal(x, np.array([[0, 0.40, 0.2], [item["count"] - 1, 0.035, 0.11]], dtype="<f4"))
    series[name + "_p95_MPa"][-1] += 0.01
    with pytest.raises(ValueError, match="P95"):
        local_pressures(trial, record)


thickness = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-thickness.py"))


def test_thickness_position_and_direction_split():
    a = np.array([[1.0, 2, 3], [0.0, 2, 0]])
    b = np.array([[1.0, 3, 3], [-3.0, 1, 0]])
    c = np.array([[1.0, 2, 2], [0.0, 0, 0]])
    d = np.array([[1.0, 3, 1], [0.0, 1, 0]])
    u, h, t = thickness["motion"](a, b, c, d)
    np.testing.assert_allclose(u, d - c)
    np.testing.assert_allclose(h, [[0, 0, 1], [-0.5, 0.5, 0]])
    np.testing.assert_allclose(t, [[0, 0, 0], [-2.5, -2.5, 0]])
    np.testing.assert_allclose(u + h + t, b - a)
    np.testing.assert_allclose(thickness["motion"](b, a, d, c), -np.array([u, h, t]))
    with pytest.raises(ValueError, match="中央面"):
        thickness["motion"](a, b, a, d)


@pytest.mark.parametrize("n", [3, 5])
def test_mixed_motion_all_orders_and_no_contact(n):
    from itertools import permutations

    v = np.cos(np.arange(2**n) * 0.27)
    names = "abcde"[:n]
    result = thickness["attribution"](v, names)
    changes = {name: [] for name in names}
    for order in permutations(range(n)):
        mask = 0
        for i in order:
            changes[names[i]].append(v[mask + 2**i] - v[mask])
            mask += 2**i
    for name, diffs in changes.items():
        np.testing.assert_allclose(result[name], [np.mean(diffs), min(diffs), max(diffs)])
    v[1] = np.nan
    assert thickness["attribution"](v, names) == {}
    with pytest.raises(ValueError, match="全て"):
        thickness["attribution"](v[:-1], names)


@pytest.mark.parametrize("volar", [True, False])
def test_contact_midpoint_motion_is_consistent_with_material_nodes(volar):
    c = replace(baselines()[int(volar)], solid_layers=2, section_order=4, tensor_penalty=True)
    cases = []
    for count in (2, 4):
        d = make_pip(replace(c, solid_layers=count))
        xyz = np.concatenate([part[0] for part in d.pieces.values()])
        u = np.zeros_like(xyz)
        faces = {}
        for s in d.sheets.values():
            u[s.nodes[count // 2] - 1, 0] = count / 400
        for i, (key, ((q, _), (r, _))) in enumerate(d.contacts.items()):
            faces[key] = (i, q.reshape(-1, 4) - 1, r.reshape(-1, r.shape[-1]) - 1)
        cases.append(SimpleNamespace(d=d, x=xyz, f={("displacement", 0): u[None]}, par=faces))
    a, b = cases
    ma, mb = (thickness["midsurface"](p.d) for p in cases)
    for key in a.par:
        base, parts = thickness["for_pair"](a, b, ma, mb, key, 0, 0)
        is_rigid = base[1].shape[1] == 3
        assert len(parts) == (3 if is_rigid else 5)
        for side in (0, 1):
            diff = sum(v.get(side, 0) for v in parts.values())
            np.testing.assert_allclose(diff, 0, atol=1e-13)
            np.testing.assert_allclose(parts["mid"][side][..., 0], 0 if side and is_rigid else 0.005)


def test_grading_experiment_does_not_replace_existing_convergence_trials():
    from fingersim.fem.pip.comparison import numerical_axis
    from fingersim.fem.pip.study import plan

    batch = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "prepare-pip-refinement.py"))
    extended = batch["union"](batch["GROUPS"] + batch["ADDITIONAL"])
    all_cases = batch["union"](batch["GRADED"])
    assert len(all_cases) == len(extended) + 9
    assert all(c == all_cases[key] for key, c in extended.items())
    assert all("layer_spacing" not in c.input_parameters() for c in extended.values())
    assert all(type(c)(**c.input_parameters()) == c for c in all_cases.values())
    cases = plan("grading")
    assert len(cases) == 18
    for c in cases.values():
        if c.layer_spacing != "graded":
            continue
        regular = replace(c, layer_spacing="uniform")
        assert regular.key in extended
        assert numerical_axis(c, regular) == "layer_spacing"
        assert numerical_axis(c, replace(c, solid_layers={4: 8, 8: 16, 16: 8}[c.layers])) == "solid_layers"
        with pytest.raises(ValueError, match="4 層以上"):
            replace(c, solid_layers=2)


@pytest.mark.parametrize(("suite", "count"), [("grids", 4), ("grading", 6)])
def test_refinement_sweeps_use_actual_cases_even_when_an_endpoint_is_shared(suite, count):
    from fingersim.fem.pip.comparison import Observation, evaluate
    from fingersim.fem.pip.study import plan

    cases = {c.key: c for c in plan(suite).values()}
    observations = [Observation(c, {"status": "failed"}, np.empty(0), {}) for c in cases.values()]
    result = evaluate(observations[::-1])
    assert not result["ok"]
    assert len(result["sweeps"]) == count
    assert all(not s["ok"] for s in result["sweeps"])
    for s in result["sweeps"]:
        a, b, c = (cases[k] for k in s["ids"])
        if suite == "grids":
            assert [a.level, b.level, c.level] == [0, 1, 2]
            assert a.volar_grid == b.volar_grid
            assert c.volar_grid == "native"
        else:
            assert [a.layers, b.layers, c.layers] == [4, 8, 16]
            assert a.layer_spacing == b.layer_spacing == c.layer_spacing
    if suite == "grids":
        assert sum(cases[s["ids"][0]].volar_grid == "fine" for s in result["sweeps"]) == 2


@pytest.mark.parametrize("side", ["volar", "dorsal_footprint", "dorsal_bond"])
def test_grading_preserves_contacts_material_centers_and_penalty_scaling(side):
    from fingersim.fem.pip.study import plan
    from fingersim.fem.pip.surfaces import validate_assembly

    c = plan("grading")[side + "_section4_graded_four"]
    coarse, fine = make_pip(c), make_pip(replace(c, solid_layers=8))
    uniform = make_pip(replace(c, layer_spacing="uniform"))
    validate_assembly(fine)
    np.testing.assert_array_equal(c.thickness_coordinates, [0, 0.1875, 0.5, 0.8125, 1])
    for k, sheet in coarse.sheets.items():
        xyz = sheet.reference
        np.testing.assert_array_equal(xyz[::2], uniform.sheets[k].reference[::2])
        np.testing.assert_allclose(xyz, fine.sheets[k].reference[::2], atol=1e-13, rtol=0)
        fraction = c.thickness_coordinates[:, None, None, None]
        np.testing.assert_allclose(xyz, xyz[0] + fraction * (xyz[-1] - xyz[0]), rtol=0, atol=1e-12)
    if c.support_layers:
        np.testing.assert_array_equal(coarse.attachment.reference, uniform.attachment.reference)
    for mesh in [coarse, fine, uniform]:
        for contact in mesh.contact:
            assert contact.findtext("auto_penalty") == "1"
            expected = (13.5 if c.volar else 21) * mesh.case.thickness_coordinates[1]
            assert float(contact.findtext("penalty")) == pytest.approx(expected)
    if not c.volar:
        return
    for (ids, _, w), (ids0, _, w0) in zip(coarse.grips, uniform.grips, strict=True):
        np.testing.assert_array_equal(ids, ids0)
        np.testing.assert_allclose(w.sum(axis=0), w0.sum(axis=0), atol=1e-14, rtol=0)
        np.testing.assert_allclose(w.sum(axis=1) / w.sum(), [0.09375, 0.25, 0.3125, 0.25, 0.09375])
        assert c.thickness_coordinates @ w.sum(1) == pytest.approx(0.5 * w0.sum())


def test_motion_table_requires_matching_endpoints_and_identifies_missing_contact():
    from fingersim.fem.pip.pressure import motion_values

    row = dict(
        first="a",
        second="b",
        phase="extension",
        angle_deg=49,
        contact="p1_dorsal",
        method="solver",
        first_xplt="A",
        second_xplt="B",
        at_peak="True",
        equilibrated_shape_MPa=0.1,
        combinations=8,
        missing=0,
    )
    for k, value in (("mid", -0.05), ("primary_length", 0.2), ("primary_tilt", -0.05)):
        for tail in ("", "_min", "_max"):
            row[k + tail + "_MPa"] = str(value)
    assert motion_values(row, row)["mid"] == -0.05
    with pytest.raises(ValueError, match="出典"):
        motion_values(row, dict(row, second_xplt="C"))
    with pytest.raises(ValueError, match="範囲"):
        motion_values(dict(row, primary_tilt_min_MPa="0.05"), row)
    with pytest.raises(ValueError, match="不一致"):
        motion_values(dict(row, equilibrated_shape_MPa="0.12"), row)
    with pytest.raises(ValueError, match="欠測"):
        motion_values(dict(row, missing=1), row)
    assert motion_values(dict(row, missing=1, mid_MPa=""), row) == {}


@pytest.mark.parametrize("volar", [False, True])
def test_viewer_faces_match_material_domains_in_both_directions(volar):
    """実際の節点列の面番号で Python の再集計と 3D の集計を照合する。"""
    import json
    import shutil
    import subprocess
    from itertools import accumulate

    from fingersim.fem.pip.pressure import primary_grids

    if not (node := shutil.which("node")):
        pytest.skip("表示側の数値照合には Node.js が必要")
    c = replace(baselines()[int(volar)], solid_layers=2, section_order=4, tensor_penalty=True)
    coarse, fine = dummy(c), dummy(replace(c, level=1))
    script = (Path(__file__).resolve().parents[1] / "src/fingersim/fem/pip/viewer/pressure.js").read_text()
    script += """
    const data=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
    for (const {a,b,parents} of data) {
        for (const [index,parent] of parents.entries()) {
            const pair = pressureRegion(b,a,index,"level");
            if (parent === -1) {
                if (pair) throw Error("unsupported source area");
                continue;
            }
            const {p}=pair.specs[1];
            if (parent!==p.start+pair.x+pair.y*p.width) throw Error("wrong material column");
            const reverse=pressureRegion(a,b,parent,"level");
            if (reverse.x!==pair.x || reverse.y!==pair.y) throw Error("not symmetric");
            if (index%23===0) {
                const cells=regionFaces(reverse,1,b,0);
                if (cells.count!==4 || cells.area!==4 || cells.force!==8) throw Error("incorrect load or area");
            }
        }
        if (pressureRegion(a,b,0,"solid_layers")) throw Error("unrelated surface pair");
    }
    """

    def mesh(m, key):
        sizes = []
        parts = []
        for name, bottom, omit in primary_grids(m.d, key):
            _, rows, cols = m.d.sheets[name].nodes.shape
            width = cols - 1 - omit
            sizes.append((rows - 1) * width)
            parts.append(
                dict(name=name, rows=rows - 1, cols=cols, width=width, omit=omit, offset=0 if bottom else rows * cols)
            )
        for p, start, stop in zip(parts, [0, *list(accumulate(sizes))[:-1]], accumulate(sizes), strict=True):
            p.update(start=start, end=stop)
        count = sum(sizes)
        return dict(
            parts=parts,
            layout=json.dumps(parts),
            values=[value for i in range(count) for value in (i, 2, 1)],
            offsets=[0, count],
            ranks=[0],
        )

    data = [
        dict(a=mesh(coarse, key), b=mesh(fine, key), parents=scale["parent_ids"](coarse, fine, key).tolist())
        for key in coarse.par
    ]
    subprocess.run([node, "-e", script], input=json.dumps(data), text=True, check=True)


curvature = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-curvature.py"))


def test_between_interpolation_does_not_smooth_existing_nodes():
    coarse = np.arange(24, dtype=float).reshape(2, 4, 3)
    fine = curvature["interpolate"](coarse, 4, 1)
    assert fine.shape == (2, 13, 3)
    np.testing.assert_array_equal(fine[:, ::4], coarse)
    np.testing.assert_allclose(fine[:, 5], 0.75 * coarse[:, 1] + 0.25 * coarse[:, 2])
    for n in (-1, 0, 0.5, True):
        with pytest.raises(ValueError):
            curvature["interpolate"](coarse, n, 1)


@pytest.mark.parametrize(
    "volar,params",
    [(True, dict(level=1)), (False, dict(level=1)), (True, dict(fdp_width_factor=4)), (True, dict(a3_refinement=2))],
)
def test_between_interpolates_only_extra_nodes_and_reconstructs_contact_surfaces(volar, params):
    c = replace(baselines()[int(volar)], solid_layers=2, section_order=4, tensor_penalty=True)
    a, b = dummy(c), dummy(replace(c, **params))
    ids = scale["corner_ids"](a.d, b.d)
    X = b.x = np.concatenate([part[0] for part in b.d.pieces.values()])
    u = np.random.default_rng(585).normal(0, 0.1, size=X.shape).astype(np.float32)
    b.f = {("displacement", 0): u[None]}
    Y = curvature["prolong"](a.d, b.d, X)
    np.testing.assert_array_equal(Y[ids[ids >= 0]], X[ids[ids >= 0]])
    for name, old in a.d.sheets.items():
        g = b.d.sheets[name].nodes - 1
        sy, sx = scale["sheet_ratios"](old.nodes.shape, g.shape)
        ref = X[g[:, ::sy, ::sx]]
        if sy == 2 and sx == 2:
            np.testing.assert_allclose(
                Y[g[:, 1::2, 1::2]],
                0.25 * (ref[:, 1:, 1:] + ref[:, 1:, :-1] + ref[:, :-1, 1:] + ref[:, :-1, :-1]),
                rtol=0,
                atol=2e-14,
            )
    for key, (_, (other, _)) in b.d.contacts.items():
        b.par[key] = (*b.par[key], other.reshape(-1, other.shape[-1]) - 1)
        start, parts = curvature["geometry"](a.d, b, key, 0, Y)
        samples = list(curvature["thickness"]["swapped"](start, parts, b, key, 0))
        assert len(samples) == 16
        for k in (0, 1):
            assert np.isfinite(samples[0][k]).all()
            np.testing.assert_array_equal(samples[-1][k], (X + u)[b.par[key][k + 1]])
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        curvature["prolong"](a.d, b.d, bad)


def test_between_load_and_area_use_only_common_faces_and_parent_coefficient():
    measurements = np.array([[1.0, 2.0], [3, 3], [7, 8], [1, 10]])
    result = curvature["response"](measurements, np.array([1, 0, -1, 0]), np.array([3.0, 2.0]))
    assert result == dict(p95_MPa=39 / 4, area_mm2=5.0, normal_N=43.0)
    measurements[1, 0] = 0
    with pytest.raises(ValueError):
        curvature["response"](measurements, np.array([1, 0, -1, 0]), np.array([3.0, 2.0]))


def test_between_three_groupings_preserve_total_and_missing_samples():
    data = np.random.default_rng(55).normal(size=16)
    for damaged in (False, True):
        if damaged:
            data[1] = np.nan
        parts = curvature["effects"](data)
        for names in (
            ("primary_X", "primary_u", "secondary_X", "secondary_u"),
            ("primary", "secondary"),
            ("motion", "reference"),
        ):
            if damaged and len(names) == 4:
                assert all(parts[k] is None for k in names)
            else:
                assert sum(parts[k] for k in names) == pytest.approx(data[-1] - data[0])
                assert all(parts[k + "_min"] - 1e-15 <= parts[k] <= parts[k + "_max"] + 1e-15 for k in names)


@pytest.mark.parametrize("axis", ["length", "width", "both"])
def test_directional_parts_are_on_the_physical_axes_and_sum_to_the_fine_surface(axis):
    c = replace(baselines()[1], solid_layers=2, section_order=4, tensor_penalty=True)
    finer = {
        "width": dict(fdp_width_factor=2, fdp_section="facets"),
        "length": dict(fdp_length_factor=2),
        "both": dict(level=1),
    }
    a, b = dummy(c), dummy(replace(c, **finer[axis]))
    b.x = np.concatenate([part[0] for part in b.d.pieces.values()])
    u = np.random.default_rng(71).normal(0, 0.1, size=b.x.shape).astype(np.float32)
    b.f = {("displacement", 0): u[None]}
    Y = curvature["prolong"](a.d, b.d, b.x)
    key = "fdp_a3"
    other = b.d.contacts[key][1][0]
    b.par[key] = (*b.par[key], other.reshape(-1, 4) - 1)
    start, _ = curvature["geometry"](a.d, b, key, 0, Y)
    parts = curvature["directional_parts"](a, b, key, 0, start)
    samples = list(curvature["thickness"]["swapped"](start, parts, b, key, 0))
    assert len(samples) == 64
    for side, label in enumerate(("primary", "secondary")):
        np.testing.assert_array_equal(samples[-1][side], (b.x + u)[b.par[key][side + 1]])
        for direction in ("width", "length", "interior"):
            d = parts[label + "_" + direction][side]
            if axis == "both" or (side == 1 and axis == direction):
                assert np.max(abs(d)) > 0.05
            else:
                np.testing.assert_allclose(d, 0, rtol=0, atol=1e-13)
    with pytest.raises(ValueError):
        curvature["prolong"](a.d, b.d, b.x, retain="diagonal")


def test_directional_effects_preserve_three_sums_and_missing_samples():
    names = [s + "_" + d for s in ("primary", "secondary") for d in ("width", "length", "interior")]
    # 幅と長手に異なる係数、両面間に相互作用を与える。
    bits = (np.arange(64)[:, None] >> np.arange(6)) & 1
    data = (bits @ np.arange(1.0, 7.0)) + 10 * bits[:, 0] * bits[:, 4]
    parts = curvature["direction_effects"](data, names)
    np.testing.assert_allclose([parts[k] for k in names], [6, 2, 3, 4, 10, 6])
    np.testing.assert_allclose([parts[k] for k in ("width", "length", "interior")], [10, 12, 9])
    np.testing.assert_allclose([parts[k] for k in ("primary", "secondary")], [11, 20])
    data[3] = np.nan
    damaged = curvature["direction_effects"](data, names)
    assert all(damaged[k] is None for k in names)
    assert damaged["width"] == parts["width"] and damaged["secondary"] == parts["secondary"]
    with pytest.raises(ValueError):
        curvature["direction_effects"](data[:-1], names)


exchange = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-scale-exchange.py"))


def test_volume_fields_use_reference_and_motion_from_separate_grids():
    c = replace(baselines()[1], solid_layers=2, section_order=4, tensor_penalty=True)
    coarse = make_pip(c)
    fine = make_pip(replace(c, level=1))
    transfer = exchange["Transfer"](coarse, fine)
    x, y = (np.concatenate([v[0] for v in d.pieces.values()]) for d in (coarse, fine))
    ref = transfer.split(x, y)
    rng = np.random.default_rng(84)
    u = 0.01 * rng.normal(size=x.shape)
    v = 0.01 * rng.normal(size=y.shape)
    motion = transfer.split(u, v)
    old = np.flatnonzero(transfer.original >= 0)
    new = transfer.original[old]
    for data in (ref, motion):
        assert not data[2][new].any()
    for test in fine.contacts.values():
        for raw, _ in test:
            ids = raw - 1
            parts = exchange["geometry"](ref, motion, ids)
            np.testing.assert_allclose(exchange["mix"](parts, (1, 1, 1, 1)), (y + v)[ids], atol=1e-14)
            np.testing.assert_allclose(exchange["mix"](parts, (1, 0, 1, 0)), y[ids] + motion[0][ids], atol=1e-14)
            np.testing.assert_allclose(exchange["mix"](parts, (0, 1, 0, 1)), ref[0][ids] + v[ids], atol=1e-14)
    with pytest.raises(ValueError):
        transfer.split(x, y[1:])


def test_all_six_pressure_terms_keep_missing_combinations_and_check_endpoints():
    a, b, c, d, h, k = np.indices((2,) * 6)
    q = 0.2 + a * 0.1 + b * 0.05 - c * 0.04 + d * 0.03 + h * 0.06 + k * 0.02 + 0.6 * a * c * d + 0.5 * b * k
    v = dict(
        first_MPa=0.18,
        second_MPa=q.flat[-1] + 0.04,
        coarse_8_MPa=0.19,
        fine_8_MPa=q.flat[-1] + 0.03,
        parent_k_MPa=q[1, 1, 1, 1, 0, 0],
        grouped_MPa=q[1, 1, 1, 1, 1, 0],
        restricted_MPa=q.flat[-1],
    )
    z = exchange["summarize"](q, v)
    assert z["defined"] and z["contacts"] == 64
    assert z["corner_X_MPa"] == pytest.approx(0.3)
    assert z["extra_X_MPa"] == pytest.approx(0.16)
    assert z["extra_u_MPa"] == pytest.approx(0.23)
    assert z["grouping_MPa"] == pytest.approx(0.27)
    assert z["solver_to_8_MPa"] == pytest.approx(0.02)
    assert z["retessellation_MPa"] == pytest.approx(0.01)
    q.flat[4] = np.nan
    partial = exchange["summarize"](q, v)
    assert not partial["defined"] and partial["contacts"] == 63 and "extra_X_MPa" not in partial
    with pytest.raises(ValueError):
        exchange["summarize"](q, v | dict(grouped_MPa=0.01))


def test_exchange_view_tracks_mixed_overlaps_and_certifies_endpoints_and_sums():
    view = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "render-pip-exchange.py"))
    q = np.linspace(0.1, 0.7, 64).reshape((2,) * 6)
    v = dict(
        first_MPa=0.15,
        second_MPa=0.65,
        coarse_8_MPa=0.13,
        fine_8_MPa=0.73,
        parent_k_MPa=q.flat[60],
        grouped_MPa=q.flat[62],
        restricted_MPa=q.flat[63],
    )

    def data():
        d = dict(**v, **exchange["summarize"](q, v), gap_limit_mm=0.05, max_sample_gap_mm=0.051, over_limit=1)
        d.update({f"p{i:06b}_MPa": x for i, x in enumerate(q.flat)})
        d.update({f"gap{i:04b}_mm": 0.051 if i == 8 else 0.05 for i in range(16)})
        d.update({f"{s}_{k}_mm": 0.1 for s in ("primary", "secondary") for k in view["axes"][:4]})
        return {k: (str(x) if np.isfinite(x) else "") for k, x in d.items()}

    src = data()
    r = view["record"](src, v)
    assert r["count"] == 720 and r["safe"] == 540  # the first geometry change cannot be corner_X
    assert r["all"] and r["kept"]
    assert sum(t[0] for t in r["kept"]) + sum(r["correction"]) == pytest.approx(0.5)
    for k in (
        "grouped_MPa",
        "domain_MPa",
        "solver_difference_MPa",
        "extra_X_min_MPa",
        "p111111_MPa",
        "gap1000_mm",
        "over_limit",
        "contacts",
        "defined",
        "primary_corner_u_mm",
    ):
        with pytest.raises(ValueError):
            view["record"](src | {k: "-2"}, v)
    q.flat[4] = np.nan
    r = view["record"](data(), v)
    assert not r["all"] and not r["kept"] and r["safe"] < r["count"] < 720
    assert view["clean"](r)["v"][4] is None
    with pytest.raises(ValueError):
        view["record"](src, v | {"first_MPa": 0.17})
