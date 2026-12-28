"""中央索の付着部と接触積分の独立対照。基準の識別子・許容値も固定する。"""

from __future__ import annotations

import hashlib
import json
import runpy
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem import jobs
from fingersim.fem.pip.comparison import criteria, numerical_axis
from fingersim.fem.pip.insertion import CORNERS, assumed_strain, minimum_states
from fingersim.fem.pip.model import CONTACT_POINTS, PipCase, baselines, make_pip
from fingersim.fem.pip.normal import bound_gap
from fingersim.fem.pip.pressure import verify_rules
from fingersim.fem.pip.registration import registration
from fingersim.fem.pip.surfaces import validate_assembly

TOOLS = Path(__file__).resolve().parents[1] / "tools"
QUAD = runpy.run_path(str(TOOLS / "check-pip-quadrature.py"))


def test_refinement_archive_reuses_identical_inputs_and_checks_raw_before_separating(tmp_path, monkeypatch):
    batch = runpy.run_path(str(TOOLS / "prepare-pip-refinement.py"))
    combined = batch["union"]()
    assert len(combined) == 235
    extra = batch["union"](batch["GROUPS"] + batch["ADDITIONAL"])
    assert len(extra) == 246 and all(extra[k] == c for k, c in combined.items())
    graded = batch["union"](batch["GRADED"])
    complete = batch["union"](batch["WITH_EDGES"])
    assert len(graded) == 255 and len(complete) == 259
    assert all(graded[key] == complete[key] for key in graded)
    assert {(complete[key].fds_edges, complete[key].penalty) for key in complete.keys() - graded.keys()} == {
        (edge, k) for edge in ("refined", "rounded") for k in (0.5, 2.0)
    }
    assert all(PipCase(**c.input_parameters()) == c for c in complete.values())
    assert all(PipCase(**c.input_parameters()) == c for c in extra.values())
    assert all(key == c.key for key, c in combined.items())
    assert all(PipCase(**c.input_parameters()) == c for c in combined.values())
    monkeypatch.setitem(batch["union"].__globals__, "GROUPS", ("small",))
    source, target = tmp_path / "source", tmp_path / "view"
    batch["prepare"](source)
    for job, _, _ in jobs.batches(source):
        (job / "raw").mkdir()
        raw = b"solver stopped"
        (job / "raw/solve.log").write_bytes(raw)
        jobs.save(job / "worker.json", dict(returncode=1, files={"solve.log": hashlib.sha256(raw).hexdigest()}))
        (job / "results").mkdir()
    batch["separate"](source, target, "small")
    assert [c.key for _, c, _ in jobs.batches(target)] == list(batch["union"]())
    for job, _, _ in jobs.batches(target):
        assert (job / "raw/solve.log").read_bytes() == raw
        assert not (job / "results").exists()
        assert json.loads((job / "worker.json").read_text())["returncode"] == 1
    with pytest.raises(FileExistsError):
        batch["separate"](source, target, "small")
    (source / job.name / "raw/solve.log").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="ハッシュ"):
        batch["separate"](source, tmp_path / "bad", "small")
    assert not (tmp_path / "bad").exists()


def test_grouped_inspection_reads_once_restores_order_and_rejects_partial_coverage(tmp_path, monkeypatch):
    from types import SimpleNamespace

    batch = runpy.run_path(str(TOOLS / "prepare-pip-refinement.py"))
    env = batch["collect"].__globals__
    monkeypatch.setitem(env, "GROUPS", ("small",))
    source = tmp_path / "union"
    batch["prepare"](source)
    seen = []
    reported = {}

    def inspect(job, c, meta, **kw):
        seen.append(c.key)
        assert job.name == c.key and "fields" in kw
        return SimpleNamespace(obs=SimpleNamespace(row={"status": "rejected"}, series={"x": 1}), bounds=[1])

    def report(name, results, path):
        assert name == "small" and path.is_dir()
        reported.update(results)
        return False

    monkeypatch.setitem(env, "inspect_source", inspect)
    monkeypatch.setitem(env, "report", report)
    keys = list(batch["union"]())
    assert not batch["collect"](source, tmp_path / "done", order=reversed)
    assert seen == keys[::-1] and set(reported) == set(keys)
    with pytest.raises(ValueError, match="不足"):
        batch["collect"](source, tmp_path / "incomplete", order=lambda _: keys[:-1])
    with pytest.raises(ValueError, match="重複"):
        batch["collect"](source, tmp_path / "duplicate", order=lambda _: [keys[0], keys[0]])


def test_historical_pip_case_and_input_are_stable():
    d, v = baselines()
    assert d.key == "P01-intact-L0-shell-650f440b49"
    assert v.key == "P01-flexors-L0-hex2-3061f209e5"
    for c, digest in (
        (d, "e73b294dbce27aafcc652a18bad0c9f8076850b1d684e3765f2cfd9ae5d94a9a"),
        (v, "1b69ad1e90ab8dff4f0df1cecab5d6cf732b1ac75ed84c4f8908c1324a80e064"),
    ):
        assert not set(c.input_parameters()).intersection(("central_mount", "nominal_penalty", "section_order"))
        assert replace(c, contact_points=89).input_parameters()["contact_points"] == 89
        assert hashlib.sha256(make_pip(c).xml()).hexdigest() == digest
        assert replace(c, tensor_penalty=True).key != c.key
        assert replace(c, contact_points=89).key != c.key
        tests, pairs = criteria(c, True)
        for pair in pairs:
            assert tests[pair + "_p95_MPa"] == (0.05, 0.001, "pressure")
        assert tests["holding_N_mm"] == (0.03, 0.01, "transfer")


@pytest.mark.parametrize(
    "case",
    [
        dict(central_shell="ans"),
        dict(central_shell="standard", solid_layers=2),
        dict(central_shell="standard", variant="flexors"),
        dict(central_mount="free"),
        dict(central_mount="edge", variant="central-release"),
        dict(central_mount="footprint", extensor_profile="qian"),
        dict(contact_points=128),
        dict(contact_points=4.0),
        dict(reverse=True, contact_points=64),
        dict(reverse=True, tensor_penalty=True),
        dict(tensor_penalty=1),
        dict(fdp_width_factor=4),
        dict(variant="flexors", fdp_width_factor=3),
        dict(variant="flexors", fdp_section="facets", solid_layers=2),
        dict(variant="flexors", fds_edges="rounded"),
        dict(variant="flexors", fdp_section="analytic"),
        dict(variant="flexors", solid_layers=2, fds_edges="unknown"),
    ],
)
def test_incompatible_experiments_rejected(case):
    with pytest.raises(ValueError):
        PipCase(**case)


def test_formulation_is_a_single_change_and_does_not_relabel_physical_mount():
    d, v = baselines()
    standard = replace(d, central_shell="standard")
    solid = replace(d, solid_layers=8)
    assert numerical_axis(d, standard) == "central_shell"
    assert numerical_axis(standard, solid) == "solid_layers"
    assert numerical_axis(standard, replace(solid, level=1)) is None
    assert numerical_axis(standard, replace(standard, central_mount="edge")) is None
    assert numerical_axis(v, replace(v, contact_points=89)) == "contact_points"
    assert numerical_axis(v, replace(v, contact_points=89, tensor_penalty=True)) is None
    assert numerical_axis(v, replace(v, fds_edges="rounded")) is None
    changed = make_pip(standard)
    original = make_pip(d)
    assert [el.get("type") for el in changed.mesh.findall("Elements")][:6] == ["quad4"] + ["q4eas"] * 5
    for name, s in changed.sheets.items():
        np.testing.assert_array_equal(s.reference, original.sheets[name].reference)
        np.testing.assert_array_equal(s.nodes, original.sheets[name].nodes)


@pytest.mark.parametrize("layers", [0, 2])
@pytest.mark.parametrize("mount", ["clamp", "tail", "edge", "footprint"])
def test_support_only_on_requested_faces(layers, mount):
    c = PipCase(solid_layers=layers, central_mount=mount)
    d = make_pip(c)
    s = d.sheets["central"]
    support = [x for x in d.supports if np.isin(x[0], s.nodes).all()]
    underside = mount in ("edge", "footprint")
    assert len(support) == (1 if layers or underside else 2)
    assert c.footprint_cells == (8 if mount in ("tail", "footprint") else 0)
    selected = slice(80, None) if mount == "footprint" else 80
    for nodes, bottom, xyz, fraction, dofs in support:
        assert fraction == 1 and dofs == "xyz"
        if underside:
            assert bottom == (not layers)
        block = slice(1) if underside else slice(None)
        np.testing.assert_array_equal(nodes, s.nodes[block, :, selected].ravel())
        x = s.reference if layers else s.reference[[0 if bottom else -1]]
        np.testing.assert_allclose(xyz, x[block, :, selected].reshape(-1, 3))
    if mount == "footprint":
        info = registration(d, validate_assembly(d))
        assert info["tissues"]["central"]["footprint"]["surface_only"]
        tail = make_pip(replace(c, central_mount="tail"))
        np.testing.assert_array_equal(tail.sheets["central"].reference, s.reference)


def test_fdp_subdivision_keeps_both_surfaces_or_reprojects_by_design():
    v = baselines()[1]
    fine = replace(v, fdp_section="facets", fdp_width_factor=2)
    assert numerical_axis(v, fine) == numerical_axis(fine, v) == "fdp_width_factor"
    assert numerical_axis(v, replace(fine, fdp_section="analytic")) is None

    def mesh(kind, n):
        return make_pip(replace(v, fdp_section=kind, fdp_width_factor=n)).sheets["fdp"].reference

    base = mesh("mesh", 1)
    sub = mesh("facets", 2)
    np.testing.assert_allclose(sub[:, ::2], base, atol=2e-11, rtol=0)
    np.testing.assert_allclose(sub[:, 1::2], (base[:, 1:] + base[:, :-1]) / 2, atol=2e-11, rtol=0)
    np.testing.assert_allclose(mesh("analytic", 2)[:, ::2], mesh("analytic", 1), atol=2e-11, rtol=0)
    assert np.max(abs(mesh("mesh", 2)[0, ::2] - base[0])) > 0.01


def test_fds_edge_refinement_preserves_applied_forces_and_rounded_side():
    v = baselines()[1]
    d, f, r = (make_pip(replace(v, fds_edges=k)) for k in ("base", "refined", "rounded"))
    for deck in (d, f, r):
        for (_, _, weights), expected in zip(deck.grips, [1, 0.35, 0.35], strict=True):
            assert weights.sum() == pytest.approx(expected)
            np.testing.assert_allclose(weights, weights[:, ::-1], atol=1e-12)
    for name in ("fds_radial", "fds_ulnar"):
        base, ref, rounded = (m.sheets[name].reference for m in (d, f, r))
        np.testing.assert_array_equal(ref[-1, [0, 4, 5, 6, 7, 8, 12]], base[-1])
        np.testing.assert_array_equal(ref[-1], rounded[-1])
        np.testing.assert_allclose(rounded[0, 4:-4], ref[0, 4:-4], atol=2e-11, rtol=0)
        np.testing.assert_allclose(rounded[0, 0] - ref[0, 0], (ref[-1, 0] - ref[0, 0]) / 8, atol=1e-9)


def test_ans_does_not_change_constant_strain_or_rigid_rotation():
    cell = CORNERS.reshape(2, 2, 2, 3) * np.array([0.053, 0.014, 0.62])
    stretch = np.array([[0, -1.02, 0.02], [1.04, 0, 0.1], [0.02, 0, 0.9]])
    changed = cell @ stretch.T + np.array([12, 3, -8])
    x = assumed_strain(cell, changed, (0.24, 0.66, 0.12))
    for key in ["J_raw", "J_normal", "J_ans"]:
        assert x[key] == pytest.approx(np.linalg.det(stretch))
    for key in ["E13", "E23"]:
        assert x[key + "_raw"] == pytest.approx(x[key + "_ans"])
    y = list(minimum_states(np.stack([cell, changed])))
    assert y[0]["J_raw"] == pytest.approx(1)
    assert y[1]["J_raw"] == pytest.approx(x["J_raw"])


def test_alternating_director_tilt_changes_geometric_shear_more_than_ans():
    cell = CORNERS.reshape(2, 2, 2, 3).astype(float)
    q = cell.copy()
    q[1, :, :, 0] += np.array([-0.2, 0.2])
    values = assumed_strain(cell, q, (0.1, 0.25, 0.9))
    assert abs(values["E13_raw"]) > 0.1
    assert abs(values["E13_ans"]) < 1e-12
    assert values["J_raw"] == pytest.approx(1.36)
    assert values["J_raw"] != pytest.approx(values["J_ans"])


def test_solver_log_must_match_rule_and_number_of_faces():
    d = make_pip(replace(baselines()[1], contact_points=89, tensor_penalty=True))
    log = "".join(
        f"fs_quad_points = 89, quad4 faces = {a.size // 4}\nfs_tensor_penalty .... : yes (1)\n"
        for (a, _), _ in d.contacts.values()
    )
    verify_rules(d, log)
    for bad in ["", log.replace("89,", "64,", 1), log.replace("yes (1)", "no (0)", 1), log + log]:
        with pytest.raises(ValueError):
            verify_rules(d, bad)
    assert all(el.findtext("fs_quad_points") == "89" and el.findtext("fs_tensor_penalty") == "1" for el in d.contact)
    verify_rules(make_pip(baselines()[1]), "")


@pytest.mark.parametrize("n", CONTACT_POINTS)
def test_quadrature_monomials_rotation_and_positive_weights(n):
    u, v, w = QUAD["rule"](n).T
    assert len(u) == n and min(u) > 0 and max(u) < 1 and min(w) > 0
    for i in range(4):
        for j in range(4 - i):
            assert w @ (u**i * v**j) == pytest.approx(1 / ((i + 1) * (j + 1)), abs=3e-7 if n == 16 else 1e-12)
    if n in QUAD["LATTICE"]:
        assert len(np.unique(v)) == n
        np.testing.assert_allclose(v[np.argsort(u)], (1 - u)[np.argsort(v)], atol=1e-14)


@pytest.mark.skipif(shutil.which("c++") is None, reason="独立な交点探索のビルドには C++17 が必要")
@pytest.mark.parametrize("triangles", [False, True])
def test_independent_normal_integration_on_plane(triangles):
    integrate = QUAD["integrate"]
    face = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    plane = face[::-1].copy()
    plane[:, 2] = -0.02 * (plane[:, 0] - 0.37)
    target = plane[[[0, 1, 2], [0, 2, 3]]] if triangles else plane[None]
    area, load, gap, count = integrate(face[None], target, 1597)[0]
    assert area == pytest.approx(0.63, abs=0.001)
    assert load == pytest.approx(0.01 * 0.63**2, abs=1e-8)
    assert gap == pytest.approx(0.02 * 0.63, abs=1e-5)
    assert count == round(area * 1597)
    assert not integrate(face[None], target[:, ::-1], 4).any()
    assert not integrate(face[None], target + [0, 0, 1], 4).any()
    assert not integrate(face[None], target - [0, 0, 1], 4, radius=0.1).any()


def test_peripheral_formulation_only_changes_shell_domains():
    a = PipCase(central_shell="standard")
    c = replace(a, peripheral_shell="standard")
    assert numerical_axis(a, c) == "peripheral_shell"
    assert numerical_axis(c, PipCase(solid_layers=4)) == "solid_layers"
    standard = make_pip(c)
    assert all(el.get("type") == "quad4" for el in standard.mesh.findall("Elements")[:6])
    assert b"fs eas energy" not in standard.xml()
    assert b"element strain energy" in standard.xml()
    with pytest.raises(ValueError, match="側索"):
        PipCase(peripheral_shell="standard")
    with pytest.raises(ValueError):
        replace(c, solid_layers=2)


def test_refinement_suites_do_not_replace_original_cohort():
    from fingersim.fem.pip.study import plan

    assert len(plan("full")) == 120
    cases = plan("refinement")
    assert cases == plan("insertion") | plan("pressure")
    for name in ("dorsal", "dorsal_medium", "dorsal_fine", "dorsal_two", "volar", "volar_four", "volar_eight"):
        assert cases[name] == plan("full")[name]
    for prefix in ("dorsal", "dorsal_footprint"):
        for level, suffix in enumerate(("", "_medium", "_fine")):
            for name, n in (("_two", 2), ("_four", 4), ("_eight", 8)):
                assert cases[prefix + name + suffix] == replace(cases[prefix], solid_layers=n, level=level)


def test_local_energy_for_affine_load_and_objectivity():
    from fingersim.fem.pip.insertion import shell_energy

    cell = CORNERS.reshape(2, 2, 2, 3) * np.array([0.053, 0.014, 0.62])
    stretch = 1.05
    rot = np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]])
    deformed = cell * np.array([stretch, 1.0, 1.0])
    grid = np.stack([cell, cell @ rot + [8.0, -2.0, 3.0], deformed, deformed @ rot])
    mu, lam = 6 / 2.6, 6 * 0.3 / (1.3 * 0.4)
    w = (
        mu * ((stretch**2 - 1) / 2 - np.log(stretch))
        + 0.5 * lam * np.log(stretch) ** 2
        + 48 * np.expm1((stretch**2 - 1) ** 3)
    )
    expected = w * 0.053 * 0.014 * 0.62
    for ans, normal in ((False, False), (False, True), (True, False)):
        np.testing.assert_allclose(
            shell_energy(grid, (6.0, 0.3, 144.0), ans=ans, normal_only=normal), [0, 0, expected, expected], atol=1e-13
        )


def test_energy_path_requires_fixed_endpoints_and_separates_transverse_shear():
    from fingersim.fem.pip.insertion import energy_path

    # 厚みを中央列だけ増す。厚さ中央で 0 になる横せん断は、上下の積分点では 0 ではない。
    cell = np.stack(np.meshgrid([0, 0.62], [0, 0.24], [0, 0.05, 0.1], indexing="ij")[::-1], axis=-1)
    new = cell.copy()
    new[0, :, 1, 2] -= 0.009
    new[1, :, 1, 2] += 0.009
    constants = (6.0, 0.3, 144.0)
    path = {s["alpha"]: s for s in energy_path(cell, cell, new, constants)}
    assert path[0]["direct_N_mm"] == pytest.approx(0, abs=1e-12)
    p = path[1]
    assert p["direct_N_mm"] == pytest.approx(p["normal_only_N_mm"], rel=0.001)
    assert 0 < p["ans_N_mm"] < 0.15 * p["direct_N_mm"]
    assert p["E13_ans"] == pytest.approx(0, abs=1e-12)
    assert abs(p["E13_raw"]) > 0.05
    new[1, :, -1, 0] += 1e-5
    with pytest.raises(ValueError, match="両端変位"):
        list(energy_path(cell, cell, new, constants))


def test_a3_face_refinement_preserves_initial_shape_and_fdp_attachments():
    v = baselines()[1]
    a = make_pip(v)
    b = make_pip(replace(v, a3_refinement=2))
    for key in ("fdp", "fds_radial", "fds_ulnar"):
        np.testing.assert_array_equal(a.sheets[key].reference, b.sheets[key].reference)
    x = a.sheets["a3"].reference
    y = b.sheets["a3"].reference
    np.testing.assert_allclose(y[:, ::2, ::2], x, rtol=0, atol=2e-11)
    np.testing.assert_allclose(
        y[:, 1::2, 1::2], (x[:, :-1, :-1] + x[:, 1:, :-1] + x[:, :-1, 1:] + x[:, 1:, 1:]) / 4, atol=2e-11, rtol=0
    )
    assert numerical_axis(a.case, b.case) == "a3_refinement"
    with pytest.raises(ValueError):
        replace(b.case, solid_layers=0)


def test_auto_penalty_shear_scaling_only_on_rotated_facets():
    f = np.array([[[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]])
    from fingersim.fem.pip.geometry import rotate

    for n in (4, 89, 625):
        for angle in (0, 45, 80):
            q = rotate(f, angle)
            tilted = QUAD["stiffness"](q, n, 81.0, np.array([0.2]), False)
            fixed = QUAD["stiffness"](q, n, 81.0, np.array([0.2]), True)
            assert fixed[0] == pytest.approx(405.0)
            assert tilted[0] == pytest.approx(405.0 / (1 + 6 * 1.3 * (np.sin(2 * np.radians(angle)) / 2) ** 2))


@pytest.mark.skipif(shutil.which("c++") is None, reason="独立な交点探索のビルドには C++17 が必要")
def test_pressure_grouping_preserves_individual_faces_and_common_points():
    split, binned, integrate = (QUAD[k] for k in ("split_quads", "binned", "integrate"))
    base = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0.07], [0, 1, 0]])
    face = np.stack((base, base + [1.2, 0, 0.01]))
    other = face[:, ::-1] - [0, 0, 0.02]
    dense = integrate(face, other, 4096)
    child = integrate(split(face, 4, 4), other, 256)
    for k in (1, 2, 4):
        part = integrate(split(face, k, k), other, 4096 // k**2)
        np.testing.assert_allclose(binned(child, k), part[:, :2], atol=1e-13, rtol=0)
        target = integrate(face, split(other, k, 1), 4096, tolerance=1e-12)
        np.testing.assert_allclose(target, dense, atol=1e-13, rtol=0)
    with pytest.raises(ValueError):
        binned(child, 3)
    with pytest.raises(ValueError):
        split(face[:, :3], 2, 2)


def test_binning_preserves_force_not_pressure_percentile():
    from fingersim.fem.pip.metrics import percentile95

    data = np.ones((16, 4))
    data[0, 1] = 5
    for k, pressure in ((1, 1.25), (2, 2), (4, 5)):
        area, force = QUAD["binned"](data, k).T
        assert (area.sum(), force.sum()) == (16, 20)
        assert percentile95(force[None], area[None])[0] == pytest.approx(pressure)


@pytest.mark.skipif(shutil.which("c++") is None, reason="独立な交点探索のビルドには C++17 が必要")
@pytest.mark.parametrize("angle", [0, 27, 90])
@pytest.mark.parametrize("triangular", [True, False])
def test_continuous_gap_bounds_detect_narrow_contact_between_all_nodes(angle, triangular):
    from fingersim.fem.pip.geometry import rotate

    face = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    target = face[::-1] * [0.006, 0.07, 1] + [0.221, 0.765, -0.021]
    a = rotate(face[None], angle) + [1, 15, -9]
    b = rotate(target[[[0, 1, 2], [0, 2, 3]]] if triangular else target[None], angle) + [1, 15, -9]
    assert QUAD["integrate"](a, b, 4)[0, 2] == 0
    assert bound_gap(a, b, 0.02, depth=0)["state"] == "unresolved"
    for limit, state in ((0.02, "exceeded"), (0.02101, "within")):
        r = bound_gap(a, b, limit)
        assert r["state"] == state and not r["unresolved"]
        assert r["lower_mm"] == pytest.approx(0.021, abs=1e-12)
        assert r["upper_mm"] + 1e-12 >= 0.021
        assert 0.221 <= r["u"] <= 0.227 and 0.765 <= r["v"] <= 0.835


@pytest.mark.skipif(shutil.which("c++") is None, reason="独立な交点探索のビルドには C++17 が必要")
def test_continuous_gap_bounds_on_warped_surfaces_and_four_rotations():
    from fingersim.fem.pip.geometry import rotate

    base = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0.12], [0, 1, -0.07]])
    target = base[::-1] - [0, 0, 0.03]
    target[2, 2] -= 0.02
    a = base[None]
    b = np.stack([target + [0.15, 0, 0.02]] + [target + [2 * i, 3, 0] for i in range(1, 12)])
    dense = QUAD["integrate"](a, b, 65536, tolerance=0)[0, 2]
    assert dense > 0
    bounds = []
    for angle in (0, 40, 90, 135):
        r = bound_gap(rotate(a, angle), rotate(b, angle), 0.0375, accuracy=0.00005)
        assert not r["unresolved"]
        assert dense <= r["upper_mm"] + 1e-12
        assert r["upper_mm"] - r["lower_mm"] <= 0.00005 + 1e-12
        assert r["target_id"] == 1
        bounds.append(r)
    assert max(x["lower_mm"] for x in bounds) <= min(x["upper_mm"] for x in bounds) + 1e-12


@pytest.mark.skipif(shutil.which("c++") is None, reason="独立な交点探索のビルドには C++17 が必要")
@pytest.mark.parametrize("triangles", [False, True])
def test_witness_excludes_distance_across_the_outside_of_a_closed_body(triangles):
    from fingersim.fem.pip.normal import witness
    from fingersim.fem.pip.surfaces import boundary, surface

    z, y, x = np.meshgrid([-0.2, 0.0], [0.0, 1.0], [0.0, 1.0], indexing="ij")
    grid = np.stack((x, y, z), axis=-1)
    ids, q, _, _ = boundary(grid.shape[:-1])
    closed = grid.reshape(-1, 3)[ids][q]
    plane = closed[:1].copy()
    if triangles:
        points, indices, _ = surface(grid)
        closed = points[indices]
    for distance in (0.1, 0.3):
        source = plane[:, ::-1] * [0.41, 0.27, 1] + [0.25, 0.22, -distance]
        hit = bound_gap(source, plane, 0.025)
        assert hit["state"] == "exceeded"
        detail = witness(hit, source[0], closed)
        assert detail["projected_mm"] == pytest.approx(distance)
        assert detail["first_exit_mm"] == pytest.approx(distance)
        if distance < 0.2:
            assert detail["inside_verified"]
            assert detail["first_entry_mm"] is None
            assert hit["state"] == "exceeded"
        else:
            assert not detail["inside_verified"]
            assert detail["first_entry_mm"] == pytest.approx(0.1)
            assert hit["state"] == "unresolved"
            assert hit["lower_mm"] == 0


def test_tensor_on_reversed_volar_case_preserves_auto_penalty_only_at_p2():
    d = make_pip(replace(baselines()[1], contact_points=89, tensor_penalty=True, reverse=True))
    for name, entry in zip(d.contacts, d.contact, strict=True):
        assert (entry.findtext("auto_penalty") == "1") == (name == "fds_p2")
        assert (entry.findtext("fs_tensor_penalty") == "1") == (name == "fds_p2")
    log = "".join(
        f"fs_quad_points = 89, quad4 faces = {a.size // 4}\nfs_tensor_penalty .... : "
        + ("yes (1)" if name == "fds_p2" else "no (0)")
        + "\n"
        for name, ((a, _), _) in d.contacts.items()
    )
    verify_rules(d, log)
    with pytest.raises(ValueError):
        verify_rules(d, log.replace("no (0)", "yes (1)", 1))


@pytest.mark.skipif(shutil.which("c++") is None, reason="独立な交点探索のビルドには C++17 が必要")
def test_gap_revisits_early_uncertain_patch_without_losing_real_excess():
    a = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    b = a + [2, 0, 0]
    narrow = a[::-1] * [0.002, 0.002, 1] + [0.11, 0.22, -0.013]
    wide = b[::-1] - [0, 0, 0.018]
    assert bound_gap([a], [narrow], 0.02, depth=1)["state"] == "unresolved"
    for faces in ([a, b], [b, a]):
        hit = bound_gap(faces, [narrow, wide], 0.02, depth=1)
        assert hit["state"] == "within"
        assert hit["lower_mm"] == pytest.approx(0.018)
        assert hit["upper_mm"] == pytest.approx(0.01805)
        # 奥にある未探索部分は後ろの面を見ても排除できない。
        targets = [narrow - [0, 0, 0.008], wide]
        assert bound_gap(faces, targets, 0.02, depth=1)["state"] == "unresolved"
        assert bound_gap(faces, targets, 0.02)["state"] == "exceeded"


def test_detailed_view_selects_exact_order_and_disallows_duplicate_ids():
    batch = runpy.run_path(str(TOOLS / "prepare-pip-refinement.py"))
    groups = batch["GRADED"]
    select = batch["resolve_names"]
    one, two = "dorsal_four_fine", "dorsal_eight_fine"
    cases = batch["plan"]("support")
    assert select(groups, [two, cases[one].key]) == [cases[two].key, cases[one].key]
    for names in ([one, cases[one].key], ["incorrect"]):
        with pytest.raises(ValueError, match="重複"):
            select(groups, names)


def test_high_resolution_comparisons_include_the_deformed_surfaces():
    from fingersim.fem.pip.study import mesh_selection, plan

    assert mesh_selection("footprint_layers") == set(plan("footprint_layers"))
    selected = mesh_selection("section_components")
    cases = plan("section_components")
    assert {(cases[k].fdp_section, cases[k].fdp_width_factor) for k in selected} == {
        (kind, n) for kind in ("facets", "analytic_profile", "analytic_offset", "analytic") for n in (4, 16)
    }
