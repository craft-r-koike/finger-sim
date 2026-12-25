"""両面接触と腱鞘の連成。ソルバを要する試験は FEBIO4_CONTACT を明示した場合に実行。"""

from __future__ import annotations

import csv
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from fingersim.cli import main
from fingersim.fem import benchmark, convergence, jobs, replay, study, worker, xplt
from fingersim.fem.clearance import overlap_z
from fingersim.fem.contact import pull_curve
from fingersim.fem.contact_metrics import (
    ContactChecks,
    Shell,
    _arc,
    axial_fields,
    inertial_forces,
    jacobian_minimum,
    load_centroid,
    reference_volume_weights,
    simultaneous_mask,
    sliding_distance,
)
from fingersim.fem.model import CONTACT_TESTS, Case, make_deck
from fingersim.fem.solid import end_weights, extrude

CONTACT_EXE = os.environ.get("FEBIO4_CONTACT")
real = pytest.mark.skipif(not CONTACT_EXE, reason="set FEBIO4_CONTACT for the patched FEBio executable")


def faces(xml, name):
    return [q.text for q in xml.findall(f"Mesh/Surface[@name='{name}']/quad4")]


@pytest.mark.parametrize(("case_id", "variant"), [(k, v) for k in CONTACT_TESTS for v in CONTACT_TESTS[k]])
@pytest.mark.parametrize("level", [0, 1, 2])
def test_two_interfaces_have_distinct_dofs_on_the_same_shell(case_id, variant, level):
    case = Case(case_id, variant, level, 0.001, 96)
    d = make_deck(case)
    root = ET.fromstring(d.xml())
    assert root.findtext("Control/analysis") == "DYNAMIC"
    assert len(root.findall("Contact/contact")) == 2
    first, second = root.findall("Contact/contact")
    assert float(first.findtext("fs_vreg")) == float(second.findtext("fs_vreg")) > 0
    assert first.findtext("shell_bottom_primary") == "0"
    assert second.findtext("shell_bottom_primary") == "1"
    if case_id == "F09":
        assert len(root.findall("Mesh/Elements")) == 3
        assert first.findtext("shell_bottom_secondary") == "1"
        assert second.findtext("shell_bottom_secondary") == "0"
        initial = faces(root, "tendonsb")
        assert initial == faces(root, "pulleyb")
        assert initial == [el.text for el in root.findall("Mesh/Elements[@name='superficial']/elem")]
    else:
        assert faces(root, "uppera") == faces(root, "lowera")
        assert len(root.findall("MeshDomains/ShellDomain")) == 1
        ids = set(d.pieces["strip"][1].ravel())
        nodes = {x.get("name"): set(map(int, x.text.split(","))) for x in root.findall("Mesh/NodeSet")}
        for bc in root.findall("Boundary/bc"):
            if nodes[bc.get("node_set")] & ids:
                assert bc.find("z_dof") is None and bc.find("sz_dof") is None
                assert bc.findtext("dof") not in ("z", "sz")


@pytest.mark.parametrize("level", [0, 1, 2])
@pytest.mark.parametrize("variant", CONTACT_TESTS["F09"])
def test_tensile_load_is_only_on_deep_end(level, variant):
    case = Case("F09", variant, level, 0.0005, 192, pull_n=0.43)
    deck = make_deck(case)
    root = ET.fromstring(deck.xml())
    # 支持も含めて全ての指定変位が 0。点ごとの荷重を加算して合力と偶力を独立検算する。
    for bc in root.findall("Boundary/bc"):
        assert float(bc.findtext("value")) == 0
    sets = {q.get("name"): list(map(int, q.text.split(","))) for q in root.findall("Mesh/NodeSet")}
    permitted = set(deck.pieces["deep"][1][0, :, 0])
    loads = {0: {}, 1: {}}
    for force in root.findall("Loads/nodal_load"):
        fx, fy, fz = map(float, force.findtext("value").split(","))
        assert fy == fz == 0
        for i in sets[force.get("node_set")]:
            assert i in permitted
            side = loads[int(force.findtext("shell_bottom"))]
            assert i not in side
            side[i] = fx
    assert loads[0] == loads[1] and set(loads[0]) == permitted
    assert 2 * sum(loads[0].values()) == pytest.approx(0 if variant == "unloaded" else -0.43)
    wave = pull_curve(case)
    np.testing.assert_allclose(wave[[0, 80, 94, -1]], [0, 1, 1, 0])
    assert wave.min() == 0 and wave.max() == 1
    assert all((float(q.findtext("fric_coeff")) == 0) == (variant == "frictionless") for q in deck.contact)


def test_pressure_sampling_uses_deformed_positions_and_heights():
    def mesh(nx, ny, z, shift):
        x, y = np.meshgrid(np.linspace(-2.0, 2.0, nx), np.linspace(-1.0, 1.0, ny))
        x = x + shift + 0.05 * x * y
        return np.stack([x, y, z + 0.2 * x - 0.07 * y], axis=-1)

    low = np.stack([mesh(5, 4, 0, 0), mesh(5, 4, 0.12, 0.3)])
    high = np.stack([mesh(8, 6, 0.1, 0.1), mesh(8, 6, 0.1, 0.1)])
    np.testing.assert_allclose(overlap_z(low, high), [-0.1, 0.02], atol=1e-7)
    # 中央の一点の突き抜けが平均で消えないこと。
    high[1, 3, 3, 2] -= 0.12
    assert overlap_z(low, high)[1] > 0.13
    with pytest.raises(ValueError):
        overlap_z(low, high[:, :, ::-1])


@pytest.mark.parametrize("layers", [2, 4, 8])
@pytest.mark.parametrize("level", [0, 1, 2])
def test_solid_reference_uses_same_top_surface_materials_and_end_resultant(level, layers):
    from dataclasses import replace

    case = Case("F09", "pull", level, steps=96)
    shell = make_deck(case)
    solid = make_deck(replace(case, solid_layers=layers))
    assert solid.ne == shell.ne * layers and solid.case.key.endswith(f"hex{layers}")
    assert ET.tostring(shell.mat) == ET.tostring(solid.mat)
    xml = ET.fromstring(solid.xml())
    assert len(xml.findall("MeshDomains/SolidDomain")) == 3
    assert not xml.findall("MeshDomains/ShellDomain")
    assert all(q.get("type") == "hex8" for q in xml.findall("Mesh/Elements"))
    for contact in xml.findall("Contact/contact"):
        assert contact.findtext("shell_bottom_primary") == contact.findtext("shell_bottom_secondary") == "0"
    fields = {item.get("type") for item in xml.findall("Output/plotfile/var")}
    assert "fs front contact" in fields and "fs back contact" not in fields and "fs eas energy" not in fields
    for name, (xyz, ids, _) in solid.pieces.items():
        surface = xyz[ids - ids.min()]
        np.testing.assert_allclose(surface[-1].reshape(-1, 3), shell.pieces[name][0])
        np.testing.assert_allclose(surface[layers // 2], 0.5 * (surface[0] + surface[-1]), atol=1e-13)
    sets = {q.get("name"): list(map(int, q.text.split(","))) for q in xml.findall("Mesh/NodeSet")}
    end = solid.pieces["deep"][1][:, :, 0]
    loads = {}
    for force in xml.findall("Loads/nodal_load"):
        assert force.findtext("shell_bottom") == "0"
        for node in sets[force.get("node_set")]:
            assert node not in loads
            loads[node] = float(force.findtext("value").split(",")[0])
    assert set(loads) == set(end.ravel())
    forces = np.array([loads[node] for node in end.ravel()]).reshape(end.shape)
    assert forces.sum() == pytest.approx(-case.pull_n)
    np.testing.assert_allclose(forces, -case.pull_n * end_weights(layers, case.shape[1]))


def test_extrusion_follows_surface_normal_and_is_not_an_extra_offset():
    x, y = np.meshgrid([0.0, 1.0, 2.0], [0.0, 1.0])
    top = np.stack([x, y, x * 0.75], axis=-1)
    mesh = extrude(top, 0.5, 2)
    np.testing.assert_allclose(mesh[0], top + [0.3, 0, -0.4], atol=1e-12)
    np.testing.assert_allclose(mesh[1], top + [0.15, 0, -0.2], atol=1e-12)
    np.testing.assert_allclose(mesh[2], top)
    with pytest.raises(ValueError):
        extrude(top * 0, 0.5, 2)
    for test, variant, layers in [("F09", "pull", 3), ("F07", "offset", 2)]:
        with pytest.raises(ValueError):
            Case(test, variant, solid_layers=layers)


@pytest.mark.parametrize("layers", [2, 4, 8])
def test_volume_sheath_keeps_one_superficial_shell_and_the_same_two_contacts(layers):
    case = Case("F09", "pull", level=1, steps=96, sheath_layers=layers)
    d = make_deck(case)
    root = ET.fromstring(d.xml())
    assert case.representation == "mixed"
    assert [e.get("type") for e in root.findall("Mesh/Elements")] == ["q4eas", "q4eas", "hex8"]
    first, second = root.findall("Contact/contact")
    assert first.findtext("shell_bottom_secondary") == "1"
    assert second.findtext("shell_bottom_secondary") == "0"
    assert second.findtext("shell_bottom_primary") == "0"
    assert faces(root, "tendonsb") == faces(root, "pulleyb")
    assert d.pieces["superficial"][1].shape[0] == 1
    assert d.pieces["sheath"][1].shape[0] == layers + 1
    assert "fs eas energy" in {field.get("type") for field in root.findall("Output/plotfile/var")}
    with pytest.raises(ValueError):
        Case("F09", "pull", sheath_layers=layers, solid_layers=layers)


@pytest.mark.parametrize("props", [{}, {"sheath_layers": 4}, {"solid_layers": 2}])
def test_projection_choice_only_exchanges_the_pulley_surfaces(props):
    from dataclasses import replace

    c = Case("F09", "pull", 1, steps=96, **props)
    d = replace(c, pulley_primary="tendon")
    first = ET.fromstring(make_deck(c).xml())
    second = ET.fromstring(make_deck(d).xml())
    assert c.key != d.key
    for path in ("Control", "Material", "Boundary", "Loads", "LoadData", "MeshDomains", "Output"):
        assert ET.tostring(first.find(path)) == ET.tostring(second.find(path))
    for path in ("Mesh/Nodes", "Mesh/Elements"):
        assert [ET.tostring(x) for x in first.findall(path)] == [ET.tostring(x) for x in second.findall(path)]
    assert faces(first, "tendonsa") == faces(second, "tendonsa")
    assert faces(first, "tendonsb") == faces(second, "tendonsb")
    assert faces(first, "pulleya") == faces(second, "pulleyb")
    assert faces(first, "pulleyb") == faces(second, "pulleya")
    for old, new in zip(first.findall("Contact/contact"), second.findall("Contact/contact"), strict=True):
        if old.get("name") == "pulley":
            assert old.findtext("shell_bottom_primary") == new.findtext("shell_bottom_secondary")
            assert old.findtext("shell_bottom_secondary") == new.findtext("shell_bottom_primary")
        assert {a.tag: a.text for a in old if not a.tag.startswith("shell_bottom")} == {
            a.tag: a.text for a in new if not a.tag.startswith("shell_bottom")
        }
    with pytest.raises(ValueError):
        Case("F08", "free", pulley_primary="tendon")


@real
@pytest.mark.slow
def test_force_and_signed_sliding_follow_the_sheath_when_it_is_secondary(tmp_path):
    root = tmp_path / "other-side"
    assert (
        main(
            [
                "fem",
                "run",
                "F09",
                "--variant",
                "pull",
                "--level",
                "0",
                "--threads",
                "4",
                "--pulley-primary",
                "tendon",
                "--out",
                str(root),
            ]
        )
        == 0
    )
    trial = jobs.read_trial(*next(jobs.batches(root)))
    data = trial.fields
    s = trial.series
    np.testing.assert_allclose(s["pulley_Fz_N"], data["contact force", 4][:, 0, 2], atol=1e-9)
    assert s["pulley_Fz_N"].max() > 0.05
    shear = data["fs shear vector", 3][:, :, 0].astype(float).sum(axis=1)
    assert np.max(np.abs(shear)) > 0.001
    np.testing.assert_allclose(s["pulley_Tx_N"], -shear, atol=1e-9)
    pressure_area = data["fs normal load", 3][:, :, 0].astype(float).sum(axis=1)
    increments = data["fs normal slip x", 3][:, :, 0].astype(float).sum(axis=1)
    loaded = pressure_area > 0
    np.testing.assert_allclose(
        np.diff(s["pulley_slip_signed_x_mm"], prepend=0)[loaded], -increments[loaded] / pressure_area[loaded], atol=1e-9
    )
    assert trial.row["metrics"]["simultaneous_nodes"] > 0


def test_lift_and_extension_are_independent():
    x, y = np.meshgrid(np.arange(4.0), np.arange(6.0))
    grid = np.stack([x, y, 0.0 * x], axis=-1)
    q = np.array([grid, grid + [1, 0, 0.42], grid * [1, 1.01, 1]])
    np.testing.assert_allclose(_arc(q), [5.0, 5.0, 5.05])
    back = q - [0, 0, 0.4]
    z = np.zeros_like(q)
    np.testing.assert_allclose(jacobian_minimum(Shell(q, back, z, z)), [1.0, 1.0, 1.01])
    back[1] += np.array([0.0, 0.0, 0.8])
    assert jacobian_minimum(Shell(q, back, z, z))[1] < 0


def test_legacy_decks_keep_unmodified_contact_law():
    for (n, t, legacy), (nx, tx, updated) in zip(benchmark.plan(), benchmark.plan(0.05), strict=True):
        assert (n, t) == (nx, tx)
        for old, new in zip(legacy, updated, strict=True):
            assert not old.requires_patch and new.requires_patch
            assert make_deck(new).xml().replace(b"      <fs_vreg>0.05</fs_vreg>\n", b"") == make_deck(old).xml()


@pytest.mark.parametrize(
    "props",
    [
        dict(vreg=0.0),
        dict(tendon_mu=-0.1),
        dict(pull_n=float("nan")),
        dict(sheath_scale=0.0),
        dict(contact_scale=-1.0),
        dict(damping_s=float("inf")),
        dict(max_augmentations=0),
        dict(max_augmentations=0.5),
    ],
)
def test_invalid_contact_parameters(props):
    with pytest.raises(ValueError):
        Case("F09", "pull", **props)


def test_prepare_defaults_and_no_existing_output(tmp_path):
    folder = tmp_path / "run"
    assert main(["fem", "prepare", "contact", "--level", "0", "--out", str(folder)]) == 0
    entries = list(jobs.batches(folder))
    assert len(entries) == 9
    assert all(c.requires_patch and c.times[-1] == pytest.approx(0.096) for _, c, _ in entries)
    assert main(["fem", "view", str(folder), "--out", str(tmp_path / "not-ready.html")]) == 2
    assert not (tmp_path / "not-ready.html").exists()


@real
def test_real_reversed_sliding_cannot_be_faked_by_contact_totals(tmp_path):
    path = tmp_path / "slide"
    assert main(["fem", "run", "F08", "--level", "0", "--variant", "opposed", "--out", str(path)]) == 0
    job, c, meta = next(jobs.batches(path))
    trial = jobs.read_trial(job, c, meta)
    assert trial.row["metrics"]["simultaneous_nodes"] == 33
    assert trial.series["upper_Tx_N"][32] == pytest.approx(0.1, abs=0.005)
    assert trial.series["upper_Tx_N"][64] == pytest.approx(-0.1, abs=0.005)
    assert trial.series["upper_weighted_sliding_mm"][-1] == pytest.approx(1.2, abs=0.012)
    assert trial.series["lower_weighted_sliding_mm"][-1] == pytest.approx(1.2, abs=0.012)
    assert trial.series["upper_slip_path_mm"][-1] == pytest.approx(1.2, abs=0.012)
    assert trial.series["upper_slip_signed_x_mm"][48] == pytest.approx(-0.6, abs=0.012)
    assert trial.row["unconverged_contact_steps"] == 0
    assert trial.checks["upper_moment_N_mm"]["ok"]
    # 下面の合力を保って作用点だけを変え、合力の検査で見落とす誤りを検出する。
    index = trial.deck.pieces["strip"][1][0] - 1
    altered = trial.fields["fs back contact", 0]
    altered[32, index[1, 1], 2] -= 0.001
    altered[32, index[1, 2], 2] += 0.001
    _, shifted, _ = ContactChecks(trial.deck, trial.fields).run()
    assert shifted["back_nodal_force_N"]["ok"]
    assert not shifted["lower_moment_N_mm"]["ok"]
    arrays = xplt.read(job / "raw/solve.xplt", c.times)
    arrays["fs back contact", 0][:] = 0
    _, checks, _ = ContactChecks(trial.deck, arrays).run()
    assert not checks["same_material_nodes"]["ok"]
    assert not checks["back_nodal_force_N"]["ok"]


@real
@pytest.mark.slow
def test_real_sheath_indirect_motion_and_export(tmp_path: Path):
    root = tmp_path / "pull"
    assert main(["fem", "run", "F09", "--level", "0", "--variant", "pull", "--threads", "3", "--out", str(root)]) == 0
    job, c, meta = next(jobs.batches(root))
    row = json.loads((root / "report.json").read_text())["jobs"][0]
    assert row["metrics"]["sheath_peak_strain"] > 0.001
    assert row["metrics"]["simultaneous_nodes"] > 0
    with (job / "results/series.csv").open() as fp:
        values = list(csv.DictReader(fp))
    assert len(values) == 97
    assert float(values[-1]["pulley_normal_N"]) == pytest.approx(0.0, abs=1e-5)
    html = tmp_path / "demo.html"
    assert main(["fem", "view", str(root), "--out", str(html)]) == 0
    assert meta["input_sha256"] in html.read_text("utf8")
    assert main(["fem", "view", str(root), "--out", str(html)]) == 2
    ref = tmp_path / "hex"
    assert (
        main(
            [
                "fem",
                "run",
                "F09",
                "--level",
                "0",
                "--variant",
                "pull",
                "--threads",
                "3",
                "--solid-layers",
                "2",
                "--out",
                str(ref),
            ]
        )
        == 0
    )
    reference = jobs.read_trial(*next(jobs.batches(ref)))
    assert reference.row["metrics"]["simultaneous_columns"] > 0
    assert "simultaneous_nodes" not in reference.series
    assert "fs back contact" not in {key[0] for key in reference.fields}
    report = tmp_path / "compare.json"
    assert main(["fem", "converge", str(root), str(ref), "--out", str(report)]) == 1
    comparison = json.loads(report.read_text())
    assert comparison["comparison"] == "shell-vs-solid"
    assert not comparison["transfer_ok"] and not comparison["distribution_ok"]
    checks = comparison["intervals"][0]["transfer"]["checks"]
    assert checks["sheath_mid_strain"]["ok"]
    assert not checks["pulley_slip_path_mm"]["ok"]
    for x, y in comparison["intervals"][0]["mass_mg"].values():
        assert x == pytest.approx(y, rel=1e-6)
    overlay = tmp_path / "overlay.html"
    assert main(["fem", "view", str(root), "--reference", str(ref), "--out", str(overlay)]) == 0
    assert reference.row["input_sha256"] in overlay.read_text("utf8")
    assert main(["fem", "view", str(ref), "--out", str(tmp_path / "wrong.html")]) == 2
    trial = jobs.read_trial(job, c, meta)
    support = trial.deck.pieces["sheath"][1][0, 0, 0] - 1
    assert trial.checks["sheath_motion_N"]["ok"]
    # 立ち上がり時だけ支持反力を変える。保持区間だけの釣り合いでは検出できない。
    reaction = trial.fields["reaction forces", 0]
    original = reaction[15, support, 2]
    reaction[15, support, 2] += 0.001
    _, disturbed, _ = ContactChecks(trial.deck, trial.fields).run()
    assert disturbed["sheath_held_equilibrium_N"]["ok"]
    assert not disturbed["sheath_motion_N"]["ok"]
    reaction[15, support, 2] = original
    trial.fields["fs friction loss", 1][20, 0, 0] = -1.0
    _, checks, _ = ContactChecks(trial.deck, trial.fields).run()
    assert not checks["tendons_no_friction_source"]["ok"]
    assert not checks["work_balance_N_mm"]["ok"]


@real
def test_frictionless_clamp_measures_slip_without_dissipation(tmp_path):
    folder = tmp_path / "frictionless"
    assert main(["fem", "run", "F08", "--level", "0", "--variant", "free", "--out", str(folder)]) == 0
    trial = jobs.read_trial(*next(jobs.batches(folder)))
    for face in ("upper", "lower"):
        assert trial.series[face + "_slip_path_mm"][-1] == pytest.approx(1.2, abs=0.012)
        assert trial.series[face + "_weighted_sliding_mm"][-1] is None
        assert trial.series[face + "_friction_N_mm"][-1] == pytest.approx(0.0, abs=1e-8)


def test_simultaneous_loads_must_reach_the_same_nodes():
    front = np.zeros((2, 3, 5, 3))
    back = front.copy()
    front[:, 1, 2, 2] = -0.1
    back[0, 1, 3, 2] = 0.1
    back[1, 1, 2, 2] = 0.1
    front[:, :, 0, 2] = -0.1
    back[:, :, 0, 2] = 0.1
    np.testing.assert_array_equal(simultaneous_mask(front, back, skip_ends=True).sum(axis=(1, 2)), [0, 1])
    np.testing.assert_array_equal(simultaneous_mask(front, back, skip_ends=False).sum(axis=(1, 2)), [3, 4])


def test_sliding_uses_incremental_weights_and_does_not_invent_a_frictionless_distance():
    weights = np.array([[0, 0], [1, 3], [0, 0], [2, 1]])
    loss = np.array([[0, 0], [1, 6], [0, 0], [4, 2]])
    np.testing.assert_allclose(sliding_distance(loss, weights), [0, 1.75, 1.75, 3.75])
    assert sliding_distance(0 * loss, 0 * weights).tolist() == [None] * 4


def test_load_centroid_is_undefined_when_separated_and_uses_only_vertical_forces():
    position = np.array([[[9.0, 1.0, 0.0], [11.0, -1.0, 0.0]]] * 2)
    forces = np.zeros_like(position)
    forces[1, :, 2] = [-0.25, -0.75]
    forces[1, :, 0] = [1, 1]
    assert load_centroid(position, forces).tolist() == [[None, None], [0.5, -0.5]]


def test_element_fields_track_rotated_material_axes_and_separate_tendon_from_sheath():
    x, y = np.meshgrid([0.0, 2.0], [0.0, 1.0])
    zero = np.zeros_like(x)
    points = np.stack([np.stack([x, y, zero], -1), np.stack([-1.25 * y, 1.5 * x, zero], -1)])
    forces = np.zeros_like(points)
    shell = Shell(points, points - [0, 0, 0.4], forces, forces)
    stress = np.array([[[5, 7, 0, 0, 0, 0]]] * 2)
    for name, expected_stress, stretch in (("deep", [5, 7], 0.5), ("sheath", [7, 5], 0.25)):
        projected, strain = axial_fields(shell, name, stress)
        np.testing.assert_allclose(projected.ravel(), expected_stress)
        np.testing.assert_allclose(strain.ravel(), [0.0, stretch])


def test_reference_mass_quadrature_and_dynamic_balance():
    x, y = np.meshgrid(np.linspace(0, 20, 11), np.linspace(0, 4, 3))
    top = np.stack([x, y, np.full_like(x, 0.25)], axis=-1)[None]
    zeros = np.zeros_like(top)
    shell = Shell(top, top - [0, 0, 0.5], zeros, zeros)
    volumes = reference_volume_weights(shell)
    assert volumes.sum() == pytest.approx(40.0)
    assert volumes[0].sum() == pytest.approx(20.0)
    assert np.all(volumes > 0)
    # ρ∞=0, β=1, γ=1.5。静止から初回だけ加速、2 増分目は等速。
    mass = 40e-9
    dt = 0.001
    u = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.02, 0.0, 0.0]])
    inertia, drag = inertial_forces(mass * u, dt, 240)
    np.testing.assert_allclose(inertia[:, 0], mass * np.array([0.0, 20000.0, -10000.0]), atol=1e-12)
    np.testing.assert_allclose(drag[:, 0], 240 * mass * np.array([0.0, 15.0, 10.0]), atol=1e-12)


def test_normal_termination_is_insufficient_when_augmentation_limit_masks_residuals():
    contacts = make_deck(Case("F09", "pull")).contact
    part = """........................ augmentation # 1
 sliding interface # 1
    D multiplier : 0.002 0.001
    maximum gap  : 0.00003 0.0001
 sliding interface # 2
    D multiplier : 0.00001 0.001
    maximum gap  : 0.00001 0.0001
"""
    step = "------- converged at time : 0.001\n"
    passed = part + part.replace("0.002", "0.0001").replace("augmentation # 1", "augmentation # 2") + step
    assert jobs.contact_iterations(passed, 1, contacts)["ok"]
    masked = passed + part.replace("augmentation # 1", "augmentation # 26") + step
    result = jobs.contact_iterations(masked, 2, contacts)
    assert not result["ok"] and result["max_iterations"] == 26
    assert result["violations"] == [dict(step=2, interface=1, field="multiplier", observed=0.002, limit=0.001)]
    with pytest.raises(ValueError):
        jobs.contact_iterations(passed.replace("interface # 2", "interface # 3"), 1, contacts)
    with pytest.raises(ValueError):
        jobs.contact_iterations(passed.replace("0.00003", "nan"), 1, contacts)
    with pytest.raises(ValueError):
        jobs.contact_iterations(passed, 2, contacts)


def test_converged_steps_must_have_a_small_final_force_norm_at_the_recorded_time():
    ok = "  residual  4e-3 1e-1 0\n  residual  4e-3 4e-14 0\n------- converged at time : 0.001\n"
    case = jobs.equilibrium_residual(ok, [0, 0.001])
    assert case["ok"] and case["max_norm_N"] == pytest.approx(2e-7)
    rejected = jobs.equilibrium_residual(ok.replace("4e-14", "4e-8"), [0, 0.001])
    assert rejected["failed_steps"] == [1] and not rejected["ok"]
    with pytest.raises(ValueError):
        jobs.equilibrium_residual(ok, [0, 0.002])
    with pytest.raises(ValueError):
        jobs.equilibrium_residual(ok.replace("4e-14", "nan"), [0, 0.001])


def test_repeated_loading_does_not_reset_the_solution():
    c = Case("F09", "pull", steps=96, cycles=3)
    wave = pull_curve(c)
    assert len(c.times) == 289 and c.times[-1] == pytest.approx(0.288)
    np.testing.assert_array_equal(wave[:96], wave[96:192])
    np.testing.assert_array_equal(wave[96:192], wave[192:-1])
    xml = ET.fromstring(make_deck(c).xml())
    assert len(xml.findall("Control")) == 1 and xml.findtext("Control/time_steps") == "288"
    assert len(xml.findall("Mesh/Elements")) == 3
    with pytest.raises(ValueError):
        Case("F08", "opposed", cycles=2)


def test_refinement_cannot_change_physical_parameters():
    from types import SimpleNamespace

    def trial(**kw):
        c = Case("F09", "pull", **kw)
        ts = {
            key: np.linspace(0, 1, len(c.times))
            for key in [
                *convergence.LOCAL,
                *convergence.TRANSFER,
                "sheath_lift_mm",
                "sheath_extension_mm",
                "tendons_max_face_pressure_MPa",
                "pulley_max_face_pressure_MPa",
            ]
        }
        return SimpleNamespace(deck=SimpleNamespace(case=c), row={"input_sha256": str(kw), "threads": 1}, series=ts)

    a, b = trial(dt=0.001), trial(dt=0.0005, steps=200)
    assert convergence.compare_trials(a, b, "time")["transfer"]["ok"]
    assert convergence.compare_trials(a, trial(contact_scale=4.0), "penalty")["transfer"]["ok"]
    with pytest.raises(ValueError):
        convergence.compare_trials(a, trial(level=1, contact_scale=4.0), "penalty")
    b.series["pulley_area_mm2"][100] = 0.2
    assert not convergence.compare_trials(a, b, "time")["distribution"]["ok"]
    with pytest.raises(ValueError):
        convergence.compare_trials(a, trial(level=1, pull_n=0.2), "mesh")
    b.row["libraries"] = {"libfebioxml.so": "different"}
    with pytest.raises(ValueError, match="libraries"):
        convergence.compare_trials(a, b, "time")


def test_pressure_comparison_preserves_absent_contact():
    out = convergence.difference([None, 1.0, 2.0], [0.01, 1.0, 2.0], 0.05, 0.0)
    assert out["unmatched"] == 1 and out["samples"] == 2
    assert not convergence.difference([None], [None], 0.05, 0.0)["ok"]


def test_cross_machine_comparison_detects_time_shift_with_the_same_peak():
    a = {"force": [0, 1, 0, 0], "pressure": [None, 0.1, None, None]}
    b = {"force": [0, 0, 1, 0], "pressure": [0.0, 0.1, None, None]}
    errors = jobs.history_difference(a, b)
    assert errors["force"]["failed_steps"] == [1, 2]
    assert errors["pressure"]["unmatched"] == 1 and errors["pressure"]["failed_steps"] == [0]
    assert not any(item["failed_steps"] for item in jobs.history_difference(a, a).values())


def test_overlay_summaries_keep_distinct_timesteps_on_the_same_mesh():
    inputs = [
        dict(id="F09-pull-4", input_sha256=k, solid=dict(input_sha256="ref" + k, series={})) for k in ("step1", "step2")
    ]
    comparison = replay.comparison_records(inputs)
    assert len(comparison) == 2
    assert {(v["shell_input_sha256"], v["input_sha256"]) for v in comparison.values()} == {
        ("step1", "refstep1"),
        ("step2", "refstep2"),
    }
    assert all("series" not in v for v in comparison.values())


def test_study_has_matched_conditions_and_explicit_force_path_controls(tmp_path):
    plan = dict(study.plan())
    assert sum(map(len, plan.values())) == 12
    baseline = plan["control"][0]
    assert baseline.level == 1 and baseline.steps == 96
    assert {c.variant for c in plan["control"]} == set(CONTACT_TESTS["F09"])
    for k, cases in plan.items():
        for c in cases:
            assert c.contact_fields == 2
            assert c.contact_scale == baseline.contact_scale
            assert not c.variant.startswith("no-") or k == "control"
            np.testing.assert_array_equal(c.times, baseline.times)
    assert main(["fem", "study", str(tmp_path / "missing"), "--collect-only"]) == 2
    assert main(["fem", "study", str(tmp_path / "invalid"), "--threads", "0"]) == 2
    assert not (tmp_path / "invalid").exists()


def test_extended_study_only_matches_same_physical_conditions_across_representations():
    from dataclasses import replace

    campaign = list(study.plan(extended=True))
    assert len(dict(campaign)) == len(campaign)
    all_cases = [case for _, cases in campaign for case in cases]
    assert len(set(all_cases)) == len(all_cases) == 34
    references = [c for c in all_cases if c.solid_layers]
    assert len(references) == 3 and all(c.solid_layers == 8 for c in references)
    assert all(replace(c, solid_layers=0) in all_cases for c in references)
    assert replace(references[1], solid_layers=0, sheath_layers=8) in all_cases


def test_remote_batch_preflight_verifies_every_trial_before_solving(tmp_path):
    root = tmp_path / "input"
    assert main(["fem", "study", str(root), "--prepare-only"]) == 0
    entries = worker.prepared_batches(root)
    assert sum(len(group) for _, group in entries) == 12
    assert all(not (p / "raw").exists() for _, items in entries for p in items)
    last = entries[-1][1][0]
    (last / "input/model.feb").write_bytes(b"altered")
    with pytest.raises(ValueError, match="invalid input"):
        worker.run_batch(root, "not-called", 2, 100)
    assert not (entries[0][1][0] / "raw").exists()
    jobs.save(root / "study-input.json", {"format": 1, "batches": ["../other"]})
    with pytest.raises(ValueError, match="invalid batch entry"):
        worker.prepared_batches(root)


def test_remote_batch_does_not_overwrite_existing_results(tmp_path):
    p = tmp_path / "one"
    jobs.prepare(p, [Case("F07", "offset")])
    job = worker.prepared_batches(p)[0][1][0]
    (job / "raw").mkdir()
    with pytest.raises(FileExistsError):
        worker.prepared_batches(p)


def test_save_handles_a_transient_windows_sharing_violation(tmp_path, monkeypatch):
    dest = tmp_path / "batch.json"
    original = Path.replace
    calls = []

    def share_once(src, target):
        calls.append(src)
        if len(calls) == 1:
            locked = PermissionError("file is in use")
            locked.winerror = 32
            raise locked
        return original(src, target)

    monkeypatch.setattr(Path, "replace", share_once)
    jobs.save(dest, dict(format=1, jobs=["trial"]))
    assert json.loads(dest.read_text())["jobs"] == ["trial"]
    assert len(calls) == 2 and calls[0] == calls[1]
    assert not list(tmp_path.glob("*.tmp"))


def test_save_preserves_last_complete_report_if_access_is_denied(tmp_path, monkeypatch):
    dest = tmp_path / "report.json"
    jobs.save(dest, {"complete": True})

    def denied(*args):
        raise PermissionError("access denied")

    monkeypatch.setattr(Path, "replace", denied)
    monkeypatch.setattr(jobs.time, "sleep", lambda _: pytest.fail("permanent errors must not be retried"))
    with pytest.raises(PermissionError):
        jobs.save(dest, {"complete": False})
    assert json.loads(dest.read_text()) == {"complete": True}
    assert not list(tmp_path.glob("*.tmp"))


def test_frictionless_motion_cannot_be_replaced_with_a_motionless_control():
    numbers = {"low": 1, "mid": 2, "pull": 3, "high": 4, "softer": 5, "stiffer": 1, "frictionless": 3}
    m = {}
    for group, cases in study.plan():
        for c in cases:
            name = c.variant if group == "control" else group
            m[name] = dict(
                sheath_peak_strain=numbers.get(name, 0) * 0.001,
                tendons_slip_path_mm=0.8,
                pulley_slip_path_mm=0.1,
                tendons_friction_N_mm=0 if name in {"frictionless", "without-tt-friction"} else 0.002,
                pulley_friction_N_mm=0 if name in {"frictionless", "without-ts-friction"} else 0.001,
            )
    assert all(study.compare(m).values())
    m["frictionless"]["tendons_slip_path_mm"] = 0
    m["no-pair"]["sheath_peak_strain"] = 0.003
    m["high"]["sheath_peak_strain"] = 0.001
    checks = study.compare(m)
    assert not checks["frictionless_tendons"]
    assert not checks["requires_both_contacts"]
    assert not checks["increasing_load"]


def test_prepare_combined_suite_keeps_vreg_out_of_noncontact_cases(tmp_path):
    root = tmp_path / "m0m1"
    assert main(["fem", "prepare", "all", "--level", "0", "--vreg", "0.05", "--out", str(root)]) == 0
    for job, c, _ in jobs.batches(root):
        xml = ET.parse(job / "input/model.feb")
        assert bool(xml.findall("Contact/contact/fs_vreg")) == c.contact
