"""広域の屈伸で角度を入力に使わず、全厚と全荷重経路を検査する。"""

import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from fingersim.cli import main
from fingersim.fem import jobs
from fingersim.fem.model import make_deck
from fingersim.fem.pip.constitutive import gradients
from fingersim.fem.pip.drive import measured_dip
from fingersim.fem.pip.geometry import bones, dip_origin, rotate
from fingersim.fem.pip.metrics import overlap_limit
from fingersim.fem.pip.restraints import COLLATERALS, PASSIVE, attachment_response
from fingersim.fem.pip.surfaces import surface
from fingersim.fem.pip.wide import WideCase
from fingersim.fem.pip.wide_study import clearance, corner_minimum, excursion, intersections


@pytest.fixture(scope="module")
def deck():
    return make_deck(WideCase())


def test_free_motion_loads(deck):
    root = ET.fromstring(deck.xml())
    assert root.findtext("Control/analysis") == "DYNAMIC"
    rigid = root.find("Rigid")
    assert {b.get("type") for b in rigid} == {
        "rigid_fixed",
        "rigid revolute joint",
        "rigid angular damper",
        "rigid_force",
    }
    grip = root.find("Material/material[@name='carriage']").get("id")
    for b in rigid.findall("rigid_bc"):
        if b.findtext("rb") == grip:
            assert {v.tag for v in b} == {"rb", "Ry_dof", "Rz_dof", "Ru_dof", "Rv_dof", "Rw_dof"}
        elif int(b.findtext("rb")) != deck.rb["p1"]:
            assert b.find("Rv_dof") is None
    [force] = rigid.findall("rigid_load")
    assert force.findtext("rb") == grip and force.findtext("dof") == "Rx"
    assert float(force.findtext("value")) == -1
    lc = force.find("value").get("lc")
    points = root.findall(f"LoadData/load_controller[@id='{lc}']/points/pt")
    np.testing.assert_array_equal(
        np.array([p.text.split(",") for p in points], float).T, [deck.times, deck.case.forces]
    )
    hinge = rigid.find("rigid_connector[@name='DIP']")
    assert {k.tag for k in hinge} == {
        "body_a",
        "body_b",
        "joint_origin",
        "rotation_axis",
        "transverse_axis",
        "laugon",
        "force_penalty",
    }
    assert np.array_equal(np.fromstring(hinge.findtext("joint_origin"), sep=","), deck.dip_axis)
    sets = {g.get("name"): set(map(int, g.text.split(","))) for g in root.findall("Mesh/NodeSet")}
    bound = set()
    for bc in root.find("Boundary"):
        if bc.get("type") == "prescribed displacement":
            assert float(bc.findtext("value")) == 0
            assert bc.findtext("dof") in ("y", "z")
        elif bc.get("type") == "zero displacement":
            assert bc.find("x_dof") is None
        else:
            assert bc.get("type") == "rigid"
            ids = sets[bc.get("node_set")]
            if bc.findtext("rb") == grip:
                assert ids == set(deck.sheets["edc"].nodes[:, :, 0].flat)
            bound.update(ids)
    assert set(deck.sheets["edc"].nodes.flat) & bound == set(deck.sheets["edc"].nodes[:, :, 0].flat)
    loaded = set()
    for load in root.find("Loads"):
        assert load.get("type") == "nodal_force"
        loaded.update(sets[load.get("node_set")])
    tendons = ["fdp", "fds_radial", "fds_ulnar"]
    assert loaded == set.union(*(set(deck.sheets[k].nodes[:, :, 0].flat) for k in tendons))
    assert not deck.case.loads[0].any() and (deck.case.loads >= 0).all()


def test_solid_volumes_and_attachments(deck):
    xyz = np.vstack([part[0] for part in deck.pieces.values()])
    assert len(deck.sheets) == 21 and set(deck.pairs) == set(deck.contacts)
    for k, s in deck.sheets.items():
        group = deck.mesh.find(f"Elements[@name='{k}']")
        conn = np.array([e.text.split(",") for e in group], int)
        assert group.get("type") == "hex8"
        assert s.nodes.shape[0] == 3 and s.h > 0
        assert gradients(xyz[conn - 1])[1].min() > 0
        np.testing.assert_allclose(xyz[s.nodes - 1], s.reference, atol=1e-10)
    edc = deck.sheets["edc"].nodes
    for name in ("central", "band_radial", "band_ulnar"):
        part = deck.sheets[name].nodes
        assert set(part.flat) & set(edc.flat) == set(part[:, :, 0].flat)
        assert set(part[:, :, 0].flat) <= set(edc[:, :, -1].flat)
    p3 = set(np.concatenate(deck.anchors["p3"]))
    for name in ("terminal", "fdp", "dip_plate", "dip_collateral_radial", "dip_collateral_ulnar"):
        assert set(deck.sheets[name].nodes[:, :, -1].flat) <= p3
    for side in ("radial", "ulnar"):
        band = deck.sheets["band_" + side].nodes
        assert set(deck.sheets["orl_" + side].nodes[:, :, -1].flat) <= set(band.flat)
        assert set(band[:, :, -1].flat) <= set(deck.sheets["terminal"].nodes[:, :, 0].flat)
    assert overlap_limit(deck, "fdp_a3") == pytest.approx(0.05 * min(deck.sheets["fdp"].h, deck.sheets["a3"].h))
    assert overlap_limit(deck, "terminal_p2") == pytest.approx(0.05 * deck.sheets["terminal"].h)


def test_surface_audit(deck):
    pytest.importorskip("igl")
    mesh = {k: surface(v.reference) for k, v in deck.sheets.items()}
    for b in bones(distal=True):
        mesh[b.name] = b.vertices, b.faces, b.vertices
    assert not list(intersections(mesh))
    # 人工的に既存の別組織の内部まで移し、未登録の接触も検出することを確認。
    g = deck.sheets["central"].reference
    assert list(intersections({"a": surface(g), "b": surface(g + [0, 0, 0.1])}))


def test_palmar_restraints_change_only_pip_tissues(deck):
    original = make_deck(replace(deck.case, pip_profile="original"))
    geometry = make_deck(replace(deck.case, pip_profile="geometry"))
    for other in (original, geometry):
        np.testing.assert_array_equal(other.case.loads, deck.case.loads)
        np.testing.assert_array_equal(other.dip_axis, deck.dip_axis)
        for name in deck.sheets.keys() - set(PASSIVE):
            np.testing.assert_array_equal(other.sheets[name].reference, deck.sheets[name].reference)
    for name in PASSIVE:
        new, old = deck.sheets[name], original.sheets[name]
        np.testing.assert_array_equal(new.reference, geometry.sheets[name].reference)
        assert new.reference[:, :, 0, 2].max() < old.reference[:, :, 0, 2].max()
        assert set(new.nodes[:, :, -1].flat) <= set(np.concatenate(deck.anchors["p2"]))
        anchor = new.nodes[:, 1, 0] if name in COLLATERALS else new.nodes[:, [0, -1], 0]
        assert set(new.nodes.flat) & set(np.concatenate(deck.anchors["p1"])) == set(anchor.flat)
    # 形状だけ変更した対照との差は 3 組織の E と ksi に限定。
    xml = ET.fromstring(deck.xml())
    control = ET.fromstring(geometry.xml())
    for name in PASSIVE:
        for param in ("E", "ksi"):
            key = f"Material/material[@name='{name}']/solid/{param}"
            before, after = control.find(key), xml.find(key)
            assert float(before.text) < float(after.text)
            after.text = before.text
    assert ET.tostring(xml) == ET.tostring(control)
    with pytest.raises(ValueError):
        replace(deck.case, pip_profile="unknown")


def test_dip_plate_does_not_change_pip_or_loads(deck):
    other = make_deck(replace(deck.case, dip_plate="original"))
    np.testing.assert_array_equal(other.case.loads, deck.case.loads)
    for name, sheet in deck.sheets.items():
        baseline = other.sheets[name].reference
        if name == "dip_plate":
            assert sheet.reference[-1, 0, 0, 2] < baseline[-1, 0, 0, 2]
            np.testing.assert_array_equal(sheet.reference[:, :, -1], baseline[:, :, -1])
        else:
            np.testing.assert_array_equal(sheet.reference, baseline)
    with pytest.raises(ValueError):
        replace(deck.case, dip_plate="unknown")


def test_axis_reconstruction_and_bone_clearance(deck):
    pytest.importorskip("igl")
    _, m, p = bones(distal=True)
    axis = deck.dip_axis
    pip = np.array([0.0, 31.0, 62.0, 87.0, -12.0])
    dip = np.array([0.0, 41.0, 68.0, 82.0, -13.0])
    center = rotate(axis, pip)
    points = rotate(p.vertices - axis, (pip + dip)[:, None]) + center[:, None]
    result, measured, error = measured_dip(p.vertices, points - p.vertices, pip, axis=axis)
    np.testing.assert_allclose(result, dip, atol=1e-10)
    np.testing.assert_allclose(measured, center, atol=1e-10)
    assert max(error) < 1e-10

    def gap(origin, angle):
        v = rotate(p.vertices - origin, angle) + origin
        return clearance((m.vertices, m.faces, None), (v, p.faces, None))

    assert gap(dip_origin(), 80) <= 0
    assert min(gap(axis, a) for a in [-15, 0, 45, 80, 90]) > 0


def test_independent_excursions():
    t = np.arange(5.0)
    assert excursion(np.array([0, 80, 72, 20, -10]), t)["ok"]
    assert excursion(np.array([0, 68, 86, -12, -9]), t)["ok"]
    short = excursion(np.array([0, 80, 72, -9.8, -8]), t)
    assert short["ok"] and short["first_minus10_s"] is None
    assert short["extension_s"] == short["first_in_band_s"] == 3 and short["final_s"] == 4
    crossing = excursion(np.array([0, -12, 86, -9, -11]), t)
    assert crossing["first_80_s"] == 2 and crossing["first_minus10_s"] == 4
    assert crossing["first_in_band_s"] == 3
    for angles in [
        [0, 79.999, 72, 8, -10],
        [0, -11, 85, 35, -7.999],
        [0, 80, 70, -9, 0],
        [0, 80, -10, -12.001, -10],
        [0, 80, 20, -10, -25],
    ]:
        assert not excursion(np.array(angles), t)["ok"]


def test_a_folded_corner_can_pass_the_eight_integration_points():
    from fingersim.fem.contact_metrics import jacobian_minimum
    from fingersim.fem.solid import Solid

    z, y, x = np.indices((2, 2, 2), dtype=float)
    ref = np.stack((x, y, z), -1)
    grid = np.stack((ref, ref))
    grid[1, 1, 1, 1, 2] = -0.1
    assert min(jacobian_minimum(Solid(grid, None).layers[0])) > 0
    np.testing.assert_allclose(corner_minimum(grid), [1.0, -0.1])
    bounds = run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-ip-volume.py"))
    np.testing.assert_allclose(bounds["lower_bound"](grid), [1.0, -0.1])
    # 二次式の中央の Bernstein 係数は負でも、細分すると全域で正と分かる例。
    coeff = np.ones((3, 3, 3, 2))
    coeff[1, :, :, 0] = -0.5
    coeff[1, :, :, 1] = -1.5
    np.testing.assert_allclose(bounds["subdivided_bound"](coeff), [0.25, -0.25])


def test_oblique_proximal_fibres_can_turn(deck):
    fixed = set(np.concatenate(deck.anchors["p1"]))
    for side in ("radial", "ulnar"):
        edge = deck.sheets["orl_" + side].nodes[:, :, 0]
        assert set(edge.flat) & fixed == set(edge[:, 1])
        assert not set(edge[:, [0, -1]].flat) & fixed


def test_junction_force_includes_matrix_compression(deck):
    # 側索近位の直線部に一様な長軸変形を与えた材料検算。A₀ Pxx と照合する。
    name = "band_radial"
    band = deck.sheets[name]
    domain = list(deck.pieces).index(name) + 1
    stretch = np.array([1.0, 1.02, 0.98])
    u = np.zeros((len(stretch), deck.n, 3))
    u[:, band.nodes[:, :, 1] - 1, 0] = (stretch - 1)[:, None, None]
    elements = int(np.prod(np.array(band.nodes.shape) - 1))
    fields = {("displacement", 0): u, ("element strain energy", domain): np.zeros((len(u), elements, 1))}
    force, *_ = attachment_response(deck, fields, name, proximal=True)
    mu = 6.0 / 2.6
    lam = mu * 2 * 0.3 / (1 - 2 * 0.3)
    q = np.maximum(stretch**2 - 1, 0)
    stress = mu * (stretch - 1 / stretch) + lam * np.log(stretch) / stretch
    stress += 2 * 144 * q**2 * np.exp(q**3) * stretch
    np.testing.assert_allclose(force[:, 0], 1.8 * 0.60 * stress, atol=1e-12)
    np.testing.assert_allclose(force[:, 1:], 0, atol=1e-12)


def test_wide_cli(tmp_path):
    root = tmp_path / "wide"
    assert main(["fem", "ip-rom", str(root), "--prepare-only"]) == 0
    [(job, case, meta)] = jobs.batches(root)
    assert case == WideCase()
    assert (job / "input/model.feb").read_bytes() == make_deck(case).xml()
    assert meta["units"] == ["N", "mm", "s", "t"]
    path = tmp_path / "geometry"
    assert main(["fem", "ip-rom", str(path), "--prepare-only", "--pip-profile", "geometry", "--steps", "300"]) == 0
    [(_, other, _)] = jobs.batches(path)
    assert other == replace(case, pip_profile="geometry", steps=300)


def test_only_one_extensor_input(tmp_path):
    off = tmp_path / "off"
    assert main(["fem", "ip-rom", str(off), "--prepare-only", "--extensor", "0"]) == 0
    [(_, case, meta)] = jobs.batches(off)
    assert set(meta["case"]).isdisjoint({"central", "lateral"})
    assert not case.forces.any()
    np.testing.assert_array_equal(case.loads[:, :2], WideCase().loads[:, :2])
    assert not WideCase(variant="unloaded").loads.any()
    for value in (-1, np.inf, np.nan):
        with pytest.raises(ValueError):
            WideCase(extensor=value)


def test_saved_edc_motion_and_controls():
    folder = Path(__file__).resolve().parents[1] / "docs/fem/measurements/ip-edc"
    summary = json.loads((folder / "summary.json").read_text("utf8"))
    case = WideCase(
        steps=150, duration=0.45, pip_profile="original", dip_plate="original", variant="release", extensor=2.9
    )
    assert summary["id"] == case.key and summary["status"] == "completed"
    assert summary["motion_csv_sha256"] == hashlib.sha256((folder / "motion.csv").read_bytes()).hexdigest()
    bounds = json.loads((folder / "volume-bounds.json").read_text("utf8"))
    assert bounds["positive"] and bounds["tested"] == bounds["states"] * summary["metrics"]["soft_elements"]
    x = np.genfromtxt(folder / "motion.csv", delimiter=",", names=True)
    t = x["time_s"]
    assert len(t) == bounds["states"] and np.all(np.diff(t) > 0)
    for joint in ("pip", "dip"):
        # 旧記録は −10° を通過すれば合格。新しい終域の判定では過伸展を棄却。
        result = excursion(x[joint + "_deg"], t)
        archived = summary["checks"][joint]
        assert archived["ok"] and not result["ok"]
        assert all(result[k] == v for k, v in archived.items() if k != "ok")
    assert hashlib.sha256(make_deck(case).xml()).hexdigest() == summary["input_sha256"]
    inputs = ("fdp_input_N", "fds_each_input_N", "edc_input_N")
    for name, curve in zip(inputs, case.loads.T, strict=True):
        np.testing.assert_allclose(x[name], np.interp(t, case.times, curve), atol=1e-12, rtol=0)
    central, lateral = x["central_junction_N"], x["lateral_junction_N"]
    np.testing.assert_allclose(lateral, x["band_radial_junction_N"] + x["band_ulnar_junction_N"])
    residual = central + lateral + x["edc_contact_x_N"] - x["edc_inertia_x_N"] - x["edc_input_N"]
    np.testing.assert_allclose(residual, x["edc_balance_N"], atol=1e-12)
    assert max(abs(residual)) < 1e-4
    held = x["edc_input_N"] == case.extensor
    assert np.ptp(central[held]) > 1 and np.ptp(lateral[held]) > 1
    assert np.any(central[held] > 0) and np.any(lateral[held] > 0)

    # 細分時刻は各試行で異なるため、比較は共通の必須時刻で行う。
    def mandatory(data):
        values = data[np.searchsorted(data["time_s"], case.times)]
        np.testing.assert_array_equal(values["time_s"], case.times)
        return values

    ref = mandatory(x)
    stiff = mandatory(np.genfromtxt(folder / "stiffer.csv", delimiter=",", names=True))
    off = mandatory(np.genfromtxt(folder / "no-edc.csv", delimiter=",", names=True))
    for name in inputs:
        np.testing.assert_array_equal(ref[name], stiff[name])
        np.testing.assert_array_equal(off[name], 0 if name == "edc_input_N" else ref[name])
    assert abs(stiff["lateral_junction_N"] - ref["lateral_junction_N"]).max() > 1e-3
    assert min(off["pip_deg"][-1], off["dip_deg"][-1]) > 0


def test_palmar_reference_and_matched_controls():
    folder = Path(__file__).resolve().parents[1] / "docs/fem/measurements/ip-palmar"
    summary = json.loads((folder / "summary.json").read_text("utf8"))
    controls = json.loads((folder / "controls.json").read_text("utf8"))
    bounds = json.loads((folder / "volume-bounds.json").read_text("utf8"))
    case = WideCase()
    assert summary["case"] == controls["reference"]["case"]
    assert summary["status"] == "completed" and not summary["violations"]
    assert summary["id"] == case.key and summary["checks"]["redistribution"]["ok"]
    samples = {}
    for name, row in controls.items():
        path = folder / ("motion.csv" if name == "reference" else name + ".csv")
        trial = WideCase(**row["case"])
        assert trial.key == row["id"]
        assert hashlib.sha256(make_deck(trial).xml()).hexdigest() == row["input_sha256"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["motion_csv_sha256"]
        x = np.genfromtxt(path, names=True, delimiter=",")
        t = x["time_s"]
        assert len(t) == row["states"] and np.all(np.diff(t) > 0)
        for joint in ("pip", "dip"):
            assert excursion(x[joint + "_deg"], t) == row["checks"][joint]
        samples[name] = x[np.searchsorted(t, trial.times)]
        np.testing.assert_array_equal(samples[name]["time_s"], trial.times)
        for key, f in zip(("fdp", "fds_each", "edc"), case.loads.T, strict=True):
            # 対照と共通の基本時刻で、両屈筋・総指伸筋の荷重も一致すること。
            y = 0 if name == "no-edc" and key == "edc" else np.interp(t, case.times, f)
            np.testing.assert_allclose(x[key + "_input_N"], y, atol=1e-12, rtol=0)
        if name != "reference":
            continue
        assert summary["motion_csv_sha256"] == row["motion_csv_sha256"]
        assert bounds["positive"] and bounds["states"] == len(t)
        assert bounds["tested"] == len(t) * summary["metrics"]["soft_elements"]
        for joint in ("pip", "dip"):
            result = row["checks"][joint]
            assert result["ok"] and result == summary["checks"][joint]
        assert np.any((x["pip_deg"] >= 80) & (x["dip_deg"] >= 80))
        for key in ("p1_p2_clearance_mm", "p2_p3_clearance_mm", "minimum_volume_ratio"):
            assert np.min(x[key]) > 0
        residual = sum(x[k + "_junction_N"] for k in ("central", "band_radial", "band_ulnar"))
        residual += x["edc_contact_x_N"] - x["edc_inertia_x_N"] - x["edc_input_N"]
        np.testing.assert_allclose(residual, x["edc_balance_N"], atol=1e-12)
        assert max(abs(residual)) < 1e-4
        for joint, plate in (("pip", "volar_plate"), ("dip", "dip_plate")):
            moment = x[joint + "_support_moment_N_mm"]
            np.testing.assert_allclose(moment, x[plate + "_moment_N_mm"] + x[joint + "_collaterals_moment_N_mm"])
            assert moment[-1] > abs(moment[np.argmax(x[joint + "_deg"])])
        combined = sum(x[k + "_moment_N_mm"] for k in COLLATERALS)
        np.testing.assert_allclose(combined, x["pip_collaterals_moment_N_mm"])
        # 伸展終盤に両方の組織が弾性エネルギーを蓄え、屈曲方向に抵抗する。
        for tissue in PASSIVE:
            assert x[tissue + "_energy_N_mm"][-1] > 0
            assert x[tissue + "_moment_N_mm"][-1] > 0

    # 旧支持条件が骨干渉を起こす前の同時刻で比較。個別荷重を使った試験は含めない。
    old = samples["prevhold"]
    new = samples["piponly"]
    i = int(np.argmin(abs(old["time_s"] - 0.435)))
    assert np.all(old["p1_p2_clearance_mm"][: i + 1] > 0)
    assert new["pip_deg"][i] > old["pip_deg"][i]
    assert new["pip_support_moment_N_mm"][i] > old["pip_support_moment_N_mm"][i]
    assert controls["prevhold"]["status"] == "rejected"
    assert controls["piponly"]["status"] == "completed"
    # 600 ms に延長した保持試験では、DIP の掌側板だけを戻すと過伸展する。
    assert controls["dip-original"]["violations"] == ["dip"]
    assert samples["dip-original"]["dip_deg"][-1] < -12
    assert min(samples["no-edc"]["pip_deg"][-1], samples["no-edc"]["dip_deg"][-1]) > 0
    assert controls["no-edc"]["status"] == "rejected"
    for joint in ("pip", "dip"):
        assert summary["checks"][joint]["tail_range_deg"] < 0.01
