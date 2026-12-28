"""PIP・DIP はどちらも自由。力の経路と、保存変位からの相対角の検算。"""

import csv
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fingersim.cli import main
from fingersim.fem import jobs
from fingersim.fem.model import make_deck
from fingersim.fem.pip.constitutive import gradients
from fingersim.fem.pip.distal import reference_clearance
from fingersim.fem.pip.drive import DriveCase, measured_dip
from fingersim.fem.pip.drive_study import coupled_comparison, drive_batch, drive_cases
from fingersim.fem.pip.geometry import bones, dip_origin, rotate
from fingersim.fem.pip.ip_restraints import LOCAL
from fingersim.fem.pip.mechanics import bone_displacement

DOCS = Path(__file__).resolve().parents[1] / "docs/fem"


@pytest.fixture(scope="module", params=["none", "all"])
def model(request):
    d = make_deck(DriveCase(dip=True, dip_supports=request.param))
    return d, ET.fromstring(d.xml())


def test_two_free_axes_and_only_tendon_forces(model):
    d, root = model
    assert d.angles is None
    assert root.findtext("Control/analysis") == "DYNAMIC"
    constraints = root.findall("Rigid/rigid_bc")
    assert all(x.get("type") == "rigid_fixed" for x in constraints)
    fixed = {int(x.findtext("rb")): x for x in constraints}
    for name, free in (("p1", ""), ("p2", "v"), ("p3", "xzv")):
        bc = fixed[d.rb[name]]
        assert {a for a in "xyzuvw" if bc.findtext(f"R{a}_dof") != "1"} == set(free)
    connectors = root.findall("Rigid/rigid_connector")
    assert sorted(x.get("type") for x in connectors) == ["rigid angular damper"] * 2 + ["rigid revolute joint"]
    joint = root.find("Rigid/rigid_connector[@type='rigid revolute joint']")
    assert int(joint.findtext("body_a")) == d.rb["p2"]
    assert int(joint.findtext("body_b")) == d.rb["p3"]
    np.testing.assert_array_equal(np.fromstring(joint.findtext("joint_origin"), sep=","), dip_origin())
    assert joint.findtext("rotation_axis") == "0,1,0"
    assert all(joint.find(k) is None for k in ("rotation", "prescribed_rotation", "moment", "torsion_stiffness"))
    grip = root.find("Material/material[@name='carriage']").get("id")
    loads = root.findall("Rigid/rigid_load")
    assert len(loads) == 1 and loads[0].findtext("rb") == grip and loads[0].findtext("dof") == "Rx"
    assert root.find("Constraints") is None
    for bc in root.findall("Boundary/bc"):
        if bc.get("type") != "rigid":
            assert float(bc.findtext("value")) == 0 and bc.findtext("dof") in ("y", "z")
    sets = {s.get("name"): set(map(int, s.text.split(","))) for s in root.findall("Mesh/NodeSet")}
    proximal = set()
    for k in ("fdp", "fds_radial", "fds_ulnar"):
        proximal.update(d.sheets[k].nodes[:, :, 0].flat)
    assert set.union(*(sets[item.get("node_set")] for item in root.find("Loads"))) == proximal


def test_continuous_tendons_and_anatomical_stops(model):
    d, root = model
    p1, p2, p3 = bones(distal=True)
    assert p3.vertices.shape == (661, 3) and p3.faces.shape == (1318, 3)
    assert not p3.vertices.flags.writeable and not p3.faces.flags.writeable
    assert np.ptp(p3.vertices[:, 0]) == pytest.approx(17.44, abs=0.01)
    assert p1.vertices[:, 0].max() < dip_origin()[0] < p2.vertices[:, 0].max() < p3.vertices[:, 0].mean()
    assert {"terminal_p3", "fdp_p2", "fdp_p3", "p2_dorsal"} <= d.contacts.keys()
    sets = {s.get("name"): set(map(int, s.text.split(","))) for s in root.findall("Mesh/NodeSet")}
    attached = {int(b.findtext("rb")): sets[b.get("node_set")] for b in root.findall("Boundary/bc[@type='rigid']")}
    distal = attached[d.rb["p3"]]
    s = d.sheets
    stops = ["terminal", "fdp"]
    if d.drive.distal_supports == "all":
        stops.extend(LOCAL)
    assert distal == set.union(*(set(s[k].nodes[:, :, -1].flat) for k in stops))
    assert not distal.intersection(attached[d.rb["p2"]])
    for name in ("fds_radial", "fds_ulnar", "central"):
        assert set(s[name].nodes[:, :, -1].flat) <= attached[d.rb["p2"]]
    for name, layer, dorsal in (("fdp", -1, False), ("terminal", 0, True)):
        assert not set(s[name].nodes.flat) & attached[d.rb["p2"]]
        x, y, z = s[name].reference[layer, :, -1].T
        np.testing.assert_allclose(z - p3.surface(x, y, dorsal=dorsal), 0.07 if dorsal else -0.07, atol=1e-9)
        assert np.all(z > 0 if dorsal else z < 0)
        assert s[name].reference[..., 0].min() < dip_origin()[0] < x.min()
    # 重ねて描くだけの接続や両側索の仮固定では力が届かない。
    seam = np.concatenate(
        [s["band_ulnar"].nodes[:, :, -1], s["triangle"].nodes[:, 1:-1, -1], s["band_radial"].nodes[:, :, -1]],
        axis=1,
    )
    np.testing.assert_array_equal(s["terminal"].nodes[:, :, 0], seam)
    for k in ("band_radial", "band_ulnar", "triangle"):
        assert not set(s[k].nodes.flat) & (attached[d.rb["p2"]] | distal)
        assert np.all(s[k].reference[-1, :, -1, 0] > 19)
    ref = np.concatenate([part[0] for part in d.pieces.values()])
    for k in ("terminal", "band_radial", "band_ulnar", "triangle", "fdp"):
        block = root.find(f"Mesh/Elements[@name='{k}']")
        conn = np.array([e.text.split(",") for e in block], dtype=int) - 1
        np.testing.assert_allclose(ref[s[k].nodes - 1], s[k].reference, atol=1e-10)
        assert block.get("type") == "hex8" and gradients(ref[conn])[1].min() > 0


def test_dip_rotation_ignores_common_rotation_and_measures_axis_drift():
    p = bones(distal=True)[2].vertices
    a = np.array([0, 12, 32, 64, 80, 67, 30, -2])
    b = np.array([0, 0, -5, 20, 43, 19, 0, 8])
    origin = dip_origin()
    pivot = rotate(origin, a)
    pivot[4] += [0.2, 0, -0.4]
    displacement = pivot[:, None] + rotate(p - origin, (a + b)[:, None]) - p
    actual, fitted, gap = measured_dip(p, displacement.astype("f4"), a)
    np.testing.assert_allclose(actual, b, atol=2e-6)
    np.testing.assert_allclose(fitted, pivot, atol=1e-6)
    np.testing.assert_allclose(gap, [0, 0, 0, 0, np.sqrt(0.2), 0, 0, 0], atol=1e-6)
    deck = make_deck(DriveCase(dip=True))
    deck.angles, deck.dip_angles, deck.dip_centers = a, actual, fitted
    np.testing.assert_allclose(bone_displacement(deck, "p3", p), displacement, atol=1e-6)


def test_contact_free_initial_tendons_and_edge_crossing(model):
    pytest.importorskip("igl")
    d, _ = model
    gaps = reference_clearance(d)
    assert len(gaps) == 10 and min(gaps.values()) > 0.02
    # 骨底の尺側縁に腱の側面を入れる。元のデッキは変更しない。
    bad = make_deck(d.case)
    bad.sheets["fdp"].reference[:, 0, -2, 2] += 0.1
    assert reference_clearance(bad)["fdp_p3"] < 0


def test_comparison_rejects_fixed_coupling_wrong_moment_and_no_return():
    times = np.linspace(0, 1, 6)

    def record(a, b, tension):
        return {
            "pip_angle_deg": np.array(a),
            "dip_angle_deg": np.array(b),
            "terminal_dip_moment_N_mm": -times,
            "fdp_dip_moment_N_mm": times,
            **{k + "_tension_N": times * tension for k in ("band_radial", "band_ulnar", "terminal")},
        }

    cycle = record([0, 2, 6, 8, 4, 1], [0, 1, 4, 6, 5, 2], 1)
    relax = record([0, 2, 6, 9, 8, 7], [0, 1, 4, 7, 7, 6], 0.1)
    rest = record(times * 0, times * 0, 0)
    half = record([0, 1, 4, 6, 4, 1], [0, 0.5, 1, 3, 2, 1], 0.8)
    assert coupled_comparison(times, cycle, relax, rest, half)["ok"]
    for bad in (dict(cycle, terminal_dip_moment_N_mm=times), dict(cycle, dip_angle_deg=relax["dip_angle_deg"])):
        assert not coupled_comparison(times, bad, relax, rest, half)["ok"]
    proportional = [dict(r, dip_angle_deg=0.8 * r["pip_angle_deg"]) for r in (cycle, relax, rest, half)]
    check = coupled_comparison(times, *proportional)
    assert check["pip"]["ok"] and check["dip"]["ok"] and not check["ok"]


def test_drive_load_controls_and_batch_validation(tmp_path):
    base = DriveCase(dip=True)
    assert base.key != replace(base, dip=False).key
    assert base.key != replace(base, dip_damping=0.8).key
    _, relax, unloaded, half = drive_cases(base)
    assert not unloaded.loads.any()
    np.testing.assert_array_equal(base.loads[:, :2], relax.loads[:, :2])
    np.testing.assert_array_equal(base.loads[:33], relax.loads[:33])
    np.testing.assert_array_equal(half.loads, base.loads * [0.5, 1, 1])
    folder = tmp_path / "study"
    cmd = ["fem", "pip-drive", str(folder), "--prepare-only"]
    assert main([*cmd, "--dip-damping", "1"]) != 0
    assert main([*cmd, "--dip", "--compare"]) == 0
    assert [c for _, c, _ in drive_batch(folder)] == drive_cases(base)
    path = folder / "batch.json"
    meta = json.loads(path.read_bytes())
    meta["jobs"].pop()
    path.write_text(json.dumps(meta), "utf8")
    with pytest.raises(ValueError):
        drive_batch(folder)
    profile = DOCS / "fixtures/dip-drive.csv"
    c = DriveCase.from_csv(profile, steps=110, dip=True)
    np.testing.assert_array_equal(c.loads[-1], [0, 0.23, 0.85])
    with pytest.raises(ValueError):
        replace(base, dip_damping=-0.1)
    with pytest.raises(ValueError):
        replace(half, dip=False)


def test_saved_trajectories_recheck_without_febio():
    """自動細分を含む実測ファイルを同じ荷重の時刻で再比較する。"""
    with (DOCS / "measurements/pip-dip/compare.csv").open(encoding="utf8") as fp:
        rows = list(csv.DictReader(fp))
    # この表を取得した版では DIP 支持組織も斜支靱帯もまだない。
    base = DriveCase(dip=True, dip_supports="none")
    paths = []
    for case in drive_cases(base):
        selected = [r for r in rows if r["case_id"] == case.key]
        assert selected and all(r["variant"] == case.variant for r in selected)
        t = np.array([float(r["time_s"]) for r in selected])
        assert np.all(np.diff(t) > 0)
        idx = np.searchsorted(t, case.times)
        np.testing.assert_array_equal(t[idx], case.times)
        signals = {
            k: np.array([float(r[k]) for r in selected]) for k in selected[0] if k.endswith(("_deg", "_N", "_N_mm"))
        }
        for k, load in zip(("fdp_input_N", "fds_each_input_N", "extensor_input_N"), case.loads.T, strict=True):
            np.testing.assert_allclose(signals[k], np.interp(t, case.times, load), atol=1e-12)
        paths.append({k: v[idx] for k, v in signals.items()})
    assert coupled_comparison(base.times, *paths)["ok"]


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("FEBIO4_CONTACT"), reason="requires FEBio 4.13 contact R5")
def test_real_two_joint_motion(tmp_path):
    pytest.importorskip("igl")
    directory = tmp_path / "drive"
    assert main(["fem", "pip-drive", str(directory), "--dip", "--compare", "--threads", "4"]) == 0
    results = directory / "analysis"
    summary = json.loads((results / "summary.json").read_bytes())
    assert summary["ok"] and summary["comparison"]["ok"] and len(summary["jobs"]) == 4
    for job, _, _ in jobs.batches(directory):
        checks = json.loads((job / "results/checks.json").read_bytes())
        for k in ("dip_bones", "dip_axis", "terminal_energy", "fdp_energy", "jacobian", "attachments"):
            assert checks[k]["ok"]
    with (results / "motion.csv").open(encoding="utf8") as f:
        assert {"dip_angle_deg", "pip_angle_deg", "terminal_tension_N"} <= next(csv.DictReader(f)).keys()
    html = (results / "drive.html").read_text("utf8")
    assert '"name":"p3"' in html and '"terminal":{' in html and "<!-- DATA -->" not in html
