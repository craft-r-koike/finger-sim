"""角度を与えない PIP。荷重経路・変位からの復元・検査器の陰性対照。"""

import json
import os
import xml.etree.ElementTree as ET
from dataclasses import replace

import numpy as np
import pytest

from fingersim.cli import main
from fingersim.fem import jobs
from fingersim.fem.model import make_deck
from fingersim.fem.pip.drive import DriveCase, measured_angles
from fingersim.fem.pip.drive_study import comparison
from fingersim.fem.pip.geometry import bones, rotate
from fingersim.fem.pip.model import PipCase


@pytest.fixture(scope="module")
def model():
    deck = make_deck(DriveCase())
    return deck, ET.fromstring(deck.xml())


def test_only_the_two_proximal_load_paths_can_drive_the_hinge(model):
    d, root = model
    assert d.angles is None
    assert root.findtext("Control/analysis") == "DYNAMIC"
    assert root.find("Rigid/rigid_bc[@type='rigid_rotation']") is None
    fixed = {int(b.findtext("rb")): b for b in root.findall("Rigid/rigid_bc")}
    grip = int(root.find("Material/material[@name='carriage']").get("id"))
    assert fixed.keys() == {*d.rb.values(), grip}
    assert {k for k in "xyzuvw" if fixed[grip].findtext(f"R{k}_dof") != "1"} == {"x"}
    for name, free in (("p1", ""), ("p2", "v")):
        bc = fixed[d.rb[name]]
        assert bc.get("type") == "rigid_fixed"
        assert {k for k in "xyzuvw" if bc.findtext(f"R{k}_dof") != "1"} == set(free)
    # 両側とも同一 P2 に結合。A3 の支持も角度に依存する変位履歴を持たない。
    sets = {s.get("name"): set(map(int, s.text.split(","))) for s in root.findall("Mesh/NodeSet")}
    anchors = {int(b.findtext("rb")): sets[b.get("node_set")] for b in root.findall("Boundary/bc[@type='rigid']")}
    for key in ("central", "band_radial", "band_ulnar", "fdp", "fds_radial", "fds_ulnar"):
        assert set(d.sheets[key].nodes[:, :, -1].flat) <= anchors[d.rb["p2"]]
    assert set(d.sheets["a3"].nodes[:, [0, -1], :].flat) <= anchors[d.rb["p1"]]
    for bc in root.findall("Boundary/bc"):
        if bc.get("type") != "rigid":
            assert bc.findtext("dof") in ("y", "z") and float(bc.findtext("value")) == 0
    assert len(root.findall("Rigid/rigid_connector")) == 1
    assert root.find("Rigid/rigid_connector").get("type") == "rigid angular damper"
    loads = root.findall("Rigid/rigid_load")
    assert len(loads) == 1 and loads[0].findtext("dof") == "Rx"
    assert int(loads[0].findtext("rb")) == grip
    existing = {"p1_dorsal", "p2_dorsal", "fds_radial_fdp", "fds_ulnar_fdp", "fds_p2", "fdp_a3"}
    assert set(make_deck(DriveCase(supports="none")).contacts) == existing
    assert set(d.contacts) == existing | {
        "plate_p1",
        "plate_p2",
        "plate_fds",
        "collateral_p1",
        "collateral_p2",
        "collateral_retinaculum",
    }
    assert make_deck(PipCase()).rigid.find("rigid_bc[@type='rigid_rotation']") is not None


def test_xml_resultant_force_per_tendon_and_common_extensor(model):
    d, root = model
    sets = {s.get("name"): set(map(int, s.text.split(","))) for s in root.findall("Mesh/NodeSet")}
    curves = {
        line.get("id"): np.array([list(map(float, pt.text.split(","))) for pt in line.findall("points/pt")])
        for line in root.findall("LoadData/load_controller")
    }
    for key, channel in (("fdp", 0), ("fds_radial", 1), ("fds_ulnar", 1)):
        nodes = set(d.sheets[key].nodes[:, :, 0].flat)
        actual = np.zeros(len(d.times))
        for force in root.findall("Loads/nodal_load"):
            targets = sets[force.get("node_set")]
            if not targets & nodes:
                continue
            assert targets <= nodes
            value = force.find("value")
            x, y, z = map(float, value.text.split(","))
            assert y == z == 0
            t, f = curves[value.get("lc")].T
            np.testing.assert_array_equal(t, d.times)
            actual -= x * len(targets) * f
        np.testing.assert_allclose(actual, d.drive.loads[:, channel], atol=1e-14)
    value = root.find("Rigid/rigid_load/value")
    np.testing.assert_array_equal(-float(value.text) * curves[value.get("lc")][:, 1], d.drive.loads[:, 2])


def test_rotation_is_measured_from_all_bone_nodes():
    p = bones()[1].vertices
    angles = np.array([0, 3.7, 23.41, 9.2, -0.3, 1.11])
    u = rotate(p, angles[:, None]) - p
    np.testing.assert_allclose(measured_angles(p, u.astype("f4")), angles, atol=1e-6)
    with pytest.raises(ValueError):
        measured_angles(p, -p[None])


def test_controls_are_matched_and_do_not_prescribe_a_return():
    c = DriveCase()
    relax = replace(c, variant="relax")
    rest = replace(c, variant="unloaded")
    assert len({c.key, relax.key, rest.key}) == 3
    assert not rest.loads.any()
    np.testing.assert_array_equal(c.loads[:, :2], relax.loads[:, :2])
    np.testing.assert_array_equal(c.loads[:33], relax.loads[:33])
    assert c.loads[-1, 2] > relax.loads[-1, 2] > 0
    t = np.linspace(0, 1, 6)
    cycle = np.array([0, 2, 5, 8, 6, 1])
    same = np.array([0, 2, 5, 9, 9, 8])
    idle = t * 0
    assert comparison(t, cycle, same, idle)["ok"]
    assert not comparison(t, same, same, idle)["ok"]
    assert not comparison(t, cycle, cycle, idle)["ok"]
    assert not comparison(t, cycle, same, t)["ok"]
    assert not comparison(t, cycle, same + 1, idle)["ok"]


@pytest.mark.parametrize(
    "options",
    [
        {"extensor": -1},
        {"damping": float("inf")},
        {"flexor": float("nan")},
        {"duration": 0},
        {"steps": True},
        {"variant": "custom"},
    ],
)
def test_invalid_drive(options):
    with pytest.raises(ValueError):
        DriveCase(**options)


def test_csv_loads_round_trip_and_overwrite_protection(tmp_path):
    source = tmp_path / "force.csv"
    source.write_text("time_s,fdp_N,fds_each_N,extensor_N\n0,0,0,0\n0.05,0.4,0,0.2\n0.1,0,0,0.5\n", "utf8")
    path = tmp_path / "test"
    args = ["fem", "pip-drive", str(path), "--steps", "20", "--profile", str(source), "--prepare-only"]
    assert main(args) == 0
    job, case, _ = next(jobs.batches(path))
    assert case.variant == "custom"
    np.testing.assert_allclose(case.loads[[5, 10, -1]], [[0.2, 0, 0.1], [0.4, 0, 0.2], [0, 0, 0.5]])
    original = (job / "input/model.feb").read_bytes()
    assert original == make_deck(case).xml()
    assert main(args) != 0
    assert original == (job / "input/model.feb").read_bytes()
    with pytest.raises(ValueError):
        DriveCase.from_csv(source, steps=11)
    source.write_text("time_s,angle_deg\n0,0\n1,90\n", "utf8")
    with pytest.raises(ValueError):
        DriveCase.from_csv(source)


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("FEBIO4_CONTACT"), reason="requires FEBio 4.13 contact R5")
def test_real_free_cycle_and_controls(tmp_path):
    directory = tmp_path / "drive"
    assert main(["fem", "pip-drive", str(directory), "--compare", "--threads", "4"]) == 0
    report = json.loads((directory / "analysis/summary.json").read_bytes())
    assert report["comparison"]["ok"] and len(report["jobs"]) == 3
    assert all(j["status"] == "completed" for j in report["jobs"])
    assert report["jobs"][0]["metrics"]["peak_double_contact_nodes"] > 0
    assert report["jobs"][0]["metrics"]["a3_peak_extension_mm"] > 0
    assert (directory / "analysis/motion.csv").is_file()
    html = (directory / "analysis/drive.html").read_text("utf8")
    assert "<!-- DATA -->" not in html and "<script src=" not in html
