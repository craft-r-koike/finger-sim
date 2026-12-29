"""FDP と、浅指屈筋腱・総指伸筋の共通端の荷重だけで生じた広域屈伸の検査。"""

import xml.etree.ElementTree as ET
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from fingersim.fem.pip.wide import WideCase, WideDeck
from fingersim.fem.pip.wide_study import corner_minimum, diagnostic_cutoff, excursion


@pytest.mark.parametrize("profile", ("branch", "full"))
def test_tendon_inputs_do_not_drive_joints_or_branches(profile):
    if profile == "full":
        pytest.importorskip("igl")
    d = WideDeck(WideCase(sheath=profile))
    root = ET.fromstring(d.xml())
    assert all(s.solid and s.nodes.shape[0] == 3 and s.h > 0 for s in d.sheets.values())
    assert all(e.get("type") == "hex8" for e in root.findall("Mesh/Elements") if e.get("name") in d.sheets)
    nodes = {n.get("name"): set(map(int, n.text.split(","))) for n in root.findall("Mesh/NodeSet")}
    by_end = {k: set(d.sheets[k].nodes[:, :, 0].flat) for k in ("fds", "fdp")}
    seen = set()
    inputs = {k: np.zeros_like(d.times) for k in by_end}
    for item in root.find("Loads"):
        assert item.get("type") == "nodal_force"
        points = nodes[item.get("node_set")]
        [name] = [k for k, v in by_end.items() if points <= v]
        seen.update(points)
        value = item.find("value")
        x, y, z = np.fromstring(value.text, sep=",")
        assert y == z == 0 and x < 0
        curve = root.findall(f"LoadData/load_controller[@id='{value.get('lc')}']/points/pt")
        load = np.array([p.text.split(",") for p in curve], float)
        inputs[name] -= len(points) * x * load[:, 1]
    assert seen == by_end["fds"] | by_end["fdp"]
    np.testing.assert_allclose(inputs["fdp"], d.case.loads[:, 0])
    np.testing.assert_allclose(inputs["fds"], 2 * d.case.loads[:, 1])
    [rigid] = root.findall("Rigid/rigid_load")
    assert rigid.get("type") == "rigid_force" and rigid.findtext("dof") == "Rx"
    assert rigid.findtext("rb") == root.find("Material/material[@name='carriage']").get("id")
    for bc in root.findall("Rigid/rigid_bc"):
        assert bc.get("type") == "rigid_fixed"
        if int(bc.findtext("rb")) in (d.rb["p2"], d.rb["p3"]):
            assert bc.find("Rv_dof") is None
    for bc in root.find("Boundary"):
        if bc.get("type") == "prescribed displacement":
            assert bc.findtext("dof") in ("y", "z") and float(bc.findtext("value")) == 0
        elif bc.get("type") == "zero displacement":
            assert bc.find("x_dof") is None
        else:
            assert bc.get("type") == "rigid"
    for tendon, branches in (("edc", ["central", "band_radial", "band_ulnar"]), ("fds", ["fds_radial", "fds_ulnar"])):
        base = set(d.sheets[tendon].nodes[:, :, -1].flat)
        for k in branches:
            ids = set(d.sheets[k].nodes[:, :, 0].flat)
            assert ids <= base and ids.isdisjoint(seen)
            assert corner_minimum(d.sheets[k].reference[None])[0] > 0


def test_minus_ten_must_be_reached_after_flexion():
    times = np.arange(6.0)

    def assess(angles):
        return excursion(np.array(angles), times, require_crossing=True)

    assert not assess([0, -11, 80, 2, -9.99, -9.99])["ok"]
    assert not assess([0, 79.99, 37, 2, -10, -10.5])["ok"]
    assert not assess([0, 85, 1, -14, -11, -10])["ok"]
    assert assess([0, 80, 25, -9.5, -10, -10.2])["first_minus10_s"] == 4
    assert assess([0, 80, 25, -9.5, -10, -10.2])["ok"]


def test_five_percent_is_a_separate_one_sided_goal():
    assess = run_path(str(Path(__file__).parents[1] / "tools/check-ip-goals.py"))["assess"]
    times = np.arange(5.0)
    angles = np.array([0, 76, 60, -8, -9.5])
    assert assess(times, angles, 5)["reached_in_order"]
    assert not assess(times, angles, 0)["reached_in_order"]
    for sequence in ([0, 75.999, 30, 0, -10], [0, 80, 70, -4, -9.499], [0, -11, 76, -4, 0]):
        assert not assess(times, np.array(sequence), 5)["reached_in_order"]
    result = assess(times, np.array([0, 2, 1, -9.6, -10.3]), 5)
    assert result["flexion_reached_s"] is None and result["extension_reached_s"] == 3
    with pytest.raises(ValueError):
        assess(times, angles, 100)


def test_outlet_trial_keeps_flexor_path_and_input():
    pytest.importorskip("igl")
    before, after = (WideDeck(WideCase(sheath="full", sheath_section=k)) for k in ("rounded", "flared"))
    assert before.drive.key != after.drive.key
    np.testing.assert_array_equal(after.drive.loads, before.drive.loads)
    for name in ("fdp", "fds", "fds_radial", "fds_ulnar"):
        np.testing.assert_allclose(before.sheets[name].reference, after.sheets[name].reference, atol=1e-10)
    assert np.all(after.lumen.roof < before.lumen.roof)
    assert after.lumen.roof[-1] == pytest.approx(before.lumen.roof[-1] - 2.38)


def test_pulse_keeps_all_eight_and_changes_only_time_course():
    pytest.importorskip("igl")
    hold, pulse = (WideDeck(WideCase(sheath="full", variant=k)) for k in ("hold", "pulse"))
    assert hold.drive.key != pulse.drive.key
    for key in ("Mesh", "Material", "MeshData", "Boundary", "Rigid", "Contact", "Loads"):
        assert ET.tostring(hold.root.find(key)) == ET.tostring(pulse.root.find(key))
    np.testing.assert_array_equal(hold.drive.loads[:9], pulse.drive.loads[:9])
    assert pulse.drive.loads[18, 0] < hold.drive.loads[18, 0]
    assert pulse.drive.loads[18, 2] > hold.drive.loads[18, 2]
    assert np.all(pulse.pulley_weights.sum((0, 1)) > 0)
    with pytest.raises(ValueError, match="full"):
        WideCase(sheath="branch", variant="pulse")


def test_diagnostic_stops_at_first_inverted_corner():
    d = WideDeck(WideCase(sheath="branch"))
    times = d.times[:3]
    u = np.zeros((3, d.n, 3))
    assert diagnostic_cutoff(d, times, u) == (3, None)
    sheet = d.sheets["fdp"]
    u[1, sheet.nodes[-1, 1, 4] - 1, 2] = -1.0
    n, reason = diagnostic_cutoff(d, times, u)
    assert n == 1 and reason["excluded_states"] == 2
    assert reason["tissue"] == "fdp" and reason["first_inverted_corner_s"] == times[1]
    assert reason["ratio_at_first"] < 0
