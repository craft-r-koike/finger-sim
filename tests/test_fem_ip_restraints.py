"""DIP の受動支持と斜支靱帯の力の経路、FDS だけを緩める荷重対照。"""

import csv
import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fingersim.cli import main
from fingersim.fem import jobs
from fingersim.fem.model import make_deck
from fingersim.fem.pip.constitutive import gradients, material
from fingersim.fem.pip.drive import DriveCase
from fingersim.fem.pip.drive_study import drive_batch, orl_cases, orl_comparison
from fingersim.fem.pip.geometry import dip_origin
from fingersim.fem.pip.ip_restraints import COLLATERALS, LOCAL, ORL, PLATE, inspect_surfaces


@pytest.fixture(scope="module")
def linked():
    return make_deck(DriveCase(dip=True))


def test_local_supports_and_oblique_ligaments_are_deformable_and_passive(linked):
    d = linked
    root = ET.fromstring(d.xml())
    sets = {s.get("name"): set(map(int, s.text.split(","))) for s in root.findall("Mesh/NodeSet")}
    anchors = {int(b.findtext("rb")): sets[b.get("node_set")] for b in root.findall("Boundary/bc[@type='rigid']")}
    p1, p2, p3 = (anchors[d.rb[k]] for k in ("p1", "p2", "p3"))
    fixed = set.union(*anchors.values())
    loads = set.union(*(sets[b.get("node_set")] for b in root.find("Loads")))
    xyz = np.concatenate([part[0] for part in d.pieces.values()])
    for name in (*LOCAL, *ORL):
        sheet = d.sheets[name]
        nodes = sheet.nodes
        assert len(nodes) == 3 and sheet.axis == 2
        assert not set(nodes.flat) & loads
        assert not set(nodes[:, :, 1:-1].flat) & fixed
        block = root.find(f"Mesh/Elements[@name='{name}']")
        conn = np.array([e.text.split(",") for e in block], dtype=int) - 1
        assert block.get("type") == "hex8" and gradients(xyz[conn])[1].min() > 0
        assert material(d.mat.find(f"material[@name='{name}']"))[2][2] > 0
        np.testing.assert_allclose(xyz[nodes - 1], sheet.reference, atol=1e-10)
        if name in LOCAL:
            assert sheet.reference[..., 0].min() < dip_origin()[0] < sheet.reference[..., 0].max()
            assert set(nodes[:, :, -1].flat) <= p3
            assert not set(nodes.flat) & p1
            assert set(nodes[:, [0, -1], 0].flat) <= p2
            if name == PLATE:
                assert sheet.reference[..., 2].max() < dip_origin()[2]
                assert not set(nodes[:, len(nodes[0]) // 2, 0].flat) & p2
            else:
                assert set(nodes[:, :, 0].flat) <= p2
                assert np.all(sheet.reference[..., 1] * (1 if name.endswith("radial") else -1) > 0)
        else:
            assert set(nodes[:, :, 0].flat) <= p1
            assert not set(nodes[:, :, -1].flat) & fixed
            assert not set(nodes.flat) & (p2 | p3)
            assert np.all(sheet.reference[:, :, 0, 2] < 0)
            assert np.all(sheet.reference[:, :, -1, 2] > 0)
            side = name.removeprefix("orl_")
            band = d.sheets["band_" + side]
            assert set(nodes[:, :, -1].flat) == set(nodes.flat) & set(band.nodes.flat)
            assert set(band.nodes[:, :, -1].flat) <= set(d.sheets["terminal"].nodes[:, :, 0].flat)


def test_orl_removal_leaves_bones_other_tissues_and_inputs_intact(linked):
    d = linked
    control = make_deck(replace(d.case, dip_supports="local"))
    assert d.sheets.keys() - control.sheets.keys() == set(ORL)
    for name, sheet in control.sheets.items():
        np.testing.assert_allclose(sheet.reference, d.sheets[name].reference, atol=1e-10, rtol=0)
    for name in control.bone_ids:
        np.testing.assert_array_equal(d.pieces[name][0], control.pieces[name][0])
    np.testing.assert_array_equal(d.case.loads, control.case.loads)
    assert d.case.key != control.case.key
    for config, names in [("plate", (PLATE,)), ("collaterals", COLLATERALS), ("orl", ORL), ("none", ())]:
        model = make_deck(replace(d.case, dip_supports=config))
        assert set(model.sheets).intersection((*ORL, *LOCAL)) == set(names)


def test_surface_checks_reject_intersections(linked):
    pytest.importorskip("igl")
    positions = {k: v.reference[None].copy() for k, v in linked.sheets.items()}

    def inspect():
        checks = {}
        inspect_surfaces(linked, np.zeros((1, linked.n, 3)), positions, checks, {})
        return checks

    initial = inspect()
    assert initial and all(v["ok"] and v["clearance_mm"] > 0 for v in initial.values())
    positions[PLATE][..., 2] += 0.6
    assert not inspect()["dip_plate_p2_surface"]["ok"]


def test_orl_protocol_is_a_matched_two_by_two_experiment(tmp_path):
    path = tmp_path / "trial"
    cmd = ["fem", "pip-drive", str(path), "--prepare-only"]
    for invalid in (
        ["--dip-supports", "local"],
        ["--orl-test", "--steps", "62"],
        ["--orl-test", "--dip-supports", "orl"],
    ):
        assert main(cmd + invalid) != 0
    assert main([*cmd, "--orl-test"]) == 0
    cases = [c for _, c, _ in drive_batch(path)]
    assert cases == orl_cases(DriveCase(dip=True, flexor=0.42, fds=0.32))
    assert len({c.key for c in cases}) == 4
    release, hold, without, fixed = cases
    np.testing.assert_array_equal(release.loads, without.loads)
    np.testing.assert_array_equal(hold.loads, fixed.loads)
    np.testing.assert_array_equal(release.loads[:49], hold.loads[:49])
    np.testing.assert_array_equal(release.loads[:, [0, 2]], hold.loads[:, [0, 2]])
    assert np.all(np.ptp(hold.loads[48:], axis=0) == 0)
    assert release.loads[-1, 1] < hold.loads[-1, 1]
    doc = json.loads((path / "batch.json").read_bytes())
    doc["jobs"][0:2] = doc["jobs"][1::-1]
    (path / "batch.json").write_text(json.dumps(doc), "utf8")
    with pytest.raises(ValueError):
        drive_batch(path)


def test_legacy_two_joint_case_reconstructs_without_new_supports(tmp_path):
    folder = tmp_path / "old"
    case = DriveCase(dip=True, dip_supports="none")
    jobs.prepare(folder, [case])
    job, _, meta = next(jobs.batches(folder))
    del meta["case"]["dip_supports"]
    (job / "case.json").write_text(json.dumps(meta), "utf8")
    restored = next(jobs.batches(folder))[1]
    assert restored == case
    assert (job / "input/model.feb").read_bytes() == make_deck(restored).xml()


def test_orl_gate_rejects_parallel_changes_and_wrong_loads():
    t = np.linspace(0, 1, 11)
    change = np.maximum(t - t[6], 0)
    ramp = np.minimum(t, t[6])

    def outputs(release, linked):
        motion = change if release else 0 * t
        return dict(
            fdp_input_N=ramp,
            fds_each_input_N=ramp - motion,
            extensor_input_N=ramp,
            pip_angle_deg=25 * ramp - 15 * motion,
            dip_angle_deg=20 * ramp - (7 if linked else 2) * motion,
            orl_radial_end_distance_mm=15 + motion,
            orl_ulnar_end_distance_mm=16 + motion,
            orl_tension_N=ramp + motion,
            orl_band_pull_N=ramp + motion,
            terminal_dip_moment_N_mm=-ramp - motion,
        )

    a, b, c, d = (outputs(*p) for p in [(True, True), (False, True), (True, False), (False, False)])
    assert orl_comparison(t, a, b, c, d)["ok"]
    assert not orl_comparison(t, a, b, a, b)["ok"]
    assert not orl_comparison(t, a, b, dict(c, extensor_input_N=2 * ramp), dict(d, extensor_input_N=2 * ramp))["ok"]
    for bad in [
        dict(a, orl_tension_N=ramp),
        dict(a, orl_band_pull_N=ramp),
        dict(a, fdp_input_N=ramp - change),
        dict(a, dip_angle_deg=a["dip_angle_deg"] + 0.1),
        dict(a, terminal_dip_moment_N_mm=-ramp),
    ]:
        assert not orl_comparison(t, bad, b, c, d)["ok"]


def test_saved_orl_controls_verify_without_solver():
    folder = Path(__file__).resolve().parents[1] / "docs/fem/measurements/ip-restraints"
    with (folder / "coupling.csv").open(encoding="utf8") as fp:
        rows = list(csv.DictReader(fp))
    base = DriveCase(dip=True, flexor=0.42, fds=0.32)
    paths = []
    for case in orl_cases(base):
        data = [r for r in rows if r["case_id"] == case.key]
        assert data and all(r["variant"] == case.variant and r["dip_supports"] == case.distal_supports for r in data)
        t = np.array([float(r["time_s"]) for r in data])
        assert np.all(np.diff(t) > 0)
        idx = np.searchsorted(t, case.times)
        np.testing.assert_array_equal(t[idx], case.times)
        for k, load in zip(("fdp_input_N", "fds_each_input_N", "extensor_input_N"), case.loads.T, strict=True):
            np.testing.assert_allclose([float(r[k]) for r in data], np.interp(t, case.times, load), rtol=0, atol=1e-12)
        signals = {
            key: np.array([float(data[i][key]) for i in idx])
            for key, value in data[0].items()
            if value and key.endswith(("_mm", "_N", "_deg"))
        }
        if case.distal_supports == "all":
            for suffix in ("_tension_N", "_band_pull_N"):
                np.testing.assert_allclose(signals["orl" + suffix], sum(signals[k + suffix] for k in ORL))
        else:
            assert "orl_tension_N" not in signals
        paths.append(signals)
    assert orl_comparison(base.times, *paths)["ok"]

    # 伸筋単独で同じ力をかけ、DIP 支持組織だけを取り除いた対照と比較。
    history = {}
    for key in ("all", "orl"):
        with (folder / f"extension-{key}.csv").open(encoding="utf8") as fp:
            history[key] = list(csv.DictReader(fp))
        assert all(row["dip_supports"] == key for row in history[key])
    for column in ("time_s", "fdp_input_N", "fds_each_input_N", "extensor_input_N"):
        assert [r[column] for r in history["all"]] == [r[column] for r in history["orl"]]
    peak = {key: min(series, key=lambda row: float(row["dip_angle_deg"])) for key, series in history.items()}
    assert float(peak["orl"]["dip_angle_deg"]) < float(peak["all"]["dip_angle_deg"]) < 0
    assert all(float(peak["all"][name + "_moment_N_mm"]) > 0 for name in LOCAL)
