"""連続した腱鞘の格子比較で、入力と付着を変えていないかを検査する。"""

import csv
import hashlib
import importlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip.sheath import FLEXORS

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/fem/measurements/ip-sheath-contact"


@pytest.fixture(scope="module")
def study():
    pytest.importorskip("igl")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "tools/sheath"))
        yield importlib.import_module("refine"), importlib.import_module("compare")


@pytest.mark.parametrize(
    "label,n,aug", [("C", 1, False), ("D", 2, False), ("E", 4, False), ("F", 2, True), ("G", 4, True)]
)
def test_only_contact_grid_and_time_change(study, label, n, aug):
    ref, cmp = study
    d, data, info, split = ref.generate(label)
    old, root = ET.fromstring(d.xml()), ET.fromstring(data)
    assert info["divisions"] == n and info["augmented"] == aug
    assert info["base_nodes"] == 17566
    for path in ("Rigid", "Material", "Loads", "MeshDomains"):
        assert ET.tostring(old.find(path)) == ET.tostring(root.find(path))
    for p in ("Mesh/NodeSet", "Mesh/Nodes", "Boundary/bc", "LoadData/load_controller"):
        before, after = old.findall(p), root.findall(p)
        offset = int(p.startswith("LoadData"))
        assert [ET.tostring(k) for k in before[offset:]] == [ET.tostring(k) for k in after[offset : len(before)]]
    times = np.array([float(pt.text.split(",")[0]) for pt in root.find('LoadData/load_controller[@id="1"]/points')])
    np.testing.assert_allclose(times[:12], d.case.times[:12], rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        np.diff(times[11:][times[11:] <= 0.039]), (0.0001875 if label == "C" else 0.000375), rtol=0, atol=1e-15
    )
    for a, b in zip(old.find("Contact"), root.find("Contact"), strict=True):
        if a.get("name") in ["sheath_" + k for k in FLEXORS]:
            assert float(b.findtext("penalty")) == 42
            assert (b.findtext("laugon") == "1") == aug
            assert b.get("type") == ("refined-sliding-elastic" if n > 1 else "sliding-elastic")
            b.find("laugon").text = "0"
            b.set("type", "sliding-elastic")
        assert ET.tostring(a) == ET.tostring(b)
    if n == 1:
        assert split is None and ET.tostring(root.find("Mesh")) == ET.tostring(old.find("Mesh"))
        return
    assert info["original_facets_refined"] == 72
    assert info["sheath_hex8"] == 3200 + 144 * (n * n - 1)
    assert info["max_parent_volume_error_mm3"] < 1.0e-11
    assert info["extra_nodes"] > info["hanging_nodes"] > 0
    np.testing.assert_array_equal(split["grid"][:, ::n, ::n], d.sheets["sheath"].nodes)
    assert min(split["constraints"]) > d.n
    for node, child in split["constraints"].items():
        assert all(k <= d.n for k, _ in child)
        np.testing.assert_allclose(
            split["coords"][node - 1], sum(w * split["coords"][k - 1] for k, w in child), atol=1.0e-12, rtol=0
        )
    for a, b in zip(old.find("MeshData"), root.find("MeshData"), strict=True):
        assert len(b) == len(split["parents"])
        assert all(a[j].text == c.text for j, c in zip(split["parents"], b, strict=True))
    # 全追加節点の内挿と閉じた外表面の向きを照合する。
    g = split["grid"]
    for j, i in np.argwhere(ref.patch_cells(d.sheets["sheath"].nodes.shape)):
        s = np.linspace(0, 1, n + 1)
        basis = np.stack([1 - s, s], axis=-1)
        parent = d.sheets["sheath"].reference[:, j : j + 2, i : i + 2]
        expected = np.einsum("ka,lb,cabd->ckld", basis, basis, parent)
        child = split["coords"][g[:, j * n : (j + 1) * n + 1, i * n : (i + 1) * n + 1] - 1]
        np.testing.assert_allclose(child, expected, atol=1.0e-10, rtol=0)
    V, T, _ = cmp.refined_surface(split)(split["coords"])
    a, b, c = V[T].transpose(1, 0, 2)
    assert np.einsum("ij,ij->", np.cross(a, b), c) > 0


def test_unregistered_perturbation_is_rejected(study):
    ref, _ = study
    with pytest.raises(ValueError):
        ref.patch_cells((3, 17, 95))
    with pytest.raises(ValueError):
        ref.time_grid(ET.Element("invalid"), 8, 38)


def test_positive_end_volumes_do_not_hide_intermediate_inversion(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools/sheath"))
    volume = importlib.import_module("volume_check")
    unit = np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]], float)
    a = np.repeat(unit, 3, axis=0)
    b = a.copy()
    b[0] += np.array([0.3, -0.1, 0.1])
    # 120°の剛体回転の端点間を線形に結んだときの最小行列式は1/4。
    b[1, :, :2] = b[1, :, :2] @ np.array([[-0.5, 0.75**0.5], [-(0.75**0.5), -0.5]])
    # 両端では体積が正でも、xとyが異なる時刻に0を通る。
    b[2] *= np.array([-2.0, -0.5, 1.0])
    np.testing.assert_allclose(volume.bernstein(a), 1.0)
    np.testing.assert_allclose(volume.bernstein(b), 1.0)
    bound = volume.interval_bound(a, b)
    assert bound[0] == pytest.approx(1.0)
    assert 0 < bound[1] <= 0.25 + 1.0e-12
    assert bound[2] < 0


def test_solver_exit_does_not_replace_augmentation_tolerance(study):
    _, cmp = study
    test = "\n D multiplier : 7.2e-03 5e-03\n maximum gap : 2e-05 1e-03\n"
    before = "augmentation # 1" + 4 * test + "augmentation # 40" + 4 * test
    after = "\n------- converged at time : 0.03825\n"
    assert cmp.augmentation_test(before + after)["failed_times_s"] == [0.03825]
    ok = before.replace("7.2e-03", "1.2e-03") + after
    assert not cmp.augmentation_test(ok)["failed_times_s"]
    with pytest.raises(ValueError):
        cmp.augmentation_test(ok.replace("1e-03", "1e-01"))


def test_saved_contact_comparisons_are_not_classified_by_gauss_points_alone():
    base = json.loads((DOC.parent / "ip-glide/standard-summary.json").read_bytes())
    with (DOC / "trials.csv").open(encoding="utf8") as fp:
        rows = list(csv.DictReader(fp))
    assert [row["trial"] for row in rows] == list("ABCDEFG")
    for row in rows:
        key = row["trial"]
        rec = json.loads((DOC / f"{key}.json").read_bytes())
        assert rec["completed"] and rec["last_ms"] == 39
        assert rec["reference_sha256"] == base["input_sha256"] and rec["base_nodes"] == 17566
        assert rec["original_nodes_and_attachments_identical"] and rec["min_volume_lower_mm3"] > 0
        assert rec["max_force_pair_error_N"] < 1.0e-6
        assert max(rec["edc_balance_N"], rec["fds_balance_N"]) < 1.0e-4
        path = DOC / f"{key}.csv"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == rec["csv_sha256"]
        with path.open(encoding="utf8") as fp:
            series = list(csv.DictReader(fp))
        assert len(series) == rec["states"]
        assert all(float(b["time_s"]) > float(a["time_s"]) for a, b in zip(series[:-1], series[1:], strict=True))
        for col, k in [
            ("flexors_surface_mm", "global_peak_um"),
            ("a5_edge_mm", "a5_midpoint_peak_um"),
            ("flexors_gp_mm", "gp_peak_um"),
        ]:
            assert 1000 * max(float(v[col]) for v in series) == pytest.approx(float(row[k]))
        assert float(row["global_peak_um"]) > 4 > float(row["gp_peak_um"])
        assert not rec["screen_pass"] and row["accepted"] == "False"
        if key in "DEFG":
            assert rec["extended_profile"] and len(rec["profile_sha256"]) == 64
        if key in "FG":
            assert not rec["alm"]["failed_times_s"] and rec["alm"]["steps"] == len(series) - 1
    proof = json.loads((DOC / "profile.json").read_bytes())
    assert proof["E"]["common_states"] == 28
    assert max(item["max_abs_displacement_change_mm"] for item in proof.values()) < 1.0e-6


@pytest.mark.parametrize("name,step", [("base", 226), ("fine", 433)])
def test_crossing_on_a_twisted_face_is_reproducible(monkeypatch, name, step):
    monkeypatch.syspath_prepend(str(ROOT / "tools/sheath"))
    crossing = importlib.import_module("crossing")
    case = json.loads((DOC / f"crossing-{name}.json").read_bytes())["confirmed"]
    assert case["state"] == step and not case["ok"] and case["flexor"] == "fdp"
    a, b = np.array(case["sheath_current_vertices_mm"]), np.array(case["tendon_current_vertices_mm"])
    result = crossing.static_witness(np.vstack([a, b]), np.arange(4), np.arange(4, 8))
    assert result["face_body"] == "sheath"
    first, second = result["points"]
    assert first["signed_triple_mm3"] * second["signed_triple_mm3"] < 0
    assert first["error_mm"] < 1.0e-12 and second["error_mm"] < 1.0e-12
    assert abs(first["t"] - second["t"]) == pytest.approx(
        0.1226549731352071 if name == "base" else 0.0077652016727962, abs=1.0e-10
    )
    saved = case["crossing"]["points"]
    np.testing.assert_allclose(sorted([first["t"], second["t"]]), sorted(x["t"] for x in saved), atol=1.0e-12, rtol=0)
    # 平面の内部の正しい通過と、辺の延長上だけでの交差も区別する。
    plane = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    p = np.array([0.5, 0.3, -1])
    assert len(crossing.roots(plane, p, p + [0, 0, 2])) == 1
    assert not crossing.roots(plane, p, p + [0, 0, 0.5])


def test_extended_trial_is_an_interrupted_diagnostic():
    extra = json.loads((DOC / "extended-E.json").read_bytes())
    assert not extra["completed"] and not extra["screen_pass"]
    assert extra["solver_exit"] and extra["last_ms"] < extra["duration_ms"]
    assert "edc_balance" in extra["failed_checks"]
    assert hashlib.sha256((DOC / "extended-E.csv").read_bytes()).hexdigest() == extra["csv_sha256"]
    assert extra["worst_surface_sample"]["inside"] == "fds_ulnar"


@pytest.mark.parametrize("label", ["quad1", "quad2", "thin1", "bulk5"])
def test_portable_restart_matches_terminal_record(monkeypatch, label):
    monkeypatch.syspath_prepend(str(ROOT / "tools/sheath"))
    resume = importlib.import_module("resume")
    folder = DOC / label
    info, rows, states = resume.check(folder)
    assert states.shape[1] == 38842
    assert info["step"] == dict(quad1=67, quad2=57, thin1=434, bulk5=277)[label]
    assert not any(r["pip_deg"] >= 80 and r["dip_deg"] >= 80 for r in rows)
    np.testing.assert_allclose(
        np.rad2deg(states[-1, -3:-1]), [rows[-1]["pip_deg"], rows[-1]["dip_deg"]], rtol=0, atol=1.0e-8
    )
    if label in ("quad1", "quad2"):
        proof = json.loads((folder / "clearance.json").read_bytes())
        verify = json.loads((folder / "summary.json").read_bytes())
        assert proof["states_sha256"] == info["files"]["states.npz"] == verify["states_sha256"]
        assert proof["intervals"] == len(rows) == verify["intersection_free_intervals"]
        assert not proof["unresolved"] and proof["lower_bound_mm"] > 0
        assert info["first_index"] == 0 and verify["first_both_80_s"] is None
        assert verify["maxima"]["envelope_force_N"] == 0
    else:
        assert len(states) == 3
