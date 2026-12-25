"""生成、検査の独立試験。実ソルバの照合は FEBIO4 を指定した環境で追加する。"""

import json
import os
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml

from fingersim.cli import main
from fingersim.fem import benchmark, jobs, xplt
from fingersim.fem.metrics import check_deck, cross_checks, strip_stress
from fingersim.fem.model import VARIANTS, Case, make_deck


@pytest.mark.parametrize(("test", "variant"), [(f, v) for f in VARIANTS for v in VARIANTS[f]])
def test_decks_have_complete_explicit_references(test, variant):
    case = Case(test, variant)
    deck = make_deck(case)
    xml = deck.xml()
    assert xml == deck.xml()
    assert xml == make_deck(case).xml()
    root = ET.fromstring(xml)
    assert root.get("version") == "4.0"
    assert root.find("Control/analysis").text == ("DYNAMIC" if case.dynamic else "STATIC")
    nodes = root.findall("Mesh/Nodes/node")
    assert [int(node.get("id")) for node in nodes] == list(range(1, deck.n + 1))
    assert len(root.findall("Mesh/Elements/elem")) == deck.ne
    for item in root.findall("Mesh/Elements/elem") + root.findall("Mesh/Surface/quad4"):
        ids = list(map(int, item.text.split(",")))
        assert len(ids) == len(set(ids)) and min(ids) > 0 and max(ids) <= len(nodes)
    node_sets = {q.get("name") for q in root.findall("Mesh/NodeSet")}
    assert all(el.get("node_set") in node_sets for el in root.findall(".//*[@node_set]"))
    assert {q.get("lc") for q in root.findall(".//*[@lc]")} == {
        q.get("id") for q in root.findall("LoadData/load_controller")
    }
    assert len(root.findall("Contact/contact")) == len(deck.surface_pairs)
    for stage in root.findall("LoadData/load_controller/points"):
        times = np.array([float(q.text.split(",")[0]) for q in stage])
        assert np.all(np.diff(times) > 0) and times[-1] == pytest.approx(case.times[-1])


def test_f01_oracle_is_independent_of_solver():
    fixture = Path(__file__).parents[1] / "docs/fem/fixtures/strip.yaml"
    ref = yaml.safe_load(fixture.read_text(encoding="utf8"))
    geom = ref["geometry"]
    area = geom["width_mm"] * geom["thickness_mm"]
    assert area == ref["reference"]["area_mm2"]
    for level, xy in enumerate(ref["discretization"]["elements_xy"]):
        c = Case("F01", "shell-extension", level)
        deck = make_deck(c)
        assert list(c.shape) == xy
        assert Case("F01", "solid-extension", level).layers == ref["discretization"]["solid_layers"][level]
        assert c.thickness == geom["thickness_mm"]
        assert float(deck.mat[0].findtext("density")) * 1e12 == pytest.approx(ref["material"]["density_kg_m3"])
        for sample in ref["reference"]["cases"]:
            stretch = sample["stretch"]
            stress = strip_stress(stretch, True)
            assert stress == pytest.approx(sample["cauchy_xx_MPa"], abs=1e-10)
            assert stress - strip_stress(stretch, False) == pytest.approx(sample["fiber_cauchy_xx_MPa"], abs=1e-10)
            assert area * stress == pytest.approx(sample["holding_force_x_N"], abs=1e-10)


def test_reverse_curve_uses_fraction_of_duration():
    for dt, steps in ((0.001, 96), (0.0005, 192)):
        d = make_deck(Case("speed", "reverse", dt=dt, steps=steps))
        curve = np.array([float(el.text.split(",")[1]) for el in d.curves[-1].findall("points/pt")])
        assert curve[steps // 4] == pytest.approx(0.08)
        assert curve[5 * steps // 8] == pytest.approx(0.68)
        assert curve[-1] == pytest.approx(0.08)


def test_shell_contact_side_and_probes():
    top = make_deck(Case("F04", "top"))
    bottom = make_deck(Case("F04", "bottom"))
    probe = make_deck(Case("F04", "native-bottom"))
    for model, side in ((top, 1), (bottom, -1), (probe, 1)):
        xyz, _, faces = model.pieces["strip"]
        quad = xyz[faces[0, 0] - 1]
        assert np.sign(np.cross(quad[1] - quad[0], quad[3] - quad[0])[2]) == side
        assert np.all(quad[:, 2] == side * 0.25)
    assert probe.contact[0].findtext("shell_bottom_primary") == "1"


def test_incomplete_output_rejected(tmp_path):
    def block(tag, body):
        return struct.pack("<II", tag, len(body)) + body

    header = block(0x01010000, block(0x01010001, struct.pack("<I", 0x35)) + block(0x01010004, bytes(4)))
    raw = b"BEF\0" + block(0x01000000, header + block(0x01020000, b"")) + block(0x01040000, b"")
    p = tmp_path / "file.xplt"
    for data in (b"bad", raw[:-1], raw, raw + block(0x02000000, b"")):
        p.write_bytes(data)
        with pytest.raises(ValueError):
            xplt.read(p, np.array([0.0, 1.0]))
    with pytest.raises(ValueError):
        jobs.log_stats("version 4.13.0\nE R R O R   T E R M I N A T I O N", 4)
    with pytest.raises(ValueError, match="未完了"):
        jobs.log_stats("version 4.13.0\nNumber of time steps completed ... : 2\nN O R M A L   T E R M I N A T I O N", 4)


def test_corrupt_force_rejected():
    d = make_deck(Case("F01", "shell-unloaded"))
    a = {(name, 0): np.zeros((9, d.n, 3)) for name in ["displacement", "shell displacement", "reaction forces"]}
    for name in [
        "stress",
        "Lagrange strain",
        "shell top strain",
        "shell bottom strain",
        "shell top stress",
        "shell bottom stress",
    ]:
        a[name, 1] = np.zeros((9, d.ne, 6))
    assert all(v["ok"] for v in check_deck(d, a)[1].values())
    a["reaction forces", 0][-1, -1, 0] = 0.1
    assert not check_deck(d, a)[1]["force_8_N"]["ok"]
    del a["shell bottom strain", 1]
    with pytest.raises(ValueError):
        check_deck(d, a)


def test_cross_checks_reject_nonconvergence():
    rows = [
        dict(
            test="F06",
            variant="solid",
            level=i,
            status="completed",
            metrics=dict(force_N=1, width_mm=4, thickness_mm=0.45, pressure_p95_MPa=p),
        )
        for i, p in enumerate([1.0, 1.0, 2.0])
    ]
    result = cross_checks(rows)
    assert result["F06_pressure_p95_MPa_1"]["ok"]
    assert not result["F06_pressure_p95_MPa_2"]["ok"]


def test_cli_prepare_guards_and_missing_results(tmp_path):
    d = tmp_path / "case"
    args = ["fem", "prepare", "F02", "--level", "0", "--out", str(d)]
    assert main(args) == 0
    assert main(args) == 2
    assert main(["fem", "inspect", str(d)]) == 1
    assert json.loads((d / "report.json").read_text())["counts"] == {"failed": 2}
    (d / "F02-single-0/input/model.feb").write_bytes(b"<broken/>")
    with pytest.raises(ValueError, match="一致"):
        jobs.execute(d, "cannot-run", 1, 2.0)


@pytest.mark.skipif(not os.environ.get("FEBIO4"), reason="set FEBIO4 to run FEBio 4.13.0")
def test_real_febio_roundtrip(tmp_path):
    folder = tmp_path / "run"
    assert main(["fem", "run", "F01", "--variant", "shell-extension", "--level", "0", "--out", str(folder)]) == 0
    assert main(["fem", "inspect", str(folder)]) == 0
    job = folder / "F01-shell-extension-0"
    data = json.loads((folder / "report.json").read_text())
    assert data["jobs"][0]["metrics"]["force_N"] == pytest.approx(0.99880070736, rel=0.01)
    case = Case("F01", "shell-extension")
    wrong = make_deck(case)
    wrong.pieces["strip"][0][0, 0] += 1.0
    with pytest.raises(ValueError, match="geometry"):
        xplt.read(job / "raw/solve.xplt", case.times, deck=wrong)
    (job / "raw/solve.xplt").write_bytes(b"truncated")
    assert main(["fem", "inspect", str(folder)]) == 1


def test_benchmark_is_equal_duration_and_not_quasistatic():
    cases = [case for _, _, cases in benchmark.plan() for case in cases]
    assert len(cases) == 87
    assert all(c.dynamic and c.test == "speed" and c.times[-1] == pytest.approx(0.096) for c in cases)
    assert {c.level for c in cases} == {0, 1, 2}
    assert {c.variant for c in cases} == set(VARIANTS["speed"])


def test_compare_requires_identical_input_and_rejects_drift(tmp_path):
    for i, number in enumerate((1.0, 2.0)):
        folder = tmp_path / str(i)
        folder.mkdir()
        data = {"ok": True, "jobs": [{"id": "x", "input_sha256": "a", "metrics": {"force": number}, "solve_s": 0.1}]}
        jobs.save(folder / "report.json", data)
    assert not jobs.compare(tmp_path / "0", tmp_path / "1", tmp_path / "diff.json")
    data["jobs"][0]["input_sha256"] = "b"
    jobs.save(tmp_path / "1/report.json", data)
    with pytest.raises(ValueError, match="入力"):
        jobs.compare(tmp_path / "0", tmp_path / "1", tmp_path / "bad.json")
