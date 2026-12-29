"""8部位の腱鞘を先に取り付け、通過する屈筋腱と力の経路を検査する。"""

import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fingersim.cli import main
from fingersim.fem import jobs, xplt
from fingersim.fem.pip import sheath
from fingersim.fem.pip.constitutive import gradients, response
from fingersim.fem.pip.metrics import overlap_limit
from fingersim.fem.pip.sheath_metrics import REGIONS, contact_regions, material_state, partitions
from fingersim.fem.pip.wide import WideCase, WideDeck
from fingersim.fem.pip.wide_study import corner_minimum, inspect_prefix


@pytest.fixture(scope="module")
def deck():
    pytest.importorskip("igl")
    return WideDeck(WideCase(sheath="full"))


def test_legacy_keeps_original_input():
    baseline = Path(__file__).parents[1] / "docs/fem/measurements/ip-palmar/summary.json"
    saved = json.loads(baseline.read_text(encoding="utf8"))
    case = WideCase()
    assert case.key == saved["id"] == "IP-ROM-ba4cec76679c"
    assert hashlib.sha256(WideDeck(case).xml()).hexdigest() == saved["input_sha256"]
    assert case.key != replace(case, sheath="full").key
    with pytest.raises(ValueError, match="腱鞘"):
        replace(case, sheath="missing")
    with pytest.raises(ValueError, match="断面"):
        replace(case, sheath_section="fine")
    with pytest.raises(ValueError, match="断面"):
        replace(case, sheath="full", sheath_section="bad")


@pytest.mark.parametrize(("section", "cols", "arch", "minimum"), [("rounded", 7, 17, 0.63), ("fine", 11, 23, 0.64)])
def test_section_comparisons(deck, section, cols, arch, minimum):
    c = replace(deck.drive, sheath_section=section)
    d = WideDeck(c)
    assert c.key != deck.drive.key
    assert d.sheets["sheath"].nodes.shape[1] == arch
    s = d.sheets["fdp"]
    assert s.nodes.shape[1] == cols
    thickness = s.reference[-1, ..., 2] - s.reference[0, ..., 2]
    np.testing.assert_allclose(thickness[[0, -1]], minimum)
    np.testing.assert_allclose(thickness[cols // 2], 0.90)
    assert overlap_limit(d, "fdp_p2") == pytest.approx(0.05 * minimum)
    assert overlap_limit(d, "sheath_fdp") == pytest.approx(0.004)
    for k in ("x", "roof", "width", "floor"):
        np.testing.assert_allclose(getattr(d.lumen, k), getattr(deck.lumen, k))
    np.testing.assert_array_equal(d.drive.loads, deck.drive.loads)


def test_empty_sheath_is_complete_before_threading(monkeypatch):
    pytest.importorskip("igl")
    insert = sheath.thread_flexors
    seen = []

    def inspect(d, lumen):
        assert set(d.bone_ids) == {"p1", "p2", "p3"}
        assert set(sheath.FLEXORS).isdisjoint(d.sheets)
        reg = sheath.registration(d)
        assert all(row["node_ids"] for row in reg["attachment"].values())
        s = d.sheets["sheath"]
        seen.append((s.reference.copy(), s.nodes.copy()))
        assert np.all(lumen.floor > lumen.roof + 0.9)
        assert np.all(lumen.width > 1.5)
        # 閉塞した断面に腱を通したことにして先へ進めない。
        with pytest.raises(ValueError, match="内腔"):
            replace(lumen, width=np.zeros_like(lumen.width)).path(
                lumen.x, np.ones_like(lumen.x), np.ones_like(lumen.x), 0.9
            )
        insert(d, lumen)

    monkeypatch.setattr(sheath, "thread_flexors", inspect)
    d = WideDeck(WideCase(sheath="full"))
    assert len(seen) == 1
    np.testing.assert_array_equal(d.sheets["sheath"].reference, seen[0][0])
    np.testing.assert_array_equal(d.sheets["sheath"].nodes, seen[0][1])
    with pytest.raises(ValueError, match="骨"):
        sheath.install_sheath(d)


def test_pulley_supports_and_grips(deck):
    d = deck
    assert not {"a3", "a4"}.intersection(d.sheets)  # 代用部との二重拘束を防ぐ。
    ids = d.sheets["sheath"].nodes
    root = ET.fromstring(d.xml())
    for b in root.findall("Rigid/rigid_bc"):
        assert b.get("type") == "rigid_fixed"
        if int(b.findtext("rb")) in (d.rb["p2"], d.rb["p3"]):
            assert b.find("Rv_dof") is None
    assert all(b.findtext("value") == "0" for b in root.findall("Boundary/bc[@type='prescribed displacement']"))
    assert len(root.findall("Rigid/rigid_load")) == 1
    for plate in ("mcp_plate", "volar_plate", "dip_plate"):
        sheet = d.sheets[plate]
        for side in (0, -1):
            shared = np.intersect1d(ids[:, side], sheet.nodes[:, side])
            assert len(shared) >= 2
            if plate != "mcp_plate":
                assert set(sheet.nodes[0, side, 1:3]).issubset(shared)
                assert not np.intersect1d(shared, np.concatenate([np.concatenate(v) for v in d.anchors.values()])).size
    for name in ("p1", "p2"):
        anchor = np.isin(ids, np.concatenate(d.anchors[name]))
        assert anchor[:, 0].any() and anchor[:, -1].any() and not anchor[:, 1:-1].any()
    for side, sl in (("radial", slice(2, 5)), ("ulnar", slice(0, 3))):
        slip = d.sheets["fds_" + side]
        np.testing.assert_array_equal(slip.nodes[:, :, 0], d.sheets["fds"].nodes[:, sl, -1])
        assert np.isin(slip.nodes[:, :, -1], np.concatenate(d.anchors["p2"])).all()
    assert np.isin(d.sheets["fdp"].nodes[:, :, -1], np.concatenate(d.anchors["p3"])).all()
    assert not any(np.intersect1d(d.sheets[k].nodes, ids).size for k in sheath.FLEXORS)
    assert all("sheath_" + k in d.contacts for k in sheath.FLEXORS)
    assert set(d.pairs) == set(d.contacts)
    assert overlap_limit(d, "sheath_fdp") == pytest.approx(0.004)
    np.testing.assert_allclose([g[2].sum() for g in d.grips], [1, 2])
    np.testing.assert_array_equal(d.drive.loads, WideCase().loads)
    assert min(d.sheets["fds"].reference[..., 0].flat) == -45
    assert d.sheets["fds"].reference[..., 0].max() == -29
    assert d.sheets["fdp"].reference[..., 0].max() == 31.2


def test_maps_and_membrane(deck):
    d = deck
    assert REGIONS == ("a1", "a2", "c1", "a3", "c2", "a4", "c3", "a5", "web")
    assert np.all(partitions(d).sum(0) > 0)
    np.testing.assert_allclose(partitions(d).sum(1), 1)
    assert d.pulley_thickness.min() == pytest.approx(0.08)
    assert d.pulley_thickness.max() == pytest.approx(0.36)
    np.testing.assert_allclose(np.linalg.norm(d.pulley_axes, axis=-1), 1)
    np.testing.assert_allclose(d.pulley_ksi.sum(-1), 150 * d.pulley_weights.sum(-1))
    sh = d.sheets["sheath"]
    np.testing.assert_allclose(
        np.linalg.norm(sh.reference[-1] - sh.reference[0], axis=-1), d.pulley_thickness, atol=1e-9
    )
    assert np.all(corner_minimum(sh.reference[None]) > 0)
    conn = np.array([e.text.split(",") for e in d.mesh.find("Elements[@name='sheath']")], int)
    xyz = np.vstack([p[0] for p in d.pieces.values()])
    np.testing.assert_allclose(xyz[sh.nodes - 1], sh.reference, atol=1e-10)
    assert gradients(xyz[conn - 1])[1].min() > 0
    maps = {m.get("name"): m for m in d.root.findall("MeshData/ElementData")}
    assert len(maps) == 5
    for key, expected in (
        ("E", d.pulley_e),
        ("k0", d.pulley_ksi[..., 0]),
        ("k1", d.pulley_ksi[..., 1]),
        ("dir0", d.pulley_axes[..., 0, :]),
        ("dir1", d.pulley_axes[..., 1, :]),
    ):
        m = maps["sheath_" + key]
        assert len(m) == len(conn) and m.get("elem_set") == "sheath"
        values = np.array([row.text.split(",") for row in m], float)
        np.testing.assert_allclose(values.ravel(), np.tile(expected.ravel(), 2), atol=1e-9)


def test_fiber_paths_and_crossing():
    x = np.array([-26.5, -19.0, -8.4, 5.75, 12.0, 17.9, 24.5, -2.5])
    weights, a, r, h = sheath.field(x, np.zeros_like(x), np.full_like(x, 9.0))
    assert 60 < a[0, 0] < 90 and r[0] == 0.5 and a[1, 0] == 90
    assert r[2] == 0.5
    np.testing.assert_allclose(a[2], [60, 120])
    assert a[3, 0] == pytest.approx(78)
    assert a[4, 0] == 90 and a[5, 1] == pytest.approx(120)
    assert weights[5, 6] == 1 and r[5] == 1
    assert h[-1] == 0.08 and weights[-1].sum() == 0
    # A4 と C3 の移行部は二つの厚みを重ねない。
    x = np.array([16.25])
    q, _, share, h = sheath.field(x, np.array([3.6]), np.array([4.0]))
    assert 0 < share[0] < 1 and q[0, 5] > 0 and q[0, 6] > 0
    assert h[0] == pytest.approx(0.08 + q[0, 5] * (0.333 - 0.08) + q[0, 6] * (0.1 - 0.08))


def test_two_fibers_energy():
    axes = np.array([[[0.5, 0.866025403784, 0], [-0.5, 0.866025403784, 0]]])
    F = np.array([[[[1.0, 0.16, 0], [0, 1.15, 0], [0, 0, 1]]]])
    stress, W, lam = material_state(F, axes, np.array([12.0]), np.array([[75.0, 75.0]]))
    assert lam[0, 0, 0] > lam[0, 0, 1]
    expected = [response(F, axes[:, i], 12.0, 0.3, 150) for i in (0, 1)]
    np.testing.assert_allclose(stress, (expected[0][0] + expected[1][0]) / 2)
    np.testing.assert_allclose(W, (expected[0][1] + expected[1][1]) / 2)


def test_contact_aggregation(deck):
    d = deck
    w = partitions(d)
    fields = {}
    series = {}
    for k in sheath.FLEXORS:
        name = "sheath_" + k
        index = 2 * list(d.contacts).index(name) + 1
        values = np.zeros((len(d.times), len(w), 1))
        if k == "fdp":
            values[1:, :, 0] = np.arange(len(w)) / len(w) ** 2
        for item, scale in (("normal load", 1), ("normal slip", 0.125), ("contact area", 0.5)):
            fields["fs " + item, index] = values * scale
        for item, scale in (("normal_N", 1), ("area_mm2", 0.5)):
            series[name + "_" + item] = values.sum((1, 2)) * scale
    checks = {}
    contact_regions(d, fields, series, checks, {}, w)
    assert checks["sheath_partition"]["ok"]
    for k in REGIONS:
        np.testing.assert_allclose(series["fdp_" + k + "_slip_mm"], 0.125 * np.arange(len(d.times)))
        assert series["pulley_" + k + "_normal_N"][0] == 0
        assert series["pulley_" + k + "_normal_N"][-1] > 0


def test_assembly_view_and_replay_input(tmp_path, deck):
    path = tmp_path / "eight"
    assert main(["fem", "ip-rom", str(path), "--sheath", "full", "--prepare-only"]) == 0
    job, c, _ = next(jobs.batches(path))
    assert c.key == deck.drive.key
    assert (job / "input/model.feb").read_bytes() == deck.xml()
    data = job / "input/registration.json"
    record = json.loads(data.read_text(encoding="utf8"))
    order = record["assembly_order"]
    assert all(
        order.index(k) < order.index("sheath") for k in ("volar_plate", "dip_plate", "mcp_plate", "p1", "p2", "p3")
    )
    assert all(order.index("sheath") < order.index(k) for k in sheath.FLEXORS)
    assert record["before_threading"] == order[: order.index("fdp")]
    assert record["section"] == "base"
    assert order.index("fdp") < order.index("fds")
    assert not set(record["before_threading"]).intersection(sheath.FLEXORS)
    page = (path / "assembly.html").read_text(encoding="utf8")
    assert "@@" not in page and "空の腱鞘" in page and "浅指屈筋腱を通す" in page
    data.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="ハッシュ"):
        list(jobs.batches(path))


def test_failed_run_cannot_show_unconfirmed_frames(tmp_path, monkeypatch, deck):
    raw = tmp_path / "raw"
    raw.mkdir()
    log = raw / "solve.log"
    log.write_text("------- converged at time : 0.003\n", encoding="utf8")
    trial = jobs.Trial({"status": "failed"}, deck)
    monkeypatch.setattr(xplt, "saved_times", lambda _: np.array([0.0, 0.003, 0.004]))
    with pytest.raises(ValueError, match="収束時刻"):
        inspect_prefix(tmp_path, trial, tmp_path)
    assert not (tmp_path / "partial.html").exists()
    assert trial.row["status"] == "failed" and trial.fields is None


def test_published_measurements_separate_incomplete_motion(deck):
    folder = Path(__file__).parents[1] / "docs/fem/measurements/ip-sheath"
    data = json.loads((folder / "checks.json").read_bytes())
    assert data["assembly_case"] == deck.drive.key
    assert hashlib.sha256(deck.xml()).hexdigest() == data["input_sha256"]
    for file, key in (("registration.json", "registration_sha256"), ("partial.csv", "partial_csv_sha256")):
        assert hashlib.sha256((folder / file).read_bytes()).hexdigest() == data[key]
    diagnostic = next(t for t in data["trials"] if t["id"] == data["assembly_case"])
    assert diagnostic["status"] == "failed" and diagnostic["partial_only"]
    assert diagnostic["input_sha256"] == data["input_sha256"]
    with (folder / "partial.csv").open(encoding="utf8") as fp:
        reader = csv.DictReader(fp)
        assert len(reader.fieldnames) == len(set(reader.fieldnames))
        rows = list(reader)
    assert len(rows) == diagnostic["states"]
    assert float(rows[-1]["time_s"]) == diagnostic["last_time_s"] < diagnostic["case"]["duration"]
    for row in rows:
        assert float(row["fds_total_input_N"]) == 2 * float(row["fds_each_input_N"])
        for k in REGIONS:
            total = sum(float(row[f"{t}_{k}_normal_N"]) for t in sheath.FLEXORS)
            assert float(row[f"pulley_{k}_normal_N"]) == pytest.approx(total)
    check = diagnostic["checks"]["sheath_fdp_surface"]
    assert check["limit_mm"] == pytest.approx(overlap_limit(deck, "sheath_fdp"))
    first = next(row for row in rows if float(row["sheath_fdp_surface_overlap_mm"]) > check["limit_mm"])
    assert float(first["time_s"]) == check["first_excess_s"]
    assert all(t["status"] != "completed" or not t["violations"] for t in data["trials"])
