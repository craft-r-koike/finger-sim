"""連続膜を動かさず、貫入で打ち切らない屈曲試験の回帰検査。"""

import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem import jobs
from fingersim.fem.pip import wide_study
from fingersim.fem.pip.sheath import registration
from fingersim.fem.pip.wide import WideCase, WideDeck


def test_original_full_and_permissive_use_same_tissues(tmp_path):
    pytest.importorskip("igl")
    normal = WideDeck(WideCase(sheath="full"))
    old = Path(__file__).parents[1] / "docs/fem/measurements/ip-sheath"
    saved = json.loads((old / "checks.json").read_bytes())
    assert hashlib.sha256(normal.xml()).hexdigest() == saved["input_sha256"]
    relaxed = WideDeck(WideCase(sheath="full", penetration_penalty=0.04))
    assert normal.case.key != relaxed.case.key
    record = tmp_path / "anchors.json"
    jobs.save(record, registration(relaxed))
    assert record.read_bytes() == (old / "registration.json").read_bytes()
    a, b = ET.fromstring(normal.xml()), ET.fromstring(relaxed.xml())
    adjusted = []
    for first, second in zip(a.find("Contact"), b.find("Contact"), strict=True):
        name = second.get("name")
        if name.startswith("sheath_"):
            assert second.get("type") == "sliding-elastic"
            assert float(second.findtext("penalty")) == 0.04
            adjusted.append(name)
            second.find("penalty").text = first.findtext("penalty")
    assert adjusted == ["sheath_fdp", "sheath_fds", "sheath_fds_radial", "sheath_fds_ulnar"]
    assert ET.tostring(a) == ET.tostring(b)


@pytest.mark.parametrize("value", [0, -1, True, float("nan"), float("inf")])
def test_keep_nonzero_contact(value):
    with pytest.raises(ValueError):
        WideCase(sheath="full", penetration_penalty=value)
    with pytest.raises(ValueError):
        WideCase(sheath="branch", penetration_penalty=0.04)


def test_late_states_after_first_penetration_count():
    deck = SimpleNamespace(
        times=np.arange(5) * 0.003, angles=np.array([0, 20, 50, 77, 81]), dip_angles=np.array([0, 38, 72, 81, 84])
    )
    report = wide_study.flexion_record(deck, {"sheath_peak_overlap_mm": np.array([0, 0.02, 0.5, 0.4, 0.3])})
    assert report["reached"] and report["states"] == 5
    assert report["pip"]["first_80_s"] == 0.012
    assert report["dip"]["first_80_s"] == pytest.approx(0.009)
    assert report["first_both_80_s"] == 0.012
    assert report["peak_contact_gap_mm"] == 0.5


def test_indeterminate_winding_is_flagged_only_in_diagnostic_mode(monkeypatch):
    points = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]])
    face = np.array([[0, 1, 2]])
    mesh = {name: (points, face, points) for name in ("sheath", "fdp")}

    def ambiguous(p, v, f, *, check_winding=False):
        if check_winding:
            raise ValueError("閉曲面の巻き数が 0 または 1 に定まりません")
        return np.full(len(p), -0.1)

    monkeypatch.setattr(wide_study, "signed", ambiguous)
    with pytest.raises(ValueError, match="巻き数"):
        list(wide_study.intersections(mesh))
    log = []
    assert not list(wide_study.intersections(mesh, uncertain=log))
    assert log == ["sheath", "fdp"]


def test_recordings_do_not_mix_methods_or_omit_penetrating_frames():
    folder = Path(__file__).parents[1] / "docs/fem/measurements/ip-penetration"
    before = json.loads((folder.parent / "ip-sheath/checks.json").read_bytes())
    for key, table in (("febio", "partial"), ("independent", "motion")):
        movie = json.loads((folder / f"{key}-movie.json").read_bytes())
        report = json.loads((folder / f"{key}-summary.json").read_bytes())
        assert movie["native"] == (key == "febio")
        assert report["registration_sha256"] == before["registration_sha256"]
        assert hashlib.sha256((folder / f"{key}.mp4").read_bytes()).hexdigest() == movie["mp4_sha256"]
        assert hashlib.sha256((folder / f"{key}.html").read_bytes()).hexdigest() == movie["replay"]["motion_sha256"]
        with (folder / f"{key}-{table}.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == movie["replay"]["states"] == movie["states"]
        assert np.all(np.diff([float(row["time_s"]) for row in rows]) > 0)
        if key == "febio":
            assert report["status"] == "failed"
            assert report["partial"]["saved_states"] == len(rows)
            assert report["partial"]["checks"]["retained_inversion"]["excluded_states"] == 0
            assert max(float(r["sheath_peak_overlap_mm"]) for r in rows) > 0.004
        else:
            assert report["status"] == "diagnostic"
            assert len(rows) == report["states"]
            assert report["corner_inversions"] and report["max_residual_N"]["peak"] > 0
            assert all(float(r["sheath_gap_mm"]) >= 0 for r in rows)
            assert any(float(r["pip_deg"]) >= 80 and float(r["dip_deg"]) >= 80 for r in rows)
