"""FEBio 入力に記録した停止位置・支持節点・指定変位の検算。"""

import csv
import hashlib
import json
import runpy
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from fingersim.fem import jobs
from fingersim.fem.pip.model import PipCase

AUDIT = Path(__file__).resolve().parents[1] / "tools" / "check-pip-attachments.py"


def audit(root, monkeypatch):
    dest = root / "attachments.csv"
    monkeypatch.setattr(sys, "argv", [str(AUDIT), str(root), "--out", str(dest)])
    runpy.run_path(str(AUDIT), run_name="__main__")
    with dest.open(encoding="utf8") as f:
        return {(r["name"], r["tissue"]): r for r in csv.DictReader(f)}


def batch(root, cases):
    pytest.importorskip("igl")
    jobs.prepare(root, list(cases.values()))
    jobs.save(root / "pip-input.json", {"cases": {k: c.key for k, c in cases.items()}})


def test_footprints_are_separate_from_support_surfaces(tmp_path, monkeypatch):
    root = tmp_path / "batch"
    batch(
        root,
        {
            "loaded": PipCase(variant="flexors", solid_layers=2, shift=0.25, plate_travel=3.55),
            "thick": PipCase(extensor_profile="qian"),
            "free": PipCase(variant="central-release", angle=15),
        },
    )
    rows = audit(root, monkeypatch)
    assert len(rows) == 14
    radial = rows["loaded", "fds_radial"]
    assert float(radial["x_mm"]) == pytest.approx(9.90547082)
    assert 0 < float(radial["gap_min_mm"]) <= float(radial["gap_max_mm"]) < 0.065
    assert float(radial["edge_chords_mm"]) > float(radial["width_y_mm"])
    assert rows["loaded", "a3"]["target"] == "volar_plate"
    assert rows["loaded", "a3"]["driven_points"] == "90"
    assert rows["loaded", "fdp"]["target"] == "distal_grip"
    assert float(rows["thick", "central"]["nominal_thickness_mm"]) == 1.2
    assert rows["free", "central"]["attached"] == "False"
    assert not rows["free", "central"]["gap_min_mm"]
    assert max(float(r["max_motion_error_mm"]) for r in rows.values() if r["attached"] == "True") < 1e-8


@pytest.mark.parametrize("fault", ["plate", "insertion", "curve"])
def test_registration_audit_detects_inconsistent_deck(tmp_path, monkeypatch, fault):
    root = tmp_path / "batch"
    c = PipCase(variant="flexors", angle=15)
    batch(root, {"trial": c})
    job = root / c.key
    reg = job / "input/registration.json"
    m = json.loads(reg.read_bytes())
    source = job / "input/model.feb"
    if fault == "plate":
        mount = next(r for r in m["mounts"] if r["tissue"] == "a3")
        mount["node_id"][0] = mount["node_id"][1]
        message = "A3 の支持節点"
    elif fault == "insertion":
        m["tissues"]["fds_radial"]["footprint"]["x"] += 0.05
        message = "停止位置・寸法"
    else:
        deck = ET.parse(source)
        v = deck.find("Boundary/bc[dof='sx']/value")
        v.text = str(-float(v.text))
        deck.write(source, encoding="utf8")
        message = "支持部の変位指定"
    # 書類のハッシュを揃えても、幾何または指定変位の検算で検出すること。
    reg.write_text(json.dumps(m), encoding="utf8")
    metadata = job / "case.json"
    record = json.loads(metadata.read_bytes())
    record.update(
        input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        registration_sha256=hashlib.sha256(reg.read_bytes()).hexdigest(),
    )
    metadata.write_text(json.dumps(record), encoding="utf8")
    with pytest.raises(ValueError, match=message):
        audit(root, monkeypatch)
    assert not (root / "attachments.csv").exists()
