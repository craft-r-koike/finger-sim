"""荷重で駆動する PIP の支持組織と過伸展対照。"""

import json
import xml.etree.ElementTree as ET
from dataclasses import replace

import numpy as np
import pytest

from fingersim.cli import main
from fingersim.fem import jobs
from fingersim.fem.model import make_deck
from fingersim.fem.pip import constitutive
from fingersim.fem.pip.drive import DriveCase
from fingersim.fem.pip.drive_study import (
    SUPPORTS,
    drive_batch,
    extension_comparison,
    stiffness_cases,
    stiffness_comparison,
)
from fingersim.fem.pip.geometry import rotate
from fingersim.fem.pip.restraints import COLLATERALS, PASSIVE, PLATE, distal_response


@pytest.fixture(scope="module")
def attached():
    return make_deck(DriveCase(variant="extension", steps=50, duration=0.15, flexor=0, fds=0))


def test_controlled_comparison_varies_only_tissue_assembly(tmp_path):
    path = tmp_path / "extension"
    assert main(["fem", "pip-drive", str(path), "--extension-test", "--prepare-only"]) == 0
    batch = drive_batch(path)
    assert [c.supports for _, c, _ in batch] == list(SUPPORTS)
    assert len({m["input_sha256"] for _, _, m in batch}) == 4
    expected = [PASSIVE, (PLATE,), COLLATERALS, ()]
    for (job, c, _), tissues in zip(batch, expected, strict=True):
        assert c == replace(batch[0][1], supports=c.supports)
        np.testing.assert_array_equal(c.loads, batch[0][1].loads)
        assert not c.loads[:, :2].any()
        assert c.loads[35, 2] == 0.68 and c.loads[-1, 2] == 0.0
        root = ET.parse(job / "input/model.feb")
        domains = {b.get("name") for b in root.findall("Mesh/Elements")}
        assert domains.intersection(PASSIVE) == set(tissues)
        assert {b.get("type") for b in root.findall("Rigid/rigid_bc")} == {"rigid_fixed"}
        assert [b.get("type") for b in root.findall("Rigid/rigid_connector")] == ["rigid angular damper"]
        assert root.find("Rigid/rigid_load/dof").text == "Rx"
        p2 = root.find("Material/material[@name='p2']").get("id")
        fixed = root.find(f"Rigid/rigid_bc[rb='{p2}']")
        assert fixed is not None and fixed.find("Rv_dof") is None
    # 欠けた比較系列は合格にしない。
    index = json.loads((path / "batch.json").read_bytes())
    index["jobs"].pop()
    (path / "batch.json").write_text(json.dumps(index), "utf8")
    with pytest.raises(ValueError, match="4条件"):
        drive_batch(path)


def test_tissues_bridge_bones_with_free_interiors(attached):
    d = attached
    proximal, distal = (np.concatenate(d.anchors[k]) for k in ("p1", "p2"))
    assert not np.intersect1d(proximal, distal).size
    for name in PASSIVE:
        s = d.sheets[name]
        assert s.solid and len(s.nodes) == 3 and s.axis == 2
        assert np.isin(s.nodes[:, :, -1], distal).all()
        assert not np.isin(s.nodes[:, :, 1:-1], np.r_[proximal, distal]).any()
        near = np.isin(s.nodes[:, :, 0], proximal)
        if name == PLATE:
            assert near[:, [0, -1]].all() and not near[:, near.shape[1] // 2].any()
            assert s.reference[..., 2].max() < 0
        else:
            assert near.all()
            assert (s.reference[..., 1] * (1 if name.endswith("radial") else -1) > 0).all()
        start, end, (e, v, ksi) = constitutive.material(d.mat.find(f"material[@name='{name}']"))
        assert (start, end) == (0, 1) and e > 0 and ksi > 0


def test_fiber_scaling_does_not_change_articulation_or_external_forces(attached):
    softer = make_deck(replace(attached.case, plate_scale=0.5, collateral_scale=0.75))
    a, b = (ET.fromstring(d.xml()) for d in (attached, softer))
    for section in ("Control", "Mesh", "Rigid", "Boundary", "Contact", "Loads", "LoadData"):
        assert ET.tostring(a.find(section)) == ET.tostring(b.find(section))
    for name, factor in zip(PASSIVE, (0.5, 0.75, 0.75), strict=True):
        path = f"Material/material[@name='{name}']/solid/ksi"
        assert float(b.findtext(path)) == factor * float(a.findtext(path))


def test_stiffness_response_needs_two_independent_comparisons(attached):
    base, half, stiff = stiffness_cases(attached.case)
    np.testing.assert_allclose(base.loads, 2 * half.loads)
    np.testing.assert_array_equal(base.loads, stiff.loads)
    assert stiff.plate_scale == stiff.collateral_scale == 2
    reports = [dict(metrics=dict(hyperextension_deg=x)) for x in (8, 6, 7)]
    assert stiffness_comparison(reports)["ok"]
    for i in (1, 2):
        wrong = reports.copy()
        wrong[i] = reports[0]
        assert not stiffness_comparison(wrong)["ok"]


@pytest.mark.parametrize("name", PASSIVE)
def test_attachment_moment_matches_negative_energy_derivative(attached, name):
    # 数学的対照。既知の変形に遠位端だけの微小回転を重ね、独立に仕事を差分検算。
    d = attached
    grid = d.sheets[name]
    xyz = np.concatenate([part[0] for part in d.pieces.values()])
    elems = d.mesh.find(f"Elements[@name='{name}']")
    nodes = np.array([e.text.split(",") for e in elems], dtype=int) - 1
    ref = xyz[nodes]
    grad, vol = constitutive.gradients(ref)
    axis = ref[:, 1] - ref[:, 0]
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    _, _, params = constitutive.material(d.mat.find(f"material[@name='{name}']"))
    end = grid.nodes[:, :, -1].ravel() - 1

    def energy(u):
        return constitutive.element_values(grad, vol, u[nodes], axis, *params)[1]

    u = np.zeros_like(xyz)
    u[end] = rotate(xyz[end], -0.25) - xyz[end]
    domain = list(d.pieces).index(name) + 1
    fields = {("displacement", 0): u[None], ("element strain energy", domain): energy(u)[None, :, None]}
    torque, stretch, error = distal_response(d, fields, name)
    assert torque[0] > 0 and stretch[0] > 1 and error < 1e-12
    step = 1e-6
    work = []
    for sign in (-1, 1):
        delta = u.copy()
        delta[end] = rotate((xyz + u)[end], np.rad2deg(sign * step)) - xyz[end]
        work.append(energy(delta).sum())
    assert torque[0] == pytest.approx((work[0] - work[1]) / (2 * step), rel=1e-6)


def test_extension_check_needs_both_contributions_and_rebound():
    records = [
        dict(
            supports=key,
            metrics=dict(hyperextension_deg=angle, rebound_deg=1.0, hold_moment_N_mm={n: 1.0 for n in names}),
        )
        for key, names, angle in zip(SUPPORTS, (PASSIVE, (PLATE,), COLLATERALS, ()), (3, 6, 8, 11), strict=True)
    ]
    assert extension_comparison(records)["ok"]
    records[0]["metrics"]["rebound_deg"] = 0
    assert not extension_comparison(records)["ok"]
    records[0]["metrics"]["rebound_deg"] = 1
    records[1]["metrics"]["hyperextension_deg"] = 11
    assert not extension_comparison(records)["ok"]
    records[1]["metrics"]["hyperextension_deg"] = 6
    records[0]["metrics"]["hold_moment_N_mm"][PLATE] = -1
    assert not extension_comparison(records)["ok"]


def test_previous_free_drive_input_replays_without_new_tissues(tmp_path):
    out = tmp_path / "old"
    jobs.prepare(out, [DriveCase(supports="none")])
    job, c, m = next(jobs.batches(out))
    for field in ("supports", "plate_scale", "collateral_scale"):
        m["case"].pop(field)
    (job / "case.json").write_text(json.dumps(m), "utf8")
    assert next(jobs.batches(out))[1] == c
    assert (job / "input/model.feb").read_bytes() == make_deck(c).xml()


@pytest.mark.parametrize("options", [{"supports": "bad"}, {"plate_scale": 0}, {"collateral_scale": -1}])
def test_reject_bad_tissue_options(options):
    with pytest.raises(ValueError):
        DriveCase(**options)
