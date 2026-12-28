"""広域の屈伸で角度を入力に使わず、全厚と全荷重経路を検査する。"""

import xml.etree.ElementTree as ET
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from fingersim.cli import main
from fingersim.fem import jobs
from fingersim.fem.model import make_deck
from fingersim.fem.pip.constitutive import gradients
from fingersim.fem.pip.drive import measured_dip
from fingersim.fem.pip.geometry import bones, dip_origin, rotate
from fingersim.fem.pip.metrics import overlap_limit
from fingersim.fem.pip.surfaces import surface
from fingersim.fem.pip.wide import WideCase
from fingersim.fem.pip.wide_study import clearance, corner_minimum, excursion, intersections


@pytest.fixture(scope="module")
def deck():
    return make_deck(WideCase())


def test_free_motion_loads(deck):
    root = ET.fromstring(deck.xml())
    assert root.findtext("Control/analysis") == "DYNAMIC"
    rigid = root.find("Rigid")
    assert {b.get("type") for b in rigid} == {"rigid_fixed", "rigid revolute joint", "rigid angular damper"}
    for b in rigid.findall("rigid_bc"):
        if int(b.findtext("rb")) != deck.rb["p1"]:
            assert b.find("Rv_dof") is None
    hinge = rigid.find("rigid_connector[@name='DIP']")
    assert {k.tag for k in hinge} == {
        "body_a",
        "body_b",
        "joint_origin",
        "rotation_axis",
        "transverse_axis",
        "laugon",
        "force_penalty",
    }
    assert np.array_equal(np.fromstring(hinge.findtext("joint_origin"), sep=","), deck.dip_axis)
    for bc in root.find("Boundary"):
        if bc.get("type") == "prescribed displacement":
            assert float(bc.findtext("value")) == 0
        else:
            assert bc.get("type") in {"rigid", "zero displacement"}
    sets = {g.get("name"): set(map(int, g.text.split(","))) for g in root.findall("Mesh/NodeSet")}
    loaded = set()
    for load in root.find("Loads"):
        assert load.get("type") == "nodal_force"
        loaded.update(sets[load.get("node_set")])
    tendons = ["fdp", "central", "fds_radial", "fds_ulnar", "band_radial", "band_ulnar"]
    assert loaded == set.union(*(set(deck.sheets[k].nodes[:, :, 0].flat) for k in tendons))
    assert not deck.case.loads[0].any() and (deck.case.loads >= 0).all()


def test_solid_volumes_and_attachments(deck):
    xyz = np.vstack([part[0] for part in deck.pieces.values()])
    assert len(deck.sheets) == 20 and set(deck.pairs) == set(deck.contacts)
    for k, s in deck.sheets.items():
        group = deck.mesh.find(f"Elements[@name='{k}']")
        conn = np.array([e.text.split(",") for e in group], int)
        assert group.get("type") == "hex8"
        assert s.nodes.shape[0] == 3 and s.h > 0
        assert gradients(xyz[conn - 1])[1].min() > 0
        np.testing.assert_allclose(xyz[s.nodes - 1], s.reference, atol=1e-10)
    p3 = set(np.concatenate(deck.anchors["p3"]))
    for name in ("terminal", "fdp", "dip_plate", "dip_collateral_radial", "dip_collateral_ulnar"):
        assert set(deck.sheets[name].nodes[:, :, -1].flat) <= p3
    for side in ("radial", "ulnar"):
        band = deck.sheets["band_" + side].nodes
        assert set(deck.sheets["orl_" + side].nodes[:, :, -1].flat) <= set(band.flat)
        assert set(band[:, :, -1].flat) <= set(deck.sheets["terminal"].nodes[:, :, 0].flat)
    assert overlap_limit(deck, "fdp_a3") == pytest.approx(0.05 * min(deck.sheets["fdp"].h, deck.sheets["a3"].h))
    assert overlap_limit(deck, "terminal_p2") == pytest.approx(0.05 * deck.sheets["terminal"].h)


def test_surface_audit(deck):
    pytest.importorskip("igl")
    mesh = {k: surface(v.reference) for k, v in deck.sheets.items()}
    for b in bones(distal=True):
        mesh[b.name] = b.vertices, b.faces, b.vertices
    assert not list(intersections(mesh))
    # 人工的に既存の別組織の内部まで移し、未登録の接触も検出することを確認。
    g = deck.sheets["central"].reference
    assert list(intersections({"a": surface(g), "b": surface(g + [0, 0, 0.1])}))


def test_axis_reconstruction_and_bone_clearance(deck):
    pytest.importorskip("igl")
    _, m, p = bones(distal=True)
    axis = deck.dip_axis
    pip = np.array([0.0, 31.0, 62.0, 87.0, -12.0])
    dip = np.array([0.0, 41.0, 68.0, 82.0, -13.0])
    center = rotate(axis, pip)
    points = rotate(p.vertices - axis, (pip + dip)[:, None]) + center[:, None]
    result, measured, error = measured_dip(p.vertices, points - p.vertices, pip, axis=axis)
    np.testing.assert_allclose(result, dip, atol=1e-10)
    np.testing.assert_allclose(measured, center, atol=1e-10)
    assert max(error) < 1e-10

    def gap(origin, angle):
        v = rotate(p.vertices - origin, angle) + origin
        return clearance((m.vertices, m.faces, None), (v, p.faces, None))

    assert gap(dip_origin(), 80) <= 0
    assert min(gap(axis, a) for a in [-15, 0, 45, 80, 90]) > 0


def test_independent_excursions():
    t = np.arange(5.0)
    assert excursion(np.array([0, 80, 72, 20, -10]), t)["ok"]
    assert excursion(np.array([0, 68, 86, -12, -9]), t)["ok"]
    for angles in [[0, 79.999, 72, 8, -10], [0, -11, 85, 35, -9.999], [0, 80, 70, -9, 0]]:
        assert not excursion(np.array(angles), t)["ok"]


def test_a_folded_corner_can_pass_the_eight_integration_points():
    from fingersim.fem.contact_metrics import jacobian_minimum
    from fingersim.fem.solid import Solid

    z, y, x = np.indices((2, 2, 2), dtype=float)
    ref = np.stack((x, y, z), -1)
    grid = np.stack((ref, ref))
    grid[1, 1, 1, 1, 2] = -0.1
    assert min(jacobian_minimum(Solid(grid, None).layers[0])) > 0
    np.testing.assert_allclose(corner_minimum(grid), [1.0, -0.1])
    bounds = run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-ip-volume.py"))
    np.testing.assert_allclose(bounds["lower_bound"](grid), [1.0, -0.1])
    # 二次式の中央の Bernstein 係数は負でも、細分すると全域で正と分かる例。
    coeff = np.ones((3, 3, 3, 2))
    coeff[1, :, :, 0] = -0.5
    coeff[1, :, :, 1] = -1.5
    np.testing.assert_allclose(bounds["subdivided_bound"](coeff), [0.25, -0.25])


def test_oblique_proximal_fibres_can_turn(deck):
    fixed = set(np.concatenate(deck.anchors["p1"]))
    for side in ("radial", "ulnar"):
        edge = deck.sheets["orl_" + side].nodes[:, :, 0]
        assert set(edge.flat) & fixed == set(edge[:, 1])
        assert not set(edge[:, [0, -1]].flat) & fixed


def test_wide_cli(tmp_path):
    root = tmp_path / "wide"
    assert main(["fem", "ip-rom", str(root), "--prepare-only"]) == 0
    [(job, case, meta)] = jobs.batches(root)
    assert case == WideCase()
    assert (job / "input/model.feb").read_bytes() == make_deck(case).xml()
    assert meta["units"] == ["N", "mm", "s", "t"]
