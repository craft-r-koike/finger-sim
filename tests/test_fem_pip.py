"""右示指 PIP の初期配置、陰性対照、後処理の解析的な検算。"""

from __future__ import annotations

import base64
import csv
import gzip
import json
import os
import struct
import xml.etree.ElementTree as ET
from dataclasses import asdict, replace

import numpy as np
import pytest

from fingersim.cli import main
from fingersim.fem import jobs, xplt
from fingersim.fem.model import make_deck
from fingersim.fem.pip.comparison import Observation, compare, curve, trend
from fingersim.fem.pip.geometry import bones, contact_bone, footprints, rotate
from fingersim.fem.pip.mechanics import arc, crossings, generalized_inertia, plate_derivative, section, tissue_inertia
from fingersim.fem.pip.metrics import onset, percentile95, through_forces
from fingersim.fem.pip.model import DENSITY, STOPS, VARIANTS, PipCase, make_pip, mounting_path
from fingersim.fem.pip.surfaces import bone_gap, boundary, signed, surface, validate_assembly
from fingersim.fem.pip.viewer import RESOLUTION, encode


@pytest.mark.parametrize("increment", [2, 1, 0.5])
@pytest.mark.parametrize("angle", [15, 90])
@pytest.mark.parametrize("dynamic", [False, True])
def test_pip_angle_path(increment, angle, dynamic):
    c = PipCase(increment=increment, angle=angle, dynamic=dynamic)
    assert c.key == PipCase(**json.loads(json.dumps(asdict(c)))).key
    assert c.key != replace(c, load=0.5).key
    t = c.times
    assert np.all(np.diff(t) > 0)
    assert c.angles.shape == c.forces.shape == t.shape
    assert np.all(np.diff(c.forces[: c.preload + 1]) > 0)
    assert c.forces[0] == 0 and np.all(c.forces[c.preload :] == 1)
    assert np.all(c.angles[: c.preload + 1] == 0)
    path = c.angles[c.preload :]
    assert np.array_equal(path, path[::-1])
    assert np.max(abs(np.diff(path))) == increment
    for stop in STOPS:
        if stop <= angle:
            assert np.sum(path == stop) == (1 if stop == angle else 2)
    if dynamic:
        np.testing.assert_allclose(abs(np.diff(path)) / np.diff(t[c.preload :]), 90)
        assert t[-1] == pytest.approx((24 + 2 * angle) / 90)


@pytest.mark.parametrize(
    "invalid",
    [
        {"variant": "unknown"},
        {"level": True},
        {"solid_layers": 1},
        {"test": "F09"},
        {"load": np.nan},
        {"shift": np.inf},
        {"bone_level": 3},
        {"increment": 1.1},
        {"angle": 95},
        {"mu": 0.1},
        {"fds_load": 0.1},
        {"reverse": 1},
        {"extension": -1},
        {"penalty": 0},
        {"dynamic": True, "mu": -0.1},
        {"traction": "area"},
        {"slip_x": True},
        {"variant": "flexors", "slip_x": 1},
        {"sheath_scale": 2},
        {"variant": "flexors", "sheath_scale": np.inf},
        {"variant": "flexors", "traction": "uniform"},
        {"variant": "flexors", "extensor_profile": "qian"},
        {"extensor_profile": "unknown"},
    ],
)
def test_pip_invalid(invalid):
    with pytest.raises(ValueError):
        PipCase(**invalid)


def test_ct_scale_orientation_closed_surface_and_registration():
    p, m = bones()
    for b, n in ((p, 2021), (m, 1227)):
        assert b.vertices.shape == (n, 3)
        assert len(b.faces) == 2 * n - 4
        assert not b.vertices.flags.writeable
        assert 20 < np.ptp(b.vertices[:, 0]) < 50
        old = area(b)
        for level in (1, 2):
            q = contact_bone(b.name, level)
            assert len(q.vertices) > n and len(q.faces) == 2 * len(q.vertices) - 4
            assert area(q) == pytest.approx(old, rel=1e-10)
            validate_closed(q.faces)
    np.testing.assert_allclose(rotate([1, 2, 3], 90), [3, 2, -1], atol=1e-14)
    with pytest.raises(ValueError):
        m.surface(100.0, 0, dorsal=True)
    f = footprints()
    assert f["fds_radial"].x == pytest.approx(9.65547, abs=1e-4)
    assert f["fds_ulnar"].x == pytest.approx(9.74555, abs=1e-4)
    assert f["fds_radial"].width == 1.96 and f["fds_ulnar"].length == 5.52
    assert np.all(f["central"].grid()[..., 2] > 0)
    assert np.all(f["fds_ulnar"].grid()[..., 2] < 0)


def area(b):
    a, x, y = b.vertices[b.faces].transpose(1, 0, 2)
    return np.linalg.norm(np.cross(x - a, y - a), axis=1).sum() / 2


def validate_closed(f):
    edges = np.stack([f, np.roll(f, -1, axis=1)], -1).reshape(-1, 2)
    unique, count = np.unique(edges, axis=0, return_counts=True)
    assert np.all(count == 1)
    assert np.array_equal(unique, np.unique(edges[:, ::-1], axis=0))


def test_bones_do_not_cross_at_saved_angles():
    pytest.importorskip("igl")
    assert min(bone_gap(t) for t in STOPS) > 0.1


def test_triangle_clearance_includes_interior_of_skew_edges_and_crossing():
    pytest.importorskip("igl")
    from fingersim.fem.pip.surfaces import closest_triangles

    a = np.array([[-2, 0, 0], [2, 0, 0], [0, -1, -1]], float)
    b = np.array([[0, -2, 1], [0, 2, 1], [1, 0, 2]], float)
    gap, (i, j, p, q) = closest_triangles(np.stack([a - 10, a]), np.stack([b, b + 10]), 1.5)
    assert (i, j) == (1, 0) and gap == pytest.approx(1)
    np.testing.assert_allclose(p, [0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(q, [0, 0, 1], atol=1e-12)
    b[:, 2] -= 1.5
    assert closest_triangles(a[None], b[None], 1.5)[0] < 1e-10


def test_unmeasured_angle_rotation_bound(monkeypatch):
    pytest.importorskip("igl")
    from fingersim.fem.pip import surfaces

    rows = surfaces.bone_clearance()
    row = next(rows)
    p, q = bones()
    motion = np.linalg.norm(q.vertices - rotate(q.vertices, 0.125), axis=1).max()
    assert row["rotation_bound_mm"] == pytest.approx(motion)
    assert row["separated"] and row["lower_bound_mm"] > 0
    assert row["triangle_gap_mm"] == pytest.approx(row["lower_bound_mm"] + motion)
    # 隙間が角度間の移動量以下なら、離れているとの判定をしない。
    monkeypatch.setattr(surfaces, "closest_triangles", lambda *_: (motion / 2, (0, 0, p.vertices[0], q.vertices[0])))
    assert not next(rows)["separated"]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("layers", [0, 2])
def test_assembly_and_materials(variant, layers):
    pytest.importorskip("igl")
    d = make_deck(PipCase(variant=variant, solid_layers=layers))
    gaps = validate_assembly(d)
    assert min(gaps.values()) >= -1e-6
    root = ET.fromstring(d.xml())
    assert d.xml() == make_deck(d.case).xml()
    assert root.findtext("Control/analysis") == "STATIC"
    assert root.findtext("Control/time_stepper/dtforce") == "1"
    assert all(p.findtext("laugon") == "0" for p in d.contact)
    for name, sheet in d.sheets.items():
        mat = root.find(f"Material/material[@name='{name}']")
        assert float(mat.findtext("density")) == DENSITY
        axis = mat.find("solid[@type='fiber-exp-pow']/fiber")
        assert axis.text == ("1,4" if sheet.axis == 1 else "1,2")
        assert sheet.nodes.shape[0] == layers + 1
        assert root.find(f"Mesh/Elements[@name='{name}']").get("type") == ("hex8" if layers else "q4eas")
    assert len(root.findall("Mesh/Surface/tri3")) > 1000
    if d.case.volar:
        pulley = d.sheets["a3"]
        assert pulley.axis == 1
        assert d.contacts["fdp_a3"][1][1] == (not layers)
        assert d.contacts["fds_radial_fdp"][0][1] == (not layers)
        assert d.contacts["fds_ulnar_fdp"][0][1] == (not layers)
        assert np.array_equal(d.contacts["fdp_a3"][1][0], d.sheets["fdp"].surface(True))
        assert all(len(ids) == 2 * pulley.nodes.shape[2] * (layers + 1) for ids, _, _, u, _ in d.supports if u == 0.5)
    else:
        assert len(root.findall("Rigid/rigid_load")) == 1
        assert root.findtext("Rigid/rigid_load/value") == "-1"
        central = d.sheets["central"].nodes[:, :, -1]
        assert any(np.isin(ids, central).any() for ids, *_ in d.supports) == (variant != "central-release")
        band = d.sheets["band_radial"].nodes
        for other, reason in [("triangle", "triangle-release"), ("retinaculum_radial", "transverse-release")]:
            assert bool(np.intersect1d(band, d.sheets[other].nodes).size) == (variant != reason)


@pytest.mark.parametrize("case", [PipCase(variant="flexors"), PipCase(), PipCase(extensor_profile="qian")])
def test_pip_same_surface_in_shell_and_layered_solid(case):
    d = make_pip(case)
    e = make_pip(replace(d.case, solid_layers=4))
    for name, s in d.sheets.items():
        np.testing.assert_array_equal(s.reference, e.sheets[name].reference[[0, -1]])


def test_extensor_profile_keeps_bone_section_and_material(tmp_path):
    pytest.importorskip("igl")
    from fingersim.fem.pip.registration import registration

    assert PipCase().key == "P01-intact-L0-shell-650f440b49"
    path = tmp_path / "thickness"
    cmd = ["fem", "prepare", "P01", "--out", str(path), "--extensor-profile", "qian"]
    assert main([*cmd, "--variant", "flexors"]) == 2
    assert main(cmd) == 0
    job, c, _ = next(jobs.batches(path))
    assert c == PipCase(extensor_profile="qian")
    thick = json.loads((job / "input/registration.json").read_bytes())
    d = make_pip(replace(c, extensor_profile="fitted"))
    thin = registration(d, validate_assembly(d))
    assert thick["bones"] == thin["bones"]
    assert 0.01 < thick["initial_min_distances_mm"]["central_p2"] < 0.02
    for name, h in (("central", 0.62), ("band_radial", 0.5), ("band_ulnar", 0.5)):
        a, b = thin["tissues"][name], thick["tissues"][name]
        assert a["thickness_mm"] == h and b["thickness_mm"] == 1.2
        assert a["material"] == b["material"] and "PMC5034858" in b["thickness_source"]
    for r in (thick, thin):
        foot = r["tissues"]["central"]["footprint"]
        assert foot["nominal_dorsal_clearance_mm"] == 0.12
        assert foot["max_contour_fit_error_mm"] < 0.011
    t = make_pip(c).sheets["central"].reference[-1]
    np.testing.assert_allclose(t - [0, 0, 1.2 - 0.62], d.sheets["central"].reference[-1])
    fine = make_pip(replace(c, level=2))
    assert validate_assembly(fine)["central_p2"] > 0.01
    np.testing.assert_allclose(fine.sheets["central"].reference[-1, ::4, ::4], t)


@pytest.mark.parametrize("layers", [0, 2])
def test_through_contact_uses_two_surfaces_and_the_deformed_director(layers):
    d = make_pip(PipCase(variant="flexors", solid_layers=layers))
    s = d.sheets["fdp"]
    grid = np.array([s.reference, rotate(s.reference, 70)])
    fields = {("fs front contact", 0): np.zeros((2, d.n, 3))}
    if not layers:
        fields["fs back contact", 0] = np.zeros((2, d.n, 3))
    i, j = 8, 36
    normal = grid[:, -1, i, j] - grid[:, 0, i, j]
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    shear = np.cross(normal, [0, 1, 0])
    fields["fs front contact", 0][:, s.nodes[-1, i, j] - 1] = -0.25 * normal + shear
    bottom = "fs front contact" if layers else "fs back contact"
    fields[bottom, 0][:, s.nodes[0, i, j] - 1] = 0.5 * normal - shear
    push = through_forces(s, fields, grid)
    np.testing.assert_allclose(push[:, :, i, j], [[0.25, 0.5], [0.25, 0.5]])
    assert np.count_nonzero(push) == 4
    fields[bottom, 0][1, s.nodes[0, i, j] - 1] *= -1
    push = through_forces(s, fields, grid)
    assert push[1, 1, i, j] == pytest.approx(-0.5)
    grid[0, -1, i, j] = grid[0, 0, i, j]
    with pytest.raises(ValueError, match="表裏"):
        through_forces(s, fields, grid)


def test_pip_force_grips_and_reverse():
    d = make_pip(PipCase(variant="flexors", dynamic=True, mu=0.04, load=0.5))
    r = make_pip(replace(d.case, reverse=True))
    for i, name in enumerate(("fdp", "fds_radial", "fds_ulnar")):
        total = sum(w.sum() for ids, _, w in d.grips if np.isin(ids[0, 0], d.sheets[name].nodes))
        assert total * d.case.load == pytest.approx((0.5, 0.35, 0.35)[i])
    for key in ("fdp_a3", "fds_ulnar_fdp", "fds_radial_fdp"):
        for a, b in zip(d.contacts[key], reversed(r.contacts[key]), strict=True):
            np.testing.assert_array_equal(a[0], b[0])
            assert a[1] == b[1]
    assert d.forces[-1] == 0.5
    assert any(x.findtext("fric_coeff") == "0.04" for x in d.contact)
    assert all(b[3] == 1.0 or b[3] == 0.5 for b in d.supports)


def test_slip_projection_only_adds_a_plot_field():
    from fingersim.fem.pip.metrics import weighted_slip
    from fingersim.fem.pip.study import plan

    base = plan()["volar"]
    extra = plan("slip")["volar_dx"]
    assert replace(base, slip_x=True) == extra
    assert extra.key != base.key
    x = ET.fromstring(make_pip(extra).xml())
    plot = x.find("Output/plotfile")
    plot.remove(plot.find("var[@type='fs normal slip x']"))
    ET.indent(x)
    y = ET.fromstring(make_pip(base).xml())
    ET.indent(y)
    assert ET.tostring(x) == ET.tostring(y)
    weighted = np.array([[0, 0], [1, 0], [-0.2, -0.4], [0.0, 0], [0.2, 0.4]])
    total = np.array([0.0, 1, 3, 0, 3])
    step, net = weighted_slip(weighted, total, 1)
    _, travel = weighted_slip(abs(weighted), total, 1)
    np.testing.assert_allclose(step, [0, 1, -0.2, 0, 0.2])
    np.testing.assert_allclose(net, [0, 0, -0.2, -0.2, 0])
    assert travel[-1] == pytest.approx(0.4)


def test_nodal_traction_nonuniform_sections():
    from fingersim.fem.pip.model import traction_weights

    # 幅と厚みの両方が不均一な格子。矩形の面積と重心で検算する。
    end = np.zeros((3, 4, 3))
    end[..., 1] = [0, 1, 4, 8]
    end[..., 2] = np.array([0, 0.5, 2])[:, None]
    w = traction_weights(end)
    assert w.sum() == pytest.approx(1)
    assert w[:, 0].sum() == pytest.approx(1 / 16)
    assert np.einsum("ij,ijk->k", w, end) == pytest.approx([0, 4, 1])
    with pytest.raises(ValueError):
        traction_weights(0 * end)


@pytest.mark.parametrize("layers", [0, 2])
def test_section_area_distribution_and_material_control(layers):
    from fingersim.fem.pip.model import traction_weights

    case = PipCase(variant="flexors", solid_layers=layers, traction="area", sheath_scale=2)
    d = make_pip(case)
    for name in ("fdp", "fds_radial", "fds_ulnar"):
        s = d.sheets[name]
        target = traction_weights(s.reference[:, :, 0]) * (1 if name == "fdp" else 0.35)
        for ids, bottom, weights in d.grips:
            if ids.flat[0] == s.nodes.flat[0]:
                actual = target if layers else target[[int(not bottom)]]
                np.testing.assert_allclose(weights, actual)
    # 自動ペナルティと材料の同時変更で、A3 側の実効接触係数を変えない。
    a3 = d.mat.find("material[@name='a3']")
    assert float(a3.findtext("solid/E")) == 24.0
    assert float(a3.findtext("solid/ksi")) == 320.0
    assert float(d.contact[2].findtext("penalty")) * case.sheath_scale == pytest.approx(
        float(d.contact[0].findtext("penalty"))
    )
    assert case.key != replace(case, traction="parametric").key
    assert case.key != replace(case, sheath_scale=1.0).key


@pytest.mark.parametrize("fault", ["missing", "winding", "volume", "wrong-side", "attachment", "overlap", "support"])
def test_pip_negative_controls(fault):
    pytest.importorskip("igl")
    d = make_pip(PipCase(variant="flexors"))
    if fault == "missing":
        d.mesh.remove(d.mesh.find("Surface"))
    if fault == "winding":
        face = d.mesh.find("Surface/quad4")
        face.text = ",".join(reversed(face.text.split(",")))
    if fault == "volume":
        s = d.sheets["fdp"]
        s.reference = s.reference[::-1]
    if fault == "wrong-side":
        d.sheets["fds_radial"].reference[..., 1] -= 4.0
    if fault == "attachment":
        d.sheets["fds_radial"].reference[:, :, -1, 0] += 0.2
    if fault == "overlap":
        d.sheets["fdp"].reference[..., 2] -= 0.45
    if fault == "support":
        d.supports.pop()
    with pytest.raises(ValueError):
        validate_assembly(d)


def test_pip_cli_roundtrip(tmp_path):
    pytest.importorskip("igl")
    path = tmp_path / "test"
    cmd = ["fem", "prepare", "P01", "--out", str(path)]
    assert main([*cmd, "--variant", "flexors", "--mu", ".04"]) == 2
    assert main([*cmd, "--variant", "flexors", "--dynamic", "--mu", ".04", "--angle", "15", "--increment", "1"]) == 0
    job, c, m = next(jobs.batches(path))
    assert c == PipCase(variant="flexors", angle=15, increment=1, dynamic=True, mu=0.04)
    assert (job / "input/model.feb").read_bytes() == make_pip(c).xml()
    with pytest.raises(ValueError, match="単位"):
        jobs.read_trial(job, c, dict(m, units=["N", "m", "s", "t"]))
    (job / "input/model.feb").write_text("x")
    with pytest.raises(ValueError, match="ハッシュ"):
        jobs.read_trial(job, c, m)


def test_solver_state_times(tmp_path):
    def field(tag, data):
        return struct.pack("<II", tag, len(data)) + data

    def state(t):
        return field(0x02000000, field(0x02010000, field(0x02010002, struct.pack("<f", t))))

    f = tmp_path / "states"
    f.write_bytes(b"BEF\0" + b"".join(state(t) for t in (0, 0.05, 0.1, 0.2)))
    t, i = xplt.state_times(f, np.array([0, 0.1, 0.2]))
    assert t == pytest.approx([0, 0.05, 0.1, 0.2])
    assert i.tolist() == [0, 2, 3]
    with pytest.raises(ValueError):
        xplt.state_times(f, np.array([0, 0.125, 0.2]))
    f.write_bytes(f.read_bytes()[:-1])
    with pytest.raises(ValueError):
        xplt.state_times(f, np.array([0, 0.2]))


def test_streaming_chunks_and_truncated_block():
    from io import BytesIO

    header = b"BEF\0" + struct.pack("<II", 10, 4) + b"test" + struct.pack("<II", 11, 2)
    blocks = xplt.file_chunks(BytesIO(header + b"ok"))
    assert [(i, bytes(x)) for i, x in blocks] == [(10, b"test"), (11, b"ok")]
    with pytest.raises(ValueError, match="truncated"):
        list(xplt.file_chunks(BytesIO(header)))


def test_interruption_diagnostic_never_supplies_a_cycle(monkeypatch):
    from fingersim.fem.pip.metrics import interrupted

    deck = make_pip(PipCase())
    monkeypatch.setattr(xplt, "saved_times", lambda _: np.array([0, 1, 2]))
    with pytest.raises(ValueError, match="最終収束"):
        interrupted(deck, None, [1.0])
    assert len(deck.times) == len(deck.case.times)


def test_interrupted_overlap_keeps_first_excess_separate_from_final_state(monkeypatch):
    from fingersim.fem.pip import surfaces

    deck = make_pip(PipCase(variant="central-release"))
    n = deck.case.preload + 4
    deck.set_steps(deck.times[:n], np.arange(n))
    # 最初の超過、最悪値、最後の状態はすべて別。最後は側索が離れている。
    sequence = iter([0.0] * (n - 3) + [-0.04, -0.45, 0.02])

    def scan(_grids, _angle, *, bone_meshes):
        assert bone_meshes is None
        yield "retinaculum_radial", "band_radial", next(sequence), np.ones(3)
        yield "central", "p2", -0.01, np.zeros(3)

    monkeypatch.setattr(surfaces, "scan", scan)
    monkeypatch.setattr(surfaces, "bone_gap", lambda _: 0.2)
    pairs, _, limits = surfaces.penetration(deck, {}, interrupted=True)
    key = "retinaculum_radial_into_band_radial"
    assert not pairs["ok"] and limits[-1] < 1
    assert set(pairs["last_pairs"]) == {"central_into_p2"}
    assert pairs["pairs"][key]["mm"] == 0.45
    start = pairs["first_excess"][key]
    assert start["mm"] == 0.04 and start["phase"] == "flexion"
    assert (start["previous_angle_deg"], start["angle_deg"]) == (0, 2)


def test_last_distortion_tracks_the_affected_layer():
    from fingersim.fem.pip.metrics import last_distortion

    z, y, x = np.mgrid[:3, :4, :5]
    grid = np.stack([x, y, z], -1).astype(float)
    v = np.stack([grid, grid])
    w = v.copy()
    w[1, -1, -1, 0, 2] -= 0.5
    last = last_distortion({"flat": v, "pinch": w})
    assert last["tissue"] == "pinch" and last["layer_row_column"] == [1, 2, 0]
    assert last["minimum_volume_ratio"] == pytest.approx(1 - 0.5 * (0.5 + 0.5 / np.sqrt(3)) ** 2)


def test_surface_orientation_and_quantization():
    pytest.importorskip("igl")
    z, y, x = np.mgrid[:3, :4, :5]
    grid = np.stack((x, y, z), -1).astype(float)
    v, f, _ = surface(grid)
    validate_closed(f)
    assert len(boundary((3, 4, 5))[0]) == 54
    np.testing.assert_allclose(signed(np.array([[2.0, 2.0, 1.0], [2.0, 2.0, 4.0]]), v, f), [-1.0, 2.0])
    frames = np.stack([grid - 40.0, grid + 0.567, grid - 1])
    delta = np.frombuffer(gzip.decompress(base64.b64decode(encode(frames))), dtype="<i2").reshape(frames.shape)
    np.testing.assert_allclose(delta.cumsum(axis=0, dtype=np.int16) / RESOLUTION, frames, atol=0.001001)
    with pytest.raises(ValueError):
        encode(frames + 120)


def test_pseudonormal_correction_requires_outside_box_and_zero_winding(monkeypatch):
    igl = pytest.importorskip("igl")
    z, y, x = np.mgrid[:3, :4, :5]
    v, f, _ = surface(np.stack((x, y, z), -1).astype(float))
    p = np.array([[2.0, 2.0, 1.0], [2.0, 2.0, 4.0]])
    monkeypatch.setattr(igl, "signed_distance", lambda *_: (np.array([-1.0, -2.0]),))
    np.testing.assert_allclose(signed(p, v, f), [-1.0, 2.0])
    monkeypatch.setattr(igl, "winding_number", lambda *_: np.array([1.0]))
    with pytest.raises(ValueError, match="巻き数"):
        signed(p, v, f)


def test_objective_arc_and_virtual_work():
    grid = make_pip(PipCase(variant="flexors")).sheets["a3"].reference.mean(0)
    angle = np.arange(0, 91, 15.0)
    x = mounting_path(grid, angle[:, None, None], 0.5)
    assert np.ptp(arc(x)) < 1e-10
    mid = x.reshape(len(angle), -1, 3)
    delta = 1e-5
    a, b = (mounting_path(grid, (angle + np.rad2deg(s * delta))[:, None, None], 0.5) for s in [1, -1])
    derivative = (a - b).reshape(mid.shape) / (2 * delta)
    np.testing.assert_allclose(derivative, plate_derivative(mid, angle), atol=1e-8)


def test_section_under_uniform_stress_and_mass():
    z, y, x = np.mgrid[:3, :4, :5]
    grid = np.stack([x, y, z], -1).astype(float)
    current = grid[None] + np.array([[0, 0, 0], [1, 0, 0]])[:, None, None, None]
    stress = np.zeros((2, 2, 3, 4, 6))
    stress[..., 0] = 2
    f, m, t = section(current, stress, np.array([0, 1]), np.array([0.5, 0.5]))
    np.testing.assert_allclose(f, [[12, 0, 0]] * 2)
    np.testing.assert_allclose(m, [[0, 12, -18]] * 2)
    np.testing.assert_allclose(t, [12, 12])
    force = tissue_inertia(current, np.array([0.0, 1.0]))
    np.testing.assert_allclose(force[1].sum((0, 1, 2)), [2 * DENSITY * 24, 0, 0], atol=1e-15)


def test_consistent_mass_across_time_chunks():
    z, y, x = np.mgrid[:3, :4, :5]
    grid = np.stack([x, y, z], -1).astype(float)
    times = np.linspace(0, 2, 37) ** 1.1
    trajectory = np.stack([np.sin(times), times**2, 2 * times**3], -1)
    current = grid[None] + trajectory[:, None, None, None]
    force = tissue_inertia(current, times)
    accel = generalized_inertia(trajectory, times)
    np.testing.assert_allclose(force.sum((1, 2, 3)), DENSITY * 24 * accel, atol=1e-17)
    np.testing.assert_allclose(force[:, 0, 0, 0], DENSITY * accel / 8, atol=1e-17)


def test_crossing_multiple_and_lost():
    line = np.zeros((4, 4, 3))
    line[:, :, 0] = [[-1, 0, 1, 2], [-1, 1, -1, 1], [-2, -1, -0.4, -0.1], [1, 0.2, -0.5, -1]]
    j, u, ok = crossings(line, np.zeros(4))
    assert ok.tolist() == [True, False, False, False]
    assert j[0] == 1 and u[0] == 0


def test_pressure_and_onset():
    v = percentile95(np.array([[0.0, 0.0], [1.0, 10.0], [0.5, 0.5]]), np.array([[0.0, 0.0], [30.0, 1.0], [0.1, 0.9]]))
    assert np.isnan(v[0]) and v[1] == pytest.approx(1 / 30) and v[2] == 5
    assert onset(np.arange(6), np.array([0.0, 0.002, 0.0, 0.001, 0.01, 0.1])) == [3.0, 4.0]
    assert onset(np.arange(2), np.array([0.0, 0.002])) is None


def test_pressure_face_at_exact_five_percent_and_zero_area():
    from fingersim.fem.pip.pressure import distribution

    load, area = np.array([0.0, 19.0, 6.0]), np.array([0.0, 19.0, 1.0])
    p95 = percentile95(load[None], area[None])[0]
    dist = distribution(load, area, load, p95)
    assert p95 == 1.0 and 0 not in dist
    assert dist[2]["cumulative_area_fraction"] == 0.05
    assert dist[1]["p95_face"] and not dist[2]["p95_face"]
    with pytest.raises(ValueError, match="P95"):
        distribution(load, area, load, 6.0)


def test_pressure_trace_matches_primary_faces_and_keeps_separation():
    from fingersim.fem.pip.pressure import trace

    a = PipCase(variant="flexors", solid_layers=4)
    b = replace(a, solid_layers=8)
    records = {k: Observation(c, {}, np.array([0.0, 90.0, 0.0]), {}) for k, c in (("a", a), ("b", b))}
    diff = dict(defined=True, branch="extension", angle_deg=0, first_value=0.5, second_value=1.0)
    pair = dict(first=a.key, second=b.key, axis="solid_layers", inputs_accepted=True, curves={"fdp_a3_p95_MPa": diff})
    data = dict(pairs=[pair], names={a.key: "a", b.key: "b"})
    ref = np.zeros((2, 4, 3))
    faces = {}
    for c, i, load in ((a, 1, 0.5), (b, 0, 1.0)):
        w = np.zeros((3, 2))
        w[2, i] = 1
        faces[c.key] = {"fdp_a3": (ref.copy(), [w * load, w, w * load])}
    rows = list(trace(data, records, faces))
    assert [(r["face_id"], r["name"], r["p95_face"]) for r in rows] == [
        (1, "a", False),
        (1, "b", True),
        (2, "a", True),
        (2, "b", False),
    ]
    assert "mean_MPa" not in rows[0] and rows[2]["mean_MPa"] == 0.5
    faces[b.key]["fdp_a3"][0][0, 0, 0] += 0.001
    with pytest.raises(ValueError, match="主面"):
        list(trace(data, records, faces))


def test_comparison_rejects_multiple_changes_and_detects_bad_trend():
    c = PipCase()
    a = Observation(c, {"status": "failed"}, np.array([]), {})
    assert not compare(a, replace(a, case=replace(c, level=1)), "level")["ok"]
    with pytest.raises(ValueError):
        compare(a, replace(a, case=replace(c, level=1, load=0.5)), "level")
    axis = [(0, 0.0), (0, 90.0), (1, 0.0)]
    d = curve([0, 1.02, 0.5], [0, 1.0, 0.4], 0.03, 0.001, "transfer", axis)
    assert not d["ok"] and d["branch"] == "extension"
    assert d["first_value"] == 0.5 and d["second_value"] == 0.4
    older = {"curves": {"x": d}, "inputs_accepted": True}
    newer = {"curves": {"x": dict(d, ok=True, max_abs=0.11)}, "inputs_accepted": True}
    assert not trend(older, newer)["ok"]
    with pytest.raises(ValueError):
        curve([0], [0, 1], 0.03, 0.001, "transfer", axis)


@pytest.mark.skipif(not os.environ.get("FEBIO4_CONTACT"), reason="requires FEBio 4.13 contact R5")
@pytest.mark.slow
def test_small_pip_cycle(tmp_path):
    pytest.importorskip("igl")
    h5py = pytest.importorskip("h5py")
    d = tmp_path / "pip"
    assert main(["fem", "pip-study", str(d), "--suite", "small", "--threads", "2", "--fields"]) == 0
    assert json.loads((d / "analysis/p02.json").read_bytes())["p01_ok"]
    assert (d / "analysis/contacts.csv").is_file()
    html = (d / "analysis/pip.html").read_text("utf8")
    assert "<!-- DATA -->" not in html and "<script src=" not in html
    data = json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    records = {r["summary"]["id"]: r for r in data["records"]}
    assert len(records) == data["study"]["completed"] == 2
    with (d / "analysis/angles.csv").open(encoding="utf8") as f:
        angles = list(csv.DictReader(f))
    for row in angles:
        if row["name"] == "volar_15":
            losses = [float(row[f"{pair}_friction_N_mm"]) for pair in ("fds_radial_fdp", "fds_ulnar_fdp", "fdp_a3")]
            assert min(losses) >= 0
            assert sum(losses) == pytest.approx(float(row["friction_loss_N_mm"]), abs=1e-12)
        # 仕事と摩擦は無荷重時から、蓄積エネルギーは初期無応力・静止の設定で確認。
        energy = sum(float(row[k]) for k in ("elastic_energy_N_mm", "kinetic_N_mm", "friction_loss_N_mm"))
        assert float(row["external_work_N_mm"]) - energy == pytest.approx(float(row["energy_residual_N_mm"]), abs=1e-10)
    for job, c, _ in jobs.batches(d):
        with h5py.File(job / "results/fields.h5") as h:
            ix = h["mandatory_state"][:]
            np.testing.assert_allclose(h["angle_deg"][:][ix], c.angles)
            np.testing.assert_equal(records[c.key]["series"]["angle_deg"], c.angles[c.preload :])
            if c.volar:
                force = h["derived/fdp/inward_contact_N"][:]
                count = (force[:, :, 1:-1, 1:-1] > 1e-6).all(axis=1).sum((1, 2))
                np.testing.assert_array_equal(count, h["series/fdp_double_contact_nodes"][:])
                strain = h["derived/a3/circumferential_strain"][:]
                assert not strain[0].any() and np.isfinite(strain).all() and strain.max() > 0
                mesh = records[c.key]["mesh"]
                frames = ix[c.preload :]
                for tendon, tension in (("fdp", c.load), ("fds_radial", c.fds_load), ("fds_ulnar", c.fds_load)):
                    travel = h[f"series/{tendon}_excursion_mm"][:][frames]
                    work = h[f"series/{tendon}_grip_work_N_mm"][:][frames]
                    assert travel[0] == 0 and travel.max() > 0
                    np.testing.assert_allclose(tension * travel, work - work[0], atol=1e-7)
                    mark = h[f"series/{tendon}_marker_x_mm"][:][frames]
                    np.testing.assert_allclose(
                        h[f"series/{tendon}_travel_p0_mm"][:][frames], mark[0] - mark, atol=1e-10
                    )
                for p in (16, 8, 0):
                    u, r, v = [h[f"series/{t}_travel_p{p}_mm"][:] for t in ("fdp", "fds_radial", "fds_ulnar")]
                    delta = h[f"series/fdp_minus_fds_p{p}_mm"][:]
                    np.testing.assert_allclose(delta, u - 0.5 * (r + v), atol=1e-12)
                    assert delta[frames[0]] == 0
                push = np.frombuffer(gzip.decompress(base64.b64decode(mesh["fdp"]["push"])), "<f4")
                np.testing.assert_equal(push, force[frames].astype("<f4").ravel())
                raw = np.frombuffer(gzip.decompress(base64.b64decode(mesh["a3"]["strain"])), "<i2")
                display = raw.reshape(-1, *mesh["a3"]["shape"]).cumsum(axis=0) / data["strainScale"]
                np.testing.assert_allclose(display, strain[np.r_[0, frames]], atol=0.5 / data["strainScale"])
    assert main(["fem", "view", str(d), "--out", str(tmp_path / "pip.html")]) == 0


def test_stations_track_material_on_uneven_mesh_from_end_of_preload():
    from fingersim.fem.pip.mechanics import STATIONS, station_travel

    # 運動中の線は折り返し、同じ平面との交点が増える。標点は基準時だけで決まる。
    x = np.array([[-20, -14, -2, 8], [-22, -16, -4, 6], [-22, -19, -3, -8]], float)
    assert STATIONS == (16, 8, 0)
    travel = station_travel(x, 1)
    np.testing.assert_allclose(travel[:, 0], -2)
    np.testing.assert_equal(travel[:, 1], 0)
    np.testing.assert_allclose(travel[:, 2], [2, 1, 2])
    with pytest.raises(ValueError, match="標点"):
        station_travel(x[:, 1:], 1)
    with pytest.raises(ValueError, match="標点"):
        station_travel(x[:, [0, 2, 1, 3]], 1)


def test_flexor_excursion_keeps_loads_and_angular_domains_separate():
    from fingersim.fem.pip.excursion import comparison, measured_change

    case = PipCase(variant="flexors", increment=0.5)
    angles = case.angles[case.preload :]
    x = np.deg2rad(angles)
    curves = {"fdp_excursion_mm": 8 * x, "fds_radial_excursion_mm": 5 * x, "fds_ulnar_excursion_mm": 7 * x}
    for y in curves.values():
        y[angles > 80] += 5
        y[angles.argmax() + 1 :] *= 0.75
    obs = Observation(case, dict(status="completed"), angles, curves)
    fdp, fds = comparison(obs)
    for r, m in ((fdp, 8), (fds, 6)):
        assert r["slope_0_80_mm_per_rad"] == pytest.approx(m)
        assert r["r_squared"] == pytest.approx(1)
        assert r["change_15_60_mm"] == pytest.approx(m * np.pi / 4)
        assert r["excursion_90_mm"] == pytest.approx(m * np.pi / 2 + 5)
    assert fds["load_N"] == 2 * case.fds_load
    assert fdp["slope_difference_fraction"] == pytest.approx(8 / 10.71 - 1)
    # 2 次の式を各区間で Simpson 積分して照合。
    t = np.deg2rad([15, 37.5, 60])
    approx = (15.3 * t**2 - 18 * t + 14.5) @ [1, 4, 1] * (np.pi / 4) / 6
    assert fdp["franko_fit_15_60_mm"] == pytest.approx(approx)
    with pytest.raises(ValueError, match="角度域"):
        measured_change("fdp", 0, 80)
    assert not list(comparison(replace(obs, row=dict(status="rejected"))))
    for c in (PipCase(), replace(case, angle=15), replace(case, increment=2)):
        assert not list(comparison(replace(obs, case=c)))


def test_uneven_spacing_uses_reference_width():
    # 近位端だけ伸びる。幅の狭い 1/4 の区間は両端の平均値の 1/4 だけを全幅に寄与する。
    p = np.zeros((2, 2, 3, 3))
    p[..., 0] = [0.0, 1.0, 4.0]
    p[:, 1, :, 1] = 2
    p[1, 1, 0, 1] = 4
    np.testing.assert_allclose(arc(p), [2.0, 2.25])
    p[1, :, 2, 0] = 8
    np.testing.assert_allclose(arc(p), [2.0, 2.25])


def test_all_sides_sampled_and_intermediate_overlap_detected():
    from fingersim.fem.pip.surfaces import overlay_clearance

    pytest.importorskip("igl")
    z, y, x = np.mgrid[0:2, 0:3, 0:4]
    cube = np.stack([x, y, z], axis=-1).astype(float)
    _, q, _, sides = boundary(cube.shape[:-1])
    assert len(sides) == len(np.unique(sides, axis=0)) == 2 * len(q)
    close = np.stack([cube + [0, 0, 1.1]] * 2)
    across = np.stack([cube + [0.1, 0.1, -1.6], cube + [0.1, 0.1, 2.0]])
    fixed = {"a": np.stack([cube, cube])}
    near = overlay_clearance(fixed, {"b": close}, [0, 1])
    assert near["ok"] and near["closest"]["mm"] == pytest.approx(0.1)
    bad = overlay_clearance(fixed, {"b": across}, [0, 1])
    assert not bad["ok"] and bad["closest"]["mid_step"]
    with pytest.raises(ValueError):
        overlay_clearance(fixed, {"b": close}, [0])


def test_plate_sensitivity_and_exact_marker():
    from fingersim.fem.pip.viewer import material_sections

    c = PipCase(variant="flexors")
    other = replace(c, plate_travel=3.55)
    assert c.key != other.key and make_pip(c).xml() != make_pip(other).xml()
    with pytest.raises(ValueError):
        replace(c, plate_travel=np.nan)
    point = np.array([0, 2, -6])
    at90 = mounting_path(point, 90, 0.5, c.plate_travel)
    assert np.linalg.norm(at90 - mounting_path(point, 90, 0.5, other.plate_travel)) == pytest.approx(0.25)
    for s in make_pip(replace(c, solid_layers=2)).sheets.values():
        if s.axis != 2:
            continue
        x = s.reference[1, s.nodes.shape[1] // 2, :, 0]
        marks = material_sections(s.reference, volar=True)
        assert [m["x"] for m in marks] == [-16, -8, 0, 6]
        for mark in marks:
            j = int(mark["index"])
            assert x[j] + (mark["index"] - j) * (x[j + 1] - x[j]) == pytest.approx(mark["x"], abs=1e-10)


def test_pip_experiment_plans_and_input_registration(tmp_path):
    from fingersim.fem.pip import study
    from fingersim.fem.pip.comparison import SWEEPS
    from fingersim.fem.pip.model import baselines

    for s in study.SUITES:
        cases = study.plan(s)
        assert len(cases) == len({c.key for c in cases.values()})
    full = set(study.plan("full").values())
    for c in baselines():
        for key, values in SWEEPS.items():
            for v in values:
                assert replace(c, **{key: v}) in full
        assert replace(c, solid_layers=2, extension=4) in full
        assert replace(c, reverse=True) in full
    assert set(study.plan()).issubset(study.plan("full"))
    for name in ("dorsal_15", "central_free_15", "triangle_free", "transverse_free"):
        shell = study.plan("full")[name]
        assert {replace(shell, solid_layers=k) for k in (0, 2, 4, 8)} <= full
    for profile in ("fitted", "qian"):
        model = PipCase(extensor_profile=profile)
        assert {replace(model, solid_layers=n) for n in (0, 2, 4, 8)} <= full
        assert {replace(model, level=n) for n in (1, 2)} <= full
        for variant in ("intact", "central-release"):
            assert {replace(model, variant=variant, angle=15, solid_layers=n) for n in (0, 2)} <= full
    with pytest.raises(ValueError):
        study.plan("unknown")
    pytest.importorskip("igl")
    path = tmp_path / "small"
    assert main(["fem", "pip-study", str(path), "--prepare-only", "--suite", "small"]) == 0
    entries = list(jobs.batches(path))
    assert [c.angle for _, c, _ in entries] == [15, 15]
    for job, c, _ in entries:
        record = job / "input/registration.json"
        r = json.loads(record.read_bytes())
        assert r["case_id"] == c.key and r["axes"] == ["distal", "radial", "dorsal"]
        assert r["mounts"] and r["initial_load_N"] == 0
        for item in r["mounts"]:
            assert len(item["node_id"]) == len(item["reference_mm"])
    record.write_text("{}")
    with pytest.raises(ValueError, match="ハッシュ"):
        list(jobs.batches(path))


def test_contact_change_within_tolerance_and_loss():
    from fingersim.fem.pip.comparison import contact_changes

    a = np.arange(13)
    x = np.ones(len(a))
    y = x.copy()
    y[:2] = 0
    assert not contact_changes(x, y, a)
    y[4:9] = 0
    assert contact_changes(x, y, a) == [6]
    z = np.zeros_like(y)
    z[3] = 1
    assert not contact_changes(z, np.zeros_like(y), a)


def test_p02_full_sweep_uses_final_pair_and_records_rejected_inputs():
    from fingersim.fem.pip.comparison import criteria, evaluate

    c = PipCase()
    angles = c.angles[c.preload :]
    keys, _ = criteria(c, False)
    data = {k: np.ones_like(angles) for k in keys}
    data["p1_dorsal_normal_N"] = np.linspace(0, 2, len(angles))
    data["p1_dorsal_area_mm2"] = np.linspace(0, 0.3, len(angles))
    data["p1_dorsal_p95_MPa"][0] = np.nan
    obs = []
    for level, scale in enumerate((1.2, 1.01, 1.0)):
        signals = {**data, "holding_N_mm": np.full_like(angles, scale)}
        obs.append(Observation(replace(c, level=level), {"status": "completed"}, angles, signals))
    result = evaluate(obs)
    assert result["ok"] and not result["full_convergence"]
    assert not result["pairs"][0]["ok"] and result["pairs"][0]["diagnostic_only"]
    pressure = result["pairs"][0]["curves"]["p1_dorsal_p95_MPa"]
    assert pressure["first_normal_N"] == data["p1_dorsal_normal_N"][1]
    assert pressure["second_area_mm2"] == data["p1_dorsal_area_mm2"][1]
    assert result["scopes"][0]["required"]["level"]
    assert result["scopes"][0]["required"]["increment"] is None
    obs[0].row["status"] = "rejected"
    assert not evaluate(obs)["ok"]
    with pytest.raises(ValueError):
        evaluate([obs[0], obs[0]])


def test_signed_output_recalculation_does_not_hide_changes():
    from fingersim.fem.pip.comparison import projection_repeats
    from fingersim.fem.pip.study import plan

    cases = plan("full")
    for c in plan("slip").values():
        assert replace(c, slip_x=False) in cases.values()
    angles = np.array([0, 90, 0])
    signal = np.array([0.1, 0.3, 0.2])
    common = {"a3_extension_mm": signal, "fdp_a3_p95_MPa": np.array([np.nan, 0.3, np.nan])}
    a = Observation(cases["volar"], {"status": "completed"}, angles, common)
    signed = {
        part + "_slip_x" + suffix: np.zeros_like(angles)
        for part in ("fds_radial_fdp", "fds_ulnar_fdp", "fdp_a3")
        for suffix in ("_step_mm", "_mm")
    }
    b = Observation(cases["volar_dx"], {"status": "completed"}, angles, {**common, **signed})
    assert not projection_repeats([a])
    assert projection_repeats([b, a])[0]["ok"]
    b.series["a3_extension_mm"] = signal + [0, 0.01, 0]
    r = projection_repeats([a, b])[0]
    assert not r["ok"] and r["series"]["a3_extension_mm"]["failed_steps"] == [1]
    b.series.pop("fdp_a3_slip_x_mm")
    assert "reason" in projection_repeats([a, b])[0]


def test_reconstructed_slip_tracks_material_points_and_removes_rigid_rotation():
    pytest.importorskip("igl")
    from fingersim.fem.pip.sliding import relative_step

    y, x = np.mgrid[:3, :4]
    partner = np.stack((x, y, 0 * x), axis=-1).astype(float)
    orig = np.array([[0.35, 0.45, 0.2], [1.7, 1.2, 0.2]])
    weights = np.array([3.0, 1.0])
    both = np.stack((partner, partner))
    # 法線方向の移動は除き、逆向きでも経路長は相殺しない。
    slipped = orig + [[0.4, 0, -0.3], [-0.2, 0, 0.1]]
    distance, signed = relative_step(np.stack((orig, slipped)), both, weights)
    np.testing.assert_allclose([distance, signed], [0.35, 0.25])
    moved = np.stack((partner, rotate(partner, 65) + 4))
    points = np.stack((orig, rotate(orig, 65) + 4))
    np.testing.assert_allclose(relative_step(points, moved, weights), [0, 0], atol=1e-12)
    points[1] = rotate(slipped, 65) + 4
    np.testing.assert_allclose(relative_step(points, moved, weights), [0.35, 0.25 * np.cos(np.deg2rad(65))])
    assert not relative_step(points, moved, np.zeros(2)).any()


def test_a3_response_keeps_branches_and_excludes_bad_controls():
    from fingersim.fem.pip.study import plan, response_rows

    c = plan("cycle")["volar"]
    angles = np.array([0, 45, 90, 45, 0])

    def obs(case, extension, status="completed"):
        data = {k + "_slip_mm": angles for k in ("fds_radial_fdp", "fds_ulnar_fdp", "fdp_a3")}
        data["a3_extension_mm"] = np.array(extension)
        return Observation(case, {"status": status}, angles, data)

    rows = list(
        response_rows(
            {
                "high": obs(c, [0, 1, 4, 5, 0]),
                "low": obs(replace(c, load=0.5), [0, 1, 3, 2, 0]),
                "other": obs(replace(c, level=1), [5] * 5),
                "bad": obs(replace(c, fds_load=0.2), [8] * 5, "rejected"),
            }
        )
    )
    assert len(rows) == 1
    row = rows[0]
    assert (row["first"], row["second"]) == ("low", "high")
    assert row["delta_a3_peak_mm"] == 2 and row["largest_a3_delta_mm"] == 3
    assert row["angle_deg"] == 45 and row["phase"] == "extension"
    assert row["delta_a3_turn_mm"] == 1


def test_central_mesh_refinement_halves_every_edge():
    from fingersim.fem.pip.model import central_width

    first = central_width(PipCase(), 3.3)
    for level in (1, 2):
        c = PipCase(level=level)
        second = central_width(c, 3.3)
        np.testing.assert_allclose(second[::2], first)
        np.testing.assert_allclose(np.diff(second), np.repeat(np.diff(first) * 0.5, 2))
        legacy = replace(c, central_grid="cosine")
        assert legacy.key != c.key and np.min(np.diff(central_width(legacy, 3.3))) < np.min(np.diff(second))
        uniform = replace(c, central_grid="uniform")
        assert uniform.key != c.key
        np.testing.assert_allclose(np.diff(central_width(uniform, 3.3)), 3.3 / (12 * 2**level))
        first = second
    with pytest.raises(ValueError):
        PipCase(variant="flexors", level=1, central_grid="cosine")


def test_pulley_surface_color_uses_unrounded_material_lengths():
    from fingersim.fem.pip.mechanics import surface_strain
    from fingersim.fem.pip.viewer import STRAIN_SCALE

    # 周方向の列幅は 1 と 3。表側で長い側だけ延伸、裏側で短い側だけ圧縮。
    p = np.zeros((2, 2, 3, 4, 3))
    p[:, :, :, :, 0] = np.arange(4)
    p[:, :, :, :, 1] = np.array([0, 1, 4])[:, None]
    p[:, 1, :, :, 2] = 0.3
    p[1, 1, 2, :, 1] = 4.15
    p[1, 0, 0, :, 1] = 0.03
    stretch = surface_strain(p)
    np.testing.assert_allclose(stretch[1, 1, :, 0], [0, 0.0375, 0.05])
    np.testing.assert_allclose(stretch[1, 0, :, 0], [-0.03, -0.0075, 0])
    encoded = encode(stretch, STRAIN_SCALE)
    values = np.frombuffer(gzip.decompress(base64.b64decode(encoded)), dtype="<i2").reshape(stretch.shape)
    np.testing.assert_allclose(values.cumsum(0) / STRAIN_SCALE, stretch, atol=5e-5)
    p[0, 0, 0] = p[0, 0, 1]
    with pytest.raises(ValueError):
        surface_strain(p)


def test_inversion_line_search_changes_only_solver_option():
    base = PipCase(variant="central-release", solid_layers=2, section_order=4, tensor_penalty=True)
    check = replace(base, ls_check_jacobians=True)
    assert "ls_check_jacobians" not in base.input_parameters()
    assert check.key != base.key and PipCase(**check.input_parameters()) == check
    tree = ET.fromstring(make_pip(check).xml())
    solver = tree.find("Control/solver")
    flag = solver.find("ls_check_jacobians")
    assert flag.text == "1"
    solver[-2].tail = flag.tail
    solver.remove(flag)
    assert ET.tostring(tree) == ET.tostring(ET.fromstring(make_pip(base).xml()))
    for wrong in (1, "1"):
        with pytest.raises(ValueError, match="体積比"):
            replace(base, ls_check_jacobians=wrong)
    with pytest.raises(ValueError, match="体積比"):
        PipCase(ls_check_jacobians=True)
