"""PIP の中央索下面を介した全体系の結合と反力。"""

from dataclasses import replace

import numpy as np
import pytest

from fingersim.fem.pip.comparison import numerical_axis
from fingersim.fem.pip.constitutive import gradients, material
from fingersim.fem.pip.geometry import bones, rotate
from fingersim.fem.pip.mechanics import history
from fingersim.fem.pip.model import PipCase, make_pip
from fingersim.fem.pip.registration import registration
from fingersim.fem.pip.study import plan
from fingersim.fem.pip.support import CLEARANCE, bone_side, corners, overlap_bound, support_base
from fingersim.fem.pip.surfaces import scan, signed, surface, validate_assembly

CASE = PipCase(solid_layers=2, central_mount="footprint", support_layers=2, support_modulus=6)


def test_thin_layer_winding_recovers_both_signs_in_the_bounding_box(monkeypatch):
    igl = pytest.importorskip("igl")
    z, y, x = np.mgrid[:2, :2, :2]
    layer = np.stack((x, y, 0.5 * x + 0.02 * z), axis=-1)
    v, f, _ = surface(layer)
    p = np.array([[0.5, 0.5, 0.26], [0.5, 0.5, 0.37], [0.5, 0.5, 0.27]])
    assert ((p >= v.min(0)) & (p <= v.max(0))).all()
    # 薄い斜面の内点で見逃し、外点で誤検出、共有面上では距離ゼロ。
    raw = igl.signed_distance
    monkeypatch.setattr(igl, "signed_distance", lambda *args: (-raw(*args)[0],))
    expected = np.array([-0.01, 0.10, 0]) / np.hypot(1, 0.5)
    np.testing.assert_allclose(signed(p, v, f, check_winding=True), expected, atol=1e-14)
    probe = layer * 0.001 + p[0]
    hits = list(scan({"central": probe, "interface": layer}, 0, medial=True, bone_meshes=[]))
    assert len(hits) == 1 and hits[0][:2] == ("central", "interface") and hits[0][2] < -0.008


@pytest.mark.parametrize("ambiguous", [0.5, 2, -1, np.nan])
def test_thin_layer_does_not_accept_unknown_winding(monkeypatch, ambiguous):
    igl = pytest.importorskip("igl")
    z, y, x = np.mgrid[:2, :2, :2]
    v, f, _ = surface(np.stack((x, y, z), -1).astype(float))
    monkeypatch.setattr(igl, "winding_number", lambda *_: np.array([ambiguous]))
    with pytest.raises(ValueError, match="巻き数"):
        signed(np.array([[0.5, 0.5, 0.5]]), v, f, check_winding=True)


@pytest.mark.parametrize(
    "changes",
    [
        dict(variant="central-release"),
        dict(variant="flexors"),
        dict(solid_layers=0),
        dict(central_mount="tail"),
        dict(support_layers=1.0),
        dict(support_modulus=7),
        dict(support_layers=0),
        dict(support_modulus=0),
        dict(support_modulus=True),
        dict(reverse=True),
        dict(dynamic=True),
    ],
)
def test_interphase_input_restrictions(changes):
    with pytest.raises(ValueError):
        replace(CASE, **changes)


def test_bilinear_bound_has_to_resolve_a_spike_between_nodes():
    # 投影領域が節点にもセル中心にもかからない例。頂点だけだと 0.07 mm の交差を見落とす。
    base = np.array([[[0.0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0.12]]])
    tri = np.array([[[0.27, 0.65, 0.093], [0.28, 0.66, 0.061], [0.32, 0.63, 0.02]]])
    exact_at_tip = 0.093 - 0.12 * 0.27 * 0.65
    for n in (1, 2, 8, 16):
        assert overlap_bound(base, tri, n).item() >= exact_at_tip
    flat = tri.copy()
    flat[0, :, 0] = 0.27
    assert overlap_bound(base, flat).item() >= exact_at_tip
    with pytest.raises(ValueError):
        overlap_bound(base, tri + 2)


@pytest.mark.parametrize("level", (0, 1, 2))
def test_pip_fitted_bond_reference_clearance_and_chord(level):
    d = make_pip(replace(CASE, level=level))
    b = d.attachment
    top = b.reference[-1]
    p = bones()[1]
    triangles = p.vertices[p.faces]
    naive = bone_side(top)
    assert overlap_bound(naive, triangles).max() > 0
    np.testing.assert_array_equal(corners(top)[..., 0, :], top[:-1, :-1])
    np.testing.assert_allclose(support_base(top), b.reference[0], atol=1e-10, rtol=0)
    assert overlap_bound(b.reference[0], triangles).max() <= -CLEARANCE + 1e-8
    mid = (rotate(b.reference[0], 1) + rotate(b.reference[0], -1)) / 2
    assert overlap_bound(mid, triangles).max() < 0
    assert b.h > 0
    with pytest.raises(ValueError):
        support_base(naive + [0, 0, 1e-4])


def test_joint_bond_connectivity_support_and_registration():
    pytest.importorskip("igl")
    d = make_pip(CASE)
    central = d.sheets["central"]
    support = d.attachment
    fixed = d.supports[0][0]
    np.testing.assert_array_equal(support.nodes[-1], central.nodes[0, :, -1 - CASE.footprint_cells :])
    np.testing.assert_array_equal(fixed, support.nodes[0].ravel())
    assert not np.any(np.isin(fixed, central.nodes))
    assert d.anchor_name(fixed) == "interface"
    assert list(d.deformable) == [*d.sheets, "interface"]
    old = make_pip(replace(CASE, support_layers=0, support_modulus=0))
    for name, s in old.sheets.items():
        np.testing.assert_array_equal(s.reference, d.sheets[name].reference)
    points = np.concatenate([p[0] for p in d.pieces.values()])
    assert len(points) == d.n == old.n + CASE.support_layers * fixed.size
    np.testing.assert_allclose(points[support.nodes - 1], support.reference, rtol=0, atol=1e-10)
    mat = material(d.mat.find("material[@name='interface']"))
    assert mat[2] == (6.0, 0.30, 0.0)
    cells = d.mesh.find("Elements[@name='interface']")
    elements = np.array([e.text.split(",") for e in cells], dtype=int)
    _, dv = gradients(points[elements - 1])
    assert dv.min() > 0
    gaps = validate_assembly(d)
    assert gaps["interface_p2"] > 0 and gaps["interface_central"] >= -1e-8
    r = registration(d, gaps)
    assert r["tissues"]["interface"]["layers"] == 2
    assert r["mounts"][0]["tissue"] == "interface"
    assert r["mounts"][0]["target"] == "P2"
    assert r["tissues"]["central"]["footprint"]["support_through"] == "interface"
    assert any(s["parts"] == ["central", "interface"] for s in r["seams"])
    d.supports[0] = old.supports[0]
    with pytest.raises(ValueError):
        validate_assembly(d)


def test_joint_bond_history_and_negative_control():
    d = make_pip(CASE)
    u = np.zeros((len(d.times), d.n, 3))
    for name in ("p2", "interface"):
        q = d.deformable[name].reference if name == "interface" else d.pieces[name][0]
        ids = d.deformable[name].nodes if name == "interface" else d.bone_ids[name]
        ref = q.reshape(-1, 3)
        u[:, ids.ravel() - 1] = rotate(ref, d.angles[:, None]) - ref
    f = {("displacement", 0): u}
    assert "interface" not in history(d, f)
    linked = history(d, f, with_support=True)
    np.testing.assert_allclose(linked["interface"][:, -1], linked["central"][:, 0, :, -1 - CASE.footprint_cells :])
    f["displacement", 0][0, d.attachment.nodes[0, 0, 0] - 1] = np.nan
    with pytest.raises(ValueError):
        history(d, f, with_support=True)


def test_joint_compliance_is_not_a_numeric_refinement():
    assert numerical_axis(CASE, replace(CASE, support_layers=4)) == "support_layers"
    assert numerical_axis(CASE, replace(CASE, support_modulus=12)) is None
    assert numerical_axis(CASE, replace(CASE, support_layers=0, support_modulus=0)) is None
    cases = set(plan("support").values())
    for n in (1, 2, 4):
        assert replace(CASE, support_layers=n) in cases
    assert replace(CASE, level=2, solid_layers=8) in cases
    assert replace(CASE, level=2, tensor_penalty=True, section_order=4) in cases
    for n in (3, 6, 12):
        assert replace(CASE, support_modulus=n) in cases
    for layers in (2, 4, 8):
        coupled = replace(CASE, solid_layers=layers, tensor_penalty=True, section_order=4)
        assert {replace(coupled, support_layers=n) for n in (1, 2, 4)} <= cases
        assert {replace(coupled, support_modulus=n) for n in (3, 6, 12)} <= cases
    for n in (1, 2, 4):
        assert replace(CASE, level=1, section_order=4, tensor_penalty=True, support_layers=n) in cases


@pytest.mark.parametrize("support", [0, 2])
def test_matched_cut_keeps_parent_geometry_and_thickness_interpolation(support):
    from fingersim.fem.pip.interphase import build, matched_cases

    case = replace(
        CASE, support_layers=support, support_modulus=6 if support else 0, section_order=4, tensor_penalty=True
    )
    parent = make_pip(case)
    cases = matched_cases(case, [32, 96])
    nz = 1 + (96 + 32) // 4
    x = parent.sheets["central"].reference[:, :, -nz:]
    # 2 層の親の上下面と中立面の運動を別々に与える。
    data = {"central": np.stack([x, x.copy()])}
    data["central"][1, :, :, :-9, 0] += np.array([0.01, -0.005, 0.04])[:, None, None]
    if support:
        data["interface"] = np.stack([parent.attachment.reference] * 2)
    ref = (
        data,
        np.zeros(2),
        np.array([0.0, 1.0]),
        dict(matched=True, parent_support=support, columns=96, stride=4, last_flexion_deg=90, contact_load_N=0.0),
    )
    for child in cases:
        d, ids, motion = build(ref, child)
        geom = d.sheets["central"].reference
        np.testing.assert_allclose(geom[:: child.layers // 2], x[:, :, -geom.shape[2] :], rtol=0, atol=1e-10)
        expected = np.interp(np.linspace(0, 2, child.layers + 1), [0, 1, 2], [0.01, -0.005, 0.04])
        np.testing.assert_allclose(motion[1, :, 0, 0], expected, atol=1e-11)
        assert ids.shape == (support + 1, 13, 9)
    with pytest.raises(ValueError, match="親モデル"):
        build(ref, replace(cases[0], stride=2))
    with pytest.raises(ValueError, match="腱 2 層"):
        matched_cases(replace(case, solid_layers=4), [32])


@pytest.mark.parametrize("fraction", [None, 0.5])
def test_winding_corrects_both_signs_and_maps_evidence_to_the_right_source(monkeypatch, fraction):
    igl = pytest.importorskip("igl")
    z, y, x = np.mgrid[:2, :2, :2]
    layer = np.stack((x, y, 0.5 * x + 0.02 * z), -1)
    grids = {"inner": layer * 0.001 + [0.5, 0.4, 0.26], "outer": layer * 0.001 + [0.5, 0.5, 0.36], "fds_radial": layer}
    raw = igl.signed_distance
    monkeypatch.setattr(igl, "signed_distance", lambda *args: (-raw(*args)[0],))
    evidence = {"fds_radial": []}
    hits = list(
        scan(grids, 31.0, medial=fraction is not None, bone_meshes=[], winding=evidence, step=12, fraction=fraction)
    )
    assert len(hits) == 2 and hits[0][2] < -0.008 and hits[1][2] > 0.08
    records = evidence["fds_radial"]
    assert {r["source"] for r in records} == {"inner", "outer"}
    for r in records:
        assert r["step"] == 12 and r["fraction"] == fraction and r["angle_deg"] == 31
        assert r["inside"] == (r["source"] == "inner") == (r["pseudonormal_mm"] > 0)
        assert all(k % 2 == int(r["inside"]) for k in r["crossings"]) and len(r["crossings"]) == 3
        assert len(r["xyz_mm"]) == 3


@pytest.mark.parametrize(
    "layers,spacing", [(4, "graded"), (8, "graded"), (16, "uniform"), (32, "uniform"), (32, "graded")]
)
def test_thin_volar_layers_check_all_four_tissues_independently(layers, spacing):
    from fingersim.fem.pip.metrics import winding_targets

    case = PipCase(variant="flexors", solid_layers=layers, layer_spacing=spacing)
    proof = winding_targets(case)
    assert set(proof) == {"fdp", "fds_radial", "fds_ulnar", "a3"}
    proof["a3"].append({"step": 12})
    assert proof["fds_radial"] == [] and winding_targets(case)["a3"] == []
    coarse = replace(case, solid_layers=2, layer_spacing="uniform")
    assert winding_targets(coarse) is None
    assert winding_targets(replace(coarse, fds_edge_factor=2)) == {"fds_radial": [], "fds_ulnar": []}
    back = winding_targets(replace(case, variant="intact"))
    assert (back is not None) == (layers >= 16)


@pytest.mark.parametrize("layers", [16, 32, 64])
@pytest.mark.parametrize("elastic", [False, True])
def test_dorsal_fine_layers_check_closed_surfaces_including_both_sides_of_attachment(layers, elastic):
    from fingersim.fem.pip.metrics import winding_targets

    c = replace(CASE, solid_layers=layers)
    if not elastic:
        c = replace(c, support_layers=0, support_modulus=0)
    targets = winding_targets(c)
    assert set(targets) == {
        "central",
        "band_radial",
        "band_ulnar",
        "triangle",
        "retinaculum_radial",
        "retinaculum_ulnar",
    } | ({"interface"} if elastic else set())
    targets["central"].append({"step": 38})
    assert all(not events for events in winding_targets(c).values())
    assert winding_targets(replace(c, solid_layers=8)) is None
