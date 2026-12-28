"""全体解の付着層。領域分け、接合条件を保ち、各積分点に弾性率を与える。"""

import runpy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip import constitutive, transfer
from fingersim.fem.pip.comparison import numerical_axis
from fingersim.fem.pip.model import PipCase, make_pip
from fingersim.fem.pip.registration import registration
from fingersim.fem.pip.study import plan

TOOLS = Path(__file__).parents[1] / "tools"
pytest.importorskip("scipy")
EQUIL = runpy.run_path(str(TOOLS / "check-pip-equilibrium.py"))


def base():
    return plan("support")["dorsal_bond4_section4_two"]


def test_enthesis_cases_hold_input_and_only_grade_numerical_sweeps():
    batch = runpy.run_path(str(TOOLS / "prepare-pip-refinement.py"))
    old = batch["union"](batch["WITH_FITTING"])
    full = batch["union"](batch["WITH_ENTHESIS"])
    assert len(full) == 324 and old.items() <= full.items()
    cases = plan("enthesis")
    assert len({c.key for c in cases.values()}) == len(cases) == 54
    a = base()
    assert a.key in old
    assert not set(a.input_parameters()).intersection(("support_profile", "support_grade"))
    for c in cases.values():
        assert replace(c, support_profile="uniform", support_grade="constant", support_layers=4, solid_layers=2) == a
        assert PipCase(**c.input_parameters()) == c
        if c.support_profile != "uniform" or c.support_grade != "constant":
            assert numerical_axis(a, c) is None
        if c.support_layers != 4:
            assert numerical_axis(replace(c, support_layers=4), c) == "support_layers"
    for config in ({"support_profile": "proximal"}, {"support_grade": "bone"}):
        with pytest.raises(ValueError, match="弾性率分布"):
            PipCase(**config)
    for config in ({"support_profile": "unknown"}, {"support_grade": "unknown"}):
        with pytest.raises(ValueError, match="弾性率分布"):
            replace(a, **config)


def test_febio_mapping_order_and_registration():
    c = base()
    ref = make_pip(c)
    assert ref.root.find("MeshData") is None
    d = make_pip(replace(c, support_profile="proximal", support_grade="bone"))
    np.testing.assert_array_equal(d.attachment.nodes, ref.attachment.nodes)
    np.testing.assert_array_equal(d.attachment.reference, ref.attachment.reference)
    assert d.xml().count(b'format="MAT_POINTS"') == 1
    root = list(d.root)
    assert root.index(d.domains) < root.index(d.root.find("MeshData")) < root.index(d.bc)
    law = constitutive.domain_material(d, "interface")
    E = law[2][0]
    # E の倍率を材料座標から直接計算。厚さの下 4 点から上 4 点、列、行、層の順を検査。
    grid = d.attachment.nodes - 1
    z, y, x = np.indices(np.subtract(grid.shape, 1)).reshape(3, -1)
    xi = (1 + constitutive.CORNERS / np.sqrt(3)) / 2
    s = (x[:, None] + xi[:, 0]) / 8
    depth = (z[:, None] + xi[:, 2]) / 4
    r = np.minimum(4 * s, 1)
    g = (1.5 - depth) * (0.2 + 0.8 * r**2 * (3 - 2 * r))
    X = np.concatenate([p[0] for p in d.pieces.values()])
    m = transfer.block(d, "interface", X, grid[-1])
    np.testing.assert_allclose(6 * g / np.average(g, weights=m.dv), E, atol=3e-13, rtol=0)
    info = registration(d, {})["tissues"]["interface"]
    assert info["E_MPa"] == 6 and E.min() == info["E_min_MPa"] and E.max() == info["E_max_MPa"]
    assert info["E_points"] == E.size and info["E_grade"] == "bone" and info["E_profile"] == "proximal"
    with pytest.raises(ValueError, match="デッキ"):
        constitutive.material(d.mat.find("material[@name='interface']"))
    data = d.root.find("MeshData/ElementData")
    row = data[0]
    row.text = ",".join(reversed(row.text.split(",")))
    with pytest.raises(ValueError, match="積分点"):
        constitutive.domain_material(d, "interface")
    row.set("lid", "2")
    with pytest.raises(ValueError, match="要素番号"):
        constitutive.domain_material(d, "interface")
    data.set("format", "ITEM")
    with pytest.raises(ValueError, match="対応"):
        constitutive.domain_material(d, "interface")


@pytest.mark.parametrize("grade", ["constant", "bone", "tendon"])
def test_reconstructed_graded_force_tangent_and_interface_work(grade):
    d = make_pip(replace(base(), support_profile="soft_rim", support_grade=grade))
    selected = d.attachment.nodes[-1, :, 0] - 1
    ref = np.concatenate([p[0] for p in d.pieces.values()])
    u = np.zeros((1, d.n, 3), np.float32)
    f = {("displacement", 0): u, ("fs front contact", 0): np.zeros_like(u), ("reaction forces", 0): np.zeros_like(u)}
    state = EQUIL["Balance"](SimpleNamespace(d=d, par={}, f=f, x=ref))
    u[0, selected, 0] = 1e-4
    out = state.probe(0, selected)
    E = state.law["interface"][2][0]
    nodes = state.cells["interface"]
    x, v = ref[nodes], u[0, nodes].astype(float)
    mask = np.isin(nodes, selected)
    project = EQUIL["projected"]
    force, K, mass, _ = project(x, v, mask, 0, 1, (E, 0.3, 0))
    np.testing.assert_allclose(out["interface_N"], np.linalg.norm(force), atol=2e-11)
    u0 = np.random.default_rng(215).normal(size=v.shape)
    eps = 1e-8
    delta = [project(x, v + s * u0 * eps, mask, 0, 1, (E, 0.3, 0))[0] for s in (1, -1)]
    np.testing.assert_allclose((delta[0] - delta[1]) / (2 * eps), np.einsum("eaij,eaj->i", K, u0), rtol=1e-7, atol=1e-8)
    const = project(x, v, mask, 0, 1, (6, 0.3, 0))
    np.testing.assert_array_equal(mass, const[2])
    layer = transfer.block(d, "interface", ref, selected)
    direction = np.zeros_like(ref)
    direction[selected, 0] = 1
    loads, _, _ = layer.elastic(u[0])
    np.testing.assert_allclose(loads.sum(0), force, atol=2e-11)
    plus, minus = (layer.elastic(u[0] + s * eps * direction)[1] for s in (1, -1))
    assert (plus - minus) / (2 * eps) == pytest.approx(force[0], abs=1e-8)
    with pytest.raises(ValueError, match="弾性率"):
        constitutive.response(np.eye(3)[None, None], np.array([[1.0, 0.0, 0.0]]), E, 0.3, 0)


def test_enthesis_rigid_rotation_and_tail_contact():
    from fingersim.fem.pip.enthesis import Attachment
    from fingersim.fem.pip.geometry import rotate

    d = make_pip(replace(base(), support_profile="proximal", support_grade="bone"))
    m = Attachment(d)
    X = m.X
    d.angles = np.array([0, 37.0])
    d.times = np.array([0.0, 2.0])
    u = np.stack((np.zeros_like(X), rotate(X, d.angles[1]) - X))
    fields = {("displacement", 0): u}
    for j, ((faces, _), _) in enumerate(d.contacts.values()):
        for key in ("fs contact area", "fs normal load"):
            fields[key, 2 * j + 1] = np.zeros((2, faces.size // 4, 1))
    n = d.sheets["central"].nodes.shape[2] - 1
    fields["fs contact area", 3][1, [n - 33, n - 9, n - 8], 0] = [7, 2, 1]
    fields["fs normal load", 3][1, [n - 33, n - 9, n - 8], 0] = [70, 6, 4]
    arrays = {
        "tendon_position": X[m.mount[-1]][None].repeat(2, 0),
        "bone_position": X[m.mount[0]][None].repeat(2, 0),
        "tendon_force": np.zeros((2, 13, 9, 3)),
    }
    rows = [dict(step=j, time=t, minimum_support_J=1, from_stress_field_N_mm=0) for j, t in enumerate(d.times)]
    sample = SimpleNamespace(deck=d, fields=fields)
    out, data = m.history(sample, rows, arrays)
    for r in out:
        assert r["positive"] and r["trace_rms_MPa"] < 1e-11
        assert r["support_full_lower_J"] == pytest.approx(1, abs=1e-11)
        assert -1 / 8 <= r["rim_full_from_rim"] <= 0
        assert r["central_full_lower_J"] == pytest.approx(1, abs=1e-11)
        assert r["p1_tail_area_mm2"] == 0 and r["p1_tail_p95_MPa"] is None
    assert out[0]["p2_tail_p95_MPa"] is None
    assert out[1]["p2_tail_face"] == 25 and out[1]["p2_tail_p95_MPa"] == 4
    assert out[1]["p2_tail_load_N"] == 10 and out[1]["p2_tail_covered_N"] == 4
    np.testing.assert_array_equal(data["p2_tail_load_N"][1, 0, -9:-7], [6, 4])
    assert data["central_gauss_J"].shape == (2, 12, 32)
    np.testing.assert_allclose(data["central_x"][1], X[m.grid], rtol=0, atol=1e-12)
    arrays["tendon_position"][0, 0, 0, 0] += 0.001
    with pytest.raises(ValueError, match="配置"):
        m.history(sample, rows, arrays)


def test_enthesis_rim_extreme_is_not_taken_from_rest_of_specimen():
    from fingersim.fem.pip.enthesis import Attachment, profile_fields

    m = Attachment(make_pip(base()))
    x, g = m.X.copy(), m.tendon
    # 切断端だけを 10% 圧縮して、付着直前の領域と全体の J を分離する。
    a = m.grid[-1, :, 0]
    x[a] += 0.1 * (x[m.grid[-2, :, 0]] - x[a])
    mask = g.indices[:, 2] == m.origin - 1
    rim, full, _ = profile_fields(g, x, mask, (6, 144), np.ones_like(g.volume))
    assert rim["full_lower_J"] == pytest.approx(1, abs=1e-12)
    assert full["full_upper_J"] <= 0.901 and full["full_from_rim"] <= -2
    assert full["full_lower_J"] <= full["whole_min_J"] < 0.99


def test_crossed_attachments_use_only_comparable_poses_and_keep_zero_force():
    summary = runpy.run_path(str(TOOLS / "summarize-pip-enthesis.py"))
    size = (2, 4)
    a, b = ("proximal", "bone"), ("uniform", "constant")

    def history(force, pressure):
        return [
            dict(step=0, phase="preload", angle_deg=0, site_force_x_N=50),
            dict(step=1, phase="flexion", angle_deg=90, site_force_x_N=force, p2_p95_MPa=pressure),
            dict(step=2, phase="extension", angle_deg=45, site_force_x_N=0, p2_p95_MPa=None),
        ]

    def parent(force, pressure):
        rows = history(force, pressure)
        for r in rows[1:]:
            r["tendon_force_x_N"] = r["site_force_x_N"]
            r["p2_tail_p95_MPa"] = r["p2_p95_MPa"]
        return rows

    grid = {
        (size, i, j): (dict(accepted=True, full_cycle=True), history(q, p))
        for i, j, q, p in ((a, a, 1, 3), (a, b, 4, 2), (b, a, 5, None), (b, b, 10, 6))
    }
    controls = {(size, a): parent(1.1, 3), (size, b): parent(10.3, 6)}
    diff = summary["differences"]
    result = list(diff(grid, controls))
    assert len(result) == 2
    for r in result:
        assert r["step"] == 1 and r["shared"] == r["compared"] == 2
        assert r["metric"] == "site_force_x_N"
        assert r["local"] == 4 and r["motion"] == 5 and r["interaction"] == 2
        assert r["reproduction"] == pytest.approx(0.2)
        assert r["change"] == pytest.approx(9.2)
    grid[size, b, a][1][1]["p2_p95_MPa"] = 4
    result = [r for r in diff(grid, controls) if r["metric"] == "p2_p95_MPa"]
    assert len(result) == 2 and result[0]["compared"] == 1
    grid[size, b, a][1][1]["phase"] = "extension"
    with pytest.raises(ValueError, match="同一姿勢"):
        list(diff(grid, controls))
    grid[size, b, a][0]["accepted"] = False
    assert list(diff(grid, controls)) == []
    grid.pop((size, b, a))
    assert list(diff(grid, controls)) == []


def test_enthesis_exchange_grid_and_swapped_replay_hash(tmp_path):
    import json

    summary = runpy.run_path(str(TOOLS / "summarize-pip-enthesis.py"))
    size = (2, 4)
    variants = {summary["registration"](c)[1] for c in plan("enthesis").values()}
    grid = {(size, a, b): (dict(full_cycle=True), []) for a in variants for b in variants}
    assert len(grid) == 81
    summary["require_matrix"](grid, size)
    grid[next(iter(grid))][0]["full_cycle"] = False
    with pytest.raises(ValueError, match="全往復"):
        summary["require_matrix"](grid, size)
    (tmp_path / "source.json").write_text(json.dumps({"hashes": {}}))
    for name in ("responses.csv", "positions.npy"):
        (tmp_path / name).write_bytes(b"altered")
    with pytest.raises(ValueError, match="保存結果"):
        summary["verify_local"](tmp_path, {})


@pytest.mark.parametrize("signed", [False, True])
def test_display_roundtrip_includes_modular_delta_at_limit(signed):
    quantize = runpy.run_path(str(TOOLS / "render-pip-enthesis.py"))["quantize"]
    dtype = np.dtype("<i2" if signed else "<u2")
    low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
    a = np.array([[low, high], [high, low], [0, 1.49]]) * 1e-5
    kernel = np.frombuffer(quantize(a, 1e-5, signed=signed), dtype=dtype).reshape(a.shape)
    np.testing.assert_allclose(kernel.cumsum(0, dtype=dtype) * 1e-5, a, atol=5e-6, rtol=0)
    with pytest.raises(ValueError, match="表示用"):
        quantize(a - 1e-5, 1e-5, signed=signed)


def test_recess_sensitivity_is_not_a_discretization_axis():
    batch = runpy.run_path(str(TOOLS / "prepare-pip-refinement.py"))
    old = batch["union"](batch["WITH_PAIRED"])
    full = batch["union"](batch["WITH_RECESS"])
    cases = plan("recess")
    assert len(cases) == len({c.key for c in cases.values()}) == 29
    assert len(full) == 358 and old.items() <= full.items()
    for c in cases.values():
        reference = replace(c, support_recess=0.0)
        assert c == PipCase(**c.input_parameters())
        assert "support_recess" not in reference.input_parameters()
        assert reference.key in old
        assert numerical_axis(c, reference) is None
        if c.support_recess:
            assert c.key not in old
        if c.layers != 2:
            assert numerical_axis(c, replace(c, solid_layers=2)) == "solid_layers"
    for invalid in (True, 0.3, -1.0):
        with pytest.raises(ValueError, match="近位壁"):
            replace(base(), support_recess=invalid)
    with pytest.raises(ValueError, match="近位壁"):
        replace(base(), support_layers=1, support_recess=0.25)
    assert replace(base(), support_recess=1).key == replace(base(), support_recess=1.0).key


@pytest.mark.parametrize("layers", [2, 4, 8])
def test_support_recess_updates_geometry_and_reference_averaging(layers):
    c = replace(base(), support_profile="proximal", support_grade="bone", support_layers=layers)
    d = make_pip(replace(c, support_recess=0.25))
    old = make_pip(c)
    p = d.attachment.reference
    ref = old.attachment.reference
    np.testing.assert_array_equal(d.attachment.nodes, old.attachment.nodes)
    np.testing.assert_array_equal(d.sheets["central"].reference, old.sheets["central"].reference)
    np.testing.assert_array_equal(p[[0, -1]], ref[[0, -1]])
    np.testing.assert_array_equal(p[:, :, 1:], ref[:, :, 1:])
    h = p[-1, :, 0, 2] - p[0, :, 0, 2]
    t = np.arange(layers + 1)[:, None] / layers
    depth = np.linalg.norm(p[:, :, 0, :2] - ref[:, :, 0, :2], axis=-1)
    np.testing.assert_allclose(depth, h * t * (1 - t), rtol=0, atol=1e-11)
    reg = registration(d, {})["tissues"]["interface"]
    assert reg["proximal_wall_recess"] == 0.25
    assert reg["max_recess_mm"] == pytest.approx(depth.max(), abs=1e-11)
    X = np.concatenate([q[0] for q in d.pieces.values()])
    b = transfer.block(d, "interface", X, d.attachment.nodes[-1] - 1)
    E = constitutive.domain_material(d, "interface")[2][0]
    assert np.average(E, weights=b.dv) == pytest.approx(6.0)


def test_wall_exchange_retains_tendon_and_rigid_bone_and_uses_new_reference():
    from fingersim.fem.pip.enthesis import Attachment

    api = runpy.run_path(str(TOOLS / "check-pip-enthesis.py"))
    s = runpy.run_path(str(TOOLS / "summarize-pip-enthesis.py"))
    c = replace(base(), support_profile="proximal", support_grade="bone", support_recess=0.25)
    a = Attachment(make_pip(c))
    xyz = a.X.copy()
    offset = np.random.default_rng(713).normal(size=xyz.shape) * 0.001
    offset[a.mount[0]] = 0
    pos = np.stack([xyz, xyz + offset])
    source = (c, None, None, None, xyz, pos, a.grid, a.mount)
    test = api["exchange_wall"](source, 1.0)
    final = Attachment(make_pip(replace(c, support_recess=1.0)))
    np.testing.assert_array_equal(test[4][a.mount], final.X[final.mount])
    for ids in (a.grid, a.mount[0]):
        np.testing.assert_array_equal(test[5][:, ids], pos[:, ids])
    np.testing.assert_allclose(test[5][1] - test[4], offset, rtol=0, atol=5e-15)
    assert api["exchange_wall"](source, 0.25) is source
    with pytest.raises(ValueError, match="--recess"):
        s["registration"](c)
    assert s["registration"](c, wall=True) == ((2, 4), ("proximal", "bone", 0.25))
    assert s["registration"](replace(c, support_recess=0.0), wall=True) != s["registration"](c, wall=True)
    wrong = xyz.copy()
    wrong[a.mount[0, 1, 1]] += 1
    with pytest.raises(ValueError, match="近位壁"):
        api["exchange_wall"]((*source[:4], wrong, *source[5:]), 0.5)


def test_shape_and_material_matrices_cannot_be_mixed():
    s = runpy.run_path(str(TOOLS / "summarize-pip-enthesis.py"))
    size = 2, 4
    variants = {
        s["registration"](c, wall=True)[1] for c in plan("recess").values() if (c.layers, c.support_layers) == size
    }
    grid = {(size, a, b): (dict(full_cycle=True), []) for a in variants for b in variants if a[:2] == b[:2]}
    assert len(grid) == 57
    s["require_matrix"](grid, size, wall=True)
    with pytest.raises(ValueError, match="全往復"):
        s["require_matrix"](grid, size)
    grid.pop(next(iter(grid)))
    with pytest.raises(ValueError, match="全往復"):
        s["require_matrix"](grid, size, wall=True)


def test_full_compression_sweep_keeps_geometry_controls_separate():
    suite = plan("compression")
    assert len(suite) == len({c.key for c in suite.values()}) == 30
    a = replace(base(), support_profile="proximal", support_grade="bone")
    for wall in (0.0, 0.25):
        for exponent in (0.0, 2.0, 4.0):
            cases = {
                (c.layers, c.support_layers)
                for c in suite.values()
                if c.support_recess == wall and c.support_compression == exponent
            }
            assert cases == {(2, 2), (2, 4), (2, 8), (4, 4), (8, 4)}
    old = replace(a, support_compression=0)
    assert old in plan("enthesis").values()
    assert "support_compression" not in old.input_parameters()
    other = replace(a, support_compression=2)
    assert other.key == replace(a, support_compression=2.0).key != old.key
    assert numerical_axis(a, other) is None
    assert numerical_axis(other, replace(other, solid_layers=4)) == "solid_layers"
    assert numerical_axis(other, replace(other, support_layers=8)) == "support_layers"
    for e in (-1, True, 1.4, "2", None, float("nan")):
        with pytest.raises(ValueError):
            replace(a, support_compression=e)
    with pytest.raises(ValueError):
        PipCase(support_compression=2)
    m = runpy.run_path(str(TOOLS / "prepare-pip-refinement.py"))
    prior = m["union"](m["WITH_VARIATION"])
    new = m["union"](m["WITH_COMPRESSION"])
    assert prior.items() <= new.items() and len(new) == len(prior) + 20


@pytest.mark.parametrize("grade", ["bone", "constant"])
@pytest.mark.parametrize("exponent", [0.5, 2.0, 4.0, 8.0])
def test_interface_compression_energy_tangent_and_force_use_same_xml(grade, exponent):
    from fingersim.fem.pip.enthesis import Attachment

    c = replace(base(), support_grade=grade, support_compression=exponent, support_recess=0.25)
    d = make_pip(c)
    expected = make_pip(replace(c, support_compression=0))
    np.testing.assert_array_equal(d.attachment.reference, expected.attachment.reference)
    assert b"fs_compression" not in expected.xml()
    assert d.xml().count(b"<fs_compression>") == 1
    reg = registration(d, {})["tissues"]["interface"]
    assert reg["compression_exponent"] == exponent
    assert "compression" in reg["law"]
    m = Attachment(d)
    assert m.support.compression == exponent and not m.tendon.compression
    ref = m.X
    layer = transfer.block(d, "interface", ref, m.mount[-1, :, 0])
    assert layer.law[-1] == exponent
    ref_cells = ref[layer.cells]
    mask = np.isin(layer.cells, m.mount[-1, :, 0])
    u = np.zeros_like(ref)
    u[:, 2] = -0.4 * ref[:, 2]
    v = u[layer.cells]
    project = EQUIL["projected"]
    force, K, _, _ = project(ref_cells, v, mask, 0, 1, layer.law)
    actual, W, J = layer.elastic(u)
    assert J == pytest.approx(0.6, abs=1e-10)
    np.testing.assert_allclose(actual.sum(0), force, rtol=0, atol=2e-11)
    a = np.random.default_rng(61).normal(size=v.shape)
    h = 2e-9
    left, right = [project(ref_cells, v + s * h * a, mask, 0, 1, layer.law)[0] for s in (1, -1)]
    np.testing.assert_allclose((left - right) / (2 * h), np.einsum("eaij,eaj->i", K, a), rtol=2e-6, atol=2e-6)
    direction = np.zeros_like(ref)
    direction[m.mount[-1, :, 0], 2] = 1
    plus, minus = [layer.elastic(u + s * 1e-7 * direction)[1] for s in (1, -1)]
    assert (plus - minus) / 2e-7 == pytest.approx(force[2], rel=5e-7, abs=5e-8)
    assert W > transfer.block(expected, "interface", ref, m.mount[-1, :, 0]).elastic(u)[1]
    elem = d.mat.find("material[@name='interface']/fs_compression")
    elem.text = "1" if exponent != 1 else "2"
    with pytest.raises(ValueError, match="指数"):
        constitutive.domain_material(d, "interface")


def test_compression_exchange_does_not_transfer_wall_or_modify_exponent():
    summary = runpy.run_path(str(TOOLS / "summarize-pip-enthesis.py"))
    batch = plan("compression")
    controls = {
        summary["registration"](c, compression=True)[1]
        for c in batch.values()
        if (c.layers, c.support_layers) == (2, 4)
    }
    assert len(controls) == 6
    size = (2, 4)
    cases = {(size, a, b): ({"full_cycle": True}, []) for a in controls for b in controls if a[:3] == b[:3]}
    assert len(cases) == 18
    summary["require_matrix"](cases, size, compression=True)
    cases.popitem()
    with pytest.raises(ValueError):
        summary["require_matrix"](cases, size, compression=True)
    for c in batch.values():
        if c.support_compression:
            with pytest.raises(ValueError, match="compression"):
                summary["registration"](c)
            with pytest.raises(ValueError):
                summary["registration"](c, wall=True)


@pytest.mark.parametrize("a", [0.0, 0.5, 1.0, 2.0, 4.0, 8.0])
@pytest.mark.parametrize("b", [0.0, 0.25, 4.0])
def test_hardening_coupon_analytic_traces_and_reactions(a, b):
    api = runpy.run_path(str(TOOLS / "check-pip-hardening.py"))
    for mixed in (False, True):
        history = api["path"](mixed)
        d = api["coupon"](a, mixed, b)
        assert d.xml().count(b"<fs_distortion>") == int(b > 0)
        assert len(d.times) == len(history)
        assert d.n == 27 and len(d.bc) == 3 * 26
        assert d.xml().count(b"<fs_compression>") == int(a > 0)
        X = d.pieces["interface"][0]
        S, W = constitutive.response(
            history[None], np.array([[1.0, 0.0, 0.0]]), 6.0, 0.30, 0.0, compression=a, distortion=b
        )
        for i, F in enumerate(history):
            energy, stress, force = api["exact"](F, a, b)
            assert energy == pytest.approx(W[0, i], rel=1e-11, abs=1e-13)
            np.testing.assert_allclose(stress, S[0, i], rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(force.sum(0), 0, rtol=0, atol=2e-11)
            np.testing.assert_allclose(force[13], 0, rtol=0, atol=0)
            np.testing.assert_allclose(force.T @ X @ F.T, stress * np.linalg.det(F), rtol=1e-12, atol=1e-11)
            np.testing.assert_allclose(np.cross(X @ F.T, force).sum(0), 0, rtol=0, atol=1e-10)
        assert W[0, 0] == W[0, -1] == 0


def test_distortion_adds_independent_material_controls_only():
    suite = plan("distortion")
    assert len(suite) == len({c.key for c in suite.values()}) == 30
    for a in (0, 2):
        for b in (0, 0.25, 1):
            cells = {
                (c.layers, c.support_layers)
                for c in suite.values()
                if c.support_compression == a and c.support_distortion == b and c.support_recess == 0.25
            }
            assert cells == {(2, 2), (2, 4), (2, 8), (4, 4), (8, 4)}
    c = next(c for c in suite.values() if c.support_distortion)
    old = replace(c, support_distortion=0.0)
    assert old in plan("compression").values()
    assert "support_distortion" not in old.input_parameters()
    assert replace(c, support_distortion=1).key == replace(c, support_distortion=1.0).key != old.key
    assert numerical_axis(old, c) is None
    assert numerical_axis(c, replace(c, solid_layers=4)) == "solid_layers"
    for b in (-1, True, 1.4, "2", None, float("nan")):
        with pytest.raises(ValueError):
            replace(c, support_distortion=b)
    with pytest.raises(ValueError):
        PipCase(support_distortion=1)
    m = runpy.run_path(str(TOOLS / "prepare-pip-refinement.py"))
    prior = m["union"](m["WITH_LENGTHS"])
    new = m["union"](m["WITH_DISTORTION"])
    assert prior.items() <= new.items() and len(new) == len(prior) + 20


@pytest.mark.parametrize("grade", ["bone", "constant"])
@pytest.mark.parametrize(("a", "b"), [(0, 0.25), (2.0, 1), (4.0, 4)])
def test_combined_material_consistency(grade, a, b):
    from fingersim.fem.pip.enthesis import Attachment

    c = replace(base(), support_grade=grade, support_recess=0.25, support_compression=a, support_distortion=b)
    d = make_pip(c)
    old = make_pip(replace(c, support_distortion=0))
    np.testing.assert_array_equal(d.attachment.reference, old.attachment.reference)
    assert b"fs_distortion" not in old.xml()
    assert d.xml().count(b"<fs_distortion>") == 1
    assert registration(d, {})["tissues"]["interface"]["distortion_coefficient"] == b
    m = Attachment(d)
    assert (m.support.compression, m.support.distortion, m.tendon.distortion) == (a, b, 0)
    X = m.X
    nodes = m.mount[-1, :, 0]
    layer = transfer.block(d, "interface", X, nodes)
    assert layer.law[-2:] == (a, b)
    cells = X[layer.cells]
    mask = np.isin(layer.cells, nodes)
    u = X @ np.array([[0.06, 0.1, 0.0], [0.03, -0.11, 0.0], [0.21, -0.17, -0.24]])
    v = u[layer.cells]
    project = EQUIL["projected"]
    force, K, _, _ = project(cells, v, mask, 0, 1, layer.law)
    actual, W, _ = layer.elastic(u)
    assert W > transfer.block(old, "interface", X, nodes).elastic(u)[1]
    np.testing.assert_allclose(actual.sum(0), force, rtol=0, atol=2e-11)
    for z in np.random.default_rng(62).normal(size=(3, *v.shape)):
        h = 4e-9
        left, right = [project(cells, v + s * h * z, mask, 0, 1, layer.law)[0] for s in (1, -1)]
        np.testing.assert_allclose((left - right) / (2 * h), np.einsum("eaij,eaj->i", K, z), rtol=4e-6, atol=2e-6)
    d.mat.find("material[@name='interface']/fs_distortion").text = "8"
    with pytest.raises(ValueError, match="等容"):
        constitutive.domain_material(d, "interface")
