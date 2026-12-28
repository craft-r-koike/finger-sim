"""中央索付着帯の再分割。体積積分、接触の線形化、骨側と共有面を別々に検査する。"""

import os
import runpy
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip import bond_stress, interphase, junction, rim_field
from fingersim.fem.pip.constitutive import CORNERS

pytest.importorskip("scipy")
api = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-bond-refinement.py"))
compiler = pytest.mark.skipif(shutil.which(os.getenv("CXX", "c++")) is None, reason="要 C++17")


@pytest.mark.parametrize("name", junction.RULES)
def test_solid_rule_and_wedge_jacobian(name):
    u, weights = junction.solid_rule(name)
    n = int(name[-1])
    exact = 2 * n - (3 if name.startswith("lobatto") else 1)
    assert weights.min() > 0 and u.shape == (n**3, 3)
    assert u.dtype == weights.dtype == "float64"
    assert bool(np.any(abs(u) == 1)) == name.startswith("lobatto")
    for p in range(exact + 1):
        q = np.prod(u**p, axis=-1)
        assert q @ weights == pytest.approx((2 / (p + 1)) ** 3 if p % 2 == 0 else 0, abs=2e-13)
    X = (CORNERS + 1) / 2
    X[:, 2] *= 0.04 + 0.06 * X[:, 0]
    grid = np.array([[[0, 1], [3, 2]], [[4, 5], [7, 6]]])
    g = junction.Geometry(X, np.arange(8)[None], grid, rule=name)
    assert g.volume.sum() == pytest.approx(0.07)
    np.testing.assert_allclose(g.h, 0.04 + g.s * 0.06, atol=1e-15)
    np.testing.assert_allclose(X.T @ g.grad[0], np.broadcast_to(np.eye(3), (len(u), 3, 3)), atol=1e-13)
    for profile in junction.PROFILES:
        a = g.profile(profile)
        assert np.average(a, weights=g.volume) == pytest.approx(1)
    with pytest.raises(ValueError, match="ヤコビアン|体積"):
        junction.Geometry(-X, np.arange(8)[None], grid, rule=name)


def source():
    bond = interphase.Bond(2, 2, 6, 96, 4)
    case = SimpleNamespace(times=[0.0], angles=[0.0])
    grid = np.arange(3 * 13 * 33).reshape(3, 13, 33)
    mount = np.arange(grid.size, grid.size + 3 * 13 * 9).reshape(3, 13, 9)
    mount[-1] = grid[0, :, -9:]
    X = np.zeros((grid.size + mount[:-1].size, 3))
    z, y, x = np.indices(grid.shape)
    X[grid] = np.stack((x * 0.15, y * 0.21, z * 0.31 + x * y * 1e-5), axis=-1)
    X[mount[:-1]] = X[mount[-1]]
    X[mount[:-1], 2] -= np.array([0.08, 0.04])[:, None, None]
    return case, bond, {"parent": {}}, [], X, X[None], grid, mount


@compiler
def test_nested_side_cells_axes_and_support_geometry_are_inherited():
    src = source()
    a = api["Refined"](src, 1, 1, "uniform", 4, p2_order=4)
    b = api["Refined"](src, 4, 2, "uniform", 4, interior=1, p2_order=4)
    rows = [4, *([1] * 10), 4]
    assert np.array_equal(b.old_rows, np.cumsum([0, *rows]))
    np.testing.assert_allclose(b.row_coordinates[b.old_rows], np.arange(13) / 12)
    for block, child in zip(a.blocks, b.blocks, strict=True):
        assert block.volume.sum() == pytest.approx(child.volume.sum())
        expected = block.axis.reshape(*block.shape, 3).repeat(rows, 1).repeat(2, 2)
        np.testing.assert_array_equal(child.axis, expected.reshape(-1, 3))
    np.testing.assert_array_equal(b.stiffness, a.stiffness.reshape(12, 32).repeat(rows, 0).repeat(2, 1).ravel())
    np.testing.assert_array_equal(b.X[b.mount[-1]], b.X[b.grid[0, :, b.rim :]])
    assert len(np.unique(np.concatenate((b.cut.ravel(), b.bottom.ravel(), b.movable)))) == len(b.X)
    with pytest.raises(ValueError, match="幅方向"):
        api["Refined"](src, 2, 1, "uniform", 4, interior=4)
    with pytest.raises(ValueError, match="接触係数"):
        api["Refined"](src, 1, 1, "uniform", 4, penalty=2)
    with pytest.raises(ValueError, match="基準配置"):
        bond_stress.Interface(a.X, a.grid, a.mount, "uniform", 6, 4, support=b.blocks[1])


@compiler
@pytest.mark.parametrize("rule", ["gauss2", "gauss4", "lobatto4"])
@pytest.mark.parametrize("recess", [0.0, 0.25])
def test_support_energy_internal_force_and_contact_tangent(rule, recess):
    m = api["Refined"](source(), 1, 1, "proximal", 4, rule=rule, p2_order=4, recess=recess)
    # 既知の平面を接触相手として、異なる体積則・接触接線を独立に照合する。
    m.triangles = np.array([[[-5.0, -5.0, 0.01], [25.0, -5.0, 0.01], [-5.0, 25.0, 0.01]]])
    x = m.X.copy()
    x[:, 2] *= 0.98
    x[m.movable, 0] *= 1.0004
    s = m.evaluate(x)
    assert s.pressure[:, 1].sum() > 0
    assert s.contact[:, 2].sum() < 0
    np.testing.assert_allclose(s.internal.sum(0), 0, atol=5e-12)
    np.testing.assert_allclose(
        s.tendon[m.grid[0, :, : m.rim]], (s.internal + s.contact)[m.grid[0, :, : m.rim]], atol=1e-13
    )
    np.testing.assert_allclose(s.tendon[m.mount[:-1]], 0, atol=1e-13)
    u = np.zeros_like(x)
    u[m.movable] = np.random.default_rng(655).normal(size=(len(m.movable), 3))
    h = 1.0e-7
    a, b = [m.evaluate(x + f * h * u, tangent=False) for f in (1, -1)]
    dw = np.sum(a.volume[:, 1] - b.volume[:, 1]) / (2 * h)
    assert dw == pytest.approx(np.sum(s.internal * u), rel=1e-6, abs=1e-7)
    actual = (a.residual - b.residual) / (2 * h)
    assert np.linalg.norm(s.tangent @ u[m.movable].ravel() - actual) / np.linalg.norm(actual) < 1e-7


def test_all_independent_geometric_limits_reject_excess():
    row = dict(
        mutual_mm=-1e-6,
        support_bone_mm=-1e-6,
        covered_upper_mm=1e-6,
        covered_status="within",
        intermediate_samples=1,
        medial_mm=-1e-5,
    )
    check = api["geometry_violations"]
    assert not check([row])
    for key in ("mutual_mm", "support_bone_mm", "covered_upper_mm", "medial_mm"):
        assert check([row, row | {key: row[key] * 1.001}])
    assert check([row | {"covered_status": "unresolved"}])
    with pytest.raises(ValueError, match="共有面"):
        api["geometry"](np.ones((2, 3, 4, 3)), np.zeros((2, 3, 3, 3)), 0)
    with pytest.raises(ValueError, match="積分則"):
        junction.solid_rule("fake")


@compiler
@pytest.mark.parametrize("grade", ["bone", "tendon"])
def test_opposite_stiffness_gradients_and_surface_stress(grade):
    a = api["Refined"](source(), 1, 1, "proximal", 4, rule="gauss3", grade=grade)
    g = a.blocks[1]
    baseline = api["Refined"](source(), 1, 1, "proximal", 4, rule="gauss3")
    ratio = 1.5 - g.depth if grade == "bone" else 0.5 + g.depth
    np.testing.assert_allclose(a.factors[1], baseline.factors[1] * ratio, atol=2e-13)
    np.testing.assert_allclose(
        a.contact.support.scale, baseline.contact.support.scale * (0.5 if grade == "bone" else 1.5)
    )
    assert np.average(a.factors[1], weights=g.volume) == pytest.approx(1)
    with pytest.raises(ValueError, match="厚さ"):
        g.profile_at("uniform", g.s, g.h)
    x = a.X.copy()
    x[:, 2] *= 0.995
    w = a.evaluate(x)
    result, _ = g.profile_rows(x, 6, 0, a.factors[1], np.ones(len(g.cells), bool))
    assert w.volume[-len(g.cells) :, 1].sum() == pytest.approx(result["energy_N_mm"])
    assert np.max(abs(w.internal - baseline.evaluate(x).internal)) > 1e-6
    # 骨側と腱側で入れ替えたとき、一軸直列近似のコンプライアンスを保つ。
    reverse = np.average(1 / (baseline.factors[1] * (2 - ratio)), weights=g.volume)
    assert np.average(1 / a.factors[1], weights=g.volume) == pytest.approx(reverse)


@compiler
def test_recess_keeps_both_attachments_and_has_known_volume():
    src = source()
    original = src[4].copy()
    options = dict(recess=0.25, rule="gauss4", grade="bone")
    models = [api["Refined"](src, w, size, "proximal", 4, **options) for w, size in ((1, 1), (2, 4))]
    old = api["Refined"](src, 1, 1, "proximal", 4)
    for n, model in zip((1, 4), models, strict=True):
        q = model.X[model.mount[:, model.old_rows, ::n]]
        np.testing.assert_array_equal(q[[0, -1]], original[src[-1][[0, -1]]])
        np.testing.assert_array_equal(q[:, :, 1:], original[src[-1][:, :, 1:]])
        np.testing.assert_allclose(q[1, :, 0, 0] - q[0, :, 0, 0], 0.02, atol=1e-14)
        np.testing.assert_array_equal(model.X[model.grid[:, model.old_rows, ::n]], original[src[-2]])
        # 支持面は平行、2 層では三角柱の体積だけが減る。
        material = model.blocks[1]
        assert old.blocks[1].volume.sum() - material.volume.sum() == pytest.approx(0.5 * 0.08 * 0.02 * 0.21 * 12)
        assert np.average(model.factors[1], weights=material.volume) == pytest.approx(1)
        np.testing.assert_array_equal(model.interpolate(src[5][0]), model.X)
        state = model.evaluate(model.X, tangent=False)
        assert state.error < 1e-10
    np.testing.assert_array_equal(src[4], original)
    np.testing.assert_array_equal(src[5][0], original)


def test_recess_guard_for_invalid_profile_and_vanishing_element():
    src = source()
    xyz = src[4][src[-1]]
    for value in (-0.25, 2.0, True, float("nan")):
        with pytest.raises(ValueError, match="後退"):
            api["wall_fraction"](xyz, value)
    with pytest.raises(ValueError, match="後退"):
        api["wall_fraction"](xyz[::2], 0.125)
    with pytest.raises(ValueError, match="隣"):
        api["wall_fraction"](xyz * [0.1, 1, 1], 0.25)


@compiler
@pytest.mark.parametrize("power", junction.COMPRESSION)
def test_compression_volume_energy_stress_and_consistent_stiffness(power):
    m = api["Refined"](source(), 1, 1, "proximal", 4, grade="bone", recess=0.25, rule="lobatto3", compression=power)
    x = m.X.copy()
    x[:, 2] *= 0.64
    state = m.evaluate(x)
    g = m.blocks[1]
    E = 6.0
    lam = E * 0.3 / 1.3 / 0.4
    mu = E / 2.6
    J = 0.64
    # 一様な圧縮での Cauchy 応力とエネルギーを積分・微分を別々にして照合。
    p = lam * (1 - J ** (-power)) / power if power else lam * np.log(J)
    U = lam * (J ** (-power) - 1 + power * np.log(J)) / power**2 if power else 0.5 * lam * np.log(J) ** 2
    expected = mu * ((J**2 - 1) / 2 - np.log(J)) + U
    energy = state.volume[-len(g.cells) :, 1].sum()
    assert energy == pytest.approx(g.volume.sum() * expected, rel=1e-12)
    Jvals, _, _, W, _ = g.field(x, E, 0.0, m.factors[1])
    np.testing.assert_allclose(Jvals, J, atol=1e-13)
    np.testing.assert_allclose(W, expected * m.factors[1], rtol=1e-12)
    trace = m.contact.support
    theory = (mu * (J**2 - 1) + p) / J
    np.testing.assert_allclose(trace.stress(x)[..., 2, 2], theory * trace.scale, rtol=1e-12)
    u = np.zeros_like(x)
    # 腱線維の張り始め（λ=1）を跨がず、支持層の自由節点だけを摂動する。
    interior = m.mount[1:-1].ravel()
    u[interior] = np.random.default_rng(831).normal(size=(len(interior), 3))
    h = 2e-8
    a, b = (m.evaluate(x + s * h * u, tangent=False) for s in (1, -1))
    dw = np.sum(a.volume[:, 1] - b.volume[:, 1]) / (2 * h)
    assert dw == pytest.approx(np.sum(state.internal * u), rel=1e-6, abs=1e-7)
    dk = (a.residual - b.residual) / (2 * h)
    assert np.linalg.norm(state.tangent @ u[m.movable].ravel() - dk) / np.linalg.norm(dk) < 1e-7


def test_compression_sensitivity_preserves_dilation_and_reference_tangent():
    from fingersim.fem.pip.constitutive import response

    eye = np.eye(3)[None, None]
    axis = np.array([[1.0, 0.0, 0.0]])
    for s in (1.0, 1.1):
        a = response(s * eye, axis, 6, 0.3, 0)
        b = response(s * eye, axis, 6, 0.3, 0, compression=4.0)
        for p, q in zip(a, b, strict=True):
            np.testing.assert_array_equal(p, q)
    for n in junction.COMPRESSION:
        h = 1e-7
        f = response((1 - h) * eye, axis, 6, 0.3, 0, compression=n)[0][0, 0]
        np.testing.assert_allclose(f / -h, 15 * np.eye(3), rtol=3e-6)
    with pytest.raises(ValueError, match="等方"):
        response(eye, axis, 6, 0.3, 144.0, compression=2)
    with pytest.raises(ValueError, match="圧縮則"):
        api["Refined"](source(), 1, 1, "uniform", 4, compression=9.0)


compression = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-compression.py"))


def test_reference_volume_tail_splits_last_weight_and_is_independent_of_subdivision():
    part = compression["partition"]
    v = np.array([1.0, 0.2, 0.8])
    w = np.array([0.6, 0.1, 0.3])
    p = (0.05, 0.2, 0.4, 1.0)
    values = part(v, w, p)
    np.testing.assert_allclose(values, [0.2, 0.5, 0.65, 0.86])
    np.testing.assert_allclose(values, part(np.repeat(v, 2), np.repeat(w / 2, 2), p))
    for bad in ((v, w, [0]), (v[1:], w, p), (v, -w, p), (np.array([1, 0, np.nan]), w, p)):
        with pytest.raises(ValueError, match="割合"):
            part(*bad)


@pytest.mark.parametrize("rule", ["gauss2", "gauss4", "lobatto4"])
def test_energy_replay_changes_only_compressed_reference_volume(rule):
    X = (CORNERS + 1) / 2
    ids = np.array([[[0, 1], [3, 2]], [[4, 5], [7, 6]]])
    g = junction.Geometry(X, np.arange(8)[None], ids, rule=rule, compression=2)
    mod = 6 * g.profile("uniform")
    for z in (0.49, 1.1):
        x = X.copy()
        x[:, 2] *= z
        stats, energies = compression["profile"](x, g, mod)
        expect = g.field(x, 6.0, 0.0, g.profile("uniform"))[3]
        assert stats["energy_N_mm"] == pytest.approx((g.volume * expect).sum())
        assert stats["effective_volume_mm3"] == pytest.approx(1.0)
        assert stats["mean_worst_1pct_J"] == pytest.approx(z)
        assert stats["energy_below_0p5_fraction"] == pytest.approx(1.0 if z < 0.5 else 0.0)
        if z < 1:
            assert np.all(np.diff(list(energies.values())) > 0)
        else:
            assert len(set(energies.values())) == 1


@compiler
@pytest.mark.parametrize("power", [0.0, 2.0])
@pytest.mark.parametrize("distortion", [0.0625, 1.0, 4.0])
def test_distortion_tangent_fixed_volume_and_shear(power, distortion):
    m = api["Refined"](
        source(),
        1,
        1,
        "proximal",
        4,
        rule="lobatto3",
        grade="bone",
        recess=0.25,
        compression=power,
        distortion=distortion,
    )
    g = m.blocks[1]
    F = np.array([[1.02, 0.05, 0.63], [0, 0.93, -0.21], [0.0, 0.0, 0.71]])
    x = m.X @ F.T
    state = m.evaluate(x)
    stats, variants = compression["profile"](x, g, 6 * m.factors[1], "distortion")
    assert stats["energy_N_mm"] == pytest.approx(state.volume[-len(g.cells) :, 1].sum(), rel=1e-11)
    assert stats["energy_N_mm"] == pytest.approx(variants[distortion])
    assert variants[0] < variants[1] < variants[4]
    u = np.zeros_like(x)
    interior = m.mount[1:-1].ravel()
    u[interior] = np.random.default_rng(68783).normal(size=(len(interior), 3))
    h = 2e-8
    a, b = (m.evaluate(x + sign * h * u, tangent=False) for sign in (1, -1))
    assert np.sum(a.volume[:, 1] - b.volume[:, 1]) / (2 * h) == pytest.approx(
        np.sum(state.internal * u), rel=2e-6, abs=1e-7
    )
    dk = (a.residual - b.residual) / (2 * h)
    assert np.linalg.norm(state.tangent @ u[m.movable].ravel() - dk) / np.linalg.norm(dk) < 1e-7
    # 同じ面での応力を直接の計算と照合。
    J = np.linalg.det(F)
    dev = (F @ F.T) * J ** (-2 / 3)
    expected = 6 / 2.6 * distortion * (np.trace(dev) - 3) * dev[0, 2] / J + 6 / 2.6 * (F @ F.T)[0, 2] / J
    trace = m.contact.support
    np.testing.assert_allclose(trace.stress(x)[..., 0, 2], trace.scale * expected, rtol=2e-12)


def test_extra_energy_does_not_stiffen_pure_dilation_or_change_linear_law():
    from fingersim.fem.pip.constitutive import response

    a = np.array([[1.0, 0.0, 0.0]])
    for scale in (0.76, 1.0, 1.44):
        F = scale * np.eye(3)[None, None]
        ref = response(F, a, 6, 0.3, 0.0, compression=2)
        check = response(F, a, 6, 0.3, 0.0, compression=2, distortion=4.0)
        for x, y in zip(ref, check, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-12)
    for d in junction.DISTORTION:
        for gamma in (1e-5, 0.7):
            F = np.eye(3)[None, None]
            F[0, 0, 0, 2] = gamma
            sigma, W = response(F, a, 6, 0.3, 0, compression=2.0, distortion=d)
            assert sigma[0, 0, 0, 2] == pytest.approx(6 / 2.6 * (gamma + d * gamma**3), rel=1e-11)
            assert W.item() == pytest.approx(6 / 2.6 * (0.5 * gamma**2 + d * gamma**4 / 4), abs=1e-13)
    with pytest.raises(ValueError):
        response(F, a, 6, 0.3, 2.0, distortion=1.0)


@pytest.mark.parametrize("n", [2, 4])
def test_wall_layers_preserve_three_dimensional_sloped_face(n):
    bottom, _, top = source()[4][source()[-1]]
    bottom[:, 1, 2] -= 0.035
    fine = np.linspace(bottom, top, 9)
    coarse = fine[:: 8 // n]
    expected = api["move_wall"](coarse, api["wall_fraction"](coarse, 0.25))
    fraction = api["wall_fraction"](fine, 0.25)
    actual = api["move_wall"](fine, fraction, n)
    np.testing.assert_array_equal(actual[:: 8 // n], expected)
    np.testing.assert_array_equal(actual[:, :, 1:], fine[:, :, 1:])
    np.testing.assert_array_equal(actual[[0, -1]], fine[[0, -1]])
    for i in range(n):
        q = slice(i * 8 // n, (i + 1) * 8 // n + 1)
        target = np.linspace(expected[i], expected[i + 1], 8 // n + 1)
        np.testing.assert_allclose(actual[q], target, atol=1e-15)
    wrong = np.interp(np.arange(9), np.arange(n + 1) * (8 // n), fraction[:: 8 // n, 0, 0])
    shifted = api["move_wall"](fine, wrong[:, None, None])
    assert np.abs(actual[..., 2] - shifted[..., 2]).max() > 1e-5
    for invalid in (8, 3, -1, True, 2.0):
        with pytest.raises(ValueError, match="整数倍"):
            api["move_wall"](fine, fraction, invalid)


def test_added_nodes_and_restricted_work():
    wall = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-wall-layers.py"))
    interpolate = wall["apply"]
    rng = np.random.default_rng(57)
    for n, m in [(2, 4), (2, 8), (4, 8)]:
        P = wall["linear_map"](n, m)
        u = rng.standard_normal((n + 1, 5, 13, 3))
        f = rng.standard_normal((m + 1, 5, 13, 3))
        x = interpolate(P, u)
        np.testing.assert_array_equal(x[:: m // n], u)
        np.testing.assert_allclose(x[1], (1 - n / m) * u[0] + (n / m) * u[1])
        assert np.sum(x * f) == pytest.approx(np.sum(u * interpolate(P.T, f)))
        # 細分した第一区間だけの自己平衡力。粗い場の仮想仕事は厳密に 0。
        h = np.zeros(m + 1)
        h[:3] = [1, -2, 1]
        np.testing.assert_array_equal(interpolate(P.T, h), 0)
    for n, m in [(8, 4), (2, 3), (0, 4), (2, 2)]:
        with pytest.raises(ValueError):
            wall["linear_map"](n, m)
    left, held, right = [dict.fromkeys(wall["METRICS"], v) for v in (1, 0.8, 1.5)]
    rows = list(wall["partition"](left, held, right))
    assert all(
        r["layers"] == pytest.approx(-0.2) and r["shape"] == pytest.approx(0.7) and r["total"] == 0.5 for r in rows
    )


@pytest.mark.parametrize("length", [1, 4, 16])
def test_dyadic_tip_partition_and_coordinate_map(length):
    prev = api["rim_columns"](length, 0)
    for n in range(1, 11):
        columns = api["rim_columns"](length, n)
        assert np.isin(prev, columns).all()
        assert len(columns) == len(prev) + 2
        order = np.diff(columns)
        assert order.min() == 1 / (length * 2**n)
        assert max((order[1:] / order[:-1]).max(), (order[:-1] / order[1:]).max()) <= 2
        prev = columns
    with pytest.raises(ValueError):
        api["rim_columns"](length, -1)


@compiler
def test_tip_refinement_keeps_axes_volumes_contact_and_modulus_at_material_coordinates():
    from fingersim.fem.pip import transfer

    src = source()
    cfg = dict(p2_order=4, grade="bone", rule="gauss4", recess=0.25, compression=2, distortion=0.25)
    a, b = (api["Refined"](src, 1, 1, "proximal", 4, tip=n, **cfg) for n in [0, 4])
    np.testing.assert_array_equal(b.X[b.grid[:, :, b.old_columns]], a.X[a.grid])
    np.testing.assert_array_equal(b.X[b.mount[:, :, b.old_bond]], a.X[a.mount])
    for i, (p, c) in enumerate(zip(a.blocks, b.blocks, strict=True)):
        assert c.volume.sum() == pytest.approx(p.volume.sum(), abs=1e-13)
        cols = b.old_bond if i else b.old_columns
        axis = p.axis.reshape(*p.shape, 3).repeat(np.diff(cols), axis=2)
        np.testing.assert_array_equal(c.axis, axis.reshape(-1, 3))
    assert b.near_start == 20 and b.rim_width == 5
    np.testing.assert_array_equal(b.stiffness, a.stiffness.reshape(12, 32).repeat(np.diff(b.old_columns), 1).ravel())
    support = b.blocks[1]
    # The proximal profile is a cubic in material length over the proximal quarter.
    # Each subcell uses the same polynomial, including shared-surface stress.
    assert support.abscissa[1] == 1 / 128
    assert support.abscissa[5] == 1 / 8
    assert np.isclose(np.average(b.factors[1], weights=support.volume), 1)
    for k, f in transfer.virtual_masks(len(support.abscissa) - 1, coordinates=support.abscissa).items():
        np.testing.assert_allclose(f[b.old_bond], transfer.virtual_masks(8)[k])
    q = np.linspace(0, 1, 33)
    for depth in (q, q * 0 + 1):
        x = a.blocks[1].profile_at("proximal", q, np.ones_like(q), depth=depth)
        y = support.profile_at("proximal", q, np.ones_like(q), depth=depth)
        np.testing.assert_allclose(x, y, rtol=1e-11)
    with pytest.raises(ValueError):
        support.grade_length(support.abscissa)


def test_dyadic_surface_layers():
    for t in (2, 4, 8):
        p = api["face_depths"](t, 0)
        np.testing.assert_array_equal(p, np.arange(t + 1))
        for n in range(1, 11):
            q = api["face_depths"](t, n)
            np.testing.assert_array_equal(q, t - q[::-1])
            assert len(q) == t + 2 * n + 1 and np.isin(p, q).all()
            assert np.diff(q).min() == 2.0 ** (-n)
            assert np.max(np.diff(q)[1:] / np.diff(q)[:-1]) <= 2
            p = q
    for t, n in [(1, 1), (0, 0), (2, -1), (4, 11), (2, True)]:
        with pytest.raises(ValueError):
            api["face_depths"](t, n)


@compiler
def test_nested_surface_refinement_preserves_parent_material_geometry_and_affine_work():
    src = source()
    cfg = dict(p2_order=4, grade="bone", rule="gauss4", recess=0.25, compression=2, distortion=0.25)
    a, b = (api["Refined"](src, 1, 1, "proximal", 4, tip=n, tip_depth=n, **cfg) for n in [0, 3])
    np.testing.assert_array_equal(b.X[b.grid[b.old_zt][:, :, b.old_columns]], a.X[a.grid])
    np.testing.assert_array_equal(b.X[b.mount[b.old_zm][:, :, b.old_bond]], a.X[a.mount])
    np.testing.assert_array_equal(b.X[b.mount[-1]], b.X[b.grid[0, :, b.rim :]])
    assert b.grid.shape == (9, 13, 39) and b.mount.shape == (9, 13, 12)
    assert len(b.X) == len(np.unique(np.r_[b.cut.ravel(), b.bottom.ravel(), b.movable]))
    np.testing.assert_array_equal(b.stiffness, a.stiffness.reshape(12, 32).repeat(np.diff(b.old_columns), 1).ravel())
    f = np.array([[1.05, -0.06, 0.13], [0.01, 0.97, 0.03], [0.02, 0.0, 0.89]])
    fixed = b.interpolate(src[4] @ f.T)
    np.testing.assert_allclose(fixed[b.cut], (b.X @ f.T)[b.cut], atol=2e-14)
    # 基準壁の変更は親の節点変位に含めないため、平衡比較には変更後に同じ F を与える。
    for j, (p, q) in enumerate(zip(a.blocks, b.blocks, strict=True)):
        axis = (
            p.axis.reshape(*p.shape, 3)
            .repeat(np.diff(b.old_zm if j else b.old_zt), 0)
            .repeat(np.diff(b.old_bond if j else b.old_columns), 2)
        )
        np.testing.assert_array_equal(q.axis, axis.reshape(-1, 3))
        assert q.volume.sum() == pytest.approx(p.volume.sum(), abs=2e-13)
        assert q.depth.min() < p.depth.min() and q.depth.max() > p.depth.max()
        np.testing.assert_allclose(q.depth_position(b.old_zm), [0, 0.5, 1])
        np.testing.assert_allclose(np.average(b.factors[j], weights=q.volume), 1.0)
        energies = []
        for model, g in [(a, p), (b, q)]:
            E, _, ksi = model.laws[j]
            J, _, _, W, _ = g.field(model.X @ f.T, E, ksi, model.factors[j])
            np.testing.assert_allclose(J, np.linalg.det(f), atol=2e-12)
            energies.append(np.sum(W * g.volume))
        np.testing.assert_allclose(*energies, rtol=2e-12, atol=2e-13)
        with pytest.raises(ValueError):
            q.grade_depth(q.ordinates)
        with pytest.raises(ValueError):
            p.grade_depth(np.zeros(p.shape[0] + 1))
    xy = np.linspace(0, 1, 19)
    for z in [0, 0.13, 0.5, 0.84, 1]:
        factors = [
            g.profile_at("proximal", xy, np.ones_like(xy), depth=np.full_like(xy, z))
            for g in (a.blocks[1], b.blocks[1])
        ]
        np.testing.assert_allclose(*factors, rtol=1e-11)


@pytest.mark.parametrize("layers", (2, 4, 8))
def test_internal_wall_depth_clustering(layers):
    z = api["face_depths"](layers, 1, 1)
    np.testing.assert_array_equal(z, np.arange(2 * layers + 1) / 2)
    for k in range(2, 6):
        depth = api["face_depths"](layers, k, k)
        np.testing.assert_array_equal(depth, layers - depth[::-1])
        assert np.isin(z, depth).all()
        for j in range(1, layers):
            i = np.searchsorted(depth, j)
            np.testing.assert_array_equal(depth[i - 1 : i + 2] - j, [-(2.0**-k), 0, 2.0**-k])
        assert np.max(np.diff(depth)[1:] / np.diff(depth)[:-1]) <= 2
        z = depth
    for k in (False, -1, 11):
        with pytest.raises(ValueError):
            api["face_depths"](layers, 1, k)


@compiler
def test_only_wall_clustering_retains_tendon_shape_and_shared_nodes():
    src = source()
    opts = dict(recess=0.25, p2_order=4, grade="bone", rule="gauss4", tip=3)
    a, b = (api["Refined"](src, 1, 1, "proximal", 4, wall_depth=n, **opts) for n in [0, 3])
    np.testing.assert_array_equal(b.grid, a.grid)
    np.testing.assert_array_equal(b.X[b.grid], a.X[a.grid])
    np.testing.assert_array_equal(b.X[b.mount[b.old_zm]], a.X[a.mount])
    np.testing.assert_array_equal(b.X[b.mount[-1]], b.X[b.grid[0, :, b.rim :]])
    np.testing.assert_allclose(b.blocks[1].volume.sum(), a.blocks[1].volume.sum(), rtol=1e-12)
    np.testing.assert_allclose(np.average(b.factors[1], weights=b.blocks[1].volume), 1)
    np.testing.assert_allclose(b.blocks[1].depth_position(b.old_zm), [0, 0.5, 1])
    assert b.mount.shape[0] == 9 and len(b.grid) == 3


@compiler
def test_prolongation_from_tip_state_is_nested_and_only_supplies_an_initial_value():
    src = source()
    cfg = dict(rule="gauss4", grade="bone", recess=0.25, tip_depth=1, wall_depth=2)
    a, b, c = (api["Refined"](src, 1, 2, "proximal", 4, tip=n, **cfg) for n in [0, 2, 4])
    pts = a.X + np.random.default_rng(41).uniform(-0.0001, 0.0001, a.X.shape)
    y = b.lift_tip(a, pts)
    assert y.flags.c_contiguous
    np.testing.assert_allclose(c.lift_tip(b, y), c.lift_tip(a, pts), atol=1e-14)
    np.testing.assert_array_equal(y[b.grid[:, :, np.searchsorted(b.columns, a.columns)]], pts[a.grid])
    np.testing.assert_array_equal(y[b.grid[0, :, b.rim :]], y[b.mount[-1]])
    with pytest.raises(ValueError):
        a.lift_tip(b, y)
    a.X[1, 2] += 0.01
    with pytest.raises(ValueError):
        c.lift_tip(a, pts)


def test_material_location_one_sided_and_bounds():
    knots = [0, 0.25, 0.5, 1]
    p, t = rim_field.locate(knots, [0, 0.25, 0.25, 0.5, 0.75, 1], [True, True, False, True, False, False])
    np.testing.assert_array_equal(p, [0, 0, 1, 1, 2, 2])
    np.testing.assert_array_equal(t, [0, 1, 0, 1, 0.5, 1])
    for x, y in (([0, 0.3, 0.3, 1], [0.3]), (knots, [np.nan]), (knots, [1.01]), ([0.1, 1], [0.5]), (knots, [])):
        with pytest.raises(ValueError):
            rim_field.locate(x, y, np.zeros(len(y), bool))
    with pytest.raises(ValueError):
        rim_field.locate(knots, [0.5], [])


def test_material_deformed_field_rigid_rotation_and_unphysical_cells():
    X = np.tile((CORNERS + 1) / 2, (5, 1, 1))
    X[:, :, 2] *= 0.042 + 0.023 * X[:, :, 0] + 0.004 * X[:, :, 1]
    xi = np.random.default_rng(2).uniform(size=(5, 3))
    R = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    x = X @ R.T + [90, 11, 1]
    start, end, F, N = rim_field.evaluate_cells(X, x, xi)
    np.testing.assert_allclose(N.sum(1), 1.0)
    np.testing.assert_allclose(start[:, :2], xi[:, :2])
    np.testing.assert_allclose(end, start @ R.T + [90, 11, 1], atol=5e-14)
    np.testing.assert_allclose(F, np.broadcast_to(R, F.shape), atol=4e-13)
    for bad, y, coord in ((X[:, :6], x, xi), (-X, x, xi), (X, x, np.ones_like(xi) * 2), (X, x[:2], xi)):
        with pytest.raises(ValueError):
            rim_field.evaluate_cells(bad, y, coord)


@compiler
@pytest.mark.parametrize("rule", ["gauss2", "gauss4", "lobatto3", "lobatto4"])
def test_material_point_replay_on_graded_mesh(rule):
    m = api["Refined"](
        source(),
        2,
        1,
        "proximal",
        4,
        interior=1,
        rule=rule,
        grade="bone",
        tip=3,
        tip_depth=1,
        wall_depth=2,
        recess=0.25,
        compression=2,
        distortion=1,
    )
    g = m.blocks[1]
    # 無作為に選んだ積分点と、要素の八隅（両側の極限を含む）。
    rng = np.random.default_rng(43)
    x = m.X + rng.normal(scale=1e-5, size=m.X.shape)
    xi = (junction.solid_rule(rule)[0] + 1) / 2
    e = rng.integers(len(g.cells), size=256)
    gp = rng.integers(len(xi), size=len(e))
    u = xi[gp]
    i = g.indices[e][:, 1]
    across = m.row_coordinates
    w = across[i] + (across[i + 1] - across[i]) * u[:, 1]
    pts = np.column_stack([g.s[e, gp], w, g.depth[e, gp]])
    values = rim_field.sample(m, x, pts, u == 1)
    np.testing.assert_array_equal(values["element"], e + 1)
    np.testing.assert_allclose(values["E_MPa"], m.laws[1][0] * m.factors[1][e, gp], atol=2e-13)
    for key, v in zip(
        ("J", "axial_MPa", "shear_MPa", "energy_MPa", "length"), g.field(x, 6, 0, m.factors[1]), strict=True
    ):
        np.testing.assert_allclose(values[key], v[e, gp], atol=1e-11)
    with pytest.raises(ValueError):
        rim_field.sample(m, x, pts, u[:, 0] == 1)


def test_effective_volume_localized_and_constant_fields():
    w = [1, 2, 1, 4]
    assert rim_field.volume_moments(w, [0] * 4)["effective_volume_mm3"] is None
    q = rim_field.volume_moments(w, [0, 0, 0, 2])
    assert q["mean"] == 1 and q["rms"] == pytest.approx(np.sqrt(2))
    assert q["effective_volume_mm3"] == pytest.approx(4)
    assert rim_field.volume_moments(w, [3] * 4)["effective_volume_mm3"] == pytest.approx(8)
    for a, b in ((w, [-1] * 4), ([0], [1]), ([2], [np.nan]), (w, [1, 1])):
        with pytest.raises(ValueError):
            rim_field.volume_moments(a, b)


@compiler
def test_resampling_changes_only_the_first_parent_cell_and_preserves_both_ends():
    src = source()
    cfg = dict(p2_order=4, tip=2, tip_depth=2, wall_depth=2, recess=0.25, grade="bone", rule="gauss4")
    a, b = (api["Refined"](src, 1, 1, "proximal", 4, resample_wall=v, **cfg) for v in (0, 1))
    np.testing.assert_array_equal(a.X[a.grid], b.X[b.grid])
    # 近位壁での差は第1親区画の内部節点に線形内挿される。
    first = a.old_bond[1]
    np.testing.assert_array_equal(a.X[a.mount[:, :, first:]], b.X[b.mount[:, :, first:]])
    shift = (b.X[b.mount] - a.X[a.mount])[:, :, :first]
    scale = 1 - (b.columns[b.rim : b.rim + first] - 24)
    np.testing.assert_allclose(shift, shift[:, :, :1] * scale[None, None, :, None], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(a.X[a.mount[a.old_zm]], b.X[b.mount[b.old_zm]])
    for old, new in zip(a.blocks, b.blocks, strict=True):
        np.testing.assert_array_equal(old.axis, new.axis)
    height = src[4][src[-1][-1, :, 0], 2] - src[4][src[-1][0, :, 0], 2]
    depth = (b.z_mount / b.c.support)[:, None]
    expected = 4 * depth * (1 - depth) * cfg["recess"] * height
    diff = b.X[b.mount[:, :, 0], :2] - src[4][src[-1][-1, :, 0], :2]
    np.testing.assert_allclose(np.linalg.norm(diff, axis=2), expected, atol=1e-14)
    assert a.blocks[1].volume.sum() > b.blocks[1].volume.sum()
    np.testing.assert_allclose(np.average(b.factors[1], weights=b.blocks[1].volume), 1.0)
    r = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    np.testing.assert_allclose(b.interpolate(src[4] @ r + [0.0, 0.2, 0.0]), b.X @ r + [0.0, 0.2, 0.0], atol=4e-14)
    with pytest.raises(ValueError, match="再標本化"):
        api["Refined"](src, 1, 1, "uniform", 4, resample_wall=1, recess=0.25)
    with pytest.raises(ValueError, match="再標本化"):
        api["Refined"](src, 1, 1, "uniform", 4, resample_wall=1, tip_depth=2)
    with pytest.raises(ValueError, match="再標本化"):
        api["Refined"](src, 1, 1, "uniform", 4, resample_wall=1, wall_layers=2, **cfg)


def test_wall_depths_strictly_increasing():
    src = source()
    X = src[4][src[-1]]
    for z in ([0, 0, 1], [0, 0.5], [0, np.nan, 1], [0, 0.5, 1.2]):
        with pytest.raises(ValueError, match="厚さ座標"):
            api["wall_fraction"](X, 0.25, depths=z)


def test_equal_peaks_can_hide_a_change_at_each_material_point():
    u = np.array([[0, 0.25, 0.5], [0, 0.75, 0.5], [1, 0, 1]])
    a = dict(
        X=u,
        x=u,
        material_axis=np.tile([1.0, 0, 0], (3, 1)),
        E_MPa=np.full(3, 6.0),
        shear_MPa=np.array([1.0, 3.0, 2.0]),
        J=np.array([0.9, 0.7, 0.8]),
    )
    b = dict(a, x=u + [0, 0, 0.2], shear_MPa=np.array([3.0, 1.0, 2.0]), J=np.array([0.8, 0.85, 0.81]))
    tau, j, other, _ = list(rim_field.section_differences(u, a, b))
    assert tau["difference"] == 0 and tau["max_abs"] == 2 and tau["rms"] == 2
    assert (tau["first_index"], tau["second_index"]) == (1, 0)
    assert tau["first_at_second"] == tau["second_at_first"] == 1
    assert j["difference"] == pytest.approx(0.1) and j["max_abs"] == pytest.approx(0.15)
    assert j["displacement_change_mm"] == pytest.approx(0.2) and other["rms"] == 0
    for change in (dict(X=u + 1), dict(E_MPa=np.ones(3)), dict(x=u[:1]), dict(J=np.full(3, np.nan))):
        with pytest.raises(ValueError):
            list(rim_field.section_differences(u, a, b | change))


@compiler
def test_tangent_trial_changes_only_top_quarter_of_proximal_wall():
    src = source()
    cfg = dict(p2_order=4, tip=2, tip_depth=3, wall_depth=2, recess=0.25, grade="bone", rule="gauss4")
    a, b = (api["Refined"](src, 1, 1, "proximal", 4, resample_wall=v, **cfg) for v in (1, 2))
    np.testing.assert_array_equal(a.X[a.grid], b.X[b.grid])
    np.testing.assert_array_equal(a.X[a.mount[a.old_zm]], b.X[b.mount[b.old_zm]])
    u = 1 - b.z_mount[:, None] / b.c.support
    shift = b.X[b.mount[:, :, 0], :2] - a.X[a.mount[:, :, 0], :2]
    height = src[4][src[-1][-1, :, 0], 2] - src[4][src[-1][0, :, 0], 2]
    np.testing.assert_array_equal(shift[u[:, 0] >= 0.25], 0)
    np.testing.assert_allclose(
        np.linalg.norm(shift, axis=-1), np.sqrt(u) * np.maximum(1 - 4 * u, 0) ** 2 * 0.25 * height, atol=2e-15
    )
    assert np.linalg.norm(shift[-2]) > 0
    assert a.blocks[1].volume.sum() > b.blocks[1].volume.sum()
    np.testing.assert_allclose(np.average(b.factors[1], weights=b.blocks[1].volume), 1.0)
    with pytest.raises(ValueError, match="接線"):
        api["Refined"](src, 1, 1, "uniform", 4, resample_wall=2, tip_depth=1, recess=0.25)
    with pytest.raises(ValueError, match="再標本化"):
        api["Refined"](src, 1, 1, "uniform", 4, resample_wall=5, **cfg)


def test_tangent_trial_tip_tangent_and_join_derivative():
    eps = 2.0**-18
    t = np.array([0.0, 0.75 - eps, 0.75, 0.75 + eps, 1 - eps**2, 1.0])
    x = np.array([[[[0.0, 0.0, z], [1.0, 0.0, z]], [[0.0, 1.0, z], [1.0, 1.0, z]]] for z in t])
    offset = api["wall_fraction"](x, 0.25, depths=t, tangent=True)[:, 0, 0]
    assert offset[0] == offset[-1] == 0
    np.testing.assert_allclose(np.diff(offset[1:4]) / eps, -0.5, atol=5e-6)
    assert offset[-2] / eps == pytest.approx(0.25, abs=5e-6)


def test_contact_band_refinement_keeps_rim_and_material_boundaries():
    columns = api["rim_columns"]
    for tip in (0, 4, 8):
        base = columns(2, tip)
        for n in (2, 4, 8, 16, 32):
            fine = columns(2, tip, n)
            assert len(fine) == len(base) + 2 * (n - 1)
            assert np.isin(base, fine).all()
            for p in (lambda x: x >= 23.5, lambda x: x <= 22.5):
                np.testing.assert_array_equal(fine[p(fine)], base[p(base)])
            assert np.all(np.diff(fine[(fine >= 22.5) & (fine <= 23.5)]) == 0.5 / n)
            assert np.isin(columns(2, tip, n // 2 if n > 2 else 0), fine).all()
    for length, count in ((4, 2), (2, 1), (2, True), (2, 2.0), (2, 3), (2, -1)):
        with pytest.raises(ValueError):
            columns(length, 4, count)


@compiler
def test_lip_tangent_direction_preserves_attachment_and_matches_affine_motion():
    src = source()
    X = src[4]
    # 直前の辺だけを傾け、付着部の内側から外挿する場合を識別する。
    X[src[-2][0, :, 23], 2] += 0.004
    cfg = dict(tip=1, tip_depth=4, wall_depth=1, recess=0.25, rule="gauss4", grade="bone")
    a, b, c = [api["Refined"](src, 1, 1, "proximal", 4, resample_wall=v, **cfg) for v in (1, 3, 4)]
    np.testing.assert_allclose(b.X + c.X, 2 * a.X, atol=1e-15)
    upper = b.z_mount / b.z_mount[-1] > 0.75
    for m in b, c:
        for ids in (m.grid, m.mount[~upper], m.mount[m.old_zm], m.mount[:, :, m.old_bond[1] :]):
            np.testing.assert_array_equal(m.X[ids], a.X[ids])
        R = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        d = np.array([5.0, -2.0, 1.5])
        np.testing.assert_allclose(m.interpolate(X @ R + d), m.X @ R + d, rtol=0, atol=5e-15)
        edge = X[src[-2][0, :, 23]] - X[src[-2][0, :, 24]]
        lip = m.X[m.mount[-2, :, 0]] - a.X[a.mount[-2, :, 0]]
        np.testing.assert_allclose(np.cross(edge, lip), 0, atol=1e-15)
        assert np.all((lip * edge).sum(1) * (1 if m is b else -1) > 0)


def test_lip_contact_has_a_unique_limiting_tangent():
    from fingersim.fem.pip.support import lip_fraction

    *_, x, _, g, m = source()
    h = x[m]
    a = x[g[0, :, 23]]
    u = np.array([1, 0.5, 0.25, 2**-12, 2**-24, 0.0])
    w = lip_fraction(1 - u, h, a, 0.25, distal=False)
    assert not w[[0, 1, 2, 5]].any()
    assert np.all(w[3:5] > 0)
    q = w[-2, :, 0] * np.linalg.norm(a - h[-1, :, 0], axis=1)
    np.testing.assert_allclose(q / np.sqrt(u[-2]), 0.25 * 0.08, rtol=5e-7)
    for bad, other in (([0, 0.5, 1], a), (1 - u, h[-1, :, 0]), (1 - u, a * np.nan)):
        with pytest.raises(ValueError):
            lip_fraction(bad, h, other, 0.25, distal=False)


def test_exact_opening_angle_has_extremum_away_from_vertices_and_midpoint():
    from fingersim.fem.pip.rim_field import opening

    p = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    a = p + np.array([[-1.0, 0.0, -0.5], [-1.0, 0.0, 1.5]])
    b = a - [0.0, 0.0, 0.5]
    result = opening(p, a, b, [0, 1])
    assert result["max_u"] == pytest.approx(0.375)
    assert result["max_deg"] == pytest.approx(np.degrees(np.arctan2(0.5, 1 - 0.25**2)))
    assert result["min_deg"] == pytest.approx(np.degrees(np.arctan2(0.5, 2.5)))
    rot = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    other = opening(*(v @ rot + [0.5, -2.0, -1] for v in (p, a, b)), [0, 1])
    assert result == pytest.approx(other, abs=2e-12)
    # 一方の面が回り込んだときは負の角度も捨てない。
    assert opening(p, b, a, [0, 1])["min_deg"] == pytest.approx(-result["max_deg"])
    with pytest.raises(ValueError, match="平行"):
        opening(p, p + np.array([[-1, 0, 0], [1, 0, 0]]), b, [0, 1])
    with pytest.raises(ValueError, match="共有|辺"):
        opening(p, a, b, [0, 0])


@pytest.mark.parametrize("degrees", [-10.0, 0.0, 55.0, 90.0, 150.0, 180.0, 183.0])
def test_signed_opening_about_width_axis(degrees):
    from fingersim.fem.pip.rim_field import opening

    p = np.array([[0.0, i, 0.0] for i in range(3)])
    t = np.deg2rad(degrees)
    q = opening(p, p + [-1.0, 0.1, 0], p + [-np.cos(t), -0.1, -np.sin(t)], [0, 0.3, 1])
    assert q["min_deg"] == pytest.approx(degrees, abs=1e-12)
    assert q["max_deg"] == pytest.approx(degrees, abs=1e-12)


@pytest.mark.parametrize("kind", [3, 4])
def test_parabolic_seed_changes_only_the_solve_start(kind):
    src = source()
    X = src[4]
    X[src[-2][0, :, 23], 2] += 0.004
    cfg = dict(tip=2, tip_depth=3, wall_depth=1, recess=0.25, rule="gauss4", grade="bone")
    base, m = [api["Refined"](src, 1, 2, "proximal", 4, resample_wall=i, **cfg) for i in (1, kind)]
    R = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    y = X @ R + [0.2, -0.5, 0.3]
    ref = m.X.copy()
    initial, d = m.wall_start(y)
    np.testing.assert_array_equal(initial, base.interpolate(y))
    np.testing.assert_array_equal(m.X, ref)
    np.testing.assert_allclose(m.interpolate(y), m.X @ R + [0.2, -0.5, 0.3], rtol=0, atol=1e-14)
    assert d["mapped_start_lower_J"] == pytest.approx(1.0, abs=1e-8)
    assert d["start_shift_mm"] > 0 and d["parabolic_start_inverted_gauss"] == 0
    assert d["parabolic_start_lower_J"] > 0
    with pytest.raises(ValueError):
        base.wall_start(y)


def test_winding_resolves_false_pseudonormal_both_ways_with_independent_rays(monkeypatch):
    from fingersim.fem.pip.surfaces import ray_membership, signed, surface

    igl = pytest.importorskip("igl")
    z, y, x = np.mgrid[:2, :2, :2]
    vertices, faces, _ = surface(np.stack([x + y, y, z * 0.002], axis=-1).astype(float))
    # 両方とも外接箱の内側。視線は外部と内部を奇偶で区別する。
    points = np.array([[0.25, 0.8, 0.001], [1.0, 0.5, 0.001]])
    for p, inside in zip(points, (False, True), strict=True):
        found, hits = ray_membership(p, vertices, faces)
        assert found == inside and len(hits) == 3 and all(k % 2 == inside for k in hits)
    monkeypatch.setattr(igl, "signed_distance", lambda *_: (np.array([-0.05, 0.001]),))
    proof = []
    np.testing.assert_allclose(signed(points, vertices, faces, check_winding=True, corrections=proof), [0.05, -0.001])
    assert [r["inside"] for r in proof] == [False, True]
    with pytest.raises(ValueError):
        signed(points, vertices, faces, corrections=[])
    monkeypatch.setattr(igl, "signed_distance", lambda *_: (np.array([0.05, 0.001]),))
    monkeypatch.setattr(igl, "winding_number", lambda *_: np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="不一致"):
        signed(points, vertices, faces, check_winding=True, corrections=[])


@compiler
@pytest.mark.parametrize("kind", [1, 2, 3, 4])
def test_fixed_wall_shape_is_the_restriction_of_the_coarse_map(kind):
    src = source()
    X = src[4]
    X[src[-2][0, :, 23], 2] += 0.004
    cfg = dict(tip=2, wall_depth=1, recess=0.25, rule="gauss4", grade="bone", resample_wall=kind)

    def model(d, fixed=0):
        return api["Refined"](src, 1, 2, "proximal", 4, tip_depth=d, shape_depth=fixed, **cfg)

    c = model(2)
    identical = model(2, 2)
    fine = model(4, 2)
    smooth = model(4)
    np.testing.assert_array_equal(c.X, identical.X)
    np.testing.assert_array_equal(fine.grid, smooth.grid)
    np.testing.assert_array_equal(fine.mount, smooth.mount)
    np.testing.assert_array_equal(fine.X[fine.grid], smooth.X[smooth.grid])
    assert np.max(abs(fine.X[fine.mount] - smooth.X[smooth.mount])) > 1.0e-6
    np.testing.assert_array_equal(c.X[c.mount], fine.X[fine.mount[fine.shape_index]])
    R = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    y = X @ R + [0.2, -0.5, 0.3]
    x = fine.interpolate(y)
    np.testing.assert_allclose(x, fine.X @ R + [0.2, -0.5, 0.3], rtol=0, atol=5.0e-15)
    # 追加した各断面で、元の体積写像と同じ位置にある。曲線そのものを
    # 再評価した場合とは上で区別する。回転後にも同じ写像を確認する。
    for state, cs in ((fine.X, c.X), (x, c.interpolate(y))):
        for j, q in enumerate(fine.z_mount):
            k = np.searchsorted(c.z_mount, q, side="right").clip(1, len(c.z_mount) - 1)
            t = (q - c.z_mount[k - 1]) / (c.z_mount[k] - c.z_mount[k - 1])
            np.testing.assert_allclose(
                state[fine.mount[j]], (1 - t) * cs[c.mount[k - 1]] + t * cs[c.mount[k]], rtol=0, atol=4e-15
            )
    if kind >= 3:
        seed, _ = fine.wall_start(y)
        np.testing.assert_allclose(seed[fine.mount[fine.shape_index]], c.wall_start(y)[0][c.mount], rtol=0, atol=5e-15)
    for invalid in (-1, True, 2.5, 5):
        with pytest.raises(ValueError, match="壁形状"):
            model(4, invalid)
    cfg["resample_wall"] = 0
    with pytest.raises(ValueError, match="壁形状"):
        model(4, 2)


@compiler
def test_support_peaks_use_same_shear_direction_and_volume_and_separate_the_grid():
    src = source()
    cfg = dict(tip_depth=2, wall_depth=1, rule="gauss2", recess=0.25, resample_wall=3, compression=2, distortion=0.25)
    a, b = [api["Refined"](src, 1, 1, "uniform", 4, tip=k, **cfg) for k in (1, 2)]
    F = np.array([[1.0, 0, 0], [0, 1.0, 0], [0.05, 0, 1.0]])
    x = a.X @ F.T
    y = b.X @ F.T
    g = a.blocks[1]
    val = g.field(x, 6.0, 0.0, a.factors[1])[2].max()
    first = rim_field.probe_grid(a, b, x, y, val, chunk=17)
    assert first["points"] == g.volume.size and first["relative_L2"] < 1e-10
    assert first["own_self_shear_MPa"] == pytest.approx(val)
    assert first["own_self_principal_max"] == pytest.approx(np.linalg.svd(F, compute_uv=False)[0])
    assert first["volume_mm3"] == pytest.approx(g.volume.sum())
    second = rim_field.probe_grid(b, a, y, x, val)
    res = rim_field.peak_split(first, second)
    assert abs(res["delta_MPa"]) < 1e-10 and abs(res["stations_MPa"]) < 1e-10 and abs(res["deformation_MPa"]) < 1e-10
    with pytest.raises(ValueError, match="最大応力"):
        rim_field.probe_grid(a, b, x, y, val + 0.3)
    b.blocks[1].axis[2] = [0.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="material_axis"):
        rim_field.probe_grid(a, b, x, y, val)
    with pytest.raises(ValueError):
        rim_field.support_points(a, -1, 0)
    b.blocks[1].distortion = 0.0
    with pytest.raises(ValueError, match="材料則"):
        rim_field.probe_grid(a, b, x, y, val)


def test_shift_of_peak_and_changes_of_deformation_do_not_collapse_into_one_term():
    p = dict(own_self_shear_MPa=2.0, other_self_shear_MPa=4.0)
    q = dict(own_self_shear_MPa=9.0, other_self_shear_MPa=3.0)
    z = rim_field.peak_split(p, q)
    assert z["deformation_MPa"] == 4.0 and z["stations_MPa"] == 3.0 and z["delta_MPa"] == 7.0
    assert z["deformation_min_MPa"] == 2.0 and z["deformation_max_MPa"] == 6.0
    with pytest.raises(ValueError):
        rim_field.peak_split(p, q | dict(other_self_shear_MPa=np.nan))


def test_common_material_points_compare_fixed_shape_and_full_contact_depth_only(monkeypatch):
    scan = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-field.py"))
    monkeypatch.setattr(rim_field, "section_differences", lambda *_: [dict(max_abs_index=0)])
    a = dict(
        source="a",
        wall_contact=True,
        accepted=True,
        tip_depth=4,
        shape_depth=0,
        resample_wall=3,
        fine_support=20,
        contact_layers=20,
        first_column=23,
    )
    b = a | dict(source="b", tip_depth=5, shape_depth=4, fine_support=22, contact_layers=22)

    def pairs(**kw):
        return list(scan["pairs"]([b | kw, a], dict(a=None, b=None)))

    (row,) = pairs()
    assert (row["axis"], row["low"], row["high"], row["first"], row["second"]) == ("tip_depth", 4, 5, "a", "b")
    assert not pairs(contact_layers=20)
    assert not pairs(contact_layers=21)
    assert not pairs(first_column=22)
    assert not pairs(shape_depth=0)
    assert not pairs(resample_wall=4)
    assert not pairs(accepted=False)
    assert not pairs(tip_depth=4, fine_support=20, contact_layers=20, shape_depth=3)


@compiler
@pytest.mark.parametrize("matrix,fiber", [(0.25, 0.0), (0, 0.25), (0.25, 0.25), (1.0, 1.0)])
def test_through_depth_material_transition_energy_stress_and_consistent_tangent(matrix, fiber):
    m = api["Refined"](
        source(),
        1,
        1,
        "proximal",
        4,
        rule="gauss4",
        tip_depth=1,
        grade="bone",
        compression=2,
        distortion=0.25,
        matrix_depth=matrix,
        fiber_depth=fiber,
    )
    g = m.blocks[1]
    t = g.transition
    assert (t.matrix_depth, t.fiber_depth) == (matrix, fiber)
    z = np.array([0, 1 - t.depth, 1 - t.depth / 2, 1])
    np.testing.assert_allclose(t.at(z), [0, 0, 0.5, 1])
    a = m.factors[1]
    assert (a > 0).all() and np.average(a, weights=g.volume) == pytest.approx(1.0, abs=1e-12)
    assert np.min(m.weights[1]) >= 0
    # 一様な三軸変形。中央索の引張線維と支持層の圧縮硬化を同時に励起。
    A = np.array([[1.06, 0.07, 0.025], [0, 1, 0.04], [0, 0, 0.85]])
    x = m.X @ A.T
    state = m.evaluate(x)
    np.testing.assert_allclose(state.internal.sum(0), 0, atol=2e-11)
    np.testing.assert_allclose(np.cross(x, state.internal).sum(0), 0, atol=2e-11)
    J, _, tau, W, _ = g.field(x, 6.0, 0.0, a)
    np.testing.assert_allclose(J, np.linalg.det(A), atol=5e-13)
    np.testing.assert_allclose((g.volume * W).sum(axis=1), state.volume[-len(g.cells) :, 1], atol=2e-12, rtol=2e-10)
    q = rim_field.support_points(m, t.first, t.first + 2)
    e = rim_field.sample(m, x, q, np.zeros_like(q, bool))
    np.testing.assert_allclose(e["energy_MPa"], W[t.first : t.first + 2].ravel(), atol=2e-10)
    np.testing.assert_allclose(e["shear_MPa"], tau[t.first : t.first + 2].ravel(), atol=2e-10)
    T = m.contact.tendon.stress(x)
    B = m.contact.support.stress(x)
    if matrix and fiber:
        np.testing.assert_allclose(T, B, atol=1e-10, rtol=1e-10)
    else:
        assert np.max(abs(T - B)) > 1e-3
    # エネルギー → 残差 → 接線を、組み立てを共用しない差分と照合。
    d = np.zeros_like(x)
    d[m.movable] = np.random.default_rng(8683).normal(size=(len(m.movable), 3))
    h = 1e-7
    plus, minus = [m.evaluate(x + j * h * d, tangent=False) for j in (1, -1)]
    dw = (plus.volume[:, 1] - minus.volume[:, 1]).sum() / (2 * h)
    assert dw == pytest.approx((state.internal * d).sum(), abs=2e-7, rel=2e-7)
    df = (plus.residual - minus.residual) / (2 * h)
    assert np.linalg.norm(state.tangent @ d[m.movable].ravel() - df) / np.linalg.norm(df) < 1e-7


@compiler
def test_transition_requires_layer_boundary_and_same_material_when_probing():
    base = dict(profile="proximal", order=4, rule="gauss4", grade="bone", tip_depth=1)
    src = source()
    for matrix, fiber in [(0.25, 0.5), (0, 0.125), (-1, 0), (0, True), (np.nan, 0), (0.2, 0)]:
        with pytest.raises(ValueError):
            api["Refined"](src, 1, 1, **base, matrix_depth=matrix, fiber_depth=fiber)
    a = api["Refined"](src, 1, 1, **base, matrix_depth=0.25)
    b = api["Refined"](src, 1, 1, **base, matrix_depth=0.25, fiber_depth=0.25)
    with pytest.raises(ValueError, match="遷移域"):
        rim_field.probe_grid(a, b, a.X, b.X, 0)


@compiler
def test_contact_prolongation_read_from_source_on_disk_checks_geometry_and_boundary(tmp_path):
    import json

    from fingersim.fem import worker

    program = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-fold.py"))
    src = source()
    cfg = dict(
        rule="gauss4",
        grade="bone",
        recess=0.25,
        tip_depth=1,
        wall_depth=2,
        width=1,
        length=2,
        profile="proximal",
        order=4,
    )
    a, b = (api["Refined"](src, tip=n, **cfg) for n in [2, 4])
    params = program["verify"]["DEFAULTS"] | cfg
    shared = dict(parent="a", parent_xplt="b", parent_fields="c", resolution=8, full_cycle=False)
    phase = shared | params | dict(tip=4)
    ready = shared | params | dict(tip=2, steps=[60], violations=[])
    p, q = tmp_path / "source.json", tmp_path / "positions.npy"
    old = a.X.copy()
    old[a.movable] += 1e-5
    np.save(q, old[None])
    ready.update(hashes={q.name: worker.digest(q)})

    def start(meta, initial=b.X[None]):
        p.write_text(json.dumps(meta))
        info = phase.copy()
        guess = program["initial_contact"](src, info, [60], b, initial, tmp_path)
        assert info["seed_tip"] == 2 and info["seed_trial_sha256"] == worker.digest(p)
        assert info["seed_positions_sha256"] == worker.digest(q)
        return guess

    np.testing.assert_allclose(start(ready), b.lift_tip(a, old), rtol=0, atol=1e-12)
    for bad in [
        dict(parent="d"),
        dict(violations=["mutual_mm"]),
        dict(tip=4),
        dict(grade="constant"),
        dict(matrix_depth=0.25),
        dict(steps=[61]),
        dict(full_cycle=True),
    ]:
        with pytest.raises(ValueError, match="粗い格子"):
            start(ready | bad)
    with pytest.raises(ValueError, match="骨側"):
        start(ready, b.X[None] + 5e-5)
    np.save(q, a.X[None])
    with pytest.raises(ValueError, match="粗い格子"):
        start(ready)


def test_constitutive_and_geometric_changes_are_separate_from_peak_migration():
    tool = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-transition.py"))
    v = np.zeros((4, 4, 2))
    for motion, law in np.ndindex(4, 4):
        v[motion, law] = np.array([4 - motion, 2 + motion]) + 7 * (law & 1) + 11 * (law >> 1)
    out = tool["partition"](v, separate_location=True)
    assert out["base"] == 4 and out["both"] == 23
    assert out["matrix"] == 7 and out["fiber"] == 11
    assert out["station"] == 1 and out["deformation"] == 0
    assert out["station_min"] == -2 and out["station_max"] == 4
    assert tool["partition"](v.max(axis=2))["deformation"] == 1
    v[2, 1, 0] = np.nan
    with pytest.raises(ValueError):
        tool["partition"](v, separate_location=True)


@compiler
def test_crossing_material_and_motion_preserves_fixed_field_additivity():
    tool = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-transition.py"))
    inputs = []
    for k in range(4):
        cfg = dict(
            width=1,
            length=1,
            profile="proximal",
            order=4,
            rule="gauss4",
            tip_depth=1,
            grade="bone",
            compression=2,
            distortion=0.25,
            matrix_depth=0.25 * (k & 1),
            fiber_depth=0.25 * (k >> 1),
        )
        model = api["Refined"](source(), **cfg)
        x = model.X @ np.array([[1.05 + 0.01 * k, 0, 0], [0.05, 1, 0], [0.08, 0.03, 0.84 + 0.025 * k]])
        g = model.blocks[1]
        _, _, shear, energy, _ = g.field(x, 6.0, 0.0, model.factors[1])
        data = {
            "support_mean_shear_MPa": np.average(shear, weights=g.volume),
            "support_energy_N_mm": np.sum(energy * g.volume),
        }
        inputs.append(((model, x, shear.max()), cfg, str(k), data))
    ordered, d = tool["organize"](reversed(inputs))
    assert d == 0.25
    rows, summary, info = tool["compare"](ordered)
    assert len(rows) == 16 and len(summary) == 4
    assert info["axial_error_MPa"] < 1e-10 and info["energy_error_MPa"] < 1e-10
    assert summary[0]["change"] == pytest.approx(inputs[3][0][2] - inputs[0][0][2])
    for v in summary:
        assert v["matrix"] + v["fiber"] + v["deformation"] + v.get("station", 0.0) == pytest.approx(v["change"])
    with pytest.raises(ValueError):
        tool["organize"](inputs[:3])
    with pytest.raises(ValueError):
        tool["organize"](inputs + [inputs[0]])
    inputs[0][1]["tip"] = 1
    with pytest.raises(ValueError):
        tool["organize"](inputs)
    del inputs[0][1]["tip"]
    inputs[1][0][0].X.flat[1] += 1e-10
    with pytest.raises(ValueError):
        tool["organize"](inputs)


@compiler
def test_only_tendon_surface_refinement_preserves_interface_and_support():
    src = source()
    cfg = dict(
        p2_order=4,
        grade="bone",
        rule="gauss4",
        recess=0.25,
        tip=2,
        tip_depth=3,
        wall_depth=2,
        resample_wall=4,
        compression=2,
        distortion=0.25,
    )
    coarse, fine = (api["Refined"](src, 1, 1, "proximal", 4, tendon_depth=k, **cfg) for k in (1, 0))
    assert fine.tendon_depth == 3 and coarse.tendon_depth == 1
    assert len(fine.grid) == len(coarse.grid) + 4
    np.testing.assert_array_equal(fine.X[fine.mount], coarse.X[coarse.mount])
    np.testing.assert_array_equal(fine.blocks[1].volume, coarse.blocks[1].volume)
    np.testing.assert_array_equal(fine.factors[1], coarse.factors[1])
    np.testing.assert_array_equal(fine.stiffness, coarse.stiffness)
    common = np.searchsorted(fine.z_tendon, coarse.z_tendon)
    np.testing.assert_array_equal(fine.X[fine.grid[common]], coarse.X[coarse.grid])
    # 一様なアフィン変形では中央索の体積、全ひずみエネルギーと端面運動が等しい。
    energy = []
    F = np.array([[1.03, 0.02, 0.01], [0.01, 0.99, 0.02], [0.05, 0.01, 0.95]])
    for m in (coarse, fine):
        assert np.array_equal(m.mount[-1], m.grid[0, :, m.rim :])
        x = m.X @ F.T
        g = m.blocks[0]
        W = g.field(x, 6.0, 144.0, m.factors[0])[3]
        energy.append((W * g.volume).sum())
        np.testing.assert_allclose(m.interpolate(src[4] @ F.T)[m.cut], x[m.cut], atol=1e-13)
    assert energy[1] == pytest.approx(energy[0], abs=1e-10)
    for k in (-1, True, 11):
        with pytest.raises(ValueError):
            api["Refined"](src, 1, 1, "proximal", 4, tendon_depth=k, **cfg)


@compiler
@pytest.mark.parametrize("kind", [3, 4])
def test_splitting_the_wall_can_change_only_the_added_reference_nodes(kind):
    from fingersim.fem.pip import rim_depth, rim_envelope

    aux = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-contour.py"))
    src = source()
    cfg = dict(
        tip=2,
        tip_depth=2,
        wall_depth=1,
        recess=0.25,
        rule="gauss4",
        grade="bone",
        resample_wall=kind,
        matrix_depth=0.25,
        fiber_depth=0.25,
    )

    def make(**options):
        return api["Refined"](src, 1, 2, "proximal", 4, **cfg, **options)

    base = make(shape_depth=2)
    j = int(np.where(base.z_mount == 1.5)[0][0])
    old = make(shape_depth=2, support_split=(j, 2))
    new = make(shape_depth=0, support_split=(j, 2))
    change = aux["same_grid"](base, old, new)
    assert change["maximum_mm"] > 1.0e-5
    assert change["nodes"] > 0
    np.testing.assert_allclose(rim_depth.prolong(base, old, base.X), old.X, atol=1.0e-14)
    y = [v.X.copy() for v in (old, new)]
    for field, m in zip(y, [old, new], strict=True):
        field[m.mount[j], 0] += 0.0001
    points = []
    for n, (m, x) in enumerate(zip((old, new), y, strict=True)):
        height = m.X[m.mount[-1], 2] - m.X[m.mount[0], 2]
        e = np.ravel_multi_index((j + n, 0, 0), m.blocks[1].shape)
        points.append(rim_envelope.witness(m.blocks[1], x, 6, m.profile, height, int(e), np.array([0.0, 0.5, 0.5])))
    rows, effects = aux["crossover"]((old, new), y, points)
    assert len(rows) == 8
    assert sum(effects[k + "_MPa"] for k in ("reference", "current", "position")) == pytest.approx(
        points[1]["shear_MPa"] - points[0]["shear_MPa"], abs=1.0e-9
    )
    with pytest.raises(ValueError):
        aux["same_grid"](base, old, old)
    with pytest.raises(ValueError):
        make(shape_depth=1, support_split=(j, 2))
    new.X[new.grid[-1, 0, 0], 0] += 0.001
    with pytest.raises(ValueError):
        aux["same_grid"](base, old, new)


@compiler
def test_attached_column_guard_and_support_quadrature():
    from fingersim.fem.pip import rim_depth, rim_subcells

    src = source()
    cfg = dict(
        tip=2,
        tip_depth=2,
        wall_depth=1,
        recess=0.25,
        rule="gauss4",
        grade="bone",
        resample_wall=4,
        matrix_depth=0.25,
        fiber_depth=0.25,
        shape_depth=2,
    )

    def make(n):
        return api["Refined"](src, 1, 2, "proximal", 4, **cfg, bond_split=n)

    a, b, c = map(make, (1, 2, 4))
    x = a.X + np.random.default_rng(63).normal(0.0, 1.0e-6, a.X.shape)
    y = c.lift_bond(a, x)
    np.testing.assert_array_equal(a.columns[: a.rim + 1], c.columns[: c.rim + 1])
    np.testing.assert_array_equal(a.columns[a.rim + 1 :], c.columns[c.rim + 4 :])
    np.testing.assert_allclose(y, c.lift_bond(b, b.lift_bond(a, x)), atol=1.0e-14)
    np.testing.assert_array_equal(x[a.grid], y[c.grid[:, :, np.searchsorted(c.columns, a.columns)]])
    fine = rim_subcells.partition(c.blocks[1], y, 0.4)
    coarse, permutation = rim_depth.coarsen(a, c, fine, longitudinal=True)
    assert max(rim_depth.audit(a, c, coarse, fine, permutation, x, y).values()) < 1.0e-9
    with pytest.raises(ValueError):
        rim_depth.coarsen(a, c, fine)
    with pytest.raises(ValueError):
        b.lift_bond(c, y)
    with pytest.raises(ValueError):
        api["rim_columns"](2, 0, bond_split=2)
    for n in (0, 1.5, 3, True):
        with pytest.raises(ValueError):
            api["rim_columns"](2, 3, bond_split=n)
