"""共有辺での片側条件。幾何、合力と仕事、相補性、射影の二階微分を独立に検査する。"""

from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip import fold
from fingersim.fem.pip.constitutive import CORNERS

eye = pytest.importorskip("scipy.sparse").eye


def grid_pair():
    # x が長手、y が幅、z が厚さ。近位下面と支持層の壁は辺だけを共有する。
    k, j, i = np.mgrid[:2, :3, :4]
    X = np.stack((i - 2, j, k), -1).astype(float)
    X[:, :, 1, 2] += 0.09 * j[:, :, 1]
    grid = np.arange(k.size).reshape(k.shape)
    mount = X[0, :, :2].copy()
    mount[:, :, 0] = [[0, 1]] * 3
    mount[:, :, 2] = -0.25
    bottom = len(grid.ravel()) + np.arange(6).reshape(3, 2)
    wall = np.stack((bottom, grid[0, :, -2:]))
    return np.vstack((X.reshape(-1, 3), mount.reshape(-1, 3))), grid, wall


def test_inverse_trilinear_point_is_strictly_internal():
    rng = np.random.default_rng(27)
    cell = CORNERS * 0.5 + rng.uniform(-0.07, 0.07, (8, 3))
    for natural in rng.uniform(-0.999, 0.999, (20, 3)):
        p = (1 + natural * CORNERS).prod(1) @ cell / 8
        q, e = fold.inverse(cell, p)
        np.testing.assert_allclose(q, natural, atol=1e-12)
        assert e < 1e-13
    assert fold.inverse(cell, cell[1]) is None
    assert fold.inverse(cell, cell[1] * 2) is None
    pytest.importorskip("igl")
    X, g, m = grid_pair()
    assert fold.witnesses(X[m], X[g])[1:] == (0, [])
    X[m[0, -1, 0]] = [-0.2, 1.88, 0.2]
    d, n, proof = fold.witnesses(X[m], X[g])
    assert d < -0.08 and n > 0 and len(proof) > 0
    assert proof[0].column == 1 and proof[0].error_mm < 1e-13


def contact(X, g, m, kind, density=1):
    if kind in ("ends", "envelope"):
        return fold.Hinge(X, g, m, mode=kind)
    if kind == "limit":
        return fold.RimLimit(X, g, m, density=density)
    if kind == "edges":
        return fold.RimEdges(X, g, m, density=density)
    return fold.Wall(X, g, m, mode=kind, density=density)


@pytest.mark.parametrize("kind", ["ends", "envelope", "wall", "fan", "both", "limit", "edges"])
def test_edge_force_tangent_rigid_invariance_and_reciprocity(kind):
    X, g, m = grid_pair()
    f = contact(X, g, m, kind, density=2)
    x = X.copy()
    x[m[0, 1, 0]] = [-0.52, 0.72, -0.13]
    rng = np.random.default_rng(136)
    a = rng.normal(size=x.shape)
    mask = f.eligible(x) & (f.coords[:, 1] == 0)
    assert mask.any()
    mu = np.where(mask, rng.random(len(mask)), 0)
    yt, ys = f.resultants(x, mu)
    np.testing.assert_allclose((yt + ys).sum(0), 0, atol=1e-12)
    np.testing.assert_allclose(np.cross(x, yt + ys).sum(0), 0, atol=1e-12)
    e = 2e-7
    d = (f.gaps(x + e * a) - f.gaps(x - e * a)) / (2 * e)
    assert np.sum((yt + ys) * a) == pytest.approx(-mu @ d, abs=3e-8)
    dt = (f.gradients(x + e * a) - f.gradients(x - e * a)) / (2 * e)
    for j in np.flatnonzero(mask):
        H = f.hessian(x, j)
        np.testing.assert_allclose(H, H.T, atol=2e-12)
        np.testing.assert_allclose(H @ a[f.ids[j]].ravel(), dt[j].ravel(), rtol=1e-7, atol=1e-8)
    Q = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    y = x @ Q + [4, 0, -2]
    np.testing.assert_allclose(f.gaps(y)[mask], f.gaps(x)[mask], atol=1e-12, rtol=0)
    a, b = f.resultants(y, mu)
    np.testing.assert_allclose(a, yt @ Q, atol=1e-12)
    np.testing.assert_allclose(b, ys @ Q, atol=1e-12)


@pytest.mark.parametrize("kind", ["ends", "envelope", "wall", "fan", "both", "limit", "edges"])
@pytest.mark.parametrize("free_z", [-0.04, 0.03])
def test_one_node_releases_or_reacts_without_tangential_spring(kind, free_z):
    X, g, m = grid_pair()
    X[g[:, :, 1], 2] = X[g[:, :, 2], 2]
    f = contact(X, g, m, kind)
    node = m[0, 1, 0]
    free = np.array([node])
    driving = X.copy()
    driving[node] = [-0.35, 0.73, free_z]

    def evaluate(x, *, tangent=True):
        return SimpleNamespace(
            x=x, free=free, residual=3 * (x[node] - driving[node]), tangent=3 * eye(3) if tangent else None
        )

    model = SimpleNamespace(movable=free, nested=False, evaluate=evaluate)
    s, mu, log = fold.solve(model, f, driving)
    force = -f.resultants(s.x, mu)[1][node]
    np.testing.assert_allclose(s.x[node], [-0.35, 0.73, min(0, free_z)], atol=1e-10)
    np.testing.assert_allclose(force, [0, 0, -3 * max(0, free_z)], atol=1e-10)
    assert mu.min() >= 0 and bool(log) == (free_z > 0)
    assert max(fold.errors(s, f, mu)) < 1e-10


def test_shared_edge_normalized_derivative_is_the_limit_of_contact_virtual_work():
    X, g, m = grid_pair()
    x = X.copy()
    x[m[0, :, 0], 0] = -0.47
    x[m[0, :, 0], 2] = [-0.031, -0.1, -0.02]
    f = fold.RimLimit(X, g, m, density=8)
    a, e, _ = f.vectors(x)
    for facet in (-2, -3):
        k = np.flatnonzero((f.coords[:, 4] == facet) & (f.coords[:, 3] == 0.375))[0]
        near = k - f.start
        # r=0 の正射影の微分に、投影座標の微分は寄与しない。
        u = 1e-6
        w = fold.Wall(X, g, m, mode="both", density=8)
        j = np.flatnonzero((w.coords[:, 4] == (-1 if facet == -2 else 3)) & (w.coords[:, 3] == 0.375))[0]
        s = w.coords[j, 3]
        w.point_weights[j] = [(1 - u) * (1 - s), u * (1 - s), u * s, (1 - u) * s]
        assert w.eligible(x)[j]
        ratio = np.linalg.norm(np.cross(a[near], e[near])) / f.area[near]
        assert w.gaps(x)[j] / u * ratio == pytest.approx(f.gaps(x)[k], abs=2e-7)
        forces = np.zeros(len(f.ids))
        forces[k] = 2.5
        yt, ys = f.resultants(x, forces)
        for body in (yt, ys):
            np.testing.assert_allclose(body.sum(0), 0.0, atol=1e-14)
        M = fold.rim_moments(f, x, m, forces)
        assert abs(M[0]) > 0.4
        assert M[0] == pytest.approx(-np.cross(x, ys).sum(0)[1])


def test_near_corner_reaction_depends_on_the_arm_while_torque_does_not():
    X, g, m = grid_pair()
    X[g[:, :, 1], 2] = 0
    y = X.copy()
    y[m[0, :, 0], 0] = -0.5
    y[m[0, :, 0], 2] = 0
    for n in (1, 2, 4, 8):
        tool = fold.Wall(X, g, m, mode="wall", density=n)
        mu = np.zeros(len(tool.ids))
        mu[0] = 2 * n
        assert tool.eligible(y)[0]
        assert fold.rim_moments(tool, y, m, mu)[0] == pytest.approx(-1)
        assert np.linalg.norm(tool.resultants(y, mu)[1].sum(0)) == pytest.approx(2 * n)


def test_edge_pair_nearest_point_moves_with_both_segments():
    X, g, m = grid_pair()
    X[g[:, :, 1], 2] = 0.0
    # 腱下面の列間の辺は X=-1、Y=0..1。壁の2層目の辺は X=-0.6..-1.4。
    mid = np.arange(len(X), len(X) + 6).reshape(3, 2)
    X = np.vstack((X, (X[m[0]] + X[m[1]]).reshape(-1, 3) / 2))
    m = np.stack((m[0], mid, m[1]))
    x = X.copy()
    x[m[1, 1, 0]] = [-0.6, 0.9, 0.014]
    x[m[0, 1, 0]] = [-1.4, 0.8, 0.014]
    f = fold.EdgePairs(fold.Wall(X, g, m, layers=2, mode="both"))
    j = np.flatnonzero((f.coords == [1, 0, 0, 1, -4]).all(1))[0]
    assert f.eligible(x)[j]
    np.testing.assert_allclose(f.uv[j], [0.85, 0.5], atol=1e-14)
    assert f.gaps(x)[j] == pytest.approx(-0.014)
    assert f.projection(x, j) == pytest.approx((1.0, 0.85))
    rng = np.random.default_rng(976)
    v = rng.normal(size=x.shape)
    h = 1.0e-7
    df = (f.gaps(x + h * v)[j] - f.gaps(x - h * v)[j]) / (2 * h)
    dd = (f.gradients(x + h * v)[j] - f.gradients(x - h * v)[j]) / (2 * h)
    assert df == pytest.approx(np.sum(f.gradients(x)[j] * v[f.ids[j]]), abs=1e-8)
    K = f.hessian(x, j)
    np.testing.assert_allclose(K, K.T, atol=1e-14)
    np.testing.assert_allclose(K @ v[f.ids[j]].ravel(), dd.ravel(), atol=1e-8)
    # 同じ最近線分の裏側。向かい合わない法線には接触力を与えない。
    backside = x.copy()
    backside[m[:2, 0, 0], 1] = 1.25
    assert f.gaps(backside)[j] == pytest.approx(-0.014)
    assert not f.eligible(backside)[j]
    x[m[0, 1, 0], 0] = -0.9
    assert not f.eligible(x)[j]


def test_lip_force_and_moment_balance_two_independent_paths(monkeypatch):
    import runpy
    from pathlib import Path

    api = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-fold.py"))
    Contact = api["Contact"]
    probe = Contact.__new__(Contact)
    probe.origin = np.array([-0.2, 1.7, 4.9])
    points = np.array([[0.1, 0.2, 0.3], [0.5, 0.1, 0.4], [0.6, 0.2, 0.9]])
    side = np.array([[0.076, 0.003, -0.002], [0.0, 0.02, 0.005], [0.0, 0.0, 0.0]])
    tendon = np.array([[0.5, 0, -0.02], [0.0, 0.08, 0.0], [0.015, 0.0, 0.0]])
    reference = {}
    # 壁を外部として見たとき、支持層に加わる外力は R_bone - R_site - Q_wall。
    for prefix, v in (("site", tendon), ("bone", tendon + side)):
        for k, u in enumerate("xyz"):
            reference[prefix + "_force_" + u + "_N"] = v[:, k].sum()
            reference[prefix + "_moment_" + u + "_N_mm"] = np.cross(points - probe.origin, v)[:, k].sum()
    monkeypatch.setattr(Contact.__bases__[0], "measure", lambda self, state, i: (reference.copy(), {}))
    state = SimpleNamespace(x=points, wall=side)
    r, _ = probe.measure(state, 0)
    assert r["junction_force_error_N"] < 1e-14 and r["junction_moment_error_N_mm"] < 1e-14
    assert r["wall_force_x_N"] == pytest.approx(-0.076)
    state.wall = -side
    r, _ = probe.measure(state, 0)
    assert r["junction_force_error_N"] > 0.1 and r["junction_moment_error_N_mm"] > 0.1


def test_density_detects_inner_wall_overlap_without_cancelling_with_open_area():
    import runpy
    from pathlib import Path

    api = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-fold.py"))
    X, g, m = grid_pair()
    X[g[:, :, 1], 2] = X[g[:, :, 2], 2]
    y = X.copy()
    y[m[0, :, 0], 0] = -0.6
    y[m[0, 1, 0], 2] = 0.07
    f = fold.Wall(X, g, m, mode="both", density=4)
    d = api["resolution_check"](f, y)
    for key in ("bilinear", "fan"):
        assert d[key + "_exceeded"] > 1
        assert d[key + "_overlap_mm"] == pytest.approx(0.07)
        assert d[key + "_row"] == 1
    y[m[0, 1, 0], 2] = -0.07
    d = api["resolution_check"](f, y)
    assert d["bilinear_exceeded"] == d["fan_exceeded"] == 0


def test_same_state_reactions_and_mapping_are_checked_on_full_candidates():
    import runpy
    from pathlib import Path

    api = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-fold-reactions.py"))
    X, g, m = grid_pair()
    X[g[:, :, 1], 2] = 0
    x = X.copy()
    x[m[0, :, 0], 0] = -0.5
    x[m[0, :, 0], 2] = 0
    a = fold.RimEdges(X, g, m, density=1)
    b = fold.RimEdges(X, g, m, density=4)
    u = np.zeros(len(a.ids))
    # 距離が線形に深さに比例する平面。深さ1の力と深さ1/4の4倍の力は
    # 節点の運動に対して同じ仕事をする。
    u[0] = 0.001
    v = api["map_loads"](a, b, u)
    w = np.zeros_like(v)
    w[0] = 0.004
    free = np.arange(len(X))
    F, G = b.resultants(x, v)
    state = SimpleNamespace(x=x, free=free, residual=-(F + G).ravel())
    report = api["compare"](state, b, m, v, w)
    assert report["force_delta_N"] == pytest.approx(0.003)
    assert report["rim_moment_delta_N_mm"] < 1e-15 and report["combined_nodal_delta_N"] < 1e-15
    with pytest.raises(ValueError):
        api["map_loads"](b, a, w)
    with pytest.raises(ValueError):
        api["compare"](state, b, m, v, w * 2)
    with pytest.raises(ValueError):
        api["compare"](state, b, m, -v, w)


def test_fold_display_keeps_geometry_at_sub_nanometre_scale():
    import base64
    import gzip
    import runpy
    from pathlib import Path

    api = runpy.run_path(str(Path(__file__).parents[1] / "tools/render-pip-fold.py"))
    X, g, m = grid_pair()
    rng = np.random.default_rng(21)
    x = X[None] + rng.uniform(-0.00015, 0.00015, (7, len(X), 3))
    y = x + rng.uniform(-0.000002, 0.000002, x.shape)
    obj = api["sections"](g, m, x, y, n=1)
    ids = np.r_[g[:, :, 1:4].ravel(), m.ravel()]

    def unpack(k):
        return (
            np.frombuffer(gzip.decompress(base64.b64decode(obj[k])), dtype="<i4").reshape(len(x), -1, 3) * obj["tick"]
        )

    assert np.max(abs(unpack("before") - x[:, ids])) <= 0.5e-7
    assert np.max(abs(unpack("before") + unpack("change") - y[:, ids])) <= 1e-7
    with pytest.raises(ValueError):
        api["sections"](g, m, x, y, n=2)
    with pytest.raises(ValueError):
        api["pack"](x + 1200, 1e-7)


def test_contact_switch_must_recover_residual_without_resetting_iteration_budget(monkeypatch):
    # old が開離する途中、相補残差は一旦増える。最後に減らない経路は不採用。
    x = np.zeros((1, 3))
    move = np.array([[1.0, 0, 0]])
    model = SimpleNamespace(movable=np.array([0]), evaluate=lambda y: float(y[0, 0]), nested=False)
    monkeypatch.setattr(fold, "errors", lambda state, h, mu: (0.2, abs(3.0 - state)))
    monkeypatch.setattr(fold, "linear_step", lambda state, h, mu, nested, track_active: (move, mu + 1))
    mu = np.array([0.5])
    for budget in (0, 1, 2):
        with pytest.raises(RuntimeError, match="切り替え"):
            fold._switch(model, None, x, move, mu, 1.0, budget)
    y, updated, log = fold._switch(model, None, x, move, mu, 1.0, 3)
    assert y[0, 0] == 3.0 and x[0, 0] == 0
    assert updated[0] == 2.5 and mu[0] == 0.5
    assert log == [(0.2, 2.0, 1.0), (0.2, 1.0, 1.0)]
    with pytest.raises(RuntimeError, match="切り替え"):
        fold._switch(model, None, x, move, mu, 0.2, 32)


def test_exposed_edges_refined_without_losing_contact_candidates():
    X, g, m = grid_pair()
    a = fold.RimEdges(X, g, m, density=2)
    b = fold.RimEdges(X, g, m, density=2, edge_density=16)

    def raw(f):
        return {tuple(q) for q in f.coords}

    extra = raw(b) - raw(a)
    assert not raw(a) - raw(b)
    assert len(extra) == len(b.ids) - len(a.ids) == 14 * 5 * 2 * 2
    assert all((q[1] + q[3]) in (0, 2) and q[0] % 0.5 for q in extra)
    assert np.array_equal(a.edges.ids, b.edges.ids)
    assert np.array_equal(a.limit.L, b.limit.L)
    w = b.limit.wall
    assert np.min(w.gaps(X)[w.eligible(X)]) > 0
    # 追加した点の接触力と仮想仕事は同じ形状関数で元の節点へ戻る。
    i = next(i for i, q in enumerate(w.coords) if tuple(q) in extra and q[4] == -1)
    rng = np.random.default_rng(47)
    x = X + rng.normal(0, 0.01, X.shape)
    v = rng.normal(size=X.shape) * 0.025
    d = 1e-5
    H = w.hessian(x, i)
    expected = (w.gradients(x + d * v)[i] - w.gradients(x - d * v)[i]) / (2 * d)
    np.testing.assert_allclose(H @ v[w.ids[i]].ravel(), expected.ravel(), atol=3e-10)
    for j in (-1, True, 1, 2, 3, 513):
        with pytest.raises(ValueError):
            fold.RimEdges(X, g, m, density=2, edge_density=j)


def test_shared_rim_edge_intercepts_a_remote_wall_edge_between_samples():
    X, grid, wall = grid_pair()
    bottom = wall[0].copy()
    wall = np.concatenate([(len(X) + np.arange(6).reshape(1, 3, 2)), wall])
    X = np.vstack((X, (X[bottom] + [0, 0, -0.25]).reshape(-1, 3)))
    old = fold.RimEdges(X, grid, wall, layers=2, density=2)
    full = fold.RimEdges(X, grid, wall, layers=2, density=2, shared_edge=True)
    extra = full.coords[:, 4] == -9
    assert extra.sum() == 4 and len(full.ids) == len(old.ids) + 4
    np.testing.assert_array_equal(full.coords[~extra], old.coords)
    assert np.all(full.coords[extra, 0] == 1) and np.all(full.coords[extra, 2] == 0)
    # P-Q は幅方向、非隣接の壁の辺は長手方向。共通垂線は内部にある。
    x = X.copy()
    x[wall[:2, :, 0], 0] = np.array([-0.13, 0.13])[:, None]
    x[wall[:2, :, 0], 1] += 0.5
    x[wall[:2, :, 0], 2] = 0.02
    i = np.flatnonzero(extra)[0]
    assert full.eligible(x)[i]
    assert full.gaps(x)[i] == pytest.approx(-0.02)
    assert full.projection(x, i) == pytest.approx((0.0, 0.5))
    assert full.edges.uv[i - full.start, 1] == pytest.approx(0.5)
    loads = np.zeros(len(full.ids))
    loads[i] = 1.0
    tendon, support = full.resultants(x, loads)
    np.testing.assert_allclose(tendon.sum(0) + support.sum(0), 0, atol=1e-15)
    np.testing.assert_allclose(np.cross(x, tendon + support).sum(0), 0, atol=1e-15)
    v = np.random.default_rng(47).normal(size=x.shape) * 0.03
    h = 1e-5
    diff = (full.gradients(x + h * v)[i] - full.gradients(x - h * v)[i]) / (2 * h)
    np.testing.assert_allclose(full.hessian(x, i) @ v[full.ids[i]].ravel(), diff.ravel(), atol=2e-10)
    x[wall[:2, :, 0], 2] = -0.02
    assert full.gaps(x)[i] == pytest.approx(0.02)
    with pytest.raises(ValueError):
        fold.RimEdges(X, grid, wall, layers=2, shared_edge=1)


def test_refining_width_exposes_interior_fold_and_retains_prior_constraints():
    X, g, m = grid_pair()
    small = fold.RimEdges(X, g, m, density=4, edge_density=8)
    large = fold.RimEdges(X, g, m, density=4, edge_density=8, width_density=8)
    old = {tuple(r) for r in small.coords}
    new = {tuple(r) for r in large.coords}
    assert old < new
    assert len(new - old) == len(large.ids) - len(small.ids) == 2 * 4 * (2 * 4 * 5 + 2)
    assert np.array_equal(small.edges.ids, large.edges.ids)
    trial = X.copy()
    # 付着辺に沿って三重積が 0.01 (s-1/8)^2 - 0.00001 になる面。
    u = 0.1 * (np.arange(3) - 0.125)
    trial[g[0, :, 1], 2] = u
    trial[m[0, :, 0], 0] = -1 - u
    trial[m[0, :, 0], 2] = u + 0.00001
    for pro, closed in ((small, False), (large, True)):
        w = pro.limit
        mask = (w.coords[:, 4] == -2) & (w.coords[:, 1] == 0)
        s = w.coords[mask, 3]
        val = w.gaps(trial)[mask]
        area = w.area[mask[w.start :]]
        np.testing.assert_allclose(val * area, 0.01 * (s - 0.125) ** 2 - 0.00001, atol=1e-15)
        assert (val.min() < 0) == closed
    # 移動した幅の材料点に作用する 1 N の反力と仕事を独立に照合。
    face = large.limit.wall
    i = next(i for i, v in enumerate(face.coords) if tuple(v) in new - old and v[4] == -1 and v[3] == 0.125)
    rng = np.random.default_rng(184)
    y = X + rng.normal(0, 0.01, X.shape)
    vec = rng.normal(0, 0.025, X.shape)
    nodes = face.ids[i]
    f = face.gradients(y)[i]
    np.testing.assert_allclose(f.sum(0), 0, atol=1e-14)
    np.testing.assert_allclose(np.cross(y[nodes], f).sum(0), 0, atol=1e-14)
    d = 1e-5
    assert np.sum(f * vec[nodes]) == pytest.approx(
        (face.gaps(y + d * vec)[i] - face.gaps(y - d * vec)[i]) / (2 * d), abs=1e-10
    )
    for n in (-1, True, 2, 4, 5, 512):
        with pytest.raises(ValueError):
            fold.RimEdges(X, g, m, density=4, width_density=n)


def test_side_edge_has_moving_closest_point_with_correct_hessian_and_reactions():
    X, g, m = grid_pair()
    a = fold.RimEdges(X, g, m, density=2)
    b = fold.RimEdges(X, g, m, density=2, side_edges=True)
    e = b.edges
    assert len(b.ids) - len(a.ids) == 4
    np.testing.assert_array_equal(a.edges.ids, e.ids[~e.across])
    i = int(np.flatnonzero((e.coords[:, 4] == -10) & (e.coords[:, 2] == 0))[0])
    y = X.copy()
    y[m[0, :2, 0]] = [[-0.25, -0.3, -0.01], [-0.25, 0.7, -0.01]]
    assert e.eligible(y)[i]
    np.testing.assert_allclose(e.uv[i], [0.25, 0.3], rtol=0, atol=1e-14)
    assert e.projection(y, i) == pytest.approx((0.25, 0.0))
    assert e.gaps(y)[i] == pytest.approx(0.01)
    f = e.gradients(y)[i]
    v = e.ids[i]
    np.testing.assert_allclose(f[4:, 2], [0, -0.7, -0.3, 0], atol=1e-14)
    np.testing.assert_allclose(f.sum(0), 0, atol=1e-14)
    np.testing.assert_allclose(np.cross(y[v], f).sum(0), 0, atol=1e-14)
    h = e.hessian(y, i)
    rng = np.random.default_rng(51)
    w = rng.normal(0, 0.05, y.shape)
    delta = 1e-5
    fp, fm = (e.gradients(y + s * delta * w)[i] for s in [1, -1])
    np.testing.assert_allclose(h @ w[v].ravel(), (fp - fm).ravel() / (2 * delta), rtol=0, atol=2e-10)
    t = y.copy()
    t[m[0, :2, 0], 2] += 0.02
    assert e.eligible(t)[i] and e.gaps(t)[i] == pytest.approx(-0.01)
    t[m[0, :2, 0], 1] += 1.0
    assert not e.eligible(t)[i]
    with pytest.raises(ValueError):
        fold.RimEdges(X, g, m, side_edges=1)


def test_fan_ridge_at_an_interior_width_transfers_force_work_and_torque():
    X, g, m = grid_pair()
    original = fold.RimEdges(X, g, m, density=2, side_edges=True)
    both = fold.RimEdges(X, g, m, density=2, side_edges=True, fan_ridges=True)
    e = both.edges
    assert e.ridges.sum() == 4 * 20 - 4
    np.testing.assert_array_equal(e.ids[~e.ridges], original.edges.ids)
    np.testing.assert_array_equal(e.coords[~e.ridges], original.edges.coords)
    y = X.copy()
    y[g[0, :, 1], 2] = 0
    y[m[0, :2, 0]] = [[-0.25, -0.1, -0.01], [-0.25, 0.9, -0.01]]
    i = int(np.flatnonzero((e.coords[:, 4] == -16) & (e.coords[:, 1] == 0) & (e.coords[:, 2] == 0))[0])
    # 共通垂線の足が稜上でも、隣の面へ移るとさらに近づくので対象外。
    assert e.gaps(y)[i] == pytest.approx(0.01)
    assert not e.eligible(y)[i]
    y[m[0, :2, 0], 2] = 0.01
    assert e.eligible(y)[i]
    assert e.gaps(y)[i] == pytest.approx(-0.01)
    np.testing.assert_allclose(e.uv[i], [0.5, 0.35], atol=1e-14)
    np.testing.assert_allclose(e.coeff[i], [-0.625, -0.125, -0.125, -0.125, 0, 0.65, 0.35, 0], atol=1e-14)
    assert e.projection(y, i) == pytest.approx((0.25, 0.25))
    # 稜の共通垂線が移動するときの一次・二次微分、同じ点の純粋な反力対。
    rng = np.random.default_rng(204)
    y += rng.normal(0, 0.003, y.shape)
    w = rng.normal(0, 0.021, y.shape)
    force = e.gradients(y)[i]
    ids = e.ids[i]
    np.testing.assert_allclose(force.sum(0), 0, atol=1e-14)
    np.testing.assert_allclose(np.cross(y[ids], force).sum(0), 0, atol=1e-14)
    h = e.hessian(y, i)
    d = 1e-5
    fp, fm = (e.gradients(y + s * d * w)[i] for s in (1, -1))
    np.testing.assert_allclose(h @ w[ids].ravel(), (fp - fm).ravel() / (2 * d), atol=1e-10, rtol=0)
    assert np.sum(force * w[ids]) == pytest.approx((e.gaps(y + d * w)[i] - e.gaps(y - d * w)[i]) / (2 * d), abs=1e-10)
    with pytest.raises(ValueError):
        fold.RimEdges(X, g, m, fan_ridges=1)


@pytest.mark.parametrize("gap", [-1.0e-3, 0.0, 1.0e-3])
def test_transverse_has_a_moving_internal_extremum(gap):
    X, g, m = grid_pair()
    hinge = fold.RimEdges(X, g, m, transverse=True)
    y = X.copy()
    # S=(-u,v,.09uv)。線分 u=.15+.4t, v=t で符号付き量が .036(t-.5)^2 + gap。
    y[m[0, 0, 0]] = [-0.15, 0.0, -0.009 - gap]
    y[m[0, 1, 0]] = [-0.55, 1.0, 0.0405 - gap]
    k = hinge.cross_start
    assert hinge.eligible(y)[k]
    assert hinge.gaps(y)[k] == pytest.approx(gap, abs=2e-16)
    assert hinge.across.t[0] == pytest.approx(0.5)
    assert hinge.projection(y, k) == pytest.approx((0.35, 0.5))
    grad = hinge.gradients(y)[k]
    ids = hinge.ids[k]
    np.testing.assert_allclose(grad.sum(0), 0, atol=1e-14)
    np.testing.assert_allclose(np.cross(y[ids], grad).sum(0), 0, atol=1e-14)
    if gap == 0:
        np.testing.assert_allclose(grad[4:].sum(0), [-0.09 * 0.5, 0.09 * 0.35, -1.0], atol=1e-14)
    H = hinge.hessian(y, k)
    np.testing.assert_allclose(H, H.T, atol=1e-13)
    rng = np.random.default_rng(99)
    for _ in range(3):
        a = 0.01 * rng.normal(size=y.shape)
        eps = 3.0e-6
        p, q = y + eps * a, y - eps * a
        fp, fm = hinge.gradients(p)[k], hinge.gradients(q)[k]
        np.testing.assert_allclose(H @ a[ids].ravel(), (fp - fm).ravel() / (2 * eps), atol=2e-9, rtol=2e-8)
        assert (grad * a[ids]).sum() == pytest.approx((hinge.gaps(p)[k] - hinge.gaps(q)[k]) / (2 * eps), abs=2e-10)
    y[g[0, 1, 1], 2] = 0
    assert not hinge.eligible(y)[k]
    assert np.isfinite(hinge.gradients(y)).all()
    with pytest.raises(ValueError):
        fold.RimEdges(X, g, m, transverse=1)


def test_continuous_rim_finds_a_closing_interval_between_samples():
    X, g, m = grid_pair()
    h = fold.RimEdges(X, g, m, density=4, continuous_rim=True, transverse=True)
    y = X.copy()
    # 三重積は (s−0.4)^2−0.002。0.25間隔では全部が正。
    y[g[0, 1, 1], 2] = 1.0
    y[m[0, 0, 0]] = [-0.25, 0.0, -0.158]
    y[m[0, 1, 0]] = [-1.25, 1.0, 0.892]
    sampled = (h.coords[:, 4] == -2) & (h.coords[:, 1] == 0)
    assert np.all(h.gaps(y)[sampled] > 0)
    i = h.rim_start
    assert h.eligible(y)[i]
    assert h.gaps(y)[i] * h.station.area[0] == pytest.approx(-0.002)
    assert h.projection(y, i) == pytest.approx((0.0, 0.4))
    ids = h.ids[i]
    grad = h.gradients(y)[i]
    for part in (grad[:4], grad[4:]):
        np.testing.assert_allclose(part.sum(0), 0, atol=1e-14)
    np.testing.assert_allclose(np.cross(y[ids], grad).sum(0), 0, atol=2e-15)
    H = h.hessian(y, i)
    a = np.random.default_rng(5).normal(0, 0.03, size=y.shape)
    t = 5.0e-6
    plus, minus = y + t * a, y - t * a
    assert (h.gaps(plus)[i] - h.gaps(minus)[i]) / (2 * t) == pytest.approx((grad * a[ids]).sum(), abs=3e-10)
    der = (h.gradients(plus)[i] - h.gradients(minus)[i]) / (2 * t)
    np.testing.assert_allclose(H @ a[ids].ravel(), der.ravel(), atol=3.0e-10)
    # 凹のときは端点の値で十分。
    y[g[0, 1, 1], 2] = -0.1
    assert not h.eligible(y)[i]
    assert np.isfinite(h.gradients(y)).all()
    with pytest.raises(ValueError):
        fold.RimEdges(X, g, m, continuous_rim=1)


def test_opening_past_flat_does_not_activate_the_closing_angle():
    X, g, m = grid_pair()
    y = X.copy()
    y[g[0, :, 1], 2] = 0
    y[m[0, :, 0], 0] = 0.25
    y[m[0, :, 0], 2] = 0.004
    old = fold.RimEdges(X, g, m, density=4, continuous_rim=True)
    h = fold.RimEdges(X, g, m, density=4, continuous_rim=True, closing_only=True)
    angle = np.isin(h.coords[:, 4], [-2, -3])
    assert np.all(h.gaps(y)[angle] < 0) and old.eligible(y)[angle].all()
    assert not h.eligible(y)[angle].any()
    np.testing.assert_array_equal(h.eligible(y)[~angle], old.eligible(y)[~angle])
    y[m[0, :, 0], 0] = -0.25
    assert np.all(h.gaps(y)[angle] < 0) and h.eligible(y)[angle].all()
    # 移動と回転、辺方向のずれを除いて判定する。
    y[m[0, :, 0], 1] += 20
    R = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    assert h.eligible(y @ R + [1, -3, 2])[angle].all()
    with pytest.raises(ValueError):
        fold.RimEdges(X, g, m, closing_only=1)


def test_internal_extremum_past_flat_is_also_excluded():
    X, g, m = grid_pair()
    y = X.copy()
    y[g[0, 1, 1], 2] = 0.1
    # 同じ三重積の極小に対して、両接線が反対側を向く場合。
    y[m[0, 0, 0]] = [1, 0, -0.0158]
    y[m[0, 1, 0]] = [0, 1, -0.0042]
    h = fold.RimEdges(X, g, m, density=4, continuous_rim=True, closing_only=True)
    old = fold.RimEdges(X, g, m, density=4, continuous_rim=True)
    i = h.rim_start
    assert old.eligible(y)[i] and old.gaps(y)[i] < 0
    assert not h.eligible(y)[i]
    y[m[0, 0, 0]] = [-0.25, 0, -0.0158]
    y[m[0, 1, 0]] = [-1.25, 1, 0.0892]
    assert h.eligible(y)[i] and h.gaps(y)[i] < 0


@pytest.mark.parametrize("target", ["bilinear", "ridge"])
@pytest.mark.parametrize("kind", [0, 1, 2])
def test_tendon_width_edge_on_wall_interiors_reverses_node_order(target, kind):
    X, g, m = grid_pair()
    h = fold.RimEdges(X, g, m, tendon_edges=True, transverse=True, continuous_rim=True)
    o = h.tendon_edges
    # 壁側を基準面として、元と逆の向きに幅をたどる。自由縁は A-C。
    i = np.flatnonzero(
        (o.kind == kind) & (o.coords[:, 2] == 1) & ((np.arange(len(o.ids)) < o.start) == (target == "bilinear"))
    )[0]
    ids = o.ids[i]
    j = int(kind == 2)
    corners = np.array([g[0, j, 1], g[0, j, 0], g[0, j + 1, 0], g[0, j + 1, 1]])
    assert tuple(ids) == (
        *np.roll(corners, [0, 1, -1][kind]),
        m[1, j, 0],
        m[0, j, 0],
        m[0, j + 1, 0],
        m[1, j + 1, 0],
    )
    assert o.coords[i, 0] == 0
    y = X.copy()
    if target == "bilinear":
        y[ids[::-1]] = [
            [0, 0, 0],
            [-1, 0, 0],
            [-1, 1, 0.09],
            [0, 1, 0],
            [0, 0, 0],
            [-0.15, 0, -0.009],
            [-0.55, 1, 0.0405],
            [0, 1, 0],
        ]
        assert o.gaps(y)[i] == pytest.approx(0.0, abs=1e-13)
        assert o.wall_coordinates(y, i) == pytest.approx((0.35, 0.5))
        assert h.projection(y, h.tendon_start + i) == pytest.approx([(1.0, 0.5), (0.5, 0.0), (0.5, 1.0)][kind])
        y[ids[1:3], 2] += 0.001
        assert o.gaps(y)[i] < 0
    else:
        y[ids[::-1]] = [
            [0, 0, 0],
            [-1, 0, 0],
            [-1, 1, 0],
            [0, 1, 0],
            [0, 0, 0],
            [-0.25, -0.1, 0.01],
            [-0.25, 0.9, 0.01],
            [0, 1, 0],
        ]
        assert o.gaps(y)[i] == pytest.approx(-0.01)
        assert o.wall_coordinates(y, i) == pytest.approx((0.25, 0.75))
        assert h.projection(y, h.tendon_start + i) == pytest.approx([(1.0, 0.65), (0.65, 0.0), (0.35, 1.0)][kind])
    assert o.eligible(y)[i]
    grad = o.gradients(y)[i]
    np.testing.assert_allclose(grad.sum(0), 0, atol=1e-13)
    np.testing.assert_allclose(np.cross(y[ids], grad).sum(0), 0, atol=1e-13)
    np.testing.assert_allclose(grad[:4][[0, 3]], 0, atol=1e-13)
    H = h.hessian(y, h.tendon_start + i)
    np.testing.assert_allclose(H, H.T, atol=1.0e-12)
    direction = np.random.default_rng(3).normal(0, 0.03, y.shape)
    delta = 3.0e-6
    p, q = y + delta * direction, y - delta * direction
    assert np.sum(grad * direction[ids]) == pytest.approx((o.gaps(p)[i] - o.gaps(q)[i]) / (2 * delta), abs=1.0e-9)
    np.testing.assert_allclose(
        H @ direction[ids].ravel(),
        (o.gradients(p)[i] - o.gradients(q)[i]).ravel() / (2 * delta),
        atol=2.0e-8,
        rtol=1.0e-7,
    )
    with pytest.raises(ValueError):
        fold.RimEdges(X, g, m, tendon_edges=1)


def test_indefinite_contact_reuses_previous_reaction_without_changing_tangent():
    # 一つ目の候補を入れると乗数が負、外すと最も食い込む。
    from scipy.sparse import csr_matrix

    W = np.array([[-1, 1.5, 0], [1.5, 1, 0], [0, 0, 1.0]])
    h = SimpleNamespace(
        ids=np.zeros((2, 1), dtype=int),
        gradients=lambda x: np.eye(3)[:2, None, :],
        gaps=lambda x: np.array([-1.0, -0.9]),
        eligible=lambda x: np.ones(2, dtype=bool),
        hessian=lambda x, i: np.zeros((3, 3)),
    )
    state = SimpleNamespace(
        x=np.zeros((1, 3)), free=np.array([0]), residual=np.zeros(3), tangent=csr_matrix(np.linalg.inv(W))
    )
    with pytest.raises(RuntimeError, match="相補性"):
        fold.linear_step(state, h, np.zeros(2), nested=False)
    dx, mu = fold.linear_step(state, h, np.array([0.0, 0.5]), nested=False)
    np.testing.assert_allclose(mu, [0, 0.9], atol=1e-12)
    np.testing.assert_allclose(dx, [[1.35, 0.9, 0]], atol=1e-12)
    np.testing.assert_allclose(state.tangent @ dx.ravel(), [0, 0.9, 0], atol=1e-12)
    # 古い荷重が正でも、対象外の投影では初期値として採用しない。
    h.eligible = lambda x: np.array([True, False])
    with pytest.raises(RuntimeError, match="相補性"):
        fold.linear_step(state, h, np.array([0.0, 0.5]), nested=False)
    # 同じ格子で変形が開離に転じれば以前の乗数を引き継がない。
    h.gaps = lambda x: np.ones(2)
    dx, mu = fold.linear_step(state, h, np.array([0.5, 0.2]), nested=False)
    assert not dx.any() and not mu.any()


@pytest.mark.parametrize("continuum", [False, True])
def test_two_mobile_width_edges_restrict_both_normal_cones(continuum):
    X, g, m = grid_pair()
    bottom = np.arange(len(X), len(X) + 12).reshape(2, 3, 2)
    m = np.concatenate([bottom, m])
    z = np.tile(X[m[-2]], (2, 1, 1, 1))
    z[..., 2] -= np.array([0.5, 0.25])[:, None, None]
    X = np.vstack([X, z.reshape(-1, 3)])
    choices = dict(
        layers=3,
        density=2,
        shared_edge=True,
        fan_ridges=True,
        side_edges=True,
        transverse=continuum,
        continuous_rim=continuum,
        closing_only=continuum,
    )
    h = fold.RimEdges(X, g, m, tendon_edges=True, **choices)
    assert len(h.previous().ids) == h.tendon_start
    reduced = fold.RimEdges(X, g, m, **choices)
    sub = h.previous()
    assert sub.previous() is h.limit
    for key in ("coords", "ids"):
        np.testing.assert_array_equal(getattr(reduced, key), getattr(sub, key))
    for key in ("gaps", "eligible", "gradients"):
        np.testing.assert_array_equal(getattr(reduced, key)(X), getattr(sub, key)(X))
    o = h.crossings
    i = np.where((o.coords[:, :3] == [2, 0, 0]).all(1))[0][0]
    assert h.coords[i + h.width_start, 4] == -39
    ids = o.ids[i]
    y = X.copy()
    y[ids] = [
        [0, 0, 0.25],
        [-1, 0, 0],
        [-1, 1, 0],
        [0, 1, 0.25],
        [0, 0, -0.1],
        [-1.1, 0, 0.001],
        [-0.9, 1, 0.001],
        [0, 1, -0.1],
    ]
    y[o.next_tendon[i], 2] = 0.2
    y[o.next_wall[i], 2] = -0.2
    assert o.eligible(y)[i]
    assert h.projection(y, h.width_start + i) == pytest.approx((1, 0.5))
    assert o.gaps(y)[i] == pytest.approx(-0.001)
    np.testing.assert_allclose(o.uv[i], [0.5, 0.5], atol=1e-12)
    grad = o.gradients(y)[i]
    np.testing.assert_allclose(grad.sum(0), 0, atol=1e-13)
    np.testing.assert_allclose(np.cross(y[ids], grad).sum(0), 0, atol=1e-13)
    np.testing.assert_allclose(grad[:, 2], [0, 0.5, 0.5, 0, 0, -0.5, -0.5, 0], atol=1e-13)
    H = h.hessian(y, h.width_start + i)
    np.testing.assert_allclose(H, H.T, atol=1e-12)
    d = np.random.default_rng(4).normal(0, 0.04, y.shape)
    eps = 1e-6
    p, q = y + eps * d, y - eps * d
    assert np.sum(grad * d[ids]) == pytest.approx((o.gaps(p)[i] - o.gaps(q)[i]) / (2 * eps), abs=1e-9)
    np.testing.assert_allclose(
        H @ d[ids].ravel(), (o.gradients(p)[i] - o.gradients(q)[i]).ravel() / (2 * eps), atol=1e-8
    )
    for pair, height in ((o.next_tendon[i], -0.1), (o.next_wall[i], 0.1), (ids[[0, 3]], -0.1), (ids[[4, 7]], 0.1)):
        off = y.copy()
        off[pair, 2] = height
        assert not o.eligible(off)[i]
        assert o.eligible(y)[i]


def test_predictor_retries_only_pivot_failure_and_keeps_exact_force(monkeypatch):
    h = SimpleNamespace(
        ids=np.array([[0]]),
        gradients=lambda x: np.array([[[1.0, 0.0, 0.0]]]),
        gaps=lambda x: np.array([1.0]),
        eligible=lambda x: np.array([True]),
        hessian=lambda x, i: np.zeros((3, 3)),
    )
    s = SimpleNamespace(
        x=np.zeros((1, 3)), free=np.array([0]), residual=np.array([-0.1, 0.2, 0.3]), tangent=2 * eye(3, format="csr")
    )
    mu = np.zeros(1)
    run = fold.linear_step
    with pytest.raises(ValueError):
        run(s, h, mu, nested=False, damping=-0.1)
    trials = []

    def spy(*args, **kw):
        trials.append(kw["damping"])
        assert not kw["reuse"]
        if kw["damping"] < 0.03:
            raise fold.PivotFailure("cycle")
        return run(*args, **kw)

    monkeypatch.setattr(fold, "linear_step", spy)
    dx, pm, a = fold._predict(s, h, mu, False, 0.0)
    assert a == 0.03 and trials == [0, 0.003, 0.03] and not pm.any()
    np.testing.assert_allclose(dx.ravel(), -s.residual / 2 / 1.03, atol=1e-15)
    np.testing.assert_allclose(s.tangent.toarray(), 2 * np.eye(3))
    assert np.linalg.norm(s.tangent @ dx.ravel() + s.residual) > 1.0e-3
    trials.clear()
    fold._predict(s, h, mu, False, 0.03)
    assert trials == [0.03]
    with pytest.raises(ValueError):
        fold._predict(s, h, mu, False, 0.31)

    def broken(*a, **kw):
        raise RuntimeError("invalid tangent")

    monkeypatch.setattr(fold, "linear_step", broken)
    with pytest.raises(RuntimeError, match="invalid tangent"):
        fold._predict(s, h, mu, False, 0)


def test_continuation_when_the_indefinite_problem_has_two_feasible_directions():
    from scipy.sparse import csr_matrix

    W = np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    h = SimpleNamespace(
        ids=np.zeros((2, 1), int),
        gradients=lambda x: np.eye(3)[:2, None, :],
        gaps=lambda x: np.array([-1.0, -0.9]),
        eligible=lambda x: np.ones(2, bool),
        hessian=lambda x, i: np.zeros((3, 3)),
    )
    s = SimpleNamespace(
        x=np.zeros((1, 3)), free=np.array([0]), residual=np.zeros(3), tangent=csr_matrix(np.linalg.inv(W))
    )
    old = np.array([0.0, 0.8])
    for track, m in ((False, [1.0, 0.0]), (True, [0.0, 0.9])):
        dx, p = fold.linear_step(s, h, old, nested=False, track_active=track)
        np.testing.assert_allclose(p, m, atol=1e-14)
        np.testing.assert_allclose(s.tangent @ dx.ravel(), [*m, 0.0], atol=1e-13)
        opening = h.gaps(s.x) + dx[0, :2]
        assert min(opening) >= -1e-14 and abs(opening @ p) < 1e-14
    # 開離する点を拘束し続けない。反対側に接触を残す。
    h.gaps = lambda x: np.array([-1.0, 0.2])
    _, p = fold.linear_step(s, h, old, nested=False, track_active=True)
    np.testing.assert_allclose(p, [1.0, 0.0], atol=1e-14)


def test_early_edge_stage_only_changes_prediction_and_keeps_total_budget(monkeypatch):
    X, g, m = grid_pair()
    X[g[:, :, 1], 2] = X[g[:, :, 2], 2]
    h = fold.RimEdges(X, g, m, shared_edge=True, tendon_edges=True)
    node = g[-1, 0, 0]  # 接触対と独立な変位。1回ごとに力を1/2000にする。
    free = np.array([node])
    drive = X[node] + [0, 0, 0.01]

    def evaluate(x, *, tangent=True):
        return SimpleNamespace(x=x, free=free, residual=x[node] - drive, tangent=eye(3) / 0.9995 if tangent else None)

    model = SimpleNamespace(movable=free, nested=False, evaluate=evaluate)
    calls = []
    run = fold.linear_step

    def trace(s, tool, mu, **kw):
        calls.append(type(tool))
        return run(s, tool, mu, **kw)

    monkeypatch.setattr(fold, "linear_step", trace)
    with pytest.raises(ValueError, match="予備計算"):
        fold.solve(model, h.limit, X, early_edges=True)
    with pytest.raises(RuntimeError, match="収束"):
        fold.solve(model, h, X, max_iter=2, early_edges=True)
    calls.clear()
    state, mu, log = fold.solve(model, h, X, max_iter=3, early_edges=True)
    assert len(log) == 3 and calls == [fold.RimLimit, fold.RimEdges, fold.RimEdges]
    assert not mu.any() and max(fold.errors(state, h, mu)) < 1.0e-9
    calls.clear()
    # 片側だけの稜を残して先に平衡させず、両側を含む全体系へ移る。
    used = []

    def both(s, tool, *args, **kw):
        used.append((type(tool), len(tool.ids)))
        return run(s, tool, *args, **kw)

    monkeypatch.setattr(fold, "linear_step", both)
    all_edges = dict(predictor=True, early_edges=True, track_active=True)
    with pytest.raises(RuntimeError, match="収束"):
        fold.solve(model, h, X, max_iter=2, **all_edges)
    used.clear()
    together, load, steps = fold.solve(model, h, X, max_iter=3, **all_edges)
    assert len(steps) == 3 and used == [
        (fold.RimLimit, len(h.limit.ids)),
        (fold.RimEdges, len(h.ids)),
        (fold.RimEdges, len(h.ids)),
    ]
    np.testing.assert_allclose(together.x, state.x, atol=1e-15)
    assert not load.any()
    monkeypatch.setattr(fold, "linear_step", trace)
    calls.clear()
    ref, pressure, history = fold.solve(model, h, X, max_iter=3)
    assert calls == [fold.RimLimit] * 3 and len(history) == 3
    np.testing.assert_allclose(ref.x, state.x, atol=1e-15)
    np.testing.assert_array_equal(pressure, mu)
    calls.clear()
    with pytest.raises(ValueError, match="全拘束"):
        fold.solve(model, h, X, early_edges=True, direct=True)
    with pytest.raises(RuntimeError, match="収束"):
        fold.solve(model, h, X, max_iter=2, direct=True)
    calls.clear()
    full, p, steps = fold.solve(model, h, X, max_iter=3, direct=True)
    assert calls == [fold.RimEdges] * len(steps) and len(steps) == 3
    np.testing.assert_allclose(full.x, ref.x, atol=1e-15)
    np.testing.assert_array_equal(p, mu)


@pytest.mark.parametrize("stage", ["before", "after"])
def test_wall_replay_rejects_stale_distance_on_either_side(stage):
    import runpy
    from pathlib import Path

    check = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-fold.py"))["check_mutual"]
    k = "before_mutual_mm" if stage == "before" else "mutual_mm"
    row = {stage + "_tendon_min_mm": -0.000838, stage + "_support_min_mm": -0.0005, k: -0.000838}
    check(row, stage)
    for invalid in (-0.08586, -0.0005, 0.0, np.nan):
        with pytest.raises(ValueError, match="内外判定"):
            check(row | {k: invalid}, stage)


def test_pivot_cycle_during_correction_only_modifies_the_search_direction(monkeypatch):
    X, g, m = grid_pair()
    h = fold.RimEdges(X, g, m, shared_edge=True, tendon_edges=True)
    node = g[-1, 0, 0]
    free = np.array([node])
    drive = X[node] + [0, 0, 0.01]

    def evaluate(x, *, tangent=True):
        return SimpleNamespace(x=x, free=free, residual=x[node] - drive, tangent=eye(3) if tangent else None)

    model = SimpleNamespace(movable=free, nested=False, evaluate=evaluate)
    native = fold.linear_step
    calls = []

    def cycle(s, tool, mu, **kw):
        calls.append(kw.get("damping", 0))
        if len(calls) == 1:
            raise fold.PivotFailure("cycle")
        return native(s, tool, mu, **kw)

    monkeypatch.setattr(fold, "linear_step", cycle)

    def run(predict):
        calls.clear()
        return fold._stage(model, h, X, np.zeros(len(h.ids)), 2, False, predict, False, provisional=False)

    with pytest.raises(fold.PivotFailure):
        run(False)
    z, mu, history = run(True)
    assert len(history) == 2 and calls == [0, 0.003, 0]
    assert not mu.any() and max(fold.errors(z, h, mu)) < 1e-12
    np.testing.assert_allclose(z.x[node], drive, atol=1e-14)


@pytest.mark.parametrize("unresolved", [False, True])
def test_switch_retries_from_valid_state_and_uses_actual_residual(monkeypatch, unresolved):
    x = np.zeros((1, 3))
    move = np.array([[1.0, 0, 0]])
    calls = []

    def errors(state, h, mu):
        if unresolved and state > 0.75:
            raise FloatingPointError("垂線")
        return 1.0 - state, 0.0

    def evaluate(y):
        if not unresolved and y[0, 0] > 0.75:
            raise FloatingPointError("反転")
        return y[0, 0]

    def predict(state, h, mu, **kwargs):
        assert state == 0 and mu[0] == 0.25
        a = kwargs["damping"]
        calls.append(a)
        return move * (0.5 if a >= 0.03 else 1.0), np.array([2.0])

    model = SimpleNamespace(movable=np.array([0]), evaluate=evaluate, nested=False)
    monkeypatch.setattr(fold, "linear_step", predict)
    monkeypatch.setattr(fold, "errors", errors)
    base = (0.0, np.array([0.25]))
    with pytest.raises(FloatingPointError):
        fold._switch(model, None, x, move, np.ones(1), 1.0, 1, base=base)
    y, p, log = fold._switch(model, None, x, move, np.ones(1), 1.0, 1, base=base, predictor=True)
    assert calls == [0.003, 0.03] and not log and y[0, 0] == 0.5
    assert p[0] == 2.0 and base[1][0] == 0.25 and x[0, 0] == 0.0
    with pytest.raises(RuntimeError, match="切り替え"):
        fold._switch(model, None, x, move, np.ones(1), 0.25, 1, base=base, predictor=True)
    monkeypatch.setattr(model, "evaluate", lambda x: evaluate(move))
    with pytest.raises(FloatingPointError):
        fold._switch(model, None, x, move, np.ones(1), 1.0, 1, base=base, predictor=True)
    assert calls[-1] == 0.3


def test_ridge_prediction_only_uses_opposite_loaded_interior_on_same_faces():
    X, g, m = grid_pair()
    h = fold.RimEdges(X, g, m, side_edges=True, fan_ridges=True, tendon_edges=True)

    # 2枚は同じ節点群だが逆順。正方向の稜への垂線は法線錐内、
    # 逆方向では線分内に足があっても法線錐外にある。
    def mark(tag):
        return int(np.flatnonzero((h.coords[:, 4] == tag) & (h.coords[:, 1] == 0) & (h.coords[:, 2] == 1))[0])

    front, back = mark(-27), mark(-36)
    y = X.copy()
    nodes = h.ids[front]
    y[nodes] = [
        [0, 0, 0],
        [-1, 0, -0.0001],
        [-1, 1, 0],
        [0, 1, -0.0001],
        [-0.1, 0.4, 0.0011],
        [-1.1, 0.4, 0.0011],
        [-1.1, 1.4, 0.0011],
        [-0.1, 1.4, 0.0010],
    ]
    prior = np.zeros(len(h.ids))
    e, o = h.edges, h.tendon_edges.ridges
    i, j = front - h.start, back - h.tendon_start - h.tendon_edges.start
    assert e.eligible(y)[i] and e.gaps(y)[i] < 0
    assert not o.eligible(y)[j] and o.interior[j]
    assert not h.ridge_switch(y, prior)
    prior[back] = 0.001
    assert h.ridge_switch(y, prior) == [back]
    assert fold.cone_candidates(h, y, prior) == [back]
    assert not fold.cone_candidates(h, y, np.zeros_like(prior))
    assert not o.eligible(y)[j]
    assert not h.previous().ridge_switch(y, prior[: h.tendon_start])
    # 除荷、線分外、隣面への誤った引継ぎを禁止する。
    y[nodes[4:], 2] -= 0.005
    assert not h.ridge_switch(y, prior)
    y[nodes[4:], 2] += 0.005
    h.ids[back, 0] = g[1, 0, 0]
    assert not h.ridge_switch(y, prior)
    h.ids[back, 0] = o.ids[j, -1]
    y[nodes[4:], 1] += 1.25
    assert not h.ridge_switch(y, prior) and not o.interior[j]
    assert not fold.cone_candidates(h, y, prior)


def test_ridge_prediction_never_accepts_ineligible_load_or_overruns_budget(monkeypatch):
    x = np.zeros((1, 3))
    s = SimpleNamespace(x=x)
    model = SimpleNamespace(nested=False, movable=[0], evaluate=lambda y: SimpleNamespace(x=y))

    def eligible(y):
        return np.array([y[0, 0] >= 2, True])

    h = SimpleNamespace(eligible=eligible, ridge_switch=lambda y, p: [0])
    calls = []

    def step(state, hinge, mu, *, nested, track_active, retain):
        assert track_active and retain == [0]
        calls.append(state.x[0, 0])
        return np.array([[1.0, 0.0, 0.0]]), np.array([0.5, 0.1])

    monkeypatch.setattr(fold, "linear_step", step)
    monkeypatch.setattr(fold, "errors", lambda s, h, m: (0.0, 0.0 if h.eligible(s.x).all() else 0.5))
    init = np.array([0.2, 0.3])
    assert fold._ridge_step(model, h, s, init, (1.0, 0.2), 1) is None
    assert calls == [0]
    calls.clear()
    y, p, log = fold._ridge_step(model, h, s, init, (1.0, 0.2), 2)
    assert calls == [0, 1] and eligible(y).all() and not x.any()
    assert log == [(1.0, 0.2, 1.0), (0.0, 0.5, 1.0)]
    np.testing.assert_array_equal(p, [0.5, 0.1])
    np.testing.assert_array_equal(init, [0.2, 0.3])
    monkeypatch.setattr(fold, "errors", lambda *a: (1.1, 0.0))
    assert fold._ridge_step(model, h, s, init, (1.0, 0.2), 2) is None


@pytest.mark.parametrize("offset,rotation", [(0.0, False), (0.0, True), (0.02, True)])
def test_sample_locked_to_moving_edge_only_at_interior_coincidence(offset, rotation):
    X, g, m = grid_pair()
    h = fold.RimEdges(X, g, m, columns=2, density=2)

    # 一方の二三角形の法線は (±1,±1,4)/√18。A と中心を結ぶ稜上で
    # 壁の辺 (1,1,0) と交わる。摩擦のない線分間の法線は (0,0,1)。
    def index(r, tag):
        (k,) = np.flatnonzero((h.coords == [r, 0, 1, 0, tag]).all(1))
        return k

    i, j, k = index(0.5, 1), index(0.5, 0), index(0, -6)
    y = X.copy()
    q = np.array([[0, 0, -0.25], [1, 0, 0], [1, 1, -0.25], [0, 1, 0.5]])
    w = np.array([[0.25, -0.25, 0], [1.25, 0.75, 0], [0.85, 1.15, 0], [-0.15, 0.15, 0]])
    w += offset * np.array([1, 1, 0])
    y[h.ids[k]] = np.vstack((q, w))
    # この面対だけの単体試験。他の区画の節点は試験形状に含めない。
    # 配列の通し番号を保ったまま、未使用の射影先は同じ面対にする。
    h.limit.wall.ids[:] = h.ids[k]
    h.edges.ids[:] = h.ids[k]
    if rotation:
        rot = np.linalg.qr(np.random.default_rng(50).normal(size=(3, 3)))[0]
        y = y @ rot + [4.0, 5.0, -8.0]
    mu = np.zeros(len(h.ids))
    mu[k] = 0.3
    mu[i] = 0.2
    assert h.eligible(y)[[i, k]].all()
    if offset:
        assert not h.station_loads(y, mu)
        return
    assert h.locked(y, mu) == [i]
    (a,) = h.station_loads(y, mu)
    assert abs(a["edge_parameter"] - 0.5) < 1e-12
    assert abs(a["tangent_N"] - 0.2 / 3) < 1e-12
    assert abs(a["normal_N"] - (0.3 + 0.8 / np.sqrt(18))) < 1e-12
    mu[j] = 0.2
    assert not h.locked(y, mu)
    (a,) = h.station_loads(y, mu)
    assert abs(a["tangent_N"]) < 1e-14
    # 固定標本だけ、または辺だけで重なりはない。壁の節点も動かさない。
    mu[k] = 0
    assert not h.station_loads(y, mu)
    mu[:] = 0
    mu[k] = 0.3
    mu[index(1, 1)] = 0.2
    assert not h.station_loads(y, mu)
    with pytest.raises(ValueError):
        h.locked(y, mu[:-1])


def test_station_release_never_counts_as_free_step_or_exempts_final_candidate(monkeypatch):
    y = np.zeros((1, 3))
    start = np.array([0.25, 0.5])
    free = np.array([0])
    model = SimpleNamespace(
        nested=False, movable=free, evaluate=lambda x, **opts: SimpleNamespace(x=x, free=free, residual=np.zeros(3))
    )

    def locked(x, mu, *, predict=False):
        return [0] if mu[0] else []

    h = SimpleNamespace(
        eligible=lambda x: np.ones(2, dtype=bool),
        gaps=lambda x: np.zeros(2),
        locked=locked,
        resultants=lambda x, mu: (np.zeros_like(x), np.zeros_like(x)),
    )
    calls = []

    def release(s, h, mu, *, nested, track_active, release):
        assert release == [0] and track_active
        calls.append(1)
        return np.array([[1.0, 0.0, 0.0]]), np.array([0.0, 0.75])

    monkeypatch.setattr(fold, "linear_step", release)

    def go(budget):
        return fold._stage(model, h, y, start, budget, False, False, False, provisional=False, free_stations=True)

    with pytest.raises(RuntimeError, match="収束"):
        go(0)
    assert not calls
    state, mu, log = go(1)
    assert len(log) == len(calls) == 1 and state.x[0, 0] == 1 and not y.any()
    np.testing.assert_allclose(mu, [0.0, 0.75])
    h.gaps = lambda x: np.array([-2e-10 * x[0, 0], 0.0])
    with pytest.raises(RuntimeError, match="収束"):
        go(1)
    assert len(calls) == 2
    h.gaps = lambda x: np.zeros(2)
    h.eligible = lambda x: np.array([True, not x[0, 0]])
    with pytest.raises(RuntimeError, match="収束"):
        go(1)
    assert len(calls) == 3
    with pytest.raises(ValueError, match="接線力"):
        fold.solve(model, h, y, free_stations=True)


def test_follow_edge_rebalances_two_steps_without_ignoring_ineligible_load(monkeypatch):
    """稜の足の切り替え。旧点に乗数を残したときだけ相補残差が不連続になる。"""
    free = np.array([0])
    y = np.zeros((1, 3))
    start = np.array([1.0, 0.0])

    def at(x, **options):
        return SimpleNamespace(x=x, free=free, residual=(x[0] - [1, 0, 0]) / 8)

    def eligible(x):
        return np.array([x[0, 0] <= 0.5, x[0, 0] > 0.5])

    model = SimpleNamespace(nested=False, movable=free, evaluate=at)
    h = SimpleNamespace(
        eligible=eligible,
        gaps=lambda x: np.zeros(2),
        resultants=lambda x, mu: (np.zeros_like(x), np.zeros_like(x)),
    )
    calls = []

    def correct(state, hinge, mu, nested, track, predictor):
        calls.append((float(state.x[0, 0]), mu.copy()))
        return np.array([[1.0, 0.0, 0.0]]) - state.x, eligible(state.x).astype(float)

    monkeypatch.setattr(fold, "_correct", correct)

    def go(budget, follow=True):
        return fold._stage(model, h, y, start, budget, False, True, True, provisional=False, follow_edges=follow)

    with pytest.raises(RuntimeError, match="収束"):
        go(1)
    assert len(calls) == 1
    with pytest.raises(RuntimeError, match="Newton 方向の残差が減りません"):
        go(2, False)
    calls.clear()
    state, mu, history = go(2)
    assert len(calls) == len(history) == 2
    assert history == [(0.125, 0.0, 1.0), (0.0, 1.0, 1.0)]
    assert calls[1][0] == 1
    np.testing.assert_array_equal(calls[1][1], start)
    np.testing.assert_array_equal(mu, [0, 1])
    assert fold.errors(state, h, mu) == (0.0, 0.0)
    np.testing.assert_array_equal(y, 0)
    np.testing.assert_array_equal(start, [1, 0])
    # 新たな反力が不適格、または力の残差が下がらない試行を進めない。
    zero = np.zeros_like(y)
    for dx, wrong in [(zero, np.array([1e-8, 0.0])), (np.array([[1.0, 0.0, 0.0]]), mu)]:
        monkeypatch.setattr(fold, "_correct", lambda *args, dx=dx, wrong=wrong: (dx, wrong))
        assert fold._follow_edge(model, h, state.x, start, 0.125, True, True) is None


def test_selected_rows_match_every_wall_station_and_keep_invalid_reactions_in_tangent():
    X, g, m = grid_pair()
    h = fold.RimEdges(
        X,
        g,
        m,
        density=2,
        columns=2,
        tendon_edges=True,
        transverse=True,
        continuous_rim=True,
        shared_edge=True,
        fan_ridges=True,
        side_edges=True,
    )
    Y = X + np.random.default_rng(2871).normal(size=X.shape) * 0.008
    rows = np.arange(len(h.ids))[::-1]
    pick = np.r_[rows, rows[::3]]
    full = h.gradients(Y)
    np.testing.assert_array_equal(h.selected_gradients(Y, pick), full[pick])
    for q in (np.array([len(h.ids)]), np.array([-1]), np.array([0.1])):
        with pytest.raises(ValueError):
            h.selected_gradients(Y, q)
    # 適格な射影のうち2行を使う。荷重自体は適格な行の外にも残した状態。
    good = np.flatnonzero(h.eligible(Y))
    bad = np.flatnonzero(~h.eligible(Y))
    assert len(good) > 2 and len(bad) > 2
    known = np.r_[good[:2], bad[:2]]
    mu = np.zeros(len(h.ids))
    mu[known] = np.arange(1, 5) * 0.0005
    F, S = h.resultants(Y, mu)
    check = np.zeros_like(Y)
    np.add.at(check, h.ids, -full * mu[:, None, None])
    np.testing.assert_allclose(F + S, check, atol=1.0e-14)
    state = SimpleNamespace(x=Y, free=np.arange(len(Y)), residual=np.zeros(Y.size), tangent=eye(Y.size))
    K, G = fold.linear_system(state, h, mu)
    B, M = fold.linear_system(state, h, mu, rows_to_use=good[:2])
    np.testing.assert_array_equal(B.toarray(), K.toarray())
    np.testing.assert_array_equal(M.toarray(), G.toarray()[good[:2]])


def test_linear_contact_preserves_indices_for_retained_released_and_empty_rows():
    h = SimpleNamespace(
        ids=np.zeros((3, 1), int),
        gradients=lambda x: np.eye(3)[:, None, :],
        gaps=lambda x: np.array([-0.2, -0.3, -0.4]),
        eligible=lambda x: np.array([False, True, False]),
        hessian=lambda x, i: np.zeros((3, 3)),
    )
    s = SimpleNamespace(x=np.zeros((1, 3)), free=np.array([0]), residual=np.zeros(3), tangent=eye(3))
    for keep, release, y in [((), (), [0, 0.3, 0]), ((2,), [1], [0, 0, 0.4]), ((), [1], [0, 0, 0])]:
        a, b = fold.linear_step(
            s, h, np.array([0.6, 0.1, 0.2]), nested=False, track_active=True, retain=keep, release=release
        )
        np.testing.assert_allclose(a[0], y)
        np.testing.assert_allclose(b, y)


@pytest.mark.parametrize("reverse", [False, True])
def test_ridge_loading_on_one_triangle_can_recover_both_ends(reverse):
    X, g, m = grid_pair()
    h = fold.RimEdges(X, g, m, fan_ridges=True, tendon_edges=reverse)
    # 腱の稜は支持層の三角面を横断。中心に向かう稜から下辺へ接触が移る直前。
    y = X.copy()

    def mark(tag):
        return int(np.flatnonzero((h.coords[:, 4] == tag) & (h.coords[:, 1] == 0) & (h.coords[:, 2] == 1))[0])

    tip = mark(-13)
    edge = mark(-16)
    nodes = h.ids[tip]
    y[nodes] = [
        [0, 0, 0],
        [-0.1258983, 0.0149403, -0.0823201],
        [-0.6366773, 5.8984119, 2.5168923],
        [-0.5086784, 5.8907771, 2.6224308],
        [-0.0057708, 0.0639326, 0.0282007],
        [-0.1069934, 0.1599093, 0.0032038],
        [-0.5383381, 6.1247827, 2.7124909],
        [-0.4636272, 6.0345218, 2.7203878],
    ]
    np.testing.assert_array_equal(h.ids[edge], nodes)
    np.testing.assert_array_equal(h.eligible(y)[[tip, edge]], [False, True])
    assert h.edges.interior[tip - h.start] and h.gaps(y)[edge] < 0
    mu = np.zeros(len(h.ids))
    assert not h.ridge_switch(y, mu)
    mu[tip] = 1.0e-5
    assert h.ridge_switch(y, mu) == [tip]
    assert not h.eligible(y)[tip]
    assert h._same_triangle([tip], [edge]) == {tip}
    assert h._same_triangle([edge], [tip]) == {edge}
    # 別の腱稜、下辺を含まない三角形、向かいの稜、隣の支持面は対象外。
    assert not h._same_triangle([tip], [mark(-21), mark(-15)])
    assert not h._same_triangle([edge], [mark(-12), mark(-15)])
    h.ids[edge, -1] = g[1, 0, 0]
    assert not h._same_triangle([tip], [edge])


def test_bonded_side_only_reverses_coordinates_and_keeps_all_original_contacts():
    X, g, m = grid_pair()
    options = dict(
        density=2,
        shared_edge=True,
        fan_ridges=True,
        side_edges=True,
        transverse=True,
        continuous_rim=True,
        closing_only=True,
        tendon_edges=True,
    )
    h = fold.wall_contacts(X, g, m, bonded_columns=1, **options)
    a = fold.wall_contacts(X, g, m, **options)
    assert h.offset == len(a.ids)
    np.testing.assert_array_equal(h.ids[: h.offset], a.ids)
    np.testing.assert_array_equal(h.gaps(X)[: h.offset], a.gaps(X))
    np.testing.assert_array_equal(h.eligible(X)[: h.offset], a.eligible(X))
    assert np.min(h.gaps(X)[h.eligible(X)], initial=0) >= -1.0e-13
    assert h.previous() is h.free
    reflected, wall = fold.bonded_side(g, m, 1)
    np.testing.assert_array_equal(reflected[0, :, 0], g[0, ::-1, -1])
    np.testing.assert_array_equal(reflected[0, :, 1:], wall[-1])
    for invalid in (-1, True, 2, 0.5):
        with pytest.raises(ValueError):
            fold.wall_contacts(X, g, m, bonded_columns=invalid)
    with pytest.raises(IndexError):
        h.locate(-1)
    for k in [0, h.offset - 1, h.offset, len(h.ids) - 1]:
        sub, j = h.locate(k)
        np.testing.assert_array_equal(h.ids[k], sub.ids[j])
        assert h.projection(X, k) == sub.projection(X, j)


def test_bent_wall_at_the_attached_side_is_detected_and_virtual_work_is_balanced():
    X, g, m = grid_pair()
    h = fold.wall_contacts(
        X,
        g,
        m,
        bonded_columns=1,
        density=4,
        side_edges=True,
        shared_edge=True,
        fan_ridges=True,
        tendon_edges=True,
        transverse=True,
        continuous_rim=True,
        closing_only=True,
    )
    y = X.copy()
    y[m[0, 1, 0]] = [0.22, 1.1, 0.002]
    # 中央の節点が停止部の最初の接着面へ入り込む。
    bad = np.flatnonzero((h.gaps(y) < -1.0e-5) & h.eligible(y))
    ids = bad[(bad >= h.offset) & (h.coords[bad, 4] == -1)]
    assert len(ids)
    candidate = ids[np.argmin(h.gaps(y)[ids])]
    grp, local = h.locate(candidate)
    assert grp is h.bonded and candidate - h.offset == local
    assert h.gaps(y)[candidate] == pytest.approx(-0.002)
    mu = np.zeros(len(h.ids))
    mu[candidate] = 0.04
    at = h.selected_gradients(y, np.array([candidate]))[0]
    np.testing.assert_allclose(at, h.gradients(y)[candidate])
    np.testing.assert_allclose(h.hessian(y, candidate), grp.hessian(y, local))
    t, s = h.resultants(y, mu)
    v = np.random.default_rng(7).normal(size=y.shape)
    eps = 1.0e-7
    change = (h.gaps(y + eps * v)[candidate] - h.gaps(y - eps * v)[candidate]) / (2 * eps)
    assert np.sum((t + s) * v) == pytest.approx(-change * 0.04, abs=1.0e-9)
    np.testing.assert_allclose((t + s).sum(0), 0, atol=1.0e-13)
    np.testing.assert_allclose(np.cross(y, t + s).sum(0), 0, atol=1.0e-13)
    np.testing.assert_allclose(fold.rim_moments(h, y, m, mu), -fold.rim_moments(grp, y, m[:, ::-1], mu[h.offset :]))
    assert not h.locked(y, mu)
    from fingersim.fem.pip import fold_bounds

    extra = fold_bounds.inspect(y, *fold.bonded_side(g, m, 1), 1)
    assert all(r.status == "exceeded" for r in extra.values())


@pytest.mark.parametrize("gap", [0.0, -0.001, -0.5])
def test_actual_edge_extent_is_distinct_from_a_warped_coordinate_minimum(gap):
    X, g, m = grid_pair()
    y = X.copy()
    y[m[0, 0, 0]] = [-0.15, 0, -0.009 - gap]
    y[m[0, 1, 0]] = [-0.55, 1, 0.0405 - gap]
    # 面と辺の両方をせん断。面の非平面項に沿った極小位置 (u,v) は不変。
    y[:, 0] -= 4 * y[:, 2]
    original = fold.RimEdges(X, g, m, transverse=True).across
    actual = fold.RimEdges(X, g, m, transverse=True).across
    actual.screen = True
    assert original.eligible(y)[0]
    assert original.gaps(y)[0] == pytest.approx(gap)
    assert original.projection(y, 0) == pytest.approx((0.35, 0.5))
    assert bool(actual.eligible(y)[0]) == (gap > -0.5)
    if gap == -0.5:
        assert actual.clearance[0] > 0.96
        ids = actual.ids[0]
        assert y[ids[:4], 0].min() > y[ids[5:7], 0].max()
    else:
        assert actual.clearance[0] < 0
    np.testing.assert_array_equal(actual.gaps(y), original.gaps(y))
    np.testing.assert_array_equal(actual.gradients(y), original.gradients(y))


def test_tangent_projection_keeps_original_free_side_and_requires_transverse_conditions():
    X, g, m = grid_pair()
    paired = fold.wall_contacts(X, g, m, bonded_columns=1, tangent_screen=True, tendon_edges=True, transverse=True)
    for part, on in [(paired.free, False), (paired.bonded, True)]:
        assert part.across.screen == part.tendon_edges.surface.screen == on
    for args in [
        dict(bonded_columns=0),
        dict(bonded_columns=1, transverse=True),
        dict(bonded_columns=1, tendon_edges=True),
    ]:
        with pytest.raises(ValueError):
            fold.wall_contacts(X, g, m, tangent_screen=True, **args)
    y = X[paired.bonded.across.ids[:1]]
    assert fold.transverse_span(y, np.zeros((1, 3)))[0] <= 0.0
    with pytest.raises(ValueError):
        fold.transverse_span(y, np.zeros((3, 1)))


@pytest.mark.parametrize("corner", range(4))
@pytest.mark.parametrize("gap", [-0.002, 0.0, 0.002])
def test_fan_ridge_on_curved_wall_has_consistent_first_and_second_variation(corner, gap):
    # 壁の外向き座標で z = 0.4 (u-0.5)(v-0.5)。稜は (0.25,0.75)
    # から (0.75,0.25) に延び、両端の離隔は gap+0.025、中央のみ極小。
    start = np.array([0.25, 0.75, gap])
    center = np.array([0.75, 0.25, gap])
    a = start + [0.4, 0.4, 0.09]
    b = start + [-0.4, -0.4, 0.13]
    tendon = np.roll([start, a, 4 * center - start - a - b, b], corner, axis=0)
    wall = [[0, 1, -0.1], [1, 1, 0.1], [1, 0, -0.1], [0, 0, 0.1]]
    X = np.vstack([tendon, wall])
    spec = SimpleNamespace(ids=np.arange(8)[None], coords=np.array([[1.0, 0, 0, 0, -1]]))
    tool = fold.FanOnWall(X, spec)
    k = corner
    assert tool.eligible(X)[k]
    # 陰関数は面の隅での基準面積ベクトルの長さで正規化される。
    scale = np.sqrt(1 + 2 * 0.2**2)
    assert tool.gaps(X)[k] * scale == pytest.approx(gap, abs=1.0e-15)
    assert tool.coords[k, 4] == -50 - k
    assert tool.projection(X, k) == pytest.approx(((0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75))[k])
    assert tool.wall_coordinates(X, k) == pytest.approx((0.5, 0.5))
    grad = tool.gradients(X)[k]
    H = tool.hessian(X, k)
    np.testing.assert_allclose(grad.sum(0), 0, atol=2e-15)
    np.testing.assert_allclose(np.cross(X, grad).sum(0), 0, atol=2e-15)
    np.testing.assert_allclose(H.T, H, atol=1e-13)
    if not gap:
        np.testing.assert_allclose(
            grad[:, 2] * scale, np.r_[np.roll([0.625, 0.125, 0.125, 0.125], k), np.full(4, -0.25)], atol=2e-15
        )
    rng = np.random.default_rng(733 + k)
    for v in rng.normal(scale=0.02, size=(5, 8, 3)):
        step = 3.0e-6
        x, y = X + step * v, X - step * v
        assert tool.eligible(x)[k] and tool.eligible(y)[k]
        dg = (tool.gaps(x)[k] - tool.gaps(y)[k]) / (2 * step)
        df = (tool.gradients(x)[k] - tool.gradients(y)[k]) / (2 * step)
        assert dg == pytest.approx((grad * v).sum(), abs=1.0e-10)
        np.testing.assert_allclose(df.ravel(), H @ v.ravel(), atol=2.0e-9, rtol=2.0e-8)
    # 稜はそのままで片側の三角面を外へ出すと、もう稜の法線錐には入らない。
    off = X.copy()
    off[(k + 1) % 4, 2] -= 0.2
    off[(k + 2) % 4, 2] += 0.2
    assert not tool.eligible(off)[k]
    assert tool.gaps(off)[k] * scale == pytest.approx(gap, abs=1e-15)


def test_ridge_wall_appends_candidates_without_changing_existing_contact_laws():
    X, g, m = grid_pair()
    opts = dict(tendon_edges=True, fan_ridges=True, transverse=True, side_edges=True)
    h = fold.RimEdges(X, g, m, **opts)
    u = fold.RimEdges(X, g, m, ridge_wall=True, **opts)
    k = u.ridge_start
    assert k == len(h.ids) < len(u.ids)
    np.testing.assert_array_equal(u.ids[:k], h.ids)
    np.testing.assert_array_equal(u.previous().ids, h.previous().ids)
    np.testing.assert_array_equal(u.eligible(X)[:k], h.eligible(X))
    np.testing.assert_array_equal(u.gaps(X)[:k], h.gaps(X))
    y = X + np.random.default_rng(336).normal(scale=0.04, size=X.shape)
    r = np.array([k + 1, k - 1, k + 2])
    np.testing.assert_allclose(u.selected_gradients(y, r), u.gradients(y)[r])
    for i in r[r >= k]:
        np.testing.assert_allclose(u.hessian(y, i), u.ridge_wall.hessian(y, i - k))
        assert u.projection(y, i) == u.ridge_wall.projection(y, i - k)
    for change in [dict(fan_ridges=False), dict(tendon_edges=False), dict(ridge_wall=1)]:
        with pytest.raises(ValueError):
            fold.RimEdges(X, g, m, **(opts | dict(ridge_wall=True) | change))


def test_face_to_width_edge_predictor_does_not_accept_an_invalid_reaction():
    # 同じ腱辺が二つの壁面の境界をまたぐ3姿勢。該当する12点を並進・拡大。
    poses = np.array(
        [
            [
                [-0.05090835567, 0.00591659265, -0.03465496989],
                [-0.02532857161, 0.00237658704, -0.01674245981],
                [0, 0, 0],
                [-0.15230453774, 1.18269063857, 0.47861148922],
                [-0.12550937212, 1.18134276708, 0.49967960293],
                [-0.10177041533, 1.17960183993, 0.52309474535],
                [-0.0677801796, 0.07203042873, -0.01443428816],
                [-0.13704292561, 1.25053033359, 0.52334538761],
                [-0.04215024228, 0.0497677335, -0.00652640856],
                [-0.11775628967, 1.23208816007, 0.53186640689],
                [-0.02021838432, 0.0308550573, 0.00098511869],
                [-0.1008022788, 1.21614383062, 0.53865283647],
            ],
            [
                [-0.05091951134, 0.00591033408, -0.03464444987],
                [-0.02532476434, 0.00238471889, -0.01675976394],
                [0, 0, 0],
                [-0.15230094808, 1.18268625671, 0.47862067071],
                [-0.12549990289, 1.18134065851, 0.4996843643],
                [-0.10177100797, 1.17959402983, 0.5231108229],
                [-0.06777452383, 0.07201343384, -0.01440600495],
                [-0.13704838144, 1.250528823, 0.52334649388],
                [-0.04211540933, 0.04976597732, -0.00652779092],
                [-0.11775117073, 1.23209517016, 0.53186109556],
                [-0.02019001614, 0.0308533905, 0.00099011842],
                [-0.10082215979, 1.21613823078, 0.5386582477],
            ],
            [
                [-0.05091959196, 0.00591020395, -0.03464422386],
                [-0.02532459058, 0.0023847729, -0.01675985986],
                [0, 0, 0],
                [-0.15230092874, 1.18268622575, 0.47862069884],
                [-0.12549978417, 1.18134066903, 0.4996843134],
                [-0.10177105125, 1.17959394741, 0.52311095844],
                [-0.0677743869, 0.07201326149, -0.01440551418],
                [-0.1370484144, 1.25052876235, 0.5233464262],
                [-0.04211477178, 0.04976598403, -0.00652763491],
                [-0.11775099596, 1.23209516138, 0.53186092135],
                [-0.02019082976, 0.03085390578, 0.00098958442],
                [-0.10082261477, 1.21613816905, 0.53865816961],
            ],
        ]
    )
    g = np.arange(6).reshape(1, 2, 3)
    m = np.array([[6, 7], [8, 9], [10, 11], [2, 5]])[:, :, None]
    X = np.array(
        [[i - 2, j, 0.09 * j * (i == 1)] for j in range(2) for i in range(3)]
        + [[0, j, -0.1 * i] for i in (3, 2, 1) for j in range(2)]
    )
    h = fold.RimEdges(X, g, m, layers=3, columns=2, density=2, tendon_edges=True, fan_ridges=True)

    def mark(d, t):
        return int(np.flatnonzero((h.coords[:, 0] == d) & (h.coords[:, 2] == 0) & (h.coords[:, 4] == t))[0])

    a, b, c, d = [mark(*pair) for pair in ((1, -34), (1, -36), (2, -38), (2, -39))]

    for i, x in enumerate(poses):
        old = [b, c, d if i == 1 else a]
        mu = np.zeros(len(h.ids))
        mu[old] = 1.0e-6
        valid = h.eligible(x).copy()
        expected = sorted(old) if i < 2 else []
        assert h.crossing_switch(x, mu) == expected
        np.testing.assert_array_equal(h.eligible(x), valid)
        assert np.all(valid[old]) == (i == 2)
        assert not h.crossing_switch(x, np.zeros_like(mu))
        assert not h.previous().crossing_switch(x, mu[: h.tendon_start])
    # 片方の壁の節点、腱の節点が一つでも異なれば同じ辺としない。
    for vertex in [1, 2, 5, 6]:
        mu = np.zeros(len(h.ids))
        mu[[a, b, c]] = 1.0e-6
        before = h.ids[d, vertex]
        h.ids[d, vertex] = 0
        assert not h.crossing_switch(poses[0], mu)
        h.ids[d, vertex] = before


def test_tangent_bounds_separate_all_vertices_and_are_objective():
    # 接平面で重なる二面は、法線方向に離れていても除かない。
    q = np.array([[0.0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]])
    a, b = np.array([q, q + [3, 0, 0]])
    far = np.vstack((a, b))
    partial = np.vstack([q, q + [1.0, 0.5, 0.75]])
    corner = far.copy()
    corner[4, 0] = 2.0
    crossing = partial.copy()
    crossing[[5, 7], 2] = -2.0
    closer = far.copy()
    closer[4, 0] = 2.0 + 5e-11
    batch = np.array([far, partial, corner, crossing, closer, far * 0])
    R = np.linalg.qr(np.random.default_rng(3901).normal(size=(3, 3)))[0]
    for y in (batch, batch @ R + [2.0, 0.0, 75.0]):
        s, axes = fold.face_separation(y)
        assert np.array_equal(s > 1e-10, [True, False, False, False, False, False])
        assert s[0] == pytest.approx(1.0)
        projected = y[0] @ axes[0]
        assert max(projected[4:].min() - projected[:4].max(), projected[:4].min() - projected[4:].max()) >= s[0]
        assert np.linalg.norm(axes, axis=1).max() <= 1 + 1e-15
    with pytest.raises(ValueError):
        fold.face_separation(far)
    with pytest.raises(ValueError):
        fold.face_separation(np.full_like(batch, np.nan))


def test_separation_has_no_effect_on_unprojected_gaps_or_shared_edge_conditions():
    # 負の代数的離隔だけを予測時に調べる。共有辺や面上標本、間隙が
    # 正の組、無効だった組、片方の隅が重なる組は従来のまま残す。
    q = np.array([[0.0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]])
    x = np.vstack((q, q + [3, 0, 0], q + [1, 0, 0]))
    model = fold.RimEdges.__new__(fold.RimEdges)
    valid = np.array([True, True, True, True, False, True])
    gaps = np.array([-0.01, 0.01, -0.04, -0.05, -0.03, -0.03])
    group = SimpleNamespace(eligible=lambda x: valid, gaps=lambda x: gaps)
    model.groups = (group,)
    model.ids = np.tile(np.arange(8), (6, 1))
    model.ids[-1, 4:] += 4
    model.coords = np.zeros((6, 5))
    model.coords[:, 4] = [-4, -4, -2, 1, -4, -4]
    contact = fold.separation_predictor(model)
    np.testing.assert_array_equal(contact.eligible(x), [False, True, True, True, False, True])
    np.testing.assert_array_equal(model.eligible(x), [True, True, True, True, False, True])
    np.testing.assert_array_equal(contact.gaps(x), gaps)
    assert model.screen_log is None and contact.screen_log["max_count"] == 1
    worst = contact.screen_log["worst"]
    assert worst["index"] == 0 and worst["clearance_mm"] == pytest.approx(1.0)
    assert worst["points_mm"] == x[:8].tolist()
    fold.verify_separation(model, contact.screen_log)
    fold.verify_separation(model, dict(worst=None, max_count=0, evaluations=0))
    for change in (
        dict(worst=None),
        dict(max_count=0),
        dict(worst=worst | {"index": -1}),
        dict(worst=worst | {"clearance_mm": 1.00001}),
        dict(worst=worst | {"points_mm": x[4:].tolist()}),
    ):
        with pytest.raises(ValueError):
            fold.verify_separation(model, contact.screen_log | change)
    with pytest.raises(ValueError):
        fold.separation_predictor(contact)


def test_prediction_must_still_pass_original_constraints():
    x = np.zeros((2, 3))
    state = SimpleNamespace(x=x, free=np.arange(2), residual=np.zeros(6))
    gap = np.zeros(2)
    h = SimpleNamespace(
        gaps=lambda x: gap,
        eligible=lambda x: np.ones(2, bool),
        resultants=lambda x, u: (x, x),
        locked=lambda x, u: False,
    )
    mu = np.array([0.0, 1.0])
    assert fold.check_prediction(h, state, mu)["force_N"] == 0.0
    for g in ([-1.1e-10, 0], [0.0, 1e-10], [0.0, -1e-10]):
        gap[:] = g
        with pytest.raises(RuntimeError, match="全候補"):
            fold.check_prediction(h, state, mu)
    gap[:] = 0
    state.residual[0] = 1e-9
    with pytest.raises(RuntimeError, match="未収束"):
        fold.check_prediction(h, state, mu)
    state.residual[0] = 0.0
    h.locked = lambda x, u: [1]
    with pytest.raises(RuntimeError, match="全候補"):
        fold.check_prediction(h, state, mu)


def test_separation_uses_exact_lower_bound_and_nonunit_axis():
    verts = np.zeros((8, 3))
    verts[:, 0] += 2**40
    verts[4:, 0] += 0.5
    for sign in (1, -1):
        d = [3.0 * sign, 0.0, 0.0]
        assert fold.certifies_separation(verts, d, 0.5)
        assert not fold.certifies_separation(verts, d, np.nextafter(0.5, np.inf))
        assert not fold.certifies_separation(verts, [0.0, 0.0, 0.0], 0.1)
    verts[7, 0] = verts[0, 0]
    assert not fold.certifies_separation(verts, [1, 0, 0], 0.001)
    with pytest.raises(ValueError, match="下限"):
        fold.certifies_separation(verts, [1, 0, 0], 0)


def test_prediction_uses_solver_conditions_for_invalid_multipliers():
    valid = np.array([True, False])
    gap = np.array([0.0, -0.1])
    assert fold.balanced_contact(0.0, valid, gap, np.array([0.003, 0.0]))
    for b in (0.01, -1.0e-10, np.nan, np.inf):
        assert not fold.balanced_contact(0.0, valid, gap, np.array([0.003, b]))


def test_wall_ridge_can_span_a_tendon_triangle_across_quads():
    # 66° で荷重が移る直前の局所配置。圧縮を負担する壁の稜は共通でも
    # 腱の三角面の稜と P–Q は別の四辺形に属する接触候補として登録される。
    X, g, m = grid_pair()
    mid = np.arange(len(X), len(X) + m[0].size).reshape(m[0].shape)
    X = np.vstack((X, X[m].mean(0).reshape(-1, 3)))
    m = np.stack((m[0], mid, m[1]))
    h = fold.RimEdges(X, g, m, fan_ridges=True, tendon_edges=True, layers=2)

    def mark(tag, col):
        return int(
            np.flatnonzero(
                (h.coords[:, 4] == tag) & (h.coords[:, 1] == 0) & (h.coords[:, 2] == col) & (h.coords[:, 0] == 1)
            )[0]
        )

    tip = mark(-13, 1)
    edge = mark(-36, 0)
    ids = h.ids[tip]
    np.testing.assert_array_equal(ids[[0, 3, 4, 5, 6, 7]], h.ids[edge, [1, 2, 4, 5, 6, 7]])
    y = X.copy()
    nodes = np.r_[ids[:4], h.ids[edge, [0, 3]], ids[4:]]
    assert len(np.unique(nodes)) == len(nodes)
    y[nodes] = np.array(
        [
            [0, 0, 0],
            [-0.001290776, 0.000137179, -0.000834811],
            [-0.006717221, 0.058681329, 0.024906678],
            [-0.005362053, 0.0586478, 0.025882926],
            [0.001239629, -0.000085256, 0.000795676],
            [-0.004092325, 0.05861728, 0.026908219],
            [-0.000171999, 0.001534808, 0.000635431],
            [-0.001510071, 0.002509435, 0.000188706],
            [-0.005092371, 0.061123891, 0.027297266],
            [-0.004219203, 0.060339829, 0.027613182],
        ]
    )
    mu = np.zeros(len(h.ids))
    mu[[tip, edge]] = [6.6e-6, 5.19e-5]
    np.testing.assert_array_equal(h.eligible(y)[[tip, edge]], [False, True])
    assert h.ridge_switch(y, mu) == [tip]
    assert not h.eligible(y)[tip]
    assert h._wall_ridge_ends([tip], [edge]) == {tip}
    assert not h._wall_ridge_ends([tip], [mark(-35, 0), mark(-36, 1)])
    assert not h._wall_ridge_ends([mark(-18, 1), mark(-16, 1)], [edge])
    mu[edge] = 0
    assert not h.ridge_switch(y, mu)
    h.ids[edge, -1] = g[1, 0, 0]
    assert not h._wall_ridge_ends([tip], [edge])


def test_energy_step_rejects_excessive_merit_and_counts_damped_direction(monkeypatch):
    u = np.zeros((1, 3))
    mu = np.array([0.0])

    def state(x, *, tangent=True):
        q = x[0, 0]
        if q > 1.5:
            raise FloatingPointError
        # 骨側の接触エネルギーだけが変化する。
        return SimpleNamespace(x=x, volume=np.array([[0.5, 0.1]]), pressure=np.array([[0.1, 0.0, 0.0, 0.5 - 0.1 * q]]))

    model = SimpleNamespace(evaluate=state, movable=[0], nested=False)

    def step(s, h, p, *, damping, nested, track_active):
        assert track_active and not nested
        if not damping:
            raise fold.PivotFailure
        return np.array([[2.0, 0.0, 0.0]]), np.array([0.6])

    monkeypatch.setattr(fold, "linear_step", step)
    monkeypatch.setattr(fold, "errors", lambda v, h, p: (0.4, 0.002 if v.x[0, 0] > 0.75 else 0.0008))

    def trial(ceiling):
        return fold._energy_step(model, None, state(u), mu, 0.1, 0.0005, ceiling)

    assert trial(0.4) is None
    y, p, r = trial(0.5)
    assert not u.any() and not mu.any()
    assert y[0, 0] == 0.5 and p[0] == pytest.approx(0.15)
    assert r["scale"] == 0.25 and r["damping"] == 0.003 and not r["decrease"]
    assert r["change_N_mm"] == pytest.approx(-0.05)
    model.fine_damping = True
    assert trial(0.4) is None
    assert trial(0.5)[2]["damping"] == 3e-5
    monkeypatch.setattr(fold, "errors", lambda *a: (0.4, 0.00101))
    assert trial(1.0) is None


def test_energy_predictor_still_needs_force_and_contact_convergence_within_budget(monkeypatch):
    u = np.zeros((1, 3))
    mu = np.array([0.1])

    def evaluate(x, **kw):
        return SimpleNamespace(x=x, volume=np.array([[0.5, 4.0 - x[0, 0]]]), pressure=np.zeros((1, 5)))

    model = SimpleNamespace(movable=[0], nested=False, evaluate=evaluate)
    h = object.__new__(fold.RimEdges)
    h.eligible = lambda x: np.array([True])
    h.gaps = lambda x: np.array([0.0])
    h.locked = lambda x, p, **kw: []
    monkeypatch.setattr(fold, "linear_step", lambda s, h, p, **kw: (np.array([[1.0, 0.0, 0.0]]), p))
    monkeypatch.setattr(fold, "errors", lambda s, h, p: ([1.0, 0.2, 0.4, 0.0][int(s.x[0, 0])], 0.0))

    def run(n, mode="initial"):
        trace = []
        v, p, log = fold._stage(
            model,
            h,
            u,
            mu,
            n,
            False,
            True,
            True,
            provisional=False,
            free_stations=True,
            energy_predictor=mode,
            history=trace,
        )
        return v, p, log, trace

    with pytest.raises(ValueError):
        run(4, "unchecked")
    with pytest.raises(RuntimeError, match="収束"):
        run(2)
    z, p, steps, history = run(3)
    assert z.x[0, 0] == 3 and not u.any() and p[0] == 0.1
    assert len(steps) == 3 and [r["iteration"] for r in history] == [0, 1, 2, 3]
    assert [r["energy_prediction"]["decrease"] for r in history[:-1]] == [True, False, True]
    h.gaps = lambda x: np.array([-2e-10 if x[0, 0] == 3 else 0.0])
    with pytest.raises(RuntimeError, match="収束"):
        run(3)
    h.eligible = lambda x: np.array([x[0, 0] != 3])
    with pytest.raises(RuntimeError, match="収束"):
        run(3)


def test_finite_ridge_checks_normal_cone_and_exact_separation_together():
    y = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    w = y + [3, 0, 0]
    flat = np.vstack([y, w])
    assert not fold.outside_ridge(flat, 0, 0)
    w[[1, 2], 2] = 1
    x = np.vstack([y, w])
    R = np.linalg.qr(np.random.default_rng(2342).normal(size=(3, 3)))[0]
    for points in (x, x @ R + [1.0, 37.0, -2.0]):
        for corner in range(4):
            for side in range(2):
                assert fold.outside_ridge(points, corner, side)
    with pytest.raises(ValueError):
        fold.outside_ridge(x, 4, 0)
    # 負の稜だけを対象にする。同じ座標でも自由辺、正の稜、元から無効、法線錐内、
    # 面内で重なる場合は適格性を変えない。
    n = 6
    xx = np.vstack([x, flat, w - [2.5, 0, 0]])
    h = fold.RimEdges.__new__(fold.RimEdges)
    h.coords = np.zeros((n, 5))
    h.coords[:, 4] = [-5, -4, -6, -7, -8, -5]
    h.ids = np.tile(np.arange(8), (n, 1))
    h.ids[4] += 8
    h.ids[5, 4:] += 12
    u = np.array([1, 1, 1, 0, 1, 1], bool)
    h.groups = [
        SimpleNamespace(eligible=lambda x: u.copy(), gaps=lambda x: np.array([-0.2, -0.1, 0.1, -0.1, -0.2, -0.1]))
    ]
    np.testing.assert_array_equal(h.eligible(xx), u)
    h.finite_ridges = True
    np.testing.assert_array_equal(h.eligible(xx), [0, 1, 1, 0, 1, 1])
    rec = fold.audit_ridges(h, xx, np.zeros(n))
    assert len(rec["certificates"]) == 1
    assert rec["certificates"][0]["index"] == 0
    assert rec["certificates"][0]["clearance_mm"] == pytest.approx(2)
    with pytest.raises(ValueError, match="反力"):
        fold.audit_ridges(h, xx, np.ones(n))
    with pytest.raises(ValueError, match="予測"):
        fold.audit_ridges(fold.separation_predictor(h), xx, np.zeros(n))
    with pytest.raises(ValueError):
        fold.wall_contacts(None, None, None, finite_ridges=True)


def test_transverse_contact_separates_only_strict_non_supporting_back_projection():
    za = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    u = np.array([-0.8, 0, 0.6])
    n = np.array([0.6, 0, 0.8])

    def model(gap=-3, slope=-0.2, foot=0.5, t=0.5):
        x = np.array([1, foot, 0]) + gap * n
        v = np.array([0, 0.4, 0]) + slope * n
        a = x + t * u
        b = a - u
        return np.vstack([za, a, b, b + v, a + v])

    y = model()
    R = np.linalg.qr(np.random.default_rng(823).normal(size=(3, 3)))[0]
    for xyz in (y, y @ R + [10.0, -3.0, -30.0]):
        assert fold.unsupported_edge(xyz, -4, 0) == ("wall",)
        assert fold.unsupported_edge(xyz[[0, 1, 2, 3, 7, 6, 5, 4]], -4, 1) == ("wall",)
        assert fold.unsupported_edge(xyz[[1, 0, 3, 2, 4, 5, 6, 7]], -9, 0) == ()
    assert not fold.unsupported_edge(model(gap=1), -4, 0)
    assert not fold.unsupported_edge(model(slope=0.2), -4, 0)
    assert not fold.unsupported_edge(model(foot=1.1), -4, 0)
    assert not fold.unsupported_edge(model(t=-0.1), -4, 0)
    assert not fold.unsupported_edge(np.zeros((8, 3)), -4, 0)
    # 壁の三角面の重心と双一次面の投影位置で符号が異なる場合は候補を残す。
    opposite = model(t=0.125)
    opposite[7] += 0.3 * n
    assert not fold.unsupported_edge(opposite, -4, 0)
    with pytest.raises(ValueError):
        fold.unsupported_edge(y, -10, 0)
    with pytest.raises(ValueError):
        fold.wall_contacts(None, None, None, finite_edges=True)

    h = fold.RimEdges.__new__(fold.RimEdges)
    h.coords = np.array([[0, 0, 0, 0, -4], [0, 0, 0, 0, -4]])
    h.ids = np.arange(16).reshape(2, 8)
    h.groups = [SimpleNamespace(eligible=lambda x: np.ones(2, bool), gaps=lambda x: np.array([-3.0, -0.1]))]
    z = np.vstack([y, model(gap=-0.1)])
    h.finite_ridges = True
    np.testing.assert_array_equal(h.eligible(z), [1, 1])
    rec = fold.contact_failures(h, z, np.zeros(2))
    assert rec["count"] == 2 and rec["rows"][0]["gap"] == -3
    assert rec["rows"][0]["clearance_mm"] == pytest.approx(0.4)
    h.finite_edges = True
    np.testing.assert_array_equal(h.eligible(z), [0, 1])
    audit = fold.audit_ridges(h, z, np.zeros(2))
    assert audit["old_minimum"] == -3 and audit["minimum"] == -0.1
    assert audit["certificates"][0]["unsupported"] == ["wall"]
    with pytest.raises(ValueError, match="反力"):
        fold.audit_ridges(h, z, np.array([1.0, 0.0]))


def test_shared_normal_needs_two_certified_finite_faces_and_opposite_inward_derivatives():
    # S,D,B,T と見た壁の法線は +z。共有辺は z=-2、隣を含めれば
    # z=-1 から -3 の平らな面の内部を壁の稜がかすめる候補。
    x = np.array(
        [
            [-0.5, 0.15, -1],
            [-0.5, 0.25, -2],
            [0.5, 0.25, -2],
            [0.5, 0.15, -1],
            [-0.5, 0, 0],
            [-0.5, 1, 0],
            [0.5, 1, 0],
            [0.5, 0, 0],
            [-0.5, 0.35, -3],
            [0.5, 0.35, -3],
        ]
    )
    wall = SimpleNamespace(ids=np.arange(8).reshape(1, 8), coords=np.array([[3, 0, 0, 0, -1]], float))
    t = fold.TendonEdges(x, wall)
    rows = np.flatnonzero(t.eligible(x))
    np.testing.assert_array_equal(t.coords[rows, 4], [-38, -35])
    np.testing.assert_allclose(t.gaps(x)[rows], -2.0)
    proof = fold.shared_normal(x[:8], 0, x[8:])
    assert proof["edge_coordinate"] == 0.75 and proof["ridge_coordinate"] == 0.5
    assert proof["here_mm"] == [1, 1] and proof["there_mm"] == [-1, -1]
    # 向きは節点番号に依存しない。逆順に並ぶ接着側の頂点まで検査する。
    grid = np.array([[8, 1, 0], [9, 2, 3]])
    adjacent = fold.lateral_neighbors(grid)
    assert adjacent == {(0, 1, 2, 3): (8, 9), (9, 2, 1, 8): (3, 0)}
    with pytest.raises(ValueError):
        fold.lateral_neighbors(grid * 0)
    h = fold.RimEdges.__new__(fold.RimEdges)
    h.ids, h.coords = t.ids, t.coords
    h.groups = [t]
    h.finite_edges = h.finite_ridges = True
    np.testing.assert_array_equal(h.eligible(x), t.eligible(x))
    h.shared_normals = adjacent
    assert not h.eligible(x).any()
    audit = fold.audit_ridges(h, x, np.zeros(len(t.ids)))
    assert len(audit["certificates"]) == 2
    for k in audit["certificates"]:
        assert k["clearance_mm"] > 0.9 and k["adjacent"]["ids"] == [8, 9]
    R = np.linalg.qr(np.random.default_rng(741).normal(size=(3, 3)))[0]
    y = x @ R + [1, 2, -2]
    assert fold.shared_normal(y[:8], 0, y[8:])["edge_coordinate"] == pytest.approx(0.75)
    # 隣が同じ側へ折れた場合。離隔だけでは適格性を変更しない。
    y = x.copy()
    y[8, 2] = -1.9
    assert fold.shared_normal(y[:8], 0, y[8:]) is None
    np.testing.assert_array_equal(h.eligible(y), t.eligible(y))
    # 法線錐の外でも共有辺の先の分離が保証されなければ元の検査を保つ。
    y = x.copy()
    y[8, 1] = -30
    assert fold.shared_normal(y[:8], 0, y[8:])
    np.testing.assert_array_equal(h.eligible(y), t.eligible(y))
    with pytest.raises(ValueError):
        fold.audit_ridges(h, x, np.ones(len(t.ids)))
    with pytest.raises(ValueError):
        fold.wall_contacts(None, None, None, shared_normals=True)
    with pytest.raises(ValueError):
        fold.wall_contacts(None, None, None, finite_ridges=True, finite_edges=True, shared_normals=True)


def test_transverse_finite_check_retains_a_true_intersection_and_requires_zero_force():
    def sample(gap):
        # S=(u+uv,v,.2uv) を u+v=1 に沿って横切る。投影座標の h は定数。
        # h−uv=gap+.16(t−.5)²。−3 なら全頂点を通じて x+y 方向に離れ、
        # −.01 なら t=.25,.75 に本物の交点がある。
        u0, u1 = 0.3, 0.7
        h = 0.25 + gap

        def B(t):
            return np.array([t + h, 1 - t, 0.2 * h])

        return np.array(
            [[0, 0, 0], [1, 0, 0], [2, 1, 0.2], [0, 1, 0], B(u0) + [0.1, 0, 0], B(u0), B(u1), B(u1) + [0.1, 0, 0]]
        )

    xyz = sample(-3.0)
    for y, k in ((xyz, -32), (xyz[::-1], -34)):
        proof = fold.transverse_certificate(y, k)
        assert proof["uv"] == pytest.approx((0.5, 0.5))
        assert proof["t"] == pytest.approx(0.5)
        assert proof["clearance_mm"] > 1
        assert fold.certifies_separation(y, proof["axis"], proof["clearance_mm"])
    for gap in (-0.01, 0.0, 0.01):
        assert fold.transverse_certificate(sample(gap), -32) is None
    assert fold.transverse_certificate(xyz * [1, 1, 0], -32) is None
    with pytest.raises(ValueError):
        fold.transverse_certificate(xyz, -35)
    with pytest.raises(ValueError):
        fold.wall_contacts(None, None, None, transverse_support=True)
    z = np.vstack([xyz, sample(-0.01), sample(0.01)])
    wall = SimpleNamespace(coords=np.tile([0, 0, 0, 0, -1], (3, 1)), ids=np.arange(24).reshape(3, 8))
    g = fold.Transverse(z, wall)
    h = fold.RimEdges.__new__(fold.RimEdges)
    h.ids, h.coords, h.groups = g.ids, g.coords, [g]
    h.finite_ridges = True
    np.testing.assert_array_equal(h.eligible(z), [1, 1, 1])
    np.testing.assert_allclose(h.gaps(z), [-0.6, -0.002, 0.002])
    h.transverse_support = True
    np.testing.assert_array_equal(h.eligible(z), [0, 1, 1])
    rec = fold.audit_ridges(h, z, np.zeros(3))
    assert rec["old_minimum"] == pytest.approx(-0.6)
    assert rec["minimum"] == pytest.approx(-0.002)
    assert len(rec["certificates"]) == 1
    cert = rec["certificates"][0]
    assert cert["index"] == 0
    assert cert["transverse"]["t"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="反力"):
        fold.audit_ridges(h, z, np.array([1.0e-14, 0.0, 0.0]))


def test_common_wall_maps_old_reactions_across_two_ridge_ranges():
    X, g, m = grid_pair()
    opt = dict(bonded_columns=1, tendon_edges=True, fan_ridges=True, transverse=True, side_edges=True)
    a = fold.wall_contacts(X, g, m, **opt, tangent_screen=True)
    b = fold.wall_contacts(X, g, m, **opt, ridge_wall=True)
    ids = fold.wall_indices(a, b)
    np.testing.assert_array_equal(ids[: a.offset], np.arange(a.offset))
    np.testing.assert_array_equal(ids[a.offset :], np.arange(len(a.bonded.ids)) + b.offset)
    np.testing.assert_array_equal(fold.wall_indices(b, b), np.arange(len(b.ids)))
    rng = np.random.default_rng(345)
    y = X + rng.normal(0, 0.02, X.shape)
    mu = rng.uniform(0.0, 1.0, len(a.ids)) * a.eligible(y)
    nu = np.zeros(len(b.ids))
    nu[ids] = mu
    np.testing.assert_allclose(a.resultants(y, mu), b.resultants(y, nu), atol=1e-13)
    with pytest.raises(ValueError):
        fold.wall_indices(b, a)
    with pytest.raises(ValueError):
        fold.wall_indices(a, b.bonded)
    b.ids[0, 0] += 1
    with pytest.raises(ValueError):
        fold.wall_indices(a, b)


@pytest.mark.parametrize("side", [0, 1])
def test_bonded_fan_recovers_reversed_wall_only_with_both_neighboring_supports(side):
    # Q → 中心は x 軸、共有する壁の厚さ辺は y に平行。共通垂線は z。
    gap = -1.65e-6
    x = np.array(
        [
            [1, -1, -0.1],
            [2, 0, 0.2],
            [1, 1, -0.1],
            [0, 0, 0],
            [0.2, -0.2, 0.1 + gap],
            [0.2, 0.2, 0.1 + gap],
            [0.5, 0.2, gap],
            [0.5, -0.2, gap],
            [0.8, -0.2, 0.1 + gap],
            [0.8, 0.2, 0.1 + gap],
        ]
    )
    grid = np.array([[5, 6, 9], [4, 7, 8]])[:, :, None]
    seq = [4, 5, 6, 7] if side else [7, 6, 9, 8]
    e = fold.EdgePairs(SimpleNamespace(ids=np.array([[0, 1, 2, 3, *seq]]), coords=np.array([[1, 1 - side, 0, 0, -1]])))
    k = 8 + side
    assert e.coords[k, 4] == -8 and e.coords[k, 3] == side
    assert e.gaps(x)[k] == pytest.approx(gap)
    assert not e.eligible(x)[k]
    e.bonded_fan(grid)
    assert e.eligible(x)[k] and k in e.added
    np.testing.assert_allclose(e.uv[k], [0.5, 0.5])
    grad = e.gradients(x)[k]
    np.testing.assert_allclose(grad.sum(0), 0, atol=1e-14)
    np.testing.assert_allclose(np.cross(x[e.ids[k]], grad).sum(0), 0, atol=1e-14)
    w = np.random.default_rng(314).normal(0, 0.028, x.shape)
    d = 1.0e-5
    assert (e.gaps(x + d * w)[k] - e.gaps(x - d * w)[k]) / (2 * d) == pytest.approx(
        (w[e.ids[k]] * grad).sum(), abs=1.0e-10
    )
    # 変更するのは他方の幅区画だけ。手前の8頂点が同じでも再判定する。
    assert e.eligible(x)[k]
    y = x.copy()
    y[8 if side else 4, 2] = -0.1
    assert not e.eligible(y)[k]
    assert e.eligible(x)[k]
    y = x.copy()
    y[[0, 1], 2] = [0.05, 0.05]
    assert not e.eligible(y)[k]
    with pytest.raises(ValueError):
        e.bonded_fan(grid[::-1])
    with pytest.raises(ValueError):
        fold.wall_contacts(None, None, None, bonded_fan=True)
    X, g, m = grid_pair()
    h = fold.wall_contacts(X, g, m, bonded_columns=1, bonded_fan=True, fan_ridges=True)
    assert h.bonded_fan and h.bonded.edges.neighbors is not None and h.free.edges.neighbors is None
    assert np.min(h.gaps(X)[h.eligible(X)], initial=0) >= -1.0e-13


def test_wall_reaction_is_only_applied_to_measured_copy_and_recheck_stays_balanced():
    import runpy
    from pathlib import Path

    read = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-fold.py"))["measured_state"]
    tendon = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    side = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    wall = tendon + side
    hinge = SimpleNamespace(
        resultants=lambda x, mu: (tendon, side),
        gaps=lambda x: np.zeros(1),
        eligible=lambda x: np.ones(1, dtype=bool),
        locked=lambda x, mu: False,
    )

    class State(SimpleNamespace):
        @property
        def residual(self):
            return self.internal.ravel()

    source = State(x=np.zeros_like(wall), free=np.arange(2), internal=-wall, tendon=-tendon)
    mu = np.array([1.0])
    original = fold.check_prediction(hinge, source, mu)
    assert original["force_N"] == 0
    for _ in range(2):
        output = read(source, tendon, side)
        assert not hasattr(source, "wall")
        assert np.array_equal(output.wall, side)
        assert not output.internal.any() and not output.tendon.any()
        np.testing.assert_array_equal(source.internal, -wall)
        np.testing.assert_array_equal(source.tendon, -tendon)
        assert fold.check_prediction(hinge, source, mu) == original


def test_width_transition_requires_shared_finite_edges_and_an_admissible_neighbor():
    ids = np.array([np.arange(8), [0, 1, 2, 3, 5, 8, 9, 6], [0, 1, 2, 3, 4, 5, 6, 7]])
    crossing = SimpleNamespace(ids=ids[:2], use=np.array([True, True]), uv=np.full((2, 2), 0.5))
    h = SimpleNamespace(
        ids=ids,
        coords=np.array([[0, 0, 0, 0, t] for t in (-39, -39, -38)]),
        eligible=lambda x: np.array([False, True, True]),
        gaps=lambda x: np.array([0.001, -0.001, 0.001]),
        width_start=0,
        crossings=crossing,
    )
    mu = np.array([0.013, 0.0, 0.0])

    def forecast():
        return fold.width_bridges(h, None, mu)[0]

    assert forecast()["retain"] and forecast()["adjacent"] == [1]
    ids[1, 1] = 8
    assert not forecast()["retain"]
    ids[1, 1] = 1
    ids[1, 4] = 0
    assert not forecast()["retain"]
    mu[2] = 0.02
    assert forecast()["retain"] and forecast()["adjacent"] == [2]
    crossing.use[0] = False
    assert not forecast()["retain"]
    mu[0] = 0.0
    assert not fold.width_bridges(h, None, mu)


def test_width_predictor_keeps_contact_residual_and_iteration_checks(monkeypatch):
    model = SimpleNamespace(nested=False, movable=[0], evaluate=lambda x: SimpleNamespace(x=x))
    state = SimpleNamespace(x=np.zeros((1, 3)))
    h = SimpleNamespace(eligible=lambda x: np.array([x[0, 0] >= 2.0, True]))

    def linear(z, hinge, mu, *, nested, track_active, retain):
        assert retain == [0] and track_active
        return np.array([[1.0, 0.0, 0.0]]), np.array([0.02, 0.03])

    monkeypatch.setattr(fold, "linear_step", linear)
    monkeypatch.setattr(fold, "width_bridges", lambda *a: [dict(index=0, retain=True), dict(index=1, retain=False)])
    monkeypatch.setattr(fold, "errors", lambda *a: (0.0, 0.005))
    mu = np.array([0.02, 0.03])
    assert fold._ridge_step(model, h, state, mu, (1.0, 0.001), 1, width=True) is None
    y, p, steps = fold._ridge_step(model, h, state, mu, (1.0, 0.001), 2, width=True)
    assert len(steps) == 2 and h.eligible(y)[p > 0].all()
    monkeypatch.setattr(fold, "errors", lambda *a: (2.0, 0.005))
    assert fold._ridge_step(model, h, state, mu, (1.0, 0.001), 2, width=True) is None

    def undefined(trial, *_):
        if trial.x[0, 0] == 2.0:
            raise FloatingPointError("undefined projection")
        return 0.0, 0.005

    monkeypatch.setattr(fold, "errors", undefined)
    audit = {}
    assert fold._ridge_step(model, h, state, mu, (1.0, 0.001), 3, width=True, report=audit) is None
    assert audit["rejected_ridge_trial"] == dict(step=2, reason="undefined projection")
    assert not state.x.any() and mu.tolist() == [0.02, 0.03]


def test_repeated_contact_switch_requires_all_eligible_and_counts_trial_steps(monkeypatch):
    x = np.zeros((1, 3))
    initial = SimpleNamespace(x=x)
    model = SimpleNamespace(nested=True, movable=[0], evaluate=lambda y: SimpleNamespace(x=y))
    h = object.__new__(fold.RimEdges)
    h.gaps = lambda y: np.zeros(2)
    h.eligible = lambda y: (
        np.array([True, True])
        if y[0, 0] >= 3
        else np.array([False, True])
        if y[0, 0] % 2 == 0
        else np.array([True, False])
    )

    def errors(state, hinge, mu):
        return (0.0, 0.0) if state.x[0, 0] >= 3 else (0.0, 0.25)

    calls = []

    def direction(state, hinge, mu, *, nested, track_active, retain):
        assert track_active and nested
        calls.append(retain)
        return np.array([[1.0, 0.0, 0.0]]), mu.copy()

    monkeypatch.setattr(fold, "errors", errors)
    monkeypatch.setattr(fold, "cone_candidates", lambda *args: [0])
    monkeypatch.setattr(fold, "linear_step", direction)
    mu = np.full(2, 0.25)
    with pytest.raises(RuntimeError):
        fold.switching_step(model, h, initial, mu, 2)
    assert calls == [[], []]
    calls.clear()
    state, loads, history = fold.switching_step(model, h, initial, mu, 3)
    assert h.eligible(state.x)[loads > 0].all()
    assert calls == [[], [], [0]] and len(history) == 3
    assert not x.any() and np.all(loads == mu)
    with pytest.raises(ValueError):
        fold.switching_step(model, h, initial, mu, 33)
    monkeypatch.setattr(fold, "errors", lambda *a: (0.0, 0.25) if a[0].x[0, 0] < 3 else (1.0, 0.0))
    with pytest.raises(RuntimeError):
        fold.switching_step(model, h, initial, mu, 3)


def vertex_face():
    # 支持層の外向きは +z。C のみが壁の内部に当たり、長手と幅の両方の端で最小。
    grid = np.arange(12).reshape(2, 2, 3)
    x = np.zeros((16, 3))
    x[:12, 2] = 0.24
    x[[2, 1, 4, 5]] = [[1.3, -0.8, 0.13], [0.46, -0.7, 0.23], [0.475, 0.186, -0.03], [1.3, 0.2, 0.14]]
    x[12:] = [[0, 1, 0], [1, 1, 0.05], [1, 0, 0], [0, 0, 0]]
    wall = SimpleNamespace(ids=np.array([[2, 1, 4, 5, 12, 13, 14, 15]]), coords=np.array([[1.0, 0, 0, 0, -1]]))
    return x, grid, fold.TendonVertices(x, grid, wall)


@pytest.mark.parametrize("k", [5, 6])
def test_tendon_vertex_reverses_wall_normal_and_preserves_work(k):
    x, grid, vertex = vertex_face()
    assert np.flatnonzero(vertex.eligible(x)).tolist() == [5, 6]
    assert vertex.gaps(x)[k] < -0.029
    assert vertex.projection(x, k) == (1.0, 1.0)
    u, v = vertex.wall_coordinates(x, k)
    assert u == pytest.approx(0.475, abs=0.002)
    assert v == pytest.approx(0.814, abs=0.002)
    d = np.random.default_rng(543).normal(0, 0.4, x.shape)
    e = 1.0e-6
    grad = vertex.gradients(x)[k]
    nodes = vertex.ids[k]
    assert np.linalg.norm(grad.sum(0)) < 1.0e-14
    assert np.linalg.norm(np.cross(x[nodes], grad).sum(0)) < 1.0e-14
    assert grad[2, 2] > 0.99
    dg = (vertex.gaps(x + e * d)[k] - vertex.gaps(x - e * d)[k]) / (2 * e)
    assert dg == pytest.approx(np.sum(grad * d[nodes]), abs=1.0e-9)
    H = vertex.hessian(x, k)
    np.testing.assert_allclose(H, H.T, atol=1.0e-13)
    num = (vertex.gradients(x + e * d)[k] - vertex.gradients(x - e * d)[k]) / (2 * e)
    np.testing.assert_allclose(H @ d[nodes].ravel(), num.ravel(), atol=2.0e-9, rtol=1.0e-8)
    loads = np.zeros(10)
    loads[k] = 0.003
    a, b = vertex.resultants(x, loads)
    np.testing.assert_allclose((a + b).sum(0), 0, atol=1.0e-14)
    assert np.linalg.norm(a[4]) == pytest.approx(0.003)
    # 既存の候補の8頂点を変えず、隣接する面がさらに壁側に出る場合。
    y = x.copy()
    y[grid[0, 1, 0], 2] = -0.24
    assert not vertex.eligible(y)[k]
    assert vertex.eligible(x)[k]
    z = x.copy()
    z[4, 2] = 0.1
    assert vertex.gaps(z)[k] > 0
    assert not vertex.eligible(z + np.array([1.0, 1.0, 0.0]))[0]


def test_reverse_vertex_projection_excludes_unreachable_normal_and_fails_closed_for_saddle():
    from fingersim.fem.pip import vertex_projection

    flat = np.array([[[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]])
    near = np.array([[[0.5, 0.5, 2.1]]])
    point = np.array([[0.5, 0.5, 2.0]])
    vertex_projection.verify(flat, point, near, np.array([True]))
    vertex_projection.verify(flat, point + np.array([[1.0, 0, 0]]), near, np.array([False]))
    vertex_projection.verify(flat, point, near - 1, np.array([False]))
    saddle = flat.copy()
    saddle[0, :, 2] = [0.5, -0.5, 0.5, -0.5]
    with pytest.raises(FloatingPointError, match="垂線"):
        vertex_projection.verify(saddle, point, near, np.array([False]))


@pytest.mark.parametrize("ridges", [True, False])
def test_extra_free_vertices_keep_contact_indices_and_forces_on_both_sides(ridges):
    X, g, m = grid_pair()
    opt = dict(
        bonded_columns=1, tendon_edges=True, fan_ridges=True, transverse=True, side_edges=True, ridge_wall=ridges
    )
    h = fold.wall_contacts(X, g, m, **opt)
    k = fold.wall_contacts(X, g, m, **opt, tendon_vertices=True)
    a = fold.wall_indices(h, k)
    assert k.free.vertex_start == len(h.free.ids)
    assert len(k.bonded.ids) == len(h.bonded.ids)
    assert len(k.ids) == len(h.ids) + 40
    np.testing.assert_array_equal(k.ids[a], h.ids)
    np.testing.assert_array_equal(k.eligible(X)[a], h.eligible(X))
    z = np.arange(len(a)) * 0.001 * h.eligible(X)
    nu = np.zeros(len(k.ids))
    nu[a] = z
    np.testing.assert_allclose(k.resultants(X, nu), h.resultants(X, z), atol=1e-13)
    here = k.free.vertex_start + 1
    assert k.free.projection(X, here) == (1.0, 0.0)
    np.testing.assert_allclose(k.hessian(X, here), k.free.vertices.hessian(X, 1))
    with pytest.raises(ValueError):
        fold.wall_indices(k, h)
    with pytest.raises(ValueError):
        fold.RimEdges(X, g, m, tendon_vertices=True)


def test_reciprocal_node_diagnostic_includes_unloaded_points_and_projection():
    import runpy
    from pathlib import Path

    check = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-vertices.py"))
    x, grid, vertex = vertex_face()
    geom = SimpleNamespace(grid=grid)
    row = check["vertex_row"](vertex, x)
    for surface in ("hex", "fan"):
        assert row[surface + "_count"] == row[surface + "_penetrating"] == 1
        assert row[surface + "_min_mm"] < -0.029
        assert row[surface + "_node"] == 4
    loads = np.zeros(len(vertex.ids))
    rows = check["point_check"](vertex, geom, x, loads, [5, 6])
    for r, surface in zip(rows, ("hex", "fan"), strict=True):
        assert r["gap_mm"] == row[surface + "_min_mm"]
        assert r["vertex"] == 4
        assert (r["layer"], r["width"], r["column"]) == (0, 1, 1)
        assert r["active_geometry"] and r["load_N"] == 0.0
        assert r["wall_u"] == pytest.approx(0.475, abs=0.002)
        assert r["wall_v"] == pytest.approx(0.814, abs=0.002)
    loads[0] = 0.002
    with pytest.raises(ValueError, match="無効な射影"):
        check["point_check"](vertex, geom, x, loads, [0])
    y = x.copy()
    y[grid[0, 1, 0], 2] = -0.24
    missing = check["vertex_row"](vertex, y)
    for surface in ("hex", "fan"):
        assert missing[surface + "_count"] == missing[surface + "_penetrating"] == 0
        assert missing[surface + "_min_mm"] is missing[surface + "_node"] is None


def test_reciprocal_endpoint_and_moving_minimum_are_on_one_finite_wall_face():
    x, grid, vertex = vertex_face()
    # 支持層の壁 z=0.05xy。節点 4 から 3 までの辺に沿って
    # 鉛直離隔は 0.0018(t-0.4)^2-0.00015、内点に極小を持つ。
    x[4] = [0.475, 0.186, 0.05 * 0.475 * 0.186 + 0.000138]
    x[3] = [0.775, 0.066, x[4, 2] - 0.00006 - 0.00144]
    x[[0, 6]] = x[[4, 3]] + [0.0, 0.8, 0.25]
    ids = np.array([[15, 14, 13, 12, 0, 4, 3, 6]])
    edge = fold.Transverse(x, SimpleNamespace(ids=ids, coords=np.array([[1.0, 0, 0, 0, -1]])))
    model = SimpleNamespace(
        ids=np.vstack([ids[:, ::-1], vertex.ids]),
        vertex_start=1,
        tendon_start=0,
        vertices=vertex,
        tendon_edges=SimpleNamespace(surface=edge),
        eligible=lambda y: np.r_[edge.eligible(y), vertex.eligible(y)],
        gaps=lambda y: np.r_[edge.gaps(y), vertex.gaps(y)],
    )
    assert edge.eligible(x)[0] and edge.gaps(x)[0] < 0
    assert not vertex.eligible(x)[5] and vertex.surface.eligible(x)[5]
    mu = np.zeros(len(model.ids))
    mu[6] = 0.002
    saved = mu.copy()
    (u,) = fold.vertex_bridges(model, x, mu)
    assert u["index"] == 6 and u["neighbor"] == 0 and u["node"] == 4 and u["toward"] == 3
    assert u["slope_mm"] < 0 and u["fraction"] == pytest.approx(0.4)
    np.testing.assert_array_equal(mu, saved)
    model.ids[0, 4] = 10
    assert fold.vertex_bridges(model, x, mu) == []
    model.ids[0, 4] = 12
    assert not fold.vertex_bridges(model, x + np.array([0.0, 0.0, 2.0]) * (np.arange(len(x)) < 12)[:, None], mu)
    mu[:] = 0
    assert not fold.vertex_bridges(model, x, mu)
    mu[7] = 0.002
    assert not fold.vertex_bridges(model, x, mu)


@pytest.mark.parametrize("side", [0, 1])
def test_lateral_edge_common_normal_checks_both_solid_sides_and_tangent(side):
    grid = np.arange(12).reshape(2, 2, 3)
    mount = np.array([[[13, 17], [14, 18]], [[12, 16], [15, 19]]])
    x = np.zeros((20, 3))
    x[[2, 1, 4, 5]] = [[0, -1, -0.12], [1, -1, -0.06], [1, 0, 0], [0, 0, 0]]
    x[12:16] = [[1, -0.4, 0.1], [1, 0.6, 0.12], [0.3, 0.6, -0.02], [0.3, -0.4, -0.02]]
    x[6:12] = x[:6] - [0, 0, 1]
    x[16:] = x[12:16] + [0, 0, 1]
    ids = np.array([[2, 1, 4, 5, 12, 13, 14, 15]])
    if side == 0:
        ids = ids[:, [3, 2, 1, 0, 7, 6, 5, 4]]
        x[:, 1] *= -1
        mount = mount[:, ::-1]
        grid = grid[:, ::-1]
    wall = SimpleNamespace(ids=ids, coords=np.array([[1.0, 0, 0, 0, -1]]))
    edge = fold.LateralPairs(x, grid, mount, wall)
    assert len(edge.ids) == 2
    assert np.flatnonzero(edge.eligible(x)).tolist() == [side]
    assert edge.gaps(x)[side] == pytest.approx(-0.02)
    assert edge.projection(x, side) == pytest.approx((0.3, side))
    assert edge.uv[side] == pytest.approx((0.3, 0.4))
    grad = edge.gradients(x)[side]
    assert np.linalg.norm(grad.sum(0)) < 1e-14
    assert np.linalg.norm(np.cross(x[ids[0]], grad).sum(0)) < 1e-14
    assert grad[2 if side else 1, 2] == pytest.approx(-0.3)
    d = np.random.default_rng(572).normal(0, 0.1, x.shape)
    e = 1e-6
    dg = (edge.gaps(x + e * d)[side] - edge.gaps(x - e * d)[side]) / (2 * e)
    assert dg == pytest.approx((grad * d[ids[0]]).sum(), abs=1e-10)
    delta = (edge.gradients(x + e * d)[side] - edge.gradients(x - e * d)[side]) / (2 * e)
    np.testing.assert_allclose(edge.hessian(x, side) @ d[ids[0]].ravel(), delta.ravel(), atol=2e-9)
    # 他方の二面が変化しても8節点の位置だけで有効判定を再利用しない。
    for nodes, height in (([10, 11], 0.4), ([18, 19], -0.6), ([2, 1], 0.3), ([12, 13], -0.3)):
        y = x.copy()
        y[nodes, 2] = height
        assert not edge.eligible(y)[side]
        assert edge.eligible(x)[side]
    y = x.copy()
    y[14:16, 0] = 1
    assert not edge.eligible(y)[side]
    import runpy
    from pathlib import Path

    check = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-vertices.py"))
    assert check["edge_row"](edge, x)["lateral_penetrating"] == 1
    z = x.copy()
    z[14:16, 2] = 0
    load = np.eye(2)[side] * 0.073
    assert check["edge_row"](edge, z)["lateral_penetrating"] == 0
    args = edge, x, z, 0 * load, load, 1, 1
    results, audit = check["compare_edges"](*args, dict(hex_bound_side=0, hex_bound_face=0))
    assert [r["gap_mm"] for r in results] == pytest.approx([-0.02, 0.0])
    assert [r["tendon_start"] for r in results] == [5, 5]
    assert results[0]["wall_r"] == pytest.approx(0.4)
    assert audit["new_load_N"] == pytest.approx(0.073)
    assert audit["moment_error_N_mm"] < 1e-12
    with pytest.raises(ValueError, match="検査箇所"):
        check["compare_edges"](*args, dict(hex_bound_side=0, hex_bound_face=1))
    with pytest.raises(ValueError, match="辺の外"):
        check["edge_check"](edge, y, load, [side], 1, 1)


def test_lateral_pair_omits_shared_node_and_keeps_free_bonded_indices():
    X, g, m = grid_pair()
    opt = dict(
        bonded_columns=1,
        tendon_edges=True,
        fan_ridges=True,
        transverse=True,
        side_edges=True,
        ridge_wall=True,
        tendon_vertices=True,
    )
    a = fold.wall_contacts(X, g, m, **opt)
    b = fold.wall_contacts(X, g, m, **opt, lateral_edges=True)
    ix = fold.wall_indices(a, b)
    assert b.offset == a.offset + 2
    assert b.free.lateral_start == a.offset and not hasattr(b.bonded, "lateral")
    assert b.free.lateral.coords.tolist() == [[0, 0, 1, 0, -65], [0, 1, 1, 1, -65]]
    np.testing.assert_array_equal(b.eligible(X)[ix], a.eligible(X))
    for i in range(2):
        k = b.free.lateral_start + i
        np.testing.assert_allclose(b.hessian(X, k), b.free.lateral.hessian(X, i))
        assert b.free.projection(X, k) == b.free.lateral.projection(X, i)
    with pytest.raises(ValueError, match="節点探索"):
        fold.RimEdges(X, g, m, lateral_edges=True)


def test_edge_comparison_needs_checked_endpoints_and_preserves_standalone_audit():
    import itertools
    import runpy
    from pathlib import Path

    check = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-vertices.py"))
    for args in itertools.product((None, Path("case")), repeat=4):
        d, b, v, r = args
        if d and r and (b or v):
            assert check["paired"](*args)
        elif not any(args):
            assert not check["paired"](*args)
        else:
            with pytest.raises(ValueError, match="厚さ格子"):
                check["paired"](*args)


def test_switching_inside_an_increment_preserves_the_budget_and_rechecks_result(monkeypatch):
    h = object.__new__(fold.RimEdges)
    h.gaps = lambda x: np.zeros(2)
    h.eligible = lambda x: np.ones(2, dtype=bool)
    h.locked = lambda x, mu, **kw: []
    steps = []

    def value(x, tangent=True):
        return SimpleNamespace(x=x)

    model = SimpleNamespace(movable=[0], evaluate=value, nested=False)
    monkeypatch.setattr(fold, "errors", lambda st, *args: (0.0 if st.x[0, 0] == 3.0 else 1.0, 0.0))
    monkeypatch.setattr(fold, "_correct", lambda st, h, mu, *args: (np.ones((1, 3)), mu.copy()))

    def switch(m, hinge, st, mu, left, *, verbose):
        steps.append(left)
        return value(st.x + 3), mu.copy(), [(1.0, 0.0, 1.0)] * 3

    monkeypatch.setattr(fold, "switching_step", switch)

    def trial(n, **kw):
        return fold._stage(
            model, h, np.zeros((1, 3)), np.array([0.1, 0.0]), n, False, True, True, switch_stalls=True, **kw
        )

    st, mu, info = trial(3, provisional=False)
    assert steps == [3] and len(info) == 3 and st.x[0, 0] == 3
    assert mu.tolist() == [0.1, 0.0]
    with pytest.raises(RuntimeError, match="反復数"):
        trial(2, provisional=False)
    with pytest.raises(ValueError, match="交代"):
        trial(3, provisional=True)
    # 予測で返した反力が最後に不適格になっても受理しない。
    h.eligible = lambda x: np.array([x[0, 0] != 3.0, True])
    with pytest.raises(RuntimeError, match="収束しません"):
        trial(3, provisional=False)
