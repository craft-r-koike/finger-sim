"""切り出し立体のエネルギー、残差、接線、物質座標と端の変位。"""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip.constitutive import response

pytest.importorskip("scipy")
strip = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-strip.py"))


def sample():
    z, y, x = np.meshgrid([0.0, 0.1, 0.2], [0.0, 0.8, 1.0], [0.0, 0.4, 0.9, 1.0], indexing="ij")
    grid = np.stack([x, y, z], -1)
    # 傾斜させても一つの三角形の内側に収める。
    target = np.array([[[-2.0, -2.0, 0.0], [6.0, -2.0, 0.0], [-2.0, 6.0, 0.0]]])
    return grid, target


def test_subdivision_is_nested_with_free_blocks_in_separator_order():
    grid, tri = sample()
    grid[..., 1] += grid[..., 0] * grid[..., 2] * 0.1
    grid[..., 2] += 0.05 * grid[..., 1] * grid[..., 0]
    a = strip["Patch"](grid, tri)
    b = strip["Patch"](grid, tri, (2, 4, 2))
    np.testing.assert_array_equal(b.X.reshape(b.shape)[::2, ::4, ::2], grid)
    np.testing.assert_array_equal(b.axis, a.axis[b.parent])
    np.testing.assert_array_equal(b.stiffness, a.stiffness[b.parent_surface])
    np.testing.assert_allclose(np.bincount(b.parent, weights=b.dv.sum(1)), a.dv.sum(1), atol=2e-14)
    np.testing.assert_array_equal(np.sort(strip["separator_order"](b.grid[:, :, 1:-1])), b.movable)
    with pytest.raises(ValueError, match="細分"):
        strip["refine"](grid, (1, 3, 1))


def test_constitutive_and_residual_as_energy_gradient():
    grid, tri = sample()
    tri[..., 2] -= 0.3
    m = strip["Patch"](grid, tri)
    F = np.array([[1.059, 0.01, 0.03], [0.04, 1.03, 0.02], [0.01, 0.02, 0.93]])
    x = m.X @ F.T + np.array([1.5, 0.6, 1.0])
    s = m.evaluate(x)
    assert not s.contact.any()
    S, W = response(np.broadcast_to(F, (len(m.cells), 8, 3, 3)), m.axis, 6, 0.3, 144)
    np.testing.assert_allclose(s.volume[:, 1], (W * m.dv).sum(1), rtol=1e-11)
    # 均一な伸びに対応する断面力。Cauchy 応力を第 1 Piola 応力へ戻す。
    P = S[0, 0] @ np.linalg.inv(F).T * np.linalg.det(F)
    np.testing.assert_allclose(s.internal[m.grid[:, :, -1]].sum((0, 1)), P[:, 0] * 0.2, atol=1e-12)
    u = np.random.default_rng(197).normal(size=x.shape)

    def diff(h):
        return m.evaluate(x + h * u, tangent=False).volume[:, 1].sum()

    h = 1e-7
    assert (diff(h) - diff(-h)) / (2 * h) == pytest.approx(np.sum(u * s.internal), rel=1e-7)


def test_surface_load_and_contact_tangent_on_oblique_triangle():
    grid, tri = sample()
    tri[..., 2] = 0.01 + tri[..., 0] * 0.003
    m = strip["Patch"](grid, tri)
    s = m.evaluate(m.X)
    k = 21 * 6 / 0.2
    np.testing.assert_allclose(m.stiffness, k)
    np.testing.assert_allclose(s.contact.sum(0), [0, 0, -k * 0.0115], atol=1e-11)
    assert s.pressure[:, 0].sum() == pytest.approx(1.0)
    # 小さな非一様変形で主面法線と現在面積の変化を含む接線を検査する。
    rng = np.random.default_rng(42)
    x = m.X + rng.normal(scale=0.0001, size=m.X.shape)
    u = np.zeros_like(x)
    u[m.movable] = rng.normal(size=(len(m.movable), 3))
    state = m.evaluate(x)
    h = 1.0e-7
    derivative = (m.evaluate(x + h * u, tangent=False).residual - m.evaluate(x - h * u, tangent=False).residual) / (
        2 * h
    )
    np.testing.assert_allclose(state.tangent @ u[m.movable].ravel(), derivative, rtol=1e-7, atol=2e-7)
    assert np.linalg.norm((state.tangent - state.tangent.T).data) > 1.0e-4


def test_equilibrated_residual_and_boundary_are_rotation_invariant():
    grid, tri = sample()
    tri[..., 2] = 0.0005
    m = strip["Patch"](grid, tri)
    s, path = m.solve(m.X, 1.0)
    assert s.error < 1e-9 and path
    np.testing.assert_array_equal(s.x[m.grid[:, :, [0, -1]]], m.X[m.grid[:, :, [0, -1]]])
    Q = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
    v = np.array([1.2, -3.0, 0.8])
    m2 = strip["Patch"](grid @ Q + v, tri @ Q + v)
    s2, _ = m2.solve(m2.X, 1.0)
    np.testing.assert_allclose(s.x @ Q + v, s2.x, atol=3e-11, rtol=0)
    np.testing.assert_allclose(s.pressure, s2.pressure, atol=3e-11, rtol=0)
    x = m.X.copy()
    x[:, 2] *= -1
    with pytest.raises(FloatingPointError, match="体積比"):
        m.evaluate(x)


mixed = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-weighted.py"))


def test_weighted_projection_area_force_and_complementarity_are_distinct():
    grid, tri = sample()
    # y 次元は 1 mm。左半分が離隔し、右半分が同じだけ食い込む傾斜面。
    tri[..., 2] = 0.02 * (tri[..., 0] - 0.5)
    m = mixed["Weak"](grid, tri)
    s = m.evaluate_mixed(m.X, np.full(m.count, 2.0), 200)
    M = s.measures.sum(0)
    assert M[0] == pytest.approx(1.0)
    assert M[1] == pytest.approx(2.0)
    assert M[4] == pytest.approx(0.01)
    assert M[5] == pytest.approx(1.0)
    assert s.area @ s.gap == pytest.approx(0.0, abs=1e-12)
    # 全体で隙間の正負が相殺されても解ではない。
    assert not s.settled
    np.testing.assert_allclose(s.body.contact.sum(0), [0, 0, -2], atol=1.0e-11)
    assert np.all(s.area > 0)
    assert not s.uncovered.any()


def test_weighted_linearization_all_coupling_blocks():
    grid, tri = sample()
    tri[..., 2] = 0.011 + 0.005 * tri[..., 0]
    m = mixed["Weak"](grid, tri)
    rng = np.random.default_rng(361)
    x = m.X + rng.normal(scale=0.001, size=m.X.shape)
    p = rng.uniform(0.4, 2, m.count)
    u = np.zeros_like(x)
    u[m.movable] = rng.normal(size=(len(m.movable), 3))
    dp = rng.normal(size=m.count)
    s = m.evaluate_mixed(x, p, 200)

    def value(a):
        t = m.evaluate_mixed(x + a * u, p + a * dp, 200, tangent=False)
        return np.r_[t.body.residual, t.area * t.gap]

    eps = 1e-7
    actual = (value(eps) - value(-eps)) / (2 * eps)
    y = u[m.movable].ravel()
    expected = np.r_[s.body.tangent @ y + s.normal @ dp, s.grad @ y]
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-7)


def test_zero_load_no_weak_constraint_activated_without_contact():
    grid, tri = sample()
    tri[..., 2] -= 0.2
    m = mixed["Weak"](grid, tri)
    y = m.X.copy()
    y[m.movable] += 1.0e-5
    state, path = m.mixed_solve(y, 200)
    assert path and state.settled and not state.active.any()
    np.testing.assert_allclose(state.body.x, m.X, atol=5.0e-10)
    assert not state.measures.any()


def test_strip_split_keeps_interaction_out_of_sum():
    tools = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "summarize-pip-strip.py"))
    r = tools["contributions"](1.0, 0.7, 1.2, 0.8)
    assert r["width_MPa"] == pytest.approx(0.15)
    assert r["length_MPa"] == pytest.approx(-0.35)
    assert r["interaction_MPa"] == pytest.approx(-0.10)
    assert r["width_MPa"] + r["length_MPa"] == pytest.approx(-0.2)


def test_nonzero_contact_satisfies_weighted_kkt_and_release_under_two_pivot_rules():
    _, tri = sample()
    z, y, x = np.meshgrid([0.0, 0.1, 0.2], np.linspace(0, 1, 5), np.linspace(0, 1, 13), indexing="ij")
    X = np.stack([x, y, z + 0.05 * (x - 0.5) ** 2 - 0.002], -1)
    states = []
    for pivot, c in [(True, 100), (False, 200), (False, 400)]:
        t = mixed["Weak"](X, tri, full_pivot=pivot)
        s, _ = t.mixed_solve(t.X, c)
        assert s.settled and s.active.sum() == X.shape[1]
        assert s.traction.max() > 0.01
        assert np.max(abs(s.gap[s.active])) < 1e-9
        assert np.all(s.gap[~s.active] <= 0)
        assert abs((s.area * s.traction) @ s.gap) < 1e-10
        assert s.measures[:, 4].sum() > 0.0
        assert s.measures[:, 1].sum() == pytest.approx(s.area @ s.traction, abs=1e-11)
        np.testing.assert_array_equal(s.body.x[t.grid[:, :, [0, -1]]], X[:, :, [0, -1]])
        states.append(s)
    for s in states[1:]:
        np.testing.assert_allclose(s.traction, states[0].traction, atol=1e-8)
        np.testing.assert_allclose(s.body.x, states[0].body.x, atol=1e-8)
    released, _ = t.mixed_solve(t.X + [0, 0, 0.3], 200, p0=states[-1].traction)
    assert released.settled and not released.active.any()


def test_weighted_summary_rejects_a_corrupt_pressure_record():
    summary = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "summarize-pip-weighted.py"))
    model = summary["Model"](1, 1, 1, 1, 4, 200)
    state = dict(
        traction=np.array([1.0, 0, 0, 0]),
        gap=np.array([1e-4, 0, 0, 0]),
        area=np.full(4, 0.25),
        measures=np.ones((1, 8)),
    )
    state["measures"][0, 6] = 0.0
    with pytest.raises(ValueError, match="相補性"):
        summary["audit_step"](model, {}, state, (2, 2, 2))
    state["gap"][0] = 0
    state["traction"][0] = -1.0
    with pytest.raises(ValueError, match="節点圧力"):
        summary["audit_step"](model, {}, state, (2, 2, 2))


tools_dir = Path(__file__).parents[1] / "tools"
rim = runpy.run_path(str(tools_dir / "check-pip-rim.py"))
rim_summary = runpy.run_path(str(tools_dir / "summarize-pip-rim.py"))
rim_view = runpy.run_path(str(tools_dir / "render-pip-rim.py"))
time_check = runpy.run_path(str(tools_dir / "check-pip-strip-time.py"))
viewer = runpy.run_path(str(tools_dir / "render-pip-strip.py"))


def test_refine_along_rims_keeps_parent_material_and_volume():
    grid, tri = sample()
    grid = strip["refine"](grid, (1, 2, 1))
    grid[..., 2] += grid[..., 1] ** 2 * 0.03
    base = strip["Patch"](grid, tri)
    f = rim["subdivisions"](4, 8, 2)
    assert f == (8, 2, 2, 8)
    extra = mixed["Weak"](grid, tri, (1, f, 2))
    np.testing.assert_array_equal(extra.X.reshape(extra.shape)[:, np.cumsum([0, *f]), ::2], grid)
    np.testing.assert_allclose(np.bincount(extra.parent, weights=extra.dv.sum(1)), base.dv.sum(1), atol=1e-12)
    np.testing.assert_array_equal(extra.axis, base.axis[extra.parent])
    np.testing.assert_array_equal(extra.stiffness, base.stiffness[extra.parent_surface])
    uniform = strip["Patch"](grid, tri, (1, 2, 2))
    local = strip["Patch"](grid, tri, (1, (2, 2, 2, 2), 2))
    np.testing.assert_array_equal(uniform.X, local.X)
    np.testing.assert_array_equal(uniform.parent, local.parent)
    with pytest.raises(ValueError, match="幅方向"):
        strip["refine"](grid, (1, (1, 2), 1))


def test_edge_traction_and_rank_on_nonuniform_grid():
    grid, _ = sample()
    x = strip["refine"](grid, (1, (1, 4), 1))[0]
    area = np.zeros((5, 3))
    area[0, 2] = 0.2
    area[2, 0] = 0.1
    area[4, 0] = 0.3
    load = area.copy()
    load[4, 0] = 0.6
    p = np.zeros(x.shape[:2])
    p[[0, 1, -1], 2] = 1
    r = rim["edge_summary"](x, area, load, p)
    assert r["p95_row"] == 4 and r["rows_from_rim"] == 0
    assert r["p95_ref_width_mm"] == pytest.approx(0.05)
    assert r["outer_load_fraction"] == pytest.approx(0.8 / 0.9)
    assert r["loaded_rows"] == 3 and r["active_rim_nodes"] == 2 and r["active_interior_nodes"] == 1
    assert not rim["edge_summary"](x, area * 0, load * 0)


def test_rim_shape_control_moves_only_shoulders_and_preserves_both_ends():
    grid = strip["refine"](sample()[0], (1, 8, 4))
    # 離散化が違っても元の同じ形状に変化を与える。近位と遠位の位置は不変。
    edge = rim["perturbation"](grid, 0.0775, False)
    matched = rim["perturbation"](grid, 0.0775, True)
    for shift in (edge, matched):
        assert not shift[:, :, [0, -1]].any()
        assert not shift[..., :2].any()
        np.testing.assert_allclose(np.diff(grid + shift, axis=0), np.diff(grid, axis=0), atol=1e-16)
        np.testing.assert_allclose(shift[:, [0, -1], 4:-4, 2], 0.0775)
    np.testing.assert_array_equal(edge[:, [0, -1]], matched[:, [0, -1]])
    assert not edge[:, 4].any()
    assert np.all(matched[:, 4, 4:-4, 2] > 0)
    assert 0 < edge[1, 1, 4, 2] < 0.0775
    for height, uniform in [(-1, False), (0.0776, False), (0, True), (np.nan, True)]:
        with pytest.raises(ValueError):
            rim["perturbation"](grid, height, uniform)


def test_rim_prolongation_retains_shape_and_pressure_partition():
    grid = strip["refine"](sample()[0], (1, 2, 1))
    grid[..., 2] += grid[..., 1] ** 2 * 0.06
    first = strip["refine"](grid, (1, (4, 2, 2, 4), 1))
    fine = strip["refine"](grid, (1, (8, 2, 2, 8), 1))
    np.testing.assert_allclose(rim["prolong"](first, 8), fine, rtol=0, atol=1e-15)
    p = np.arange(first.shape[1])[None, :, None] * np.ones(first.shape[2])
    refined = rim["prolong"](p, 8)
    np.testing.assert_array_equal(refined[:, 8:-8], p[:, 4:-4])
    np.testing.assert_array_equal(refined[0, :9, 0], np.arange(9) / 2)
    assert refined[0, -1, -1] == p[0, -1, -1]
    with pytest.raises(ValueError):
        rim["prolong"](first, 1)
    with pytest.raises(ValueError):
        rim["subdivisions"](12, 3, 1)


@pytest.mark.parametrize(
    "field", ["penalty", "lift_mm", "order", "uniform_lift", "analytic_lift", "bone_blend", "depth", "method", "rim"]
)
def test_rim_summary_checks_parameters_separately(field):
    key = rim_summary["Key"]("penalty", 1, 1, 1, 1, 4, 1, 0.02, False, False, False, 2)
    row = dict(
        method="penalty",
        rim="2",
        center="1",
        length="1",
        depth="1",
        penalty="1",
        constant_MPa_mm="",
        lift_mm="0.02",
        uniform_lift="False",
        warm_start="False",
        coarse_start="False",
        order="4",
        bone_parts="1",
        step="25",
    )
    rim_summary["check_record"](row, key)
    row[field] = "8"
    with pytest.raises(ValueError):
        rim_summary["check_record"](row, key)


def test_rebin_map_preserves_contact_area_and_rank_and_rejects_wrong_rows():
    q = np.array([[1, 1], [1, 3], [0, 0], [1, 2]], dtype=float)
    row = dict(
        step=34,
        area_mm2=3,
        load_N=6,
        p95_MPa=3,
        face_area_mm2=1,
        face_load_N=3,
        grouped_area_mm2=3,
        grouped_load_N=6,
        grouped_p95_MPa=2,
        grouped_face_area_mm2=3,
        grouped_face_load_N=6,
    )
    a = viewer["mapped"](q, (1, 1), (2, 2), row)
    assert a[:2] == [1, 0] and len(a[2]) == 3
    buf = viewer["map_buffer"]([a, [None, None, []]])
    z = np.frombuffer(buf, dtype="<f4").reshape(-1, 3)
    np.testing.assert_array_equal(z[0], [1, 0, 3])
    np.testing.assert_array_equal(z[-1], [-1, -1, 0])
    np.testing.assert_allclose(z[1:-1], a[2])
    with pytest.raises(ValueError, match="再集計"):
        viewer["mapped"](q, (1, 1), (2, 2), dict(row, grouped_area_mm2=2))
    with pytest.raises(ValueError, match="表示用"):
        viewer["map_buffer"]([[2**24 + 1, None, []]])


def test_substeps_distinguish_force_history_from_time_integration():
    # 反力 F=x²。直線の変位履歴に中間点が一つ入ると台形積分は 1/2 から 3/8 に変わる。
    x = np.zeros((3, 1, 1, 2, 3))
    x[:, 0, 0, 0, 0] = [0, 0.5, 1]
    reaction = np.zeros((3, 2, 1, 3))
    reaction[:, 0, 0, 0] = x[:, 0, 0, 0, 0] ** 2
    ix = np.array([0, 2])
    values = list(time_check["compare_work"](x, reaction, x, reaction, ix))
    key, a, b, c, d, sampling, fields, full_err = values[0]
    assert key == "left_work_N_mm" and full_err == 0
    np.testing.assert_allclose(a, [0, 0.375])
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(c, [0, 0.5])
    np.testing.assert_array_equal(c, d)
    np.testing.assert_allclose(sampling, [0, 0.125])
    np.testing.assert_array_equal(fields, np.zeros(2))
    shifted = reaction.copy()
    shifted[:, 0, 0, 0] += 0.015
    key, a, b, c, d, sampling, fields, full_err = next(time_check["compare_work"](x, reaction, x, shifted, ix))
    assert full_err == pytest.approx(0.015)
    np.testing.assert_allclose(fields, [0, 0.015])
    np.testing.assert_allclose(sampling, [0, 0.125])
    np.testing.assert_allclose(sampling + fields, d - a)
    with pytest.raises(ValueError, match="時刻"):
        list(time_check["compare_work"](x, reaction, x, reaction, np.array([0, 0, 2])))
    with pytest.raises(ValueError, match="端面"):
        time_check["work"](x, reaction[:2])


def test_replayed_cut_work_sums_all_nodes_on_each_end():
    x = np.zeros((3, 2, 3, 5, 3))
    x[..., 0] = np.arange(3)[:, None, None, None]
    f = np.ones((3, 2, 6, 3))
    f[:, 1] *= -0.5
    w = time_check["work"](x, f)
    np.testing.assert_array_equal(w["left_work_N_mm"], [0, 6, 12])
    np.testing.assert_array_equal(w["right_work_N_mm"], [0, -3, -6])
    np.testing.assert_array_equal(w["work_N_mm"], [0, 3, 6])


def test_rim_graph_verifies_total_and_outer_load_before_plotting():
    grid, _ = sample()
    xyz = strip["refine"](grid, (1, 8, 1))[0, :15]
    q = np.zeros((14, 3, 5))
    q[[0, 1, 13], 0, 0] = 0.25
    q[[0, 1, 13], 0, 1] = [1, 2, 1]
    key = rim_summary["Key"]("penalty", 1, 1, 1, 1, 4, 1, 0, False, False, False, 2)
    row = dict(
        step=12,
        phase="flexion",
        angle_deg=25,
        trial="baseline",
        p95_row=1,
        column=0,
        p95_MPa=8,
        grouped_p95_MPa=6,
        area_mm2=0.75,
        effective_area_mm2=0.6,
        load_N=4,
        outer_load_N=2,
        normal_upper_mm=0.01,
        outer_load_fraction=0.5,
        outer_area_fraction=2 / 3,
        parent_outer_fraction=1,
        minimum_J=1,
        solver_error_N=0,
        p95_ref_width_mm=0.1,
        rim_width_ref_mm=0.1,
    )
    data = rim_view["unpack"](q, xyz, row, key)
    assert sum(data["force"]) == 4 and data["row"] == 1
    with pytest.raises(ValueError, match="荷重"):
        rim_view["unpack"](q, xyz, dict(row, outer_load_N=1), key)
    with pytest.raises(ValueError, match="圧力順位面"):
        rim_view["unpack"](q, xyz, dict(row, p95_row=0), key)


projected = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-projected.py"))


@pytest.mark.parametrize("lumped", [False, True])
def test_projected_splits_both_zero_gap_and_zero_traction(lumped):
    grid, tri = sample()
    tri[..., 2] = 0.02 * (tri[..., 0] - 0.5)
    m = projected["Projected"](grid, tri, lumped=lumped)
    # g = 0.02 (x-1/2), lambda = 1, p = [4x - 1]+. x in (1/4,1/2) is open but loaded.
    s = m.evaluate_mixed(m.X, np.ones(m.count), 200)
    a = s.measures.sum(0)
    np.testing.assert_allclose(
        a[[0, 1, 3, 4, 5, 8, 9, 10, 11]],
        [0.75, 1.125, 2.25, 9 / 1600 + 1 / 2400, 0.125, 9 / 1600, 1.125, 1, 1],
        atol=1e-12,
        rtol=1e-12,
    )
    assert s.residual.sum() == pytest.approx(-0.125)
    np.testing.assert_allclose(s.body.contact.sum(0), [0, 0, -1.125], atol=1e-12)
    # Signed lambda can also suppress contact where g > 0.
    t = m.evaluate_mixed(m.X, -np.ones(m.count), 200)
    np.testing.assert_allclose(t.measures.sum(0)[[0, 1, 3, 5]], [0.25, 0.125, 1 / 12, 0], atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("lumped", [False, True])
def test_projected_jacobian_with_a_moving_active_boundary(lumped):
    grid, tri = sample()
    tri[..., 2] = 0.02 * (tri[..., 0] - 0.555) + 0.002 * tri[..., 1]
    m = projected["Projected"](grid, tri, lumped=lumped, order=8)
    rng = np.random.default_rng(7231)
    x = m.X + rng.normal(scale=0.0004, size=m.X.shape)
    p = rng.uniform(-0.3, 0.3, m.count)
    u = np.zeros_like(x)
    u[m.movable] = rng.normal(size=(len(m.movable), 3))
    dp = rng.normal(size=m.count)
    s = m.evaluate_mixed(x, p, 200)
    assert 0.3 < s.measures[:, 0].sum() < 0.7

    def value(a):
        t = m.evaluate_mixed(x + a * u, p + a * dp, 200, tangent=False)
        return np.r_[t.body.residual, t.residual]

    eps = 1e-7
    actual = (value(eps) - value(-eps)) / (2 * eps)
    expected = s.tangent @ np.r_[u[m.movable].ravel(), dp]
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-7)


def test_projected_open_side_search_and_release():
    grid, tri = sample()
    tri[..., 2] -= 0.003
    m = projected["Projected"](grid, tri)
    one = np.ones(m.count)
    s = m.evaluate_mixed(m.X, one, 200)
    np.testing.assert_allclose(s.measures.sum(0)[[0, 1, 3, 5]], [1, 0.4, 0.16, 0.4], atol=1e-12, rtol=1e-12)
    t = m.evaluate_mixed(m.X, 0.1 * one, 200)
    assert not t.settled
    assert not t.body.contact.any()
    assert t.residual.sum() == pytest.approx(0.1)
    u, path = m.mixed_solve(m.X, 200, p0=0.1 * one)
    assert path and u.settled
    assert np.max(abs(u.traction)) < 1e-12
    assert not u.body.contact.any()


@pytest.mark.parametrize("lumped", [False, True])
def test_projected_summary_checks_moments_of_both_pointwise_and_nodal_pressures(lumped):
    summary = runpy.run_path(str(tools_dir / "summarize-pip-projected.py"))
    model = summary["Model"](1, 1, 1, 1, 4, 200, lumped)
    state = dict(
        traction=np.ones(4),
        projection_error=np.zeros(4),
        area=np.full(4, 0.25),
        measures=np.array([[1.0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1]]),
    )
    fields = "area_mm2 load_N grouped_area_mm2 grouped_load_N lambda_min_MPa lambda_max_MPa peak_sample_pressure_MPa effective_area_mm2 p95_MPa"
    zeros = "solver_peak_mm projection_error_MPa projection_error_N constant_test_N multiplier_test_N2_mm2 product_error_N2_mm2 integrated_complementarity_N_mm local_complementarity_N_mm loaded_open_side_N loaded_open_peak_mm weighted_abs_gap_mm loaded_open_fraction"
    row = dict.fromkeys(fields.split(), 1.0) | dict.fromkeys(zeros.split(), 0.0)
    summary["audit_step"](model, row, state, (2, 2, 2))
    state["measures"][0, 9] = 0.9999
    with pytest.raises(ValueError, match="不整合"):
        summary["audit_step"](model, row, state, (2, 2, 2))
    state["measures"][0, 9] = 1
    state["traction"][0] = 0.99
    with pytest.raises(ValueError, match="不整合"):
        summary["audit_step"](model, row, state, (2, 2, 2))
    state["traction"][0] = 1.0
    state["projection_error"][1] = 1.0e-8
    with pytest.raises(ValueError, match="釣り合い"):
        summary["audit_step"](model, row, state, (2, 2, 2))


def test_added_state_retries_only_initial_configuration_and_never_uses_the_febio_solution():
    from types import SimpleNamespace

    grid, _ = sample()
    left = grid - 0.05
    right = grid + 0.03
    tried = []

    def solve(x, penalty):
        assert penalty == 8
        tried.append(x.copy())
        if len(tried) == 1:
            raise RuntimeError("Newton direction rejected")
        return SimpleNamespace(x=x, error=2.0e-11), []

    patch = SimpleNamespace(solve=solve)
    state, _, info = time_check["solve_added"](patch, 8, grid, left, right, 0.25)
    assert len(tried) == info["attempts"] == 2 and info["initial"] == "interpolated"
    assert "Newton" in info["failed_initials"]
    np.testing.assert_array_equal(state.x[:, :, [0, -1]], grid[:, :, [0, -1]])
    np.testing.assert_allclose(state.x[:, :, 1:-1], (grid - 0.03)[:, :, 1:-1])

    def wrong_boundary(x, k):
        return SimpleNamespace(x=x + 0.1, error=1.0e-11), []

    with pytest.raises(ValueError, match="端面"):
        time_check["solve_added"](SimpleNamespace(solve=wrong_boundary), 8, grid, left, right, 0.25)


def test_sample_shoulder_preserves_parent_nodes_thickness_end_motion_and_properties():
    x, tri = sample()
    x = strip["refine"](x, (1, 2, 4))
    factors = (1, (4, 2, 2, 4), 2)
    base = strip["refine"](x, factors)
    linear = rim["lifted"](x, factors, 0.0775, False, False)
    curve = rim["lifted"](x, factors, 0.0775, False, True)
    idx = np.cumsum([0, *factors[1]])
    np.testing.assert_array_equal(curve[:, idx, ::2], linear[:, idx, ::2])
    np.testing.assert_array_equal(curve[:, :, [0, -1]], base[:, :, [0, -1]])
    np.testing.assert_allclose(np.diff(curve, axis=0), np.diff(base, axis=0), atol=2e-16)
    assert curve[0, 1, 8, 2] == pytest.approx(0.0775 * (1 - 0.1 / 0.155) ** 2)
    assert curve[0, 0, 4, 2] == pytest.approx(0.0775 * 0.5)
    assert curve[0, 1, 8, 2] < linear[0, 1, 8, 2]
    original = strip["Patch"](x, tri)
    test = mixed["Weak"](x, tri, factors, reference=curve)
    np.testing.assert_array_equal(test.X.reshape(curve.shape), curve)
    np.testing.assert_array_equal(test.axis, original.axis[test.parent])
    np.testing.assert_array_equal(test.stiffness, original.stiffness[test.parent_surface])
    np.testing.assert_allclose(test.evaluate(curve, solid_only=True).residual, 0, atol=1e-12)
    for wrong in ((0, 0, 0, 0), (1, 1, 1, 2)):
        damaged = curve.copy()
        damaged[wrong] += 1.0e-6
        with pytest.raises(ValueError, match="端面"):
            strip["Patch"](x, tri, factors, reference=damaged)
    for height, uniform in [(0, False), (0.0775, True)]:
        with pytest.raises(ValueError, match="両縁"):
            rim["lifted"](x, factors, height, uniform, True)


def test_rim_plot_uses_material_line_bone_and_face_average():
    from fingersim.fem.pip.geometry import Bone

    xyz = np.array(
        [[[0.0, 0.1, 0.2], [0.25, 0.1, 0.4]], [[0.0, 0.2, 0.3], [0.25, 0.2, 0.5]], [[0.0, 0.4, 0.3], [0.25, 0.4, 0.5]]]
    )
    q = np.zeros((2, 1, 5))
    q[0, 0, :2] = 0.05, 0.15
    bone = Bone("p1", np.array([[0.0, 0.0, 0.2], [1.0, 0.0, 0.2], [0.0, 0.4, 0.2]]), np.array([[0, 1, 2]]))
    fields = rim_view["section"](bone, xyz, q, 0, 0)
    assert fields["pressure"] == [pytest.approx(3), None]
    assert fields["trace"][0] == [0, 0.1, 0.3, 0.2]
    assert fields["trace"][-1] == [2, 0.4, 0.4, None]
    assert fields["width"] == [0.1, 0.2, 0.4]
    with pytest.raises(ValueError, match="不一致"):
        rim_view["section"](bone, xyz, q, 1, 1)
    q[1, 0, 1] = 0.01
    with pytest.raises(ValueError, match="面積"):
        rim_view["section"](bone, xyz, q, 0, 0)


def test_rim_bone_blend_cannot_change_without_refinement():
    amount = rim["bone_amount"]
    assert amount(1, None) == 0 and amount(2, None) == 1
    assert amount(4, 0) == 0 and amount(4, 0.5) == 0.5
    for bad in [(4, np.nan), (1, 1), (3, 0)]:
        with pytest.raises(ValueError, match="基節骨"):
            amount(*bad)


def test_material_direction_at_each_integration_point_energy_and_tangent():
    grid, tri = sample()
    patch = strip["Patch"](grid, tri)
    F = np.array([[1.069, 0.031, 0.02], [0.015, 1.034, 0.014], [0.03, 0.07, 0.94]])
    x = patch.X @ F.T + [0.0, 0.0, 0.4]
    ref = patch.evaluate(x)
    patch.axis = np.repeat(patch.axis[:, None], 8, axis=1)
    same = patch.evaluate(x)
    for field in ("volume", "internal", "residual"):
        np.testing.assert_allclose(getattr(same, field), getattr(ref, field), atol=1e-14, rtol=1.0e-14)
    np.testing.assert_allclose(same.tangent.data, ref.tangent.data, atol=1e-14, rtol=1.0e-14)
    angles = np.linspace(-0.3, 0.7, 8 * len(patch.cells)).reshape(-1, 8, 1)
    patch.axis = np.concatenate([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=-1)
    s = patch.evaluate(x)
    assert np.linalg.norm(s.internal - ref.internal) > 0.01
    all_F = np.broadcast_to(F, (*angles.shape[:2], 3, 3))
    S, W = response(all_F, patch.axis, 6.0, 0.3, 144.0)
    for j in range(8):
        stress, w = response(all_F[:, j : j + 1], patch.axis[:, j], 6.0, 0.3, 144.0)
        np.testing.assert_allclose(S[:, j], stress[:, 0])
        np.testing.assert_allclose(W[:, j], w[:, 0])
    np.testing.assert_allclose(s.volume[:, 1], (W * patch.dv).sum(1), atol=1.0e-13, rtol=1.0e-11)
    assert np.isfinite(strip["axial"](patch, s, 0))
    u = np.zeros_like(x)
    u[patch.movable] = np.random.default_rng(737).normal(size=(len(patch.movable), 3))
    h = 1e-7
    a, b = (patch.evaluate(x + t * u, tangent=False) for t in (h, -h))
    assert (a.volume[:, 1].sum() - b.volume[:, 1].sum()) / (2 * h) == pytest.approx((s.internal * u).sum(), rel=1e-6)
    np.testing.assert_allclose(
        (a.residual - b.residual) / (2 * h), s.tangent @ u[patch.movable].ravel(), rtol=1e-6, atol=1e-7
    )
    with pytest.raises(ValueError, match="積分点"):
        response(all_F, patch.axis[:, :7], 6.0, 0.3, 144.0)
    patch.axis[0, 0] *= 1.2
    with pytest.raises(ValueError, match="単位"):
        patch.evaluate(x)
    patch.axis = patch.axis[:, 0:1]
    with pytest.raises(ValueError, match="積分点"):
        patch.evaluate(x)
