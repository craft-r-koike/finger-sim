"""局所再積分の形状関数、材料軸、エネルギー、接線と反力の照合。"""

import os
import runpy
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip import junction, rim_integration
from fingersim.fem.pip import rim_subcells as split
from fingersim.fem.pip.constitutive import CORNERS


def wedge():
    X = (1.0 + CORNERS) / 2
    grid = np.array([[[0, 1], [3, 2]], [[4, 5], [7, 6]]])
    X[:, 2] *= 0.02 + 0.08 * X[:, 0]
    g = junction.Geometry(X, np.arange(8)[None], grid, rule="gauss4", compression=2, distortion=0.25)
    x = X.copy()
    x[:, 2] *= 0.9 - 0.5 * x[:, 1]
    return g, x


def test_exact_cut_faces_and_pullback():
    g, x = wedge()
    p = split.partition(g, x, 0.45)
    assert p.signature() == split.partition(g, x, 0.45).signature()
    assert p.signature()["largest"] > 2
    assert np.max(abs(p.center) + p.radius) <= 1
    assert np.all(p.radius > 0)
    np.testing.assert_allclose(np.sum(p.radius.prod(1)[:, None] * p.center, axis=0), 0, atol=1e-14)
    # 二つの区画の内部が交わることはない。隣接面・辺を共有してもよい。
    overlap = np.all(abs(p.center[:, None] - p.center) < p.radius[:, None] + p.radius, axis=-1)
    np.testing.assert_array_equal(overlap, np.eye(len(overlap), dtype=bool))
    for rule in ("gauss2", "gauss4", "lobatto4"):
        grad, dv, xi, basis = split.integration(g, p, rule, slice(None))
        for a, b in zip((grad, dv, xi, basis), split.interpolate(g, p, rule, slice(None)), strict=True):
            np.testing.assert_allclose(a, b, rtol=2e-13, atol=5e-14)
        assert (dv > 0).all()
        assert dv.sum() == pytest.approx(0.06)
        assert (dv * (0.5 + 0.5 * xi[..., 0])).sum() == pytest.approx(0.02 / 2 + 0.08 / 3)
        assert (dv * (0.5 + 0.5 * xi[..., 1])).sum() == pytest.approx(0.03)
        np.testing.assert_allclose(basis.sum(-1), 1, atol=1e-14)
        np.testing.assert_allclose(grad.sum(-2), 0, atol=1e-13)


def test_nonlinear_quadrature_tends_to_higher_order_without_moving_nodes():
    g, x = wedge()
    kwargs = dict(height=np.array([[0.02, 0.1], [0.02, 0.1]]), profile="uniform")

    def result(r, rule):
        p = split.partition(g, x, r)
        return rim_integration.integrate(g, x, (6.0, 0.3, 0.0), rule, **kwargs, plan=p, budget=500)

    z = result(0.7, "gauss6")
    errors = []
    for ratio in (0.01, 0.35, 0.55, 0.7):
        q = result(ratio, "gauss3")
        assert q.volume.sum() == pytest.approx(0.06)
        assert q.nodal.shape == x.shape
        assert q.min_J > 0.399
        np.testing.assert_allclose(q.forces.sum(1), 0, atol=1e-13)
        np.testing.assert_allclose(np.cross(x, q.nodal).sum(0), 0, atol=1e-13)
        errors.append(np.linalg.norm(z.nodal - q.nodal))
    assert np.all(np.diff(errors) < 0)
    assert errors[-1] < errors[0] / 1e3


def test_invalid_initial_or_truncated_boxes_are_rejected():
    g, x = wedge()
    for ratio in (-0.1, 0, 1, np.nan):
        with pytest.raises(ValueError):
            split.partition(g, x, ratio)
    with pytest.raises(ValueError):
        split.partition(g, -x, 0.1)
    for kw in [dict(max_depth=1), dict(budget=1)]:
        with pytest.raises(ValueError, match="上限"):
            split.partition(g, x, 0.5, **kw)
    p = split.partition(g, x, 0.45)
    with pytest.raises(ValueError, match="基準体積"):
        rim_integration.integrate(
            g,
            x,
            (6.0, 0.3, 0.0),
            "gauss4",
            height=np.array([[0.02, 0.1], [0.02, 0.1]]),
            profile="uniform",
            plan=replace(p, radius=p.radius * 0.99),
        )


@pytest.mark.skipif(shutil.which(os.getenv("CXX", "c++")) is None, reason="要 C++17")
@pytest.mark.parametrize("onset", [True, False])
@pytest.mark.parametrize("matrix,fiber", [(0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5)])
def test_assembled_energy_load_and_tangent_at_fixed_partition(onset, matrix, fiber):
    pytest.importorskip("scipy")
    src = runpy.run_path(str(Path(__file__).with_name("test_fem_pip_bond_refinement.py")))
    a = src["api"]["Refined"](
        src["source"](),
        1,
        1,
        "proximal",
        4,
        grade="bone",
        recess=0.25,
        compression=2,
        distortion=0.25,
        rule="gauss4",
        p2_order=4,
        matrix_depth=matrix,
        fiber_depth=fiber,
    )
    a.triangles = np.array([[[-5.0, -5.0, 0.01], [25.0, -5.0, 0.01], [-5.0, 25.0, 0.01]]])
    x = a.X.copy()
    x[a.mount[1, 2, 2], 2] += 0.019
    if not onset:
        x[:, 2] *= 0.98
        x[:, 0] *= 1.0004
    plan = split.partition(a.blocks[1], x, 0.6)
    # 移行なしの条件で作った共通区画も、線維がある層の境界を保って組立に使える。
    from copy import copy

    baseline = copy(a.blocks[1])
    baseline.transition = None
    common = split.partition(baseline, x, 0.6, others=[x])
    assert np.all(np.diff(common.element) >= 0)
    if matrix or fiber:
        assert common.signature() == plan.signature()
    assert 0 < plan.signature()["refined"] < len(a.blocks[1].cells)
    m = split.expanded(a, plan, budget=768)
    assert m.n > a.n
    np.testing.assert_array_equal(a.movable, m.movable)
    state = m.evaluate(x)
    assert state.pressure[:, 1].sum() > 0
    y = a.evaluate(x, tangent=False)
    assert not np.array_equal(state.internal, y.internal)
    np.testing.assert_array_equal(state.contact, y.contact)
    np.testing.assert_array_equal(state.tendon, y.tendon)
    np.testing.assert_allclose(state.internal.sum(axis=0), 0.0, atol=5e-12)
    u = np.zeros_like(x)
    u[a.movable] = np.random.default_rng(177).normal(size=(len(a.movable), 3))
    h = 1e-7
    b, c = [m.evaluate(x + sign * h * u, tangent=False) for sign in (1, -1)]
    assert np.sum(b.volume[:, 1] - c.volume[:, 1]) / (2 * h) == pytest.approx(
        np.sum(state.internal * u), rel=1e-6, abs=1e-8
    )
    true = (b.residual - c.residual) / (2 * h)
    if onset:
        # J=1 で圧縮則の傾きの変化、線維の伸長開始をまたぐ。対称差分に
        # O(h) 項が残ることを確かめてから、二つの刻みでこの項を除く。
        d, e = [m.evaluate(x + sign * h * u / 2, tangent=False) for sign in (1, -1)]
        half = (d.residual - e.residual) / h
        exact = state.tangent @ u[m.movable].ravel()
        assert np.linalg.norm(true - exact) / np.linalg.norm(half - exact) == pytest.approx(2.0, rel=1e-3)
        true = 2 * half - true
    assert np.linalg.norm(state.tangent @ u[m.movable].ravel() - true) < 1e-7 * np.linalg.norm(true)
    solver = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-fold-quadrature.py"))
    E = state.volume[:, 1].sum()
    data = solver["fixed_samples"](a, state, plan)
    assert data["integrated_energy_N_mm"] == pytest.approx(E)
    np.testing.assert_array_equal(state.volume, y.volume)
    with pytest.raises(ValueError, match="基準体積"):
        split.expanded(a, replace(plan, radius=plan.radius * 0.9))


def test_worst_of_multiple_deformations_sets_the_same_rule_in_any_order():
    g, x = wedge()
    y = x.copy()
    y[:, 2] *= 0.15 + y[:, 0]
    simple = split.partition(g, x, 0.6)
    common = split.partition(g, x, 0.6, others=[y])
    assert common.signature() == split.partition(g, y, 0.6, others=[x, y]).signature()
    assert common.signature()["regions"] > simple.signature()["regions"]
    assert simple.signature() == split.partition(g, x, 0.6, others=[x]).signature()
    # 分割された各親要素に対し、全ての配置で係数の最小値と最大値の比を直接検査。
    from fingersim.fem.pip import volume

    xi = common.center[:, None, :] + common.radius[:, None, :] * CORNERS[None]
    weights = (1 + xi[:, :, None, :] * CORNERS[None, None]).prod(-1) / 8
    for coordinates in (g.reference, x[g.cells], y[g.cells]):
        child = weights @ coordinates[common.element]
        coefficients = volume.determinants(child)[0].reshape(len(child), -1)
        assert np.all(coefficients.min(1) >= (0.6 - 1e-12) * coefficients.max(1))
    for broken in (y[:3], -y, y * np.nan):
        with pytest.raises(ValueError):
            split.partition(g, x, 0.6, others=[broken])


def test_rim_edge_follows_both_adjacent_layers_across_full_width():
    z, v, u = np.mgrid[:4, :4, :3]
    X = np.stack([u, v, z], axis=-1).reshape(-1, 3).astype(float)
    grid = np.arange(len(X)).reshape(z.shape)
    a = np.stack((grid[:, :-1, :-1], grid[:, :-1, 1:], grid[:, 1:, 1:], grid[:, 1:, :-1]), axis=-1)
    g = junction.Geometry(X, np.concatenate((a[:-1], a[1:]), axis=-1).reshape(-1, 8), grid, rule="gauss4")
    g.grade_depth(np.array([0.0, 0.25, 0.625, 1.0]))
    plan = split.partition(g, X, 0.4)
    assert len(plan.element) == len(g.cells)
    changed = split.refine_rim_edge(g, plan, 0.625, 3)
    assert len(changed.element) == len(plan.element) + 6 * (1 + 2 + 4) * 7
    k, j, c = g.indices.T
    count = np.bincount(changed.element)
    np.testing.assert_array_equal(count, np.where((k >= 1) & (c == 0), 50, 1))
    q = split.refine_rim_edge(g, split.refine_rim_edge(g, plan, 0.625, 1), 0.625, 2)
    assert q.signature() == changed.signature()
    both = split.refine_rim_edge(g, plan, [0.625, 0.25], 2)
    np.testing.assert_array_equal(np.bincount(both.element), np.where(c == 0, np.where(k == 1, 36, 22), 1))
    once = split.refine_rim_edge(g, plan, [0.25, 0.625], 1)
    assert split.refine_rim_edge(g, once, [0.25, 0.625], 1).signature() == both.signature()
    for bad in ([], [0.625, 0.625], [0.25, np.nan], [[0.25]], [0.25, 0.5]):
        with pytest.raises(ValueError):
            split.refine_rim_edge(g, plan, bad, 1)
    samples = split.integration(g, changed, g.rule, np.arange(len(changed.element)))
    np.testing.assert_allclose(np.bincount(changed.element, weights=samples[1].sum(1)), g.volume.sum(1), atol=1.0e-13)
    for value, n in [(0, 2), (1, 1), (0.6, 1), (np.nan, 1), (0.25, 0), (0.25, True), (0.25, 7)]:
        with pytest.raises(ValueError):
            split.refine_rim_edge(g, plan, value, n)
    with pytest.raises(ValueError):
        split.refine_rim_edge(g, replace(plan, element=plan.element[::-1]), 0.625, 1)
