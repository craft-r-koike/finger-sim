"""体積積分を変える試験で、初期形状・材料分布・共有節点力を検証する。"""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip import bond_stress, junction
from fingersim.fem.pip import rim_integration as ri
from fingersim.fem.pip.constitutive import CORNERS
from fingersim.fem.pip.transition import Transition

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def test_homogeneous_first_piola_and_rotation():
    # F=diag(a,1,1), ν=0。P11=μ(a−1/a)。単位面の4頂点へ等分される。
    X = (CORNERS + 1.0) / 2
    grid = np.array([[[0, 1], [3, 2]], [[4, 5], [7, 6]]])
    g = junction.Geometry(X, np.arange(8)[None], grid)
    h = np.ones((2, 2))
    a = 1.4
    x = X * [a, 1, 1]
    Q = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    expected = np.zeros_like(x)
    expected[:, 0] = CORNERS[:, 0] * 3 * (a - 1 / a) / 4
    for rule in ("gauss2", "gauss4", "gauss8", "lobatto4"):
        z = ri.integrate(g, x @ Q + 5, (6.0, 0.0, 0.0), rule, height=h, profile="uniform")
        np.testing.assert_allclose(z.nodal, expected @ Q, atol=1e-13)
        assert z.min_J == pytest.approx(a)
        assert z.volume.sum() == pytest.approx(1)
        assert z.energy.sum() == pytest.approx(3 * ((a * a - 1) / 2 - np.log(a)))


def compound(mixed, rule="gauss4"):
    length = [0, 0.25, 1.0]
    depth = [0, 0.5, 0.9, 1.0]
    w, v, u = np.meshgrid(depth, [0, 0.8, 1], length, indexing="ij")
    X = np.stack([u - 0.02 * w * (1 - w), v, 0.12 * (1 + 0.2 * v + 0.1 * u) * w], axis=-1).reshape(-1, 3)
    grid = np.arange(len(X)).reshape(w.shape)
    g = junction.Geometry(
        X, bond_stress.elements(grid).reshape(-1, 8), grid, rule=rule, grade="bone", compression=2, distortion=0.25
    )
    g.grade_depth(depth)
    g.grade_length(length)
    if mixed:
        g.transition = Transition(g, "proximal", np.tile([1.0, 0.0, 0.0], (4, 1)), 0.5, 0.5)
    h = X[grid[-1], 2] - X[grid[0], 2]
    x = X * [1.04, 1.01, 0.86]
    x[grid[-1, 1, 1]] += [0.002, 0.003, -0.004]
    return g, h, x


@pytest.mark.parametrize("mixed", [False, True])
def test_nonlinear_virtual_work_and_assembly_at_other_rule(mixed):
    g, h, x = compound(mixed)
    rng = np.random.default_rng(707)
    v = rng.normal(size=x.shape)
    v /= np.linalg.norm(v)

    def calc(y, rule="gauss5", budget=125):
        return ri.integrate(g, y, (6.0, 0.3, 0.0), rule, height=h, profile="proximal", budget=budget)

    y = calc(x)
    z = calc(x, budget=65536)
    np.testing.assert_allclose(y.nodal, z.nodal, atol=1e-12)
    np.testing.assert_allclose(y.nodal.sum(axis=0), 0, atol=1e-13)
    np.testing.assert_allclose(np.cross(x, y.nodal).sum(axis=0), 0, atol=1e-13)
    eps = 1e-7
    dW = (calc(x + eps * v).energy.sum() - calc(x - eps * v).energy.sum()) / (2 * eps)
    assert np.sum(v * y.nodal) == pytest.approx(dW, rel=1e-7, abs=1e-9)
    same = calc(x, g.rule)
    J, _, _, W, _ = g.field(x, 6.0, 0.0, g.profile("proximal"))
    assert same.min_J == pytest.approx(J.min())
    np.testing.assert_allclose(same.energy, (W * g.volume).sum(1), rtol=1e-11)
    free = np.arange(9, len(x))
    row = ri.difference(g, same, y, free)
    assert row["force_delta_N"] == pytest.approx(np.linalg.norm((same.nodal - y.nodal)[free]))
    assert row["force_all_N"] >= row["force_delta_N"] > 0
    assert row["element"] == 1 + np.linalg.norm(y.forces - same.forces, axis=(1, 2)).argmax()
    y.volume[1] *= 1.01
    with pytest.raises(ValueError, match="基準体積"):
        ri.difference(g, same, y, free)


def test_new_rule_rejects_invalid_state_and_parameter_changes():
    g, h, x = compound(True)
    for y, law, rule, height in [
        (x * [1.0, 1.0, -1.0], (6, 0.3, 0), "gauss6", h),
        (x, (5, 0.3, 0), "gauss2", h),
        (x, (6, 0.3, 0), "gauss0", h),
        (x, (6, 0.3, 0), "gauss6", h[:1]),
    ]:
        with pytest.raises(ValueError):
            ri.integrate(g, y, law, rule, height=height, profile="proximal")

    def data(rule):
        k, h, u = compound(True, rule)
        return SimpleNamespace(
            grid=x,
            mount=x,
            X=x,
            cut=h,
            bottom=h,
            faces=x,
            movable=x,
            stiffness=h,
            laws=[(6, 0.3, 0)],
            profile="proximal",
            blocks=[k, k],
            factors=[None, k.profile("proximal")],
        )

    check = runpy.run_path(str(TOOLS / "check-pip-fold-quadrature.py"))["same_grid"]
    a, b = data("gauss4"), data("gauss5")
    check(a, b)
    b.factors[1][2, 1] *= 1.1
    with pytest.raises(ValueError, match="局所的"):
        check(a, b)
    b.stiffness = b.stiffness * 1.01
    with pytest.raises(ValueError, match="骨接触"):
        check(a, b)


def test_exchange_checks_the_unmixed_distribution_and_the_actual_parameters_of_each_material():
    cycle = runpy.run_path(str(TOOLS / "check-pip-rim-cycle.py"))
    cases = []
    for name, depths in zip(
        ("plain", "matrix", "fiber", "both"), [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)], strict=True
    ):
        g, h, x = compound(False)
        if any(depths):
            g.transition = Transition(g, "proximal", np.tile([1.0, 0.0, 0.0], (4, 1)), *depths)
        m = SimpleNamespace(
            grid=x,
            mount=x,
            X=x,
            cut=h,
            bottom=h,
            faces=x,
            movable=x,
            stiffness=h,
            laws=[(6, 0.3, 0)],
            profile="proximal",
            blocks=[g, g],
            factors=[None, g.profile("proximal")],
        )
        raw = dict(settings=dict(matrix_depth=depths[0], fiber_depth=depths[1], order=4), parameters=dict(penalty=1.0))
        cases.append(
            SimpleNamespace(meta={"configuration": dict(configuration=raw, material=name)}, m=m, data=[(x, {}, None)])
        )
    cycle["exchange_design"](cases)
    a = cases[0].m
    for s in cases:
        cycle["exchange_profile"](a, s.m)
    b = cases[1].m
    with pytest.raises(ValueError, match="局所的"):
        cycle["path"]["solver"]["same_grid"](a, b)
    b.factors[1][0, 1] *= 1.005
    with pytest.raises(ValueError, match="局所的"):
        cycle["exchange_profile"](a, b)
    b.factors[1] = b.blocks[1].profile("proximal")
    b = cases[2].m
    b.blocks[1].grade = "tendon"
    b.factors[1] = b.blocks[1].profile("proximal")
    with pytest.raises(ValueError, match="移行前"):
        cycle["exchange_profile"](a, b)
    b.stiffness = b.stiffness * 2
    with pytest.raises(ValueError, match="骨接触"):
        cycle["exchange_profile"](a, b)
    changes = cases[3].meta["configuration"]["configuration"]
    changes["parameters"]["penalty"] = 2.0
    with pytest.raises(ValueError, match="対照条件"):
        cycle["exchange_design"](cases)
    changes["parameters"]["penalty"] = 1.0
    changes["settings"]["matrix_depth"] = 0.0
    with pytest.raises(ValueError, match="移行範囲"):
        cycle["exchange_design"](cases)
