"""同じ独立節点に戻した力と仮想仕事の分解。"""

from __future__ import annotations

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip import section_balance as sb
from fingersim.fem.pip.subspace import SectionTies

tool = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-section-balance.py"))


def model():
    # 両側の既知の変位を含み、負の補間係数を持つ。
    op = np.array([[1.0, 0.0, 0.0], [0.375, 0.75, -0.125], [0.0, 1.0, 0.0], [-0.125, 0.75, 0.375], [0.0, 0.0, 1.0]])
    free = np.array([1, 2, 3, 5])
    g = np.arange(5).reshape(1, 5, 1)
    ties = SectionTies([(g, 2, op)], free, 6)
    x = np.zeros((6, 3))
    x[[0, 2, 4, 5]] = [[1.0, 0, 2], [2, 1, 2], [4, 3, 1], [3, 1, 3]]
    x[:5] = op @ x[[0, 2, 4]]
    z = SimpleNamespace(ties=ties, movable=free, fixed=np.array([0, 4]), loaded=np.array([5]))
    state = SimpleNamespace(x=x, increment=lambda u: (ties.P @ u).reshape(-1, 3))
    return z, state


def test_on_other_grid():
    z, s = model()
    p = s.x[[2, 5]].copy()
    p[0, 1] += 0.5
    p[1, 0] -= 1.3
    y = sb.replace_motion(z, s, p)
    assert np.array_equal(y[[2, 5]], p)
    assert np.allclose(y[[1, 3], 1] - s.x[[1, 3], 1], 0.375)
    assert np.array_equal(y[z.fixed], s.x[z.fixed])
    p[1, 2] += 0.025
    with pytest.raises(ValueError):
        sb.replace_motion(z, s, p)
    with pytest.raises(ValueError):
        sb.replace_motion(z, s, p.ravel())


def test_pull_virtual_work():
    z, s = model()
    free = z.movable
    rng = np.random.default_rng(8462)
    s.inertia = rng.normal(size=s.x.shape)
    s.internal = rng.normal(size=s.x.shape)
    s.pairs = {k: rng.normal(size=s.x.shape) for k in sb.PARTS[2:-1]}
    s.pull = np.array([-1.2])
    residual = (s.internal + sum(s.pairs.values()))[free]
    residual[-1, 1:] = 0
    residual[-1, 0] -= s.pull[0]
    s.residual = (z.ties.P.T @ residual.ravel()).copy()
    result = sb.reduce_forces(z.ties, free, s)
    u = rng.normal(size=(2, 3))
    u[1, 1:] = 0
    lift = s.increment(u.ravel())
    assert result[-1] @ u.ravel() == pytest.approx(1.2 * u[1, 0])
    assert result[0] @ u.ravel() == pytest.approx(((s.internal - s.inertia)[free] * lift).sum())
    assert result[2] @ u.ravel() == pytest.approx((s.pairs["fdp_a3"][free] * lift).sum())
    s.residual[1] += 1e-7
    with pytest.raises(ValueError, match="復元"):
        sb.reduce_forces(z.ties, free, s)


def test_balance_and_virtual_work_are_not_sum_of_norms():
    f = np.zeros((2, 2, len(sb.PARTS), 3))
    f[0, 0, 0] = [1.0, 0, 0]
    f[0, 0, 1] = [-1.0, 0, 0]
    f[0, 1, 0] = [4.0, 0, 0]
    f[0, 1, 1] = [-1.0, 0, 0]
    f[1, 0, 0] = [2.0, 0, 0]
    f[1, 0, 1] = [-5.0, 0, 0]
    f[1, 1, 0] = [5.0, 0, 0]
    f[1, 1, 1] = [-5.0, 0, 0]
    u = np.array([1.5, 0.1, 0.4])
    terms = sb.balance(f, u)
    assert terms["direct_virtual_N_mm"] == pytest.approx(-4.5)
    assert terms["direct_N"] == pytest.approx(3.0)
    assert terms["direct_elastic_N"] == pytest.approx(1.0)
    assert terms["direct_inertia_N"] == pytest.approx(4.0)
    assert terms["motion_virtual_N_mm"] == pytest.approx(4.5)
    assert terms["closure_N"] == pytest.approx(0.0)
    assert sb.balance(f[::-1, ::-1], -u)["direct_virtual_N_mm"] == pytest.approx(-4.5)
    f[1, 1, 0, 0] += 1.1e-9
    with pytest.raises(ValueError):
        sb.balance(f, u)


def test_pressure_rows_not_adjacent_faces():
    t = np.column_stack((np.ones(4), [1, 7, 6, 2]))
    r = sb.common_pressure(t, (1, 2), 2)
    assert r["p95_MPa"] == 7
    assert r["parent_p95_MPa"] == 4.5
    assert r["parent_face_id"] == 2
    for a in (t[:-1], np.zeros_like(t)):
        with pytest.raises(ValueError):
            sb.common_pressure(a, (1, 2), 2)


def test_axes():
    e = list(sb.edges([2, 4, 8], [1, 2]))
    assert len(e) == 52
    assert len(set(e)) == 52
    for name, a, b in e:
        assert sum(x != y for x, y in zip(a, b, strict=True)) == 1
        if name == "width":
            assert b[0] == a[0] * 2
    assert len(list(sb.edges([2], [1]))) == 4


@pytest.mark.parametrize(
    "invalid",
    [
        dict(cycle=True),
        dict(anchor="upper"),
        dict(af=[1, 4, 1]),
        dict(scale=0.5),
        dict(sf=[1, 2, 1]),
        dict(tie_sections="a3"),
        dict(curved="other"),
        dict(order=8),
        dict(layer_axis="grid"),
        dict(carry_shift=1),
        dict(double_contact=["fdp_a3"]),
    ],
)
def test_conditions(invalid):
    h = dict(
        af=[1, 2, 1], ff=[1, 2, 1], sf=[1, 1, 1], cycle=False, order=4, anchor="all", scale=1.0, tie_sections="both"
    )
    assert tool["condition"](h) == (2, 0, 0, 1)
    assert tool["condition"](h | dict(curved="fdp", scale=2.0)) == (2, 1, 0, 2)
    with pytest.raises(ValueError):
        tool["condition"](h | invalid)


def test_longitudinal_restriction_preserves_contact_work_at_a_mixed_boundary():
    from fingersim.fem.pip import edge_spacing

    g = np.arange(5).reshape(1, 5, 1)
    free = np.array([1, 2, 3, 0])
    t = SectionTies([(g, 2, edge_spacing.section_operator(np.arange(3.0), 2))], free, 5, driven=np.array([0]))
    rng = np.random.default_rng(52)
    state = SimpleNamespace(
        pull=np.array([1.0]),
        inertia=rng.normal(size=(5, 3)),
        internal=rng.normal(size=(5, 3)),
        pairs={k: rng.normal(size=(5, 3)) for k in sb.PARTS[2:-1]},
    )
    r = (state.internal + sum(state.pairs.values()))[free]
    r[-1, 1:] = 0.0
    r[-1, 0] -= 1.0
    state.residual = t.P.T @ r.ravel()
    result = sb.reduce_forces(t, free, state)
    for v in rng.normal(size=(6, 6)):
        v[-2:] = 0.0
        delta = (t.P @ v).reshape(-1, 3)
        assert result[2] @ v == pytest.approx(np.sum(delta * state.pairs["fdp_a3"][free]))
        assert result[-1] @ v == pytest.approx(-v[-3])
        np.testing.assert_array_equal(result[:, -2:], 0.0)


def test_longitudinal_rebinning_and_exchange_cannot_mix_width_and_length():
    h = dict(
        af=[1, 1, 4],
        ff=[1, 1, 4],
        sf=[1, 1, 1],
        cycle=False,
        order=4,
        anchor="all",
        scale=1.0,
        tie_sections="both-length",
    )
    assert tool["condition"](h, length=True) == (4, 0, 0, 1)
    assert tool["condition"](h | dict(curved="fdp-length"), length=True) == (4, 1, 0, 1)
    with pytest.raises(ValueError):
        tool["condition"](h)
    for changes in (
        dict(tie_sections="both"),
        dict(curved="fdp"),
        dict(curved="none-length"),
        dict(ff=[1, 4, 1]),
        dict(curved="fdp-length", af=[1, 1, 2]),
    ):
        with pytest.raises(ValueError):
            tool["condition"](h | changes, length=True)
    pairs = list(sb.edges([2, 4], [1], length=True))
    assert len(pairs) == 12 and [k for k, *_ in pairs].count("length") == 4
    t = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 4.0], [1.0, 12.0]])
    a = sb.common_pressure(t, (1, 2), 2, length=True)
    b = sb.common_pressure(t, (1, 2), 2)
    assert a["p95_MPa"] == b["p95_MPa"] == 12.0
    assert (a["parent_p95_MPa"], b["parent_p95_MPa"]) == (8.0, 7.0)
    assert (a["area_mm2"], a["normal_N"]) == (b["area_mm2"], b["normal_N"]) == (4.0, 19.0)
