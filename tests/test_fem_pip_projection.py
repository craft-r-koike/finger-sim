"""接触を含まない中央索の切り出し。仮想仕事、接線剛性、反力を別々に調べる。"""

from itertools import combinations

import numpy as np
import pytest

from fingersim.fem.pip.insertion import minimum_states, shell_energy

pytest.importorskip("scipy")
from fingersim.fem.pip.projection import Strip  # noqa: E402

MATERIAL = (6.0, 0.3, 144.0)
PARTS = ("tt", "rt", "st")
ALL = [t for j in range(4) for t in combinations(PARTS, j)]


def strip():
    z, y, x = np.mgrid[0:2, 0:4, 0:6].astype(float)
    z *= 0.62
    y *= 0.24
    x *= 0.18
    return np.stack((x, y, z), -1)


@pytest.mark.parametrize("modes", ALL)
def test_nodal_potential_and_consistent_tangent(modes):
    X = strip()
    X[..., 0] += 0.15 * X[..., 2]
    X[..., 2] += 0.09 * X[..., 0] * X[..., 1]
    rng = np.random.default_rng(2007)
    body = Strip(X, MATERIAL, modes)
    x = X + rng.normal(scale=0.002, size=X.shape)
    x[..., 0] *= 1.046
    x[..., 1] -= x[..., 0] * 0.02
    # XPLT から組み立てた配列は節点番号順に連続しているとは限らない。
    state = body.evaluate(np.asfortranarray(x))
    assert state.residual > 0.01
    if modes in ((), ("tt",), PARTS):
        energy = shell_energy(np.array([X, x]), MATERIAL, ans=modes == PARTS, normal_only=modes == ("tt",))
        assert state.energy == pytest.approx(energy[-1], abs=2e-13)
    assert state.geometric_j == pytest.approx(list(minimum_states(np.stack((X, x))))[-1]["J_raw"], abs=1.0e-12)
    np.testing.assert_allclose(state.forces.sum((0, 1, 2)), 0, atol=3e-13)
    np.testing.assert_allclose(np.cross(x, state.forces).sum((0, 1, 2)), 0, atol=3e-13)
    K = state.tangent.toarray()
    np.testing.assert_allclose(K, K.T, atol=2e-13)
    delta = rng.normal(size=x.shape)
    delta[~body.free] = 0
    h = 2.0e-7
    plus, minus = [body.evaluate(x + s * h * delta, tangent=False) for s in (1, -1)]
    assert (plus.energy - minus.energy) / (2 * h) == pytest.approx(np.sum(state.forces * delta), abs=1.0e-8)
    np.testing.assert_allclose(
        ((plus.forces - minus.forces) / (2 * h))[body.free], K @ delta[body.free], rtol=1.0e-7, atol=1.0e-7
    )
    rotated = x @ np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) + [4.0, -2.0, 1.0]
    r = body.evaluate(rotated)
    assert state.energy == pytest.approx(r.energy, abs=1.0e-12)
    np.testing.assert_allclose(r.forces, state.forces[..., [1, 2, 0]], atol=2.0e-11)


@pytest.mark.parametrize("modes", ALL)
def test_dirichlet_solution_with_patch_reactions(modes):
    X = strip()
    # ν = 0 の一様な軸伸び。側縁が自由なまま解析解と一致する。
    E, ksi = 6.0, 144.0
    lam = 1.03
    q = lam**2 - 1
    force = 0.72 * 0.62 * (0.5 * E * (lam - 1 / lam) + 2 * ksi * lam * q**2 * np.exp(q**3))
    body = Strip(X, (E, 0, ksi), modes)
    x = X.copy()
    x[:, :, -1, 0] *= lam
    s = body.solve(x)
    assert s.residual <= 1e-9
    np.testing.assert_allclose(s.xyz[~body.free], x[~body.free], atol=0, rtol=0)
    np.testing.assert_allclose(s.xyz, X * [lam, 1.0, 1.0], atol=1.0e-8)
    np.testing.assert_allclose(s.forces[:, :, 0].sum((0, 1)), [-force, 0, 0], atol=1.0e-8)
    np.testing.assert_allclose(s.forces[:, :, -1].sum((0, 1)), [force, 0, 0], atol=1.0e-8)
    assert np.linalg.eigvalsh(s.tangent.toarray()).min() > 0


def test_refuses_inversion_bad_component_and_incomplete_solve():
    X = strip()
    with pytest.raises(ValueError, match="成分"):
        Strip(X, MATERIAL, ("rr",))
    with pytest.raises(ValueError, match="基準体積"):
        Strip(X[::-1], MATERIAL)
    body = Strip(X, MATERIAL, PARTS)
    with pytest.raises(ValueError, match="反転"):
        body.evaluate(X[::-1])
    with pytest.raises(RuntimeError, match="未収束"):
        body.solve(X * 1.01, max_steps=0)


def tool(name):
    import runpy
    from pathlib import Path

    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / name))


def test_prescribed_ends_honor_explicit_zero_at_fixed_tip():
    prescribed = tool("check-pip-projection.py")["prescribed_ends"]
    X = strip()
    parent = np.array([X, X.copy()])
    parent[1, :, :, 0] += 0.008
    parent[1, :, :, -1] += 1.49e-7
    for mode in ("short", "rigid", "global", "observed"):
        fixed = mode in ("short", "rigid")
        ends = prescribed(X, parent, mode)
        np.testing.assert_allclose(ends[1, :, :, 0], parent[1, :, :, 0], atol=1.0e-12, rtol=0)
        np.testing.assert_allclose(
            ends[1, :, :, -1], X[:, :, -1] if fixed else parent[1, :, :, -1], atol=1.0e-12, rtol=0
        )
        body = Strip(X, MATERIAL, PARTS)
        state, extra = body.advance(X, ends[1])
        assert state.residual <= 1.0e-9 and extra == 0
        np.testing.assert_array_equal(state.xyz[:, :, [0, -1]], ends[1])
        with pytest.raises(ValueError, match="両端"):
            body.advance(X, ends[1, :, :, :1])


@pytest.mark.parametrize("parts", [(), PARTS])
@pytest.mark.parametrize("stretch", [1.0, 0.7])
def test_tangent_sign_and_eigendirection_against_full_matrix(parts, stretch):
    stability = tool("check-pip-stability.py")
    X = strip()
    body = Strip(X, MATERIAL, parts)
    point = body.evaluate(X * [stretch, 1.0, 1.0])
    exact = np.linalg.eigvalsh(point.tangent.toarray())[0]
    lam, v, error = stability["min_eigenpair"](body, point)
    assert (lam < 0) == (stretch < 1.0)
    assert error < 1.0e-9
    assert lam == pytest.approx(exact, abs=1.0e-11)
    assert not v[~body.free].any()
    assert np.linalg.norm(v) == pytest.approx(1.0, abs=2.0e-13)
    probe = list(stability["perturb"](body, point, MATERIAL, bool(parts)))
    e = [abs(r[0]["curvature_error_N_per_mm"]) for r in probe]
    assert e[-1] < e[0] / 2 and e[-1] < 1.0e-4
    assert np.sign(probe[-1][0]["curvature_N_per_mm"]) == np.sign(exact)


def test_local_step_probe_changes_only_required_time_points():
    import xml.etree.ElementTree as ET

    branch = tool("check-pip-branch.py")
    root = ET.fromstring(
        '<febio_spec><Control><time_stepper><dtmax lc="1">0</dtmax></time_stepper></Control><LoadData><load_controller id="1"><points><pt>0,1</pt><pt>1,1</pt><pt>2,1</pt><pt>3,1</pt></points></load_controller><load_controller id="2"><points><pt>0,0</pt><pt>3,2</pt></points></load_controller></LoadData></febio_spec>'
    )
    times = branch["timeline"](root, np.arange(4), np.array([14, 15, 17, 19]), 4)
    np.testing.assert_array_equal(times, [0, 1, 1.25, 1.5, 1.75, 2, 3])
    assert [p.text for p in root.findall('LoadData/load_controller[@id="2"]/points/pt')] == ["0,0", "3,2"]
    with pytest.raises(ValueError, match="15°"):
        branch["timeline"](root, np.arange(4), np.array([14, 16, 17, 19]), 4)
