"""背側の独立立体解。接触エネルギー、接線と内力仕事を別々に確認する。"""

from __future__ import annotations

import runpy
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.linalg import norm

from fingersim.fem.pip.model import PipCase, make_pip
from fingersim.fem.pip.seam import Barrier, exterior, surface_map

audit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/summarize-pip-dorsal.py"))
api = audit["api"]
cpp = pytest.mark.skipif(not shutil.which("c++"), reason="C++17 が必要です")


def block():
    grid = np.arange(8, dtype=np.int32).reshape(2, 2, 2)
    return np.indices((2, 2, 2), float)[::-1].reshape(3, -1).T.copy(), grid


def test_matching_quad_only():
    _, g = block()
    h = g + 8
    assert len(exterior([g, h], 16)) == 12
    h[:, :, 0] = g[:, :, 1]
    faces = exterior([g, h], 16)
    assert len(faces) == 10
    assert not np.isin(faces, g[:, :, 1]).all(1).any()
    for grids in ([], [g, g], [g, g, g], [g, h[:, ::-1]], [g[::-1], h], [g.astype(float)], [g + 9], [g * 0]):
        with pytest.raises(ValueError):
            exterior(grids, 16)


def test_bilinear_centers_conserve_work():
    x, g = block()
    panels = exterior([g], len(x))
    p, e, f = surface_map(panels, len(x))
    assert (len(e), len(f)) == (36, 24)
    np.testing.assert_allclose((p @ x)[8:], x[panels].mean(1))
    rng = np.random.default_rng(2)
    forces = rng.normal(size=(p.shape[0], 3))
    displ = rng.normal(size=x.shape)
    assert np.sum(forces * (p @ displ)) == pytest.approx(np.sum((p.T @ forces) * displ))
    np.testing.assert_allclose(np.cross(p @ x, forces).sum(0), np.cross(x, p.T @ forces).sum(0))


def test_carriage_and_predictor():
    p = api["carriage"](3, 5)
    x = np.arange(10, dtype=float)
    f = np.arange(24, dtype=float).reshape(-1, 3)
    du = (p @ x).reshape(-1, 3)
    assert (du[3:] == [9, 0, 0]).all()
    assert (p.T @ f.ravel())[-1] == f[3:, 0].sum()
    assert x @ (p.T @ f.ravel()) == np.sum(f * du)
    c = SimpleNamespace(times=[0, 1, 2, 3, 4], angles=[0, 0, 2, 3, 1], forces=[0, 1, 1, 1, 1])
    assert api["secant"](c, 0, 0.5, 1) == 1
    assert api["secant"](c, 0, 1, 2) == 0
    assert api["secant"](c, 1, 2, 3) == 0.5
    assert api["secant"](c, 2, 3, 4) == -2
    with pytest.raises(ValueError):
        api["secant"](c, 1, 1, 2)
    with pytest.raises(ValueError):
        api["carriage"](0, 5)


def contact_pair():
    x, g = block()
    # 片側で角の最近点だけを接触させる。最近点が切り替わる箇所での数値微分を避ける。
    y = x.copy()
    y[:, 2] += 0.2 * x[:, 0] + 0.25 * x[:, 1]
    pair = np.vstack([x, y + [0.2, 0.35, 1.2]])
    trial = pair.copy()
    trial[8:, 2] -= 0.18
    return pair, trial, [g, g + 8]


@pytest.mark.parametrize("improved", [False, True])
@pytest.mark.parametrize("bone", [False, True])
def test_ipc_energy_tangent_and_ccd(improved, bone):
    pytest.importorskip("ipctk")
    X, x, grids = contact_pair()
    obstacle = None
    if bone:
        g = grids.pop()[0]
        obstacle = g.ravel()[[[0, 1, 2], [1, 3, 2]]]
    b = Barrier(X, grids, 0.05, 1.0, obstacle=obstacle, improved=improved)
    far = b.evaluate(X)
    assert far.energy == 0 and far.count == 0 and far.separation is None
    assert b.max_step(X, x) == 1 and not b.intersects(x)
    s = b.evaluate(x)
    assert s.count > 0 and s.energy > 0
    assert s.separation == pytest.approx(0.02)
    np.testing.assert_allclose(s.force.sum(0), 0, atol=1e-12)
    np.testing.assert_allclose(np.cross(x, s.force).sum(0), 0, atol=1e-12)
    assert s.force[8:, 2].sum() < 0
    dx = np.random.default_rng(42).normal(size=x.shape)
    h = 1e-7
    a, c = [b.evaluate(x + q * h * dx, tangent=False) for q in [-1, 1]]
    assert (c.energy - a.energy) / (2 * h) == pytest.approx(np.sum(s.force * dx), rel=1e-7)
    np.testing.assert_allclose(((c.force - a.force) / (2 * h)).ravel(), s.tangent @ dx.ravel(), atol=1e-7, rtol=2e-7)
    projected = b.evaluate(x, project=True)
    np.testing.assert_allclose(s.force, projected.force)
    assert dx.ravel() @ (projected.tangent @ dx.ravel()) >= -1e-12
    y = x.copy()
    y[8:, 2] -= 0.05
    assert b.intersects(y) and 0 < b.max_step(x, y) < 1
    with pytest.raises(ValueError, match="交差"):
        Barrier(y, grids, 0.05, 1.0, obstacle=obstacle)
    with pytest.raises(ValueError):
        b.evaluate(y * np.nan)


def test_ipc_scaling():
    pytest.importorskip("ipctk")
    X, x, grids = contact_pair()

    def state(length, pressure):
        return Barrier(length * X, grids, 0.05 * length, pressure).evaluate(length * x)

    s = state(1.0, 1.0)
    t = state(3.0, 2.0)
    assert t.energy == pytest.approx(54 * s.energy)
    np.testing.assert_allclose(t.force, 18 * s.force, atol=1e-12)
    np.testing.assert_allclose(t.tangent.toarray(), 6 * s.tangent.toarray(), atol=1e-11)


@cpp
def test_full_dorsal_solid():
    d = make_pip(PipCase(variant="central-release", solid_layers=2, section_order=4, tensor_penalty=True))
    m = api["Dorsal"](d)
    start, count = m.equilibrium(m.X, 0.0)
    assert start.error < 1e-10 and count == 0
    state, count = m.equilibrium(m.X, 1.0, start.x)
    assert state.error < 1e-9 and 0 < count <= 32 and state.x[m.grip[0], 0] < m.X[m.grip[0], 0]
    assert max(abs(v) for k, v in audit["forces"](m, state, 0.0)[0].items() if k != "holding_N_mm") < 1e-7
    rng = np.random.default_rng(94)
    p = rng.normal(size=state.residual.shape)
    p /= norm(p)
    dx = np.zeros_like(state.x)
    dx[m.movable] = (m.P @ p).reshape(-1, 3)
    x = state.x
    h = 1e-7
    a, b = [m.evaluate(x + sign * h * dx, tangent=False) for sign in (-1, 1)]
    diff = (b.residual - a.residual) / (2 * h)
    assert norm(diff - state.tangent @ p) < 1e-5 * norm(diff)
    assert audit["material"](m, state, {}) > 0
    with pytest.raises(ValueError):
        m.prescribe(x.copy(), -1.0)
    with pytest.raises(FloatingPointError):
        m.evaluate(x[:-1])
    with pytest.raises(api["Cutback"]):
        m.equilibrium(m.X, 1.0, maxit=0)


def test_work_mismatch_is_not_hidden():
    a = np.array([0.0, 0.1])
    zero = np.zeros_like(a)
    values = dict(
        support_step_N_mm=a,
        elastic_energy_N_mm=zero,
        barrier_N_mm=zero,
        penalty_N_mm=a,
        solid_step_N_mm=zero,
        bone_step_N_mm=a,
        ipc_step_N_mm=zero,
    )
    result = audit["work"](values)
    assert not result["ok"] and result["with_penalty_peak_N_mm"] == 0
    with pytest.raises(ValueError):
        audit["work"]({**values, "bone_step_N_mm": zero})


def test_nonfinite_and_missing_fields_rejected():
    with pytest.raises(ValueError):
        audit["check_row"]({"x": "nan"}, {"x": 1})
    with pytest.raises(ValueError):
        audit["check_row"]({"x": "0"}, {"x": None})
    with pytest.raises(ValueError):
        audit["check_row"]({"x": "3"}, {"x": 2})


turn = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/check-pip-turn.py"))


def test_point_control_does_not_add_a_reaction():
    from scipy.sparse import csc_matrix

    station = turn["Station"](0, 1, np.zeros(3), np.array([0.0, 0.6, 0.8]))
    a = np.array([[2.0, 0.9, 0], [0, 1.0, 0.1], [1.0, 0.0, 0.15]])
    rhs = np.array([0.3, -0.2, 0.1])
    speed = np.array([-1.0, 2.0, -0.5])
    v, t = turn["direction"](csc_matrix(a), rhs, speed, station)
    np.testing.assert_allclose(a @ v + speed * t, -rhs)
    assert abs(v @ station.axis) < 1e-12
    with pytest.raises(turn["Cutback"]):
        turn["direction"](csc_matrix(a), rhs, np.zeros(3), station)


def test_follow_turn_through_a_maximum_of_the_angle():
    from scipy.sparse import csc_matrix

    class Model:
        d = SimpleNamespace(case=SimpleNamespace(times=[0, 10], angles=[0, 90], preload=0))
        free = movable = np.array([0])
        P = np.eye(3)
        max_step = staticmethod(lambda x, y: 1.0)
        intersects = staticmethod(lambda x: False)

        def prescribe(self, x, t):
            self.t = t

        def evaluate(self, x, *, tangent):
            y = x[0, 0]
            r = x[0].copy()
            r[0] = y * y + self.t - 5.0
            k = csc_matrix(np.diag([2 * y, 1.0, 1.0])) if tangent else None
            return SimpleNamespace(x=x, error=norm(r), residual=r, tangent=k)

    m = Model()

    def point(x):
        return turn["Point"](5 - x * x, np.array([[x, 0.0, 0.0]]))

    previous, seed = point(-0.35), point(-0.2)
    station = turn["Station"].select(m, previous.x, seed.x)
    a = turn["solve"](m, station, previous, seed, 0.15)
    b = turn["solve"](m, station, seed, a, 0.15)
    assert a.t > seed.t and b.t < a.t
    assert a.t == pytest.approx(point(-0.05).t) and b.t == pytest.approx(point(0.1).t)
    assert b.x[0, 0] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        turn["interpolate"](a, b, 6.0)
    with pytest.raises(ValueError):
        turn["Station"].select(m, b.x, b.x)


load = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/check-pip-turn-load.py"))


@pytest.mark.parametrize("k", (-3.0, 4.0))
def test_probe_uses_free_lateral_motion(k):
    from scipy.sparse import csc_matrix

    station = turn["Station"](0, 0, np.zeros(3), np.array([1.0, 0.0, 0.0]))
    c = load["vector"](station, 3)
    # y が自由に動くため縮約した剛性は Kxx − Kxy Kyx / Kyy。
    matrix = csc_matrix(np.array([[k + 1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 2.0]]))
    dx, ke = load["response"](matrix, c)
    np.testing.assert_allclose(dx, [1.0, -1.0, 0.0])
    assert ke == pytest.approx(k)

    class Model:
        movable = np.arange(1)
        P = np.eye(3)
        max_step = staticmethod(lambda x, y: 1.0)
        intersects = staticmethod(lambda x: False)
        sync_carriage = staticmethod(lambda x: None)

        def evaluate(self, x, tangent=True):
            return SimpleNamespace(x=x, residual=matrix @ x.ravel(), tangent=matrix)

    m = Model()
    _, _, err, value = load["reaction"](m, m.evaluate(np.zeros((1, 3))), station, 0.001)
    assert err < 1e-12 and value == pytest.approx(0.001 * k)


@cpp
def test_conservative_contact_has_consistent_potential():
    pytest.importorskip("ipctk")
    d = make_pip(PipCase(variant="central-release", solid_layers=2, section_order=4, tensor_penalty=True))
    m = api["Dorsal"](d, distance=0.01, bone_distance=0.03, improved=True)
    s, count = m.equilibrium(m.X, 1.0, potential=True)
    assert s.error < 1e-9 and count > 0
    du = s.x[m.aux] - m.X[m.aux]
    np.testing.assert_allclose(du[:, 0], s.x[m.grip[0], 0] - m.X[m.grip[0], 0], atol=1e-14)
    np.testing.assert_allclose(du[:, 1:], 0, atol=1e-14)

    # 把持力と全把持点の和の両方を仕事に加えない。
    def variation(h):
        x = m.X.copy()
        x[m.grip, 0] += h
        m.prescribe(x, 1.0)
        return m.potential(m.evaluate(x, tangent=False))

    h = 1e-6
    assert (variation(h) - variation(-h)) / (2 * h) == pytest.approx(m.evaluate(m.X).residual[-1], abs=1e-8)
    assert not s.obstacle.count and not s.barrier.count
    for options in (dict(trust=-1.0), dict(trust=0.0)):
        with pytest.raises(ValueError):
            m.equilibrium(m.X, 1.0, **options)
    with pytest.raises(ValueError):
        api["Dorsal"](d, bone_distance=0.01)


def test_interrupted_timeline_is_never_a_cycle():
    validate = audit["validate_times"]
    c = SimpleNamespace(times=np.arange(4, dtype=float))
    src = dict(start=0, end=3, substeps=2)
    t = np.r_[0.0, 0.5, 1.0, 1.25, 1.5, 2.0, 2.25]
    np.testing.assert_array_equal(validate(c, src, t, None), [0, 2, 5])
    for x in (t[1:], np.delete(t, 1), np.r_[t, 2.25], np.r_[t, 2.5, 3.0], np.r_[t, np.nan], t[:1]):
        with pytest.raises(ValueError):
            validate(c, src, x, None)
    with pytest.raises(ValueError):
        validate(c, src, t, dict(steps=len(t)))
    np.testing.assert_array_equal(validate(c, src, np.r_[t, 2.5, 3.0], dict(steps=len(t) + 2)), [0, 2, 5, 8])


def test_descent_only_changes_search_direction():
    from scipy.sparse import csc_matrix

    rng = np.random.default_rng(715)
    n = 25
    lower = np.eye(n) + np.tril(rng.normal(size=(n, n)) * 0.02, -1)
    diag = np.linspace(-2.5, 2, n)
    K = csc_matrix((lower * diag) @ lower.T)
    r = rng.normal(size=n)
    newton, count = api["direction"](K, r)
    np.testing.assert_allclose(K @ newton, -r, atol=1e-11)
    assert count == 0
    descent, count = api["direction"](K, r, True)
    assert descent @ r < 0 and count == (diag < 0).sum() and count > 8
    positive = csc_matrix((lower * abs(diag)) @ lower.T)
    exact, count = api["direction"](positive, r, True)
    np.testing.assert_allclose(positive @ exact, -r, atol=1e-11)
    assert count == 0
    K[3, 2] += 0.01
    with pytest.raises(RuntimeError):
        api["direction"](K, r, True)


def test_viewer_checks_input_xplt_and_history(tmp_path):
    import json

    from fingersim.fem.worker import digest

    ui = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/render-pip-turn.py"))
    src = tmp_path / "source.json"
    log = tmp_path / "steps.csv"
    expected = dict(case="x", input="same", xplt="original")
    src.write_text(json.dumps(expected))
    log.write_text("placeholder")
    manifest = dict(source=digest(src), prefix=digest(log))
    ui["trace"](expected, tmp_path, manifest)
    for k in expected:
        with pytest.raises(ValueError):
            ui["trace"](expected | {k: "different"}, tmp_path, manifest)
    log.write_text("changed")
    with pytest.raises(ValueError):
        ui["trace"](expected, tmp_path, manifest)
