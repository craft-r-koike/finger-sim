"""中央索と剛体の接触で表面の法線応力を用いたときの検算。"""

import runpy
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip.constitutive import response

pytest.importorskip("scipy")
api = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-trace.py"))
Trace = api["Trace"]


def patch():
    w, v, u = np.meshgrid([0.0, 0.1, 0.2], [0.0, 0.4, 1.0], [0.0, 0.25, 0.8, 1.0], indexing="ij")
    reference = np.stack((u, v, w), -1)
    face = np.array([[[-2.0, -2.0, 0.0], [6.0, -2.0, 0.0], [-2.0, 6.0, 0.0]]])
    return reference, face


@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0])
def test_compressed_flat_punch_pressure_is_independent_of_stabilization_at_zero_gap(alpha):
    # 均質変形で接触面を動かさず、内部節点を圧縮して既知の面力を生じさせる。
    g, b = patch()
    model = Trace(g, b)
    F = np.diag([1.0, 1.0, 0.95])
    p = -response(F[None, None], np.array([[1.0, 0.0, 0.0]]), 6.0, 0.3, 144.0)[0][0, 0, 2, 2]
    assert p > 0
    s = model.evaluate(model.X @ F, alpha)
    np.testing.assert_allclose(s.contact.sum(0), [0, 0, -p], atol=5e-12, rtol=0)
    np.testing.assert_allclose(s.trace[:, 1], p * s.trace[:, 0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(s.trace[:, 8], s.trace[:, 1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(s.trace[:, 9], 0.0, atol=1e-15, rtol=0)
    # 横ひずみを拘束しているため、側面の縁には Lamé 定数に応じた反力も生じる。
    base = (s.contact + s.internal)[model.grid[0]]
    np.testing.assert_allclose(base[..., 2], 0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(base[1:-1, 1:-1], 0, atol=1e-12, rtol=0)
    lateral = model.lam * np.log(0.95) * 0.05
    for side, sign in ((0, -1), (-1, 1)):
        np.testing.assert_allclose(base[:, side, 0].sum(), sign * lateral, atol=1e-12, rtol=0)
        np.testing.assert_allclose(base[side, :, 1].sum(), sign * lateral, atol=1e-12, rtol=0)
    off = model.evaluate(model.X @ F + [0.0, 0.0, 0.01], alpha)
    assert not off.contact.any() and not off.trace[:, 0].any()
    stretched = model.evaluate(model.X @ np.diag([1.0, 1.0, 1.05]), alpha)
    assert not stretched.contact.any()


@pytest.mark.parametrize("prune", [True, False])
def test_line_cut_carries_separated_load_without_removing_it(prune):
    g, b = patch()
    beta = 0.012
    b[..., 2] = beta * (b[..., 0] - 0.7)
    model = Trace(g, b, prune=prune)
    F = np.diag([1.0, 1.0, 0.95])
    p = -response(F[None, None], np.array([[1.0, 0.0, 0.0]]), 6.0, 0.3, 144.0)[0][0, 0, 2, 2]
    k = 21 * 6 / 0.2
    length = p / (k * beta)
    assert 0.01 < length < 0.2
    s = model.evaluate(model.X @ F)
    # x0=.7-length。接触力のうち離隔側の区間も面積で重み付けする。
    active = 0.3 + length
    load = k * beta * active**2 / 2
    np.testing.assert_allclose(s.trace[:, 0].sum(), active, atol=1e-10)
    np.testing.assert_allclose(s.trace[:, 1].sum(), load, atol=1e-10)
    np.testing.assert_allclose(s.trace[:, 6].sum(), p * length / 2, atol=1e-10)
    np.testing.assert_allclose(s.trace[:, 8].sum(), p * active, atol=1e-10)
    np.testing.assert_allclose(s.contact.sum(0), [0, 0, -load], atol=1e-10)


@pytest.mark.parametrize("scale", [0.0, 1.0])
def test_trace_tangent_includes_orientation_stretch_and_inner_nodes(scale):
    g, b = patch()
    g[..., 2] += g[..., 0] * g[..., 1] * 0.006
    b[..., 2] = 0.015 + 0.002 * b[..., 0]
    model = Trace(g, b, scale=scale)
    rng = np.random.default_rng(729)
    x = (
        model.X @ np.array([[1.04, 0.02, 0.001], [0.01, 1.01, 0.002], [0.03, -0.05, 0.94]])
        + rng.normal(size=model.X.shape) * 1e-4
    )
    state = model.evaluate(x)
    assert np.all(state.trace[:, 1] > 0)
    for ids in (model.movable, model.grid[1, :, 1:-1]):
        direction = np.zeros_like(x)
        direction[ids] = rng.normal(size=direction[ids].shape)
        delta = 8e-8
        a, b = [model.evaluate(x + sign * delta * direction, tangent=False) for sign in (1, -1)]
        finite = (a.residual - b.residual) / (2 * delta)
        np.testing.assert_allclose(state.tangent @ direction[model.movable].ravel(), finite, atol=2e-7, rtol=3e-7)
        if ids.ndim == 2:
            assert bool(np.max(np.abs(a.contact - b.contact)) > 1e-10) == bool(scale)
    if not scale:
        base = api["strip"]["Patch"].evaluate(model, x)
        np.testing.assert_allclose(base.pressure[:, [0, 1, 4]], state.pressure[:, [0, 1, 4]], atol=2e-9, rtol=2e-9)
        np.testing.assert_allclose(base.residual, state.residual, atol=2e-10, rtol=2e-10)


def test_rotated_displacement_constraint_and_invalid_mesh():
    g, b = patch()
    b[..., 2] = 0.00035
    m = Trace(g, b)
    s, _ = m.solve(m.X, 1)
    assert s.error < 1e-9
    Q = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    v = np.array([0.8, -1.0, 1.3])
    r = Trace(g @ Q + v, b @ Q + v)
    t, _ = r.solve(r.X, 1)
    np.testing.assert_allclose(s.x @ Q + v, t.x, atol=1e-10, rtol=0)
    np.testing.assert_allclose(s.trace[:, [0, 1, 4, 8, 9]], t.trace[:, [0, 1, 4, 8, 9]], atol=1e-10, rtol=0)
    with pytest.raises(ValueError):
        Trace(g, b, segments=0)
    with pytest.raises(ValueError):
        Trace(g, b, scale=1.5)
    with pytest.raises(FloatingPointError):
        m.evaluate(m.X @ np.diag([1.0, -1.0, 1.0]))


def test_trace_comparisons_grade_only_adjacent_levels_of_the_same_method():
    from dataclasses import replace

    check = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "summarize-pip-trace.py"))
    c = check["Case"](1, 1, 1, 4, 4, 1, 0, 1, True, 0.5)
    assert c.refine("plane") == replace(c, width=2, length=2)
    assert c.refine("width").refine("plane") is None
    assert c.refine("scale") is None and c.refine("prune") is None
    assert c.refine("segments").refine("segments").segments == 16
    assert c.refine("order").refine("order") is None
    assert c.refine("penalty") == replace(c, penalty=1)
    for field, value in (
        ("pn", 1),
        ("order", 4.0),
        ("width", True),
        ("segments", 12),
        ("penalty", True),
        ("scale", 0.2),
        ("prune", 0),
    ):
        with pytest.raises(ValueError):
            replace(c, **{field: value})


def test_trace_reference_requires_same_history_contact_and_fields(tmp_path):
    import json
    from dataclasses import asdict

    check = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "summarize-pip-trace.py"))
    verify = check["check_reproduction"]
    c = check["Case"](1, 1, 1, 4, 4, 1, 0, 0, True, 1)
    grid = [3, 3, 4, 3]
    meta = dict(model=asdict(c), parent=dict(mandatory=3), grid=grid, steps=[1, 2])
    baseline = dict(
        parent=meta["parent"],
        grid=grid,
        steps=[0, 1, 2],
        penalties=[1],
        conditions=dict(depth=1, width=1, length=1, bone_parts=1, pn=0, order=4, material="inherited", span="middle"),
    )
    (tmp_path / "source.json").write_text(json.dumps(baseline))
    table = tmp_path / "strip.csv"
    table.write_text(
        "step,angle_deg,phase,penalty,accepted,violations,face_id,p95_MPa,load_N\n"
        "0,0,preload,1,True,,,,0\n1,2,flexion,1,True,,2,0.6,1\n2,0,extension,1,True,,,,0\n"
    )
    pos = np.zeros((3, *grid))
    np.save(tmp_path / "positions-1.npy", pos)
    rows = check["read"](table)[1:]
    assert max(verify(tmp_path, meta, rows, pos[1:]).values()) == 0
    for key, value in (
        ("face_id", "3"),
        ("p95_MPa", ""),
        ("load_N", "1.002"),
        ("phase", "extension"),
        ("p95_MPa", "0.602"),
    ):
        with pytest.raises(ValueError):
            verify(tmp_path, meta, [rows[0] | {key: value}, rows[1]], pos[1:])
    with pytest.raises(ValueError):
        verify(tmp_path, meta, rows, pos[1:] + 1.0e-5)
    with pytest.raises(ValueError):
        verify(tmp_path, meta, rows, pos)
    with pytest.raises(ValueError):
        verify(tmp_path, meta | dict(model=meta["model"] | dict(scale=1)), rows, pos[1:])
    (tmp_path / "source.json").write_text(json.dumps(baseline | dict(steps=[1, 2])))
    with pytest.raises(ValueError):
        verify(tmp_path, meta, rows, pos[1:])
