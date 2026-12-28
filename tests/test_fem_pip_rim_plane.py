"""共面への丸めは圧縮中の3接触に限定し、標準の釣り合いを再検査する。"""

from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip import fold, rim_plane

normal = np.array([0.0, 0.0, 1.0])


def patch():
    x = np.array([[1, 0, 4], [1, 1, 4], [0, 1, 4], [0, 0, 4], [0.75, 2, 4], [0.75, -1, 4.0]])
    x[:, :2] *= 0.001
    x[0, 2] += np.spacing(4)
    return x


def test_planar_rounding_audits_normals_and_preserves_nonplanarity():
    x = patch()
    assert not rim_plane.inside_cones(x, 0, normal)
    y = next(rim_plane.rounded_planes(x))
    assert np.all(abs(y - x) <= 6 * abs(np.spacing(x)))
    assert rim_plane.inside_cones(y, 0, normal)
    assert all(rim_plane.inside_cones(y, j, normal) for j in range(4))
    z = x.copy()
    z[0, 2] += 1e-10
    assert not list(rim_plane.rounded_planes(z))
    z = y.copy()
    z[4:] = z[4]
    assert not rim_plane.inside_cones(z, 0, normal)
    z[4:] = y[4:] + [1, 0, 0]
    assert not rim_plane.inside_cones(z, 0, normal)
    assert not list(rim_plane.rounded_planes(np.ones_like(x)))
    with pytest.raises(ValueError):
        next(rim_plane.rounded_planes(x.astype(np.float32)))
    with pytest.raises(ValueError):
        rim_plane.inside_cones(x, -1, normal)


def contacts():
    hinge = object.__new__(fold.RimEdges)
    hinge.ids = np.array([[6, 5, 4, 7, 3, 2, 1, 0], [6, 5, 4, 7, 8, 3, 0, 9], [6, 5, 4, 7, 3, 2, 1, 0]])
    hinge.coords = np.array([[0, 0, 0, 0, k] for k in (-38, -39, -39)])
    hinge.tendon_start = 0
    hinge.width_start = 1
    hinge.tendon_edges = SimpleNamespace(
        start=0, ridges=SimpleNamespace(compute=lambda x: None, interior=np.array([True]), n=-normal[None])
    )
    hinge.crossings = SimpleNamespace(compute=lambda x: None, use=np.array([True, True]), n=np.stack([normal, normal]))
    hinge.eligible = lambda y: np.array([y[0, 2] == y[1, 2], True, True])
    hinge.gaps = lambda y: np.zeros(3)
    return hinge


def test_three_contacts_require_two_matching_transverse_edges_of_same_patch():
    h = contacts()
    mu = np.full(3, 0.001)
    assert fold.width_fans(h, None, mu)[0][0] == (0, 1, 2)
    for i in range(3):
        loads = mu.copy()
        loads[i] = 0
        assert not fold.width_fans(h, None, loads)
    h.crossings.use[1] = False
    assert not fold.width_fans(h, None, mu)
    h = contacts()
    h.ids[1, 1] = 11
    assert not fold.width_fans(h, None, mu)
    h = contacts()
    h.tendon_edges.ridges.interior[0] = False
    assert not fold.width_fans(h, None, mu)
    h = contacts()
    h.crossings.n[1] *= -1
    assert not fold.width_fans(h, None, mu)


def test_only_balanced_representable_positions_at_free_nodes_can_be_returned(monkeypatch):
    h = contacts()
    mu = np.full(3, 0.001)
    x = np.vstack([patch(), np.zeros((4, 3))])
    state = SimpleNamespace(x=x)

    def evaluate(y, tangent=False):
        assert not tangent
        return SimpleNamespace(x=y)

    model = SimpleNamespace(movable=np.arange(6), evaluate=evaluate)
    fans = fold.width_fans(h, x, mu)

    def predict():
        return fold._planar_step(model, h, state, mu, fans, 1e-4)

    monkeypatch.setattr(fold, "errors", lambda *a: (1e-9, 0.0))
    assert predict() is None
    monkeypatch.setattr(fold, "errors", lambda *a: (1e-11, 0.0))
    y, row = predict()
    assert row["nodes"] == list(range(6))
    assert np.array_equal(x[:6], patch())
    assert np.array_equal(np.asarray(row["after"]), y[:6])
    assert h.eligible(y).all()
    assert np.array_equal(y[6:], x[6:])
    model.movable = np.arange(5)
    assert predict() is None
    model.movable = np.arange(6)
    h.gaps = lambda y: np.full(3, 1.01e-10)
    assert predict() is None
    h.gaps = lambda y: np.zeros(3)
    h.eligible = lambda y: np.array([True, True, False])
    assert predict() is None
