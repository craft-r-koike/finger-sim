"""接線の楕円性と、応力の掛かる体積変化を区別する。"""

from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip import junction
from fingersim.fem.pip import rim_curvature as kc
from fingersim.fem.pip import rim_ellipticity as el
from fingersim.fem.pip.constitutive import CORNERS
from fingersim.fem.pip.transition import Transition


@pytest.mark.parametrize("mix", [None, "fiber", "matrix", "both"])
def test_rank_one_bound_for_compressed_and_inhomogeneous_materials(mix):
    rng = np.random.default_rng(72)
    f = np.eye(3) + 0.09 * rng.normal(size=(2, 31, 3, 3))
    f[:, :, 1] *= np.linspace(0.02, 1.1, 31)[None, :, None]
    axis = np.eye(3)[:2]
    phase = None
    if mix:
        phase = Transition.__new__(Transition)
        phase.axis = axis
        phase.ksi = 144.0 if mix in ("fiber", "both") else 0.0
        phase.matrix_depth = 0.0 if mix == "fiber" else 0.25
        phase.matrix_modulus = 6.0 if phase.matrix_depth else 0.0
    g = SimpleNamespace(axis=axis, transition=phase, compression=2.0, distortion=0.25)
    factor = np.ones(f.shape[:2])
    fraction = rng.random(f.shape[:2]) if mix else None
    law = (6.0, 0.3, 0.0)
    for rank_one in (False, True):
        d = rng.normal(size=f.shape)
        if rank_one:
            d = d[..., :1] @ d[..., :1, :]
        exact = kc.mixed(f, d, g, slice(None), law, factor, fraction)
        low, parts = el.values(f, d, g, law, factor, fraction, exact[..., -2:].sum(-1))
        assert np.min(low) >= 2.3
        np.testing.assert_allclose(parts[..., :5].sum(-1), exact[..., 1:].sum(-1), rtol=1e-9)
        if rank_one:
            np.testing.assert_allclose(el.second_det(f, d), 0, atol=1e-12)
            assert np.all(exact[..., 1:].sum(-1) >= low * kc.inner(d, d))


def test_rank_one_does_not_imply_positive_stiffness_for_rotation():
    f = np.eye(3)[None, None] * 0.63
    d = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]]) @ f
    g = SimpleNamespace(transition=None, compression=2.0, distortion=1.0)

    def evaluate(F):
        return el.values(F, d, g, (6.0, 0.3, 0.0), np.ones((1, 1)), None, np.zeros((1, 1)))

    bound, q = evaluate(f)
    assert bound.item() > 0
    assert q[0, 0, :4].sum() > 0 and q[0, 0, :5].sum() < 0
    # 大きな異方的膨張。保守的な下限が負の場合には丸め上げない。
    assert evaluate(np.diag([8.0, 0.5, 2.5])[None, None])[0].item() < 0
    with pytest.raises(ValueError):
        evaluate(-f)


def test_volume_change_through_internal_faces_of_warped_cells():
    rng = np.random.default_rng(755)
    points = np.stack(np.meshgrid(np.arange(3), np.arange(2), np.arange(2), indexing="ij"), -1).reshape(-1, 3)
    ids = ((CORNERS + 1) // 2) @ np.array([4, 2, 1])
    cells = np.stack((ids, ids + 4))
    X = points + 0.03 * rng.normal(size=points.shape)
    x = points + 0.09 * rng.normal(size=points.shape)
    v = rng.normal(size=x.shape)
    flux = el.volume_flux(x[cells], v[cells])
    assert flux[0, 1] == pytest.approx(-flux[1, 0])
    assert abs(flux[0, 1]) > 0.01

    # det F は3次までの多項式。対称な中心差分は二階係数を厳密に再現。
    def volumes(w):
        u = w[cells]
        return junction.integration(u, "gauss2")[1].sum(-1)

    exact = (volumes(x + 0.01 * v) + volumes(x - 0.01 * v) - 2 * volumes(x)) / 0.01**2
    np.testing.assert_allclose(flux.sum(-1), exact, atol=1.0e-10)
    pressures = np.array([2.0, -3.0])
    result = el.split_flux((1, 1, 2), flux, pressures)
    assert result["longitudinal_jumps"] == pytest.approx(5 * flux[0, 1])
    assert sum(result.values()) == pytest.approx(exact @ pressures)
    damaged = flux.copy()
    damaged[0, 1] += 0.1
    with pytest.raises(ArithmeticError):
        el.split_flux((1, 1, 2), damaged, pressures)
    g = SimpleNamespace(
        shape=(1, 1, 2), cells=cells, transition=None, compression=2.0, distortion=0.25, axis=np.eye(3)[:2]
    )
    law = (6.0, 0.3, 0.0)
    audit = el.Audit(SimpleNamespace(blocks=[g], laws=[law]))
    z = np.arange(2)
    grad, dv, _, _ = junction.integration(X[cells], "gauss2")
    f, d = (kc.gradient(r, cells, grad) for r in (x, v))
    factor = np.ones_like(dv)
    terms = kc.mixed(f, d, g, z, law, factor, None)
    audit.add(0, z, dv, f, d, factor, None, terms)
    bulk = (terms[..., 1:].sum(-1) * dv).sum()
    rows = audit.summary(x, v, bulk)
    assert rows[0]["flux_error_mm"] < 1.0e-12
    assert rows[0]["lower_MPa"] > 0
    terms[..., 1] += 1
    with pytest.raises(ArithmeticError):
        audit.add(0, z, dv, f, d, factor, None, terms)
