"""同一状態の二次変分をひずみエネルギーと応力から独立に照合する。"""

from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip import rim_curvature as kc
from fingersim.fem.pip.constitutive import response
from fingersim.fem.pip.transition import Transition


@pytest.mark.parametrize(
    "law",
    [(6.0, 0.3, 0.0, 2.0, 0.25), (6.0, 0.3, 144.0, 0.0, 0.0), (0.0, 0.3, 144.0, 0.0, 0.0), (6.0, 0.3, 0.0, 4.0, 1.0)],
)
def test_element_directional_stiffness_and_stress_term_in_rotated_frame(law):
    rng = np.random.default_rng(73)
    f = np.eye(3)[None, None] * np.array([0.5, 0.96, 1.1])[None, :, None, None] + 0.035 * rng.normal(size=(2, 3, 3, 3))
    d = rng.normal(size=f.shape)
    axis = np.eye(3)[:2]

    def work(s):
        F = f + s * d
        stress, _ = response(F, axis, *law)
        return np.linalg.det(F) * kc.inner(stress, d @ np.linalg.inv(F))

    h = 1e-5
    derivative = (work(-2 * h) - 8 * work(-h) + 8 * work(h) - work(2 * h)) / (12 * h)
    table = kc.density(f, d, axis, *law)
    np.testing.assert_allclose(table[..., 1:].sum(-1), derivative, rtol=5e-9, atol=2e-8)
    rotation = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    # 初期状態も回転させない限り、初期値を表す列だけは比較対象外。
    np.testing.assert_allclose(kc.density(rotation @ f, rotation @ d, axis, *law)[..., 1:], table[..., 1:], atol=1e-10)
    z = kc.density(np.broadcast_to(np.eye(3), f.shape), d, axis, *law)
    np.testing.assert_allclose(z[..., 0], z[..., 1:].sum(-1), atol=1e-10)
    np.testing.assert_allclose(z[..., 2::2], 0.0, atol=1e-14)


def test_rotating_compressed_state_geometric_stiffness_and_zero_linearized_strain():
    f = 0.6 * np.eye(3)[None, None]
    d = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]) @ f
    row = kc.row(kc.density(f, d, np.array([[1.0, 0, 0]]), 6, 0.3, 0.0, 2.0, 0.25)[0, 0])
    assert row["initial_N_mm"] == pytest.approx(0)
    assert row["material_N_mm"] == pytest.approx(0, abs=1e-12)
    assert row["volume_geometric_N_mm"] < 0 and row["matrix_geometric_N_mm"] < 0
    assert row["distortion_geometric_N_mm"] == pytest.approx(0)
    assert row["bulk_N_mm"] == pytest.approx(row["geometric_N_mm"])


def test_transition_avoids_exponential_overflow_where_no_tensile_fibers():
    t = Transition.__new__(Transition)
    t.axis = np.array([[1.0, 0.0, 0.0]])
    t.matrix_modulus = 6.0
    t.ksi = 144.0
    t.matrix_depth = 0.25
    g = SimpleNamespace(transition=t, compression=2.0, distortion=0.25, axis=t.axis)
    f = np.array([[np.diag([5.0, 1.0, 1.0]), np.diag([1.1, 0.8, 0.9])]])
    d = np.ones_like(f)
    a = np.array([[0.0, 0.5]])
    scale = np.ones_like(a)
    law = (6.0, 0.3, 0.0)
    with np.errstate(over="raise"):
        values = kc.mixed(f, d, g, slice(None), law, scale, a)

    def work(s):
        F = f + s * d
        stress, _ = t.evaluate(F, g, scale, slice(None), a)
        return np.linalg.det(F) * kc.inner(stress, d @ np.linalg.inv(F))

    np.testing.assert_allclose(values[..., 1:].sum(-1), (work(1e-6) - work(-1e-6)) / 2e-6, rtol=1e-8)
    assert values[0, 0, -1] == 0 and values[0, 1, -1] > 0


def test_only_active_normal_constraint_contributes_to_geometric_term():
    h = SimpleNamespace(
        ids=np.array([[0], [1]]),
        gradients=lambda x: np.array([[[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]]),
        hessian=lambda x, i: np.eye(3) * (i + 1),
    )
    x = np.zeros((2, 3))
    v = np.array([[0.0, 2.0, 0.0], [2.0, 1.0, 0.0]])
    assert kc.contact_curvature(h, x, v, np.array([3.0, 0.0])) == pytest.approx(-12)
    with pytest.raises(ValueError, match="接空間"):
        kc.contact_curvature(h, x, v, np.array([3.0, 1.0]))
    with pytest.raises(ValueError):
        kc.contact_curvature(h, x, v, np.array([-3.0, 0.0]))
