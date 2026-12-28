"""六面体の積分点で見えない局所圧縮。有限変形と検査対象の区別。"""

from __future__ import annotations

import numpy as np
import pytest

from fingersim.fem.pip.constitutive import CORNERS, gradients
from fingersim.fem.pip.volume import bound, determinants


def evaluate(coeff, points):
    def basis(t):
        return np.column_stack(((1 - t) ** 2, 2 * t * (1 - t), t * t))

    return np.einsum("ijk,ni,nj,nk->n", coeff, *map(basis, points.T))


def test_sample_and_bernstein_coefficients_reconstruct_the_entire_determinant():
    rng = np.random.default_rng(82)
    x = CORNERS[None] + rng.normal(size=(7, 8, 3)) * 0.18
    c, g = determinants(x)
    np.testing.assert_allclose(g, gradients(x)[1], rtol=1e-12, atol=1e-12)
    p = rng.uniform(size=(45, 3))
    w = 1 + (2 * p[:, None] - 1) * CORNERS
    grad = CORNERS * w[:, :, [1, 2, 0]] * w[:, :, [2, 0, 1]] / 8
    np.testing.assert_allclose(
        np.stack([evaluate(a, p) for a in c]),
        np.linalg.det(x.transpose(0, 2, 1)[:, None] @ grad),
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_fold_inside_hex_with_positive_volume_at_all_gauss_points_and_vertices(dim):
    # x=r, y=s*(r-.121), z=t*(r-.245). J is negative strictly between the roots.
    x = np.repeat(CORNERS[None].astype(float), 3, axis=0)
    y = x.copy()
    y[1, :, (dim + 1) % 3] *= x[1, :, dim] - 0.121
    y[1, :, (dim + 2) % 3] *= x[1, :, dim] - 0.245
    a, _ = determinants(x)
    b, g = determinants(y)
    assert np.min(g) > 0 and np.min(b[:, ::2, ::2, ::2]) > 0
    m = bound(a, b, tolerance=1e-9)
    assert m.index == 1 and m.lower <= -((0.245 - 0.121) ** 2) / 4 <= m.upper < 0
    assert m.upper - m.lower <= 1e-9
    assert m.location[dim] == pytest.approx(0.5915, abs=1.0e-5)
    with pytest.raises(RuntimeError):
        bound(a, b, max_depth=0)


def test_minimum_uses_relative_volume_and_same_material_coordinate_under_affine_map():
    p = CORNERS[None].astype(float)
    p[..., 0] += p[..., 0] * p[..., 1] * 0.45
    q = p @ np.array([[0, 1, 0], [-1, 0, 0], [0.1, 0.2, 0.85]]) + [20, -13, 8]
    a, _ = determinants(p)
    b, _ = determinants(q)
    assert np.ptp(a) > 0.5
    v = bound(a, b)
    assert v.upper == pytest.approx(0.85)
    assert v.lower == pytest.approx(0.85)
    assert v.iterations == 0
    with pytest.raises(ValueError, match="参照要素"):
        bound(-a, b)


def test_reference_with_negative_inner_coefficient_can_be_positive_after_subdivision():
    x = CORNERS[None].astype(float)
    y = x.copy()
    y[..., 1] = x[..., 0] * x[..., 1] - 0.08 * x[..., 2]
    y[..., 2] = x[..., 0] * x[..., 2] + 0.08 * x[..., 1]
    # Jref = r^2+.0064. A single negative Bernstein coefficient is not sufficient to reject.
    c, _ = determinants(y)
    assert c.min() < 0
    m = bound(c, c)
    assert m.lower == pytest.approx(1) and m.upper == pytest.approx(1)
    assert m.iterations > 0
