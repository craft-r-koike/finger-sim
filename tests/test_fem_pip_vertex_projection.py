"""双一次面の節点投影を消去式と幾何で独立に照合する。"""

import math
from fractions import Fraction

import numpy as np
import pytest

from fingersim.fem.pip import vertex_projection as vp

FLAT = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, 1, 0], [0.0, 1, 0]])
# 8 等分、圧縮抵抗を変えた試験の割線予測、候補 1713。原点を第1頂点に移した mm。
WALL = np.array(
    [
        [0.0, 0.0, 0.0],
        [-0.0030781150053629247, -0.0018036864535513342, -0.0025821405511337048],
        [0.0018356596906174971, -0.04815737087823857, 0.009001455211839371],
        [-0.00014927531615072098, -0.04691756958529547, 0.010929432629422031],
    ]
)
POINT = np.array([-0.0034023699813561237, -0.0058380846268677455, 0.00032132488986658103])
FOOT = np.array([0.794093371362952, 0.09897245672995794])


def bezier(x, t):
    n = len(x) - 1
    return sum(math.comb(n, k) * t**k * (1 - t) ** (n - k) * a for k, a in enumerate(x))


@pytest.mark.parametrize("n", [2, 5])
def test_exact_power_bernstein_and_children(n):
    x = [(-1) ** i * (i + 5) ** 3 for i in range(n + 1)]
    b = vp._bernstein(x)
    left, right = vp._halves(b)
    for t in (Fraction(0), Fraction(1, 3), Fraction(2, 7), Fraction(1)):
        assert bezier(b, t) == sum(a * t**k for k, a in enumerate(x)) * math.factorial(n)
        assert bezier(left, t) == 2**n * bezier(b, t / 2)
        assert bezier(right, t) == 2**n * bezier(b, (1 + t) / 2)


def test_elimination_has_correct_normal_component():
    rng = np.random.default_rng(9341)
    for _ in range(100):
        P, A, C, Q, X = rng.integers(-6, 7, (5, 3)).astype(float)
        a, b, d = A - P, Q - P, C - A - Q + P
        D, N, F = vp._numerators([P, A, C, Q], X)
        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            den, nu, f = [sum(c * t**j for j, c in enumerate(p)) for p in (D, N, F)]
            g = a + t * d
            r = X - P - t * b
            assert den == g @ g
            assert nu == r @ g
            assert f == (r * den - g * nu) @ (b * den + d * nu)


@pytest.mark.parametrize("v", [0.0, 0.1, 0.5, 0.75, 1.0, np.nextafter(1.0, 0.0)])
@pytest.mark.parametrize("u", [0.0, 0.0025, 0.5, 1.0])
def test_flat_exact_boundaries_and_dyadic_splits(u, v):
    p = np.array([u, v, 0.5])
    assert vp.certified(FLAT, p, (u, v))
    assert not vp.certified(FLAT, p, (u + 1.1e-10, v))
    assert not vp.certified(FLAT, p, (u, v - 2.0e-10))
    assert not vp.certified(FLAT, p, None)


@pytest.mark.parametrize(("u", "v"), [(-0.01, 0.0), (0.51, -0.01), (1.1, 0.6), (0.5, 1.0 + 1e-11)])
def test_no_foot_on_finite_face(u, v):
    p = [u, v, 1.0]
    assert vp.certified(FLAT, p, None)
    assert not vp.certified(FLAT, p, (u, v))


@pytest.mark.parametrize("scale", [0.125, 1.0, 4.0, 4096.0])
def test_good_projection_has_a_proof_without_global_hessian_bound(scale):
    p = scale * POINT + [2.0, 4.0, -1.0]
    y = scale * WALL + [2.0, 4.0, -1.0]
    assert not vp._convex(y[None], p[None])[0]
    assert vp.certified(y, p, FOOT)
    assert not vp.certified(y, p, None)
    assert not vp.certified(y, p, FOOT + [0.0, 1e-6])
    near = np.array([[p]])
    vp.verify(y[None], p[None], near, np.array([True]), coordinates=FOOT[None])
    for projected, coords in ((True, None), (True, FOOT[None] + 1e-4), (False, FOOT[None])):
        with pytest.raises(FloatingPointError, match="候補"):
            vp.verify(y[None], p[None], near, np.array([projected]), coordinates=coords)


def test_multiple_or_singular_roots_are_not_a_certificate():
    face = np.array([[-1.0, -1, 1], [1, -1, -1], [1, 1, 1], [-1, 1, -1]])
    assert vp.certified(face, [0.0, 0.0, 0.5], (0.5, 0.5))
    # z=xy の面。z=1 で退化。z=1.25 で x=y=0, ±.5 の3根、両側とも極小。
    for h in [1.0, 1.25]:
        assert not vp.certified(face, [0.0, 0.0, h], None)
        for t in [0.25, 0.5, 0.75]:
            assert not vp.certified(face, [0.0, 0.0, h], (t, t))


def test_collapsed_ruling_and_nonfinite_data_fail_closed():
    bow = FLAT[[0, 1, 3, 2]]
    assert not vp.certified(bow, [0.1, 0.1, 0.1], None)
    assert not vp.certified(FLAT, [0.1, 0.1, 0.1], (float("nan"), 0.1))
    with pytest.raises(ValueError):
        vp.certified(FLAT, [float("inf"), 0, 0], None)
