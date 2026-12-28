"""付着層のせん断応力の評価域と数値的な上下界を点検する。"""

from itertools import product

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from fingersim.fem.pip import junction, rim_envelope, volume
from fingersim.fem.pip.constitutive import CORNERS
from fingersim.fem.pip.rim_field import evaluate_cells


def cube(**kw):
    X = (CORNERS + 1.0) / 2
    grid = np.array([[[0, 1], [3, 2]], [[4, 5], [7, 6]]])
    return X, junction.Geometry(X, np.arange(8)[None, :], grid, **kw)


def test_control_matrices_and_shear_formula_on_warped_cell():
    rng = np.random.default_rng(21)
    X = (CORNERS + 1.0) / 2 + rng.normal(size=(10, 8, 3)) * 0.04
    x = X + rng.normal(size=X.shape) * 0.085
    q = rng.random((len(X), 3))
    axis = rng.normal(size=q.shape)
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    poly = rim_envelope.controls(X, x)
    for i, a in enumerate((X, x)):
        d = volume.determinants(a)[0]
        np.testing.assert_allclose(poly[..., i], d.reshape(len(X), 27), atol=1e-14)

    def B(t):
        return np.stack([(1 - t) ** 2, 2 * t * (1 - t), t * t], axis=1)

    W = np.einsum("ni,nj,nk->nijk", *[B(t) for t in q.T]).reshape(len(X), 27)
    value = (W[..., None] * poly).sum(axis=1)
    _, _, F, _ = evaluate_cells(X, x, q)
    np.testing.assert_allclose(value[:, 2:11].reshape(-1, 3, 3) / value[:, 0, None, None], F, atol=2e-14)
    np.testing.assert_allclose(value[:, 11:].reshape(-1, 3, 3) / value[:, 1, None, None], np.linalg.inv(F), atol=2e-14)
    # 各区画を一点に絞ったときの式は、応力ベクトルを射影したものと一致する。
    v = F @ axis[:, :, None]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    t = (F @ F.transpose(0, 2, 1)) @ v
    shear = np.linalg.norm(t - v * (v * t).sum(axis=1, keepdims=True), axis=(1, 2))
    point = np.repeat(value[:, None, :], 27, axis=1)
    np.testing.assert_allclose(rim_envelope._geometric(point, axis), shear, atol=1e-13)
    assert np.all(shear <= rim_envelope._geometric(poly, axis) + 1e-12)


def test_rigid_rotation_and_pure_shear_have_known_values():
    X, g = cube(compression=2.0, distortion=0.25)
    h = np.ones((2, 2))
    a = 0.5
    Q = np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]])
    # F=I+a e1⊗e2, 軸は e1, J=1。表面力の軸直交成分だけを使う。
    for gamma in (0.0, -a, a):
        y = X.copy()
        y[:, 0] += gamma * X[:, 1]
        e = rim_envelope.envelope(g, y @ Q + 5, 6.0, "uniform", h, tolerance=1e-8)
        exact = 6 / 2.6 * abs(gamma) * (1 + 0.25 * gamma**2)
        assert e.lower == pytest.approx(exact, abs=1e-12)
        assert e.upper - e.lower < 1e-8 and e.level == 0


def test_peak_between_corners_is_found_independently():
    X, g = cube(compression=2.0, distortion=0.25)
    x = np.array(
        [
            [-0.15486684, -0.16566473, -0.06763265],
            [1.02412834, 0.09873167, 0.08598963],
            [0.92526576, 1.0879354, -0.13008922],
            [-0.12718302, 1.00405581, -0.28380877],
            [0.06271852, 0.41152775, 1.00891189],
            [0.83968038, 0.19215888, 0.9887135],
            [0.96650987, 1.0886604, 0.92453399],
            [0.04405359, 0.69834154, 0.90185376],
        ]
    )
    h = np.ones((2, 2))

    def shear(q):
        return rim_envelope.witness(g, x, 6.0, "uniform", h, 0, q)["shear_MPa"]

    assert max(map(shear, product((0.0, 1.0), repeat=3))) < 1.53
    direct = minimize_scalar(lambda t: -shear([0, t, 1]), bounds=(0, 1), method="bounded", options={"xatol": 1e-12})
    assert direct.success and -direct.fun > 4
    result = rim_envelope.envelope(g, x, 6.0, "uniform", h, tolerance=0.001)
    assert result.lower <= -direct.fun + 1e-12 <= result.upper
    assert result.upper - result.lower <= 0.001
    # 材料と変形を別々に囲む方法では 38 段。補間誤差の上界を
    # 32 段で併用しても独立に求めた内点の値を挟む。粗すぎる場合は棄却。
    narrow = rim_envelope.envelope(g, x, 6.0, "uniform", h, tolerance=0.001, max_depth=32)
    assert narrow.level == 32 < result.level
    assert narrow.lower <= -direct.fun <= narrow.upper <= narrow.lower + 0.001
    with pytest.raises(RuntimeError, match="指定した幅"):
        rim_envelope.envelope(g, x, 6.0, "uniform", h, tolerance=0.001, max_depth=19)
    with pytest.raises(RuntimeError, match="指定した幅"):
        rim_envelope.envelope(g, x, 6.0, "uniform", h, max_depth=0)


def test_never_accept_nonpositive_or_unsupported_fields():
    X, g = cube()
    h = np.ones((2, 2))
    calc = rim_envelope.envelope
    with pytest.raises(ValueError):
        calc(g, X * [1, -1, 1], 6.0, "uniform", h)
    for arg in (-1, np.nan, 1):
        with pytest.raises(ValueError):
            calc(g, X, 6.0, "uniform", h, tolerance=arg)
    g.transition = object()
    with pytest.raises(ValueError):
        calc(g, X, 6.0, "uniform", h)


@pytest.mark.parametrize("matrix,fiber", [(1, 0), (0, 1), (1, 1)])
def test_affine_mixed_solid_including_opposite_shear(matrix, fiber):
    from fingersim.fem.pip.transition import Transition

    X, g = cube(compression=2.0, distortion=0.25)
    h = np.ones((2, 2))
    b = np.array([[0.8, -0.6, 0.0]])
    g.transition = Transition(g, "uniform", b, matrix, fiber)
    F = np.array([[1.12, 0.10, 0], [0, 1, 0], [0, 0, 1]])
    J = np.linalg.det(F)
    V = F @ b[0]
    q = V @ V - 1
    assert q > 0
    base = 6 / 2.6 * F[0, 1] / J
    shear = base * (1 + 0.25 * J ** (-2 / 3) * (J ** (-2 / 3) * np.sum(F * F) - 3))
    added = 2 * 144 * q * q * np.exp(q**3) * V[0] * V[1] / J
    assert added < 0 < shear
    # T は 0〜1、ベクトルが逆向きなので両端の大きい方。絶対値の和ではない。
    target = max(shear, abs((base if matrix else shear) + fiber * added))
    Q = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    for y in [X @ F.T, (X @ F.T) @ Q + 2]:
        e = rim_envelope.envelope(g, y, 6.0, "uniform", h, tolerance=1e-6)
        assert e.lower == pytest.approx(target, abs=5e-13)
        assert e.lower <= e.upper <= target + 1e-6
        assert e.upper < shear + abs(added)
    with pytest.raises(ValueError):
        rim_envelope.envelope(g, y, 4.0, "uniform", h)


def test_mixed_bernstein_vector_and_field_ranges_on_warped_elements():
    from fingersim.fem.pip.constitutive import gauss_components
    from fingersim.fem.pip.transition import Transition

    X, g = cube(compression=2.0, distortion=0.25, grade="bone")
    rng = np.random.default_rng(1951)
    b = np.array([[0.8, -0.6, 0.0]])
    g.transition = Transition(g, "proximal", b, 1, 1)
    y = X * [1.06, 0.99, 0.96] + rng.normal(size=X.shape) * 0.04
    w = np.ones((2, 2))
    e = rim_envelope.envelope(g, y, 6, "proximal", w, tolerance=1e-3)
    pts = rng.uniform(size=(128, 3))
    pts[0] = e.local
    _, _, F, _ = evaluate_cells(np.broadcast_to(X, (len(pts), 8, 3)), np.broadcast_to(y, (len(pts), 8, 3)), pts)
    factor = g.profile_at("proximal", pts[None, :, 0], np.ones((1, len(pts))), depth=pts[None, :, 2])
    fraction = g.transition.at(pts[None, :, 2])
    stress, _ = g.transition.evaluate(F[None], g, factor, np.array([0]), fraction)
    J, _, _, tau = gauss_components(F[None], g.axis, stress)
    assert tau.max() <= e.upper + 1e-10
    assert tau[0, 0] == pytest.approx(e.lower, abs=1e-11)
    # 任意の一点で多項式を定数としたとき、上下限が直接計算した応力のせん断成分と一致。
    raw = g.profile_at("proximal", pts[None, :, 0], np.ones((1, len(pts))), depth=pts[None, :, 2], unblended=True)
    a, c = rim_envelope._factors(
        g.transition, J, (F * F).sum((1, 2))[None], ((F @ b[0]) ** 2).sum(-1)[None], raw * 6 / 2.6, fraction, 0.25
    )
    poly = np.column_stack(
        [np.ones(len(F)), J[0], F.reshape(-1, 9), (np.linalg.inv(F) * J[0, :, None, None]).reshape(-1, 9)]
    )
    est = rim_envelope._combined(
        np.repeat(poly[:, None], 27, axis=1),
        np.repeat(g.axis, len(F), axis=0),
        np.repeat(b, len(F), axis=0),
        np.stack([a[0], a[0], c[0], c[0]], axis=1),
    )
    np.testing.assert_allclose(est, tau[0], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("name", ["uniform", "soft_rim", "stiff_rim", "proportional", "proximal", "distal"])
@pytest.mark.parametrize("transition", [False, True])
@pytest.mark.parametrize("directional", [False, True])
def test_interpolation_bound_keeps_coefficients_at_same_locations(name, transition, directional):
    from fingersim.fem.pip.transition import Transition

    X, g = cube(compression=2.0, distortion=0.25, grade="bone")
    rng = np.random.default_rng(772)
    if transition:
        g.transition = Transition(g, name, np.array([[0.8, -0.6, 0.0]]), 1, 1)
    y = X * [1.05, 0.97, 1.01] + rng.normal(size=X.shape) * 0.033
    h = np.array([[0.91, 1.01], [0.95, 1.06]])
    n = 32
    poly = np.repeat(rim_envelope.controls(X[None], y[None]), n, axis=0)
    index = np.zeros(n, dtype=int)
    corner = rim_envelope._CORNERS
    offset = np.zeros((n, 3))
    # 中央の折れ曲がりと傾斜が小さい領域も含め、異なる向きの区画を検査。
    for step in range(15):
        d = np.full(n, step % 3)
        choices = rng.integers(2, size=n)
        offset[:, step % 3] += choices * 2.0 ** (-1 - step // 3)
        poly = rim_envelope._subdivide(poly, d)[2 * np.arange(n) + choices]
    xi = offset[:, None, :] + corner / 32

    def samples(xi):
        scale = 6 / 2.6 * rim_envelope._material(g, index, xi, name, h, unblended=True)
        # HEX8 の直接評価から各点の応力を検算。
        q = xi.reshape(-1, 3)
        _, _, F, _ = evaluate_cells(np.broadcast_to(X, (len(q), 8, 3)), np.broadcast_to(y, (len(q), 8, 3)), q)
        D = np.linalg.det(F)
        data = np.column_stack([np.ones(len(F)), D, F.reshape(-1, 9), np.zeros((len(F), 9))]).reshape(n, -1, 20)
        data = data[:, np.minimum(7, np.searchsorted(rim_envelope._IDS, np.arange(27)))]
        if transition:
            t = g.transition.at(xi[..., 2])
            tau = rim_envelope._mixed(
                data, g.axis[index], g.transition.axis[index], scale, g.distortion, g.transition, t
            )[0]
        else:
            tau = rim_envelope._corner(data, g.axis[index], scale, g.distortion)
        return scale, tau

    s, c = samples(xi)
    cap = rim_envelope.interpolation_caps(g, name, poly, index, xi, s, c, directional=directional)
    assert np.isfinite(cap).all() and np.all(cap >= c.max(1))
    for _ in range(5):
        _, v = samples(offset[:, None, :] + rng.random(xi.shape) / 32)
        assert (v.max(1) <= cap + 1e-10).all()


def test_bernstein_quotient_and_smoothstep_remainders_are_second_order():
    from fingersim.fem.pip import rim_interpolation as interp

    rng = np.random.default_rng(370)
    # D と d は個別に一次。d/D の偏差は共分散の項が支配する。
    grid = interp._GRID[:, 0]
    size = 2.0 ** -np.arange(1, 16)
    z = size[:, None] * grid
    coef = np.zeros((*z.shape, 20))
    coef[:, :, 0] = 2 - z
    coef[:, :, 1] = 1 + 3 * z
    J, _ = interp.geometry(coef)
    assert np.all(J.error > 0) and (J.error[1:] / J.error[:-1] <= 0.25).all()
    q = rng.random((len(z), 3))
    weights = np.where(interp._CORNERS[None], q[:, None], 1 - q[:, None]).prod(2)
    fine = q[:, 0] * size
    assert (abs((1 + 3 * fine) / (2 - fine) - (J.values * weights).sum(1)) <= J.error + 1e-14).all()
    t = rng.uniform(-0.1, 1.1, len(z))

    def smooth(u):
        u = np.clip(u, 0, 1)
        return u * u * (3 - 2 * u)

    a = interp.ramp(smooth(t[:, None] + size[:, None] * interp._CORNERS[:, 0]), size)
    assert (abs(smooth(t + fine) - (a.values * weights).sum(1)) <= a.error + 1e-14).all()
    assert (a.error <= 0.75 * size**2).all()


def test_directional_cap_includes_interior_peak_and_excludes_unattainable_corner_error():
    from fingersim.fem.pip import rim_interpolation as ip

    corner = ip._CORNERS.astype(float)
    a = np.array([1.0, 2.0, 3.0])
    c = np.array([4.0, 4.0, 4.0])
    values = 8 - corner @ a
    # 各辺の二次式は (c_i-a_i)/2c_i で内点最大。斜面の傾きが
    # 余りの係数を超える例では、最大の隅で余りは必ずゼロ。
    exact = 8 + np.sum((c - a) ** 2 / (4 * c))
    got = ip.axis_cap(np.tile(values, (3, 1)), np.vstack([c, a * 0.8, a * 0]))
    np.testing.assert_allclose(got, [exact, 8, 8], rtol=0, atol=2.0e-15)


def test_directional_field_propagates_variance_and_kink_at_unequal_coordinates():
    from fingersim.fem.pip import rim_interpolation as ip

    rng = np.random.default_rng(81)
    t = rng.random((300, 3))
    t[:8] = ip._CORNERS
    t[8:16, 0] = 1.0e-11
    t[16:24, 2] = 1 - 1.0e-11
    w = np.where(ip._CORNERS[None], t[:, None], 1 - t[:, None]).prod(2)

    def val(a):
        return np.einsum("ij,ij->i", w, a.values)

    def test(a, z):
        r = np.sum(a.error * t * (1 - t), axis=1)
        assert np.isfinite(r).all() and np.all(np.abs(z - val(a)) <= r + 1.0e-13)
        assert np.all(r[:8] == 0)

    a = ip.Field(rng.uniform(-2, 2, (len(w), 8)), np.zeros_like(t))
    b = ip.Field(rng.uniform(1, 1.2, (len(w), 8)), np.zeros_like(t))
    x, y = val(a), val(b)
    test(a * b, x * y)
    test(a.divide(b), x / y)
    test(a.positive(), np.maximum(x, 0))
    test(b.isotropic(), y ** (-2 / 3))
    test((a * b).exp(), np.exp(x * y))
    test((a * b).positive().divide(b), np.maximum(x * y, 0) / y)


def test_directional_geometry_encloses_direct_quadratic_bernstein_ratios():
    from fingersim.fem.pip import rim_interpolation as ip

    rng = np.random.default_rng(2026)
    t = rng.uniform(0, 1, (500, 3))
    t[:8] = ip._CORNERS
    vals = rng.uniform(0.95, 1.05, (len(t), 27, 20))
    # 各軸の二次基底と、八隅だけの一次基底を別に評価する。
    basis = np.stack([(1 - t) ** 2, 2 * t * (1 - t), t**2], axis=2)
    weights = np.einsum("ni,nj,nk->nijk", *basis.transpose(1, 0, 2)).reshape(-1, 27)
    z = np.einsum("ni,nij->nj", weights, vals)
    w = np.where(ip._CORNERS[None], t[:, None], 1 - t[:, None]).prod(2)
    j, f = ip.geometry(vals, directional=True)
    for i, a in enumerate([j, *sum(f, [])], start=1):
        q = z[:, i] / z[:, 0]
        r = np.sum(a.error * t * (1 - t), axis=1)
        assert np.all(abs(q - (w * a.values).sum(1)) <= r + 2.0e-15)
