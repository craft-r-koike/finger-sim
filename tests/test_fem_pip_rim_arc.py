"""補間ばねの弧長予測。直に組んだ方程式と折返しを持つ解析例。"""

from types import SimpleNamespace

import numpy as np
import pytest

sparse = pytest.importorskip("scipy.sparse")
Arc = pytest.importorskip("fingersim.fem.pip.rim_arc").Arc


@pytest.mark.parametrize("loaded", [0, 2])
def test_correction_equals_full_coupled_equations(loaded):
    rng = np.random.default_rng(313)
    A = rng.normal(size=(6, 6))
    K = A.T @ A + np.eye(6)
    G = rng.normal(size=(loaded, 6))
    f, b = rng.normal(size=(2, 6))
    old, x = rng.normal(size=(2, 2, 3))
    arc = Arc.secant(old, x, 0.03, 0.025, [0, 1], 0.001)
    right = rng.normal(size=loaded)
    full = np.block(
        [
            [K, b[:, None], -G.T],
            [G, np.zeros((loaded, loaded + 1))],
            [arc.tangent[None], np.array([[arc.coefficient]]), np.zeros((1, loaded))],
        ]
    )
    q = np.linalg.solve(full, np.r_[-f, -right, 0.001])
    dx, dk, p = arc.correct(sparse.csr_matrix(K), sparse.csr_matrix(G), f, b, right, 0.001, False)
    np.testing.assert_allclose(np.r_[dx, dk, p], q, atol=1e-11)


def test_unknown_stiffness_can_turn_and_follows_analytic_branch():
    model = SimpleNamespace(nested=False, movable=np.array([0]), offset=sparse.eye(1))

    def law(x):
        return 0.02 + (x - 1) ** 2

    def evaluate(x):
        u = x[0, 0]
        force = u * (model.rate - law(u))
        K = sparse.diags([model.rate - law(u) - 2 * u * (u - 1), 1, 1])
        return SimpleNamespace(x=x.copy(), free=[0], tangent=K, residual=np.array([force, x[0, 1], x[0, 2]]))

    model.evaluate = evaluate
    h = SimpleNamespace(
        ids=np.array([[0]]),
        gaps=lambda y: np.ones(1),
        gradients=lambda y: np.zeros((1, 1, 3)),
        resultants=lambda y, p: (np.zeros_like(y), np.zeros_like(y)),
        eligible=lambda y: np.array([True]),
        locked=lambda y, p: False,
    )
    old = np.array([[0.96, 0.0, 0.0]])
    x = np.array([[0.99, 0.0, 0.0]])
    k0, k = law(0.96), law(0.99)
    rates = []
    for _ in range(3):
        arc = Arc.secant(old, x, k0, k, model.movable, 0.01)
        state, mu, n, history = arc.solve(model, h, np.zeros(1))
        assert n <= 32 and len(history) == n + 1
        assert np.array_equal(mu, [0.0])
        old, x = x, state.x
        k0, k = k, model.rate
        assert k == pytest.approx(law(x[0, 0]), abs=1e-9)
        assert abs(arc.verify(x, k)["secant_error_mm"]) < 1e-11
        rates.append(k)
    assert rates[0] < law(0.99) and rates[0] < rates[1] < rates[2]
    with pytest.raises(ValueError):
        arc.verify(x + 0.1, k)
    with pytest.raises(ValueError):
        Arc.secant(x, x, k, k, [0], 0.1)
    with pytest.raises(ValueError):
        Arc.secant(old, x, k0, k, [0], -0.1)


def test_arc_work_follows_turning_coefficient_and_physical_endpoint():
    from fingersim.fem.pip.rim_arc import ArcWork

    # u=1/(1+k)。物理系には (1-u)^2/2 を蓄積。ばねの仕事の台形則が厳密。
    work = ArcWork()
    D = sparse.csr_matrix([[1.0, -1.0]])
    for i, k in enumerate([1.0, 0.8, 1.2, 0.0], start=9):
        u = 1 / (1 + k)
        a = 0.25 * (1 - u) ** 2
        state = SimpleNamespace(
            x=np.array([[u, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            volume=np.array([[3.0, a]]),
            pressure=np.array([[1.0, 2.0, 3.0, a]]),
        )
        c = np.array([[0.0, u, 0.0], [0.0, -u, 0.0]])
        work.add(i, k, D, state, c)
        state.x[:] = np.nan
        c[:] = np.nan
    assert len(work.rows) == 3
    assert work.rows[0]["first_stage"] == 9 and work.rows[-1]["k1_N_mm"] == 0
    assert sum(r["spring_work_N_mm"] for r in work.rows) == pytest.approx(-0.125)
    assert max(abs(r["difference_N_mm"]) for r in work.rows) < 1e-15
    assert all(r["wall_work_N_mm"] == 0 for r in work.rows)
    assert work.rows[1]["conjugate_work_N_mm"] > work.rows[1]["spring_work_N_mm"] > 0


def test_arc_work_has_no_silent_discontinuities():
    from fingersim.fem.pip.rim_arc import ArcWork

    x = np.zeros((1, 3))
    s = SimpleNamespace(x=x, volume=np.zeros((1, 2)), pressure=np.zeros((0, 4)))
    work = ArcWork()
    D = sparse.eye(1)
    work.add(9, 1.0, D, s, x)
    for k in [-1.0, np.nan, np.inf]:
        with pytest.raises(ValueError):
            work.add(10, k, D, s, x)
    with pytest.raises(ValueError, match="連続"):
        work.add(11, 1.0, D, s, x)
    with pytest.raises(ValueError):
        work.add(10, 0.0, D, s, x[:0])
    work.add(10, 0.0, D, s, x)
    with pytest.raises(ValueError, match="連続"):
        work.add(11, 1.0, D, s, x)
