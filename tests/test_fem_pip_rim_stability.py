"""付着層の二次変分。非対称性を隠さず、負側の最低次を取り逃さない。"""

import numpy as np
import pytest

from fingersim.fem.pip import rim_stability as stability

scipy = pytest.importorskip("scipy")
sparse = scipy.sparse


def test_active_basis_removes_one_mode_and_keeps_the_rest():
    g = sparse.csr_matrix([[0.0, 1.0, 0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
    z = stability.null_basis(g)
    assert z.shape == (6, 4)
    np.testing.assert_allclose((g @ z).toarray(), 0, atol=1e-13)
    np.testing.assert_allclose((z.T @ z).toarray(), np.eye(4), atol=1e-13)
    e = np.array([0, 1, 0, -1, 0, 0.0]) / np.sqrt(2)
    a = sparse.csc_matrix(np.eye(6) - 3 * np.outer(e, e))
    m = sparse.eye(6) * 2
    _, free = stability.minimum(a, m)
    _, tied = stability.minimum(z.T @ a @ z, z.T @ m @ z)
    assert free["min_ratio"] == pytest.approx(-1.0)
    assert tied["min_ratio"] == pytest.approx(0.5)
    assert tied["above"] == 4
    np.testing.assert_allclose(stability.null_basis(sparse.csr_matrix((0, 6))).toarray(), np.eye(6))


@pytest.mark.parametrize("matrix", [[[0, 0, 0]], [[1, 0, 0], [2, 0, 0]], [[0, np.nan, 2]], [[1, 0], [0, 1]]])
def test_independence_is_required(matrix):
    with pytest.raises(ValueError):
        stability.null_basis(sparse.csr_matrix(matrix))


@pytest.mark.parametrize(
    "bad", [[[1.0, 0.01], [0.0, 1.0]], [[1.0, np.nan], [np.nan, 1.0]], [[2.0, 1.0, 1.0], [1.0, 1.0, 1.0]]]
)
def test_asymmetric_and_bad_matrices_rejected(bad):
    with pytest.raises(ValueError):
        stability.symmetric(sparse.csr_matrix(bad))


@pytest.mark.parametrize("target", [-2.125, -0.01352, 0.021, 1.2345])
def test_first_generalized_mode_with_negative_or_nearly_zero_neighbour(target):
    n = 116
    rng = np.random.default_rng(391)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    s = np.linspace(0.8, 1.8, n)
    w = np.linspace(2, 7, n)
    w[0] = target
    if target < 0:
        w[1] = -1.2e-6
    a = sparse.csr_matrix(s[:, None] * (q * w @ q.T) * s[None, :])
    b = sparse.diags(s * s)
    v, rec = stability.minimum(a, b)
    assert rec["lower"] < target < rec["upper"]
    assert rec["min_ratio"] == pytest.approx(target, abs=1e-8)
    np.testing.assert_allclose(a @ v, target * (b @ v), atol=1.0e-8)
    assert rec["above"] == 1
    assert v @ (b @ v) == pytest.approx(1)


def test_reference_must_be_positive():
    with pytest.raises(ValueError, match="基準"):
        stability.minimum(sparse.eye(5), sparse.diags([1.0, 1.0, 1.0, -1.0, 1.0]))


def test_moving_tendon_keeps_cut_and_contact_fixed_in_both_states():
    from types import SimpleNamespace

    grid = np.arange(2 * 3 * 7).reshape(2, 3, 7)
    wall = np.arange(42, 54).reshape(2, 3, 2)
    mount = np.concatenate([wall, grid[:1, :, -2:]])
    faces = np.stack([grid[0, :2, :2].ravel(), grid[0, 1:, -2:].ravel()])
    model = SimpleNamespace(grid=grid, mount=mount, faces=faces, columns=np.arange(7) * 0.5, rim=5)
    moved = np.r_[grid[:, :, 1:].ravel(), wall[1].ravel()]
    u = SimpleNamespace(free=moved, pressure=np.zeros((2, 5)))
    v = SimpleNamespace(free=moved, pressure=np.zeros((2, 5)))
    u.pressure[0, 0] = 1.0
    v.pressure[1, 1] = 0.2
    support, rim, body = [stability.mobile(model, u, v, s) for s in ("support", "rim", "tendon")]
    np.testing.assert_array_equal(support, wall[1].ravel())
    assert set(support) < set(rim) < set(body) == set(moved) - set(faces.ravel())
    np.testing.assert_array_equal(np.intersect1d(body, grid[:, :, 0]), [])
    assert set(rim) - set(support) == set(grid[:, :, 4:].ravel()) - set(faces.ravel())
    with pytest.raises(ValueError):
        stability.mobile(model, u, v, "unknown")
    u.free = moved[:-1]
    with pytest.raises(ValueError):
        stability.mobile(model, u, v, "support")


def test_elastic_gram_is_invariant_to_rigid_rotations_and_signed_amplitudes():
    h = np.zeros((3, 1, 2, 3, 3))
    h[0, ..., 0, 0] = 1
    h[1, ..., 1, 2] = 2
    h[2] = -3 * h[0]
    w = np.array([[0.2, 0.4]])
    K = stability.elastic_gram(h, w, 2, 0.25)
    np.testing.assert_allclose(K[0].diagonal(), 0.6 * np.array([2.4, 3.2, 2.4 * 9]))
    np.testing.assert_allclose(stability.assurance(K[0]), [[1, 0, 1], [0, 1, 0], [1, 0, 1]])
    a = h.copy()
    a[1, ..., 1, 2] -= 8
    a[1, ..., 2, 1] += 8
    np.testing.assert_allclose(K, stability.elastic_gram(a, w, 2, 0.25))
    with pytest.raises(ValueError):
        stability.elastic_gram(h, -w, 2, 0.25)
    with pytest.raises(ValueError):
        stability.assurance(np.array([[1, 2], [2, 1]]))


def test_reference_gram_matches_zero_strain_constitutive_response():
    from fingersim.fem.pip.constitutive import response

    rng = np.random.default_rng(4910)
    h = rng.normal(size=(2, 5, 8, 3, 3))
    w = rng.uniform(0.5, 1.4, (5, 8))
    a = stability.elastic_gram(h, w, 6, 0.3)
    v = np.array([1.7, -0.5])
    d = np.einsum("i,iejkl->ejkl", v, h)
    eps = 1e-7
    axis = np.tile([1.0, 0.0, 0.0], (5, 1))
    for ksi, c, b in ((0, 2, 0.25), (144, 0, 0)):
        lo, hi = (response(np.eye(3) + i * eps * d, axis, 6, 0.3, ksi, c, b)[0] for i in (-1, 1))
        q = np.einsum("egij,egij,eg->e", d, (hi - lo) / (2 * eps), w)
        np.testing.assert_allclose(v @ a @ v, q, rtol=1e-4, atol=1e-9)
