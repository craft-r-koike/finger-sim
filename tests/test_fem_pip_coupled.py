"""A3・FDP の連成接触。主面と相手面の両方を動かして接線・反力を検算する。"""

from __future__ import annotations

import runpy
import shutil
from pathlib import Path

import numpy as np
import pytest

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-coupled.py"))
cpp = pytest.mark.skipif(not shutil.which("c++"), reason="C++17 が必要です")


def geometry():
    a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    b = a * [0.72, 0.67, 1] + [0.18, 0.19, -0.003]
    return np.vstack([a, b])


def evaluate(x, prev, mu, active=None, *, tangent=True, capacity=1):
    ids = np.arange(8, dtype=np.int32)
    if active is not None:
        ids.fill(-1)
        ids[active] = np.arange(len(active))
    a = np.array([[0, 1, 2, 3]], np.int32)
    b = np.array([[7, 6, 5, 4]], np.int32)
    return api["surface_term"](
        a, b, x, prev, 8, 1.2, np.array([100.0]), mu, 0.004, ids, tangent=tangent, capacity=capacity
    )


@cpp
def test_combined_force_work_and_reallocation():
    x = geometry()
    prev = x.copy()
    prev[4:, 0] -= 0.003
    f, table, K = evaluate(x, prev, 0.04)
    A = 0.72 * 0.67
    N = 0.3 * A
    np.testing.assert_allclose(
        table[0], [A, N, 0.003, 0.0015 * N, 0.3 * N, 0.04 * 0.6 * N, 0.003 * 0.04 * 0.6 * N], rtol=1e-12
    )
    np.testing.assert_allclose(f[:4].sum(0), [-0.04 * 0.6 * N, 0, N], atol=1e-13)
    np.testing.assert_allclose(f.sum(0), 0, atol=1e-13)
    for j in range(3):
        delta = np.eye(3)[j]
        np.testing.assert_allclose(K @ np.tile(delta, 8), 0, atol=1e-12)
    all_free = evaluate(x, prev, 0.04, capacity=128)
    for a, b in zip((f, table, K.toarray()), (*all_free[:2], all_free[2].toarray()), strict=True):
        np.testing.assert_array_equal(a, b)
    x[4:, 2] = 0.001
    f, t, k = evaluate(x, prev, 0.04)
    assert k.nnz == 0 and not f.any() and not t.any()


@cpp
@pytest.mark.parametrize("active", [np.arange(8), np.array([6, 4, 0, 2]), np.arange(4, 8)])
@pytest.mark.parametrize("mu", [0.0, 0.04])
def test_four_tangent_blocks_and_active_rows(active, mu):
    rng = np.random.default_rng(1237)
    prev = geometry()
    x = prev + rng.normal(size=prev.shape) * 0.00031
    f, _, K = evaluate(x, prev, mu, active)
    np.testing.assert_allclose(f.sum(0), 0, atol=1e-12)
    np.testing.assert_allclose(f, evaluate(x, prev, mu)[0], atol=1e-13)
    for indices in (active[active < 4], active[active >= 4]):
        if not len(indices):
            continue
        dx = np.zeros_like(x)
        dx[indices] = rng.normal(size=(len(indices), 3))
        h = 1e-8
        p, q = [evaluate(x + t * dx, prev, mu, tangent=False)[0] for t in (h, -h)]
        expected = (p - q)[active].ravel() / (2 * h)
        calc = K @ dx[active].ravel()
        assert np.linalg.norm(expected - calc) < 2e-6 * np.linalg.norm(calc)


def test_material_refinement_keeps_parent_edge_direction_even_for_nonparallel_fibers():
    t, y, x = np.meshgrid([0, 1, 2], [0, 1, 2], [0, 1, 2, 3], indexing="ij")
    ref = np.stack([x, y + 0.12 * t * x, 0.03 * y * x + t], -1).astype(float)
    for axis in (1, 2):
        a, b = [api["material_axis"](ref, factor, axis) for factor in [(1, 1, 1), (4, 2, 2)]]
        expected = a.reshape(2, 2, 3, 3).repeat(4, 0).repeat(2, 1).repeat(2, 2)
        np.testing.assert_allclose(b, expected.reshape(-1, 3), atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(b, axis=1), 1, atol=1e-14)


def test_contact_does_not_supply_invalid_indices_to_native_code():
    x = geometry()
    with pytest.raises(ValueError, match="節点"):
        api["surface_term"](
            np.array([[1, 2, 3, 8]], np.int32),
            np.array([[0, 5, 4, 6]], np.int32),
            x,
            x,
            4,
            1.2,
            np.array([100.0]),
            0.04,
            0.01,
            np.arange(8, dtype=np.int32),
        )


def test_whole_pull_prescribes_only_transverse_components():
    from scipy.sparse import csr_matrix

    n = 3
    dense = np.arange(12 * 12).reshape(12, 12).astype(float)
    K = api["driven_tangent"](csr_matrix(dense), n).toarray()
    movable = [0, 1, 2, 3, 6, 9]
    fixed = [4, 5, 7, 8, 10, 11]
    np.testing.assert_allclose(K[np.ix_(movable, movable)], dense[np.ix_(movable, movable)])
    np.testing.assert_allclose(K[fixed], np.eye(12)[fixed])
    np.testing.assert_allclose(K[:, fixed], np.eye(12)[:, fixed])
    z = np.zeros((4, 3))
    state = api["DrivenState"](z, np.ones_like(z), z, np.arange(4), None, None, None)
    state.pull = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(state.residual.reshape(-1, 3), [[1, 1, 1], [0, 0, 0], [-1, 0, 0], [-2, 0, 0]])
    assert np.array_equal(state.internal, np.ones_like(z))


def test_grade_rejects_missing_values_unintended_axis_or_corrupt_rows():
    g = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "summarize-pip-coupled.py"))
    same = g["same"]
    same([dict(x=None, b=False, y=0.1)], [dict(x="", b="False", y="0.1")])
    for q in ({"a": 1, "b": 0}, {"a": np.inf}, {"a": 1.0001}):
        with pytest.raises(ValueError):
            same({"a": 1}, q)
    s = dict(
        parent="t",
        input="x",
        xplt="h",
        steps=[0, 1, 2],
        cycle=True,
        anchor="ends",
        order=4,
        scale=1.0,
        af=(1, 1, 1),
        ff=(1, 1, 1),
    )

    def record(**updates):
        return g["Record"]("t", dict(s, **updates), {"accepted": True}, [], [])

    for q in (
        record(),
        record(input="a"),
        record(xplt="a"),
        record(cycle=False),
        record(steps=[0]),
        record(order=8, scale=2),
    ):
        assert g["compare"](record(), q) == []


@cpp
def test_rigid_target_resultant_moment_and_power():
    # 端から離れた一枚の三角形上に既知の接触域。回転軸に関するモーメントも閉じる。
    lib = api["strip"]["backend"]()
    x = np.vstack((geometry()[:4], [[-1, -1, -0.003], [-1, 5, -0.003], [5, -1, -0.003]]))
    a = np.array([[0, 1, 2, 3]], np.int32)
    b = np.array([[4, 5, 6]], np.int32)
    ids = np.arange(16, dtype=np.int32)

    def run(q, tangent=None):
        return api["rigid_contact"](lib, a, b, q, ids, 4, 1.2, np.array([100.0]), tangent)

    mat = np.zeros((16, 3, 3))
    f, t = run(x, mat)
    np.testing.assert_allclose(t, [[1, 0.3, 0.003, 0.00045, 0.09, 0, 0]], atol=2e-12)
    np.testing.assert_allclose(f[:4].sum(0), [0, 0, 0.3], atol=1e-12)
    np.testing.assert_allclose(f[4:].sum(0), [0, 0, -0.3], atol=1e-12)
    np.testing.assert_allclose(np.cross(x, f).sum(0), 0, atol=1e-12)
    v = np.cross([0.0, 0.4, 0.1], x) + [0.5, -0.4, 0.2]
    assert np.sum(v[4:] * f[4:]) == pytest.approx(0, abs=1e-12)
    dx = np.zeros_like(x)
    dx[:4] = np.random.default_rng(122).normal(size=(4, 3))
    h = 1e-8
    diff = (run(x + h * dx)[0] - run(x - h * dx)[0]) / (2 * h)
    K = mat.reshape(4, 4, 3, 3).transpose(0, 2, 1, 3).reshape(12, 12)
    np.testing.assert_allclose(K @ dx[:4].ravel(), diff[:4].ravel(), rtol=1e-6, atol=1e-8)
    with pytest.raises(ValueError):
        run(x, mat[:-1])


def test_traction_discretization_inherits_pressure_scale_on_subdivided_fds_and_bone():
    kn = api["inherit_surface"](np.arange(6), (3, 4), (4, 2, 4))
    want = np.arange(6).reshape(2, 3)
    np.testing.assert_array_equal(kn.reshape(4, 12), np.kron(want, np.ones((2, 4))))


@cpp
def test_normal_weighted_path_and_signed_component():
    x = geometry()
    a = np.arange(4, dtype=np.int32)[None]
    b = np.array([[7, 6, 5, 4]], np.int32)
    v = np.array([0.003, -0.004])
    for sign in (-1, 1):
        prev = x.copy()
        prev[4:, :2] -= sign * v
        slip = np.empty((1, 2))
        _, m, _ = api["surface_term"](
            a,
            b,
            x,
            prev,
            8,
            1.2,
            np.array([100.0]),
            0.04,
            0.004,
            np.arange(8, dtype=np.int32),
            tangent=False,
            slip=slip,
        )
        np.testing.assert_allclose(slip[0] / m[0, 1], [0.005, 0.003 * sign], atol=1e-13)
        assert m[0, 6] < 0.04 * slip[0, 0]


@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize("top", [False, True])
def test_refined_fds_preserves_parent_face_area_and_adjacent_brick_volume(top, automatic):
    t, w, along = np.indices((2, 4, 6))
    src = np.stack([along * 0.67, w * 0.45, t * (0.15 + 0.01 * along + 0.032 * w)], -1).astype(float)
    fn = api["inherited_stiffness"]
    original = fn(src, (1, 1, 1), 13.0, upper=top, automatic=automatic)
    w, along = np.indices((3, 5))
    h = 0.15 + 0.01 * (along + 0.5) + 0.032 * (w + 0.5)
    ratio = np.sqrt(1 + (0.032 / 0.45) ** 2 + (0.01 / 0.67) ** 2) if top else 1
    expected = 13 * 6 * ratio / h if automatic else np.full((3, 5), 13.0)
    np.testing.assert_allclose(original, expected.ravel(), atol=1e-11)
    for factors in [(1, 2, 1), (2, 1, 1), (1, 1, 2), (2, 2, 4), (1, 1, 32), (1, 1, 64)]:
        child = fn(src, factors, 13.0, upper=top, automatic=automatic)
        assert child.shape == (15 * factors[1] * factors[2],)
        np.testing.assert_array_equal(
            child.reshape(3 * factors[1], -1), np.kron(original.reshape(3, 5), np.ones(factors[1:]))
        )
    with pytest.raises(ValueError):
        fn(src[:1], (1, 1, 1), 13.0, upper=top, automatic=automatic)


@pytest.mark.parametrize("count", [2, 4, 8, 16])
def test_graded_fds_retains_reference_and_parent_virtual_work(count):
    g = api["edge_spacing"]
    rng = np.random.default_rng(500)
    x = rng.normal(size=(3, 7, 4, 3))
    fields = g.prolong(x, 1, count)
    np.testing.assert_array_equal(fields[:, ::count], x)
    np.testing.assert_allclose(fields[:, 1], x[:, 0] + (x[:, 1] - x[:, 0]) / count**3)
    np.testing.assert_allclose(fields[:, -2], x[:, -1] + (x[:, -2] - x[:, -1]) / count**3)
    np.testing.assert_allclose(fields[:, 2 * count : 4 * count + 1], api["refine"](x[:, 2:5], (1, count, 1)))
    coarse = g.prolong(x, 1, count // 2)
    np.testing.assert_allclose(g.prolong(coarse, count // 2, count), fields, atol=1e-15)
    load = g.weights(2, 6, count)
    assert load.sum() == pytest.approx(1)
    assert np.all(load > 0)
    np.testing.assert_allclose(load, load[:, ::-1])
    np.testing.assert_allclose(
        np.einsum("ij,ijc->c", load, fields[:, :, 0]),
        np.einsum("ij,ijc->c", api["end_weights"](2, 6), x[:, :, 0]),
        atol=1e-14,
    )
    parent = g.knots(6, count // 2)
    mids = g.knots(6, count)[1::2]
    np.testing.assert_allclose(g.knots(6, count)[::2], parent)
    assert np.all((parent[:-1] < mids) & (mids < parent[1:]))


def test_graded_fds_rejects_a_non_nested_hierarchy():
    g = api["edge_spacing"]
    with pytest.raises(ValueError):
        g.knots(1, 4)
    with pytest.raises(ValueError):
        g.knots(6, 3)
    with pytest.raises(ValueError):
        g.prolong(np.zeros((3, 7, 4, 3)), 4, 8)
    with pytest.raises(ValueError):
        g.prolong(np.zeros((3, 7, 4, 3)), 2, 1)


@pytest.mark.parametrize("n", [2, 4, 8, 16])
@pytest.mark.parametrize("outer", [0, -1])
def test_dyadic_outer_preserves_material_axes_grip_work_and_nesting(n, outer):
    g = api["edge_spacing"]
    rng = np.random.default_rng(2701)
    parent = rng.normal(size=(3, 7, 11, 3))
    x = g.refine_outer(parent, n, outer)
    counts = g.counts(6, n, outer)
    assert counts.sum() == 13 * n and counts[outer] == 8 * n
    idx = g.uniform_nodes(6, n, outer)
    np.testing.assert_array_equal(x[:, np.r_[0, counts.cumsum()]], parent)
    np.testing.assert_allclose(x[:, idx], api["refine"](parent, (1, n, 1)), atol=1e-15)
    np.testing.assert_array_equal(g.knots(6, n, outer), 6 - g.knots(6, n, -1 - outer)[::-1])
    lengths = np.diff(g.knots(6, n, outer))
    assert lengths[outer] == 1 / (128 * n) and lengths[-1 - outer] == 1 / n
    if n > 2:
        coarse = g.refine_outer(parent, n // 2, outer)
        np.testing.assert_array_equal(x[:, ::2], coarse)
        np.testing.assert_allclose(api["refine"](coarse, (1, 2, 1)), x, atol=1e-15)
    load = g.weights(2, 6, n, outer)
    assert (load > 0).all()
    np.testing.assert_allclose(
        np.einsum("ij,ijc->c", load, x[:, :, 0]),
        np.einsum("ij,ijc->c", api["end_weights"](2, 6), parent[:, :, 0]),
        atol=1e-15,
    )
    axis = api["material_axis"](parent, (1, counts, 1), 2)
    basis = api["material_axis"](parent, (1, 1, 1), 2).reshape(2, 6, 10, 3)
    np.testing.assert_allclose(axis, basis.repeat(counts, axis=1).reshape(-1, 3))
    a = np.arange(6 * 10, dtype=float)
    k = api["inherit_surface"](a, (7, 11), (1, counts, 1))
    np.testing.assert_array_equal(k, a.reshape(6, 10).repeat(counts, 0).ravel())


@pytest.mark.parametrize("m,n,outer", [(1, 4, 0), (4, 3, -1), (6, 1, 0), (6, 8, 1)])
def test_invalid_dyadic_spacing(m, n, outer):
    with pytest.raises(ValueError):
        api["edge_spacing"].knots(m, n, outer)


def paired_term(x, prev, a, b, mu=0.04, capacity=8, tangent=True):
    ids = np.arange(len(x), dtype=np.int32)

    def solve(a, b, both):
        paths = np.empty((len(a), 2))
        other = (np.empty((len(b), 7)), np.empty((len(b), 2))) if both else None
        f, t, k = api["surface_term"](
            a,
            b,
            x,
            prev,
            8,
            1.2,
            np.full(len(a), 100.0),
            mu,
            0.004,
            ids,
            tangent=tangent,
            capacity=capacity,
            slip=paths,
            secondary=other,
        )
        return f, t, k, paths, other

    return solve(a, b, True), solve(a, b, False), solve(b, a, False)


@cpp
@pytest.mark.parametrize("mu", [0.0, 0.04])
def test_paired_quadrature_against_both_roles_and_consistent_tangent(mu):
    # 広い側だけが相手外縁の移動項を持つ。前増分と同時に動かさない。
    x = geometry()
    x[4:, 2] += [0.00003, 0.00004, -0.00006, -0.00004]
    old = x.copy()
    old[4:, :2] -= [0.004, 0.001]
    a = np.array([[0, 1, 2, 3]], np.int32)
    b = np.array([[7, 6, 5, 4]], np.int32)
    (f, t, k, slip, (u, rev)), left, right = paired_term(x, old, a, b, mu, 1)
    np.testing.assert_allclose(f, 0.5 * (left[0] + right[0]), atol=1e-13)
    np.testing.assert_allclose(k.toarray(), 0.5 * (left[2] + right[2]).toarray(), rtol=1e-11, atol=1e-13)
    expected = 0.5 * (left[1] + right[1])
    expected[:, 2] = np.maximum(left[1][:, 2], right[1][:, 2])
    for values in (t, u):
        np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(slip, 0.5 * (left[3] + right[3] * [1, -1]), atol=1e-13)
    np.testing.assert_allclose(rev, slip * [1, -1], atol=1e-13)
    for v in np.random.default_rng(121).normal(size=(3, *x.shape)):
        dx = 1e-7 * v
        up, down = [paired_term(x + q, old, a, b, mu, tangent=False)[0][0] for q in (dx, -dx)]
        np.testing.assert_allclose(k @ v.ravel(), (up - down).ravel() / 2e-7, rtol=2e-6, atol=2e-8)


@cpp
def test_paired_area_and_slip_keep_distinct_receivers():
    x = geometry()
    x = np.vstack((x, (x[[4, 7]] + x[[5, 6]]) / 2))
    old = x.copy()
    old[4:, 0] -= 0.003
    a = np.array([[0, 1, 2, 3]], np.int32)
    b = np.array([[7, 9, 8, 4], [9, 6, 5, 8]], np.int32)
    f, main, _, slip, (other, rev) = paired_term(x, old, a, b)[0]
    assert main.shape == (1, 7) and other.shape == (2, 7)
    for k in [0, 1, 3, 4, 5, 6]:
        np.testing.assert_allclose(other[:, k], main[0, k] / 2, rtol=1e-12, atol=1e-14)
    assert slip[0, 1] > 0 and (rev[:, 1] < 0).all()
    np.testing.assert_allclose(slip[0, 0], main[0, 1] * 0.003, rtol=1e-12)
    np.testing.assert_allclose(f.sum(0), 0, atol=1e-13)
    swapped = paired_term(x, old, b, a)[0]
    np.testing.assert_allclose(swapped[3], rev, atol=1e-13)
    np.testing.assert_allclose(swapped[0], f, atol=1e-13)
    np.testing.assert_allclose(swapped[1], other, atol=1e-13)


def test_predictor_changes_only_the_starting_values_of_unconstrained_components():
    from types import SimpleNamespace

    x = np.arange(18, dtype=float).reshape(-1, 3)
    m = SimpleNamespace(X=x, movable=[1, 2, 3, 4], loaded=[1, 2], fixed=[0, 5], ties=None, whole=True, traction=True)
    old = x + 13
    solution = old.copy()
    solution[1:3, 0] += 0.125
    solution[3:5] += 0.25
    now = x * 2 - 3
    prior = [v.copy() for v in (now, old, solution)]
    guess = api["carry_shift"](m, now, old, solution)
    assert np.array_equal(guess - now, solution - old)
    for a, b in zip(prior, (now, old, solution), strict=True):
        assert np.array_equal(a, b)
    assert not np.shares_memory(guess, now)
    for i, j in ((0, 1), (1, 2), (5, 0)):
        bad = solution.copy()
        bad[i, j] += 0.1
        with pytest.raises(ValueError):
            api["carry_shift"](m, now, old, bad)
    for begin in (1, 204, None):
        api["predictor_start"](begin, m, True, 205)
    for bad in (0, True, 205, 1.0, -1):
        with pytest.raises(ValueError):
            api["predictor_start"](bad, m, True, 205)
    with pytest.raises(ValueError):
        api["predictor_start"](1, m, False, 205)
    m.ties = object()
    with pytest.raises(ValueError):
        api["predictor_start"](1, m, True, 205)


def test_selected_normal_coefficients_are_independent_and_never_mutate_model_inputs():
    from types import SimpleNamespace

    def example():
        return SimpleNamespace(
            d=SimpleNamespace(case=SimpleNamespace(paired_contact=True)),
            surfaces={k: (i, i + 2, 0.55, base) for i, k in enumerate(keys)},
            whole=True,
            ties=None,
        )

    select = api["selected_stiffness"]
    base = np.array([2.2, 3.3])
    keys = api["CONTACT_PAIRS"]
    assert keys == ("fdp_a3", "fds_radial_fdp", "fds_ulnar_fdp", "fds_p2")
    for j in range(1, 15):
        model = example()
        selected = [k for i, k in enumerate(keys) if j >> i & 1]
        select(model, selected, True, 1)
        for i, (k, (a, b, r, v)) in enumerate(model.surfaces.items()):
            assert (a, b, r) == (i, i + 2, 0.55)
            np.testing.assert_array_equal(v, (1 + (k in selected)) * base)
    np.testing.assert_array_equal(base, [2.2, 3.3])
    for bad in (keys, [], ["bad"], [keys[1]] * 2, "fdp_a3"):
        with pytest.raises(ValueError):
            select(example(), bad, True, 1)
    for cycle, scale, ties, paired in (
        (False, 1, None, True),
        (True, 2, None, True),
        (True, 1, 1, True),
        (True, 1, None, False),
    ):
        z = example()
        z.ties = ties
        z.d.case.paired_contact = paired
        with pytest.raises(ValueError):
            select(z, keys[:1], cycle, scale)


@pytest.mark.parametrize("knots", [np.arange(7.0), np.array([-4.0, -3.8, -3.0, -0.8, 0.0, 0.6, 1.1, 1.2])])
def test_curved_section_interpolates_shared_nodes_and_commutes_with_rigid_motion(knots):
    section = api["edge_spacing"]
    p = section.section_operator(knots, 4)
    q = section.section_operator(knots, 8)
    np.testing.assert_array_equal(p, q[::2])
    w = np.interp(np.arange(len(p)) / 4, np.arange(len(knots)), knots)
    for k in range(3):
        np.testing.assert_allclose(p @ (knots**k), w**k, rtol=1e-13, atol=1e-14)
    rng = np.random.default_rng(217)
    x = rng.normal(size=(3, len(knots), 7, 3))
    R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    offset = np.array([-4.0, 2.0, 6.0])
    y = section.curved_section(x, p)
    np.testing.assert_array_equal(y[:, ::4], x)
    np.testing.assert_allclose(section.curved_section(x @ R + offset, p), y @ R + offset, rtol=1e-14, atol=1e-14)
    # 端も含め、隣接する節点の両側で同じ二次式の導関数を使う。
    t = np.arange(5) / 4
    for j in range(len(knots) - 1):
        slopes = np.gradient(x, knots, axis=1, edge_order=2)
        pars = np.polyfit(t, (y[:, j * 4 : j * 4 + 5].swapaxes(0, 1)).reshape(5, -1), 3)
        for u in (0, 1):
            d = (3 * pars[0] * u**2 + 2 * pars[1] * u + pars[2]) / (knots[j + 1] - knots[j])
            np.testing.assert_allclose(d, slopes[:, j + u].ravel(), rtol=1e-11, atol=1e-11)
    for bad, n in ((knots, 1), (knots, 3), (knots[::-1], 2), ([0, 1, np.nan], 4), ([1, 1, 2], 2)):
        with pytest.raises(ValueError):
            section.section_operator(bad, n)


def test_predictor_carries_only_admissible_displacements_on_section():
    from types import SimpleNamespace

    from fingersim.fem.pip.subspace import SectionTies

    grid = np.arange(5).reshape(1, 5, 1)
    op = np.array([[1.0, 0, 0], [0.5, 0.5, 0], [0, 1, 0], [0, 0.5, 0.5], [0, 0, 1.0]])
    u = SimpleNamespace(
        whole=True,
        traction=True,
        fixed=np.array([0, 4]),
        movable=np.array([1, 2, 3, 5]),
        X=np.zeros((6, 3)),
        loaded=np.array([5]),
    )
    u.ties = SectionTies([(grid, 2, op)], u.movable, 6)
    old = u.X.copy()
    sol = old.copy()
    sol[:, 0] = [0, 0.1, 0.2, 0.1, 0, -0.3]
    current = u.X + np.arange(6.0)[:, None] * [0.5, 0.1, 0.2]
    api["predictor_start"](1, u, True, 205)
    y = api["carry_shift"](u, current, old, sol)
    np.testing.assert_allclose(y, current + sol, atol=1e-14)
    np.testing.assert_allclose(u.ties.C @ y, 0, atol=1e-14)
    state = SimpleNamespace(internal=np.zeros_like(u.X), contact=np.zeros_like(u.X), uncondensed=np.zeros(12))
    state.internal[1, 1] = state.uncondensed[1] = 1.0
    result = api["supported_forces"](u, state)
    np.testing.assert_allclose(result[:, 1], [0.5, 0, 0.5, 0, 0, 0])
    assert state.internal[1, 1] == 1
    sol[1, 0] += 0.01
    with pytest.raises(ValueError):
        api["carry_shift"](u, current, old, sol)


def test_longitudinal_operator_preserves_parent_nodes_quadratic_shape_and_rigid_kinematics():
    from types import SimpleNamespace

    from fingersim.fem.pip import edge_spacing

    u = np.array([-2.0, -0.6, 0.11, 1.3, 1.5])
    fine = np.arange((len(u) - 1) * 4 + 1) / 4.0
    v = np.interp(fine, np.arange(len(u)), u)
    m = SimpleNamespace(section_ops={"fdp": edge_spacing.section_operator(u, 4)}, section_axis=2)

    def make(s):
        z, y, x = np.meshgrid([0.0, 0.2, 1.0], [-0.2, 0.3, 0.4, 0.45], s, indexing="ij")
        return np.stack((x, y + z * 0.03 * x, z + 0.11 * x**2 + y), axis=-1)

    fn = api["Coupled"].mesh
    x = make(u)
    full = fn(m, "fdp", x)
    np.testing.assert_array_equal(full[:, :, ::4], x)
    np.testing.assert_allclose(full, make(v), atol=2e-15)
    assert full.flags.c_contiguous
    rotation = np.array([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(fn(m, "fdp", x @ rotation + 3), full @ rotation + 3, atol=2e-14)
    assert full.shape == (3, 4, len(v), 3)
