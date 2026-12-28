"""独立な拘束力の解と FDP 幅方向の自由度の静的な消去を照合。"""

import itertools
import runpy
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip.subspace import WidthTies, effects

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-coupled-release.py"))


@pytest.mark.parametrize("mask", range(8))
def test_mechanical_work_modes_and_reactions(mask):
    rng = np.random.default_rng(1527)
    n = 3 * 5 * 2 + 2
    fdp = rng.permutation(n)[:-2].reshape(3, 5, 2)
    ties = WidthTies(fdp, n, mask)
    P = ties.P.toarray()
    assert P.shape == (3 * n, 3 * n - 12 * (3 - mask.bit_count()))
    raw = rng.normal(size=(3 * n, 3 * n))
    K = raw.T @ raw + np.eye(3 * n) + 0.05 * (raw - raw.T)
    F = rng.normal(size=3 * n)
    x = P @ np.linalg.solve(P.T @ K @ P, P.T @ F)
    C = []
    for i in range(3):
        if mask & (1 << i):
            continue
        for j in [1, 3]:
            for k in range(2):
                a = np.zeros(n)
                a[fdp[i, j - 1 : j + 2, k]] = [-0.5, 1.0, -0.5]
                C.append(a)
    C = np.kron(np.array(C).reshape(-1, n), np.eye(3))
    q = len(C)
    A = np.block([[K, -C.T], [C, np.zeros((q, q))]])
    z = np.linalg.solve(A, np.r_[F, np.zeros(q)])
    np.testing.assert_allclose(z[: 3 * n], x, rtol=0, atol=1e-13)
    R = K @ x - F
    np.testing.assert_allclose(ties.force(R).ravel(), C.T @ z[3 * n :], atol=2e-13)
    a = x.reshape(-1, 3)
    test = ties.checks(a, R, 0.7 * a, 0.7 * R)
    for k, v in test.items():
        if k != "tie_peak_N":
            assert v < 1e-12
        elif mask == 7:
            assert v == 0
        else:
            assert v > 0
    np.testing.assert_allclose(P @ np.tile([1.0, 2.0, -0.8], P.shape[1] // 3), np.tile([1.0, 2.0, -0.8], n))
    if mask != 7:
        y = a.copy()
        y[ties.mid[0]] += ties.force(R)[ties.mid[0]]
        bad = ties.checks(y, R, a, R)
        assert bad["tie_gap_mm"] > 0.0 and bad["tie_work_N_mm"] > 0.0


@pytest.mark.parametrize(
    ("shape", "mask"),
    [((2, 5, 2), 1), ((3, 2, 2), 2), ((3, 3, 0), 4), ((3, 3, 2), False), ((3, 3, 2), 8), ((3, 3, 2), -1)],
)
def test_requires_distinct_and_compatible_rows(shape, mask):
    with pytest.raises(ValueError):
        WidthTies(np.arange(np.prod(shape)).reshape(shape), 40, mask)


def test_ambiguous_or_missing_support_is_rejected():
    for a in [np.zeros((3, 3, 2), int), np.arange(18).reshape(3, 3, 2) - 1, np.arange(18).reshape(3, 3, 2) + 2]:
        with pytest.raises(ValueError):
            WidthTies(a, 18, 1)


def test_interactions_match_all_six_orders():
    a = np.random.default_rng(534).normal(size=8)
    ans = effects(a)
    margins = {j: [] for j in [1, 2, 4]}
    for perm in itertools.permutations(margins):
        base = 0
        for j in perm:
            margins[j].append(a[base + j] - a[base])
            base += j
    for bit, key in zip(margins, ["a3_side", "inside", "fds_side"], strict=True):
        np.testing.assert_allclose(
            [ans[key], ans[key + "_min"], ans[key + "_max"]],
            [np.mean(margins[bit]), min(margins[bit]), max(margins[bit])],
        )
    assert sum(ans[f"term{j}"] for j in range(1, 8)) == pytest.approx(a[-1] - a[0])


def test_contact_changes_not_imputed():
    s = np.ones((9, 5))
    s[1, 1] = np.nan
    s[3, 2] = np.nan
    s[-1, 3] = np.nan
    s[0, 4] = np.nan
    s[-1, 2] = 7.0
    series = list(api["compare"](s, "pair_p95_MPa"))
    assert series[2]["peak"] and series[2]["total"] == 6
    assert "a3_side" in series[0]
    assert all("a3_side" not in row for row in series[1:])
    assert "tied_minus_parent" not in series[1]
    assert "total" not in series[3] and series[3]["release7"] is None
    failed = list(api["compare"](np.full((9, 3), np.nan), "pair_p95_MPa"))
    assert all(row["available"] == 0 and not row["peak"] for row in failed)
    with pytest.raises(ValueError):
        list(api["compare"](s, "normal_N"))
    with pytest.raises(ValueError):
        effects(np.arange(7))
    with pytest.raises(ValueError):
        effects([np.inf] * 8)


def test_release_is_not_a_numerical_axis():
    d = dict(anchor="all", cycle=True, scale=1.0, order=4, af=[1] * 3, sf=[1] * 3, ff=[1, 2, 1])
    identify = api["identify"]
    assert identify(d, 4) == 7 and identify(dict(d, release=0), 4) == 0
    assert identify(dict(d, ff=[1] * 3), 4) == "parent"
    for p in (
        dict(ff=[1] * 3, release=0),
        dict(ff=[1, 4, 1]),
        dict(cycle=False),
        dict(fdp_axis="grid"),
        dict(release=None),
        dict(release=True),
        dict(order=8),
        dict(sf=[2, 1, 1]),
    ):
        with pytest.raises(ValueError):
            identify({**d, **p}, 4)


view = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "render-pip-release.py"))


def test_render_release_rechecks_all_terms_and_does_not_invent_pressure():
    import csv
    import io

    s = np.arange(9 * 181, dtype=float).reshape((9, 181)) / 113
    s[2, 37] = np.nan
    s[:, 8] = np.nan
    s[-1, 166] = 20
    q = "fdp_a3_p95_MPa"
    values = list(api["compare"](s, q))
    for i, row in enumerate(values):
        row.update(index=i + 24, phase="flexion" if i <= 90 else "extension", angle_deg=min(i, 180 - i))
        for name, v in zip(view["names"], s[:, i], strict=True):
            row["face_" + name] = 32 if np.isfinite(v) else None
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(values[0]))
    writer.writeheader()
    writer.writerows(values)
    buf.seek(0)
    rows = list(csv.DictReader(buf))
    checked = view["curve"](rows, q)
    assert checked[37]["release1"] is None
    assert checked[37]["a3_side"] is None
    assert checked[8]["total"] is None and checked[8]["face_parent"] is None
    assert checked[166]["total"] == pytest.approx(20 - s[0, 166])
    for i, k, v in [
        (173, "phase", "flexion"),
        (166, "peak", "False"),
        (8, "face_3", "0"),
        (37, "inside", "0"),
        (0, "term2", "999"),
        (1, "inside_max", "nan"),
    ]:
        with pytest.raises(ValueError):
            view["curve"]([*rows[:i], {**rows[i], k: v}, *rows[i + 1 :]], q)


def test_render_release_keeps_parent_and_all_eight_independent_conditions():
    fixed = dict.fromkeys("a3_t a3_c a3_l fds_t fds_l fds_w fdp_l fdp_t".split(), "1")
    trials = [
        dict(
            **fixed,
            mode=m,
            trial="trial_" + m,
            parent="base",
            xplt="shared",
            order="4",
            source="input_" + m,
            accepted="True",
            failures="",
            states="205",
            cycle="True",
            fdp_axis="parent",
            anchor="all",
            scale="1.0",
            fdp_w="1" if m == "parent" else "2",
            tie_gap_mm="0",
            tie_work_N_mm="0",
            full_balance_N="0",
            tie_peak_N="0.1",
        )
        for m in view["names"]
    ]
    assert view["controls"](trials)["parent"] == "base"
    for change in (
        dict(xplt="other"),
        dict(fdp_w="2"),
        dict(failures="work"),
        dict(cycle="False"),
        dict(source=trials[1]["source"]),
        dict(mode="0"),
    ):
        with pytest.raises(ValueError):
            view["controls"]([{**trials[0], **change}, *trials[1:]])


@pytest.mark.parametrize("stride", [2, 4, 8])
def test_material_section_constraints_include_moving_boundaries(stride):
    from fingersim.fem.pip import edge_spacing
    from fingersim.fem.pip.subspace import SectionTies

    rng = np.random.default_rng(620)
    A = edge_spacing.section_operator(np.array([-0.2, 0.15, 0.45, 1.0]), stride)
    m = len(A)
    ids = rng.permutation(2 * m + 1)
    wall = ids[:m].reshape(1, m, 1)
    tendon = ids[m : 2 * m].reshape(1, m, 1)
    movable = np.r_[wall[:, 1:-1, :].ravel(), tendon.ravel(), ids[-1]]
    t = SectionTies([(wall, stride, A), (tendon, stride, A)], movable, len(ids))
    # 各部に異なる規定運動を与え、線形化した拘束は増分だけに課す。
    x = rng.normal(size=(len(ids), 3))
    old = x.copy()
    for v in (x, old):
        for g in (wall, tendon):
            v[g.ravel()] = A @ rng.normal(size=(4, 3))
    assert len(t.root) == 7
    np.testing.assert_allclose(t.C @ x, 0, atol=2e-14)
    np.testing.assert_allclose(t.C @ old, 0, atol=2e-14)
    # 規定点を除いた剛性で解く。独立なラグランジュ乗数による解と照合する。
    n = 3 * len(movable)
    a = rng.normal(size=(n, n))
    K = a.T @ a + np.eye(n) + 0.06 * (a - a.T)
    F = rng.normal(size=n)
    P = t.P.toarray()
    u = P @ np.linalg.solve(P.T @ K @ P, P.T @ F)
    C = np.kron(t.C[:, movable].toarray(), np.eye(3))
    s = len(C)
    kkt = np.block([[K, -C.T], [C, np.zeros((s, s))]])
    direct = np.linalg.solve(kkt, np.r_[F, np.zeros(s)])
    np.testing.assert_allclose(u, direct[:n], atol=2e-12)
    r = K @ u - F
    q = t.force(r)
    np.testing.assert_allclose(q, t.C.T @ direct[n:].reshape(-1, 3), atol=2e-12)
    fixed = wall[:, [0, -1]].ravel()
    assert np.linalg.norm(q[fixed]) > 1e-6
    # 拘束力は全体で仕事ゼロ。可動点と規定点は互いに仕事をする。
    work = (q * (x - old)).sum(axis=1)
    assert abs(work[fixed].sum()) > 1e-6
    np.testing.assert_allclose(work.sum(), 0, atol=2e-12)
    checks = t.checks(x, r, old, r * 0.6)
    assert checks.pop("tie_peak_N") > 1e-6 and max(checks.values()) < 1e-11
    x[t.nodes[0], 0] += 0.01
    assert t.checks(x, r, old, r)["tie_gap_mm"] == pytest.approx(0.01)


def test_material_section_checks_input_independence_and_shape():
    from fingersim.fem.pip.subspace import SectionTies

    ids = np.arange(3).reshape(1, 3, 1)
    A = np.array([[1, 0], [0.5, 0.5], [0, 1]])
    for secs, free in [
        ([], [1]),
        ([(ids, 2, A)], []),
        ([(ids, 2, A)], [0, 2]),
        ([(ids, 2, A)], [1, 1]),
        ([(ids, 2, A)] * 2, [1]),
        ([(ids, 2, A + 0.1)], [1]),
        ([(ids, 2, A[::-1])], [1]),
        ([(ids, 3, A)], [1]),
        ([(ids, 2, A[:1])], [1]),
    ]:
        with pytest.raises(ValueError):
            SectionTies(secs, np.array(free, dtype=int), 3)


@pytest.mark.parametrize("stride", [2, 4])
def test_longitudinal_ties_recover_pull_and_both_prescribed_reactions(stride):
    from fingersim.fem.pip import edge_spacing
    from fingersim.fem.pip.subspace import SectionTies

    rng = np.random.default_rng(1406)
    A = edge_spacing.section_operator(np.array([-2.0, -1.0, 0.7, 1.1, 2.0]), stride)
    g = rng.permutation(len(A)).reshape(1, -1, 1)
    active = np.r_[g[0, 1:-1, 0], g[0, 0, 0]]
    end = g[0, :1, 0]
    t = SectionTies([(g, stride, A)], active, g.size, driven=end)
    n = 3 * len(active)
    B = rng.normal(size=(n, n))
    K = B.T @ B + np.eye(n) + 0.05 * (B - B.T)
    F = rng.normal(size=n)
    # 近位 y,z を既知とする。離散化した荷重を全自由度で組んでから独立な乗数法で検算。
    C = np.kron(t.C[:, active].toarray(), np.eye(3))
    D = np.vstack((C, np.eye(n)[-2:]))
    kkt = np.block([[K, -D.T], [D, np.zeros((len(D), len(D)))]])
    exact = np.linalg.solve(kkt, np.r_[F, np.zeros(len(D))])
    P = t.P.toarray()
    proj = K.copy()
    proj[-2:, :] = np.eye(n)[-2:]
    proj[:-2, -2:] = 0.0
    rhs = F.copy()
    rhs[-2:] = 0.0
    u = P @ np.linalg.solve(P.T @ proj @ P, P.T @ rhs)
    np.testing.assert_allclose(u, exact[:n], atol=1e-12)
    np.testing.assert_array_equal(u[-2:], 0.0)
    r = proj @ u - rhs
    q = t.force(r)
    np.testing.assert_allclose(q, t.C.T @ exact[n:-2].reshape(-1, 3), atol=1e-12)
    np.testing.assert_allclose((K @ u - F)[-2:] - q[end[0], 1:], exact[-2:], atol=1e-12)
    assert np.linalg.norm(q[end, 1:]) > 1e-4
    old, x = np.zeros((2, g.size, 3))
    old[g.ravel()] = A @ rng.normal(size=(5, 3))
    x[g.ravel()] = A @ rng.normal(size=(5, 3))
    d = t.checks(x, r, old, r * 0.6)
    assert d.pop("tie_peak_N") > 0 and max(d.values()) < 1e-11
    assert abs((q * (x - old)).sum()) < 1e-11
    r[t.root[0] * 3] += 1e-5
    assert t.checks(x, r, old, r)["full_balance_N"] == pytest.approx(1e-5, abs=1e-12)
    for ids in ([], [g[0, 1, 0]], [g[0, -1, 0]], [-1], np.r_[end, end], np.array([[0]])):
        with pytest.raises(ValueError, match="荷重端"):
            SectionTies([(g, stride, A)], active, g.size, driven=ids)
