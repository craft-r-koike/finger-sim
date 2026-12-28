"""同一の切断面の両端から、必要な区間だけ追加の平衡を解く。"""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

tool = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-interval.py"))


def test_endpoint_order_and_reverse_flexion():
    c = SimpleNamespace(angles=np.array([0.0, 2.0, 3.0]), times=np.array([0.0, 0.1, 0.2]))
    x = np.arange(63.0).reshape(3, 7, 3)
    src = (c, None, None, ["p", "q", "r"], x[0], x, None, None)
    n = tool["segment"](src, 2, 1, 8)
    assert n[3] == ["r"] * 8 + ["q"]
    np.testing.assert_array_equal(n[0].angles, [3, 2.875, 2.75, 2.625, 2.5, 2.375, 2.25, 2.125, 2])
    np.testing.assert_array_equal(n[5][[0, 4, -1]], [x[2], 0.5 * (x[2] + x[1]), x[1]])
    for j, k, b in [(0, 2, 4), (2, 1, 3), (3, 2, 4)]:
        with pytest.raises(ValueError):
            tool["segment"](src, j, k, b)


@pytest.mark.parametrize("n,minimum,expected", [(8, 0, [0, 2, 4, 8]), (8, 2, list(range(0, 9, 2))), (2, 0, [0, 1, 2])])
def test_failed_parent_retained_and_unresolved_last_leaf_not_silently_dropped(n, minimum, expected):
    seen = []

    def evaluate(i, p, q):
        assert i not in seen
        if i not in (0, n):
            assert (p + q) / 2 == i and p in seen and q in seen
        seen.append(i)
        return i

    points, report, passed = tool["refine"](n, minimum, evaluate, lambda i, j: dict(covered=i != 0 or j <= n / 4))
    assert points == expected and passed == (n == 8)
    assert not report[0]["covered"] and not report[0]["leaf"]
    assert [(s["first"], s["second"]) for s in report if s["leaf"]] == list(
        zip(expected[:-1], expected[1:], strict=True)
    )


def test_work_uses_a_nonzero_initial_strain_energy_and_counts_contact_only_once():
    frames = []
    model = SimpleNamespace(cut=[0], grid=np.array([[1]]))
    for t in (0, 0.25, 0.5, 1.0):
        x = np.array([[t, 0.0, 0.0], [0.0, t, 0.0]])
        frames.append(
            tool["Frame"](
                0,
                x,
                None,
                np.array([[2 * t, 0, 0]]),
                np.array([[0, -1.0, 0]]),
                np.zeros_like(x),
                dict(integrated_energy_N_mm=5.0 + t**2 + t),
            )
        )
    assert tool["work"](frames, model) == pytest.approx(dict(cut=1.0, p2=0.0, wall=0.0))
    assert frames[-1].row["cut_work_N_mm"] == frames[-1].row["p2_work_N_mm"] == 1.0
    for f in frames:
        f.wall[0, 0] = 0.1
    assert tool["work"](frames, model)["wall"] == pytest.approx(0.05)
    for f in frames:
        f.cut[:] = 0
    with pytest.raises(ValueError):
        tool["work"](frames, model)


def test_coverage_distinguishes_angular_limits_from_edge_pressures():
    stats = tool["check"]["classify"]

    class Empty:
        coords = np.array([[0, 0, 0, 0, k] for k in [-2, -3, -1, 1, -34]])
        across = SimpleNamespace(screen=False)
        tendon_edges = SimpleNamespace(surface=across)

        def gaps(self, x):
            return np.array([0.0, -1e-5, -1e-11, 1.0, -1e-3])

        def eligible(self, x):
            return np.array([1, 1, 1, 1, 0], bool)

    r = stats(Empty(), None, np.zeros(5), None)
    assert r["angular_fan_below"] == 1 and r["edges_below"] == 0
    assert r["point_hex_below"] == r["angular_hex_active"] == 0
    assert r["angular_fan_force_N"] == 0.0
    with pytest.raises(ValueError):
        stats(Empty(), None, np.array([0.0, 0.0, 0.0, 0.0, 1.0]), None)


def test_only_nested_dyadic_intervals_can_be_replayed():
    origin = dict(source="h", first=22, second=23, n=64, configuration=dict(rule=8))
    assert tool["replay_stride"](origin, origin) == 1
    assert tool["replay_stride"](origin, dict(origin, n=16)) == 4
    case = SimpleNamespace(angles=np.array([21.0, 19.0]), times=np.array([1.26, 1.45]))
    X = np.random.default_rng(456).normal(size=(2, 26, 3))
    src = (case, None, None, [0, 1], X[0], X, None, None)
    for fine in (32, 64, 128):
        for i in (0, 1):
            coarse = tool["segment"](src, i, 1 - i, 16)
            extra = tool["segment"](src, i, 1 - i, fine)
            np.testing.assert_array_equal(extra[5][:: fine // 16], coarse[5])
            np.testing.assert_array_equal(extra[0].times[:: fine // 16], coarse[0].times)
    for diff in (
        dict(n=128),
        dict(n=3),
        dict(n=1),
        dict(n=True),
        dict(n=16.0),
        dict(first=21),
        dict(source="x"),
        dict(configuration={}),
    ):
        with pytest.raises(ValueError, match="区間"):
            tool["replay_stride"](origin, dict(origin, **diff))


def test_replay_cannot_override_a_midpoint_seed(monkeypatch):
    args = "tool parent study --case b w v --history h --out o --step 23 --seed blend --midpoint-seed left".split()
    record = []
    monkeypatch.setitem(tool["main"].__globals__, "run", record.append)
    monkeypatch.setattr("sys.argv", args)
    tool["main"]()
    assert (record[0].seed, record[0].midpoint_seed) == ("blend", "left")
    monkeypatch.setattr("sys.argv", args + ["--replay", "past"])
    with pytest.raises(SystemExit) as e:
        tool["main"]()
    assert e.value.code == 2 and len(record) == 1


def test_coverage_rechecks_separation_on_the_joined_wall_and_keeps_real_crossings():
    """付着側の局所番号と全体番号を区別し、幾何と反力の両方を確認する。"""
    check = tool["check"]
    fold = check["fold"]

    def sample(gap):
        h = 0.25 + gap
        return np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [2, 1, 0.2],
                [0, 1, 0],
                [0.4 + h, 0.7, 0.2 * h],
                [0.3 + h, 0.7, 0.2 * h],
                [0.7 + h, 0.3, 0.2 * h],
                [0.8 + h, 0.3, 0.2 * h],
            ]
        )

    z = np.vstack([sample(0.01), sample(-3), sample(-0.01)])

    def part(index):
        wall = SimpleNamespace(
            coords=np.tile([0, 0, 0, 0, -1], (len(index), 1)), ids=np.arange(24).reshape(3, 8)[index]
        )
        g = fold.Transverse(z, wall)
        side = fold.RimEdges.__new__(fold.RimEdges)
        side.ids, side.coords, side.groups = g.ids, g.coords, [g]
        side.across = SimpleNamespace(screen=False)
        side.tendon_edges = SimpleNamespace(surface=side.across)
        return side

    both = fold.BothRims.__new__(fold.BothRims)
    both.free, both.bonded = part([0]), part([1, 2])
    both.groups = (both.free, both.bonded)
    both.offset = 1
    both.ids = np.vstack([g.ids for g in both.groups])
    both.coords = np.vstack([g.coords for g in both.groups])
    stats = check["classify"]
    assert stats(both, z, np.zeros(3), None)["edges_below"] == 2
    both.finite_ridges = both.transverse_support = True
    result = stats(both, z, np.zeros(3), None)
    assert result["edges_below"] == result["finite_separated"] == 1
    assert result["edges_minimum_mm"] == pytest.approx(-0.002)
    assert result["finite_raw_minimum_mm"] == pytest.approx(-0.6)
    assert result["finite_min_clearance_mm"] > 1
    with pytest.raises(ValueError, match="反力"):
        stats(both, z, np.array([0.0, 1e-14, 0.0]), None)
    with pytest.raises(ValueError, match="両側"):
        stats(both, z, np.zeros(2), None)


def test_batch_intervals_keep_physical_endpoints_distinct_and_verify_the_entire_history(tmp_path, monkeypatch):
    ns = tool["run"].__globals__
    a = SimpleNamespace(
        step=None,
        steps=[4, 3],
        history=tmp_path,
        out=tmp_path / "new",
        replay=None,
        midpoint_at=[("4", "right")],
        midpoint_seed=None,
        seed="blend",
        max_depth=3,
        bonded_columns=2,
    )
    (tmp_path / "diagnostic.json").write_text("{}")
    order = [5, 4, 3, 2, 1]

    def frames():
        for k in order:
            yield k, None, None, {"iterations": k}, np.array([k * 10]), np.array([k * 100])

    def hist(args, *, with_study):
        assert with_study
        return None, None, {}, None, order, None, {}, frames(), None

    monkeypatch.setitem(ns["history"], "history", hist)
    checks = []

    def solve(j, *args):
        prev, ends, signature = args[-3:]
        assert signature and ends[0][0][0] == prev * 10 and ends[8][1][0] == j.step * 100
        assert ends[0][1][0] == prev * 100 and ends[8][0][0] == j.step * 10
        assert ends[0][2]["iterations"] == prev
        checks.append((j.out.name, j.midpoint_seed, prev, j.step))
        ends[8][0][:] = -1
        ends[8][1][:] = -2
        ends[8][2]["iterations"] = -3

    monkeypatch.setitem(ns, "run_segment", solve)
    tool["run"](a)
    assert checks == [("step-004", "right", 5, 4), ("step-003", None, 4, 3)]
    for invalid in [
        dict(steps=[5, 4]),
        dict(steps=[4, 4]),
        dict(replay=tmp_path),
        dict(midpoint_at=[("4", "right"), ("4", "left")]),
        dict(midpoint_at=[("5", "blend")]),
        dict(midpoint_at=[("3", "invalid")]),
        dict(steps=None, step=4),
    ]:
        with pytest.raises(ValueError):
            tool["requests"](SimpleNamespace(**(vars(a) | invalid)), order)
    single = SimpleNamespace(**(vars(a) | dict(step=4, steps=None, midpoint_at=[])))
    assert tool["requests"](single, order)[0][1].out == a.out

    def broken():
        yield from frames()
        raise ValueError("未使用の末尾")

    with pytest.raises(ValueError, match="末尾"):
        tool["endpoints"](broken(), tool["requests"](a, order))
    with pytest.raises(ValueError, match="両端"):
        tool["endpoints"](list(frames())[:2], tool["requests"](a, order))


@pytest.mark.parametrize(
    "method,mode", [("blend", None), ("free", None), ("energy", "initial"), ("energy-delayed", "delayed")]
)
def test_seeding_with_energy_keeps_the_same_boundary_active_candidates_and_limit(monkeypatch, method, mode):
    fixed = np.array([0, 4])
    m = SimpleNamespace(cut=fixed)
    contact = SimpleNamespace(ids=np.arange(4))
    parent = object()
    x = np.arange(15, dtype=float).reshape(5, 3)
    a = SimpleNamespace(x=x, mu=np.array([0.1, 0.2, 0.0, 0.0]))
    b = SimpleNamespace(x=x * 0.5, mu=np.array([0.4, 0.0, 0.1, 0.0]))

    def check(model, h, seed, loads, verbose, *, energy_predictor):
        assert model is parent and h is contact and not verbose and energy_predictor == mode
        np.testing.assert_array_equal(loads, np.zeros(4) if method == "free" else (a.mu + b.mu) / 2)
        return 1, 2, 3

    monkeypatch.setitem(tool["path"], "solve", check)
    state, nu, n, seed = tool["solve_inside"](parent, contact, m, a, b, -x, method, False)
    assert (state, nu, n) == (1, 2, 3)
    expected = 0.75 * x
    expected[fixed] = -x[fixed]
    np.testing.assert_array_equal(seed, expected)
    with pytest.raises(ValueError, match="初期値"):
        tool["solve_inside"](parent, contact, m, a, b, -x, "endpoint", False)


@pytest.mark.parametrize(
    "side,first", [("left", [(2, 0, 8), (4, 2, 8), (6, 4, 8)]), ("right", [(6, 0, 8), (4, 0, 6), (2, 0, 4)])]
)
def test_marching_one_side_retains_both_endpoints_and_checks_every_branch(side, first):
    visited = []

    def visit(i, j, k):
        visited.append((i, j, k))
        return i

    def check(i, j):
        return dict(covered=(j > 2 or i > 0))

    points, tree, ok = tool["refine"](8, 2, visit, check, march=side)
    assert visited == [(0, None, None), (8, None, None), *first, (1, 0, 2)]
    assert not ok
    assert points == [0, 1, 2, 4, 6, 8]
    reference = tool["refine"](8, 2, lambda i, *a: i, check)
    assert (points, tree, ok) == reference
    assert [(r["first"], r["second"]) for r in tree if r["leaf"]] == list(zip(points[:-1], points[1:], strict=True))


def test_marching_requires_an_unambiguous_sequence_and_at_least_four_subintervals(monkeypatch):
    args = "tool parent study --case b w v --history h --out o --step 23 --seed blend --march left".split()
    record = []
    monkeypatch.setitem(tool["main"].__globals__, "run", record.append)
    for more in (
        "",
        "--min-depth 1",
        "--min-depth 5",
        "--min-depth 2 --replay prior",
        "--min-depth 2 --midpoint-at 23 free",
        "--min-depth 2 --midpoint-seed right",
    ):
        monkeypatch.setattr("sys.argv", args + more.split())
        with pytest.raises(SystemExit):
            tool["main"]()
    monkeypatch.setattr("sys.argv", args + ["--min-depth", "2"])
    tool["main"]()
    assert len(record) == 1 and record[0].march == "left" and record[0].seed == "blend"
