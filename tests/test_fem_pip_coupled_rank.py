"""主面ごとに順位・荷重・面積を検査し、集約前の面圧差も復元する。"""

import runpy
from pathlib import Path

import numpy as np
import pytest

tool = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-coupled-rank.py"))
pressure = tool["split_pressure"]


def test_changed_rank_and_unequal_child_pressures_are_separate():
    a = np.array([[0.3, 0.9], [0.2, 0.4], [0.5, 0.5]])
    b = np.array([[0.1, 0.1], [0.1, 0.2], [0.11, 0.44], [0.09, 0.27], [0.08, 0.48], [0.52, 0.52]])
    row = pressure(a, b, np.repeat(np.arange(3), 2))
    assert row["parent_first_face"] == 1 and row["parent_second_face"] == 2
    assert (row["child_face"], row["child_parent"]) == (5, 3)
    assert row["group_pressure_MPa"] == pytest.approx(1 / 0.6)
    assert row["load_MPa"] == pytest.approx((0.3 - 0.9) * (0.5 / 0.3 + 0.5 / 0.2))
    assert row["area_MPa"] == pytest.approx((0.3 + 0.9) * (0.5 / 0.2 - 0.5 / 0.3))
    assert row["rank_MPa"] == pytest.approx(0.71 / 0.2 - 0.3 / 0.2)
    assert row["group_change_MPa"] == pytest.approx(1 / 0.6 - 0.71 / 0.2)
    assert row["local_MPa"] == pytest.approx(6 - 1 / 0.6)
    assert row["delta_MPa"] == pytest.approx(6 - 3)


def test_lost_original_face_is_not_assigned_zero_pressure():
    a = np.array([[0.3, 0.9], [0.2, 0.4]])
    b = np.array([[0.0, 0.0], [0.0, 0.0], [0.1, 0.2], [0.2, 0.7]])
    idx = np.array([0, 0, 1, 1])
    row = pressure(a, b, idx)
    assert not row["tracked"] and "area_MPa" not in row
    one = pressure(a, b * 0, idx)
    assert one["second_MPa"] is None and not one["matched"] and not one["defined"]
    empty = pressure(a * 0, b * 0, idx)
    assert empty["first_MPa"] is None and empty["matched"] and not empty["defined"]
    with pytest.raises(ValueError):
        pressure(a, b, np.zeros(4, int))
    b[0, 1] = 0.03
    with pytest.raises(ValueError):
        pressure(a, b, idx)


def test_peak_must_use_original_branch_values_and_absence_count():
    a = np.array([[0.3, 0.9], [0.2, 0.4]])
    row = pressure(a, a * np.array([1.0, 2.0]), np.array([0, 1])) | dict(phase="extension", angle_deg=17.0)
    assert row["local_MPa"] == row["group_change_MPa"] == 0.0
    score = dict(
        valid="True",
        defined="True",
        points="1",
        unmatched="0",
        max_abs="3.",
        first_value="3",
        second_value="6",
        angle_deg="17",
        branch="extension",
        ok="False",
        relative=".5",
    )
    high = tool["verify_trial"]([row], score)
    assert high["tracked_count"] == 1 and high["peak"]
    for k, v in [
        ("valid", "False"),
        ("first_value", "1."),
        ("branch", "flexion"),
        ("angle_deg", "18"),
        ("unmatched", "1"),
    ]:
        with pytest.raises(ValueError):
            tool["verify_trial"]([row], score | {k: v})


def test_width_motion_reconstruction_retains_material_points_and_respects_frame():
    from types import SimpleNamespace

    cp = tool["cp"]
    knots = np.arange(5.0)
    op = cp["api"]["edge_spacing"].section_operator(knots, 2)
    ids = np.arange(2 * 9 * 3).reshape(2, 9, 3)
    models = [
        SimpleNamespace(grid={"fdp": ids}, X=np.zeros((ids.size + 2, 3)), factors={"fdp": (1, 2, 1)}, mesh=mesh)
        for mesh in (
            lambda k, x: cp["api"]["refine"](x, (1, 2, 1)),
            lambda k, x: cp["api"]["edge_spacing"].curved_section(x, op),
        )
    ]
    rng = np.random.default_rng(7428)
    locations = rng.random((2, ids.size + 2, 3))
    R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    offset = np.array([6.0, -4.0, 2.0])
    table = cp["section_fields"](models, locations, "fdp")
    moved = cp["section_fields"](models, locations @ R + offset, "fdp")
    assert len(table) == 8
    for k, y in table.items():
        np.testing.assert_allclose(moved[k], y @ R + offset, atol=2e-14, rtol=1e-14)
        np.testing.assert_array_equal(y[ids[:, ::2]], locations[k[0]][ids[:, ::2]])
        np.testing.assert_array_equal(y[-2:], locations[k[0]][-2:])
    for j in range(2):
        np.testing.assert_array_equal(table[j, j, j], locations[j])
    with pytest.raises(ValueError):
        cp["section_fields"](models, locations[:, :-1], "fdp")


def test_paired_shape_exchange_uses_both_projections_and_preserves_endpoints():
    import shutil
    from types import SimpleNamespace

    if not shutil.which("c++"):
        pytest.skip("C++17 が必要です")
    cp = tool["cp"]
    grid = np.arange(10).reshape(1, 5, 2)
    x, y = np.meshgrid(np.arange(2.0), np.arange(5.0) * 0.25)
    left = np.stack([x, y, np.zeros_like(y)], axis=-1).reshape(-1, 3)
    right = left + [0, 0, -0.003]
    u = cp["api"]["quads"](grid[0])
    v = cp["api"]["quads"](grid[0] + 10, True)
    key = "fdp_a3"
    op = cp["api"]["edge_spacing"].section_operator(np.arange(3), 2)
    pair = []
    for j in (0, 1):
        pos = np.vstack([left, right]).copy()
        pos[:10, 2] += j * 0.001
        pos[10:, 2] -= j * 0.002
        m = SimpleNamespace(
            grid={"fdp": grid + 10},
            X=pos,
            factors={"fdp": (1, 2, 1)},
            surfaces={key: (u, v, 1.2, np.full(4, 100.0))},
            limit={key: 0.01},
            d=SimpleNamespace(case=SimpleNamespace(paired_contact=True)),
            mesh=(lambda k, x: cp["api"]["edge_spacing"].curved_section(x, op))
            if j
            else (lambda k, x: cp["api"]["refine"](x, (1, 2, 1))),
        )
        a = SimpleNamespace(
            model=m,
            name=str(j),
            params=dict(scale=1.0, order=4),
            xyz=[pos],
            proof="k",
            steps=[dict(phase="flexion", angle_deg="20")],
        )
        A, F, gap = cp["projected"](a, key, pos[u], pos[v], 1.2, np.full(4, 100.0), 4)
        np.testing.assert_allclose(A, 0.25)
        np.testing.assert_allclose(F, A * (j + 1) * 0.3)
        assert gap == pytest.approx((j + 1) * 0.003)
        a.area = {key: [np.column_stack([A, F])]}
        a.original = lambda i, key, A=A, F=F: cp["pressure_interval"](A, F)
        pair.append(a)
    r = cp["section_peak"](*pair, "fdp", key, 0, 4)
    assert r["within"] == r["defined"] == 24
    for k in ("primary", "secondary", "interpolation", "detail"):
        assert r["limited_" + k + "_MPa"] == r[k + "_MPa"]
    np.testing.assert_allclose(
        [r[k + "_MPa"] for k in ("primary", "secondary", "interpolation", "detail", "delta")],
        [0.1, 0.2, 0, 0, 0.3],
        atol=1e-11,
    )
    pair[0].area[key][0][0, 0] += 0.00001
    with pytest.raises(ValueError):
        cp["section_peak"](*pair, "fdp", key, 0, 4)


def test_rank_on_matching_sections_requires_one_change_and_preserves_orientation():
    from copy import deepcopy
    from types import SimpleNamespace as NS

    cp = tool["cp"]
    p = dict.fromkeys(tool["audit"]["axes"], 1)
    p.update(curved="none", a3_c=2, fdp_w=2, fds_spacing="uniform")
    ids = np.arange(10).reshape(1, 5, 2)
    u = np.array([[0, 1, 3, 2], [2, 3, 5, 4]])
    model = NS(
        X=np.zeros((20, 3)),
        bone=np.array([], int),
        grid={"fdp": ids, "a3": ids + 10},
        factors=dict.fromkeys(("a3", "fdp"), (1, 2, 1)),
        bodies=dict.fromkeys(("a3", "fdp"), (0, 0, 0, np.array([1, 0, 0]))),
        surfaces={k: (u.copy(), u + 10, 1.0, np.ones(2)) for k in cp["keys"]},
    )
    a = NS(params=p, model=model)
    b = deepcopy(a)
    b.params["scale"] = 2
    assert tool["rank_axis"](a, b) == "scale"
    with pytest.raises(ValueError):
        tool["rank_axis"](b, a)
    b.model.surfaces["fdp_a3"][0][0] = u[0, ::-1]
    with pytest.raises(ValueError):
        tool["rank_axis"](a, b)
    b = deepcopy(a)
    b.params["curved"] = "both"
    with pytest.raises(ValueError):
        tool["rank_axis"](a, b)
    for prev, changed in (("a3", "fdp"), ("fdp", "a3")):
        a.params["curved"] = prev
        ids = b.model.grid[changed]
        b.model.X[ids[:, 1], 1] = 0.02
        assert tool["rank_axis"](a, b) == "curved"
        assert cp["section_reference"](a, b) == changed
        with pytest.raises(ValueError):
            cp["section_reference"](b, a)
        b.model.X[ids[:, 2], 1] = 0.02
        with pytest.raises(ValueError):
            cp["section_reference"](a, b)
        b.model.X.fill(0)


def test_section_pose_selection_distinguishes_branches_and_refuses_missing_matches():
    from types import SimpleNamespace

    steps = [
        dict(phase=p, angle_deg=str(t), prescribed="True")
        for p, t in [("preload", 0), ("flexion", 65), ("extension", 65), ("extension", 64)]
    ]
    tr = SimpleNamespace(steps=steps)
    poses = tool["cp"]["poses"]
    assert poses(tr, ["e65", "f65"]) == [1, 2]
    for tags in (["f64"], ["e65", "e65"], ["e0"]):
        with pytest.raises(ValueError):
            poses(tr, tags)
