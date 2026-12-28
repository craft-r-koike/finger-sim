"""支持底面の形状誤差と付着層の実体要素の数を独立に変える。"""

import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip.comparison import numerical_axis
from fingersim.fem.pip.geometry import bones
from fingersim.fem.pip.model import PipCase, make_pip
from fingersim.fem.pip.registration import registration
from fingersim.fem.pip.study import plan
from fingersim.fem.pip.support import CLEARANCE, corners, refined_bound, support_base
from fingersim.fem.pip.surfaces import validate_assembly


def test_subdivision_changes_only_bone_facing_geometry():
    p = runpy.run_path(str(Path(__file__).parents[1] / "tools/prepare-pip-refinement.py"))
    old = p["union"](p["WITH_DIRECTIONS"])
    new = p["union"](p["WITH_FITTING"])
    assert len(old) == 265 and len(new) == len(old) + 10
    assert old.items() <= new.items()
    group = plan("fitting")
    assert len(group) == 15
    for c in group.values():
        original = replace(c, support_resolution=8)
        assert original.key in old and "support_resolution" not in original.input_parameters()
        if c.support_resolution != 8:
            assert c.key not in old
            assert numerical_axis(original, c) == "support_resolution"
    with pytest.raises(ValueError):
        PipCase(support_resolution=128)
    for wrong in (True, 0, 8.0, 9):
        with pytest.raises(ValueError):
            replace(original, support_resolution=wrong)


@pytest.mark.parametrize("n", [1, 2, 4, 16, 32, 64])
def test_refined_bound_against_exhaustive_rectangles(n):
    # ゆがんだ支持面。三角形の投影に頂点や中心が含まれない小区画も調べる。
    bottom = np.array([[[0.0, 0, 0], [1.1, 0, 0.12]], [[0, 1, -0.06], [1, 0.9, 0.02]]])
    tri = np.array([[0.35, 0.56, 0.04], [0.38, 0.53, 0.1], [0.34, 0.62, 0.02]])
    u, v = np.meshgrid(*[np.linspace(0, 1, n + 1)] * 2)
    w = np.stack(((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v), -1)
    abc = w @ corners(bottom)[0, 0]
    edges = tri[1:] - tri[0]
    projected = (abc[..., :2] - tri[0, :2]) @ np.linalg.inv(edges[:, :2])
    gap = (projected @ edges[:, 2] + tri[0, 2] - abc[..., 2])[..., None]
    bary = np.concatenate([projected, 1 - projected.sum(-1, keepdims=True)], -1)
    mask = (corners(bary).max(-2) >= -1e-10).all(-1)
    expected = corners(gap)[mask].max()
    actual = refined_bound(bottom, tri[None], n)
    assert actual.item() == pytest.approx(expected, abs=1e-13)


def test_thin_triangle_and_interior_maximum_with_known_bound():
    bottom = np.array([[[0.0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0.12]]])
    tri = np.array([[[0.27, 0.65, 0.093], [0.28, 0.66, 0.061], [0.32, 0.67, 0.02]]])
    exact = 0.093 - 0.12 * 0.27 * 0.65
    levels = [refined_bound(bottom, tri, n).item() for n in (1, 8, 128, 2048, 32768)]
    assert np.all(np.diff(levels) <= 1e-13) and exact <= levels[-1] <= exact + 0.0003
    tri[:, :, 0] = 0.27
    assert refined_bound(bottom, tri, 2048).item() >= exact
    with pytest.raises(ValueError):
        refined_bound(bottom, tri, 7)
    with pytest.raises(ValueError):
        refined_bound(bottom, tri + 2, 8)


@pytest.mark.parametrize("level", [0, 1])
def test_fitted_models_preserve_tendon_and_clearance(level):
    pytest.importorskip("igl")
    c = plan("fitting")["dorsal_bond_section4_two" + ("_medium" if level else "")]
    base = make_pip(c)
    p = bones()[1]
    last = base.attachment.reference
    for n in (128, 2048):
        deck = make_pip(replace(c, support_resolution=n))
        assert deck.n == base.n and deck.ne == base.ne
        np.testing.assert_array_equal(deck.attachment.nodes, base.attachment.nodes)
        for name, sheet in deck.sheets.items():
            np.testing.assert_array_equal(sheet.reference, base.sheets[name].reference)
        q = deck.attachment.reference
        np.testing.assert_array_equal(q[..., :2], last[..., :2])
        # 下端は丸め前の中央索節点から計算される。層を生成した後の再投影は丸め誤差を含む。
        top = deck.sheets["central"].reference[0, :, -q.shape[2] :]
        np.testing.assert_array_equal(q[0], support_base(top, n))
        np.testing.assert_array_equal(q[-1], top.round(11))
        assert np.max(q[0, ..., 2] - last[0, ..., 2]) < 1e-9
        assert np.max(last[0, ..., 2] - q[0, ..., 2]) > 1e-6
        assert refined_bound(q[0], p.vertices[p.faces], 4 * n).max() <= -CLEARANCE + 1e-8
        gaps = validate_assembly(deck)
        assert registration(deck, gaps)["tissues"]["interface"]["fit_subdivisions"] == n
        last = q


@pytest.mark.parametrize("parent_n", (8, 128, 2048))
def test_local_exchange_replaces_only_the_bone_surface(parent_n):
    from fingersim.fem.pip.interphase import build, matched_cases

    base = plan("fitting")["dorsal_bond_section4_two"]
    c = replace(base, support_resolution=parent_n)
    d = make_pip(c)
    case = matched_cases(c, [96])[0]
    x = d.sheets["central"].reference[:, :, -33:]
    parent = {"central": np.stack([x, x.copy()]), "interface": np.stack([d.attachment.reference] * 2)}
    parent["central"][1, :, :, 0, 0] += 0.01
    meta = dict(
        matched=True,
        parent_support=2,
        support_resolution=parent_n,
        columns=96,
        stride=4,
        last_flexion_deg=90,
        contact_load_N=0.0,
    )
    ref = parent, np.zeros(2), np.arange(2.0), meta
    ctrl, idx, motion = build(ref, case)
    other = 128 if parent_n == 2048 else 2048
    with pytest.raises(ValueError, match="区間分割"):
        build(ref, case, support_resolution=other)
    with pytest.raises(ValueError, match="区間分割"):
        build(ref, replace(case, support=0, modulus=0), exchange=True, support_resolution=other)
    new, ids, m = build(ref, case, exchange=True, support_resolution=other)
    np.testing.assert_array_equal(idx, ids)
    np.testing.assert_array_equal(motion, m)
    X, Y = [np.concatenate([p[0] for p in deck.pieces.values()]) for deck in (ctrl, new)]
    np.testing.assert_allclose(X[idx - 1], d.attachment.reference, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(X[:, :2], Y[:, :2])
    np.testing.assert_array_equal(X[ctrl.sheets["central"].nodes - 1], Y[new.sheets["central"].nodes - 1])
    assert abs(X[:, 2] - Y[:, 2]).max() > 1e-5


def test_geometric_enclosure_bounds_lift_and_active_cell():
    from fingersim.fem.pip.support import corner_lift

    bottom = np.array([[[0.0, 0, 0], [1, 0, 0]], [[0, 1, 0], [1, 1, 0.12]]])
    tri = np.array([[[0.27, 0.65, 0.093], [0.28, 0.66, 0.061], [0.32, 0.67, 0.02]]])
    exact = 0.093 - 0.12 * 0.27 * 0.65
    before = (-np.inf, np.inf)
    for n in (1, 8, 128, 2048, 32768):
        lower, upper = refined_bound(bottom, tri, n, bracket=True)
        assert before[0] <= lower.item() <= exact <= upper.item() <= before[1]
        np.testing.assert_array_equal(upper, refined_bound(bottom, tri, n))
        before = lower.item(), upper.item()
    assert upper.item() - lower.item() < 0.0004
    np.testing.assert_array_equal(corner_lift(np.array([[-1.0, 2.0], [4.0, 3.0]])), [[0, 2, 2], [4, 4, 3], [4, 4, 3]])
    # ほぼ鉛直な三角形の外接箱による上界を下界に流用できない。
    tri[:, :, 0] = 0.27
    lower, upper = refined_bound(bottom, tri, 128, bracket=True)
    assert lower.item() == -np.inf and upper.item() >= exact


def test_fitting_report_for_a_wedge_and_reference_geometry():
    api = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-fit.py"))
    top = np.array([[[0.0, 0, 0], [2, 0, 0]], [[0, 1, 0], [1.0, 1, 0.12]]])
    area, volume = api["thickness_volume"](top, np.array([[0.1, 0.1], [0.2, 0.2]]))
    # ∫(2 − y)(0.1 + 0.1y)dy
    assert area == pytest.approx(1.5)
    assert volume == pytest.approx(0.2 + 0.05 - 0.1 / 3)
    with pytest.raises(ValueError):
        api["geometry"](0, 2048)
    summary, nodes = api["geometry"](0, 4096)
    assert len(nodes) == 3 * 117
    assert all(row["min_clearance_lower_mm"] >= CLEARANCE - 1e-8 for row in summary)
    assert summary[0]["max_excess_lower_mm"] > 0.01
    assert summary[-1]["max_excess_upper_mm"] < 0.0001
    assert summary[0]["volume_mm3"] < summary[1]["volume_mm3"] < summary[2]["volume_mm3"]


def test_crossed_parent_and_local_fit_separates_motion_and_material_geometry():
    api = runpy.run_path(str(Path(__file__).parents[1] / "tools/summarize-pip-junction.py"))
    names = api["QUANTITIES"] + api["SUPPORT"] + ("central_full_min_J", "support_full_min_J", "rim_full_min_J")
    runs = []
    for i, u in enumerate((8, 128, 2048)):
        for j, v in enumerate((8, 128, 2048)):
            y = (3 * i + j * 4 + i * j * 2) * np.array([0.0, 1.0, 0.25])
            runs.append(
                dict(
                    level=0,
                    cells=96,
                    modulus=6,
                    support=2,
                    layers=4,
                    parent_support=2,
                    parent_resolution=u,
                    support_resolution=v,
                    parent=str(u),
                    parent_xplt=f"file{u}",
                    profile="uniform",
                    passed=not (i == 0 and j == 1),
                    initial="same",
                    boundary=f"motion-{u}",
                    values={k: y for k in names},
                )
            )
    sample = api["fit_crossed"]
    angles = [0, 90, 0]
    rows, groups = sample(runs, angles)
    assert len(groups) == 3 and len(rows) == 3 * 3 * len(names)
    assert [a["passed"] for a in groups] == [False, True, True]
    assert [a["phase"] for a in rows[:3]] == ["flexion", "flexion", "extension"]
    assert (rows[1]["local"], rows[1]["cut_motion"], rows[1]["interaction"], rows[1]["total"]) == (5, 4, 2, 9)
    with pytest.raises(ValueError, match="9 通り"):
        sample(runs[:-1], angles)
    for k, value in (
        ("parent_xplt", "wrong"),
        ("boundary", "wrong"),
        ("initial", "wrong"),
        ("support_resolution", 2),
        ("parent_support", 4),
    ):
        with pytest.raises(ValueError):
            sample([*runs[:-1], runs[-1] | {k: value}], angles)


def test_matched_cuts_keep_parent_resolution_even_if_local_name_repeats():
    from dataclasses import asdict

    from fingersim.fem.pip.interphase import matched_cases

    summary = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "summarize-pip-refinement.py"))
    cases = summary["refinement_models"]()
    alias = summary["aliases"]()
    name = summary["matched_label"]
    source = plan("fitting")["dorsal_bond_section4_two"]
    actual = set()
    for resolution in (8, 128, 2048):
        parent = replace(source, support_resolution=resolution)
        assert cases[alias[parent.key]] == parent
        test = matched_cases(parent, [32])[0]
        row = asdict(test) | dict(name=test.name)
        actual.add(name(parent, row))
        with pytest.raises(ValueError, match="切断条件"):
            name(parent, row | dict(support=4))
        with pytest.raises(ValueError, match="切断条件"):
            name(replace(parent, level=1), row)
    assert len(actual) == 3
