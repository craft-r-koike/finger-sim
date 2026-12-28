"""連成面の形状交換。その順序、非接触、親面集計の検査。"""

import runpy
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip import pressure_split as split


def test_paths_keep_all_orders_and_interaction_terms():
    i, j, k, h = np.indices((2,) * 4)
    q = 1.0 + i * 0.1 - j * 0.05 + k * 0.04 + h * 0.02 + 0.8 * i * j + 0.12 * i * j * k
    m = split.summarize(q, 0.995, q.flat[-1])
    assert m["primary_MPa"] == pytest.approx(0.1 + 0.4 + 0.04)
    assert m["primary_min_MPa"] == pytest.approx(0.1)
    assert m["primary_max_MPa"] == pytest.approx(1.02)
    assert m["secondary_MPa"] == pytest.approx(-0.05 + 0.4 + 0.04)
    assert m["separate_detail_MPa"] == pytest.approx(0.04 + 0.04)
    assert m["grouping_MPa"] == pytest.approx(0.02)
    assert m["common_MPa"] == pytest.approx(0.1 - 0.05 + 0.8 + 0.06)
    assert m["coupling_MPa"] == pytest.approx(0.8)
    assert m["partition_MPa"] == pytest.approx(0.005)
    for keys in [("common", "detail", "grouping"), ("primary", "secondary", "separate_detail", "separate_grouping")]:
        assert sum(m[key + "_MPa"] for key in keys) + m["partition_MPa"] + m["extra_MPa"] == pytest.approx(
            m["difference_MPa"]
        )


def test_no_pressure_is_inferred_for_missing_intermediates():
    q = np.ones((2,) * 4)
    q[0, 1, 1, 1] = np.nan
    a = split.summarize(q, 1, 1)
    assert a["aligned_defined"] and not a["crossed_defined"] and "primary_MPa" not in a
    q[1, 1, 0, 0] = np.nan
    b = split.summarize(q, 1, 1)
    assert not b["aligned_defined"] and "common_MPa" not in b
    with pytest.raises(ValueError):
        split.summarize(np.ones((2,) * 4), 1.0, 0.9)
    with pytest.raises(ValueError):
        split.path_terms(np.ones((2, 2)), ("a", "a"))
    with pytest.raises(ValueError):
        split.summarize(np.ones((2,) * 3), 1, 1)


def test_lifted_contact_and_rigid_motion():
    x = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, 1, 0], [0.0, 1, 0], [1.0, 2, 0], [0.0, 2, 0]])
    shared = x + [0.15, 0.01, 0.23]
    fine = shared.copy()
    fine[[2, 3], 2] += [0.05, 0.02]
    idx = np.array([[0, 1, 2, 3], [3, 2, 4, 5]], int)
    for ids in (idx, idx[:, :3]):
        q = split.split_motion(ids, x, shared, fine)
        np.testing.assert_allclose(q[1, 1], fine[ids])
        np.testing.assert_allclose(q[0, 0], x[ids])
        np.testing.assert_allclose(q[0, 1] - q[0, 0], q[1, 1] - q[1, 0], atol=1e-15)
        np.testing.assert_allclose(q[1, 0] - q[0, 0], q[1, 1] - q[0, 1], atol=1e-15)
    with pytest.raises(ValueError, match="反転"):
        split.split_motion(idx, x, shared, fine * [-1, 1, 1])
    with pytest.raises(ValueError):
        split.split_motion(idx - 1, x, shared, fine)


def test_parent_faces_no_crossing_between_fds_slips():
    k = split.parent_faces((4, 3), (2, 4)).reshape(8, 12)
    assert k[:4].max() == 5 and k[4:].min() == 6
    np.testing.assert_array_equal(k[::2, ::4], np.arange(12).reshape(4, 3))
    np.testing.assert_array_equal(np.bincount(k.ravel()), np.full(12, 8))
    for bad in ((1, 1.0, 1), (1, 0), (False, 1)):
        with pytest.raises(ValueError):
            split.parent_faces((2, 3), bad)


viewer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "render-pip-coupled-pressure.py"))


def example():
    cube = np.arange(1, 17, dtype=float).reshape(2, 2, 2, 2) / 16
    trial = dict(
        contact="fdp_a3",
        phase="flexion",
        angle_deg="72",
        first_MPa="0.0625",
        second_MPa="1",
        first_face="8",
        second_face="10",
        limit_mm="0.01",
        aligned_sample_gaps_ok="True",
        crossed_sample_gaps_ok="True",
        force_111_N="2",
        redistributed_load_N="0.01",
        redistributed_area_mm2="0.04",
        area_111_mm2="3",
    )
    for i in range(8):
        trial[f"max_sample_gap_{i:03b}_mm"] = "0.002"
    for i in range(16):
        trial[f"p{i:04b}_MPa"] = str((i + 1) / 16)
    for key in viewer["directions"]:
        trial[key] = "0.001"
    trial.update({k: str(v) for k, v in split.summarize(cube, 0.0625, 1).items()})
    refs = [
        dict(phase="flexion", angle_deg="72", fdp_a3_p95_MPa=p, fdp_a3_normal_N="2", fdp_a3_area_mm2="3")
        for p in ("0.0625", "1")
    ]
    return trial, refs


def test_pressure_view_recomputes_terms_and_marks_incomplete_contact():
    trial, refs = example()
    sample = viewer["sample"]
    s = sample(trial, *refs)
    assert s["p"] == [0.0625, 1]
    assert s["common"][0] == 0.75
    assert s["primary"][0] == 0.5
    assert s["values"] == [(k + 1) / 16 for k in range(16)]
    # 主面と相手面を別々に動かした途中だけ接触しない。
    trial.pop("p1000_MPa")
    trial.pop("p1001_MPa")
    trial["crossed_defined"] = "False"
    trial["coupling_MPa"] = ""
    v = sample(trial, *refs)
    assert v["values"][8] is None
    assert v["common"] == s["common"]
    assert "primary" not in v and v["coupling_MPa"] is None
    refs[1]["fdp_a3_p95_MPa"] = ""
    refs[1].update(fdp_a3_normal_N="0", fdp_a3_area_mm2="0")
    trial.update(
        second_MPa="",
        second_face="",
        force_111_N="0",
        area_111_mm2="0",
        p1110_MPa="",
        p1111_MPa="",
        aligned_defined="False",
    )
    v = sample(trial, *refs)
    assert v["p"] == [0.0625, None]
    assert "common" not in v and v["difference_MPa"] is None


@pytest.mark.parametrize(
    "key,wrong",
    [
        ("primary_MPa", "1"),
        ("first_MPa", "0"),
        ("angle_deg", "12"),
        ("phase", "extension"),
        ("max_sample_gap_101_mm", "0.2"),
        ("p1100_MPa", "0"),
        ("p1100_MPa", ""),
        ("first_face", "0"),
        ("first_face", "1.25"),
        ("second_face", ""),
        ("area_111_mm2", "2"),
        ("force_111_N", "1.2"),
        ("aligned_defined", "False"),
        ("limit_mm", "-0.1"),
    ],
)
def test_pressure_view_rejects_wrong_sample(key, wrong):
    trial, refs = example()
    trial[key] = wrong
    with pytest.raises(ValueError):
        viewer["sample"](trial, *refs)


def test_pressure_view_keeps_distinct_reference_peak_and_curve_error():
    points = [(False, 0), (False, 90), (True, 0)]
    table = [[dict(fdp_a3_p95_MPa=v) for v in series] for series in (["0", "0.8", ""], ["0.05", "0.8", "0.9"])]
    obs = viewer["curves"](table, ["fdp_a3_p95_MPa"], points)["fdp_a3_p95_MPa"]
    assert obs["series"][0][-1] is None
    g = obs["grade"]
    assert g["unmatched"] == 1 and g["reference_peak"] == 0.8 and g["angle_deg"] == 0 and not g["ok"]


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_masked_permutations_include_both_ends_and_exclude_unobserved_values(n):
    from itertools import permutations
    from math import factorial

    cube = np.random.default_rng(n).random((2,) * n)
    labels = list("abcdef")[:n]
    allowed = np.ones_like(cube, dtype=bool)
    allowed[(1, 0)] = False
    out = split.path_statistics(cube, labels, allowed=allowed)
    assert out["total"] == out["available"] == factorial(n) == 2 * out["admissible"]
    steps = []
    for order in permutations(range(n)):
        if order.index(0) < order.index(1):
            continue
        key = [0] * n
        delta = np.zeros(n)
        for i in order:
            last = cube[tuple(key)]
            key[i] = 1
            delta[i] = cube[tuple(key)] - last
        steps.append(delta)
    for i, label in enumerate(labels):
        for suffix, fn in (("", np.mean), ("_min", np.min), ("_max", np.max)):
            assert out["limited_terms"][label + suffix + "_MPa"] == pytest.approx(fn(np.array(steps)[:, i]))
    for k in [0, -1]:
        bad = allowed.copy()
        bad.flat[k] = False
        blocked = split.path_statistics(cube, labels, allowed=bad)
        assert not blocked["admissible"] and not blocked["limited_terms"] and blocked["all_terms"]
    absent = cube.copy()
    absent[(1, 0)] = np.nan
    remaining = split.path_statistics(absent, labels, allowed=allowed)
    assert remaining["available"] == out["admissible"] == remaining["admissible"]
    assert not remaining["all_terms"] and not remaining["limited_terms"]
    for invalid in [allowed.astype(float), allowed.ravel()]:
        with pytest.raises(ValueError, match="順序"):
            split.path_statistics(cube, labels, allowed=invalid)


def test_joint_tissue_view_requires_all_eight_replays_and_checks_phase_and_factors():
    key = "fdp_a3_p95_MPa"
    ids = [str(i) for i in range(8)]
    info = dict(interaction=dict(axis="width", trials=ids), trials={name: "sha" + name for name in ids})
    points = [(False, 0.0), (True, 0.0)]
    raw = []
    trials = {}
    for i, name in enumerate(ids):
        settings = {k: "1" for k in viewer["axes"]}
        for j, k in enumerate(split.dimensions["width"]):
            settings[k] = str(1 + ((i >> j) & 1))
        settings.update(source=info["trials"][name], order="4", scale="1", fdp_axis="parent")
        history = {
            24 + q: {"phase": "extension" if ext else "flexion", "angle_deg": "0", key: str(1 + i + 2 * q)}
            for q, (ext, a) in enumerate(points)
        }
        trials[name] = (settings, history)
    for j in range(2):
        r = split.joint_effects(np.arange(8) + 1 + 2 * j, key)
        raw.append(
            dict(
                axis="width",
                quantity=key,
                pose=str(j),
                phase="extension" if j else "flexion",
                angle_deg="0",
                peak=str(j == 0),
                **{k: str(v) for k, v in r.items()},
            )
        )

    def build(rows):
        return viewer["joint_record"](info, trials, rows, points)

    result = build(raw)[key]
    assert result["peak"] == 0 and result["values"][1][8:] == [7, 7, 0, 1, 2, 4]
    for edit in (
        dict(term1="2"),
        dict(pose="1"),
        dict(peak="False"),
        dict(case3="222"),
        dict(phase="extension"),
        dict(term6=""),
    ):
        with pytest.raises(ValueError):
            build([raw[0] | edit, raw[1]])
    with pytest.raises(ValueError):
        build(raw[:-1])
    trials["3"][0]["fdp_l"] = "2"
    with pytest.raises(ValueError, match="倍率"):
        build(raw)


def test_joint_view_never_infers_an_effect_from_missing_pressure():
    key = "fdp_a3_p95_MPa"
    sample = [1, 2, None, 4, 5, 6, 7, 8]
    fields = split.joint_effects(sample, key)
    row = {k: ("" if v is None else str(v)) for k, v in fields.items()}
    assert viewer["joint_row"](sample, key, row)[8:] == [7, None, None, None, None, None]
    with pytest.raises(ValueError):
        viewer["joint_row"](sample, key, row | dict(interaction="0"))
