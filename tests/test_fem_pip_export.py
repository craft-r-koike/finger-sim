"""M2 再検証の入力・成否を重複なく照合する。"""

import csv
import json
import runpy
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import pytest

from fingersim.fem.pip import comparison, study

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "export-pip-refinement.py"))


def make(root, name):
    out = root / name
    out.mkdir()
    plan = study.plan(name)
    inputs = []
    cases = {v.key: v for v in plan.values()}
    with (out / "trials.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["name", "id", "variant", "status"])
        w.writeheader()
        for label, c in plan.items():
            row = dict(status="failed", id=c.key, variant=c.variant)
            w.writerow(dict(name=label, **row))
            inputs.append(
                dict(
                    case=asdict(c),
                    row=dict(**row, input_sha256="f" * 64, nodes=12, peak_rss_bytes=0, process_s=1.0, threads=1),
                )
            )
    pairs = {}
    for a, b in combinations(plan.values(), 2):
        axis = comparison.numerical_axis(a, b)
        if not axis:
            continue
        if (getattr(a, axis) > getattr(b, axis)) != (axis == "increment"):
            a, b = b, a
        pairs[a.key, b.key] = dict(
            axis=axis,
            first=a.key,
            second=b.key,
            ok=False,
            inputs_accepted=False,
            reason="未完了の計算を含む",
            diagnostic_only=False,
        )
    tests = [
        dict(axis=pairs[a, b]["axis"], ids=[a, b, c], **comparison.trend(pairs[a, b], pairs[b, c]))
        for a, b, c in api["sweep_keys"](cases, pairs)
    ]
    data = dict(
        test="P02",
        suite=name,
        format=1,
        inputs=inputs,
        names={c.key: n for n, c in plan.items()},
        pairs=list(pairs.values()),
        sweeps=tests,
        overlay={},
        scopes=[],
        repeats=[],
        full_convergence=False,
        ok=False,
        m2_ok=False,
        p01_ok=False,
    )
    (out / "p02.json").write_text(json.dumps(data))
    for file in ("differences.csv", "pip.html"):
        (out / file).write_text("sample\n")
    return out


def test_refinement_digest_keeps_rejected_trials_and_refuses_missing_sweeps(tmp_path):
    a, b = [make(tmp_path, k) for k in ("paired_layers", "paired_margin")]
    report = api["export"]([a, b], tmp_path / "out")
    assert report["eligible_sweeps"] == report["eligible_pairs"] == 0
    assert report["files"]["trials.csv"]["rows"] < report["files"]["names.csv"]["rows"]
    assert report["files"]["trials.csv"]["rows"] == report["unique"]["failed"]
    assert "paired_margin" not in report["absent"] and "footprint_layers" in report["absent"]
    assert "pressure.csv" not in report["files"]
    with pytest.raises(ValueError):
        api["collect"]([a, a])
    p = json.loads((a / "p02.json").read_text())
    p["sweeps"].pop()
    (a / "p02.json").write_text(json.dumps(p))
    with pytest.raises(ValueError, match="三段階の検査"):
        api["collect"]([a, b])


def test_rechecks_three_levels_instead_of_promoting_last_pair():
    # 粗→中は基準外、中→細は基準内でも絶対差が縮まない。
    a, b, c = "abc"

    def pair(x, y, error, ok):
        return dict(
            first=x, second=y, axis="solid_layers", inputs_accepted=True, curves={"a3": dict(ok=ok, max_abs=error)}
        )

    pairs = {(a, b): pair(a, b, 0.2, False), (b, c): pair(b, c, 0.2, True), (a, c): pair(a, c, 0.4, False)}
    sweep = dict(ids=[a, b, c], axis="solid_layers", ok=False, violations=["a3"])
    assert api["check_sweep"](sweep, pairs)["failed"] == "a3"
    with pytest.raises(ValueError):
        api["check_sweep"](dict(sweep, ok=True, violations=[]), pairs)
    pairs[b, c]["curves"]["a3"]["max_abs"] = 0.19
    assert api["check_sweep"](dict(sweep, ok=True, violations=[]), pairs)["ok"]


def test_duplicate_rows_do_not_override_or_inflate():
    d = {}
    for k in ("one", "two"):
        api["retain"](d, "same", dict(status="rejected"), k)
    assert len(d) == 1 and d["same"][1] == ["one", "two"]
    with pytest.raises(ValueError):
        api["retain"](d, "same", dict(status="completed"), "three")


def quartet():
    """Two thicknesses, two step sizes. 1 degree missing from coarse. 2 degrees at both."""
    grid = {(c.solid_layers, c.increment): c for c in study.plan("paired_steps").values()}
    a, b, c, d = [grid[key] for key in ((2, 2), (4, 2), (2, 1), (4, 1))]
    cases = {m.key: m for m in (a, b, c, d)}
    pairs = {}

    def value(case, point):
        if point == (0, 1) and case is d:
            return 1.4
        if point == (1, 2):
            if case is d:
                return 1.17
            if case is c:
                return 1.01
            if case is b:
                return 1.1
        return 1.0

    for x, y in ((a, b), (c, d), (a, c), (b, d)):
        t = x.angles[x.preload :]
        points = list(comparison.Observation(x, {}, t, {}).samples)
        p = comparison.curve(
            [value(x, k) for k in points], [value(y, k) for k in points], 0.05, 0.001, "pressure", points
        )
        curves = {k + "_p95_MPa": dict(p, errors=p["errors"][:]) for k in comparison.criteria(a, False)[1]}
        pairs[x.key, y.key] = dict(
            inputs_accepted=True, axis=comparison.numerical_axis(x, y), points=points, curves=curves
        )
    return cases, pairs


def test_peak_between_coarse_angles_and_step_interaction():
    cases, pairs = quartet()
    checks = api["step_interaction"](cases, pairs)
    assert len(checks) == 4
    for row in checks:
        assert row["peak_at_added_pose"] and row["fine_mesh_deg"] == 1
        assert row["fine_mesh_MPa"] == pytest.approx(0.4)
        assert row["fine_at_common_MPa"] == pytest.approx(0.16)
        assert row["interaction_deg"] == 2 and row["interaction_branch"] == "extension"
        assert row["interaction_MPa"] == pytest.approx(0.06)
        assert row["time_after_MPa"] == pytest.approx(0.07)
        assert row["time_before_MPa"] == pytest.approx(0.01)
        assert row["coarse_time_ok"] and not row["fine_time_ok"]


def test_step_interaction_rejects_disagreement():
    cases, pairs = quartet()
    first = next(iter(pairs.values()))
    errors = first["curves"]["fdp_a3_p95_MPa"]["errors"]
    errors[1] = 0.003
    with pytest.raises(ValueError, match="変更順"):
        api["step_interaction"](cases, pairs)
    errors[1] = None
    with pytest.raises(ValueError, match="共通する接触姿勢"):
        api["step_interaction"](cases, pairs)
    first["points"].reverse()
    with pytest.raises(ValueError, match="指定姿勢"):
        api["step_interaction"](cases, pairs)
    first["points"].reverse()
    first["inputs_accepted"] = False
    assert all(not r["inputs_accepted"] and "interaction_MPa" not in r for r in api["step_interaction"](cases, pairs))


def test_motion_rows_keep_sign_and_compare_at_pressure_peak():
    from copy import deepcopy

    case = next(iter(study.plan("paired_layers").values()))
    tests, contacts = comparison.criteria(case, False)
    points = [[0, 0], [0, 75], [1, 75], [1, 0]]
    a = [0.0, 1.0, 2.0, 2.3]
    b = [0.0, 1.08, 1.6, 2.3]
    c = [0.0, 1.5, 2.0, 2.1]
    curves = {k: comparison.curve(a, b, *tests[k], points) for k in api["index"]["FLEXOR"]}
    for k in contacts:
        name = k + "_p95_MPa"
        curves[name] = comparison.curve(a, c, *tests[name], points)
    pair = dict(first="first", second="second", axis="penalty", inputs_accepted=True, points=points, curves=curves)
    check = api["motion_rows"]
    rows = list(check(pair, case))
    assert len(rows) == 6
    for row in rows:
        assert row["branch"] == "extension" and row["angle_deg"] == 75
        assert row["second_minus_first_at_peak"] == pytest.approx(-0.4)
        assert row["second_minus_first_at_fdp_a3_p95_peak"] == pytest.approx(0.08)
        assert not row["ok"]
    for field, value in dict(relative=0.0, limit=0.01, ok=True, branch="flexion", errors=[None] * 4).items():
        p = deepcopy(pair)
        p["curves"]["fdp_tension_N"][field] = value
        with pytest.raises(ValueError, match="組織量"):
            list(check(p, case))
    one = deepcopy(pair)
    del one["curves"]["a3_extension_mm"]
    with pytest.raises(ValueError, match="不足"):
        list(check(one, case))
    assert not list(check(dict(axis="extension", curves=curves), case))
    assert not list(check({}, case))
