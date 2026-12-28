"""接触対ごとの法線係数だけを変える全組合せ。"""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip import pressure_split

control = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-contact-scale.py"))
pairs = control["PAIRS"]


def test_four_pairs_recover_every_interaction_and_check_every_change_order():
    # 第1と第3の対の交互作用、3対の交互作用、4対の交互作用を含める。
    def f(i):
        a, b, c, d = (bool(i >> n & 1) for n in range(4))
        return 7 + 2 * a - 3 * b + 0.75 * c + 0.05 * d + 0.6 * a * c - 0.3 * b * c * d + 1.2 * a * b * c * d

    values = np.array([f(i) for i in range(16)])
    r = pressure_split.joint_effects(values, "fdp_a3_p95_MPa", names=pairs)
    assert r["term5"] == pytest.approx(0.6)
    assert r["term14"] == pytest.approx(-0.3)
    assert r["term15"] == pytest.approx(1.2)
    assert r["interaction"] == pytest.approx(1.5)
    assert r["difference"] == pytest.approx(values[-1] - values[0])
    assert r[pairs[0]] == pytest.approx(2 + 0.6 / 2 + 1.2 / 4)
    assert r[pairs[1]] == pytest.approx(-3 - 0.3 / 3 + 1.2 / 4)
    for j, key in enumerate(pairs):
        marginal = [f(i | (1 << j)) - f(i) for i in range(16) if not i >> j & 1]
        assert r[key + "_min"] == pytest.approx(min(marginal))
        assert r[key + "_max"] == pytest.approx(max(marginal))
    for i in range(16):
        y = values.copy()
        y[i] = np.nan
        row = pressure_split.joint_effects(y, "fdp_a3_p95_MPa", names=pairs)
        assert row["available"] == 15 and row[f"case{i}"] is None and pairs[0] not in row
        assert ("difference" in row) == (i not in (0, 15))
        with pytest.raises(ValueError):
            pressure_split.joint_effects(y, "normal_N", names=pairs)


def test_isolation_of_input_parameters_and_endpoints():
    case = SimpleNamespace(
        paired_contact=True,
        position_correction=True,
        contact_tangent="full",
        layers=2,
        nominal_penalty=True,
        section_order=4,
    )
    base = dict(cycle=True, anchor="all", scale=1, order=4, af=[1] * 3, ff=[1] * 3, sf=[1] * 3)
    level = control["levels"]
    assert level(base, case) == 0 and level(dict(base, scale=2), case) == 15
    for i in range(1, 15):
        sub = [k for j, k in enumerate(pairs) if i >> j & 1]
        assert level(dict(base, double_contact=sub), case) == i
    for delta in (
        dict(cycle=False),
        dict(scale=0.5),
        dict(af=[2, 1, 1]),
        dict(order=8),
        dict(double_contact=[]),
        dict(double_contact=list(pairs)),
        dict(double_contact=["extra"]),
        dict(double_contact=[pairs[2], pairs[0]]),
        dict(double_contact=[pairs[1]], scale=2),
        dict(double_contact=[pairs[1]] * 2),
        dict(release=3),
    ):
        with pytest.raises(ValueError):
            level(dict(base, **delta), case)
    case.layers = 4
    with pytest.raises(ValueError):
        level(base, case)


def test_scale_replay_requires_all_sixteen_equilibria(monkeypatch):
    with pytest.raises(ValueError, match="16"):
        control["analyze"](None, dict.fromkeys(range(15)))
    d = SimpleNamespace(case=object())
    cases = {
        i: (
            dict(trial=f"t{i}"),
            SimpleNamespace(
                case=d.case,
                series={"holding_N_mm": np.array([0.1 + i, 0.2, 1.0])},
                angles=np.array([0.0, 1.0, 0.0]),
                samples={(0, 0.0): 0, (0, 1.0): 1, (1, 0.0): 2},
                row=dict(status="completed"),
            ),
        )
        for i in range(16)
    }

    def compare(d, first, second, axis, a, b):
        diff = max(abs(a.series["holding_N_mm"] - b.series["holding_N_mm"]))
        return [dict(quantity="holding_N_mm", defined=True, max_abs=diff)], None, None

    monkeypatch.setitem(control["loop"], "checks", compare)
    curves, rows = control["analyze"](d, cases)
    assert len(curves) == 33 and len(rows) == 3
    assert rows[0]["peak"] and rows[0][pairs[-1]] == pytest.approx(8)
    assert rows[-1]["phase"] == "extension"
    cases[5][1].row["status"] = "rejected"
    curves, rows = control["analyze"](d, cases)
    assert not rows and len(curves) == 33
    cases[5][1].angles[1] = 2.0
    with pytest.raises(ValueError):
        control["analyze"](d, cases)


def test_partial_replay_is_direction_specific_and_keeps_missing_values():
    partial = control["partial_poses"]
    key = pairs[1]
    r = dict(
        quantity=key + "_p95_MPa",
        phase="extension",
        angle_deg="4.0",
        available="8",
        **{"case" + str(i): "0.0001" if i >= 8 else "" for i in range(16)},
    )
    all_cases = dict(r, available="16", phase="flexion", **{"case" + str(i): "0.01" for i in range(16)})
    zero = dict(r, available="0", angle_deg="3", **{"case" + str(i): "" for i in range(16)})
    assert partial([r, all_cases, zero]) == {(key, "extension", 4.0): (False,) * 8 + (True,) * 8}
    with pytest.raises(ValueError):
        partial([r, r])
    with pytest.raises(ValueError):
        partial([dict(r, available="9")])
