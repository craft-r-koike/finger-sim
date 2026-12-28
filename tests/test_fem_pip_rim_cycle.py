"""未確認の元区間や、平衡を解き直していない端点を混ぜない。"""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

tool = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-cycle.py"))


def report(a, b, d, leaf=True):
    r = dict(
        first=str(a),
        second=str(b),
        depth=str(d),
        leaf=str(leaf),
        covered="True",
        violations="",
        tendon_lower_J="0.8",
        support_lower_J="0.09",
        p1_clearance_mm=".1",
        p2_clearance_mm="-.03",
    )
    for key in tool["TESTS"]:
        r[key + "_status"] = "within"
        r[key + "_upper_mm"] = "1e-6"
        r[key + "_lower_mm"] = "0"
    return r


def test_depth_first_intervals_require_all_ends():
    check = tool["check_tree"]
    r = [report(0, 8, 0, False), report(0, 4, 1, False), report(0, 2, 2), report(2, 4, 2), report(4, 8, 1)]
    grid = [0, 2, 4, 8]
    assert check(grid, 8, r) == r[2:]
    for bad in (r[1:], r[:-1], r + r[-1:], r[:2] + r[3:], r[:2] + [r[3], r[2], r[4]]):
        with pytest.raises(ValueError):
            check(grid, 8, bad)
    for g in ([0, 2, 5, 8], [0, 2, 4], [1, 2, 4, 8]):
        with pytest.raises(ValueError):
            check(g, 8, r)
    for k, v in (
        ("free_hex_upper_mm", "1.00001e-6"),
        ("p2_clearance_mm", "-0.0311"),
        ("p1_clearance_mm", "0"),
        ("covered", "False"),
        ("tendon_lower_J", "0."),
        ("attached_hex_upper_mm", "inf"),
        ("support_lower_J", "nan"),
    ):
        with pytest.raises(ValueError):
            check(grid, 8, r[:-1] + [r[-1] | {k: v}])


def test_interval_classifies_failure_before_combining():
    fn = tool["interval_record"]
    r = report(1, 2, 0)
    assert fn(r) == (True, 1e-6)
    r.update(
        free_hex_lower_mm="2e-6",
        free_hex_upper_mm="2.1e-6",
        free_hex_status="exceeded",
        covered="False",
        violations="free_hex_exceeded",
    )
    assert fn(r) == (False, 2.1e-6)
    with pytest.raises(ValueError):
        fn(r | dict(free_hex_lower_mm="1.e-6"))
    r.update(free_hex_lower_mm="0", free_hex_status="unresolved", violations="free_hex_unresolved")
    assert fn(r) == (False, 2.1e-6)
    with pytest.raises(ValueError):
        fn(r | dict(violations="free_hex_exceeded"))


def test_recomputes_defect_with_internal_contact_work_on_entire_cycle():
    pts = []
    rows = []
    m = SimpleNamespace(cut=[0], grid=np.array([[1]]))
    for i, t in enumerate((0.0, 0.625, 1.0, 0.0)):
        x = np.array([[t, 0.0, 0.0], [0.0, t, 0.0]])
        pts.append(
            tool["Point"](
                i,
                x,
                np.array([[2 * t, 0.0, 0.0]]),
                np.array([[0.0, -0.01, 0.0]]),
                np.array([[0.01, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                dict(integrated_energy_N_mm=5 + t * t),
                {},
            )
        )
        rows.append(
            dict(
                cut_work_N_mm=t * t,
                p2_work_N_mm=0.01 * t,
                wall_work_N_mm=-0.01 * t,
                work_error_N_mm=0.0,
                net_work_error_N_mm=0.01 * t,
                including_wall_work_error_N_mm=0.0,
                peak_work_fraction=0.0,
                net_work_fraction=0.01 / 2.02,
                including_wall_work_fraction=0.0,
            )
        )
    ratios = tool["work_check"](pts, m, rows)
    assert ratios == pytest.approx(dict(cut=0.0, p2=0.01 / 2.02, wall=0.0))
    inserted = [dict(pt.row) for pt in pts]
    d = dict(work_ratios=ratios, work_passed=True)
    assert tool["work_check"](pts, m, inserted, d) == ratios
    with pytest.raises(ValueError):
        tool["work_check"](pts, m, inserted, d | dict(work_passed=False))
    for field in ("p2_work_N_mm", "wall_work_N_mm", "net_work_error_N_mm", "including_wall_work_fraction"):
        with pytest.raises(ValueError):
            tool["work_check"](pts, m, rows[:1] + [rows[1] | {field: 0.03}] + rows[2:])
    assert tool["supplements"]([], "abc", {}, []) == {}
    with pytest.raises(ValueError):
        tool["supplements"]([], "abc", {}, [59])


def test_material_response_checks_each_endpoint_with_uncertainty():
    lower = np.array([9.0, 4.0, 13.0, 11.0])
    upper = lower + np.array([0.00009, 0.00008, 0.00004, 0.00001])
    res = tool["response_effects"](lower, upper)
    assert res["matrix_alone_MPa"] == -5
    assert res["fiber_alone_MPa"] == 4
    assert res["interaction_MPa"] == 3
    assert res["matrix_mean_MPa"] == -3.5
    assert res["fiber_mean_MPa"] == 5.5
    assert res["joint_MPa"] == 2
    for key in ("matrix_mean", "fiber_mean", "matrix_alone", "fiber_alone", "joint", "interaction"):
        vals = []
        for bits in np.ndindex(2, 2, 2, 2):
            t = np.where(bits, upper, lower)
            vals.append(tool["response_effects"](t, t)[key + "_MPa"])
        assert min(vals) == pytest.approx(res[key + "_lower_MPa"])
        assert max(vals) == pytest.approx(res[key + "_upper_MPa"])
    for a, b in (
        (lower[:3], upper[:3]),
        (upper, lower),
        (lower, upper + 0.0001),
        ([-1] * 4, [-1] * 4),
        (lower, [np.nan] * 4),
    ):
        with pytest.raises(ValueError):
            tool["response_effects"](a, b)


def test_material_comparison_requires_matching_times_cuts_and_conditions(monkeypatch):
    monkeypatch.setitem(tool["compatible"].__globals__, "exchange_profile", lambda *args: None)

    def specimen():
        return SimpleNamespace(
            meta={
                "configuration": dict(source="x", rules=[2, 4], partition=[100], bonded_columns=2, begin="zero"),
                "common_wall": {"total": 12},
            },
            m=SimpleNamespace(cut=[1], bottom=[0]),
            data=[(np.zeros((3, 3)), dict(step=0, time=0, angle_deg=0), {})],
            order=[0],
            peak=0,
        )

    first, second = specimen(), specimen()
    second.data[0][0][2] += 1
    tool["compatible"](first, second)
    for node in (0, 1):
        other = specimen()
        other.data[0][0][node] += 0.01
        with pytest.raises(ValueError):
            tool["compatible"](first, other)
    for key in ("step", "time", "angle_deg"):
        other = specimen()
        other.data[0][1][key] = 1
        with pytest.raises(ValueError):
            tool["compatible"](first, other)
    second.meta["configuration"]["partition"] = [101]
    with pytest.raises(ValueError):
        tool["compatible"](first, second)


def test_extent_encloses_compressed_volume_of_peak_element():
    def measure(*args):
        rows = [dict(peak_element=2, peak_J=0.19, initial_upper_mm3=0.1, deformed_upper_mm3=0.1)]
        arrays = {
            "peak": [0.4, 0.5, 0.6],
            "initial_0": np.array([[0.05, 0.05], [0.04, 0.05]]),
            "deformed_0": np.array([[0.01, 0.01], [0.01, 0.01]]),
        }
        return rows, arrays

    record = dict(step=25, time=0.4, angle_deg=25.0, lower_MPa=55.0, bond_min_lower_J=0.15, element=2)
    args = (None, None, None, "plain", dict(J=0.19))
    f = tool["measure_extent"]
    (row,) = f(*args, record, measure)
    assert row["peak_width"] == 0.5 and row["initial_peak_lower_mm3"] == 0.04
    with pytest.raises(ValueError, match="応力最大点"):
        f(*args, record | {"element": 1}, measure)
