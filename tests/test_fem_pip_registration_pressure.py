"""停止点、自由表面二つ、法線係数の変更。混合状態を平衡解に数えない。"""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

tool = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-registration-pressure.py"))


def test_separate_anchor_and_both_moving_surfaces():
    a = np.arange(18.0).reshape(-1, 3)
    b = a + np.array([0.1, -0.2, 0.3])
    ids = np.array([[1, 0, 3, 4], [2, 1, 4, 5]])
    attached = np.array([True, False, False, True, False, False])
    modes, shift = tool["variants"](a, b, ids, attached)
    assert shift == pytest.approx([np.sqrt(0.14)] * 2)
    for i, j in np.ndindex(2, 2):
        expected = np.where(np.where(attached, i, j)[:, None], b, a)
        assert np.array_equal(modes[i, j], expected[ids])
    _, shift = tool["variants"](a, b, ids, np.zeros(len(a), bool))
    assert shift[0] == 0


def test_path_statistic_uses_the_correct_stiffness_and_each_saved_face(monkeypatch):
    def sections(a, b, order, radius):
        assert order == 4 and radius == 1.2
        # 停止点、主面、相手面の順に 1,2,4 増える
        return np.array([[2.0, 2 * (1 + a[0, 0, 0] + a[0, 1, 0] + b[0, 0, 0]), 0.001]])

    monkeypatch.setitem(tool["quad"], "sections", sections)

    def trial(j):
        y = np.zeros((1, 7, 3))
        y[0, [0, 1, 4], 0] = np.array([1.0, 2.0, 4.0]) * j
        side = np.array([[0, 1, 2, 3]])
        other = np.array([[4, 5, 6]])
        q = (1 + j) * (1 + 7 * j)
        model = SimpleNamespace(limit={"x": 0.015}, surfaces={"x": (side, other, 1.2, np.array([1.0 + j]))})
        return SimpleNamespace(
            xyz=y,
            name=str(j),
            model=model,
            params=dict(scale=1.0, fds_w=4, order=4),
            steps=[dict(phase="flexion", angle_deg="5")],
            area={"x": np.array([[[2.0, 2.0 * q]]])},
            original=lambda i, k: dict(face_id=1, p95_MPa=q),
        )

    a, b = trial(0), trial(1)
    mask = np.arange(7) == 0
    summary, fields = tool["exchange"](a, b, 0, "x", mask)
    assert summary["available_orders"] == summary["admissible_orders"] == 24
    assert [summary[k + "_MPa"] for k in tool["LABELS"]] == pytest.approx([1.5, 3.0, 6.0, 4.5])
    assert summary["change_MPa"] == 15.0
    states = {e["order"]: e["p95_MPa"] for e in fields}
    assert len(states) == 16 and states["1101"] == 8 and states["1011"] == 12
    b.area["x"][0, 0, 1] = 31.0
    with pytest.raises(ValueError, match="主面"):
        tool["exchange"](a, b, 0, "x", mask)


def test_curve_uses_only_matched_contact_and_keeps_the_worst_time():
    def row(i, x, y):
        return dict(
            n=4,
            contact="fds_p2",
            before_MPa=x,
            after_MPa=y,
            step=i,
            available_orders=24,
            admissible_orders=12 if i == 2 else 24,
            change_MPa=y - x if None not in (x, y) else None,
        )

    rows = [row(1, 10.0, 10.0), row(2, 2.0, 1.0), row(3, None, None)]
    peak = tool["summarize"](rows)[0]
    assert peak["step"] == 2 and peak["active"] == 2 and peak["excessive"] == 1 and peak["peak_difference_pct"] == 10.0
    bad = tool["summarize"](rows + [row(4, 1.0, None)])[0]
    assert bad["missing"] == 1 and bad["peak_difference_pct"] is None
