"""停止点近傍の微小接触。面積と法線荷重を元の区画ごとに再積分する。"""

import runpy
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

tool = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-registration-contact.py"))


@pytest.mark.skipif(not shutil.which("c++"), reason="C++17 が必要です")
def test_subdivide_very_narrow_triangular_target_and_keep_parent_stiffness():
    face = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    width = 0.00027
    front = face[::-1].copy()
    front[:, 2] = 0.1 * (front[:, 0] - width)
    pair = np.stack([face, face + [0, 1, 0]])
    tr = front[[[0, 1, 2], [0, 2, 3]]]
    target = np.concatenate([tr, tr + [0, 1, 0]])
    for k, t in ((1, False), (1, True), (2, False), (8, False)):
        q = tool["reintegrate"](pair, target, 4, k, 1.2, np.array([2.0, 3.0]), turns=t, budget=k * k)
        assert q[:, 0] == pytest.approx([width, width], abs=1.0e-12)
        assert q[:, 1] == pytest.approx(width**2 / 20 * np.array([2.0, 3.0]), abs=1.0e-12)
        a = tool["selection"](q)
        assert a["active"] == 2 and a["face"] == 2
        assert a["p95_MPa"] == pytest.approx(3 * width / 20)
        assert np.all(q[:, 3] > 0)
    with pytest.raises(ValueError):
        tool["reintegrate"](pair, target, 4, 2, 1.2, np.array([2.0, 0.0]))


def test_pressure_loses_an_active_face_without_filling_missing_values():
    def side(name, raw):
        x = np.array(raw)
        return SimpleNamespace(name=name, area={"bone": x[None]}, original=lambda i, k: tool["pressure_interval"](*x.T))

    a = side("a", [[2.0, 4.0], [1.0, 20.0]])
    b = side("b", [[0.5, 1.0], [0.0, 0.0]])
    row = dict(first="a", second="b", before_MPa="20", after_MPa="2", before_face="2", after_face="1")
    r = tool["compare"](a, b, 0, "bone", row)
    assert (r["first_active"], r["second_active"], r["common_active"]) == (2, 1, 1)
    assert r["changed_set_MPa"] == -18
    assert "tracked_pressure_MPa" not in r
    with pytest.raises(ValueError, match="順位面"):
        tool["compare"](a, b, 0, "bone", row | dict(after_face="2"))
