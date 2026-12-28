"""接触面の向きと面積・法線荷重の集計区画の独立検査。"""

from __future__ import annotations

import runpy
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip.model import make_pip
from fingersim.fem.pip.study import plan

TOOLS = Path(__file__).resolve().parents[1] / "tools"
qc = runpy.run_path(str(TOOLS / "check-pip-direction.py"))


def test_direction_nominal_removes_the_stiffness_switch_and_reuses_the_first_three_jobs():
    bat = runpy.run_path(str(TOOLS / "prepare-pip-refinement.py"))
    before = bat["union"](bat["WITH_MOUNTS"])
    after = bat["union"](bat["WITH_DIRECTIONS"])
    cases = plan("directions")
    f, r = (cases[f"volar_section4_nominal_{k}"] for k in ("two", "reverse"))
    assert after.keys() - before.keys() == {r.key}
    assert len(cases) == 4 and not f.reverse and r.reverse
    d, e = map(make_pip, (f, r))
    for (key, (p, q)), a, b in zip(d.contacts.items(), d.contact, e.contact, strict=True):
        assert a.findtext("auto_penalty") == b.findtext("auto_penalty") == "0"
        assert a.findtext("penalty") == b.findtext("penalty")
        assert a.findtext("fs_section_order") == b.findtext("fs_section_order") == "4"
        x, y = e.contacts[key] if key == "fds_p2" else e.contacts[key][::-1]
        np.testing.assert_array_equal(p[0], x[0])
        np.testing.assert_array_equal(q[0], y[0])


def test_contact_grouping_conserves_the_sampling_measure_and_changes_the_rank():
    a, f = np.ones(3), np.array([3.0, 0.5, 0.5])
    vals = []
    for ids in ([0, 1, 1], [0, 0, 0]):
        fields = qc["grouped"](2, np.array(ids), a, f)
        np.testing.assert_allclose(np.sum(fields, axis=1), [3, 4])
        vals.append(qc["pressure_interval"](*fields)["p95_MPa"])
    assert vals == pytest.approx([3, 4 / 3])
    with pytest.raises(ValueError):
        qc["grouped"](2, np.array([0, 2, 0]), a, f)


def test_all_six_orders_share_interaction_and_never_substitute_a_missing_pressure():
    # 6abc の作用は各成分に 2、4ac の作用は a, c に 2。
    cube = [a + 3 * b + 4 * c + 4 * a * c + 6 * a * b * c for a, b, c in product([0, 1], repeat=3)]
    assert qc["effects"](cube) == {"motion": 5, "projection": 5, "grouping": 8}
    cube[1] = None
    assert not any(v is not None for v in qc["effects"](cube).values())
    with pytest.raises(ValueError):
        qc["effects"](cube[:-1])


@pytest.mark.parametrize("flip", [True, False])
def test_plane_projection_and_regrouping_are_independent(flip):
    # 下の平面は 1 面、上は傾いた 2 面。全域で貫入。
    x = np.array(
        [
            [0.0, 0.0, 0.0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, -0.01],
            [0.5, 0, -0.02],
            [1, 0, -0.03],
            [0, 1, -0.01],
            [0.5, 1, -0.02],
            [1, 1, -0.03],
        ]
    )
    a = np.array([[0, 1, 2, 3]])
    b = np.array([[4, 7, 8, 5], [5, 8, 9, 6]])
    m = SimpleNamespace(par={"key": (0, a, b, np.array([100.0]), 1.2)})
    primary, partner, error = qc["integrate"](x, m, "key", 4, flip)
    np.testing.assert_allclose(primary, [[1], [2]], atol=1e-12, rtol=0)
    np.testing.assert_allclose(partner, [[0.5, 0.5], [0.75, 1.25]] if flip else primary, atol=1e-12, rtol=0)
    assert error < 1e-12
