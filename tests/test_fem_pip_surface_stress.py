"""表面での応力跡を、均一変形、非一様な厚さ変形と両側の接触で検証する。"""

import runpy
import shutil
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip import surface_stress as ss
from fingersim.fem.pip.constitutive import CORNERS

tool = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-surface-stress.py"))
X = (1 + CORNERS) / 2.0
cells = np.arange(8)[None]
top = np.array([[4, 5, 6, 7]])
bottom = np.array([[3, 2, 1, 0]])
axis = np.array([[0.0, 0.0, 1.0]])
params = (6.0, 0.3, 2.0)


def uniaxial(z):
    mu = 6.0 / 2.6
    lam = mu * 1.5
    q = np.maximum(0, z * z - 1)
    fiber = -4 * q**2 * np.exp(q**3) * z
    return -(mu * (z * z - 1) + lam * np.log(z)) / z + fiber, fiber


@pytest.mark.parametrize("z", [0.94, 1.0, 1.08])
@pytest.mark.parametrize("sign", [1, -1])
def test_surface_sign_and_energy_conjugate_after_rigid_motion(z, sign):
    f = top if sign == 1 else bottom
    c, s = np.cos(0.48), np.sin(0.48)
    rotation = np.array([[c, 0, -s], [0, 1.0, 0], [s, 0, c]])
    x = (X * [1.0, 1.0, z]) @ rotation.T + [1.0, 9.0, -3.0]
    for j in range(4):
        t = ss.Trace(X, np.roll(f, j, axis=1), cells, axis, params)
        g = t.at(x, np.zeros(3, int), np.array([[0.0, 0.25], [0.34, 0.25], [0.91, 1.0]]))
        p, fiber = uniaxial(z)
        np.testing.assert_allclose(g.ratio, z, atol=1e-13)
        np.testing.assert_allclose(g.normal, np.tile(rotation[:, 2] * sign, (3, 1)), atol=1e-13)
        np.testing.assert_allclose(g.compression, p, atol=1e-13)
        np.testing.assert_allclose(g.fiber, fiber, atol=1e-13)
        assert t.whole(x, 0, 4)["full_trace_N"] == pytest.approx(p, abs=1e-12)


def test_surface_stress_is_not_a_volume_average():
    # 上面の高さは z=0.8+0.3x。下面 z=0 ではせん断成分がなく、位置で圧縮が異なる。
    t = ss.Trace(X, bottom, cells, axis, params)
    x = X.copy()
    x[4:, 2] = 0.8 + 0.3 * x[4:, 0]
    uv = np.array([[0.0, 0.1], [0.3, 0.3], [1.0, 0.5]])
    f = t.at(x, np.zeros(3, int), uv)
    np.testing.assert_allclose(f.compression, uniaxial(0.8 + 0.3 * uv[:, 0])[0], atol=1e-12)
    assert f.compression[0] > 0 > f.compression[-1]


def test_orientation_duplicates_and_inverted_elements_rejected():
    for faces in (top[:, ::-1], np.array([[2, 5, 7, 6]]), np.vstack((top, top))):
        with pytest.raises(ValueError):
            ss.Trace(X, faces, cells, axis, params)
    with pytest.raises(ValueError):
        ss.Trace(X, top, np.tile(cells, (2, 1)), np.tile(axis, (2, 1)), params)
    t = ss.Trace(X, top, cells, axis, params)
    with pytest.raises(ValueError):
        t.whole(X * [1.0, 1.0, -1.0], 0, 4)
    with pytest.raises(ValueError):
        t.at(X, np.array([0]), np.array([[0.2, 1.1]]))
    with pytest.raises(ValueError):
        ss.Trace(X, top, cells, 2 * axis, params)


@pytest.mark.skipif(not shutil.which("c++"), reason="区間積分のコンパイラが必要です")
def test_pressure_is_not_identified_with_stress_of_either_surface():
    ref = np.vstack([X, X + [0.0, 0.0, 1.0]])
    x = np.vstack([X * [1.0, 1.0, 0.95], X * [1.0, 1.0, 0.92] + [0.0, 0.0, 0.93]])
    maps = (ss.Trace(ref, top, cells, axis, params), ss.Trace(ref, bottom + 8, cells + 8, axis, params))
    pair = (top, bottom + 8, 0.5, np.array([20.0]))
    sample = tool["sample"]
    for mode in ("coupled", "febio"):
        rows = list(sample(x, pair, maps, 4, np.array([[1.0, 0.4]]), mode, all_faces=True))
        assert [r["zone"] for r in rows] == ["rank", "all", "outgoing", "incoming"]
        for z in rows:
            assert z["pressure_MPa"] == pytest.approx(0.4)
            assert z["primary_MPa"] == pytest.approx(uniaxial(0.95)[0])
            assert z["secondary_MPa"] == pytest.approx(uniaxial(0.92)[0])
            assert z["jump_MPa"] == pytest.approx(uniaxial(0.92)[0] - uniaxial(0.95)[0])
            assert z["normal_opposition"] == pytest.approx(1.0)
            assert z["active_area_mm2"] == pytest.approx(1.0 if z["zone"] in ("all", "rank") else 0.5)
        assert rows[0]["full_trace_N"] == pytest.approx(uniaxial(0.95)[0])
        motion = tool["surface_transfer"].Motion(x - ref, 0.2, 0.02)
        corrected = list(sample(x, pair, maps, 4, np.array([[1.0, 0.4]]), mode, all_faces=True, motion=motion))
        for known, test in zip(rows, corrected, strict=True):
            assert {k: test[k] for k in known} == known
            for side in ("primary", "secondary"):
                assert test["mapped_" + side + "_area_mm2"] == pytest.approx(test["active_area_mm2"])
                assert test["mapped_" + side + "_change_L1_N"] == pytest.approx(0.0, abs=1e-14)
                assert test["mapped_" + side + "_load_N"] == pytest.approx(test["normal_N"])
        with pytest.raises(ValueError):
            list(sample(x, pair, maps, 4, np.array([[1.0, 0.6]]), mode))


def test_fixed_surface_requires_same_reference_and_order():
    for ids in ([0], [1, 1], [-1]):
        with pytest.raises(ValueError):
            tool["FixedFaces"](ids)
    fixed = tool["FixedFaces"]([1])
    np.testing.assert_array_equal(fixed.checked(X, top), [0])
    with pytest.raises(ValueError):
        fixed.checked(X, np.roll(top, 1, axis=1))
    with pytest.raises(ValueError):
        fixed.checked(X + 1e-6, top)
    with pytest.raises(ValueError):
        tool["FixedFaces"]([2]).checked(X, top)


def test_fixed_surface_keeps_empty_contact_separate(monkeypatch):
    ref = np.vstack((X, X + [2, 0, 0]))
    two = np.vstack((top, top + 8))
    t = ss.Trace(ref, two, np.vstack((cells, cells + 8)), np.vstack((axis, axis)), params)
    item = (np.array([0]), np.array([[0.5, 0.5]]))
    rows = [(0, item, item, np.array([0.5]), np.array([0.2]), 0.0)]
    monkeypatch.setitem(tool["sample"].__globals__, "sections", lambda *args: rows)
    pair = two, bottom[:, :3], 1.0, np.ones(2)
    records = list(tool["sample"](ref, pair, (t, None), 4, np.array([[0.5, 0.2], [0, 0]]), "coupled", fixed=[0, 1]))
    loaded, empty = records[-2:]
    assert loaded["face"] == 1 and empty["face"] == 2
    assert loaded["zone"] == empty["zone"] == "fixed"
    assert loaded["pressure_MPa"] == pytest.approx(0.4)
    assert loaded["secondary_MPa"] is None
    assert empty["active_area_mm2"] == empty["normal_N"] == 0
    assert empty["pressure_MPa"] is None and empty["primary_MPa"] is None
    assert empty["full_area_mm2"] == pytest.approx(1.0)
    assert empty["solver_face"] == 1 and empty["solver_p95_MPa"] == pytest.approx(0.4)


def test_single_increment_rechecks_input_before_reporting(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    source = tool["increment_rows"]
    api = source.__globals__
    h = dict(order=4, anchor="all", cycle=False, steps=[12], scale=1.0)
    target = tmp_path / "input.json"
    target.write_text(json.dumps(h))
    d = SimpleNamespace(
        case=SimpleNamespace(key="example", position_correction=True, paired_contact=True), base_indices=[12]
    )
    parent = (SimpleNamespace(deck=d),)
    model = SimpleNamespace(X=X, surfaces={"fdp_a3": (top, bottom, 0.5, np.ones(1))}, grid={"a3": np.zeros((3, 1))})
    state = SimpleNamespace(x=X, pressure={"fdp_a3": np.zeros((1, 7))})
    monkeypatch.setitem(api["base"]["api"]["strip"], "locate", lambda c, z: [0])
    monkeypatch.setitem(api, "surfaces", lambda *a: None)
    monkeypatch.setitem(api, "sample", lambda x, p, m, k, *a, **w: [dict(order=k, zone="rank")])
    monkeypatch.setitem(api["offset"]["audit"], "parameters", lambda h: dict(scale=h["scale"], order=h["order"]))
    result = SimpleNamespace(info=h, trial={"source": "digest", "accepted": True})

    def inspect(q, src, observer):
        observer(model, parent[0], 12, state, {}, [])
        return result

    monkeypatch.setitem(api["offset"]["audit"], "inspect", inspect)
    args = (tmp_path, parent, [("fdp_a3", "e73")], False, tool["FixedFaces"]([]))
    rows, _ = source(*args)
    assert [(t["solver_order"], t["order"], t["source"]) for t in rows] == [(4, 4, "increment"), (4, 8, "increment")]
    result.trial["accepted"] = False
    with pytest.raises(ValueError, match="再検査"):
        source(*args)
    target.write_text(json.dumps(h | dict(cycle=True)))
    with pytest.raises(ValueError, match="単独増分"):
        source(*args)
    target.write_text(json.dumps(h | dict(steps=[15])))
    with pytest.raises(ValueError, match="指定姿勢"):
        source(*args)
