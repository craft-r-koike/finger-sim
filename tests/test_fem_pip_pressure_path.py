"""係数を少しずつ変えて同じ直前姿勢から解く対照。"""

from __future__ import annotations

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from fingersim.fem import worker
from fingersim.fem.pip import pressure_path as path


def fields(a, p):
    a = np.asarray(a, dtype=float)
    return np.stack([a, a * p], axis=-1)


def test_area_boundary_can_shift_a_discontinuous_percentile_at_fixed_face_pressures():
    a = fields([96, 4], [1, 3])
    b = fields([94, 6], [1, 3])
    edge = path.bracket(a, b)
    assert (edge["first_face"], edge["second_face"], edge["kind"]) == (1, 2, "area")
    assert edge["selection_MPa"] == edge["change_MPa"] == 2
    assert edge["fixed_MPa"] == 0
    rev = path.bracket(b, a)
    assert rev["selection_MPa"] == -2
    assert rev["kind"] == "area"


def test_pressure_order_crossing_is_separate_from_an_area_boundary():
    a = fields([1, 1], [1, 3])
    b = fields([1, 1], [4, 2])
    edge = path.bracket(a, b)
    assert edge["kind"] == "order"
    assert edge["selection_MPa"] == 0 and edge["fixed_MPa"] == 1
    rows = path.summarize([edge, path.bracket(b, b)])
    assert rows["order_events"] == rows["switches"] == 1
    assert rows["intervals"] == 2


def test_disappearing_or_unloaded_face_is_not_measured_as_zero_pressure():
    a = fields([1, 0], [2, 3])
    b = fields([0, 1], [1, 5])
    zero = np.zeros_like(a)
    edge = path.bracket(a, b)
    assert edge["change_MPa"] == 3 and edge["kind"] == "missing" and edge["selection_MPa"] is None
    assert path.summarize([edge])["fixed_MPa"] is None
    assert path.bracket(zero, a)["kind"] == "onset"
    assert path.bracket(b, zero)["kind"] == "loss"
    assert path.bracket(zero, zero)["kind"] == "unloaded"
    with pytest.raises(ValueError, match="失い"):
        path.difference(a, b, 0.1, 1)


def test_only_brackets_with_a_switch_are_subdivided_and_initial_guesses_are_available():
    history = set()

    def sample(j, prior):
        assert prior in history if j else prior is None
        assert j not in history
        history.add(j)
        return fields([96 - j / 16, 4 + j / 16], [2 + j / 64, 4 + j / 64])

    for level, indices in enumerate(path.steps(4, 4, sample)):
        assert indices == sorted(history)
        assert len(indices) == 5 + level and (indices[0], indices[-1]) == (0, 64)
        assert 16 in indices and indices[indices.index(16) + 1] == 16 + 2 ** (4 - level)
    with pytest.raises(ValueError):
        list(path.steps(3, 1, sample))


def test_slope_tracks_both_faces_when_pressure_ranking_swaps():
    a = fields([96, 4], [1, 3])
    b = fields([94, 6], [1.01, 3])
    r = path.difference(a, b, 0.05, 1)
    assert not r["same"]
    assert r["fixed_MPa"] == pytest.approx(0.1) and r["selected_MPa"] == 20.0
    assert r["face_load_N"] == pytest.approx(-10.6) and r["area_mm2"] == 0


@pytest.fixture(scope="module")
def tool():
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/check-pip-pressure-path.py"))


def test_load_derivative_preserves_driven_components_and_uses_general_tangent(tool):
    k = np.diag(np.arange(1.0, 7.0))
    k[0, 3] = 3.0
    z = SimpleNamespace(loaded=np.array([2]), ordering="NATURAL")
    s = SimpleNamespace(
        ties=None,
        pull=np.array([1.0]),
        x=np.zeros((3, 3)),
        free=np.array([1, 2]),
        contact=np.array([[5.0, 0.0, 0.0], [1.0, 0.0, 2.0], [3.0, 2.0, 4.0]]),
        tangent=csc_matrix(k),
        increment=lambda x: x.reshape(-1, 3),
    )
    rhs, linear = tool["law_direction"](z, s, 2.0)
    dx = linear(-rhs)
    np.testing.assert_allclose(rhs, [0.5, 0.0, 1.0, 1.5, 0.0, 0.0])
    np.testing.assert_allclose(dx[0], 0)
    np.testing.assert_allclose(dx[-1, 1:], 0)
    np.testing.assert_allclose(k @ dx[s.free].ravel(), -rhs)
    s.ties = True
    with pytest.raises(ValueError):
        tool["law_direction"](z, s, 1.0)


def test_saved_positions_cannot_change_prescribed_surface_or_load_constraints(tmp_path, tool):
    z = SimpleNamespace(movable=np.array([1, 2]), loaded=np.array([2]), evaluate=lambda x, k: x * k)
    read = tool["load_solution"]
    seed = np.zeros((3, 3))
    x = seed.copy()
    x[1, 2] = 0.01
    name = "node-001.npy"
    np.save(tmp_path / name, x)
    files = {name: worker.digest(tmp_path / name)}
    np.testing.assert_array_equal(read(files, "node-001", tmp_path, z, 2.0, seed), 2 * x)
    x[2, 1] = 1.0
    np.save(tmp_path / name, x)
    with pytest.raises(ValueError, match="署名"):
        read(files, "node-001", tmp_path, z, 2.0, seed)
    files[name] = worker.digest(tmp_path / name)
    with pytest.raises(ValueError, match="規定"):
        read(files, "node-001", tmp_path, z, 2.0, seed)


def test_crossing_with_identical_pressure_and_changed_active_faces():
    a = fields([96.0, 3.5, 0.5, 0], [1.0, 4.0, 5.0, 0.0])
    b = fields([94.0, 5.0, 0.0, 1.0], [1.0, 4.0, 0.0, 3.0])
    r = path.crossing(a, b)
    assert r["crossing_faces"] == 0 and r["lost_faces"] == r["new_faces"] == 1
    assert r["right_mm2"] < 0 < r["left_mm2"]
    assert r["lost_mm2"] == pytest.approx(0.475)
    assert r["new_mm2"] == pytest.approx(-0.95)
    assert abs(r["closure_mm2"]) < 1e-13
    with pytest.raises(ValueError):
        path.crossing(a, a)


def test_crossing_of_threshold_by_pressures_is_not_charged_to_area():
    a = fields([60.0, 40.0], [2.0, 1.0])
    b = fields([60.0, 40.0], [1.0, 3.0])
    q = path.crossing(a, b)
    assert q["threshold_MPa"] == 2.5 and q["crossing_faces"] == 1
    assert q["crossing_mm2"] == -40.0 and q["persistent_area_mm2"] == 0
    assert path.crossing(b, a)["crossing_mm2"] == 40.0
