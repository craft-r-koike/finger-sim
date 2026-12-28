"""中央索と骨の間で、格子と接触点の番号を保ったまま姿勢を移す。"""

import runpy
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem import worker

path = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-path.py"))


def test_prescribed_change_moves_cut_without_moving_shared_edge_or_bone():
    ids = np.arange(54).reshape(2, 3, 9)
    cut = ids[:, :, 0]
    bottom = np.arange(54, 60)
    columns = np.array([0, 0.25, 1, 2, 2.25, 2.5, 3, 4, 5])
    old = np.arange(180.0).reshape(60, 3)
    new = old + [0.5, -0.25, 1.0]
    seed = path["lift"](old, ids, columns, 3, cut, bottom, new)
    np.testing.assert_array_equal(seed[cut], new[cut])
    np.testing.assert_array_equal(seed[ids[:, :, 3:]], old[ids[:, :, 3:]])
    np.testing.assert_array_equal(seed[bottom], old[bottom])
    np.testing.assert_array_equal(seed[ids[:, :, 2]], old[ids[:, :, 2]] + [0.25, -0.125, 0.5])
    for args in [
        (ids[:, :, :7], columns, 3, cut, bottom),
        (ids, columns, 3, ids[:, :, 1], bottom),
        (ids, columns, 3, cut, ids[:, :, 1]),
    ]:
        with pytest.raises(ValueError):
            path["lift"](old, *args, new)


def test_forward_and_backward_equilibria_must_visit_every_load_step():
    series = path["path_indices"]
    assert series(109, 60, "turn", 63) == [60, 61, 62, 63]
    assert series(109, 60, "turn", 57) == [60, 59, 58, 57]
    assert series(109, 60, "zero", 108) == list(range(109))
    assert series(109, 60, "turn", 60) == [60]
    for begin, end in [("zero", -1), ("zero", 109), ("finish", 0)]:
        with pytest.raises(ValueError):
            series(109, 60, begin, end)


def test_sparse_multipliers_have_no_clipping_and_hash_and_iteration_check(tmp_path):
    q = np.arange(60.0).reshape(-1, 3)
    a = np.zeros(76)
    a[[2, 8, 72]] = [0.05, 1e-17, 2e-9]
    for i in range(2):
        sha = path["save_state"](tmp_path, i, q, i * a, 32)
        f = tmp_path / f"state-00{i}.npz"
        x, b, n = path["saved"](f, sha, q, 76)
        np.testing.assert_array_equal(q, x)
        np.testing.assert_array_equal(a * i, b)
        assert n == 32
        with pytest.raises(ValueError):
            path["saved"](f, "0" * 64, q, 76)
    for ids, force, n in [
        ([3, 3], [1.0, 1.0], 1),
        ([-1], [1.0], 1),
        ([0], [-1.0], 10),
        ([0], [1.0], 33),
        ([0], [1.0], 1.5),
    ]:
        f = tmp_path / "invalid.npz"
        np.savez(f, x=q, active=ids, force=force, steps=n)
        with pytest.raises(ValueError):
            path["saved"](f, worker.digest(f), q, 76)


def test_no_pressure_requires_both_tables_to_be_empty_and_zero():
    verify = path["common"]["bounds"]["verify_pressure"]
    z = dict(p2_p95_MPa=None, p2_load_N=0.0, p2_area_mm2=0.0)
    w = dict(p2_p95_MPa=2.0, p2_load_N=0.02, p2_area_mm2=0.01)
    verify(z, z)
    verify(z | dict(p2_p95_MPa=""), z)
    verify(w, w)
    for r in (dict(p2_load_N=1e-14), dict(p2_area_mm2=1e-14), dict(p2_p95_MPa=0.0)):
        with pytest.raises(ValueError):
            verify(z | r, z)
        with pytest.raises(ValueError):
            verify(z, z | r)
    with pytest.raises(ValueError):
        verify(w | dict(p2_p95_MPa=None), w)


def test_stamp_chain_refuses_mixed_material_and_missing_prior(tmp_path):
    from fingersim.fem import jobs

    cfg = dict(material="both")
    jobs.save(tmp_path / "input.json", cfg)
    check = path["verified_states"]
    with pytest.raises(ValueError):
        check(tmp_path, cfg, [60])
    h = worker.digest(tmp_path / "input.json")
    jobs.save(tmp_path / "step-060.json", dict(step=60, previous=h, sha256="a" * 64))
    assert check(tmp_path, cfg, [60, 61]) == {"60": "a" * 64}
    with pytest.raises(ValueError):
        check(tmp_path, dict(material="plain"), [60])
    jobs.save(tmp_path / "step-061.json", dict(step=61, previous=h, sha256="b" * 64))
    with pytest.raises(ValueError):
        check(tmp_path, cfg, [60, 61])


def test_secant_predictor_projects_increments_and_restores_original_locations():
    q = np.zeros((6, 3))
    x = q.copy()
    x[:5] = [[2, 0, 0], [0, 1, 0], [0, 0, 1], [0, 2, 0], [4, 0, 1]]
    cut = np.arange(2)
    bone = np.array([5])
    t = x.copy()
    t[cut] = [[5, 1, 0], [0, 0, 0]]
    result = path["secant"](q, x, t, cut, bone)
    np.testing.assert_array_equal(result[cut], t[cut])
    np.testing.assert_array_equal(result[2:5], 2 * x[2:5])
    np.testing.assert_array_equal(result[bone], q[bone])
    with pytest.raises(ValueError):
        path["secant"](x, x, t, cut, bone)
    wrong = q.copy()
    wrong[-1] += 1
    with pytest.raises(ValueError):
        path["secant"](wrong, x, t, cut, bone)
    t[0, 0] = np.nan
    with pytest.raises(ValueError):
        path["secant"](q, x, t, cut, bone)


def test_predictor_needs_prior_steps_and_cannot_overwrite_or_skip_steps():
    set_methods = path["strategies"]
    order = [60, 59, 58, 57]
    assert set_methods([("59", "2"), ("58", "secant"), ("57", "8")], order) == {59: "2", 58: "secant", 57: "8"}
    assert set_methods([(59, "energy"), (58, "energy-delayed")], order) == {59: "energy", 58: "energy-delayed"}
    assert set_methods([(58, "secant-switch")], order) == {58: "secant-switch"}
    for bad in [
        [(59, "secant-switch")],
        [(59, "secant")],
        [(60, "2")],
        [(61, "4")],
        [(57, "3")],
        [(58, "2"), (58, "4")],
    ]:
        with pytest.raises(ValueError):
            set_methods(bad, order)


@pytest.mark.parametrize("count,cost,bad", [(2, 16, None), (4, 7, None), (8, 4, None), (4, 9, "budget"), (2, 4, "cut")])
def test_auxiliary_steps_share_iteration_cap_and_end_at_prescribed_face(monkeypatch, count, cost, bad):
    from types import SimpleNamespace

    grid = np.arange(4).reshape(1, 1, 4)
    m = SimpleNamespace(grid=grid, cut=grid[:, :, 0], bottom=np.array([4]), columns=np.arange(4), rim=2)
    old = np.zeros((5, 3))
    target = old.copy()
    target[0] = [0.1, -0.007, 1.0]
    mu = np.array([1.0])
    calls = []

    def solve(active, h, seed, multiplier, verbose, *, budget):
        i = len(calls)
        assert budget == 32 - i * cost
        np.testing.assert_allclose(seed[m.cut], target[m.cut] * ((i + 1) / count))
        np.testing.assert_array_equal(multiplier, mu + i)
        calls.append(seed.copy())
        if bad == "cut":
            seed[0, 1] += 1.0e-15
        return SimpleNamespace(x=seed), multiplier + 1, cost

    fn = path["continued"]
    monkeypatch.setitem(fn.__globals__, "solve", solve)
    args = (None, None, m, old, target, mu)
    with pytest.raises(ValueError):
        fn(*args, 3, False)
    if bad:
        with pytest.raises(ValueError):
            fn(*args, count, False)
    else:
        state, multipliers, used = fn(*args, count, False)
        assert len(calls) == count and used == count * cost
        np.testing.assert_array_equal(multipliers, mu + count)
        np.testing.assert_array_equal(state.x[m.cut], target[m.cut])
        np.testing.assert_array_equal(state.x[m.bottom], old[m.bottom])


def test_extend_earlier_reactions_only_at_the_end_of_each_verified_contact_group():
    from types import SimpleNamespace

    cfg = dict(bonded_columns=2, begin="zero", material="both", ridge_wall=True)
    h = SimpleNamespace(free=SimpleNamespace(ridge_start=7), offset=11, bonded=SimpleNamespace(ridge_start=3))
    before = path["earlier_constraints"]
    base, ids = before(h, cfg, True)
    np.testing.assert_array_equal(ids, [0, 1, 2, 3, 4, 5, 6, 11, 12, 13])
    assert base == dict(bonded_columns=2, begin="zero", material="both")
    assert before(h, cfg, False) == (cfg, None)
    for change in [dict(bonded_columns=0), dict(begin="turn"), dict(ridge_wall=False)]:
        with pytest.raises(ValueError):
            before(h, cfg | change, True)


def test_finite_walls_require_the_full_candidates_and_a_check_of_both_sides():
    opts = path["wall_options"]
    assert opts(True, False, True, 2) == dict(
        ridge_wall=True, finite_ridges=True, transverse_support=True, bonded_fan=True
    )
    assert opts(True, True, False, 2) == dict(ridge_wall=True, tangent_screen=True)
    assert opts(False, False, False, 0) == {}
    for q in [(True, False, True, 0), (False, False, True, 2), (True, True, True, 2), (True, False, 1, 2)]:
        with pytest.raises(ValueError):
            opts(*q)


def test_earlier_outer_edge_conditions_cannot_change_the_load_or_material(monkeypatch):
    from types import SimpleNamespace

    f = path["previous_wall"]
    m = SimpleNamespace(X=None, grid=None, mount=None)
    before = dict(
        begin="zero",
        material="both",
        bonded_columns=2,
        tangent_screen=True,
        configuration=dict(parameters=dict(columns=8, audit=4)),
    )
    config = dict(before, outer_edges=True, ridge_wall=True, finite_wall=True)
    del config["tangent_screen"]
    monkeypatch.setattr(path["fold"], "wall_contacts", lambda *a, **kw: kw)
    monkeypatch.setattr(path["fold"], "wall_indices", lambda a, h: h)
    old, h = f(m, 10, config, before)
    assert h == 10
    assert old == dict(columns=8, bonded_columns=2, tangent_screen=True)
    for change in (dict(material="matrix"), dict(configuration={}), dict(bonded_columns=1), dict(outer_edges=True)):
        with pytest.raises(ValueError):
            f(m, 10, config, before | change)
    with pytest.raises(ValueError):
        f(m, 10, dict(config, begin="turn"), before)


def test_extended_wall_reuses_only_verified_forces_and_counts_original_iterations(monkeypatch):
    from types import SimpleNamespace

    f = path["extend_contacts"]
    module = path["fold"]
    prev = SimpleNamespace(finite_ridges=False)
    z = SimpleNamespace(x=np.zeros((1, 3)))
    end = SimpleNamespace(x=np.array([[0, 1e-7, 0]]))
    gap = np.array([0.0, 2.0e-6, -1.5e-8])
    h = SimpleNamespace(
        free=SimpleNamespace(vertex_start=2),
        offset=3,
        eligible=lambda x: np.ones(3, bool),
        gaps=lambda x: gap,
        locked=lambda x, v: False,
        coords=np.zeros((3, 5)),
        ids=np.zeros((3, 8), int),
    )
    calls = []

    def check(wall, state, mu):
        calls.append((wall is h, mu.tolist()))
        return {"force_N": 1e-11}

    def solve(active, hinge, x, loads, verbose, *, budget):
        assert budget in (2, 3)
        return end, np.r_[0.2, 0.0, 0.1], 3

    monkeypatch.setattr(module, "check_prediction", check)
    monkeypatch.setattr(module, "errors", lambda *args: (1e-11, abs(gap.min())))
    monkeypatch.setitem(f.__globals__, "solve", solve)
    args = None, h, prev, z, np.r_[0.2, 0.0, 0.0], np.array([0.2])
    state, loads, steps, info = f(*args, 29, False)
    assert state is end and steps == 32 and info["after"]["steps"] == 3
    assert calls == [(False, [0.2]), (True, [0.2, 0.0, 0.1])]
    assert info["contacts"][0]["index"] == 2 and info["contacts"][0]["load_N"] == loads[2]
    assert info["shift_mm"] == 1e-7
    for original in (30, 32):
        with pytest.raises(ValueError, match="反復"):
            f(*args, original, False)
    gap[1] = -1e-6
    with pytest.raises(ValueError, match="追加"):
        f(*args, 1, False)
    gap[1:] = 0
    state, loads, steps, info = f(*args, 32, False)
    assert state is z and steps == 32 and info is None
    monkeypatch.setattr(module, "errors", lambda *args: (1e-6, 0.0))
    with pytest.raises(ValueError, match="節点力"):
        f(*args, 2, False)
