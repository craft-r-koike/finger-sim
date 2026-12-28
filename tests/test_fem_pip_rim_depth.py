"""支持層だけを細分したときの積分点と変形勾配の一致。"""

from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip import junction, rim_depth, rim_subcells
from fingersim.fem.pip.constitutive import CORNERS


def mesh(depths):
    shape = (len(depths), 3, 4)
    nodes = np.arange(np.prod(shape)).reshape(shape)
    z, y, x = np.meshgrid(depths, np.linspace(0, 1, 3), np.linspace(0, 1, 4), indexing="ij")
    X = np.column_stack([a.ravel() for a in (x + 0.2 * y * z, y, z * (1 + 0.2 * x + 0.3 * y))])
    keys = np.indices(tuple(np.subtract(shape, 1))).reshape(3, -1).T
    ids = keys[:, None, :] + (1 + CORNERS[:, ::-1].astype(int)) // 2
    cells = np.ravel_multi_index(ids.transpose(2, 0, 1), shape)
    g = junction.Geometry(X, cells, nodes, rule="gauss4")
    g.grade_depth(depths)
    g.axis[:] = [1.0, 0.0, 0.0]
    return SimpleNamespace(
        z_mount=depths,
        z_tendon=np.array([1.0]),
        grid=nodes[-1:],
        mount=nodes,
        X=X,
        columns=np.arange(4),
        row_coordinates=np.linspace(0.0, 1.0, 3),
        profile="uniform",
        laws=[None, (6.0, 0.3, 0.0)],
        blocks=[None, g],
    )


@pytest.mark.parametrize("level", [1, 2, 4, 8])
def test_nested_quadrature_preserves_locations_and_full_kinematics(level):
    m = mesh(np.array([0.0, 0.7, 0.75, 1.0]))
    h = mesh(rim_depth.split(m.z_mount, 2, level))
    y = m.X.copy()
    y[m.mount[-1], 2] *= 0.88
    y[m.mount[-2], 0] += 0.018
    seed = rim_depth.prolong(m, h, y)
    np.testing.assert_allclose(rim_depth.prolong(m, h, m.X), h.X, rtol=2e-15)
    fine = rim_subcells.partition(h.blocks[1], seed, 0.72)
    before, order = rim_depth.coarsen(m, h, fine)
    err = rim_depth.audit(m, h, before, fine, order, y, seed)
    assert max(err.values()) < 1.0e-11
    assert np.array_equal(m.X[m.mount[0]], seed[h.mount[0]])
    seed[h.mount[1, 1, 1], 2] += 0.001
    with pytest.raises(ValueError):
        rim_depth.audit(m, h, before, fine, order, y, seed)


def test_only_two_adjacent_layers_are_refined():
    z = np.array([0.0, 0.25, 0.375, 0.5, 1.0])
    np.testing.assert_array_equal(rim_depth.split(z, 2, 2), [0.0, 0.25, 0.3125, 0.375, 0.4375, 0.5, 1.0])
    for k, n in [(0, 2), (4, 2), (-1, 2), (2, 3), (True, 1), (2, True)]:
        with pytest.raises(ValueError):
            rim_depth.split(z, k, n)
    for bad in [z[::-1], z[[0, 1, 3, 4]], np.r_[0, z], np.r_[z, 1.01]]:
        with pytest.raises(ValueError):
            rim_depth.intervals(z, bad)


def test_decompose_separates_extra_motion_shared_nodes_and_one_sided_measurement():
    m = mesh(np.array([0.0, 0.5, 0.75, 1.0]))
    h = mesh(rim_depth.split(m.z_mount, 2, 4))
    x = m.X.copy()
    x[m.mount[2], 0] += 0.017
    z = x.copy()
    z[m.mount[2], 0] += 0.008
    y = rim_depth.prolong(m, h, z)
    y[h.mount[6], 0] += 0.013
    combos = rim_depth.decompose(m, h, x, y)
    np.testing.assert_allclose(combos[1][0], rim_depth.prolong(m, h, z))
    np.testing.assert_allclose(combos[0][1] - combos[0][0], y - combos[1][0], atol=1e-15)
    assert np.array_equal(combos[1][1], y)
    with pytest.raises(ValueError):
        rim_depth.decompose(m, h, x, y[:-1])
    q = np.array([1 / 3, 0.5, 0.75])
    a = rim_depth.field(m, x, q, [False, True, True])
    b = rim_depth.field(h, y, q, [True, False, False])
    for k in (a, b):
        k["element"] = int(k["element"])
    sites, _, cross, terms = rim_depth.decompose_peaks(m, h, x, y, a, b)
    np.testing.assert_array_equal(sites[0][0], sites[1][0])
    np.testing.assert_array_equal(sites[0][1], [False, True, True])
    np.testing.assert_array_equal(sites[1][1], [True, False, False])
    assert cross[0, 0, 1]["element"] == b["element"]
    assert cross[1, 1, 0]["shear_MPa"] != pytest.approx(cross[1, 1, 1]["shear_MPa"])
    assert terms["available"] == 6
    total = sum(terms["all_terms"][k + "_MPa"] for k in ["shared", "added", "position"])
    assert total == pytest.approx(b["shear_MPa"] - a["shear_MPa"])
    with pytest.raises(ValueError):
        rim_depth.decompose_peaks(m, h, x, y, a, dict(b, J=0.01))
    bad = y.copy()
    bad[:, 2] = -bad[:, 2]
    result = rim_depth.field(h, bad, q, [True, False, False])
    assert result["J"] < 0 and "shear_MPa" not in result


@pytest.mark.parametrize("factor", [4, 8])
def test_only_matching_depth_refinement_can_warm_start(factor):
    shared = dict(
        source="history", configuration={"a": 1}, step=57, origin={"t": 3.2}, boundary=14, ratio=0.4, coarse_layers=26
    )
    a = dict(shared, factor=factor // 2, fine_layers=24 + factor)
    b = dict(shared, factor=factor, fine_layers=24 + 2 * factor)
    rim_depth.check_seed(a, b)
    for key in a:
        with pytest.raises(ValueError, match="初期値"):
            rim_depth.check_seed(a | {key: None}, b)
        with pytest.raises(ValueError, match="初期値"):
            rim_depth.check_seed(a, b | {key: None})
    with pytest.raises(ValueError, match="初期値"):
        rim_depth.check_seed(a, a)


@pytest.mark.parametrize("factor", [2, 4, 8])
@pytest.mark.parametrize("side", ["bone", "tendon", "baseline"])
def test_single_side_partial_mesh_retains_all_quadrature_of_two_sides(factor, side):
    # 二等分が厳密な間隔を使い、全点で分割順序だけが変わることも確かめる。
    z = np.array([0.0, 0.25, 0.375, 0.5, 1.0])
    base = mesh(z)
    full = mesh(rim_depth.split(z, 2, factor))
    if side == "baseline" and factor == 2:
        with pytest.raises(ValueError):
            rim_depth.split(z, 2, factor, side)
        return
    part = mesh(rim_depth.split(z, 2, factor, side))
    a, b = rim_depth.divisions(factor, side)
    assert a + b == (factor if side == "baseline" else factor + factor // 2)
    np.testing.assert_array_equal(part.z_mount[[0, 1, 1 + a, 1 + a + b, -1]], z)
    x = base.X.copy()
    x[base.mount[2], 2] *= 0.95
    y = rim_depth.prolong(base, part, x)
    grid, record = rim_depth.common_plan(base, part, full, x, y, 0.72)
    ref = rim_depth.prolong(base, full, x)
    direct = rim_subcells.partition(full.blocks[1], ref, 0.72)
    assert max(record["agreement"].values()) < 1e-11
    assert record["plan"] == direct.signature()
    q, order = rim_depth.coarsen(base, part, grid)
    assert max(rim_depth.audit(base, part, q, grid, order, x, y).values()) < 1e-11
    top, ix = rim_depth.coarsen(base, full, direct)
    for k in ["element", "center", "radius"]:
        np.testing.assert_array_equal(getattr(q, k), getattr(top, k))
    assert len(ix) == len(order)
    y[part.mount[2, 1, 1], 0] += 0.001
    with pytest.raises(ValueError):
        rim_depth.common_plan(base, part, full, x, y, 0.72)


def test_side_seeds_must_be_nested_exactly_one_level_and_match_dimensions():
    a = dict(
        source="trial",
        configuration={},
        step=57,
        origin={},
        boundary=5,
        ratio=0.4,
        coarse_layers=24,
        factor=2,
        fine_layers=26,
    )
    b = dict(a, factor=4, split_side="bone", fine_layers=28)
    c = dict(b, split_side="tendon")
    d = dict(a, factor=4, fine_layers=30)
    for v in (b, c):
        rim_depth.check_seed(a, v)
        rim_depth.check_seed(v, d)
        with pytest.raises(ValueError):
            rim_depth.check_seed(v, dict(d, fine_layers=28))
    for left, right in (
        (b, c),
        (b, a),
        (b, dict(b, factor=8, fine_layers=34)),
        (d, c),
        (a, dict(c, split_side="invalid")),
    ):
        with pytest.raises(ValueError):
            rim_depth.check_seed(left, right)
    with pytest.raises(ValueError):
        rim_depth.split(np.arange(4), 1, 1, "tendon")


@pytest.mark.parametrize("phase", ["iteration", "original", "ok"])
def test_separation_prediction_keeps_diagnostics_outside_results(tmp_path, monkeypatch, phase):
    import json
    import runpy
    from pathlib import Path

    from fingersim.fem import worker
    from fingersim.fem.pip import fold

    attempt = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-depth.py"))["attempt"]
    src = tmp_path / "input.json"
    src.write_text("{}")
    dest = tmp_path / "fine"
    fail = tmp_path / "fine-rejected.json"
    orig = object()
    pred = SimpleNamespace(screen_log=dict(evaluations=0, max_count=0, worst=None))

    def solve(m, h, x, mu, limit, *args, history, **kwargs):
        assert limit == 32 and h is pred
        history.append(dict(iteration=0))
        if phase == "iteration":
            raise FloatingPointError("volume")
        return x, mu, []

    def verify(h, x, mu):
        assert h is orig
        if phase == "original":
            raise RuntimeError("gap")
        return {"candidates": len(mu)}

    monkeypatch.setattr(fold, "_stage", solve)
    monkeypatch.setattr(fold, "check_prediction", verify)
    args = (None, pred, orig, np.zeros((4, 3)), np.zeros(5), dest, False)
    if phase == "ok":
        _, _, count, final, history = attempt(*args)
        assert (count, final, history) == (0, {"candidates": 5}, [{"iteration": 0}])
        assert not fail.exists()
    else:
        with pytest.raises(FloatingPointError if phase == "iteration" else RuntimeError):
            attempt(*args)
        record = json.loads(fail.read_text())
        assert record["phase"] == phase and record["status"] == "rejected"
        assert record["input_sha"] == worker.digest(src) and record["history"] == [{"iteration": 0}]
        assert record["separation"] == pred.screen_log
    assert not dest.exists()


def test_effects_keep_both_orders_and_propagate_peak_intervals():
    from itertools import product

    x = np.array([10.0, 16.0, 9.0, 19.0])
    y = x + np.array([1.0e-5, 8.0e-5, 1.0e-4, 4.0e-5])
    f = rim_depth.side_effects(x, y)
    assert f["bone_first"] == 6 and f["bone_last"] == 10
    assert f["tendon_first"] == -1 and f["tendon_last"] == 3
    assert f["bone_effect"] == 8 and f["tendon_effect"] == 1
    assert f["interaction"] == 4 and f["change"] == 9
    for sel in product((False, True), repeat=4):
        t = rim_depth.side_effects(np.where(sel, x, y))
        for k in ("bone_effect", "tendon_effect", "interaction", "change"):
            assert f[k + "_lower"] <= t[k] <= f[k + "_upper"]
    for a, b in [(x[:3], y[:3]), (y, x), (x, np.full(4, np.nan))]:
        with pytest.raises(ValueError):
            rim_depth.side_effects(a, b)


def test_side_cases_require_common_grid_and_unchanged_material():
    base = dict(
        source="abc",
        configuration={"material": "both"},
        step=58,
        origin={},
        factor=4,
        coarse_layers=24,
        ratio=0.4,
        boundary=16,
    )
    group = [(base | dict(split_side=side), {"sha256": "a"}) for side in rim_depth.SIDE_ORDER]
    assert rim_depth.side_cases(group[::-1]) == group
    for obj in (group[1:], group[1:] + [group[1]], [(group[0][0], {})] + group[1:]):
        with pytest.raises(ValueError):
            rim_depth.side_cases(obj)
    for update in (dict(factor=8), dict(step=57), dict(boundary=15), dict(configuration={"material": "plain"})):
        with pytest.raises(ValueError):
            rim_depth.side_cases(group[:3] + [(base | update, group[0][1])])


def test_traction_balance_includes_distortion_and_transition_fiber():
    from fingersim.fem.pip.transition import Transition

    m = mesh(np.array([0.0, 0.5, 0.75, 1.0]))
    g = m.blocks[1]
    g.distortion = 0.15
    v = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    g.transition = Transition(g, m.profile, np.tile(v, (6, 1)), 0.5, 0.5)
    q = np.array([0.36, 0.27, 0.9])
    x = m.X @ np.array([[1.12, 0.23, 0.0], [0.03, 1.02, 0.04], [0.0, 0.0, 0.88]]).T
    d = rim_depth.field(m, x, q, [False] * 3, tensor=True)
    c = rim_depth.shear_parts(m, q, d)
    assert c["component_error_MPa"] < 1.0e-12
    assert all(c[k + "_norm_MPa"] > 0 for k in ("matrix", "distortion", "fiber"))
    assert sum(c[k + "_signed_MPa"] for k in ("matrix", "distortion", "fiber")) == pytest.approx(d["shear_MPa"])
    d["stress_MPa"][1, 0] += 1.0e-4
    with pytest.raises(ValueError, match="成分和"):
        rim_depth.shear_parts(m, q, d)


def test_series_resamples_same_material_point_and_rejects_wrong_pose_or_limit():
    cases = []
    for n in (2, 4, 8):
        m = mesh(rim_depth.split(np.array([0.0, 0.5, 0.75, 1.0]), 2, n))
        x = m.X.copy()
        x[:, 0] += 0.01 * n * x[:, 2]
        peak = rim_depth.field(m, x, np.array([0.21, 0.5, 0.75]), np.array([False, True, True]))
        head = dict(
            step=5,
            configuration={},
            source="history",
            boundary=2,
            origin={"angle": 85},
            ratio=0.4,
            coarse_layers=3,
            fine_layers=len(m.z_mount) - 1,
            factor=n,
        )
        cases.append(
            (
                head,
                dict(coarse_sha=str(n)),
                m,
                x,
                peak,
                dict(peak_MPa=peak["shear_MPa"], upper_MPa=peak["shear_MPa"] + 1.0e-6),
            )
        )
    rows = rim_depth.track_maxima(cases[::-1])
    assert len(rows) == 9
    for i, d in enumerate(rows):
        assert d["limits"] == "+--"
        assert d["shear_MPa"] == pytest.approx(cases[i % 3][4]["shear_MPa"])
        assert d["fiber_norm_MPa"] == 0
    with pytest.raises(ValueError):
        rim_depth.track_maxima(cases[::2])
    cases[-1][0]["step"] += 1
    with pytest.raises(ValueError):
        rim_depth.track_maxima(cases)
    cases[-1][0]["step"] -= 1
    cases[-1][5]["upper_MPa"] = 0.0
    with pytest.raises(ValueError, match="上界"):
        rim_depth.track_maxima(cases)


def test_material_controls_require_exactly_one_change_and_fix_reference_geometry():
    import runpy
    from pathlib import Path

    law = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-law.py"))
    settings = dict(distortion=0.25, compression=2.0, matrix_depth=0.25, fiber_depth=0.25)
    for k, v in (("fiber_depth", 0.0), ("matrix_depth", 0.0), ("compression", 4), ("distortion", 0.0625)):
        other = law["change"](settings, k, v)
        assert {a for a in settings if settings[a] != other[a]} == {k}
        assert other[k] == v
    for k, v in (("distortion", 0.25), ("compression", -1.0), ("fiber_depth", 0.8), ("tip", 0.25)):
        with pytest.raises(ValueError):
            law["change"](settings, k, v)
    m = mesh(np.array([0.0, 0.5, 0.75, 1.0]))
    n = mesh(m.z_mount)
    for model in (m, n):
        model.movable = model.cut = model.bottom = np.zeros(2, int)
        model.blocks[0] = SimpleNamespace(
            compression=0,
            distortion=0,
            rule="gauss4",
            grade=None,
            volume=model.blocks[1].volume,
            axis=model.blocks[1].axis,
            cells=model.blocks[1].cells,
            transition=None,
        )
    a, b = m.blocks[1], n.blocks[1]
    a.compression = b.compression = 2.0
    a.distortion = 0.25
    b.distortion = 0.0625
    old = dict(settings, matrix_depth=0, fiber_depth=0)
    new = law["change"](old, "distortion", 0.0625)
    law["check_pair"](m, n, old, new)
    x = m.X.copy()
    x[:, 0] += 0.05 * x[:, 2]
    y = x.copy()
    y[:, 1] += 0.07 * y[:, 0]
    q = np.array([0.25, 0.5, 0.875])
    sites = [rim_depth.field(z, u, q, [False] * 3) for z, u in ((m, x), (n, y))]
    rows, summary = law["compare_fields"]((m, n), (x, y), sites)
    assert len(rows) == 8
    assert summary["delta_MPa"] == pytest.approx(sites[1]["shear_MPa"] - sites[0]["shear_MPa"])
    assert summary["position_MPa"] == pytest.approx(0)
    n.X[0, 0] += 0.01
    with pytest.raises(ValueError, match="初期形状"):
        law["check_pair"](m, n, old, new)


def test_integration_grid_can_be_finer_than_both_layers_while_positions_stay_identical():
    a = dict(source="a", step=1, origin=1, configuration={}, ratio=0.5, boundary=2, coarse_layers=3)
    b = a | dict(factor=2, fine_layers=5)
    for k in (4, 8):
        rim_depth.check_seed(b, b | dict(plan_factor=k))
    for bad in (None, 1, 3, 2.5, 16):
        with pytest.raises(ValueError):
            rim_depth.plan_factor(b | dict(plan_factor=bad))
    with pytest.raises(ValueError):
        rim_depth.plan_factor(b | dict(plan_factor=4, split_side="bone"))
    with pytest.raises(ValueError):
        rim_depth.check_seed(b | dict(plan_factor=8), b)
    full = a | dict(factor=8, fine_layers=17)
    proof = {"coarse_sha": "x", "full": {"sha256": "y"}}
    subgrid = (b | dict(plan_factor=8), proof)
    assert rim_depth.same_integration([subgrid, (full, proof)], True)
    assert not rim_depth.same_integration([(b, proof), (full, proof)])
    for change in ({"coarse_sha": "z"}, {"full": {"sha256": "z"}}):
        with pytest.raises(ValueError, match="積分"):
            rim_depth.same_integration([subgrid, (full, proof | change)], True)
    base = mesh(np.array([0.0, 0.5, 0.75, 1.0]))
    fine = mesh(rim_depth.split(base.z_mount, 2, 8))
    for k in (2, 4):
        other = mesh(rim_depth.split(base.z_mount, 2, k))
        middle = rim_depth.prolong(base, other, base.X)
        sub, log = rim_depth.common_plan(base, other, fine, base.X, middle, 0.5)
        p, order = rim_depth.coarsen(base, other, sub)
        assert max(rim_depth.audit(base, other, p, sub, order, base.X, middle).values()) < 1.0e-10
        top = rim_subcells.partition(fine.blocks[1], fine.X, 0.5)
        q, _ = rim_depth.coarsen(base, fine, top)
        assert p.signature()["sha256"] == q.signature()["sha256"]
        assert log["plan"] == top.signature()


def test_ineligible_snapshot_cannot_be_loaded_as_a_solution(tmp_path):
    import runpy
    from pathlib import Path

    from fingersim.fem import worker

    mod = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-depth.py"))
    sample = np.arange(24).reshape(-1, 3)
    model = SimpleNamespace(X=sample, grid=np.arange(4), mount=np.arange(4, 8))
    data = mod["rejected_snapshot"](tmp_path / "fine", model, sample + 1, np.array([0.0, -1.0, 2.0]))
    saved = tmp_path / data["name"]
    assert data["sha256"] == worker.digest(saved)
    assert not (tmp_path / "fine").exists()
    with np.load(saved, allow_pickle=False) as snapshot:
        np.testing.assert_array_equal(snapshot["position"], sample + 1)
        np.testing.assert_array_equal(snapshot["reference"], sample)
        np.testing.assert_array_equal(snapshot["indices"], [1, 2])
        np.testing.assert_array_equal(snapshot["multipliers"], [-1.0, 2.0])
        assert not ({"x", "active", "force", "steps"} & set(snapshot.files))
    with pytest.raises(FileExistsError):
        mod["rejected_snapshot"](tmp_path / "fine", model, sample, np.zeros(3))


def test_verified_edge_requires_a_pure_volume_failure_and_unchanged_inputs(tmp_path):
    import json
    import runpy
    from pathlib import Path

    from fingersim.fem import worker

    law = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-law.py"))
    info = dict(step=60, parameter="compression", variation=1.0)
    p = tmp_path / "input.json"
    p.write_text(json.dumps(info))
    folder = tmp_path / "changed-rejected"
    folder.mkdir()
    plan = SimpleNamespace(signature=lambda: dict(rule="test"))
    for file in ("responses.csv", "state-060.npz"):
        (folder / file).write_bytes(b"frozen")
    r = dict(
        diagnostic_only=True,
        phase="review",
        violations=["bond_min_lower_J"],
        input_sha=worker.digest(p),
        plan=plan.signature(),
        files={q.name: worker.digest(q) for q in folder.iterdir()},
    )
    f = tmp_path / "changed-rejected.json"
    f.write_text(json.dumps(r))
    assert law["edge_configuration"](tmp_path, info, plan) == (folder, "state-060.npz", r, False)
    for change in (
        dict(phase="original"),
        dict(violations=["bond_min_lower_J", "contact"]),
        dict(plan={}),
        dict(input_sha=""),
        dict(diagnostic_only=False),
    ):
        f.write_text(json.dumps(r | change))
        with pytest.raises(ValueError):
            law["edge_configuration"](tmp_path, info, plan)
    f.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        law["edge_configuration"](tmp_path, info | {"variation": 2.0}, plan)
    (folder / "state-060.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        law["edge_configuration"](tmp_path, info, plan)


def test_inverted_element_diagnostic_resolves_negative_edge_lengths():
    import runpy
    from pathlib import Path

    from fingersim.fem.pip import volume

    law = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-law.py"))
    X = (CORNERS + 1) / 2
    u, v, w = X.T
    x = np.stack([u * (v - 0.375), v, w * (v - 0.625)], axis=1)
    a, b = [volume.determinants(y[None])[0] for y in (X, x)]
    cells = SimpleNamespace(volume=np.ones((1, 1)))
    axes = (np.array([0.0, 1.0]),) * 3
    block = SimpleNamespace(reference=np.array([[0.25, 0.25]]))
    (q,) = law["inversion_locations"](cells, X[None], x[None], axes, a, b, block, [0])
    assert q["element"] == 1
    assert q["width_edge"]["negative_lower"] == pytest.approx(0.25)
    assert q["minimum_upper_J"] == pytest.approx(-1 / 64)
    with pytest.raises(ValueError):
        law["inversion_locations"](cells, X[None], X[None], axes, a, a, block, [0])


def test_material_predictor_only_uses_interior_positive_parameters():
    import runpy
    from pathlib import Path

    law = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-law.py"))
    ramp = law["ramp_values"]
    for key, first, last in (("compression", 2.0, 4.0), ("distortion", 0.25, 0.0625)):
        for n in (2, 4, 6, 8, 16):
            points = ramp(key, first, last, n)
            assert len(points) == n - 1
            np.testing.assert_allclose(np.diff(np.log([first, *points, last])), np.log(last / first) / n)
    for a in (
        ("fiber_depth", 0.25, 0.0, 2),
        ("compression", 0.0, 2.0, 2),
        ("compression", 1.0, 1.0, 2),
        ("distortion", 0.25, 0.125, 2),
        ("distortion", 0.25, 1.0, True),
        ("compression", 2.0, 4.0, 1),
    ):
        with pytest.raises(ValueError):
            ramp(*a)


def test_adaptation_verifies_geometry_material_and_both_result_signatures(tmp_path):
    import json
    import runpy
    from pathlib import Path

    from fingersim.fem import worker

    law = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-law.py"))
    points = [(tmp_path, "0.55")]
    assert law["adapt_settings"](points, [0.609375, 0.625], None) == [(tmp_path.resolve(), 0.55)]
    for bad, depth, ramp in [
        (points * 2, 0.625, None),
        (points, None, None),
        (points, 0.625, 4),
        *[([(tmp_path, v)], 0.625, None) for v in (0, -0.01, 1, "nan", "inf")],
    ]:
        with pytest.raises(ValueError):
            law["adapt_settings"](bad, depth, ramp)
    info = {"edge_plan": {"regions": 20}, "variation": 1.0}
    result = dict(**info, diagnostic_only=True, files={})
    for name in ("summary.csv", "stations.csv", "input.json"):
        src = tmp_path / name
        src.write_text(json.dumps(info))
        result["files"][name] = worker.digest(src)
    for key in ("control", "changed"):
        root = tmp_path / key
        root.mkdir()
        src = root / "diagnostic.json"
        src.write_text(key)
        result[key] = worker.digest(src)
    head = tmp_path / "diagnostic.json"
    head.write_text(json.dumps(result))
    assert law["accepted_pair"](tmp_path, info) == (result, worker.digest(head))
    with pytest.raises(ValueError):
        law["accepted_pair"](tmp_path, info | {"variation": 2.0})
    for rel in (
        "control-rejected.json",
        "changed-rejected.json",
        "control/diagnostic.json",
        "changed/diagnostic.json",
        "stations.csv",
    ):
        target = tmp_path / rel
        backup = target.read_bytes() if target.exists() else None
        target.write_text("changed-file")
        with pytest.raises(ValueError):
            law["accepted_pair"](tmp_path, info)
        if backup:
            target.write_bytes(backup)
        else:
            target.unlink()


def test_repartition_at_fixed_motion_measures_nonzero_nodal_change():
    import runpy
    from pathlib import Path

    law = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-law.py"))
    m = mesh(np.array([0.0, 0.25, 0.5, 1.0]))
    m.movable = m.mount[1:].ravel()
    g = m.blocks[1]
    x = m.X.copy()
    x[m.mount[-1, 0, 0], 2] *= 0.58
    before = rim_subcells.partition(g, m.X, 0.2)
    after = rim_subcells.partition(g, m.X, 0.6, others=(x,))
    compare = law["fixed_difference"]
    q = compare(m, x, before, after)
    opposite = compare(m, x, after, before)
    assert q["force_delta_N"] > 1e-8
    assert q["force_delta_N"] == pytest.approx(opposite["force_delta_N"])
    assert q["delta_energy_N_mm"] == pytest.approx(-opposite["delta_energy_N_mm"])
    assert compare(m, x, after, after)["force_delta_N"] == 0


def test_six_converged_fields_share_identical_integration_locations():
    import runpy
    from pathlib import Path

    aligned = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-aligned.py"))
    z = np.array([0.0, 0.5, 0.75, 1.0])
    levels = []
    for k in (2, 4, 8):
        m = mesh(rim_depth.split(z, 2, k))
        h = dict(
            source="ok",
            configuration={},
            step=60,
            origin={},
            boundary=2,
            ratio=0.4,
            coarse_layers=3,
            factor=k,
            fine_layers=3 + 2 * (k - 1),
        )
        x = m.X.copy()
        if k == 4:
            v = m.mount[-2, 0, 0]
            x[v, 2] += 0.055
        levels.append(
            SimpleNamespace(
                old=m, new=m, head=h, extra={}, info={"variation": 1.0}, seeds=dict(control=(m.X,), changed=(x,))
            )
        )
    aligned["validate"](levels)
    top, plans = aligned["common"](levels, 0.6)
    assert all(max(q.values()) < 1e-10 for _, r in plans for q in r.values())
    assert all(len(p.element) == len(top.element) for p, _ in plans)
    # 4 分割の変更解だけが局所圧縮をもつ。8 分割の解だけで分割するとその部分を見落とす。
    fine = levels[-1].old
    own = rim_subcells.partition(fine.blocks[1], fine.X, 0.6)
    assert len(top.element) > len(own.element)
    with pytest.raises(ValueError):
        aligned["validate"](levels[::-1])
    levels[1].info["variation"] = 2.0
    with pytest.raises(ValueError):
        aligned["validate"](levels)


def test_shared_integration_supports_independent_and_adapted_pairs(tmp_path):
    import json
    import runpy
    from pathlib import Path

    from fingersim.fem import worker

    aligned = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-aligned.py"))
    opts = aligned["source_options"]
    root, rebased = tmp_path / "first", tmp_path / "second"
    root.mkdir()
    rebased.mkdir()
    info = dict(finite_ridges=True, bonded_fan=True, parameter="distortion", variation=0.5)
    files = {}
    for name in ("summary.csv", "input.json", "stations.csv"):
        p = root / name
        p.write_text(json.dumps(info))
        files[name] = worker.digest(p)
    (root / "changed").mkdir()
    p = root / "changed" / "diagnostic.json"
    p.write_text("ok")
    head = dict(**info, files=files, diagnostic_only=True, changed=worker.digest(p))
    (root / "diagnostic.json").write_text(json.dumps(head))
    check = aligned["law"]["accepted_pair"]
    assert check(root, info, external=True)[0] == head
    with pytest.raises(ValueError):
        check(root, info)
    base = tmp_path / "depth"
    folders = [base, root]
    assert opts(folders).adapt == []
    assert opts(folders).edge_depth is None
    (rebased / "input.json").write_text(json.dumps({"adapt": [{"ratio": 0.4}]}))
    with pytest.raises(ValueError):
        opts([*folders, rebased])
    info["edge_depth"] = [0.625]
    (root / "input.json").write_text(json.dumps(info))
    assert opts([*folders, rebased]).adapt == [(root.resolve(), 0.4)]
    for bad in ([base], [base, root, root], [base, rebased]):
        with pytest.raises(ValueError):
            opts(bad)
    with pytest.raises(ValueError):
        check(root, info | dict(edge_plan={}), external=True)


def test_aligned_check_preserves_each_branch_and_the_plan_signature(tmp_path):
    import json
    import runpy
    from pathlib import Path

    from fingersim.fem import worker

    aligned = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-aligned.py"))
    proof = {"coarse_sha": "a", "full": {"sha256": "b"}}
    files = {}
    groups = {}
    for name in ("plan.json", "comparison.csv", "maxima.csv", "motions.csv"):
        f = tmp_path / name
        f.write_text(json.dumps(proof))
        files[name] = worker.digest(f)
    for n in ("2", "4", "8"):
        q = tmp_path / n
        q.mkdir()
        f = q / "diagnostic.json"
        f.write_text(n)
        groups[n] = worker.digest(f)
    f = tmp_path / "diagnostic.json"
    f.write_text(json.dumps(dict(diagnostic_only=True, aligned=proof, files=files, levels=groups)))
    check = aligned["read_check"]
    assert check(tmp_path, proof) == (groups, worker.digest(f))
    with pytest.raises(ValueError):
        check(tmp_path, proof | {"coarse_sha": "different"})
    for name in ("4/diagnostic.json", "motions.csv", "plan.json"):
        q = tmp_path / name
        saved = q.read_text()
        q.write_text("1")
        with pytest.raises(ValueError):
            check(tmp_path, proof)
        q.write_text(saved)


def test_aligned_mixed_material_inversions_hide_undefined_stress_and_all_terms():
    import runpy
    from pathlib import Path

    from fingersim.fem.pip import pressure_split

    aligned = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-aligned.py"))
    terms = aligned["motion_summary"]
    tau = np.arange(8.0).reshape(2, 2, 2)
    labels = ("shared", "added", "position")
    detail = {k: dict(J=1.0, shear_MPa=tau[k]) for k in np.ndindex(tau.shape)}
    full = pressure_split.path_statistics(tau, labels)
    r = terms(detail, full)
    assert r["available"] == 6 and r["delta_MPa"] == pytest.approx(7.0)
    assert r["shared_MPa"] == pytest.approx(4.0)
    detail[1, 0, 0] = dict(J=-1.0)
    tau[1, 0, 0] = np.nan
    partial = terms(detail, pressure_split.path_statistics(tau, labels))
    assert partial["available"] == 4
    assert partial["J_100"] == -1 and partial["shear_100_MPa"] is None
    assert partial["shared_MPa"] is None and set(partial) == set(r)
    with pytest.raises(ValueError):
        terms(detail, full)


@pytest.mark.parametrize("mode,count", [("neither", 24), ("interior", 6), ("wall", 18), ("both", 0)])
def test_selective_depth_ties_preserve_exact_virtual_work_and_tangent(mode, count):
    from scipy.sparse import csr_matrix

    from fingersim.fem.pip.rim_release import Ties

    c = mesh(np.array([0.0, 0.25, 1.0]))
    f = mesh(np.array([0.0, 0.125, 0.25, 0.8, 1.0]))
    f.movable = f.mount[1:].ravel()[::-1]
    f.nested = False
    ties = Ties(c, f, mode)
    assert len(ties.slaves) == count
    assert np.array_equal(ties.depths, f.z_mount if mode in ("both", "wall") else c.z_mount)
    assert np.array_equal(ties.mount[:, :, 0], f.mount[np.searchsorted(f.z_mount, ties.depths), :, 0])
    assert np.array_equal(np.sort(ties.free), np.setdiff1d(f.movable, ties.slaves))
    np.testing.assert_allclose(ties.expand(f.X), f.X, rtol=0, atol=1e-15)
    rng = np.random.default_rng(234)
    n = 3 * len(f.movable)
    K = csr_matrix(rng.normal(size=(n, n)))

    def evaluate(x, tangent=True):
        g = np.zeros_like(x)
        g[f.movable] = (K @ x[f.movable].ravel()).reshape(-1, 3)
        return SimpleNamespace(
            free=f.movable, internal=g, x=x, tangent=K if tangent else None, contact=np.zeros_like(x)
        )

    f.evaluate = evaluate
    reduced = ties.model(f)
    u, du = rng.normal(size=(2, *f.X.shape))
    u[f.mount[0]] = f.X[f.mount[0]]
    du[f.mount[0]] = 0.0
    z = reduced.evaluate(u)
    raw = evaluate(z.x)
    v = ties.expand(du)
    np.testing.assert_allclose(np.sum(z.internal * du), np.sum(raw.internal * v), atol=1e-11)
    assert np.all(z.internal[ties.slaves] == 0)
    assert np.linalg.norm(ties.forces(raw.internal - z.internal)) < 1e-11
    d = reduced.evaluate(u + du, tangent=False)
    assert d.tangent is None
    np.testing.assert_allclose(z.tangent @ du[z.free].ravel(), (d.internal - z.internal)[z.free].ravel(), atol=1e-11)
    check = ties.check_forces(z, raw.internal)
    assert max(check.values()) == 0
    if count:
        # 独立積分の誤差が拘束変換で消える場合も棄却する。
        invisible = raw.internal - z.internal
        assert np.linalg.norm(invisible) > 1e-5
        with pytest.raises(ValueError, match="内力"):
            ties.check_forces(z, raw.internal + invisible)
    z.internal[z.free[0], 1] += 1e-8
    with pytest.raises(ValueError, match="内力"):
        ties.check_forces(z, raw.internal)
    report = ties.reactions(raw)
    assert report["tied_nodes"] == count and report["tie_moment_error_N_mm"] < 1e-11
    ties.check_wall(SimpleNamespace(ids=ties.mount[:, :, 0]))
    if count:
        with pytest.raises(ValueError):
            ties.check_wall(SimpleNamespace(ids=ties.slaves))
        raw.contact[ties.slaves] = 1.0
        with pytest.raises(ValueError):
            ties.condense(raw)
        with pytest.raises(ValueError):
            ties.audit(u)
    else:
        assert report["tie_reaction_norm_N"] == 0.0
    with pytest.raises(ValueError):
        Ties(c, c, "both")
    f.X[f.mount[1, 0, 1], 0] += 0.001
    with pytest.raises(ValueError):
        Ties(c, f, mode)


def test_wall_release_effects_consider_both_orders_and_preserve_interactions():
    import runpy
    from pathlib import Path

    cp = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-release.py"))["compare"]
    key = "peak_MPa"
    v = {mode: {key: num} for mode, num in (("neither", 4), ("interior", 9), ("wall", 11), ("both", 6))}
    report = cp(v, key)
    assert report["change"] == 2
    assert report["wall_first"] == 7 and report["wall_last"] == -3
    assert report["wall_average"] == 2 and report["interior_average"] == 0 and report["interaction"] == -10
    v["interior"][key] = np.nan
    with pytest.raises(ValueError):
        cp(v, key)
    del v["interior"]
    with pytest.raises(ValueError):
        cp(v, key)


def test_interior_dead_load_predictor_recovers_locked_equilibrium_and_correct_potential():
    from fingersim.fem.pip.rim_release import ReleasePredictor, Ties

    a = mesh(np.array([0.0, 0.25, 1.0]))
    b = mesh(np.array([0.0, 0.125, 0.25, 0.8, 1.0]))
    b.movable = b.mount[1:].ravel()
    b.nested = False
    lock, half = (Ties(a, b, k) for k in ("neither", "interior"))
    rng = np.random.default_rng(45)
    forces, u = rng.normal(size=(2, *b.X.shape))

    def evaluate(x, tangent=True):
        return SimpleNamespace(x=x, free=b.movable, internal=forces, contact=0 * x, tangent=None)

    b.evaluate = evaluate
    half_model = half.model(b)
    pred = ReleasePredictor(half_model, lock, b.X)
    assert np.linalg.norm(pred.bias) > 0
    np.testing.assert_allclose(pred.evaluate(b.X).internal, lock.forces(forces), atol=1e-14)
    pred.share = 0.375
    z = pred.evaluate(b.X + u)
    physical = half_model.evaluate(b.X + u)
    np.testing.assert_allclose(z.internal, physical.internal + pred.share * pred.bias, atol=1e-14)
    assert pred.predictor_potential(z.x) == pytest.approx(np.sum((z.internal - physical.internal) * u))
    assert pred.predictor_potential(b.X) == 0
    assert np.all(pred.bias[half.wall] == 0)
    pred.share = 0
    with pytest.raises(ValueError):
        pred.evaluate(b.X)
    with pytest.raises(ValueError):
        ReleasePredictor(Ties(a, b, "wall").model(b), lock, b.X)
    with pytest.raises(ValueError):
        ReleasePredictor(half_model, lock, z.x)


def test_release_collection_verifies_checksums_and_each_unique_condition(tmp_path):
    import runpy
    from pathlib import Path

    from fingersim.fem import jobs, worker

    gather = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-release.py"))["gathered"]
    names = {"control-2-wall", "control-2-interior"}
    paths = []
    for name in sorted(names):
        root = tmp_path / name
        paths.append(root)
        solution = root / name / "solution"
        solution.mkdir(parents=True)
        record = solution / "diagnostic.json"
        jobs.save(record, dict(example=name))
        files = {}
        for filename in ("states.csv", "fields.csv", "balance.csv"):
            (root / filename).write_text(name)
            files[filename] = worker.digest(root / filename)
        mode = name.split("-")[-1]
        jobs.save(
            root / "diagnostic.json",
            dict(
                verified_source="baseline",
                diagnostic_only=True,
                roles=["control"],
                modes=[mode],
                first=[2],
                files=files,
                solutions={name: worker.digest(record)},
                **({"unload_parts": 4} if mode == "interior" else {}),
            ),
        )
    info, roots, digests = gather(paths, names, "baseline")
    assert set(roots) == names and set(digests) == names
    assert info["control-2-interior"][1] == {"unload_parts": 4}
    assert info["control-2-wall"][1] == {}
    for selected in ([paths[0]], paths * 2):
        with pytest.raises(ValueError):
            gather(selected, names, "baseline")
    with pytest.raises(ValueError):
        gather(paths, names, "other")
    record.write_text("{}")
    with pytest.raises(ValueError, match="署名"):
        gather(paths, names, "baseline")


def test_internal_start_holds_shared_points_and_converges_before_final_release():
    from scipy.sparse import eye

    from fingersim.fem.pip.rim_release import Ties, interior_start

    c = mesh(np.array([0.0, 0.25, 1.0]))
    f = mesh(np.array([0.0, 0.125, 0.25, 0.8, 1.0]))
    f.movable = f.mount[1:].ravel()[::-1]
    f.nested = False

    def state(x, tangent=True):
        v = x - f.X - 0.0001
        return SimpleNamespace(
            x=x,
            free=f.movable,
            contact=np.zeros_like(x),
            internal=v,
            volume=np.array([[1.0, float(np.sum(v * v) / 2)]]),
            tangent=eye(3 * len(f.movable), format="csr") if tangent else None,
        )

    f.evaluate = state
    t = Ties(c, f, "interior")
    m = t.model(f)
    y, proof = interior_start(m, f.X)
    assert proof["residual_N"] < 1e-9 and len(proof["steps"]) == 1
    z = f.X.copy()
    z[t.interior] += 0.0001
    np.testing.assert_allclose(y, z, rtol=0, atol=1e-15)
    assert np.linalg.norm(m.evaluate(y, tangent=False).internal[t.old]) > 1e-5
    with pytest.raises(ValueError):
        interior_start(Ties(c, f, "wall").model(f), f.X)


def test_elastic_release_is_objective_and_includes_parent_dofs_in_tangent():
    from scipy.sparse import csr_matrix
    from scipy.spatial.transform import Rotation

    from fingersim.fem.pip.rim_release import ElasticRelease, Ties

    a = mesh(np.array([0.0, 0.25, 1.0]))
    b = mesh(np.array([0.0, 0.125, 0.25, 0.8, 1.0]))
    b.movable = b.mount[1:].ravel()
    b.nested = False
    lock, half = (Ties(a, b, k) for k in ("neither", "interior"))

    def evaluate(x, tangent=True):
        n = len(b.movable) * 3
        return SimpleNamespace(
            x=x, free=b.movable, internal=x * 0, contact=x * 0, tangent=csr_matrix((n, n)) if tangent else None
        )

    b.evaluate = evaluate
    model = half.model(b)
    pred = ElasticRelease(model, lock, b.X)
    for rate in (None, 0, np.inf, np.nan, -1):
        pred.rate = rate
        with pytest.raises(ValueError):
            pred.evaluate(b.X)
    pred.rate = 8.0
    assert np.linalg.norm(pred.evaluate(b.X).internal) < 1e-14
    rng = np.random.default_rng(156)
    u, v = rng.normal(size=(2, *b.X.shape))
    v[b.mount[0]] = 0
    x = b.X + 0.01 * u
    s = pred.evaluate(x)
    f = s.internal
    assert not f[half.wall].any() and not f[half.old[:, :, 0]].any()
    assert np.linalg.norm(f.sum(0)) < 1e-13 and np.linalg.norm(np.cross(s.x, f).sum(0)) < 1e-13
    np.testing.assert_allclose(f[half.interior], pred.rate * (s.x - lock.expand(s.x))[half.interior], atol=5e-15)
    assert np.linalg.norm(lock.forces(f)) < 1e-13
    h = 1e-6
    e = pred.predictor_potential
    assert (e(x + h * v) - e(x - h * v)) / (2 * h) == pytest.approx((f * v).sum(), abs=1e-9)
    df = (pred.evaluate(x + h * v, tangent=False).internal - pred.evaluate(x - h * v, tangent=False).internal) / (2 * h)
    ids = pred.movable
    np.testing.assert_allclose(s.tangent @ v[ids].ravel(), df[ids].ravel(), atol=4e-9)
    assert e(x) == pytest.approx(e(x @ Rotation.from_rotvec([0.6, 0.7, 0.3]).as_matrix() + [4, -3, 1]))
    assert np.all(model.evaluate(x).internal == 0)
    with pytest.raises(ValueError):
        ElasticRelease(Ties(a, b, "wall").model(b), lock, b.X)


def test_restricted_modes_preserve_active_contacts_and_respond_to_added_interior_nodes():
    from scipy.sparse import csr_matrix, diags

    from fingersim.fem.pip import rim_release, rim_stability

    c = mesh(np.array([0.0, 0.25, 1.0]))
    f = mesh(np.array([0.0, 0.15, 0.25, 0.60, 1.0]))
    f.movable = f.mount[1:].ravel()
    nodes = f.mount[1:-1].ravel()[::-1]
    ndof = 3 * len(nodes)
    k = 2.0 * np.ones(ndof)
    k[np.flatnonzero(nodes == f.mount[1, 0, 0])[0] * 3] = -4.0
    k[np.flatnonzero(nodes == f.mount[1, 2, 1])[0] * 3 + 1] = -0.1
    k[np.flatnonzero(nodes == f.mount[3, 1, 0])[0] * 3 + 2] = 0.8
    g = csr_matrix((k == -4.0).reshape(1, -1).astype(float))

    def estimate(mode):
        ties = rim_release.Ties(c, f, mode)
        basis = rim_stability.incremental_space(nodes, ties)
        vector, stats = rim_stability.restricted_mode(diags(k), diags(np.ones_like(k)), g, basis)
        motion = np.zeros_like(f.X)
        motion[nodes] = vector.reshape(-1, 3)
        ties.audit(motion)
        assert np.linalg.norm(g @ vector) < 1e-12
        assert stats["omitted"] == 3 * len(ties.slaves)
        assert stats["tangent"] == ndof - stats["omitted"] - 1
        return stats["min_ratio"]

    assert estimate("neither") > estimate("wall")
    assert estimate("wall") == pytest.approx(0.8)
    assert estimate("interior") == pytest.approx(-0.1)
    assert estimate("both") == pytest.approx(-0.1)
    with pytest.raises(ValueError):
        rim_stability.incremental_space(nodes[1:], rim_release.Ties(c, f, "neither"))


def test_incremental_stiffness_checks_use_child_integration_with_all_parent_forces():
    import runpy
    from copy import copy
    from pathlib import Path

    from fingersim.fem.pip import rim_integration

    check = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-flexibility.py"))
    model = mesh(np.array([0.0, 0.25, 0.38, 0.75, 1.0]))
    g = model.blocks[1]
    main = copy(g)
    main.origin = 1
    model.blocks[0] = main
    model.laws[0] = (4.0, 0.3, 0.0)
    x = model.X @ np.array([[1.0, 0.15, 0.0], [0.0, 0.9, 0.1], [0.0, 0.0, 0.65]])
    dx = x * 0.1
    plan = rim_subcells.partition(g, x, 0.8)
    eps = np.array([0.0, 1e-5, -1e-5])
    force = check["material_difference"](model, plan, x, dx, eps)
    height = model.X[model.mount[-1], 2] - model.X[model.mount[0], 2]
    for load, step in zip(force, eps, strict=True):
        p = x + dx * step
        a = rim_integration.integrate(main, p, model.laws[0], g.rule)
        b = rim_integration.integrate(g, p, model.laws[1], g.rule, plan=plan, height=height, profile=model.profile)
        np.testing.assert_allclose(a.nodal + b.nodal, load, rtol=1e-10, atol=1e-13)
    with pytest.raises(ValueError, match="反転"):
        check["material_difference"](model, plan, -x, dx, eps)


def test_flexibility_uses_normalized_depth_even_for_coarse_coordinates_larger_than_one():
    import runpy
    from pathlib import Path

    check = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-flexibility.py"))
    model = mesh(np.array([0.0, 0.25, 0.59375, 0.75, 1.0]))
    model.z_mount = 4 * model.z_mount
    dx = np.zeros_like(model.X)
    dx[model.mount[2, 1, 0], 1] = 0.8
    item = check["position"](model, dx)
    assert item["depth"] == 0.59375 and item["wall_max"] == 0.8
    assert item["across"] == 0.5 and item["along"] == 0


def test_release_prediction_requires_identical_converged_prefix(tmp_path):
    import runpy
    from pathlib import Path

    from fingersim.fem import jobs, worker

    release = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-release.py"))
    prefix = release["prediction_prefix"]
    base = dict(role="control", first=2, release_stiffness=[32, 8, 2])
    inp = tmp_path / "input.json"
    jobs.save(inp, base)
    stages = [dict(stiffness_N_mm=k, saved_sha="sample") for k in (32, 8)]
    jobs.save(tmp_path / "predict.json", dict(input_sha=worker.digest(inp), diagnostic_only=True, stages=stages))
    assert prefix(tmp_path, base | dict(release_stiffness=[32, 8, 4, 2])) == stages
    assert prefix(tmp_path, base | dict(fine_damping_from=3)) == stages
    assert prefix(tmp_path, base | dict(release_stiffness=[32, 8], arc_steps=[0.001])) == stages
    for changes in (
        dict(fine_damping_from=2),
        dict(first=4),
        dict(release_stiffness=[32]),
        dict(release_stiffness=[32, 9, 2]),
        dict(role="changed"),
    ):
        with pytest.raises(ValueError, match="予測条件"):
            prefix(tmp_path, base | changes)
    inp.write_text(inp.read_text() + "\n")
    with pytest.raises(ValueError, match="予測条件"):
        prefix(tmp_path, base)


def test_ramp_prefix_authenticates_each_state_before_shared_quadrature(tmp_path):
    import json
    import runpy
    from pathlib import Path

    from fingersim.fem import worker

    aligned = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-aligned.py"))
    law = aligned["law"]
    source = tmp_path / "ramp"
    source.mkdir()
    values = law["ramp_values"]("compression", 2.0, 4.0, 4)
    info = dict(
        finite_ridges=True,
        bonded_fan=True,
        parameter="compression",
        baseline=2.0,
        variation=4.0,
        ramp=values,
        width_predictor=True,
        ramp_saved=True,
    )
    request = source / "input.json"
    request.write_text(json.dumps(info))
    summary = source / "predict.json"
    data = dict(diagnostic_only=True, input_sha=worker.digest(request), stages=[])
    check = law["ramp_archive"]
    opts = aligned["source_options"]([tmp_path / "depth", source])
    assert opts.ramp_parts == 4 and opts.width_predictor
    for j, k in enumerate(values, 1):
        sig = law["path"]["save_state"](source, j, np.zeros((2, 3)), np.zeros(2), j)
        data["stages"].append(dict(coefficient=k, saved_sha=sig))
        summary.write_text(json.dumps(data))
        assert check(source, info, complete=False) == data["stages"]
        if j < 3:
            with pytest.raises(ValueError):
                check(source, info, complete=True)
    assert check(source, info, complete=True) == data["stages"]
    with pytest.raises(ValueError):
        check(source, info | {"variation": 2}, complete=True)
    scheduled = info | {"secant_at": [3]}
    assert law["ramp_prefix"](source, scheduled) == data["stages"][:2]
    target = info | {"target_secant": True}
    assert law["ramp_prefix"](source, target) == data["stages"]
    assert law["ramp_prefix"](source, scheduled | {"target_secant": True}) == data["stages"][:2]
    with pytest.raises(ValueError, match="条件"):
        law["ramp_prefix"](source, target | {"tendon_vertices": True})
    with pytest.raises(ValueError, match="条件"):
        law["ramp_prefix"](source, scheduled | {"lateral_edges": True})
    with pytest.raises(ValueError):
        check(source, scheduled, complete=True)
    for at in ([], [True], [1], [2, 2], [3, 2], [4], ["2"]):
        with pytest.raises(ValueError, match="割線予測"):
            law["secant_indices"](info | {"secant_at": at})
    fixed = np.array([True, False])
    x = np.array([[3.0, 0, 0], [5.0, 1, 2]])
    y = x.copy()
    y[1, 0] = 7
    guess = law["ramp_position"](x, y, fixed)
    assert guess[1, 0] == 9 and y[1, 0] == 7 and np.array_equal(guess[0], x[0])
    x[0, 0] -= 0.001
    with pytest.raises(ValueError, match="固定点"):
        law["ramp_position"](x, y, fixed)
    # 予測を行った段階には変位差の大きさを記録する。署名だけ替えても再生できない。
    request.write_text(json.dumps(scheduled))
    data["input_sha"] = worker.digest(request)
    summary.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        check(source, scheduled, complete=True)
    data["stages"][2]["secant_shift_mm"] = 0.0
    summary.write_text(json.dumps(data))
    assert len(check(source, scheduled, complete=True)) == 3
    assert aligned["source_options"]([tmp_path / "depth", source]).secant_at == [3]
    del data["stages"][2]["secant_shift_mm"]
    request.write_text(json.dumps(info))
    data["input_sha"] = worker.digest(request)
    data["stages"][1]["coefficient"] = 2.0
    summary.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        check(source, info, complete=False)
    data["stages"][1]["coefficient"] = values[1]
    summary.write_text(json.dumps(data))
    (source / "state-002.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        check(source, info, complete=True)
    request.write_text(json.dumps(info | {"ramp_saved": False}))
    with pytest.raises(ValueError):
        aligned["source_options"]([tmp_path / "depth", source])


def test_transition_targets_same_internal_release_without_residual_stiffness(tmp_path, monkeypatch):
    import json
    import runpy
    from pathlib import Path

    from fingersim.fem import jobs
    from fingersim.fem.pip import fold

    tool = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-release.py"))
    info = dict(
        transition_parts=4, role="control", released="interior", parameter="distortion", baseline=0.25, variation=1.0
    )
    cfg = tool["transition"](info)
    np.testing.assert_allclose(cfg["ramp"], np.geomspace(1.0, 0.25, 5)[1:-1])
    for bad in (
        dict(released="wall"),
        dict(role="changed"),
        dict(transition_parts=5),
        dict(release_stiffness=[0.1, 0.01]),
        dict(interior_start=True),
    ):
        with pytest.raises(ValueError):
            tool["transition"](info | bad)
    law = tool["aligned"]["law"]
    m = mesh(np.array([0.0, 0.5, 1.0]))
    m.blocks[0] = m.blocks[1]
    m.blocks[1].distortion = 0.25
    m.movable = np.arange(len(m.X))
    active = None
    visits = []

    def expanded(target, plan):
        nonlocal active
        active = SimpleNamespace(blocks=[target.blocks[0], SimpleNamespace(distortion=target.blocks[1].distortion)])
        return active

    def evaluate(x, *, tangent):
        visits.append(active.blocks[1].distortion)
        return SimpleNamespace(x=x.copy())

    reduced = SimpleNamespace(evaluate=evaluate)

    def attempt(model, h, original, x, mu, *args, **kw):
        assert model is reduced
        return model.evaluate(x, tangent=False), mu, 1, None, []

    def ties(a):
        assert a is active
        return reduced

    basis = SimpleNamespace(model=ties, audit=lambda x: None)
    h = SimpleNamespace(ids=np.array([1]), finite_ridges=False)
    monkeypatch.setattr(rim_subcells, "expanded", expanded)
    monkeypatch.setattr(fold, "check_prediction", lambda *args: dict(force_N=0.0, complementarity=0.0, minimum=0.0))
    monkeypatch.setitem(law["depth"], "attempt", attempt)
    jobs.save(tmp_path / "input.json", cfg)
    args = m, h, None, m.X, np.zeros(1), cfg
    law["ramp_seed"](*args, tmp_path, False, ties=basis)
    law["ramp_seed"](*args, None, False, prior=tmp_path, ties=basis)
    np.testing.assert_allclose(visits, 2 * cfg["ramp"])
    assert m.blocks[1].distortion == 0.25
    p = tmp_path / "predict.json"
    data = json.loads(p.read_text())
    data["stages"][1]["steps"] = 2
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="反復数"):
        law["ramp_seed"](*args, None, False, prior=tmp_path, ties=basis)


def test_secant_start_must_lie_in_material_domain():
    import runpy
    from pathlib import Path

    law = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-law.py"))
    start = law["ramp_position"]
    fixed = np.array([True, False])
    x = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    prior = x.copy()
    prior[1, 0] += 3.0
    seen = []

    def evaluate(y, *, tangent):
        assert not tangent
        seen.append(y[1, 0])
        if y[1, 0] <= 0:
            raise FloatingPointError("outside")

    m = SimpleNamespace(evaluate=evaluate)
    assert start(prior, x, fixed, model=m) is x
    assert seen == [-1.0, 2.0]
    np.testing.assert_array_equal(start(x, prior, fixed, model=m), 2 * prior - x)
    x[1, 0] = -1.0
    with pytest.raises(FloatingPointError, match="outside"):
        start(prior, x, fixed, model=m)
    m.evaluate = lambda *a, **k: (_ for _ in ()).throw(ValueError("input"))
    with pytest.raises(ValueError, match="input"):
        start(prior, x, fixed, model=m)


def test_material_secant_shrinks_only_when_the_wall_projection_is_undefined():
    import runpy
    from pathlib import Path

    predict = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-law.py"))["ramp_position"]
    fixed = np.array([True, False])
    earlier = np.zeros((2, 3))
    x = earlier.copy()
    x[1, 2] = 1

    class Wall:
        limit = 1.4

        def gaps(self, z):
            if z[1, 2] > 1.6:
                raise FloatingPointError("foot")
            return np.array([-0.5])

        def eligible(self, z):
            if z[1, 2] > self.limit:
                raise FloatingPointError("projection")
            return np.array([True])

    w = Wall()
    # 負の隙間自体は初期値で許す。平衡を解いた後の判定で検査する。
    np.testing.assert_array_equal(predict(earlier, x, fixed, contact=w), x * 1.25)
    w.limit = 1.0
    np.testing.assert_array_equal(predict(earlier, x, fixed, contact=w), x)
    w.limit = 0.9
    with pytest.raises(FloatingPointError, match="projection"):
        predict(earlier, x, fixed, contact=w)
    with pytest.raises(FloatingPointError, match="projection"):
        predict(x, x, fixed, contact=w)
    assert x[1, 2] == 1.0


def test_target_secant_only_seeds_final_equilibrium_and_rechecks_coordinates(tmp_path):
    import json
    import runpy
    from pathlib import Path

    law = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-law.py"))
    enabled = law["target_secant"]
    info = dict(ramp_saved=True, ramp=[2.5], target_secant=True)
    assert enabled(info)
    assert not enabled(dict(ramp_saved=True, ramp=[2.5]))
    for changes in [dict(ramp=[]), dict(ramp_saved=False), dict(target_secant=1)]:
        with pytest.raises(ValueError, match="目標"):
            enabled(info | changes)
    before = CORNERS.astype(float).copy()
    blocks = [SimpleNamespace(cells=np.arange(8)[None, :], reference=before[None, :].copy())]
    fixed = before[:, 0] < 0
    last = before.copy()
    last[~fixed, 0] += 0.75
    h = SimpleNamespace(gaps=lambda x: None, eligible=lambda x: None)
    model = SimpleNamespace(evaluate=lambda x, tangent: None)
    from functools import partial

    preview = partial(law["target_position"], blocks=blocks)
    p = tmp_path / "predict.json"
    p.write_text(json.dumps(dict(stages=[{"saved_sha": "unchanged"}])))
    result = preview(before, last, fixed, model, h, tmp_path, None)
    assert np.all(result[~fixed, 0] == 2.5) and np.all(last[~fixed, 0] == 1.75)
    assert np.array_equal(result, preview(before, last, fixed, model, h, None, tmp_path))
    record = json.loads(p.read_text())
    assert record["stages"] == [{"saved_sha": "unchanged"}]
    assert record["target_start"]["shift_mm"] == 0.75
    # 大きさだけなら同じでも向きが逆の予測は受け付けない。
    before[~fixed, 0] += 1.5
    with pytest.raises(ValueError, match="再現"):
        preview(before, last, fixed, model, h, None, tmp_path)
    # 直前2姿勢のうち前の幅を大きくすると、全量の外挿で反転する。
    # 半分なら体積比は正に戻る。予測法が短くなっても最終の材料値は変えない。
    before[~fixed, 0] = 6.0
    guess = preview(before, last, fixed, model, h, tmp_path, None)
    np.testing.assert_allclose(guess, last + 0.5 * (last - before))
    trials = json.loads(p.read_text())["target_start"]["attempts"]
    assert len(trials) == 2 and trials[0]["rejected"] == "volume" and trials[0]["lower_J"][0] < 0
    assert trials[1]["lower_J"][0] > 0
    with pytest.raises(ValueError, match="割線"):
        bad = SimpleNamespace(gaps=lambda x: (_ for _ in ()).throw(FloatingPointError()))
        preview(before, last, fixed, model, bad, tmp_path, None)


def test_target_secant_halves_before_first_iteration_even_if_all_eight_gauss_points_pass(tmp_path):
    import json
    import runpy
    from pathlib import Path

    from fingersim.fem.pip import volume

    # 前の平衡では立方体の1点が上方へ移動。外挿すると頂点近くでだけ体積が負になる。
    x = CORNERS.astype(float).copy()
    earlier = x.copy()
    node = int(np.argmax(x.sum(axis=1)))
    earlier[node, 2] += 2.5
    det, gauss = volume.determinants((x + (x - earlier))[None, :])
    assert gauss.min() > 0 and det[:, ::2, ::2, ::2].min() < 0
    fixed = np.arange(8) != node
    blocks = [SimpleNamespace(cells=np.arange(8)[None, :], reference=x[None, :])]
    probes = []
    model = SimpleNamespace(evaluate=lambda y, tangent: probes.append(y.copy()))
    wall = SimpleNamespace(gaps=lambda y: None, eligible=lambda y: None)
    p = tmp_path / "predict.json"
    p.write_text("{}")
    law = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-rim-law.py"))
    start = law["target_position"](earlier, x, fixed, model, wall, tmp_path, None, blocks=blocks)
    assert np.array_equal(start, x + 0.5 * (x - earlier))
    assert len(probes) == 1 and np.array_equal(probes[0], start)
    attempts = json.loads(p.read_text())["target_start"]["attempts"]
    assert attempts[0]["rejected"] == "volume"
    assert attempts[-1]["lower_J"][0] == pytest.approx(0.375)


def test_depth_contact_preserves_missing_pressure_away_from_bone():
    import runpy
    from pathlib import Path

    f = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-layers.py"))["verified_pressure"]
    empty = dict(p2_p95_MPa="", p2_area_mm2="0", p2_load_N="0")
    assert f(empty, empty) is None
    active = dict(p2_p95_MPa="1.3", p2_area_mm2=".045", p2_load_N=".02")
    assert f(active, active) == 1.3
    for change in (dict(p2_load_N="1e-15"), dict(p2_area_mm2=".001"), dict(p2_p95_MPa="0")):
        with pytest.raises(ValueError):
            f(empty | change, empty)
    with pytest.raises(ValueError):
        f(active, empty)
    with pytest.raises(ValueError):
        f(active, active | dict(p2_load_N=".03"))


def test_parent_accumulation_order_can_be_taken_from_the_finest_partition(monkeypatch):
    z = np.array([0.0, 0.25, 0.5, 1.0])
    base = mesh(z)
    middle = mesh(rim_depth.split(z, 2, 2))
    full = mesh(rim_depth.split(z, 2, 8))
    x = base.X
    seed = rim_depth.prolong(base, middle, x)
    u = rim_depth.prolong(base, full, x)
    orig = rim_subcells.partition(full.blocks[1], u, 0.7)
    rev = rim_subcells.Partition(orig.element[::-1], orig.center[::-1], orig.radius[::-1], orig.level, orig.ratio)
    monkeypatch.setattr(rim_subcells, "partition", lambda *args: rev)
    sub, record, direct, order = rim_depth.direct_plan(base, middle, full, x, seed, 0.7)
    via, _ = rim_depth.coarsen(base, middle, sub)
    expected, _ = rim_depth.coarsen(base, full, rev)
    assert via.signature()["sha256"] != expected.signature()["sha256"]
    assert direct.signature() == expected.signature()
    assert record["plan"] == rev.signature()
    assert max(rim_depth.audit(base, middle, direct, sub, order, x, seed).values()) < 1e-11
    impl = rim_depth.coarsen

    def wrong(a, b, s):
        q, c = impl(a, b, s)
        if a is base and b is middle:
            q.center[0, 2] = np.nextafter(q.center[0, 2], np.inf)
        return q, c

    monkeypatch.setattr(rim_depth, "coarsen", wrong)
    with pytest.raises(ValueError, match="中間格子"):
        rim_depth.direct_plan(base, middle, full, x, seed, 0.7)
