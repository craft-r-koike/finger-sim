"""同一接触対を両側の現在面積で積分する。元の片側の条件とは独立に検査。"""

import runpy
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip.comparison import Observation, evaluate, numerical_axis
from fingersim.fem.pip.metrics import paired_totals
from fingersim.fem.pip.model import PipCase, make_pip, rotate
from fingersim.fem.pip.normal import contact_groups, target_body
from fingersim.fem.pip.pressure import verify_rules
from fingersim.fem.pip.study import mesh_selection, plan

tools = Path(__file__).parents[1] / "tools"
api = runpy.run_path(str(tools / "check-pip-paired.py"))


def test_paired_is_optional_and_preserves_existing_models():
    p = plan("paired")
    base = p["volar_paired_two"]
    direct = replace(base, paired_contact=False)
    assert p["volar_section4_nominal_two"] == direct == plan("profiles")["volar_section4_nominal_two"]
    assert "paired_contact" not in direct.input_parameters()
    assert PipCase(**base.input_parameters()) == base
    assert numerical_axis(direct, base) == "paired_contact"
    assert numerical_axis(base, p["volar_paired_reverse"]) == "reverse"
    batch = runpy.run_path(str(tools / "prepare-pip-refinement.py"))
    old = batch["union"](batch["WITH_WIDTHS"])
    new = batch["union"](batch["WITH_PAIRED"])
    assert old.items() <= new.items() and len(new) == len(old) + 8
    report = evaluate([Observation(c, dict(status="failed"), np.empty(0), {}) for c in p.values()])
    assert not report["ok"] and not report["full_convergence"]
    assert {r["axis"] for r in report["sweeps"]} == {"solid_layers", "penalty", "section_order"}
    assert not any(r["ok"] for r in report["sweeps"])
    assert len(report["candidate_scopes"]) == 1
    assert report["candidate_scopes"][0]["required"]["level"] is None
    for kwargs in (dict(nominal_penalty=False), dict(section_order=0), dict(paired_contact=1)):
        with pytest.raises(ValueError):
            replace(base, **kwargs)


@pytest.mark.parametrize("reverse", [False, True])
def test_dual_bounds_and_solver_log_are_required(reverse):
    c = replace(plan("paired")["volar_paired_two"], reverse=reverse)
    d = make_pip(c)
    log = ""
    for e, (name, ((a, _), (b, _))) in zip(d.contact, d.contacts.items(), strict=True):
        assert e.findtext("auto_penalty") == "0"
        if name != "fds_p2":
            assert e.findtext("two_pass") == "1"
            log += f"fs_paired_order = 4, primary = {a.size // 4}, secondary = {b.size // 4}, weights = 0.5 0.5\n"
        else:
            assert e.find("two_pass") is None
        log += f"fs_section_order = 4, quad4 faces = {a.size // 4}\nfs_tensor_penalty .... : no (0)\n"
    verify_rules(d, log)
    for bad in (log.replace("0.5", "0.4", 1), log.split("\n", 1)[1], log + log.split("\n", 1)[0]):
        with pytest.raises(ValueError, match="両面"):
            verify_rules(d, bad)
    groups = list(contact_groups(d, None))
    assert len(groups) == 7
    for name in d.contacts:
        g = [r for r in groups if r[1] == name]
        if name == "fds_p2":
            assert len(g) == 1
            continue
        assert g[0][2] is None and g[1][2] == "secondary"
        assert g[0][-1] == g[1][-1]
        np.testing.assert_array_equal(g[0][5], g[1][7])
        np.testing.assert_array_equal(g[0][7], g[1][5])
        assert (target_body(d, name, secondary=True) == "fdp") == reverse
        assert (target_body(d, name) == "fdp") != reverse


def at_step(d, angle, i):
    x = np.concatenate([p[0] for p in d.pieces.values()])
    # 解析解の照合には丸め前の平面を使う。FEBio の桁数による差は実ソルバで別途調べる。
    flat = d.sheets["flat"].nodes[0].ravel() - 1
    x[flat] = rotate([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], angle)
    ids = d.sheets["tilt"].nodes[-1].ravel() - 1
    v = np.array([[u, w, -0.08] for w in (-0.5, 1.5) for u in (-0.5, 0.5, 1.5)])
    if not i:
        x[ids] = rotate(v, angle)
        return x
    v[:, 0] += api["SHIFT"][i]
    v[:, 2] = api["SLOPE"] * (v[:, 0] - api["CUT"][i])
    x[ids] = rotate(v, angle)
    return x


def projection(d, angle, step, order):
    x = at_step(d, angle, step)
    dx = x - at_step(d, angle, step - 1)
    (a, _), (b, _) = d.contacts["pair"]
    return api["integrate"](
        x, dx, a.reshape(-1, 4) - 1, b.reshape(-1, 4) - 1, api["MU"], api["VREG"], api["COEFFICIENT"], 1.2, order
    )


@pytest.mark.skipif(not shutil.which("c++"), reason="C++17 が必要です")
@pytest.mark.parametrize("angle", [0, 45, 80])
@pytest.mark.parametrize("order", [2, 4, 8])
def test_two_orientations_recover_sliding_force_loss_and_sign(angle, order):
    d, f = [api["coupon"](angle, order, r) for r in (False, True)]
    for step in range(1, len(d.times)):
        (a, b), load, n, err = projection(d, angle, step, order)
        (y, x), other, m, alt = projection(f, angle, step, order)
        assert max(err, alt) < 1.0e-10
        assert n == m[::-1]
        np.testing.assert_allclose(a, x, atol=1.0e-11)
        np.testing.assert_allclose(b, y, atol=1.0e-11)
        np.testing.assert_allclose(load, other, atol=1.0e-11)
        expected, nodal = api["exact"](angle, step)
        for i, k in enumerate(api["KEYS"]):
            if not k.startswith("peak"):
                assert a[:, i].sum() == pytest.approx(expected[k], abs=2.0e-10)
        np.testing.assert_allclose(load[d.sheets["flat"].nodes[0].ravel() - 1], nodal, atol=2.0e-10)
        np.testing.assert_allclose(load.sum(0), np.zeros(3), atol=3.0e-12)
        left, right = [{k: z[None, :, i] for i, k in enumerate(api["KEYS"])} for z in (a, b)]
        assert paired_totals(left, right, 0.04, 0.05)
        if step == 3:
            for name in right:
                broken = right | {name: right[name] + 0.002}
                assert not paired_totals(left, broken, 0.04, 0.05)


def test_position_residual_does_not_change_any_model_input_or_existing_key():
    base = plan("variation")["volar_variation_two"]
    assert base.key == "P01-flexors-L0-hex2-250357f026"
    assert "position_correction" not in base.input_parameters()
    high = replace(base, position_correction=True)
    assert high.key != base.key and PipCase(**high.input_parameters()) == high
    before, after = make_pip(base).xml(), make_pip(high).xml()
    line = b'      <var type="fs position correction" />\n'
    assert after.count(line) == 1 and after.replace(line, b"") == before
    for kw in (
        dict(position_correction=1),
        dict(position_correction=True, paired_contact=False, contact_tangent="standard"),
    ):
        with pytest.raises(ValueError):
            replace(base, **kw)


def test_corrected_position_uses_the_rounding_residual_once():
    from types import SimpleNamespace

    from fingersim.fem import worker

    high = replace(plan("variation")["volar_variation_two"], position_correction=True)
    d = SimpleNamespace(case=high, sheets={"a3": SimpleNamespace(nodes=np.array([1]))})
    x = np.array([[17.0, 0.1, -3.01]])
    disp = np.array([[[8.0000001792, 0.2684920181, -1.2056]], [[3.14159265, -0.123562001, 0.0008]]])
    standard = disp.astype("f4")
    low = ((x + disp) - (x + standard)).astype("f4")
    m = SimpleNamespace(d=d, f={("displacement", 0): standard, ("fs position correction", 0): low}, info={})
    with pytest.raises(ValueError, match="パッチ"):
        api["coordinates"](m)
    m.info["precision_patch_sha256"] = worker.digest(tools / "febio-4.13-precision.patch")
    assert api["coordinates"](m, rounded=True) is None
    corrected = (x + standard) + api["coordinates"](m)
    np.testing.assert_allclose(corrected, x + disp, rtol=0, atol=1e-14)
    low[1, 0, 2] = 1e-6
    with pytest.raises(ValueError, match="単精度"):
        api["coordinates"](m)


def test_reverse_reorders_faces_without_changing_winding_or_p95():
    audit = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-reciprocity.py"))
    q = np.arange(12).reshape(3, 4)
    order = [1, 2, 0]
    np.testing.assert_array_equal(audit["align"](q, q[order]), [2, 0, 1])
    for changed in (q[::-1, ::-1], q[:2], q[[1, 2, 2]], q + 1):
        with pytest.raises(ValueError):
            audit["align"](q, changed)
    a = np.array([0.7, 0.29, 0.01])
    p = np.array([0.1, 0.3, 0.9])
    assert audit["rank"](a, a * p) == (pytest.approx(0.3), 2)
    assert audit["rank"](a * 0, a * 0) == (None, None)
    assert audit["error"](q, q) == 0
    with pytest.raises(ValueError):
        audit["error"](q, q * np.nan)


mapper = runpy.run_path(str(tools / "render-pip-pair-map.py"))


def test_pair_map_preserves_both_partitions_and_resolves_within_face_pressure():
    # On the right faces 2 and 3, one left face splits into two disjoint patches.
    q = np.array([[0.5, 0.1, 2, 0.1, 0, 1, 0.8, 0.8], [0.2, 0.5, 2, 0.3, 0, 2, 0.1, 0.2]])
    rev = q[:, [6, 7, 2, 3, 5, 4, 0, 1]]
    rev[0, 2] = 4
    edges = mapper["links"](q, rev, (1, 3), 10)
    np.testing.assert_allclose(edges, [[0, 1, 3, 3], [0, 2, 2, 6]])
    first, second = mapper["margins"](edges, (1, 3))
    np.testing.assert_allclose(first[0], [5])
    np.testing.assert_allclose(first[1], [9])
    np.testing.assert_allclose(second[0], [0, 3, 2])
    np.testing.assert_allclose(second[1], [0, 3, 6])
    assert first[2]["face_id"] == 1 and second[2]["face_id"] == 3
    assert first[2]["p95_MPa"] == pytest.approx(1.8)
    assert second[2]["p95_MPa"] == pytest.approx(3.0)
    assert first[3] == pytest.approx(np.sqrt(0.96))
    assert second[3] == pytest.approx(0.0)
    np.testing.assert_allclose(mapper["links"](q, q[:0], (1, 3), 10)[:, 2:], [[1, 1], [1, 3]])


def test_pair_map_empty_and_inactive_are_not_zero_pressure():
    empty = np.zeros((0, 8))
    edges = mapper["links"](empty, empty, (2, 3), 1)
    assert edges.shape == (0, 4)
    for a, f, rank, spread in mapper["margins"](edges, (2, 3)):
        assert not a.any() and not f.any() and not rank and spread is None


@pytest.mark.parametrize(
    "column,value", [(0, -0.1), (1, 1.2), (2, 0), (3, 0), (4, 1), (5, 0.01), (6, np.nan), (7, -0.01)]
)
def test_pair_map_fails_on_bad_integrand(column, value):
    q = np.array([[0.5, 0.1, 2, 0.1, 0, 1, 0.8, 0.8]])
    q[0, column] = value
    with pytest.raises(ValueError):
        mapper["links"](q, q[:0], (1, 3), 1)


def test_pair_map_filter_uses_real_surface_ids_and_safe_json(tmp_path):
    conn = np.array([[4, 3, 1, 6], [6, 4, 5, 7]])
    ids, cells = mapper["surface_part"](conn)
    np.testing.assert_array_equal(ids[cells], conn)
    end = "</script><script>not executable</script>"
    dst = tmp_path / "output.html"
    mapper["render"]({"source": end}, dst)
    html = dst.read_text()
    assert end not in html and r"\u003c/script>" in html
    for label in ("DATA", "APP", "STYLE"):
        assert "/*" + label + "*/" not in html


def test_three_axis_prescribed_displacement_is_checked_and_missing_axes_fail():
    from fingersim.fem import worker

    deck = api["coupon"](45, 4, False, tangent="full", precision=True)
    assert b"fs position correction" in deck.xml()
    assert b"fs position correction" not in api["coupon"](45, 4, False, tangent="full").xml()
    n = max(s.nodes.max() for s in deck.sheets.values())
    u = np.repeat(api["common_shift"]()[:, None], n, axis=1)
    standard = u.astype("f4")
    low = (u - standard).astype("f4")
    f = {("displacement", 0): standard, ("fs position correction", 0): low}
    info = {"precision_patch_sha256": worker.digest(tools / "febio-4.13-precision.patch")}
    report = api["prescribed_errors"](deck, f, info)
    assert len(report) == len(u)
    for axis in "xyz":
        assert max(r["recovered_error_" + axis + "_mm"] for r in report) < 1e-14
    low[:, :, 0] = 0
    with pytest.raises(ValueError, match="三軸"):
        api["prescribed_errors"](deck, f, info)
    low[0, 0, 0] = 1e-16
    with pytest.raises(ValueError, match="復元"):
        api["prescribed_errors"](deck, f, info)


def test_precision_crossover_has_only_the_output_and_quadrature_axes():
    p = plan("precision")
    assert len(p) == 4
    for suffix in ["two", "order2"]:
        a = p["volar_variation_" + suffix]
        b = p["volar_precision_" + suffix]
        assert a == plan("variation")["volar_variation_" + suffix]
        assert b == replace(a, position_correction=True) and a.key != b.key
        assert numerical_axis(a, b) == "position_correction"
    assert numerical_axis(p["volar_precision_order2"], p["volar_precision_two"]) == "section_order"
    assert numerical_axis(p["volar_variation_order2"], p["volar_precision_two"]) is None
    batch = runpy.run_path(str(tools / "prepare-pip-refinement.py"))
    earlier = batch["union"](batch["WITH_DISTORTION"])
    more = batch["union"](batch["WITH_PRECISION"])
    assert earlier.items() <= more.items() and len(more) == len(earlier) + 2
    assert len(more) == 418


def test_precision_controls_only_add_secondary_displacement_record():
    extra = plan("precision_controls")
    original = plan("variation")
    assert len(extra) == 10
    for case in ("two", "four", "eight", "soft", "stiff"):
        a, b = [extra[f"volar_{suite}_{case}"] for suite in ("variation", "precision")]
        assert a == original["volar_variation_" + case] and b == replace(a, position_correction=True)
        assert numerical_axis(a, b) == "position_correction"
    for label in ("volar_variation_two", "volar_precision_two"):
        assert extra[label] == plan("precision")[label]
    setup = runpy.run_path(str(tools / "prepare-pip-refinement.py"))
    previous, current = setup["WITH_FDS_MARGIN"], setup["WITH_PRECISION_CONTROLS"]
    assert previous[-1] == "fds_margin" and current == (*previous, "precision_controls")
    before, after = [setup["union"](groups) for groups in (previous, current)]
    assert len(after) == len(before) + 4
    assert set(after) - set(before) == {extra["volar_precision_" + c].key for c in ("four", "eight", "soft", "stiff")}


@pytest.mark.parametrize("suite", ["precision_controls", "paired_layers", "paired_margin"])
def test_paired_thickness_viewer_compares_both_meshes(suite):
    assert mesh_selection(suite) == set(plan(suite))


def test_paired_margin_keeps_thickness_and_every_other_contact_parameter():
    cases = plan("paired_margin")
    base = plan("precision_controls")["volar_precision_two"]
    assert [v.fds_edge_factor for v in cases.values()] == [1, 2, 4, 8, 16]
    for c in cases.values():
        assert c == replace(base, fds_edge_factor=c.fds_edge_factor)
        if c != base:
            assert numerical_axis(c, base) == "fds_edge_factor"


def test_thickness_series_keeps_full_paired_contact_and_precision():
    cases = plan("paired_layers")
    assert [v.solid_layers for v in cases.values()] == [2, 4, 8, 16, 32]
    src = plan("precision_controls")
    base = src["volar_precision_two"]
    for name, c in cases.items():
        assert c == replace(base, solid_layers=c.solid_layers)
        assert c.paired_contact and c.position_correction and c.contact_tangent == "full"
        if c.solid_layers <= 8:
            assert c == src[name]
        if c != base:
            assert numerical_axis(c, base) == "solid_layers"


@pytest.mark.skipif(not shutil.which("c++"), reason="C++17 が必要です")
@pytest.mark.parametrize("angle", [0, 80])
def test_directional_pressure_registration_and_one_sided_weight(angle):
    f = runpy.run_path(str(tools / "check-pip-paired-rank.py"))
    d = api["coupon"](angle, 4, False)
    (a, _), (b, _) = d.contacts["pair"]
    for i in (0, 2, 3):
        x = at_step(d, angle, i)
        u = x[a.reshape(-1, 4) - 1]
        v = x[b.reshape(-1, 4) - 1]
        fields, gap, err = f["directed"](u, v, api["COEFFICIENT"], 1.2, 4)
        swap, other, err2 = f["directed"](v, u, api["COEFFICIENT"], 1.2, 4)
        single, _, _ = f["directed"](u, v, api["COEFFICIENT"], 1.2, 4, two=False)
        assert err < 1e-10 and err2 < 1e-10 and gap == pytest.approx(other)
        np.testing.assert_allclose(single[0][0], 2 * fields[0][0], atol=1e-12)
        for z, w in zip(fields, swap[::-1], strict=True):
            np.testing.assert_allclose(z, w[::-1], atol=1e-12)
        if i:
            expected = projection(d, angle, i, 4)[0]
            for z, e in zip(fields, expected, strict=True):
                np.testing.assert_allclose(z.sum(0), e[:, :2], atol=1e-12)


def test_directional_pressure_accounts_for_transfer_of_rank_to_a_different_face():
    f = runpy.run_path(str(tools / "check-pip-paired-rank.py"))["split_direction"]
    x = np.array([[[0.3, 0.3], [0.2, 0.6]], [[0.2, 0.2], [0.3, 0.9]]])
    y = np.array([[[0.2, 1.4], [0.3, 0.9]], [[0.5, 1.4], [0.1, 0.05]]])
    for a, b in ((x, y), (y, x)):
        v = f(a, b)
        assert v["switched"]
        for k in ("load", "area"):
            assert v["forward_" + k + "_MPa"] + v["reverse_" + k + "_MPa"] == pytest.approx(
                v["tracked_" + k + "_contribution_MPa"]
            )
        assert v["second_p95_MPa"] - v["first_p95_MPa"] == pytest.approx(v["signed_change_MPa"])
    assert "face_switch_MPa" not in f(x, np.zeros_like(y))
    for b in (y[:1], -y, y * np.nan):
        with pytest.raises(ValueError):
            f(x, b)


def test_contact_penalty_separates_motion_only_if_all_intermediate_states_exist():
    fn = runpy.run_path(str(tools / "check-pip-paired-rank.py"))["penalty_terms"]
    p = np.array([[1.0, 0.5], [0.9, 0.6]])[..., None] * [1.0, 2.0]
    g = np.zeros_like(p)
    g[1, 0, :] = 0.02
    r = fn(p, g, 0.01, 2)
    assert r["total"] == r["defined"] == 6 and r["within"] == 3
    assert r["direct_stiffness_MPa"] == pytest.approx(0.8)
    assert r["joint_motion_MPa"] == pytest.approx(-0.6)
    assert sum(r[k + "_MPa"] for k in ("primary_motion", "secondary_motion", "stiffness")) == pytest.approx(0.2)
    absent = p.copy()
    absent[0, 1, :] = np.nan
    m = fn(absent, g, 0.01, 2)
    assert m["defined"] == 3 and m["within"] == 0 and "primary_motion_MPa" not in m
    assert m["direct_stiffness_MPa"] == r["direct_stiffness_MPa"]
    absent[1, 1, :] = np.nan
    assert "joint_motion_MPa" not in fn(absent, g, 0.01, 2)
    with pytest.raises(ValueError):
        fn(p, g, 0.01, 1.5)
    g[0, 0, 0] = 0.1
    with pytest.raises(ValueError):
        fn(p, g, 0.01, 2)


@pytest.mark.skipif(not shutil.which("c++"), reason="C++17 が必要です")
@pytest.mark.parametrize("axis", ["solid_layers", "penalty"])
def test_directional_all_positions_retains_undefined_endpoints_and_checks_nonpeak(axis):
    rank = runpy.run_path(str(tools / "check-pip-paired-rank.py"))
    d = api["coupon"](0, 4, False)
    (u, _), (v, _) = d.contacts["pair"]
    base = plan("precision_controls")["volar_precision_two"]

    def state(c, steps):
        s = rank["Surface"].__new__(rank["Surface"])
        s.case, s.sha = c, c.key
        s.poses, s.times = ("f0", "f45", "f90", "e45"), np.arange(4)
        kn = api["COEFFICIENT"] * c.penalty / base.penalty
        s.params, s.limits = {"pair": (kn, 1.2)}, {"pair": 0.1}
        s.reference, s.points, s.raw = {}, {}, {}
        positions = np.array([at_step(d, 0, i) for i in steps])
        for side, ids in enumerate((u, v)):
            ids = ids.reshape(-1, 4) - 1
            s.reference["pair", side] = positions[0, ids]
            s.points["pair", side] = positions, ids
        values = [rank["directed"](s.surface("pair", 0, i), s.surface("pair", 1, i), kn, 1.2, 4)[0] for i in s.times]
        for side in range(2):
            s.raw["pair", side] = np.array([z[side].sum(0) for z in values])
        return s

    change = dict(penalty=2 * base.penalty) if axis == "penalty" else dict(solid_layers=4)
    a, b = state(base, [0, 2, 3, 3]), state(replace(base, **change), [0, 3, 2, 0])
    peak = rank["series"](a, b, axis, [4, 8])["projections"]
    all_rows = rank["series"](a, b, axis, [4, 8], all_poses=True)
    assert len(all_rows["projections"]) == 16
    extra = rank["series"](a, b, axis, [4, 8], extra=("e45",))["projections"]
    assert extra == [r for r in all_rows["projections"] if r["peak"] or r["phase"] == "extension"]
    for bad in (("e90",), ("e45", "e45")):
        with pytest.raises(ValueError, match="共通指定姿勢"):
            rank["series"](a, b, axis, [4, 8], extra=bad)
    assert all(row["unmatched"] == 1 for row in all_rows["curves"])
    for row in all_rows["projections"]:
        if row["angle_deg"] == 0 or row["phase"] == "extension":
            assert np.isnan(row["second_p95_MPa"])
            assert "primary_motion_MPa" not in row and "signed_change_MPa" not in row
    assert [{k: v for k, v in row.items() if k != "peak"} for row in all_rows["projections"] if row["peak"]] == peak
    if axis == "penalty":
        import json

        view = runpy.run_path(str(tools / "pip-penalty-view.py"))
        view["LABELS"].clear()
        view["LABELS"]["pair"] = ["A", "B"]
        data, rows, totals = view["unpack"](a, b, all_rows)
        assert len(rows) == 8 and len(totals) == 2
        json.dumps(data, allow_nan=False)
        for s, g in enumerate(data["groups"]):
            assert g["series"][-1]["base"]["terms"] == []
            assert g["frames"][1][-1]["p"] == []
            assert totals[s]["neither"] == totals[s]["unmatched"] == 1
            assert totals[s]["common"] == 2
            assert rows[g["peak"] + s * 4]["peak"]
            for first_raw, display in zip(a.raw["pair", s], g["frames"][0], strict=True):
                recovered = np.zeros_like(first_raw)
                for j, area, load in display["active"]:
                    recovered[g["ids"][j] - 1] = [area, load]
                np.testing.assert_array_equal(recovered, first_raw)
        changed = next(r for r in all_rows["projections"] if "stiffness_MPa" in r)
        with pytest.raises(ValueError, match="寄与|三項"):
            view["values"](dict(changed, stiffness_MPa=changed["stiffness_MPa"] + 0.1))
        with pytest.raises(ValueError, match="重複"):
            view["unpack"](a, b, dict(all_rows, projections=2 * all_rows["projections"]))
        with pytest.raises(ValueError, match="過不足"):
            view["unpack"](a, b, dict(all_rows, poses=all_rows["poses"][:-1]))
    b.raw["pair", 1][-1, 0, 0] += 0.001
    with pytest.raises(ValueError, match="一致しません"):
        rank["series"](a, b, axis, [4, 8], all_poses=True)


@pytest.mark.skipif(not shutil.which("c++"), reason="C++17 が必要です")
@pytest.mark.parametrize("order", [2, 4, 8])
@pytest.mark.parametrize("paired", [False, True])
def test_streamed_surface_forces_agree_with_explicit_projections(order, paired):
    d = api["coupon"](45, order, False)
    (a, _), (b, _) = d.contacts["pair"]
    a, b = (q.reshape(-1, 4) - 1 for q in (a, b))
    if not paired:
        b = np.concatenate([b[:, [0, 1, 2]], b[:, [0, 2, 3]]])
    for step in range(1, len(d.times)):
        x0 = at_step(d, 45, step - 1)
        x = at_step(d, 45, step)
        # 別々の点での増分と法線の回転を含める。
        x0 = x0 + np.random.default_rng(4234 + step).normal(0, 0.001, x.shape)
        extra = (api["MU"], api["VREG"], api["COEFFICIENT"], 1.2, order)
        args = x, x - x0, a, b, *extra
        (p, q), f, n, e = api["integrate"](*args, paired=paired)
        (u, v), g, m, r = api["stream"](*args, paired=paired)
        assert n == m and max(r, e) < 1.0e-10
        np.testing.assert_allclose(p, u, rtol=1e-11, atol=2e-12)
        if paired:
            np.testing.assert_allclose(q, v, rtol=1e-11, atol=2e-12)
        else:
            assert v is None and q is None
        np.testing.assert_allclose(f, g, rtol=1e-11, atol=2e-12)
        np.testing.assert_allclose(g.sum(0), 0, atol=1e-12)
    with pytest.raises(ValueError, match="対応"):
        api["stream"](x, x - x0, a - len(x), b, *extra, paired=paired)
    with pytest.raises(ValueError, match="対応"):
        api["stream"](x, x - x0, a, b, *extra[:-1], 7, paired=paired)
    z = x.copy()
    z[0, 1] = np.nan
    with pytest.raises(ValueError, match="対応"):
        api["stream"](z, x - x0, a, b, *extra, paired=paired)


def test_registered_subdivision_preserves_parent_rows_and_shared_corners():
    from fingersim.fem.pip.edge_spacing import registered_faces

    cases = plan("paired_margin")

    def faces(c):
        d = make_pip(c)
        ref = np.concatenate([part[0] for part in d.pieces.values()])
        return {
            (k, i): ref[f.reshape(-1, f.shape[-1]) - 1] for k, ts in d.contacts.items() for i, (f, _) in enumerate(ts)
        }

    before, after = map(faces, list(cases.values())[:2])
    for (key, side), new in after.items():
        old = before[key, side]
        index = registered_faces(key, side, old, new, 1, 2, 0)
        assert len(index) == len(new)
        mult = np.bincount(index)
        assert len(mult) == len(old)
        if len(old) == len(new):
            np.testing.assert_array_equal(mult, 1)
        elif key == "fds_p2":
            assert mult[0] == 2 and mult[6 * 53 - 1] == mult[6 * 53] == 16 and mult[-1] == 2
        elif key == "fds_radial_fdp":
            assert mult[0] == 2 and mult[-1] == 16
        else:
            assert mult[0] == 16 and mult[-1] == 2
        new = new.copy()
        new[0, :, 0] += 1e-5
        with pytest.raises(ValueError, match="一致|変化"):
            registered_faces(key, side, old, new, 1, 2, 0)
    with pytest.raises(ValueError, match="隣接"):
        registered_faces(key, side, old, new, 1, 4, 0)


def test_rebinning_p95_preserves_load_and_area_and_handles_lost_contact():
    tool = runpy.run_path(str(tools / "check-pip-paired-rank.py"))
    old = np.array([[1.0, 1.0], [1.0, 0.8]])
    fine = np.array([[0.5, 0.1], [0.5, 0.9], [0.25, 0.3], [0.75, 0.5]])
    index = np.repeat([0, 1], 2)
    r = tool["regroup"](old, fine, index)
    assert r["first_p95_MPa"] == r["regrouped_p95_MPa"] == 1
    assert r["second_p95_MPa"] == pytest.approx(1.8)
    assert r["first_normal_N"] == pytest.approx(r["second_normal_N"])
    assert r["first_area_mm2"] == r["second_area_mm2"] == 2
    assert r["partition_MPa"] == pytest.approx(0.8)
    assert r["fixed_parent_MPa"] == 0 and not r["switched"]
    assert r["second_face"] == 2 and r["parent_of_second_face"] == 1
    lost = tool["regroup"](old, np.zeros_like(fine), index)
    assert lost["second_face"] is None and lost["switched"] is None
    assert np.isnan(lost["second_p95_MPa"]) and np.isnan(lost["partition_MPa"])
    new = fine.copy()
    new[:2] = 0
    change = tool["regroup"](old, new, index)
    assert change["switched"] and change["tracked_load_contribution_MPa"] is None
    assert change["signed_change_MPa"] == pytest.approx(change["fixed_parent_MPa"] + change["partition_MPa"])
    with pytest.raises(ValueError, match="子面"):
        tool["regroup"](old, fine, np.zeros_like(index))


def test_increment_reuses_actual_endpoints_with_same_branch_and_physical_time():
    rank = runpy.run_path(str(tools / "check-pip-paired-rank.py"))

    def state(step):
        s = rank["Surface"].__new__(rank["Surface"])
        c = s.case = replace(plan("precision_controls")["volar_precision_two"], increment=step)
        s.times = c.times[c.preload :]
        q = c.angles[c.preload :]
        top = q.argmax()
        s.poses = tuple(("f" if i <= top else "e") + f"{v:g}" for i, v in enumerate(q))
        idx = np.arange(len(s.times))
        s.raw = {"x": idx[:, None]}
        s.points = {"x": (idx + 5, np.array([0]))}
        return s

    coarse, medium, fine = map(state, [2, 1, 0.5])
    for a, b in ((coarse, medium), (medium, fine), (coarse, fine)):
        x = rank["matched_steps"](a, b)
        assert x.poses == a.poses and x.poses != b.poses
        j = [b.poses.index(k) for k in a.poses]
        assert np.array_equal(x.raw["x"][:, 0], j)
        assert np.array_equal(x.points["x"][0], np.array(j) + 5)
        assert np.allclose(x.times, a.times, rtol=0, atol=2e-12)
        assert x.raw["x"][a.poses.index("f15"), 0] != x.raw["x"][a.poses.index("e15"), 0]
    with pytest.raises(ValueError, match="粗い刻み"):
        rank["matched_steps"](fine, medium)
    fine.times = fine.times.copy()
    fine.times[7] += 0.0001
    with pytest.raises(ValueError, match="物理時刻"):
        rank["matched_steps"](coarse, fine)
