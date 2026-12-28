"""中央索付着部の履歴と表示の照合。"""

import csv
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem import worker

viewer = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "render-pip-rim-path.py"))
audit = viewer["audit"]


def site(k=7):
    return dict(element=k, reference_mm=[1, 2, 0], current_mm=[4, 3, 2], local=[1, -1, 1], J=1.0, shear_MPa=2.0)


def test_shared_corner_is_not_a_new_material_point():
    a, b = site(), site(8)
    test = audit["compare_sites"]
    assert test(a, a)["kind"] == "fixed"
    assert test(a, b)["kind"] == "other_side"
    b["current_mm"][-1] += 0.01
    with pytest.raises(ValueError, match="共有点"):
        test(a, b)
    b["reference_mm"][0] -= 1
    assert test(a, b)["kind"] == "moved"
    b["reference_mm"][2] = np.nan
    with pytest.raises(ValueError):
        test(a, b)


def row():
    return dict(
        step=2,
        angle_deg=85.0,
        envelope_lower_MPa=2.0,
        envelope_upper_MPa=2.00004,
        fixed_shear_MPa=2.0,
        bond_min_lower_J=0.64,
        envelope_force_residual_N=1.0e-11,
        fixed_min_stretch=1.0,
        envelope_support_mean_shear_MPa=0.04,
        iterations=14,
        envelope_element=7,
        fixed_element=7,
    )


def checked(r):
    stamp = dict(maximum=site(), fixed=site(), step=2, shape=dict(stretches=[1.0, 1.0, 1.0]))
    return audit["validate"](r, stamp, 2, SimpleNamespace(angles=[0, 0, 85]), 14, site())


@pytest.mark.parametrize(
    "key,bad",
    [
        ("angle_deg", 84.9),
        ("iterations", 15),
        ("fixed_element", 9),
        ("envelope_element", 9),
        ("envelope_force_residual_N", 1e-9),
        ("fixed_shear_MPa", 1.8),
        ("bond_min_lower_J", 0.0),
        ("envelope_upper_MPa", 2.00011),
        ("fixed_min_stretch", 1.01),
        ("envelope_lower_MPa", float("nan")),
    ],
)
def test_each_frame_keeps_the_witness_and_tolerances(key, bad):
    assert checked(row())["kind"] == "fixed"
    with pytest.raises(ValueError):
        checked(row() | {key: bad})


def material():
    state = dict(
        element=7,
        own=True,
        cell=[0, 0, 0],
        F=np.eye(3).tolist(),
        axis=[1, 0, 0],
        stress_MPa=[[1, 2, 0], [2, 1, 0], [0, 0, 1]],
        J=1.0,
        length=1.0,
        shear_MPa=2.0,
        stretches=[1.0, 1.0, 1.0],
    )
    return dict(point=[0, 0, 0], witness=site(), sides=[state], faces=[])


def test_tractions_have_consistent_units_and_order():
    check = viewer["group"]
    m = material()
    a = m["sides"][0]
    m["sides"].append(a | dict(cell=[1, 0, 0], element=8, own=False))
    with pytest.raises(ValueError, match="共有面"):
        check(m, 7, 2.0)
    q = dict(area_mm2=0.02, net_N=0.05, unsigned_N=0.1, mean_MPa=5, rms_MPa=6, tangent_error=0.0)
    f = dict(
        first=7,
        second=8,
        axis=0,
        shear_change_MPa=0.0,
        traction_jump_MPa=0.0,
        normal_change_MPa=0.0,
        tangential_jump_MPa=0.0,
        quadrature=[q],
    )
    m["faces"] = [f]
    assert len(check(m, 7, 2.0)["faces"]) == 1
    for key, v in [("net_N", 0.11), ("rms_MPa", 4), ("unsigned_N", 0.06), ("tangent_error", 3e-8)]:
        with pytest.raises(ValueError):
            check(m | dict(faces=[f | dict(quadrature=[q | {key: v}])]), 7, 2.0)
    a["stress_MPa"][0][1] = 1.9
    with pytest.raises(ValueError):
        check(m, 7, 2.0)


def test_viewer_checks_source_and_bonded_search_range(tmp_path):
    geom = dict(roof=np.zeros((3, 2, 3)).tolist(), wall=np.zeros((4, 3, 3)).tolist())
    f = checked(row())
    frame = dict(maximum=material(), fixed=material(), **geom, **f)
    (tmp_path / "field.json").write_text(json.dumps(dict(reference=geom, frames=[frame])))
    for name in ("series", "faces", "sides"):
        with (tmp_path / (name + ".csv")).open("w") as out:
            w = csv.DictWriter(out, fieldnames=list(f))
            w.writeheader()
            if name == "series":
                w.writerow(f)
    config = dict(
        configuration=dict(settings=dict(tip=5, tip_depth=6)),
        source="init",
        material="plain",
        rules=["gauss2", "gauss4"],
        partition=dict(ratio=0.4),
        begin="turn",
    )
    meta = dict(
        diagnostic_only=True,
        configuration=config,
        source="source",
        peak=2,
        indices=[2],
        cycle=False,
        predictions={},
        files={p.name: worker.digest(p) for p in tmp_path.iterdir()},
    )
    for n in (0, 2):
        if n:
            config["bonded_columns"] = n
        (tmp_path / "diagnostic.json").write_text(json.dumps(meta))
        assert viewer["load"](tmp_path)["bonded"] == n
    with pytest.raises(ValueError, match="重複"):
        viewer["build"]([tmp_path, tmp_path])
    (tmp_path / "faces.csv").write_text("")
    with pytest.raises(ValueError, match="履歴"):
        viewer["load"](tmp_path)


def test_viewer_never_labels_uncovered_parent_interval_as_corrected():
    item = dict(frames=[dict(step=59), dict(step=60)])
    r = dict(first="59", second="60", tendon_lower_J="0.6", support_lower_J="0.3", violations="", covered="True")
    for k in viewer["cycle"]["TESTS"]:
        r.update({k + "_lower_mm": "0", k + "_upper_mm": "1.e-6", k + "_status": "within"})
    fn = viewer["mark_intervals"]
    fn(item, [r], refined=True)
    assert item["frames"][-1]["interval"]["passed"]
    r.update(
        free_mixed_lower_mm="1.2e-6",
        free_mixed_upper_mm="4.e-6",
        free_mixed_status="exceeded",
        violations="free_mixed_exceeded",
        covered="False",
    )
    fn(item, [r], refined=False)
    assert not item["frames"][-1]["interval"]["passed"]
    with pytest.raises(ValueError, match="未検査"):
        fn(item, [r], refined=True)
    with pytest.raises(ValueError, match="未検査"):
        fn(item, [r | dict(first="58")], refined=False)


def synthetic_contributions():
    factors = viewer["MATERIALS"]
    cube = 2 + np.arange(64).reshape((4, 4, 4)) / 2
    for i in range(4):
        cube[i, i, i] += 10
    frames = []
    records = []
    stations = []
    t = dict(step=0, time=0.4, angle_deg=51.0)
    for j, n in enumerate(factors):
        local = [0.0, 0.5, 1.0]
        pt = dict(J=0.75, stretch=0.9, local=local)
        v = cube[j, j, j]
        frames.append(
            dict(
                step=0,
                angle=51.0,
                maximum_element=j + 5,
                maximum=dict(witness=pt),
                lower_MPa=v,
                upper_MPa=v + 1.0e-6,
                average_MPa=0.1,
            )
        )
        records.append(
            dict(
                **t,
                material=n,
                J=0.75,
                stretch=0.9,
                local_u=0.0,
                local_v=0.5,
                local_w=1.0,
                element=j + 5,
                lower_MPa=v,
                upper_MPa=v + 1.0e-6,
                average_MPa=0.1,
            )
        )
    for i, k, j in np.ndindex(cube.shape):
        stations.append(
            dict(
                **t, motion=factors[i], material=factors[k], station=factors[j], element=j + 5, shear_MPa=cube[i, k, j]
            )
        )
    results = [t | viewer["path"]["common"]["partition"](cube, i, j) for i, j in viewer["CONTRASTS"]]
    summary = t | viewer["cycle"]["response_effects"](
        [r["lower_MPa"] for r in records], [r["upper_MPa"] for r in records]
    )
    return frames, records, stations, results, summary


def test_exchange_recomputes_motion_material_and_shift_from_sixty_four_evaluations():
    values = synthetic_contributions()
    f = viewer["contrast_frame"]
    validated = f(*values)
    assert validated["effects"][2]["change_MPa"] == pytest.approx(31.5)
    assert validated["response"]["joint_MPa"] == pytest.approx(31.5)
    for k, j, key, bad in (
        (1, 3, "local_u", 0.8),
        (2, 1, "station", "plain"),
        (2, 3, "shear_MPa", 1000),
        (2, 0, "step", 1),
        (3, 1, "motion_MPa", 0.5),
        (4, None, "fiber_mean_MPa", 0.0),
    ):
        v = synthetic_contributions()
        row = v[k] if j is None else v[k][j]
        row[key] = bad
        with pytest.raises(ValueError):
            f(*v)


def test_exchange_in_viewer_is_bound_to_the_four_saved_sources(tmp_path):
    frames, records, stations, effects, summary = synthetic_contributions()
    data = []
    histories = {}
    for i, name in enumerate(viewer["MATERIALS"]):
        entry = dict(
            source=f"source{i}", study="study", peak=0, cycle=True, outer=True, frames=[frames[i]], material=name
        )
        data.append(entry)
        histories[name] = dict(
            source=entry["source"],
            configuration=dict(
                material=name,
                source="study",
                bonded_columns=2,
                begin="zero",
                rules=["a", "b"],
                partition=[1, 2],
                outer_edges=True,
                finite_wall=True,
                ridge_wall=True,
            ),
            common_wall=dict(
                finite_ridges=True, tangent_screen=False, transverse_support=True, poses=[dict(step=0)], total=3
            ),
            work_ratios=dict(wall=0.01, cut=0.01, p2=0.01),
        )
    files = {}
    for name, rows in [
        ("bounds", records),
        ("witnesses", stations),
        ("effects", effects),
        ("response", [summary]),
        ("fiber", [dict(x=0)]),
    ]:
        file = tmp_path / (name + ".csv")
        with file.open("w", newline="") as stream:
            w = csv.DictWriter(stream, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        files[file.name] = worker.digest(file)
    meta = dict(diagnostic_only=True, files=files, histories=histories, common_steps=[0])
    header = tmp_path / "diagnostic.json"
    header.write_text(json.dumps(meta))
    join = viewer["attach_exchange"]
    join(data, tmp_path)
    assert data[0]["exchange"]["sources"] == [f"source{i}" for i in range(4)]
    with pytest.raises(ValueError):
        join(data[:-1], tmp_path)
    histories["plain"]["work_ratios"]["wall"] = 0.021
    header.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="全履歴"):
        join(data, tmp_path)
    (tmp_path / "bounds.csv").write_text("changed")
    with pytest.raises(ValueError, match="署名"):
        join(data, tmp_path)


def test_volume_comparison_requires_same_pose_peak_and_nested_bounds():
    frame = dict(
        step=7, angle=25.0, lower_MPa=302.0, minimum_J=0.03, maximum_element=834, maximum=dict(witness=dict(J=0.045))
    )
    row = dict(
        material="fiber",
        step=7,
        angle_deg=25.0,
        peak_MPa=302.0,
        peak_J=0.045,
        min_lower_J=0.03,
        time=0.55,
        minimum_gp_J=0.075,
        minimum_upper_J=0.031,
        cells_lower=1,
        cells_upper=2,
        minimum_element=835,
        peak_element=834,
        peak_depth=0.5,
        peak_s=0.2,
        peak_width=0.4,
    )
    rows = []
    for i, c in enumerate((0.05, 0.1, 0.2)):
        t = dict(row, limit=c, gp_count=i)
        for config in ("initial", "deformed"):
            for key, value in dict(
                mm3=2.0,
                gp_mm3=i * 0.02,
                peak_lower_mm3=0.01,
                peak_upper_mm3=0.01005,
                lower_mm3=0.02 * (i + 1),
                upper_mm3=0.0201 * (i + 1),
                lower_fraction=0.01 * (i + 1),
                upper_fraction=0.01005 * (i + 1),
            ).items():
                t[config + "_" + key] = value
        rows.append(t)
    f = viewer["extent_frame"]
    assert f(rows, frame, "fiber", 0.55)[0]["initial_lower_mm3"] > 0
    assert f(rows, frame, "fiber", 0.55)[0]["gp_count"] == 0
    for k, v in (
        ("material", "matrix"),
        ("step", 6),
        ("limit", 0.15),
        ("angle_deg", 25.5),
        ("peak_element", 835),
        ("initial_lower_mm3", 0.001),
        ("deformed_peak_upper_mm3", 1.0),
        ("initial_upper_fraction", 0.02),
        ("gp_count", 0),
        ("minimum_gp_J", 0.15),
        ("deformed_mm3", 3.0),
        ("peak_J", 0.075),
        ("deformed_lower_mm3", np.nan),
    ):
        with pytest.raises(ValueError):
            f([rows[0], rows[1] | {k: v}, rows[2]], frame, "fiber", 0.55)
    with pytest.raises(ValueError):
        f(rows[:2], frame, "fiber", 0.55)
