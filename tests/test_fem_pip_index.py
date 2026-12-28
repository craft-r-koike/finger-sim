"""P02 の合否を変えずに複数の全体試験を一画面に収録する。"""

from __future__ import annotations

import csv
import json
import runpy
from pathlib import Path

import pytest

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "render-pip-index.py"))


def record():
    return dict(
        errors=[None, -0.125, 0.125],
        peak=1,
        first_value=1.0,
        second_value=1.125,
        group="pressure",
        reference_peak=1.125,
        max_abs=0.125,
        limit=0.05 * 1.125,
        relative=0.125 / 1.125,
        ok=False,
        defined=True,
        unmatched=1,
        branch="flexion",
        angle_deg=90,
    )


points = [[0, 0], [0, 90], [1, 0]]


def make(root, key, change=None):
    f = root / key
    f.mkdir()
    p = dict(
        test="P02", suite=key, format=1, inputs=[], names={}, pairs=[], sweeps=[], full_convergence=False, m2_ok=False
    )
    fields = "id variant name status".split()
    with (f / "trials.csv").open("w", newline="") as out:
        w = csv.DictWriter(out, fields)
        w.writeheader()
        for i, k in enumerate(("a", "b")):
            name = f"試験{i}"
            w.writerow(dict(id=k, variant="flexors", name=name, status="completed"))
            p["names"][k] = name
            p["inputs"].append(
                dict(
                    row=dict(
                        id=k,
                        status="completed",
                        input_sha256=k * 64,
                        nodes=42,
                        process_s=1.0,
                        peak_rss_bytes=123,
                        threads=2,
                    ),
                    case=dict(variant="flexors", solid_layers=2, level=0),
                )
            )
    p["pairs"].append(
        dict(
            first="a",
            second="b",
            axis="penalty",
            inputs_accepted=True,
            ok=False,
            points=points,
            diagnostic_only=True,
            curves=dict(fdp_a3_p95_MPa=record()),
        )
    )
    if change:
        change(p)
    (f / "p02.json").write_text(json.dumps(p))
    (f / "pip.html").write_text("<p>pip</p>")
    (f / "differences.csv").write_text("data")
    return f


def test_index_renders_unique_trials_and_local_links(tmp_path):
    a, b = [make(tmp_path, t) for t in ("a", "b")]
    f = tmp_path / "index.html"
    d = api["render"](f, [("a</script>", a), ("b", b)], [("全体", "表示", "詳細", b / "pip.html")])
    assert len(d["studies"]) == 2 and len(d["trials"]) == 2
    assert d["studies"][0]["pairs"][0]["pressure"]["fdp_a3"]["peak"] == 1
    assert d["guides"][0]["url"] == "b/pip.html"
    html = f.read_text()
    assert "a</script>" not in html and "a\\u003c/script>" in html and "/*DATA*/" not in html
    with pytest.raises(ValueError):
        api["link"](a, b / "pip.html")
    with pytest.raises(FileExistsError):
        api["render"](f, [("a", a)], [])


@pytest.mark.parametrize(
    "bad",
    [
        {"limit": 1.0},
        {"relative": 0.1},
        {"reference_peak": 1.0},
        {"angle_deg": 0},
        {"first_value": 1.125},
        {"ok": True},
        {"defined": False, "unmatched": 0},
        {"errors": [None] * 3},
        {"errors": [0.0]},
        {"errors": [float("nan")] * 3},
    ],
)
def test_wrong_grade_or_peak_is_not_published(bad):
    with pytest.raises(ValueError):
        api["pressure"]({**record(), **bad}, points)


def test_absence_is_not_assigned_zero():
    assert api["pressure"](dict(group="pressure", ok=True, defined=False, unmatched=0), points) is None
    assert api["pressure"](dict(group="pressure", ok=False, defined=False, unmatched=2), points) is None


def test_conflicting_results_are_rejected(tmp_path):
    a = make(tmp_path, "a")
    b = make(tmp_path, "b", lambda d: d["inputs"][0]["row"].update(input_sha256="c" * 64))
    with pytest.raises(ValueError, match="保存結果"):
        api["render"](tmp_path / "index.html", [("a", a), ("b", b)], [])
    with pytest.raises(ValueError, match="試験群"):
        api["render"](tmp_path / "index.html", [("a", a), ("a", a)], [])
    c = make(tmp_path, "c", lambda d: d["pairs"][0].update(inputs_accepted=False))
    with pytest.raises(ValueError, match="棄却"):
        api["study"](tmp_path, c, "c")


def test_sweeps_keep_the_comparison_failure_separate_from_an_exceeded_limit():
    inputs = {k: {"status": "completed"} for k in "abc"}
    row = dict(axis="level", ids=list(inputs), ok=False)
    assert api["sweep"](dict(row, reason="比較点が不足"), inputs)["violations"] is None
    failed = api["sweep"](dict(row, violations=["pressure"]), inputs)
    assert not failed["ok"] and failed["reason"] is None
    assert api["sweep"](dict(row, ok=True, violations=[]), inputs)["ok"]
    for extra in (
        {},
        {"reason": "   "},
        {"reason": "不足", "ok": True},
        {"violations": ["force"], "ok": True},
        {"violations": [], "ids": ["a", "b", "b"]},
        {"reason": "不足", "violations": []},
    ):
        with pytest.raises(ValueError):
            api["sweep"](row | extra, inputs)
    inputs["b"]["status"] = "rejected"
    assert api["sweep"](dict(row, violations=[]), inputs)["reason"]
    with pytest.raises(ValueError):
        api["sweep"](dict(row, violations=[], ok=True), inputs)


def test_index_tables_only_preserves_every_pair_and_check(tmp_path):
    a = make(tmp_path, "a")
    full = api["render"](tmp_path / "full.html", [("a", a)], [])
    (a / "pip.html").unlink()
    slim = api["render"](tmp_path / "tables.html", [("a", a)], [], tables_only=True)
    assert full["studies"][0]["links"].pop("pip.html") == "a/pip.html"
    assert full == slim
    assert set(slim["studies"][0]["links"]) == {"p02.json", "trials.csv", "differences.csv"}
    (a / "trials.csv").unlink()
    with pytest.raises(FileNotFoundError):
        api["render"](tmp_path / "bad.html", [("a", a)], [], tables_only=True)


def test_verify_saved_signals_including_unmatched_contact_and_peak():
    curve = api["pressure"](record() | {"first_area_mm2": 2.0, "second_normal_N": 0.2}, points)
    pair = dict(first="a", second="b", points=points, pressure={"fdp_a3": curve})

    def history(values):
        return dict(rows={api["pose_key"](*p): {"fdp_a3": v} for p, v in zip(points, values, strict=True)})

    sig = dict(
        a=history([(None, 0, 0), (1.0, 0.4, 2.0), (1.125, 0.4, 2.0)]),
        b=history([(1.0, 0.7, 2.0), (1.125, 0.2, 2.0), (1.0, 0.4, 2.0)]),
    )
    api["verify_series"](pair, sig)
    for row, pt, wrong in [
        ("a", "0:0", (1.0, 0.4, 2.0)),
        ("b", "0:0", (None, 0.0, 0.0)),
        ("a", "0:180", (1.0, 0.4, 2.1)),
        ("b", "0:180", (1.125, 0.21, 2.0)),
        ("a", "1:0", (1.124, 0.4, 2.0)),
    ]:
        src = sig[row]["rows"][pt]
        old = src["fdp_a3"]
        src["fdp_a3"] = wrong
        with pytest.raises(ValueError):
            api["verify_series"](pair, sig)
        src["fdp_a3"] = old


@pytest.mark.parametrize("invalid", ["", "hash", "missing", "phase", "contact", "load", "nan", "angle"])
def test_series_rejects_untraceable_or_inconsistent_poses(tmp_path, invalid):
    case = dict(variant="flexors", level=0, solid_layers=2, increment=1)
    c = api["PipCase"](**case)
    (tmp_path / "case.json").write_text(json.dumps(dict(case=case, input_sha256="x")))
    (tmp_path / "worker.json").write_text(json.dumps(dict(returncode=0, files={"solve.xplt": "y"})))
    trial = dict(id=c.key, status="completed", sha256="x", output="z" if invalid == "hash" else "y")
    (tmp_path / "results").mkdir()
    with (tmp_path / "results" / "series.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("mandatory phase angle_deg fdp_a3_p95_MPa fdp_a3_normal_N fdp_a3_area_mm2".split())
        for i, angle in enumerate(c.angles):
            phase = 1 + int(i > c.angles.argmax())
            if i == c.preload + 1:
                w.writerow([0, 1, 0.25, "", "", ""])
                if invalid == "missing":
                    continue
                w.writerow(
                    [
                        1,
                        2 if invalid == "phase" else phase,
                        0.75 if invalid == "angle" else angle,
                        "nan" if invalid == "contact" else 0.2,
                        "nan" if invalid == "nan" else 0.1,
                        0.5,
                    ]
                )
            else:
                w.writerow([1, phase, angle, "nan", 0.1 if invalid == "load" else 0, 0])
    args = tmp_path, trial, {"fdp_a3"}
    if invalid:
        with pytest.raises(ValueError):
            api["read_signals"](*args)
    else:
        z = api["read_signals"](*args)
        assert len(z["rows"]) == 181
        assert z["rows"]["0:2"]["fdp_a3"] == (0.2, 0.1, 0.5)
        assert z["rows"]["1:2"]["fdp_a3"] == (None, 0, 0)
        assert len(z["source"]) == 64


def test_portable_archive_rechecks_static_and_dynamic_links(tmp_path):
    import hashlib
    import zipfile

    bundle = runpy.run_path(str(Path(__file__).parents[1] / "tools/pack-pip-index.py"))
    page = tmp_path / "compact.html"
    dest = tmp_path / "archive.zip"
    nested = tmp_path / "scene 1"
    nested.mkdir()
    data = {"studies": [{"links": {"trials.csv": "trials.csv"}}], "guides": [{"url": "scene%201/index.html"}]}
    page.write_text(bundle["PAGE"] + json.dumps(data) + "</script>")
    (nested / "index.html").write_text(
        '<a href="https://example.org/"></a><script src="data.js"></script>'
        '<a href="out.csv#row"></a><a href="#x"></a><script>const link = \'<a href="stale.csv">\';</script>'
    )
    (nested / "out.csv").write_text("角度")
    (nested / "data.js").write_text("const x = 42;")
    (tmp_path / "trials.csv").write_text("test")
    (tmp_path / "private.json").write_text("private")
    assert bundle["pack"](page, dest) == 7
    with zipfile.ZipFile(dest) as z:
        files = z.read("PIP-M2/SHA256SUMS").decode().splitlines()
        digests = {k: v for v, k in (row.split("  ", 1) for row in files)}
        assert set(digests) == {
            "index.html",
            "trials.csv",
            "START-HERE.txt",
            "scene 1/index.html",
            "scene 1/data.js",
            "scene 1/out.csv",
        }
        for k, v in digests.items():
            assert hashlib.sha256(z.read("PIP-M2/" + k)).hexdigest() == v
    with pytest.raises(FileExistsError):
        bundle["pack"](page, dest)
    (nested / "data.js").unlink()
    with pytest.raises(FileNotFoundError):
        bundle["documents"](page)
    (nested / "data.js").symlink_to(tmp_path / "private.json")
    with pytest.raises(ValueError, match="別の場所"):
        bundle["documents"](page)


@pytest.mark.parametrize(
    "url", ["%2e%2e/x.csv", "/x.csv", r"..\x.csv", "//example.org/", "https://example.org/a.js", "file:///x.csv"]
)
def test_viewer_archive_rejects_nonlocal_dependencies(tmp_path, url):
    bundle = runpy.run_path(str(Path(__file__).parents[1] / "tools/pack-pip-index.py"))
    with pytest.raises(ValueError, match="相対参照"):
        bundle["resolve"](tmp_path, tmp_path, url)


def test_pressure_parts_uses_same_units_and_signs_as_csv():
    """Check actual standalone index JS against the independent Python export."""
    import shutil
    import subprocess

    from fingersim.fem.pip.pressure import mean_pressure_effects

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to run the embedded calculator")
    script = (Path(__file__).resolve().parents[1] / "tools/pip-diagnostics/overview.js").read_text()
    fn = script[script.index("function pressureParts(") : script.index("function showTerms(")]
    samples = [
        [[0.7, 0.9, 2.0], [0.5, 0.7, 2.3]],  # signed change
        [[0.5, 0.7, 2.3], [0.7, 0.9, 2.0]],
        [[1.0, 1.0, 0.5], [1.0, 2.0, 1.0]],  # same mean, different area
        [[1.0, 1.0, 0.5], [1.0 + 2e-16, 20.0, 0.01]],  # close to roundoff
        [[0.0, 1.0, 1.0], [0.2, 1.0, 3.0]],
        [[1.0, 1.0, 0.5], [0.2, None, 0.3]],
        [[1.0, 1.0, 0.5], [0.2, 1.0, 0.0]],
    ]
    result = json.loads(
        subprocess.check_output(
            [node, "-e", fn + "console.log(JSON.stringify(" + json.dumps(samples) + ".map(x=>pressureParts(...x))))"],
            text=True,
        )
    )
    for pair, item in zip(samples, result, strict=True):
        if any(v is None for row in pair for v in row):
            assert item is None
            continue
        expect = mean_pressure_effects(
            {
                f"{side}_{field}": val
                for side, row in zip(("first", "second"), pair, strict=True)
                for field, val in zip(("p95_MPa", "normal_N", "area_mm2"), row, strict=True)
            }
        )
        if not expect:
            assert item is None
            continue
        assert item["change"] == pair[1][0] - pair[0][0]
        assert item["ratio"] == pytest.approx([expect["factor_first"], expect["factor_second"]])
        assert item["terms"] == pytest.approx(
            [expect[term + "_effect_MPa"] for term in ("normal", "total_area", "distribution")], abs=1e-14
        )
        assert sum(item["terms"]) == pytest.approx(item["change"], abs=1e-14)


def trace_trial():
    return dict(
        output="e" * 64,
        sha256="0" * 64,
        status="completed",
        layers=2,
        level=0,
        model="flexors",
        settings=dict(
            position_correction=True,
            paired_contact=True,
            contact_tangent="full",
            penalty=1.0,
            section_order=4,
            increment=1.0,
        ),
    )


def trace_example():
    return dict(
        trial="two",
        case="parent",
        source="febio",
        layers="2",
        scale="1.0",
        contact="fdp_a3",
        pose="e73",
        index="131",
        sha="e" * 64,
        face="169",
        solver_face="169",
        solver_p95_MPa="1.5",
        order="4",
        zone="rank",
        active_area_mm2="0.02",
        normal_N="0.03",
        pressure_MPa="1.5",
        primary_MPa="-0.25",
        secondary_MPa="0.5",
        primary_abs_diff_MPa="1.75",
        secondary_abs_diff_MPa="1.1",
        jump_MPa="0.75",
    )


def test_surface_dashboard_pairs_both_orders_and_keeps_signed_stress(tmp_path):
    src = tmp_path / "surface.csv"
    row = trace_example()
    trials = {"parent": trace_trial()}
    data = [
        row | dict(zone=z, face=f, order=n)
        for z, f in (("rank", "169"), ("fixed", "169"), ("fixed", "242"))
        for n in ("4", "8")
    ]

    def write(rows):
        with src.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(rows)
        stamp = dict(
            diagnostic_only=True,
            files={src.name: api["digest"](src)},
            samples=[["fdp_a3", "e73"]],
            fixed_faces=[169, 242],
            fixed_reference_mm=[[[x, y, z] for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))] for z in [0, 1]],
            trials={"two": row["sha"]},
            rows=len(rows),
        )
        (tmp_path / "diagnostic.json").write_text(json.dumps(stamp))

    write(data)
    read = api["trace_rows"]
    result = read([tmp_path], None, trials)
    assert [q["zone"] for q in result] == ["rank", "169", "242"]
    assert result[2]["reintegrated"]["primary_MPa"] == -0.25
    with pytest.raises(ValueError, match="重複"):
        read([tmp_path, tmp_path], None, trials)
    src.write_text(src.read_text() + " ")
    with pytest.raises(ValueError, match="出所"):
        read([tmp_path], None, trials)
    write(data)
    other = tmp_path / "other"
    other.mkdir()
    (other / "surface.csv").write_bytes(src.read_bytes())
    stamp = json.loads((tmp_path / "diagnostic.json").read_text())
    stamp["fixed_reference_mm"][0].reverse()
    (other / "diagnostic.json").write_text(json.dumps(stamp))
    with pytest.raises(ValueError, match="基準形状"):
        read([tmp_path, other], None, trials)
    write(data[:-1])
    with pytest.raises(ValueError, match="積分"):
        read([tmp_path], None, trials)
    write([data[0], data[1] | {"face": "242"}, *data[2:]])
    with pytest.raises(ValueError, match="面が異なります"):
        read([tmp_path], None, trials)


@pytest.mark.parametrize(
    "change",
    [
        {"primary_MPa": "nan"},
        {"secondary_MPa": "-1."},
        {"primary_abs_diff_MPa": "1.0"},
        {"normal_N": "0.031"},
        {"solver_face": "242"},
        {"active_area_mm2": "0"},
        {"solver_p95_MPa": "1.6"},
    ],
)
def test_surface_values_require_average_with_the_contact_weights(change):
    with pytest.raises(ValueError, match="照合"):
        api["trace_value"](trace_example() | change)


def test_surface_settings_distinguish_width_refinement_and_stiffness(tmp_path):
    trials = {"parent": trace_trial()}
    trial = trials["parent"]
    root = tmp_path / "two"
    root.mkdir()
    f = root / "input.json"
    log = root / "audit.json"

    def read(scale=1, width=1, **extra):
        f.write_text(
            json.dumps(
                dict(
                    parent="parent",
                    xplt=trial["output"],
                    input=trial["sha256"],
                    order=4,
                    anchor="all",
                    steps=list(range(205)),
                    cycle=True,
                    af=[1] * 3,
                    sf=[1] * 3,
                    ff=[1, width, 1],
                    scale=scale,
                    **extra,
                )
            )
        )
        log.write_text(
            json.dumps(dict(cycle=True, checks_ok=True, violations=[], hashes={"input.json": api["digest"](f)}))
        )
        row = trace_example() | dict(source="coupled", scale=str(scale), sha=api["digest"](log))
        return api["surface_source"](tmp_path, trials, row)

    assert read(2) == ("penalty", 2)
    assert read(width=2) == ("width", 2)
    assert read(width=4, curved="fdp") == ("curved", 4)
    for case in [dict(scale=4, width=4), dict(release=True), dict(width=2, curved="both")]:
        with pytest.raises(ValueError):
            read(**case)
    with pytest.raises(ValueError, match="親試行"):
        api["surface_source"](None, trials, trace_example() | dict(trial="../two"))


@pytest.mark.parametrize("direction", ("FLEXOR", "EXTENSOR"))
def test_motion_recomputed_at_the_same_poses_with_original_p02(direction):
    from copy import deepcopy
    from types import SimpleNamespace

    import numpy as np

    from fingersim.fem.pip import comparison

    names = api[direction]
    rules = comparison.criteria(SimpleNamespace(volar=direction == "FLEXOR", slip_x=False), False)[0]
    points = [[0, 0], [0, 90], [1, 0]]
    # 伸展0°と屈曲0°は別。負の張力と絶対許容値を用いる項目も扱う。
    data = np.asarray([[0, 0.2, 0.25] if k.endswith("_slip_mm") else [0.21, -0.12, 0.0] for k in names])
    fine = data.copy()
    fine[:, 2] += 0.002
    fine[-1, 2] += 0.02

    def signal(values):
        rows = {api["pose_key"](*pt): dict(motion=row.tolist()) for pt, row in zip(points, values.T, strict=True)}
        return dict(rows=rows, names=names, rules={k: rules[k] for k in names})

    curves = {k: comparison.curve(x, y, *rules[k], points) for k, x, y in zip(names, data, fine, strict=True)}
    pair = dict(points=points, observations=curves)
    left, right = signal(data), signal(fine)
    verify = api["motion_record"]
    check = verify(pair, left, right)
    assert set(check) == set(names) and check[names[0]]["peak"] == 2
    assert check[names[0]]["ok"] and not check["holding_N_mm"]["ok"]
    if direction == "EXTENSOR":
        assert check["band_radial_section_z_mm"]["limit"] == 0.1
    with pytest.raises(ValueError, match="基準"):
        verify(pair, left, right | dict(rules={}))
    with pytest.raises(ValueError, match="姿勢"):
        verify(pair | dict(points=points[::-1]), left, right)
    for field, value in (("branch", "flexion"), ("limit", 0.02), ("ok", True), ("max_abs", 0.0)):
        wrong = deepcopy(pair)
        wrong["observations"]["holding_N_mm"][field] = value
        with pytest.raises(ValueError, match="原系列"):
            verify(wrong, left, right)
    other = deepcopy(right)
    other["rows"]["0:180"]["motion"][0] += 0.00001
    with pytest.raises(ValueError, match="原系列"):
        verify(pair, left, other)
    if direction == "FLEXOR":
        other["rows"]["1:0"]["motion"][0] = 0.05
        with pytest.raises(ValueError, match="累積滑走"):
            verify(pair, left, other)
    other["rows"]["1:0"]["motion"][0] = float("nan")
    with pytest.raises(ValueError, match="不正"):
        verify(pair, left, other)
