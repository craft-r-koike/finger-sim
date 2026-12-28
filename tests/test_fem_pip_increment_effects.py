"""同一の直前状態での多方向分割と再積分の対照。"""

from __future__ import annotations

import argparse
import itertools
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem import worker
from fingersim.fem.pip import surface_transfer

api = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-increment-effects.py"))


def wall(p=3.0, q=5.0, a=1.0, b=2.0):
    return np.array([[s, s * t, 0.0, 0.0, s * t * t, 0.0, 0.0] for t, s in ((p, a), (q, b))])


@pytest.mark.parametrize(
    ("scales", "joint", "count"),
    [([1], False, 13), ([2], False, 13), ([1, 2], False, 26), ([1], True, 24), ([1, 2], True, 48)],
)
def test_common_state_design(scales, joint, count):
    d = list(api["design"](scales, joint))
    assert len(d) == len(set(d)) == count
    assert all(x[-1] in scales and (x.count(8) <= 1) for x in d)
    assert sum(1 for k in d if max(k) <= 2) == (16 if joint else 5) * len(scales)


@pytest.mark.parametrize("n", [2, 4, 5])
def test_paths_fractional_interactions_and_signs(n):
    points = {}
    for k in itertools.product(range(2), repeat=n):
        t = 20 + sum(k) + 8 * k[0] * k[1] - 4 * k[1] + 5 * np.prod(k)
        points[k] = wall(1, t, a=1 + k[-1], b=2 + k[0])
    names = api["AXES"][:n]
    rows = list(api["path_decomposition"](points, names))
    assert len(rows) == n
    assert [r["mean_MPa"] for r in rows] == pytest.approx([5 + 5 / n] + [1 + 5 / n] * (n - 1))
    for row in rows:
        assert row["changes"] == 0 and row["edges"] == row["shared"] == 2 ** (n - 1)
        assert row["selection_part_MPa"] == pytest.approx(0)
        assert sum(row[k] for k in api["PARTS"]) == pytest.approx(row["mean_MPa"])
    assert rows[1]["min_MPa"] < 0 < rows[1]["max_MPa"]
    del points[(1,) * n]
    with pytest.raises(ValueError, match="全組合せ"):
        list(api["path_decomposition"](points, names))


def test_lifted_face_is_not_counted_as_zero():
    points = {(0, 0): wall(), (0, 1): wall(3, 6), (1, 0): wall(7, 5, b=0), (1, 1): wall(8, 6, b=0)}
    a, b = api["path_decomposition"](points, ("first", "second"))
    assert a["shared"] == 0 and a["changes"] == 2 and a["mean_MPa"] == pytest.approx(2.0)
    assert "selection_part_MPa" not in a and b["selection_part_MPa"] == pytest.approx(0.0)
    points[(0, 1)] = wall(a=0, b=0)
    with pytest.raises(ValueError, match="非接触"):
        list(api["path_decomposition"](points, ("first", "second")))


def synthetic_rows(info, params, t):
    rows = []
    for rule, zone in itertools.product((4, 8), ("all", "rank", "fixed")):
        s, F = t[:, :2].sum(0) if zone == "all" else t[0 if zone == "fixed" else 1, :2]
        row = dict(
            trial=info["trial"],
            case=info["parent"],
            sha=info["source"],
            source="increment",
            pose="e73",
            index=15,
            order=rule,
            solver_face=2,
            face=1 if zone == "fixed" else 2,
            integrated_face=2,
            zone=zone,
            contact="fdp_a3",
            solver_p95_MPa=t[1, 1] / t[1, 0],
            active_area_mm2=s,
            normal_N=F,
            pressure_MPa=F / s,
            primary_MPa=F / s,
            secondary_MPa=F / s,
            primary_abs_diff_MPa=0.0,
            secondary_abs_diff_MPa=0.0,
        )
        row.update({("solver_order" if k == "order" else k): v for k, v in params.items()})
        for side in surface_transfer.SIDES:
            for k, value in zip(surface_transfer.COLUMNS, (s, F, F, 0.0, 0.0, 0.0, 0.0, 0.0), strict=True):
                row["mapped_" + side + "_" + k] = value
        rows.append(row)
    return rows


def save(q, name, h):
    (q / name).write_text(json.dumps(h))


def fixture(root, joint=False):
    q = root / "check"
    q.mkdir()
    rows = []
    items = {}
    for i, params in enumerate(api["design"]([1], joint)):
        name = f"case{i}"
        w = root / name
        w.mkdir()
        t = wall(q=6.0 + 0.07 * sum(params))
        h = dict(
            input="a",
            parent="key",
            xplt="z",
            steps=[15],
            cycle=False,
            ff=params[:3],
            af=[params[3], 1, 1],
            anchor="all",
            scale=params[4],
            order=4,
        )
        save(w, "input.json", h)
        np.savez(w / "contact.npz", fdp_a3=t[None])
        for f in ("motion.npy", "history.csv", "pairs.csv"):
            (w / f).write_bytes(b"x")
        save(
            w,
            "audit.json",
            dict(
                cycle=False,
                checks_ok=True,
                violations=[],
                hashes={f: worker.digest(w / f) for f in api["audit"]["hashes"]},
            ),
        )
        setup = api["audit"]["parameters"](h)
        items[name] = dict(
            parent="key",
            trial=name,
            source=worker.digest(w / "audit.json"),
            xplt="z",
            states=1,
            cycle=False,
            min_lower_J=0.99,
            worst_gap_ratio=0.03,
            accepted=True,
            failures="",
            **setup,
        )
        rows.extend(synthetic_rows(items[name], setup, t))
    api["audit"]["write"](q / "surface.csv", rows)
    obj = dict(
        parent="key",
        xplt="z",
        samples=[["fdp_a3", "e73"]],
        fixed_faces=[1],
        fixed_reference_mm=[[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]],
        rows=len(rows),
        diagnostic_only=True,
        transfer=True,
        all_faces=True,
        increments=items,
        trials={k: r["source"] for k, r in items.items()},
        files={"surface.csv": worker.digest(q / "surface.csv")},
    )
    save(q, "diagnostic.json", obj)
    return argparse.Namespace(surfaces=[q], coupled=root, out=root / "out", joint=joint, loop=[])


@pytest.mark.parametrize("joint", [False, True])
def test_single_step_report(tmp_path, joint):
    opts = fixture(tmp_path, joint)
    api["run"](opts)
    meta = json.loads((opts.out / "diagnostic.json").read_text())
    assert meta["diagnostic_only"] is True
    assert meta["rows"]["increments"] == (24 if joint else 13)
    assert meta["rows"]["effects"] == (44 if joint else 16)
    assert meta["rows"].get("paths", 0) == (4 if joint else 0)
    assert all(worker.digest(opts.out / k) == v for k, v in meta["files"].items())
    c = api["audit"]["records"](opts.out / "increments.csv")[0]
    assert float(c["fixed1_q4_pressure_MPa"]) == 3
    assert float(c["rank_q8_mapped_primary_abs_diff_MPa"]) == 0


@pytest.mark.parametrize(
    "fault",
    [
        "gap",
        "J",
        "diagnostic",
        "motion",
        "contact",
        "cycle",
        "steps",
        "source",
        "mix",
        "missing",
        "stale",
        "axis",
        "area",
        "rank",
        "mapped",
        "unknown",
        "duplicate",
        "extra",
        "fixed",
    ],
)
def test_no_mixed_cases(tmp_path, fault):
    opts = fixture(tmp_path)
    q = opts.surfaces[0]
    h = json.loads((q / "diagnostic.json").read_text())
    first = h["increments"]["case0"]
    if fault == "gap":
        first["worst_gap_ratio"] = 1.00001
    elif fault == "J":
        first["min_lower_J"] = 0.0
    elif fault == "diagnostic":
        h["diagnostic_only"] = False
    elif fault in ("motion", "contact"):
        (tmp_path / "case0" / ("motion.npy" if fault == "motion" else "contact.npz")).write_bytes(b"y")
    elif fault == "cycle":
        first["cycle"] = True
    elif fault == "steps":
        first["states"] = 2
    elif fault == "mix":
        h["xplt"] = "y"
    elif fault == "source":
        first["source"] = h["trials"]["case0"] = "q"
    elif fault == "stale":
        h["files"]["surface.csv"] = ""
    elif fault == "extra":
        opts.joint = True
    elif fault == "axis":
        first["curved"] = "fdp"
    else:
        path = q / "surface.csv"
        d = api["audit"]["records"](path)
        path.unlink()
        if fault == "missing":
            d.pop(-2)
        elif fault == "area":
            d[0]["active_area_mm2"] = "7"
        elif fault == "mapped":
            d[1]["mapped_primary_tissue_N"] = "80"
        elif fault == "rank":
            d[1]["solver_face"] = "1"
        elif fault == "unknown":
            d[1]["pose"] = "f73"
        elif fault == "duplicate":
            d.append(d[2])
        elif fault == "fixed":
            d[2]["face"] = "2"
        api["audit"]["write"](path, d)
        h["files"]["surface.csv"] = worker.digest(path)
        h["rows"] = len(d)
    save(q, "diagnostic.json", h)
    with pytest.raises(ValueError):
        api["run"](opts)
    assert not opts.out.exists()


@pytest.mark.parametrize("joint", [False, True])
def test_offline_view_includes_only_measured_tables(tmp_path, joint):
    opts = fixture(tmp_path, joint)
    opts.view = True
    api["run"](opts)
    raw = (opts.out / "index.html").read_text()
    meta = json.loads((opts.out / "diagnostic.json").read_text())
    assert worker.digest(opts.out / "index.html") == meta["files"]["index.html"]
    data = json.loads(raw.split('id="data">')[1].split("</script>")[0])
    assert data["context"] == meta["context"]
    assert len(data["increments"]) == meta["rows"]["increments"]
    assert ("paths" in data) == joint
    assert ('href="paths.csv"' in raw) == joint
    assert 'href="history.csv"' not in raw
    assert not any(v in raw for v in ("/*logic*/", "/*data*/", "/*style*/", "<!--exports-->"))


def test_invalid_label_and_markup():
    with pytest.raises(ValueError, match="整数角度"):
        api["render"]({}, [1], dict(poses=["e73", "f<0"]))
    html = api["render"](dict(increments=[dict(trial="</script><a>")]), [1], dict(poses=["e73"]))
    assert "</script><a>" not in html
