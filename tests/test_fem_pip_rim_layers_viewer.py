"""平衡時と交換時の応力を取り違えず、試行・表・全組合せを検証する。"""

import csv
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem import worker
from fingersim.fem.pip import pressure_split

viewer = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "render-pip-rim-layers.py"))


def make(contour, *, bad=False):
    prefix = ("fixed", "sampled") if contour else ("coarse", "fine")
    labels = ("reference", "current", "position") if contour else ("shared", "added", "position")
    vals = np.arange(1, 9, dtype=float).reshape(2, 2, 2)
    vals[0, 0, 1] = 0.5
    if bad:
        vals[1, 0, 0] = np.nan
    tag = dict(material="both", angle_deg=85, factor=2, boundary=16, step=57)
    if not contour:
        tag.update(trial="test")
    data = dict(tag, delta_MPa=7.0)
    for i, k in enumerate(prefix):
        data[k + "_peak_MPa"] = vals[i, i, i]
        data[k + "_upper_MPa"] = vals[i, i, i] + 5e-5
        data[k + "_min_lower_J"] = 0.3
    stats = pressure_split.path_statistics(vals, labels)
    data.update(stats["all_terms"])
    if not contour:
        data["available_orders"] = stats["available"]
    points = []
    for (i, j, k), v in np.ndenumerate(vals):
        row = {} if contour else dict(tag)
        row[labels[0]] = i
        row[labels[1]] = j
        ok = np.isfinite(v)
        points.append(
            dict(
                row,
                station=k,
                J=0.7 if ok else -1.0,
                min_stretch=0.2,
                max_stretch=1.2,
                shear_MPa=v if ok else None,
                element=k + 1,
                s=0.5,
                depth=0.25 * k,
                width=0.3,
            )
        )
    return data, points


@pytest.mark.parametrize("contour", [False, True])
def test_both_stations_are_tracked_and_swapped_back(contour):
    d, p = make(contour)
    result = viewer["cube"](d, list(reversed(p)), contour)
    assert result["points"] == p
    assert len(result["effects"]) == 9
    for bad in [
        p[1:],
        p + [p[3]],
        p[:-1] + [dict(p[-1], element=3)],
        [dict(p[0], J=-1)] + p[1:],
        p[:5] + [dict(p[5], shear_MPa=7.0)] + p[6:],
    ]:
        with pytest.raises(ValueError):
            viewer["cube"](d, bad, contour)
    with pytest.raises(ValueError):
        viewer["cube"](dict(d, delta_MPa=0.0), p, contour)


def test_partial_swap_with_reversed_volume_has_no_summary_terms():
    d, p = make(False, bad=True)
    assert viewer["cube"](d, p, False)["effects"] == {}
    assert d["available_orders"] < 6


def test_lost_checksum_and_unverified_runs_are_rejected(tmp_path):
    d, p = make(False)
    checksums = {}
    for name, rows in (("summary.csv", [d]), ("stations.csv", p)):
        with (tmp_path / name).open("w") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        checksums[name] = worker.digest(tmp_path / name)
    header = dict(diagnostic_only=True, history="cycle", sources={"test": "layers"}, files=checksums)
    stamp = tmp_path / "diagnostic.json"
    for answer in (False, True):
        stamp.write_text(json.dumps(dict(header, equilibrium=answer)))
        if not answer:
            with pytest.raises(ValueError):
                viewer["build"]([tmp_path], [])
    assert len(viewer["build"]([tmp_path], [])) == 1
    with pytest.raises(ValueError):
        viewer["build"]([tmp_path, tmp_path], [])
    (tmp_path / "summary.csv").write_text("modified")
    with pytest.raises(ValueError):
        viewer["build"]([tmp_path], [])


def test_layers_need_which_side_was_split_at_each_station():
    d, rows = make(False)
    assert viewer["divisions"](d) == (2, 2)
    d.update(bone_count=1, tendon_count=2)
    with pytest.raises(ValueError, match="試行"):
        viewer["cube"](d, rows, False)
    for row in rows:
        row.update(bone_count=1, tendon_count=2)
    assert viewer["cube"](d, rows, False)["values"]["bone_count"] == 1
    for a, b in [(0, 2), (1, 1), (2, 3), (2, 1.5)]:
        with pytest.raises(ValueError, match="分割"):
            viewer["divisions"](dict(d, bone_count=a, tendon_count=b))


def test_same_integrals_require_four_evaluations_at_each_peak(tmp_path):
    depth = viewer["rim_depth"]
    coords = dict(material="both", step=58, angle_deg=87.0, boundary=16, factor=4)
    rows = []
    points = []
    effects = []
    cases = depth.SIDE_ORDER
    specimens = ("peak_MPa", "mean_MPa", "gp_MPa", "support_energy_N_mm", "p2_MPa", "load_N", "min_lower_J")
    for i, (name, (bone, tendon)) in enumerate(zip(cases, ((2, 2), (4, 2), (2, 4), (4, 4)), strict=True)):
        rows.append(
            dict(
                **coords,
                trial=name,
                bone_count=bone,
                tendon_count=tendon,
                fine_upper_MPa=i + 2.00008,
                **{"fine_" + q: (i + 2.0 if q != "min_lower_J" else 0.06) for q in specimens},
            )
        )
        for j, case in enumerate(cases):
            points.append(
                dict(
                    **coords,
                    site=name,
                    case=case,
                    s=0.0,
                    width=0.5,
                    depth=0.1 * i,
                    limits="++-",
                    J=0.2,
                    min_stretch=0.1,
                    element=j + 1,
                    shear_MPa=j + 2.0 if i == j else 1.0,
                    energy_MPa=0.3,
                )
            )

    def write(name, table):
        with (tmp_path / name).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)

    for q in specimens:
        values = [r["fine_" + q] for r in rows]
        effects.append(
            dict(
                **coords, quantity=q, **depth.side_effects(values, np.array(values) + 8e-5 if q == "peak_MPa" else None)
            )
        )
    for name in cases:
        for k in ("shear_MPa", "J", "energy_MPa"):
            v = [r[k] for r in points if r["site"] == name]
            effects.append(dict(**coords, quantity=name + "_site_" + k, **depth.side_effects(v)))
    write("effects.csv", effects)
    write("probes.csv", points)
    source = dict(sources={name: "src-" + name for name in cases})
    check = viewer["simultaneous"]
    assert check(tmp_path, source, rows[::-1])["effects"]["peak_MPa"]["change"] == 3.0
    write("probes.csv", points[:-1])
    with pytest.raises(ValueError, match="材料点"):
        check(tmp_path, source, rows)
    write("probes.csv", points)
    effects[0]["interaction"] += 0.2
    write("effects.csv", effects)
    with pytest.raises(ValueError, match="内訳"):
        check(tmp_path, source, rows)
