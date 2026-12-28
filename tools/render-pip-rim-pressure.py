"""中央索と中節骨の接触点を主面の材料座標に戻し、測定区画だけを切り替えて照合する。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import runpy
from collections import defaultdict
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip.pressure import pressure_interval
from fingersim.fem.pip.pressure_split import path_terms

tools = Path(__file__).resolve().parent
columns = runpy.run_path(str(tools / "check-pip-bond-refinement.py"))["rim_columns"]
point_keys = "across column area_mm2 normal_N pressure_MPa target".split()
rank_keys = "p95_MPa normal_N area_mm2 face_id face_area_mm2 face_load_N".split()
settings = "width interior length tip contact_split".split()


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check(v, y):
    if not math.isfinite(float(v)) or not math.isclose(float(v), float(y), rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"集計した値が一致しません {v} {y}")


def axes(meta):
    width, inner, length, tip, extra = (int(meta[k]) for k in settings)
    sizes = (width,) + (inner or width,) * 10 + (width,)
    u = np.cumsum([0, *sizes])
    return np.interp(np.arange(u[-1] + 1), u, np.arange(13) / 12), columns(length, tip, extra)


def indices(x, q):
    a = np.searchsorted(x, q, side="right") - 1
    if np.any(a < 0) or np.any(a >= len(x) - 1) or np.any(x[a] == q):
        raise ValueError("接触の積分点の区画が一意に決まりません")
    return a


def measure(points, meta, expected, ids=None):
    """各積分点は一度だけ使う。細分側の投影点は元の主面内で積算し直せる。"""
    x, y = axes(meta)
    i, j = indices(x, points[:, 0]), indices(y, points[:, 1])
    n = (len(x) - 1) * (len(y) - 1)
    group = i * (len(y) - 1) + j
    if ids is not None and not np.array_equal(group + 1, ids):
        raise ValueError("材料座標と主面番号が対応しません")
    area, load = [np.bincount(group, weights=v, minlength=n) for v in points[:, 2:4].T]
    value = pressure_interval(area, load)
    if not value:
        raise ValueError("再集計できる面圧がありません")
    for k in rank_keys:
        check(value[k], expected[k])
    active = np.flatnonzero(area)
    faces = []
    for a in active:
        u, v = divmod(int(a), len(y) - 1)
        faces.append([int(a) + 1, x[u], x[u + 1], y[v], y[v + 1], area[a], load[a], load[a] / area[a]])
    return dict(p=value["p95_MPa"], face=value["face_id"], tiles=faces)


def positions(rows):
    p = np.array([[float(r[k]) for k in point_keys] for r in rows])
    if (
        not len(p)
        or not np.isfinite(p).all()
        or np.any(p[:, 2:] < 0)
        or np.any(p[:, 2] == 0)
        or np.any(p[:, 5] != np.trunc(p[:, 5]))
        or not np.allclose(p[:, 2] * p[:, 4], p[:, 3], atol=1e-16, rtol=1e-13)
    ):
        raise ValueError("投影点の面積と法線荷重が合いません")
    if any(not 0 <= float(r["error_mm"]) < 1e-8 for r in rows):
        raise ValueError("投影点が一致しません")
    if np.any(p[:, 0] < 0.9) or np.any(p[:, 0] > 1) or np.any(p[:, 1] < 22.5) or np.any(p[:, 1] > 23.6):
        raise ValueError("付着縁の拡大図の範囲外に接触点があります")
    return p


def contrast(records, measured):
    if len(records) != 8 or any(row["active"] != "True" for row in records):
        raise ValueError("各条件の面圧が必要です")
    cube = np.full((2, 2, 2), np.nan)
    for r in records:
        idx = tuple(int(r[k]) for k in ("common", "detail", "group"))
        if min(idx) < 0 or max(idx) > 1 or not np.isnan(cube[idx]):
            raise ValueError("面圧の分解で条件が重複しています")
        cube[idx] = float(r["p95_MPa"])
    values = path_terms(cube, ("common", "detail", "group"))
    values["integration_MPa"] = cube[0, 0, 0] - float(measured["first_MPa"])
    values["fixed_shape_MPa"] = cube[0, 0, 1] - cube[0, 0, 0]
    values["difference_MPa"] = cube[1, 1, 1] - float(measured["first_MPa"])
    for k, v in values.items():
        check(v, measured[k])
    return values


def build(folder):
    checks = json.loads((folder / "checks.json").read_text())

    def read(key):
        path = folder / ("tip-" + key + ".csv")
        if checks["files"].get(path.name) != worker.digest(path):
            raise ValueError(f"検査時のCSVと一致しません {key}")
        return table(path)

    summary = {r["source"]: r for r in read("summary")}
    grids = {}
    points = {}
    native = {}
    samples = defaultdict(list)
    for row in read("pressure-map"):
        samples[row["source"]].append(row)
    for r in read("pressure"):
        k = r["source"]
        h = summary[k]
        if h["accepted"] != "True" or h["trial"] != r["trial"] or h["wall_contact"] != r["wall_contact"]:
            raise ValueError("検算済みの同じ接触条件を指定してください")
        if r["wall_contact"] != "True" or not r["p95_MPa"]:
            continue
        if k in grids or float(h["angle_deg"]) != 90 or int(h["wall_shared"]) != 1:
            raise ValueError("屈曲90度で付着開始辺の接触を検査した各解が必要です")
        for name in settings:
            check(h[name], r[name])
        check(h["p2_p95_MPa"], r["p95_MPa"])
        check(h["p2_load_N"], r["normal_N"])
        grids[k] = r
        p = positions(samples[k])
        value = measure(p, r, r, [int(row["face"]) for row in samples[k]])
        points[k] = p
        native[k] = dict(
            **{name: int(r[name]) for name in settings},
            trial=r["trial"],
            **value,
            area=float(r["area_mm2"]),
            load=float(r["normal_N"]),
            shear=float(h["support_max_shear_MPa"]),
            mean=float(h["support_mean_shear_MPa"]),
            margin=min(float(r["distance_to_low_mm2"]), float(r["distance_to_high_mm2"])),
            samples=p.tolist(),
        )
    paths = defaultdict(list)
    for r in read("pressure-paths"):
        if r["solver_rule"] == "True":
            paths[r["first_source"], r["second_source"]].append(r)
    pairs = []
    for r in read("pressure-pairs"):
        a, b = r["first_source"], r["second_source"]
        if a not in grids or b not in grids or r["solver_rule"] != "True" or int(r["active_changes"]):
            continue
        check(r["first_MPa"], native[a]["p"])
        check(r["second_MPa"], native[b]["p"])
        runs = paths[a, b]
        v = contrast(runs, r)
        parent = next(row for row in runs if (row["common"], row["detail"], row["group"]) == ("1", "1", "0"))
        grouped = measure(points[b], grids[a], parent)
        pairs.append(dict(a=a, b=b, axis=r["axis"], terms=v, coarse=grouped))
    if not pairs:
        raise ValueError("同じ姿勢で有効な比較がありません")
    return dict(checks=checks, grids=native, pairs=pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = build(a.source)
    enc = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html, css, js = [(tools / "pip-diagnostics" / ("rim-pressure." + key)).read_text() for key in ("html", "css", "js")]
    doc = html.replace("/* style */", css).replace("/* script */", js).replace("/* data */", enc)
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "index.html").write_text(doc)
    (a.out / "inputs.json").write_text(json.dumps(data["checks"], indent=2) + "\n")
    print(
        len(data["grids"]),
        "cases",
        len(data["pairs"]),
        "pairs",
        sum(len(z["samples"]) for z in data["grids"].values()),
        "points",
    )


if __name__ == "__main__":
    main()
