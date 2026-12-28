"""同じ深指屈筋腱を与えた A3 について、共有節点・節点間の変形・区画幅の寄与を分ける。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from itertools import permutations
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip.pressure import pressure_interval

summarize = runpy.run_path(str(Path(__file__).with_name("summarize-pip-pulley.py")))
api = summarize["api"]
check = summarize["check"]
TERMS = ("shared", "between", "averaging")


def paths(cube):
    """軸 i の左端から右端までの全 6 順序。絶対量と符号をともに残す。"""
    if np.shape(cube) != (2, 2, 2):
        raise ValueError("面圧の八つの組合せが必要です")
    if not np.isfinite(cube).all():
        return {}
    effects = []
    for sequence in permutations(range(3)):
        index = [0, 0, 0]
        terms = np.zeros(3)
        for axis in sequence:
            before = cube[tuple(index)]
            index[axis] = 1
            terms[axis] = cube[tuple(index)] - before
        check(terms.sum(), cube[1, 1, 1] - cube[0, 0, 0], "内訳")
        effects.append(terms)
    result = {}
    for key, v in zip(TERMS, np.array(effects).T, strict=True):
        result[key + "_MPa"] = v.mean()
        result[key + "_min_MPa"] = v.min()
        result[key + "_max_MPa"] = v.max()
    return result


def geometry(x, y, ry, rx):
    """厚さ方向の接触面だけを比較。元の Q4 面を正確に再分割する。"""
    a, b = tuple(np.asarray(v) for v in (x, y))

    def split(v):
        return api["refine"](v[None], (1, ry, rx))[0]

    base = split(a)
    if b.shape != base.shape or not np.isfinite(np.stack([base, b])).all():
        raise ValueError("入れ子格子の面が一致しません")
    common = split(b[::ry, ::rx])
    fine = b - common
    check(fine[::ry, ::rx], np.zeros_like(a), "共通節点の残差")
    return {(0, 0): base, (1, 0): common, (0, 1): base + fine, (1, 1): b}


def corners(shape, reverse=False):
    return api["quads"](np.arange(np.prod(shape)).reshape(shape), reverse)


def recompute(shapes, tendon, stiffness, radius, parents, order, details):
    other = tendon.reshape(-1, 3)[corners(tendon.shape[:2], True)]
    ids = corners(shapes[0, 0].shape[:2])
    p = np.full((2, 2, 2), np.nan)
    for (i, j), position in shapes.items():
        x = position.reshape(-1, 3)[ids]
        # 共通節点・追加節点を替えて作った面の局所的な折り返しを調べる。
        ref = shapes[0, 0].reshape(-1, 3)[ids]
        u = np.roll(x, -1, axis=1) - x
        n = np.cross(u, -np.roll(u, 1, axis=1))
        v = np.roll(ref, -1, axis=1) - ref
        n0 = np.cross(v, -np.roll(v, 1, axis=1)).mean(axis=1)
        if np.any(np.einsum("ijk,ik->ij", n, n0) <= 0):
            raise ValueError("入れ替えた面の向きが不正です")
        result = api["quad"]["sections"](x, other, order, radius)
        area = result[:, 0]
        force = result[:, 1] * stiffness
        tag = f"{i}{j}"
        details["area_" + tag + "_mm2"] = area.sum()
        details["normal_" + tag + "_N"] = force.sum()
        details["overlap_" + tag + "_mm"] = result[:, 2].max()
        for k in range(2):
            a, f = (area, force) if k else tuple(np.bincount(parents, weights=z) for z in (area, force))
            check([a.sum(), f.sum()], [area.sum(), force.sum()], "再集計")
            rank = pressure_interval(a, f)
            if rank:
                p[i, j, k] = rank["p95_MPa"]
                details["face_" + tag + str(k)] = rank["face_id"]
                details["p_" + tag + str(k) + "_MPa"] = rank["p95_MPa"]
                details["margin_" + tag + str(k) + "_mm2"] = min(
                    rank["distance_to_high_mm2"], rank["distance_to_low_mm2"]
                )
        if (i, j) == (0, 0):
            original = force.copy(), area.copy()
        if (i, j) == (1, 1):
            details["load_redistribution_N"] = np.abs(force - original[0]).sum()
            details["area_redistribution_mm2"] = np.abs(area - original[1]).sum()
    return p


def read(folder, row):
    with (folder / "pulley.csv").open() as f:
        table = list(csv.DictReader(f))
    for name in ("pulley.csv", "input.json", "audit.json", "surface.npy", "a3.npy", "fdp.npy"):
        if worker.digest(folder / name) != row[name + "_sha256"]:
            raise ValueError(f"集計後に一次記録が変わりました {name}")
    h = json.loads((folder / "input.json").read_text())
    history = np.load(folder / "a3.npy", allow_pickle=False, mmap_mode="r")
    y = np.load(folder / "fdp.npy", allow_pickle=False, mmap_mode="r")
    audit = json.loads((folder / "audit.json").read_text())
    if not audit["cycle"] or not audit["local_checks_ok"] or row["valid"] != "True":
        raise ValueError("指定した局所試験は単独検査に合格していません")
    if len(history) != len(table) or len(y) != len(table) or h["parent_xplt"] != row["parent_xplt"]:
        raise ValueError("姿勢数か参照する親の試行が異なります")
    return h, table, history, y


def compare(model, first, second, info, order, poses):
    a, t, x, f = read(first, info[first.name])
    b, s, y, g = read(second, info[second.name])
    settings = summarize["SETTING"]
    diff = [k for k in settings if a[k] != b[k]]
    if (
        len(diff) != 1
        or diff[0] not in ("width", "length", "depth")
        or a[diff[0]] >= b[diff[0]]
        or b[diff[0]] % a[diff[0]]
    ):
        raise ValueError("A3 の分割を一方向だけ細分してください")
    if (
        a["parent_xplt"] != b["parent_xplt"]
        or model.info["files"]["solve.xplt"] != a["parent_xplt"]
        or not np.array_equal(f, g)
    ):
        raise ValueError("FDP の運動を同一に保ってください")
    ry, rx = b["width"] // a["width"], b["length"] // a["length"]
    n, m = np.subtract(x.shape[2:4], 1)
    check(x[0, -1], y[0, -1, ::ry, ::rx], "A3 の初期位置")
    check(geometry(x[0, -1], y[0, -1], ry, rx)[0, 0], y[0, -1], "A3 の初期形状")
    _, _, _, eps, radius = model.par["fdp_a3"]
    parent = np.arange(n * m).reshape(n, m).repeat(ry, 0).repeat(rx, 1).ravel()
    coeff = (
        eps.reshape(n // a["width"], m // a["length"]).repeat(b["width"], 0).repeat(b["length"], 1).ravel() * a["scale"]
    )
    steps = [i for i, r in enumerate(t) if r["prescribed"] == "True" and r["phase"] != "preload"]
    if poses:
        wanted = {i for _, i in model.frames(poses)}
        steps = [i for i in steps if i in wanted]
        if len(steps) != len(wanted):
            raise ValueError("指定姿勢に対応しない状態です")
    for i in steps:
        j = t[i]
        if any(s[i][k] != j[k] for k in ("phase", "angle_deg", "index", "time_s", "prescribed")):
            raise ValueError("二つの履歴が対応していません")
        conf = geometry(x[i, -1], y[i, -1], ry, rx)

        def magnitude(v):
            return np.linalg.norm(v, axis=-1).max()

        result = dict(
            first=first.name,
            second=second.name,
            axis=diff[0],
            parent=a["parent_xplt"],
            order=order,
            step=i,
            phase=j["phase"],
            angle_deg=j["angle_deg"],
            common_mm=magnitude(conf[1, 0] - conf[0, 0]),
            between_mm=magnitude(conf[1, 1] - conf[1, 0]),
        )
        p = recompute(conf, f[i, 0], coeff, radius, parent, order, result)
        result.update(paths(p))
        if j["p95_MPa"] and s[i]["p95_MPa"] and "averaging_MPa" in result:
            p0, p1 = float(t[i]["p95_MPa"]), float(s[i]["p95_MPa"])
            error = (p1 - p[1, 1, 1]) - (p0 - p[0, 0, 0])
            result.update(
                first_MPa=p0,
                second_MPa=p1,
                first_face=int(j["face_id"]),
                second_face=int(s[i]["face_id"]),
                change_MPa=p1 - p0,
                integration_MPa=error,
            )
            check(sum(result[k + "_MPa"] for k in TERMS) + error, p1 - p0, "局所面圧の内訳")
        if order == b["order"]:
            check(result["area_11_mm2"], float(s[i]["area_mm2"]), "荷重面積")
            check(result["normal_11_N"], float(s[i]["load_N"]), "法線荷重")
            if s[i]["p95_MPa"]:
                check(p[1, 1, 1], float(s[i]["p95_MPa"]), "元の P95")
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pair", nargs=2, action="append", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--order", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--poses", nargs="+")
    args = parser.parse_args()
    m = api["quad"]["Frozen"](args.parent)
    with (args.data / "pulley-trials.csv").open() as f:
        info = {r["trial"]: r for r in csv.DictReader(f)}
    all_rows = []
    for a, b in args.pair:
        rows = list(compare(m, a, b, info, args.order, args.poses))
        if not rows:
            raise ValueError("対象姿勢がありません")
        defined = [row for row in rows if "change_MPa" in row]
        for r in defined:
            r["largest"] = r is max(defined, key=lambda row: abs(row["change_MPa"]))
        all_rows.extend(rows)
        print(a.name, b.name, len(rows), len(defined), flush=True)
    summarize["save"](args.out, all_rows)


if __name__ == "__main__":
    main()
