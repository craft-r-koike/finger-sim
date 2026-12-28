"""面内格子の追加節点。両面の基準形状と変位を別々に入れ替え、共通の区画で P95 を追う。

check-pip-scale.py の between_corners に含まれた効果を調べる。仮想形状は判定に使わない。
"""

from __future__ import annotations

import argparse
import csv
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip.comparison import curve, numerical_axis

TOOLS = Path(__file__).resolve().parent
scale = runpy.run_path(str(TOOLS / "check-pip-scale.py"))
thickness = runpy.run_path(str(TOOLS / "check-pip-thickness.py"))


def interpolate(values, count, axis):
    """親の節点で元の値を保つ等分割。面の幅と長手に順番に使う。"""
    if type(count) not in (int, np.int64) or count < 1 or values.shape[axis] < 2:
        raise ValueError("辺の細分数が正の整数ではありません")
    if count == 1:
        return values
    x = np.moveaxis(values, axis, 0)
    k = np.arange((len(x) - 1) * count + 1)
    index, t = np.divmod(k, count)
    w = (t / count).reshape((-1,) + (1,) * (x.ndim - 1))
    y = x[index] + w * (x[np.minimum(index + 1, len(x) - 1)] - x[index])
    return np.moveaxis(y, 0, axis)


def prolong(coarse, fine, values, *, retain=None):
    """細の値から共通節点を抜き、中間を双一次にする。骨の格子はこの比較で共通。"""
    if retain not in (None, "width", "length"):
        raise ValueError("補間方向が不正です")
    if values.shape != (fine.n, 3) or not np.isfinite(values).all():
        raise ValueError("全節点で有限な三次元ベクトルが必要です")
    out = np.full_like(values, np.nan, dtype=float)
    for name, sheet in coarse.sheets.items():
        nodes = fine.sheets[name].nodes - 1
        sy, sx = scale["sheet_ratios"](sheet.nodes.shape, nodes.shape)
        if retain == "width":
            sy = 1
        elif retain == "length":
            sx = 1
        x = values[nodes[:, ::sy, ::sx]].astype(float)
        y = interpolate(interpolate(x, sx, 2), sy, 1)
        if not np.array_equal(y[:, ::sy, ::sx], x):
            raise ValueError("既存節点が動きました")
        old = out[nodes]
        if np.any(np.isfinite(old) & (old != y)):
            raise ValueError("共有節点の補間が一意ではありません")
        out[nodes] = y
    for name, ids in fine.bone_ids.items():
        if coarse.bone_ids[name].shape != ids.shape:
            raise ValueError("骨面が異なります")
        out[ids - 1] = values[ids - 1]
    # 支持層内部は元の試験で接触要素に含めない。使われた位置でのみ値を検査する。
    return out


def geometry(coarse, b, key, j, base_X):
    x = b.x
    u = b.f["displacement", 0][j].astype(float)
    base_u = prolong(coarse, b.d, u)
    start, parts = [], {}
    for side, (name, ids) in enumerate(zip(("primary", "secondary"), b.par[key][1:3], strict=True)):
        current = base_X[ids] + base_u[ids]
        if not np.isfinite(current).all():
            raise ValueError("接触面の節点の対応がありません")
        start.append(current)
        parts[name + "_X"] = {side: x[ids] - base_X[ids]}
        parts[name + "_u"] = {side: u[ids] - base_u[ids]}
    return start, parts


def directional_parts(a, b, key, j, start):
    """幅だけを細分、長手だけを細分、両方の方向に細分して現れる残りの変形。"""
    x = b.x + b.f["displacement", 0][j]
    width = prolong(a.d, b.d, x, retain="width")
    length = prolong(a.d, b.d, x, retain="length")
    parts = {}
    for side, label in enumerate(("primary", "secondary")):
        nodes = b.par[key][side + 1]
        w = width[nodes] - start[side]
        along = length[nodes] - start[side]
        parts[label + "_width"] = {side: w}
        parts[label + "_length"] = {side: along}
        parts[label + "_interior"] = {side: x[nodes] - start[side] - w - along}
    return parts


def direction_effects(values, names):
    if len(values) != 64 or len(names) != 6:
        raise ValueError("両面の幅、長手、内部の 64 通りが必要です")
    out = {}
    for labels, masks in (
        (names, range(64)),
        (["width", "length", "interior"], [9 * i for i in range(8)]),
        (["primary", "secondary"], [0, 7, 56, 63]),
    ):
        terms = thickness["attribution"]([values[k] for k in masks], labels)
        for name in labels:
            out[name], out[name + "_min"], out[name + "_max"] = terms.get(name, (None, None, None))
    return out


def effects(values):
    """四つの成分の順序平均と、形状と変位を組にした面ごとの二因子交換。"""
    result = {}
    if len(values) != 16:
        raise ValueError("基準形状と変位の 16 通りが必要です")
    for names, bits in (
        (["primary_X", "primary_u", "secondary_X", "secondary_u"], range(16)),
        (["primary", "secondary"], [0, 3, 12, 15]),
        (["reference", "motion"], [0, 5, 10, 15]),
    ):
        terms = thickness["attribution"]([values[j] for j in bits], names)
        for name in names:
            result[name], result[name + "_min"], result[name + "_max"] = terms.get(name, (None, None, None))
    return result


def response(values, parent, stiff):
    """細格子の面ごとの積分から共通範囲だけ取り、荷重・面積を親面へ戻す。"""
    if (
        not np.isfinite(values[:, :2]).all()
        or np.any(values[:, :2] < 0)
        or np.any((values[:, 0] == 0) & (values[:, 1] > 0))
    ):
        raise ValueError("面積と荷重の不一致です")
    grouped = scale["regroup"](values, parent)
    if grouped.shape != (len(stiff), 2) or np.any(stiff <= 0):
        raise ValueError("親面ごとの係数の対応が異なります")
    grouped[:, 1] *= stiff
    return dict(p95_MPa=scale["pressure"](grouped), area_mm2=grouped[:, 0].sum(), normal_N=grouped[:, 1].sum())


def analyze(section, a, b, key, i, j, ids, parent, base_X, *, directional=False):
    source = scale["decomposition"](section, a, b, ids, parent, key, i, j)
    start, parts = geometry(a.d, b, key, j, base_X)
    if directional:
        parts = directional_parts(a, b, key, j, start)
    stiffness, radius = a.par[key][3:]
    samples = []
    for mask, geom in enumerate(thickness["swapped"](start, parts, b, key, j)):
        data = section(*geom, 8, radius)
        samples.append(dict(mask=mask, **response(data, parent, stiffness)))
    report = {k + "_max_mm": scale["magnitude"](next(iter(v.values()))) for k, v in parts.items()}
    for side, label in enumerate(("primary", "secondary")):
        report[label + "_x_max_mm"] = scale["magnitude"](sum(v[side] for v in parts.values() if side in v))
    for quantity in ("p95_MPa", "area_mm2", "normal_N"):
        vals = np.array([s[quantity] for s in samples])
        report["linear_" + quantity] = vals[0]
        report["exact_" + quantity] = vals[-1]
        report["missing_" + quantity] = int(np.sum(~np.isfinite(vals)))
        changes = direction_effects(vals, list(parts)) if directional else effects(vals)
        report.update({name + "_" + quantity: v for name, v in changes.items()})
    split = report["linear_p95_MPa"] - source["corners_MPa"]
    change = report["exact_p95_MPa"] - report["linear_p95_MPa"]
    if not np.isclose(report["exact_p95_MPa"], source["parent_k_MPa"], atol=2e-11, rtol=1e-11, equal_nan=True):
        raise ValueError("対応先の荷重と検算結果が一致しません")
    if np.isfinite(split + change) and not np.isclose(
        split + change, source["between_corners_MPa"], atol=2e-11, rtol=1e-11
    ):
        raise ValueError("中間節点の寄与と区間分割の和が一致しません")
    return dict(**source, split_MPa=split, shape_MPa=change, **report), samples


def compare(section, a, b, *, steps=None, all_steps=False, directional=False):
    c, d = a.d.case, b.d.case
    axis = numerical_axis(c, d)
    if axis not in ("level", "a3_refinement", "fdp_width_factor", "fdp_length_factor") or getattr(c, axis) >= getattr(
        d, axis
    ):
        raise ValueError("面内細分の一因子比較を指定してください")
    if c.fds_edges != "base" or c.central_grid != "nested" or a.par.keys() != b.par.keys():
        raise ValueError("入れ子の格子で同じ接触相手が必要です")
    ids = scale["corner_ids"](a.d, b.d)
    base_X = prolong(a.d, b.d, b.x)
    poses, frames = [], []
    for (p, i), (q, j) in zip(a.frames(None), b.frames(None), strict=True):
        if p != q:
            raise ValueError("姿勢が一致しません")
        poses.append(p)
        frames.append((i, j))
    if steps and (len(set(steps)) != len(steps) or set(steps) - set(poses)):
        raise ValueError("指定角度に重複または欠落があります")
    for key in a.par:
        parent = scale["parent_ids"](a, b, key)
        x = np.array([scale["pressure"](a.calc(key, i, 0)) for i, _ in frames])
        y = np.array([scale["pressure"](b.calc(key, j, 0)) for _, j in frames])
        diff = curve(x, y, 0.05, 0.001, "pressure", [(p[0] == "e", float(p[1:])) for p in poses])
        if not diff["defined"] and not (all_steps or steps):
            continue
        peak = poses[np.nanargmax(np.abs(x - y))] if diff["defined"] else None
        for pose, (i, j) in zip(poses, frames, strict=True):
            if not (all_steps or pose in (steps or [peak])):
                continue
            report, samples = analyze(section, a, b, key, i, j, ids, parent, base_X, directional=directional)
            shared = dict(
                axis=axis,
                decomposition="directions" if directional else "fields",
                first=c.key,
                second=d.key,
                contact=key,
                pose=pose,
                peak_pose=peak,
                peak_relative=diff.get("relative"),
                first_xplt=a.info["files"]["solve.xplt"],
                second_xplt=b.info["files"]["solve.xplt"],
            )
            yield {**shared, **report}, [{**shared, **v} for v in samples]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("coarse", type=Path)
    p.add_argument("fine", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--directional", action="store_true", help="中間の現在位置を幅、長手、内部の効果に分解")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--steps", nargs="+", help="省略時は各接触の元の曲線差が最大の姿勢")
    group.add_argument("--all-steps", action="store_true")
    a = p.parse_args()
    quad = runpy.run_path(str(TOOLS / "check-pip-quadrature.py"))
    models = [quad["Frozen"](f) for f in (a.coarse, a.fine)]
    reports, samples = [], []
    for row, values in compare(
        quad["sections"], *models, steps=a.steps, all_steps=a.all_steps, directional=a.directional
    ):
        reports.append(row)
        samples.extend(values)
    if not reports:
        raise ValueError("両方で接触した姿勢がありません")
    a.out.mkdir(parents=True)
    for name, rows in (("between", reports), ("combinations", samples)):
        with (a.out / (name + ".csv")).open("x", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    print(len(reports), "poses", len(samples), "shapes")


if __name__ == "__main__":
    main()
