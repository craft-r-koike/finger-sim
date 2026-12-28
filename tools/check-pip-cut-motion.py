"""支持底面の違いが P1 の面圧に伝わる経路を近位と遠位の切断面に分ける。

親から切り出した同一の中央索と基節骨だけを解く。指定した各姿勢に限った
静力学の診断で、端面の組み合わせや中間点は全体の収束判定に加えない。
"""

from __future__ import annotations

import argparse
import csv
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip.comparison import numerical_axis
from fingersim.fem.pip.geometry import bones
from fingersim.fem.pip.study import plan

strip = runpy.run_path(str(Path(__file__).with_name("check-pip-strip.py")))
window = strip["window"]


def initial(x, y, proximal, distal, *, reverse=False):
    """両親の間で指定した割合の端の運動を作る。内部は片方の親を初期値にする。"""
    if x.shape != y.shape or x.ndim != 4 or x.shape[-1] != 3 or x.shape[-2] < 3 or not np.isfinite([x, y]).all():
        raise ValueError("切り出し立体の不一致")
    seed = (y if reverse else x).copy()
    for j, t in ((0, proximal), (-1, distal)):
        if not 0 <= t <= 1:
            raise ValueError("両端の運動は親の範囲内で指定してください")
        seed[:, :, j] = (1 - t) * x[:, :, j] + t * y[:, :, j]
    return seed


def split(a, b, c, d):
    """00、10、01、11。位置の入れ替え順を平均する。"""
    left = 0.5 * ((b - a) + (d - c))
    right = 0.5 * ((c - a) + (d - b))
    if not np.isfinite([a, b, c, d]).all() or not np.isclose(left + right, d - a, atol=1e-12, rtol=1e-12):
        raise ValueError("近位・遠位の運動の寄与が一致しません")
    return dict(change=d - a, proximal=left, distal=right, interaction=d - c - b + a)


def threshold(a, f, cut):
    """圧力境界を越える接触面積と全接触面積の 5% との符号付き距離。"""
    if (
        a.shape != f.shape
        or not np.isfinite([a, f]).all()
        or (a < 0).any()
        or (f < 0).any()
        or ((a == 0) & (f > 0)).any()
        or not 0 <= cut < np.inf
        or a.sum() <= 0
    ):
        raise ValueError("面積、荷重または圧力境界に矛盾があります")
    high = f > a * cut
    return a[high].sum() - 0.05 * a.sum(), np.flatnonzero(high) + 1


def diagnose(patch, x, y, ref, step, first, cut, weights, *, reverse=False):
    seed = initial(x, y, *weights, reverse=reverse)
    state, history = patch.solve(seed, 1.0)
    row, _ = strip["measure"](patch, state, ref, step, first, seed)
    if (
        row["normal_status"] != "within"
        or max(row["normal_upper_mm"], row["solver_peak_mm"]) > 0.031
        or row["minimum_J"] <= 0
    ):
        raise ValueError("切り出し立体の貫入または体積比の検査失敗")
    size = (len(ref.grid[0]) - 1, patch.shape[2] - 1)
    a, f = (np.zeros_like(ref.area[step]) for _ in range(2))
    for arr, src in zip((a, f), state.pressure.T[:2], strict=True):
        arr[:, first : first + size[1]] = src.reshape(size)
    margin, high = threshold(a, f, cut)
    if row["p95_MPa"] is None or (abs(margin) > 1e-12 and (margin > 0) != (row["p95_MPa"] > cut)):
        raise ValueError("高圧側の面積と P95 の不一致")
    keep = (
        "p95_MPa",
        "face_id",
        "area_mm2",
        "load_N",
        "mean_axial_MPa",
        "solver_error_N",
        "max_field_error_mm",
        "minimum_J",
        "normal_upper_mm",
        "solver_peak_mm",
        "force_residual_N",
        "moment_residual_N_mm",
    )
    values = {key: row[key] for key in keep}
    values.update(
        proximal_weight=weights[0],
        distal_weight=weights[1],
        seed=int(reverse),
        iterations=len(history),
        margin_mm2=margin,
        high_faces=" ".join(map(str, high)),
    )
    return values, state.x


def check_control(r, ref, i):
    parent = window["face_metrics"](ref.area[i], ref.load[i], 0, ref.load.shape[2])
    if (
        r["max_field_error_mm"] > 1e-6
        or parent["face_id"] != r["face_id"]
        or abs(r["p95_MPa"] - parent["p95_MPa"]) > 1e-5
    ):
        raise ValueError("同じ端面運動で親の変位、P95 または面を再現できません")
    return parent


def trial(a, b, span, i, n, bisections, order):
    start, end = window["span_indices"](a, span)
    if (start, end) != window["span_indices"](b, span) or not np.array_equal(a.grid, b.grid):
        raise ValueError("切り出し範囲または中央索の初期位置の不一致")
    base = a.grid[:, :, start : end + 1]
    x, y = (base + r.displacement[i, :, :, start : end + 1] for r in (a, b))
    p = bones()[0]
    deck, _ = window["build"](a, span, a.case.layers, "uniform")
    patch = strip["Patch"](
        base, p.vertices[p.faces], order=order, radius=float(deck.contact[0].findtext("search_radius"))
    )
    parent = [window["face_metrics"](v.area[i], v.load[i], 0, v.load.shape[2]) for v in (a, b)]
    if any(r["p95_MPa"] is None for r in parent):
        raise ValueError("両条件で接触する姿勢を指定してください")
    cut = sum(r["p95_MPa"] for r in parent) / 2
    tag = dict(
        first=a.case.key,
        second=b.case.key,
        first_xplt=a.source["xplt_sha256"],
        second_xplt=b.source["xplt_sha256"],
        span=span,
        order=order,
        layers=a.case.layers,
        first_resolution=a.case.support_resolution,
        second_resolution=b.case.support_resolution,
        pose=("f" if i <= a.case.angles.argmax() else "e") + f"{a.case.angles[i]:g}",
        threshold_MPa=cut,
        proximal_shift_mm=np.linalg.norm(y[:, :, 0] - x[:, :, 0], axis=-1).max(),
        distal_shift_mm=np.linalg.norm(y[:, :, -1] - x[:, :, -1], axis=-1).max(),
    )
    rows = []

    def solve(s, t, control=False):
        weights = (s, t)
        r, z = diagnose(patch, x, y, a, i, start, cut, weights, reverse=s + t > 1)
        other = None
        if control:
            if s == t:
                check_control(r, b if s else a, i)
            else:
                v, w = diagnose(patch, x, y, a, i, start, cut, weights, reverse=True)
                other = abs(w - z).max()
                if other > 1e-6 or abs(v["p95_MPa"] - r["p95_MPa"]) > 1e-5 or v["face_id"] != r["face_id"]:
                    raise ValueError("二つの初期値からの釣り合いが一致しません")
        rows.append({**tag, **r, "other_seed_error_mm": other})
        print(tag["pose"], span, s, t, r["face_id"], r["p95_MPa"], r["margin_mm2"] * 1e6, flush=True)
        return r

    corners = [solve(s, t, True) for s, t in ((0, 0), (1, 0), (0, 1), (1, 1))]
    points = [corners[0], *(solve(j / n, j / n) for j in range(1, n)), corners[-1]]
    for j, (r, v) in enumerate(zip(points, points[1:], strict=False)):
        if (r["margin_mm2"] > 0) == (v["margin_mm2"] > 0):
            continue
        lo, hi = j / n, (j + 1) / n
        for _ in range(bisections):
            t = (lo + hi) * 0.5
            if (solve(t, t)["margin_mm2"] > 0) == (r["margin_mm2"] > 0):
                lo = t
            else:
                hi = t
    changes = []
    for k in ("margin_mm2", "area_mm2", "load_N", "p95_MPa", "mean_axial_MPa"):
        aa, bb, cc, dd = (r[k] for r in corners)
        r = split(aa, bb, cc, dd)
        if k == "margin_mm2":
            before, after = (threshold(v.area[i], v.load[i], cut)[0] for v in (a, b))
        elif k in parent[0]:
            before, after = (p[k] for p in parent)
        else:
            before, after = None, None
        reproduction = None if before is None else after - before - r["change"]
        changes.append(
            {
                **tag,
                "metric": k,
                "first_whole": before,
                "second_whole": after,
                "first_local": aa,
                "second_local": dd,
                "proximal_only": bb,
                "distal_only": cc,
                **r,
                "reproduction": reproduction,
            }
        )
    return rows, changes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--poses", nargs="+", default=["f75"])
    p.add_argument("--spans", nargs="+", choices=window["SPANS"], default=["middle"])
    p.add_argument("--order", type=int, choices=(4, 8), default=4, help="各区間の積分次数。8 でも再平衡を解く")
    p.add_argument("--steps", type=int, default=4, help="両端を同時に替える経路の分割数")
    p.add_argument("--bisections", type=int, default=6, help="高圧側の面積が 5% を跨いだ区間の追加の二分回数")
    args = p.parse_args()
    if args.steps < 1 or args.bisections < 0 or len(set(args.spans)) != len(args.spans):
        p.error("分割数、追加二分回数または切断位置が不正です")
    a, b = (window["read_reference"](path) for path in (args.first, args.second))
    if numerical_axis(a.case, b.case) != "support_resolution" or any(
        r.case not in plan("fitting").values() for r in (a, b)
    ):
        raise ValueError("同じ厚さ分割で底面の適合精度だけを変えた 2 条件が必要です")
    records, changes = [], []
    for i in strip["locate"](a.case, args.poses):
        for span in args.spans:
            rr, cc = trial(a, b, span, i, args.steps, args.bisections, args.order)
            records.extend(rr)
            changes.extend(cc)
    args.out.mkdir(parents=True)
    for key, data in (("cut-path", records), ("cut-change", changes)):
        with (args.out / (key + ".csv")).open("x", newline="") as f:
            table = csv.DictWriter(f, list(data[0]), lineterminator="\n")
            table.writeheader()
            table.writerows(data)


if __name__ == "__main__":
    main()
