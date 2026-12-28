"""CT 三角形と支持底面の鉛直距離と、投影の分割による厚さの偏りを検査する。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from fingersim.fem.pip.geometry import bones
from fingersim.fem.pip.model import make_pip
from fingersim.fem.pip.study import plan
from fingersim.fem.pip.support import CLEARANCE, bone_side, corner_lift, corners, refined_bound, support_base

SCALES = (8, 128, 2048)


def thickness_volume(top, h):
    """鉛直厚さを基準投影面積で積分。双一次面の平面投影のヤコビアンは一次式。"""
    c = corners(top)
    m = corners(h[..., None])[..., 0]
    a, b, g, d = np.moveaxis(c[..., :2], -2, 0)
    area = np.zeros_like(m[..., 0])
    volume = np.zeros_like(area)
    for u in (1 - 1 / np.sqrt(3), 1 + 1 / np.sqrt(3)):
        for v in (1 - 1 / np.sqrt(3), 1 + 1 / np.sqrt(3)):
            x, y = u / 2, v / 2
            weights = np.array([(1 - x) * (1 - y), x * (1 - y), x * y, (1 - x) * y])
            dx = (1 - y) * (b - a) + y * (g - d)
            dy = (1 - x) * (d - a) + x * (g - b)
            J = (dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]) / 4
            if J.min() <= 0:
                raise ValueError("支持面の投影の向きが不正です")
            area += J
            volume += (m @ weights) * J
    return area.sum(), volume.sum()


def geometry(level, subdivisions):
    if type(subdivisions) is not int or subdivisions <= max(SCALES) or subdivisions & (subdivisions - 1):
        raise ValueError("照合には 2048 より細かい 2 のべき乗の分割が必要です")
    c = replace(plan("fitting")["dorsal_bond_section4_two"], level=level)
    d = make_pip(c)
    top = d.sheets["central"].reference[0, :, -1 - c.footprint_cells :]
    bone = bones()[1]
    tri = bone.vertices[bone.faces]
    raw = bone_side(top)
    lower, upper = refined_bound(raw, tri, subdivisions, bracket=True)
    if np.any(lower > upper) or not np.isfinite(lower).all():
        raise ValueError("全てのセルで CT に投影した標本が必要です")
    lo = corner_lift(lower)
    hi = corner_lift(upper)
    if (hi < lo).any():
        raise ValueError("節点の投影の上下界が整合しません")
    h0 = top[..., 2] - raw[..., 2]
    summary, values = [], []
    prev = None
    for n in SCALES:
        base = support_base(top, n)
        if n == 8 and not np.array_equal(base, d.attachment.reference[0]):
            raise ValueError("全体モデルと支持底面が不一致です")
        h = top[..., 2] - base[..., 2]
        lift = h0 - h - CLEARANCE
        # 実際の支持面を、生成時より細かい同じ検査格子で改めて調べる。
        check_lo, check_hi = refined_bound(base, tri, subdivisions, bracket=True)
        if (
            (lift < lo - 1e-9).any()
            or (prev is not None and (h < prev - 1e-9).any())
            or h.min() <= 0
            or not np.isfinite(check_lo).all()
            or -check_hi.max() < CLEARANCE - 1e-8
        ):
            raise ValueError("すき間・厚さまたは支持面の上下界が不正です")
        prev = h
        area, volume = thickness_volume(top, h)
        peak = np.unravel_index((lift - lo).argmax(), lift.shape)
        thin = np.unravel_index(h.argmin(), h.shape)
        info = dict(level=level, support_resolution=n, checked_resolution=subdivisions)
        summary.append(
            info
            | dict(
                nodes=h.size,
                cells=lower.size,
                area_xy_mm2=area,
                volume_mm3=volume,
                area_mean_h_mm=volume / area,
                min_h_mm=h.min(),
                thin_row=thin[0],
                thin_col=thin[1],
                max_h_mm=h.max(),
                max_lift_mm=lift.max(),
                max_excess_lower_mm=max(0, (lift - hi).max()),
                max_excess_upper_mm=max(0, (lift - lo).max()),
                peak_row=peak[0],
                peak_col=peak[1],
                max_bracket_width_mm=(hi - lo).max(),
                min_clearance_lower_mm=-check_hi.max(),
                min_clearance_upper_mm=-check_lo.max(),
            )
        )
        for i, j in np.ndindex(h.shape):
            values.append(
                info
                | dict(
                    row=i,
                    column=j,
                    x_mm=top[i, j, 0],
                    y_mm=top[i, j, 1],
                    tendon_z_mm=top[i, j, 2],
                    bone_z_mm=raw[i, j, 2],
                    base_z_mm=base[i, j, 2],
                    raw_h_mm=h0[i, j],
                    h_mm=h[i, j],
                    lift_mm=lift[i, j],
                    excess_lower_mm=max(0, lift[i, j] - hi[i, j]),
                    excess_upper_mm=max(0, lift[i, j] - lo[i, j]),
                )
            )
    return summary, values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--levels", nargs="+", type=int, choices=(0, 1, 2), default=(0, 1, 2))
    p.add_argument("--check", type=int, default=32768)
    a = p.parse_args()
    if len(a.levels) != len(set(a.levels)):
        p.error("面内分割が重複しています")
    summary, nodes = [], []
    for level in a.levels:
        rows, values = geometry(level, a.check)
        summary.extend(rows)
        nodes.extend(values)
        print(level, len(values), "nodes", rows[-1]["max_excess_upper_mm"], flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    for name, rows in [("fit-summary", summary), ("fit-nodes", nodes)]:
        with (a.out / f"{name}.csv").open("x", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
