"""同じ主面どうしの P95 差のうち表面の変形で生じる項を、材料節点の運動に分ける。

全体の再平衡解だけを P02 に使う。途中の形状は、同じ区間 8 点則で感度を測るための仮想形状。
"""

from __future__ import annotations

import argparse
import csv
import math
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip.comparison import curve
from fingersim.fem.pip.metrics import percentile95
from fingersim.fem.pip.pressure import SURFACE_AXES, check_surface_axis


def motion(a, b, m, n):
    """両表面 a,b の同じ位置の材料中央面 m,n に対する半厚ベクトルの長さ・向きの差。"""
    d, e = a - m, b - n
    h, k = (np.linalg.norm(z, axis=-1, keepdims=True) for z in (d, e))
    if np.any(h <= 0) or np.any(k <= 0):
        raise ValueError("表面と中央面が一致しています")
    u, v = d / h, e / k
    parts = n - m, (u + v) * ((k - h) / 2), (v - u) * ((h + k) / 2)
    if not np.allclose(sum(parts), b - a, atol=1e-13, rtol=1e-12):
        raise ValueError("厚さ方向の分解と表面変位が不一致です")
    return parts


def attribution(values, names):
    """全入替順の限界差を平均し、最小と最大も残す。未定義の状態を 0 としない。"""
    n = len(names)
    if n < 1 or len(values) != 2**n or len(set(names)) != n:
        raise ValueError("全ての組合せが必要です")
    if not np.isfinite(values).all():
        return {}
    out = {}
    for j, name in enumerate(names):
        differences = []
        mean = 0.0
        for mask in range(len(values)):
            if mask & (1 << j):
                continue
            d = values[mask | (1 << j)] - values[mask]
            differences.append(d)
            mean += d / (n * math.comb(n - 1, mask.bit_count()))
        out[name] = mean, min(differences), max(differences)
    if not np.isclose(sum(v[0] for v in out.values()), values[-1] - values[0], atol=1e-12, rtol=1e-10):
        raise ValueError("差の総和が一致しません")
    return out


def midsurface(d):
    """上下面から同じ材料列の実際の中央節点へ。骨の節点には対応を持たせない。"""
    if not d.case.layers or d.case.layers % 2:
        raise ValueError("厚さ方向の層数は正の偶数に限ります")
    mid = np.full(d.n, -1, dtype=int)
    for sheet in d.sheets.values():
        mid[sheet.nodes[[0, -1]] - 1] = sheet.nodes[d.case.layers // 2] - 1
    return mid


def for_pair(a, b, ma, mb, key, i, j):
    xa, xb = a.x + a.f["displacement", 0][i], b.x + b.f["displacement", 0][j]
    base = []
    parts = {"mid": {}}
    for side, name in enumerate(("primary", "secondary")):
        ca, cb = a.par[key][side + 1], b.par[key][side + 1]
        if not np.array_equal(a.x[ca], b.x[cb]):
            raise ValueError("二つの表面の参照形状が一致しません")
        left, right = ma[ca], mb[cb]
        x, y = xa[ca], xb[cb]
        base.append(x)
        if (left < 0).all() and (right < 0).all():
            if side != 1 or ca.shape[-1] != 3 or not np.allclose(x, y, atol=1e-6, rtol=0):
                raise ValueError("剛体面またはその運動の不一致")
            parts["mid"][side] = y - x
            continue
        if (left < 0).any() or (right < 0).any() or not np.array_equal(a.x[left], b.x[right]):
            raise ValueError("材料中央面の位置が不一致です")
        mid, length, tilt = motion(x, y, xa[left], xb[right])
        parts["mid"][side] = mid
        parts[name + "_length"] = {side: length}
        parts[name + "_tilt"] = {side: tilt}
    return base, parts


def p95(z, k=1.0):
    return percentile95((z[:, 1] * k)[None], z[None, :, 0])[0]


def swapped(base, parts, b, key, j):
    """幾何を入れ替える。同じ再構成を P95 と面積の内訳で使用する。"""
    size = 1 << len(parts)
    for mask in range(size):
        geom = base.copy()
        for bit, offsets in enumerate(parts.values()):
            if mask & (1 << bit):
                for side, value in offsets.items():
                    geom[side] = geom[side] + value
        # 最後は保存値そのものを使う。再加算の丸めで面の境界が動くのを避ける。
        if mask == size - 1:
            points = b.x + b.f["displacement", 0][j]
            exact = [points[ids] for ids in b.par[key][1:3]]
            if not all(np.allclose(u, v, atol=1e-12, rtol=1e-12) for u, v in zip(geom, exact, strict=True)):
                raise ValueError("表面を復元できません")
            geom = exact
        yield geom


def split(section, a, b, ma, mb, key, i, j):
    base, parts = for_pair(a, b, ma, mb, key, i, j)
    ka, kb = a.par[key][3], b.par[key][3]
    radius = a.par[key][4]
    if radius != b.par[key][4]:
        raise ValueError("探索距離が一致しません")
    f, g = (p95(model.calc(key, step, 0)) for model, step in ((a, i), (b, j)))
    samples = []
    size = 1 << len(parts)
    for geom in swapped(base, parts, b, key, j):
        z = section(*geom, 8, radius)
        samples.append((p95(z, ka), p95(z, kb)))
    values = np.array(samples).mean(axis=1)
    aa, ab = samples[0]
    ba, bb = samples[-1]
    row = dict(
        first_p95_MPa=f,
        second_p95_MPa=g,
        first_frozen_MPa=aa,
        second_frozen_MPa=bb,
        integration_MPa=(g - bb) - (f - aa),
        direct_stiffness_MPa=((ab - aa) + (bb - ba)) / 2,
        equilibrated_shape_MPa=values[-1] - values[0],
        combinations=size,
        missing=int(np.isnan(values).sum()),
    )
    for name, offsets in parts.items():
        row[name + "_max_mm"] = max(np.linalg.norm(offset, axis=-1).max() for offset in offsets.values())
    for name, (mean, low, high) in attribution(values, list(parts)).items():
        row[name + "_MPa"] = mean
        row[name + "_min_MPa"] = low
        row[name + "_max_MPa"] = high
    return row


def compare(a, b, section, *, all_steps=False, axis="solid_layers"):
    c, f = a.d.case, b.d.case
    check_surface_axis(c, f, axis)
    ma, mb = midsurface(a.d), midsurface(b.d)
    poses, steps = [], []
    for (p, i), (q, j) in zip(a.frames(None), b.frames(None), strict=True):
        if p != q:
            raise ValueError("姿勢が一致しません")
        poses.append((p[0] == "e", float(p[1:])))
        steps.append((i, j))
    for key in a.par:
        x = np.array([p95(a.calc(key, i, 0)) for i, _ in steps])
        y = np.array([p95(b.calc(key, j, 0)) for _, j in steps])
        diff = curve(x, y, 0.05, 0.001, "pressure", poses)
        if not diff["defined"]:
            continue
        peak = np.nanargmax(np.abs(x - y))
        for n in range(len(poses)) if all_steps else [peak]:
            reverse, angle = poses[n]
            yield dict(
                axis=axis,
                first=c.key,
                second=f.key,
                contact=key,
                phase="extension" if reverse else "flexion",
                angle_deg=angle,
                at_peak=n == peak,
                peak_relative=diff["relative"],
                **split(section, a, b, ma, mb, key, *steps[n]),
                first_xplt=a.info["files"]["solve.xplt"],
                second_xplt=b.info["files"]["solve.xplt"],
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("coarse", type=Path)
    p.add_argument("fine", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--all-steps", action="store_true")
    p.add_argument("--axis", choices=SURFACE_AXES, default="solid_layers", help="共通の主面で変えた唯一の条件")
    args = p.parse_args()
    module = runpy.run_path(str(Path(__file__).with_name("check-pip-quadrature.py")))
    a, b = (module["Frozen"](job) for job in (args.coarse, args.fine))
    rows = list(compare(a, b, module["sections"], all_steps=args.all_steps, axis=args.axis))
    if not rows:
        raise ValueError("両方で接触している姿勢がありません")
    with args.out.open("x", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
