"""同じ主面分割で面圧 P95 が変わった理由を分ける。求解結果の判定値は置き換えない。"""

from __future__ import annotations

import argparse
import csv
import runpy
from collections import defaultdict
from pathlib import Path

import numpy as np

from fingersim.fem.pip.comparison import curve
from fingersim.fem.pip.metrics import percentile95
from fingersim.fem.pip.pressure import SURFACE_AXES, check_surface_axis


def quantile(p, w):
    if np.any(w <= 0) or not len(w):
        raise ValueError("正の面積を持つ面だけを指定してください")
    order = p.argsort()
    c = np.cumsum(w[order])
    return order[np.searchsorted(c, 0.95 * c[-1])]


def state(values):
    area, total = values[:, :2].T
    if not np.isfinite(values[:, :2]).all() or np.any(area < 0) or np.any(total < 0) or np.any(total[area == 0] > 0):
        raise ValueError("接触荷重と面積が不正です")
    use = area > 0
    p = np.divide(total, area, where=use, out=np.full_like(area, np.nan, dtype=float))
    if not use.any():
        return p, None
    k = np.flatnonzero(use)[quantile(p[use], area[use])]
    if percentile95(total[None], area[None])[0] != p[k]:
        raise ValueError("P02 と異なる P95 を検出しました")
    return p, k


def decomposition(a, b):
    """接触面の出入りと、共通の面での圧・重みの寄与。混合値は診断専用。"""
    if len(a) != len(b):
        raise ValueError("主面数が不一致です")
    p, i = state(a)
    q, j = state(b)
    w, v = a[:, 0], b[:, 0]
    row = {}
    for prefix, k, z, press in [("first", i, a, p), ("second", j, b, q)]:
        row[prefix + "_p95_MPa"] = press[k] if k is not None else np.nan
        row[prefix + "_active"] = np.count_nonzero(z[:, 0])
        row[prefix + "_normal_N"] = np.sum(z[:, 1])
        row[prefix + "_area_mm2"] = np.sum(z[:, 0])
        if k is None:
            continue
        greater = z[press > press[k], 0].sum() / z[:, 0].sum()
        ties = z[press == press[k], 0].sum() / z[:, 0].sum()
        row[prefix + "_face"] = int(k) + 1
        row[prefix + "_share_above"] = greater
        row[prefix + "_share_through"] = greater + ties
        row[prefix + "_face_force_N"] = z[k, 1]
        row[prefix + "_face_area_mm2"] = z[k, 0]
    common = (w > 0) & (v > 0)
    row["common_active"] = np.count_nonzero(common)
    if i is None or j is None:
        return row
    row["switched"] = bool(i != j)
    row["signed_change_MPa"] = q[j] - p[i]
    if not common.any():
        return row

    # 交集合上の四通りの P95。圧と重みの置換順に依存しないよう両順序を平均。
    def value(x, weights):
        return x[common][quantile(x[common], weights[common])]

    aa, ab, ba, bb = value(p, w), value(p, v), value(q, w), value(q, v)
    row.update(
        common_first_p_MPa=aa,
        common_second_p_MPa=bb,
        first_p_second_area_MPa=ab,
        second_p_first_area_MPa=ba,
        changed_set_MPa=(aa - p[i]) + (q[j] - bb),
        pressure_values_MPa=((ba - aa) + (bb - ab)) / 2,
        area_weights_MPa=((ab - aa) + (bb - ba)) / 2,
    )
    if not np.isclose(
        sum(row[k] for k in ("changed_set_MPa", "pressure_values_MPa", "area_weights_MPa")),
        row["signed_change_MPa"],
        atol=1e-12,
        rtol=1e-10,
    ):
        raise ValueError("P95 への面圧・面積・出入りの寄与の和が一致しません")
    if common[i]:
        # 元の順位面を追い、F/A の分子・分母の変化と、別の順位面への交代を分ける。
        load = (b[i, 1] - a[i, 1]) * (1 / v[i] + 1 / w[i]) / 2
        area = (b[i, 1] + a[i, 1]) * (1 / v[i] - 1 / w[i]) / 2
        switch = q[j] - q[i]
        if not np.isclose(load + area + switch, q[j] - p[i], atol=1e-11, rtol=1e-9):
            raise ValueError("面単位の分解が不一致です")
        row.update(
            tracked_pressure_MPa=q[i],
            tracked_force_N=b[i, 1],
            tracked_area_mm2=b[i, 0],
            tracked_load_contribution_MPa=load,
            tracked_area_contribution_MPa=area,
            face_switch_MPa=switch,
        )
    return row


def fixed_field_split(a, b, ap, bp, ka, kb):
    """同じ姿勢での P95 差を、積分・変位場・直接の係数差に分ける。

    変位場は係数と求積法の変化を含めて再平衡した結果である。混合した値は
    ペナルティ法線則を適用しただけで、独立した釣り合い解ではない。
    """
    if any(len(k) != len(a) or np.any(k <= 0) or not np.isfinite(k).all() for k in (ka, kb)):
        raise ValueError("各主面の正の法線剛性が必要です")

    def p95(z, scale=1.0):
        return percentile95((z[:, 1] * scale)[None], z[None, :, 0])[0]

    x, y, aa, bb = map(p95, (a, b, ap, bp))
    if not np.isfinite([x, y, aa, bb]).all():
        return {}
    ab, ba = p95(ap, kb / ka), p95(bp, ka / kb)
    integration = (y - bb) - (x - aa)
    direct = ((ab - aa) + (bb - ba)) / 2
    motion = ((ba - aa) + (bb - ab)) / 2
    if not np.isclose(integration + direct + motion, y - x, rtol=1e-10, atol=1e-12):
        raise ValueError("固定変位での P95 分解が一致しません")
    return dict(
        first_frozen_MPa=aa,
        second_frozen_MPa=bb,
        first_frozen_second_k_MPa=ab,
        second_frozen_first_k_MPa=ba,
        integration_MPa=integration,
        direct_stiffness_MPa=direct,
        equilibrated_shape_MPa=motion,
    )


def location(m, key, row, part):
    """主面の参照位置は四隅の平均。骨側の接触には複数の組織が含まれる。"""
    face = row.get(part + "_face")
    if face is None:
        return {}
    _, nodes, _, k, _ = m.par[key]
    xyz = m.x[nodes[face - 1]].mean(axis=0)
    c = m.d.case
    if c.volar and key != "fds_p2":
        tissue = "a3" if key == "fdp_a3" else key.removesuffix("_fdp")
    else:
        start = 0
        for tissue, sheet in m.d.sheets.items():
            if c.volar and not tissue.startswith("fds_"):
                continue
            w, length = np.array(sheet.reference.shape[1:3]) - 1
            start += w * (length - int(c.volar))
            if face <= start:
                break
        else:
            raise ValueError("接触面の組織が見つかりません")
    return {
        part + "_tissue": tissue,
        part + "_k_MPa_per_mm": k[face - 1],
        **{f"{part}_reference_{axis}_mm": value for axis, value in zip("xyz", xyz, strict=True)},
    }


def peaks(left, right, *, all_steps=False, axis="solid_layers"):
    first, second = left.d.case, right.d.case
    check_surface_axis(first, second, axis)
    by_key = defaultdict(list)
    for key in left.par:
        a, b = (m.x[m.par[key][1]] for m in (left, right))
        if not np.array_equal(a, b):
            raise ValueError("主面の番号と初期位置が不一致です")
    for (pose, i), (other, j) in zip(left.frames(None), right.frames(None), strict=True):
        if pose != other:
            raise ValueError("姿勢の不一致")
        for key in left.par:
            a, b = left.calc(key, i, 0), right.calc(key, j, 0)
            ap, bp = left.section(key, i, 8), right.section(key, j, 8)
            for method, u, v in (
                ("solver", a, b),
                ("frozen_8", ap, bp),
                ("reproject_first", a, ap),
                ("reproject_second", b, bp),
            ):
                row = decomposition(u, v)
                if method == "solver":
                    row.update(fixed_field_split(a, b, ap, bp, left.par[key][3], right.par[key][3]))
                row.update(location(right if method == "reproject_second" else left, key, row, "first"))
                row.update(location(left if method == "reproject_first" else right, key, row, "second"))
                by_key[key, method].append(
                    dict(
                        axis=axis,
                        first=first.key,
                        second=second.key,
                        contact=key,
                        method=method,
                        phase="flexion" if pose[0] == "f" else "extension",
                        angle_deg=float(pose[1:]),
                        **row,
                    )
                )
    for seq in by_key.values():
        x, y = (np.array([r[k + "_p95_MPa"] for r in seq]) for k in ("first", "second"))
        points = [(r["phase"] == "extension", r["angle_deg"]) for r in seq]
        diff = curve(x, y, 0.05, 0.001, "pressure", points)
        if not diff["defined"]:
            continue
        valid = np.isfinite(x) & np.isfinite(y)
        switch_count = sum(r.get("switched", False) for r in seq)
        peak = np.nanargmax(abs(x - y))
        for n in range(len(seq)) if all_steps else [peak]:
            yield dict(
                **seq[n],
                at_peak=n == peak,
                peak_abs_MPa=diff["max_abs"],
                reference_peak_MPa=diff["reference_peak"],
                peak_relative=diff["relative"],
                common_poses=valid.sum(),
                one_sided_poses=diff["unmatched"],
                switched_poses=switch_count,
                first_xplt=left.info["files"]["solve.xplt"],
                second_xplt=right.info["files"]["solve.xplt"],
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("coarse", type=Path)
    p.add_argument("fine", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--all-steps", action="store_true")
    p.add_argument("--axis", choices=SURFACE_AXES, default="solid_layers", help="共通の主面で変えた唯一の条件")
    args = p.parse_args()
    frozen = runpy.run_path(str(Path(__file__).with_name("check-pip-quadrature.py")))["Frozen"]
    rows = list(peaks(frozen(args.coarse), frozen(args.fine), all_steps=args.all_steps, axis=args.axis))
    if not rows:
        raise ValueError("両方で接触している姿勢がありません")
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
