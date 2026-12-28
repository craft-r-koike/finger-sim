"""両面積分で、主面入替時・出力精度変更時の全節点と、同じ組織の面ごとの量を照合。"""

from __future__ import annotations

import argparse
import csv
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np

from fingersim.fem.pip.pressure import pressure_interval

paired = runpy.run_path(str(Path(__file__).with_name("check-pip-paired.py")))
Frozen = paired["quad"]["Frozen"]


def align(a, b):
    """節点番号、向き、始点を含めて同じ面に限る。"""
    if a.shape != b.shape or a.ndim != 2 or len(a) == 0:
        raise ValueError("面の構成が異なります")
    cells = {tuple(row): i for i, row in enumerate(b)}
    if len(cells) != len(a) or len({tuple(row) for row in a}) != len(a):
        raise ValueError("同じ面が複数回現れています")
    try:
        return np.array([cells[tuple(row)] for row in a])
    except KeyError as exc:
        raise ValueError("同じ材料面への対応がありません") from exc


def error(a, b):
    if np.shape(a) != np.shape(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("欠落した出力または不正な値があります")
    return float(np.abs(a.astype(float) - b).max())


def rank(area, force):
    p = pressure_interval(area, force)
    if p is None:
        return None, None
    return p["p95_MPa"], p["face_id"]


def one(a, b):
    left, right = a.d.case, b.d.case
    if not left.paired_contact or not left.volar:
        raise ValueError("掌側の両面積分を指定してください")
    if right == replace(left, reverse=not left.reverse):
        axis = "reverse"
    elif right == replace(left, position_correction=not left.position_correction):
        axis = "position_correction"
    else:
        raise ValueError("入替と出力精度を一つずつ変更してください")
    if not np.array_equal(a.d.times, b.d.times) or not np.array_equal(a.x, b.x):
        raise ValueError("初期位置または全保存時刻が異なります")
    for model in (a, b):
        paired["check_hash"](model.info, model.d.case.contact_tangent != "standard")
        paired["coordinates"](model)
    info = dict(
        axis=axis,
        first=left.key,
        second=right.key,
        first_xplt=a.info["files"]["solve.xplt"],
        second_xplt=b.info["files"]["solve.xplt"],
    )
    links = []
    for key, (j, p, q, factor_a, radius_a) in a.par.items():
        jj, t, u, factor_b, radius_b = b.par[key]
        if radius_a != radius_b or np.ptp(factor_a) or np.ptp(factor_b) or factor_a[0] != factor_b[0]:
            raise ValueError("接触係数・探索距離の不一致")
        swap = int(axis == "reverse" and key != "fds_p2")
        for side in range(1 if key == "fds_p2" else 2):
            col = side ^ swap
            gids = (2 * j + 1 + side, 2 * jj + 1 + col)
            links.append((key, side, col, gids, align((p, q)[side], (t, u)[col])))
    for i, time in enumerate(a.d.times):
        base = info | dict(
            step=i,
            time=time,
            angle_deg=a.d.angles[i],
            phase="preload"
            if i < a.d.base_indices[left.preload]
            else "flexion"
            if i <= a.d.angles.argmax()
            else "extension",
            mandatory=bool(i in a.d.base_indices),
        )
        for var, name in (
            ("displacement", "u_mm"),
            ("fs front contact", "contact_N"),
            ("reaction forces", "reaction_N"),
        ):
            base["max_" + name] = error(a.f[var, 0][i], b.f[var, 0][i])
        for key, side, col, (first, second), ids in links:
            row = base | dict(pair=key, side=side, other_side=col)
            variables = {}
            for name in paired["KEYS"]:
                if name == "normal slip x" and not left.slip_x:
                    continue
                x = a.f["fs " + name, first][i, :, 0].astype(float)
                y = b.f["fs " + name, second][i, ids, 0].astype(float)
                # 両面の滑りは各組織に作用する側の符号で保存される。同じ組織で比較する。
                variables[name] = (x, y)
                row["max_" + name.replace(" ", "_")] = error(x, y)
            for j, tag in enumerate(("first", "second")):
                area = variables["contact area"][j]
                load = variables["normal load"][j]
                p, face = rank(area, load)
                row.update(
                    {tag + "_MPa": p, tag + "_face": face, tag + "_area_mm2": area.sum(), tag + "_N": load.sum()}
                )
            row["active_match"] = (row["first_MPa"] is None) == (row["second_MPa"] is None)
            row["rank_match"] = row["first_face"] == row["second_face"]
            if row["first_MPa"] is not None and row["second_MPa"] is not None:
                row["same_side_MPa"] = row["second_MPa"] - row["first_MPa"]
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(one(*(Frozen(p, allow_reverse=True, allow_paired=True) for p in (args.a, args.b))))
    with args.out.open("x", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(
        len(rows),
        "rows",
        sum(not r["active_match"] for r in rows),
        "active changes",
        sum(not r["rank_match"] for r in rows),
        "face changes",
    )
    for k in [*filter(lambda k: k.startswith("max_"), rows[0]), "same_side_MPa"]:
        print(k, max(abs(r.get(k, 0)) for r in rows))


if __name__ == "__main__":
    main()
