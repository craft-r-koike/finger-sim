"""主面を交換したときの面圧。配置、接触の投影、平均する区画の三つを交換して全順序で比較する。"""

from __future__ import annotations

import argparse
import csv
import runpy
from dataclasses import asdict
from itertools import permutations
from pathlib import Path

import numpy as np

from fingersim.fem.pip.edge_contact import Contact
from fingersim.fem.pip.pressure import pressure_interval

quad = runpy.run_path(str(Path(__file__).with_name("check-pip-quadrature.py")))
AXES = ("motion", "projection", "grouping")


def effects(cube):
    """0b100 は配置だけ、0b010 は投影だけ、0b001 は平均する面だけを変更。"""
    if len(cube) != 8:
        raise ValueError("比較には 8 条件が必要です")
    # 未接触時の面圧は定義しない。接触消失をゼロに置き換えた内訳は作らない。
    if None in cube:
        return dict.fromkeys(AXES)
    delta = np.zeros(3)
    for path in permutations(range(3)):
        k = 0
        for j in path:
            q = k | (4 >> j)
            delta[j] += cube[q] - cube[k]
            k = q
    delta /= 6
    if not np.isclose(delta.sum(), cube[-1] - cube[0], atol=1e-11, rtol=1e-11):
        raise ValueError("面圧差の内訳が不整合です")
    return dict(zip(AXES, delta, strict=True))


def pair(a, b):
    c, d = a.d.case, b.d.case
    diff = {k for k, v in asdict(c).items() if v != getattr(d, k)}
    if (
        not diff
        or diff - {"reverse", "tensor_penalty", "nominal_penalty"}
        or not c.volar
        or not c.layers
        or not c.section_order
        or not np.array_equal(a.x, b.x)
        or a.par.keys() != b.par.keys()
    ):
        raise ValueError("同じ形状・材料・積分則・姿勢の掌側立体が必要です")
    for contact in a.par:
        _, p, q, k, r = a.par[contact]
        _, u, v, j, s = b.par[contact]
        flip = c.reverse != d.reverse and contact != "fds_p2"
        if flip:
            u, v = v, u
        if r != s or not np.array_equal(p, u) or not np.array_equal(q, v):
            raise ValueError("対応する表面・探索距離が異なります")
        if c.nominal_penalty and d.nominal_penalty and (np.ptp(k) or np.ptp(j) or k[0] != j[0]):
            raise ValueError("公称剛性が一定ではありません")
    return sorted(diff)


def grouped(count, index, area, load):
    values = [np.bincount(index, weights=t, minlength=count) for t in (area, load)]
    if len(values[0]) != count or not np.allclose(
        np.sum(values, axis=1), [area.sum(), load.sum()], rtol=1e-11, atol=1e-12
    ):
        raise ValueError("集計する面を替える操作で総量が変化しました")
    return values


def integrate(x, m, contact, order, flip):
    _, a, b, eps, radius = m.par[contact]
    pts = quad["sections"](x[a], x[b], order, radius, mapping=True)
    if len(pts):
        tr = Contact.project(x, a, b, None, eps, pts)
        primary = grouped(len(a), tr.primary, tr.area, tr.load)
        # 面積要素は積分した側のまま、所属する面番号だけ替える。
        alternate = grouped(len(b), tr.target, tr.area, tr.load) if flip else primary
        return primary, alternate, tr.error
    primary = np.zeros((2, len(a)))
    return primary, (np.zeros((2, len(b))) if flip else primary), 0.0


def evaluate(models, positions, frames, key, order):
    flip = models[0].d.case.reverse != models[1].d.case.reverse and key != "fds_p2"
    rows = [{} for _ in range(8)]
    scalars = {"p95_MPa": [], "load_N": [], "area_mm2": []}
    for h in range(2):
        for p, m in enumerate(models):
            main, other, error = integrate(positions[h], m, key, order, flip)
            for g in range(2):
                A, F = main if p == g else other
                interval = pressure_interval(A, F)
                i = 4 * h + 2 * p + g
                rev = models[g].d.case.reverse and key != "fds_p2"
                row = rows[i]
                row.update(
                    motion=h,
                    projection=p,
                    grouping=g,
                    grouping_face=("fdp" if rev else "a3" if key == "fdp_a3" else "fds"),
                    max_position_error_mm=error,
                    area_mm2=A.sum(),
                    load_N=F.sum(),
                    p95_MPa=interval and interval["p95_MPa"],
                    face_id=interval and interval["face_id"],
                    face_area_mm2=interval and interval["face_area_mm2"],
                    face_load_N=interval and interval["face_load_N"],
                )
                for k in scalars:
                    scalars[k].append(row[k])
                if h == p == g:
                    raw = m.calc(key, frames[h], 0)
                    original = pressure_interval(raw[:, 0], raw[:, 1])
                    row.update(
                        solver_area_mm2=raw[:, 0].sum(),
                        solver_load_N=raw[:, 1].sum(),
                        solver_p95_MPa=original and original["p95_MPa"],
                        solver_face=original and original["face_id"],
                        max_face_area_error_mm2=max(abs(A - raw[:, 0])),
                        max_face_load_error_N=max(abs(F - raw[:, 1])),
                    )
    pieces = []
    for name, cube in scalars.items():
        a, b = (rows[j]["solver_" + name] for j in (0, 7))
        delta = None if a is None or b is None else b - a
        correction = None if delta is None or cube[0] is None or cube[-1] is None else delta - (cube[-1] - cube[0])
        pieces.append(
            dict(
                quantity=name,
                first=a,
                second=b,
                solver_delta=delta,
                **effects(cube),
                reconstruction=correction,
                defined=sum(v is not None for v in cube),
            )
        )
    return rows, pieces


def check(first, second, orders, steps):
    a, b = models = tuple(quad["Frozen"](path, allow_reverse=True) for path in (first, second))
    diff = pair(a, b)
    provenance = dict(
        first_id=a.d.case.key,
        second_id=b.d.case.key,
        first_sha256=a.info["files"]["solve.xplt"],
        second_sha256=b.info["files"]["solve.xplt"],
        changed=" ".join(diff),
    )
    for (name, i), (other, j) in zip(a.frames(steps), b.frames(steps), strict=True):
        if name != other or abs(a.d.times[i] - b.d.times[j]) > 1e-6:
            raise ValueError("保存姿勢が不一致です")
        positions = [m.x + m.f["displacement", 0][n] for m, n in zip(models, (i, j), strict=True)]
        for key in a.par:
            for order in orders or (a.d.case.section_order,):
                prefix = dict(**provenance, step=name, angle_deg=float(name[1:]), contact=key, order=order)
                rows, parts = evaluate(models, positions, (i, j), key, order)
                yield [prefix | r for r in rows], [prefix | r for r in parts]
        print(name, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--orders", nargs="+", type=int, choices=(2, 4, 8))
    p.add_argument("--steps", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    for values in (args.orders, args.steps):
        if values and len(set(values)) != len(values):
            p.error("重複条件があります")
    series, parts = [], []
    for rows, pieces in check(args.first, args.second, args.orders, args.steps):
        series.extend(rows)
        parts.extend(pieces)
    args.out.mkdir(parents=True, exist_ok=False)
    for table, data in (("values", series), ("effects", parts)):
        with (args.out / f"direction-{table}.csv").open("x", newline="") as f:
            w = csv.DictWriter(f, list(dict.fromkeys(k for r in data for k in r)), lineterminator="\n")
            w.writeheader()
            w.writerows(data)


if __name__ == "__main__":
    main()
