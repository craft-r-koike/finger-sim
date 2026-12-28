"""保存した主面上の圧力と HEX8 の変形から算出した面直応力を比較。P02 の面圧指標は変更しない。"""

from __future__ import annotations

import argparse
import csv
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip.constitutive import material
from fingersim.fem.pip.edge_contact import Contact
from fingersim.fem.pip.pressure import pressure_interval
from fingersim.fem.pip.traction import Skin, accumulate, reduce_fields

quad = runpy.run_path(str(Path(__file__).with_name("check-pip-quadrature.py")))


def neighbors(model):
    """主面の節点列から隣接する HEX8 を探す。向きと面の順序も検査する。"""
    d = model.d
    if d.case.reverse or not d.case.section_order:
        raise ValueError("通常向き・区間積分で求解した立体が対象です")
    sides = {}
    for name, s in d.sheets.items():
        n = s.nodes
        cells = np.array([v.text.split(",") for v in d.mesh.find(f"Elements[@name='{name}']")], int) - 1
        start, end, law = material(d.mat.find(f"material[@name='{name}']"))
        for bottom in (True, False):
            face = s.surface(bottom).reshape(-1, 4) - 1
            adjacent = cells[: len(face)] if bottom else cells[-len(face) :]
            axis = model.x[adjacent[:, end]] - model.x[adjacent[:, start]]
            axis /= np.linalg.norm(axis, axis=1, keepdims=True)
            oriented = adjacent[:, ::-1] if bottom else adjacent
            if len(n) < 2 or not np.array_equal(face, oriented[:, 4:]):
                raise ValueError("主面の節点番号と立体表面が一致しません")
            for v, cell, fiber in zip(face, oriented, axis, strict=True):
                key = tuple(v)
                if key in sides:
                    raise ValueError("同じ面に複数の立体が隣接します")
                sides[key] = cell, fiber, law, name
    return {
        k: tuple(map(np.asarray, zip(*(sides[tuple(face)] for face in faces), strict=True)))
        for k, (_, faces, *_) in model.par.items()
    }


def rows(model, steps, orders, whole_order):
    neighbors_by_pair = neighbors(model)
    for step, frame in model.frames(steps):
        x = model.x + model.f["displacement", 0][frame]
        for order in orders:
            active = set()
            for key, (_, a, b, eps, radius) in model.par.items():
                raw = model.calc(key, frame, 0)
                solver = pressure_interval(raw[:, 0], raw[:, 1])
                pts = quad["sections"](x[a], x[b], order, radius, mapping=True)
                row = dict(
                    id=model.d.case.key,
                    xplt_sha256=model.info["files"]["solve.xplt"],
                    step=step,
                    angle_deg=model.d.angles[frame],
                    contact=key,
                    order=order,
                    whole_order=whole_order,
                    samples=len(pts),
                    solver_p95_MPa=solver and solver["p95_MPa"],
                    solver_face=solver and solver["face_id"],
                    solver_load_N=raw[:, 1].sum(),
                    solver_area_mm2=raw[:, 0].sum(),
                )
                if len(pts):
                    primary = pts[:, 4].astype(int)
                    for start in range(0, len(pts), 32768):
                        Contact.project(x, a, b, None, eps, pts[start : start + 32768])
                    ids, idx = np.unique(primary, return_inverse=True)
                    faces = set(map(tuple, a[ids]))
                    if len(faces) != len(ids) or active.intersection(faces):
                        raise ValueError("同じ主面に複数の接触荷重があります")
                    active.update(faces)
                    cells, fibers, constants, names = neighbors_by_pair[key]
                    skin = Skin(model.x[cells[ids]], x[cells[ids]], fibers[ids], constants[ids])
                    da, p = pts[:, 2], eps[primary] * pts[:, 3]
                    fields = accumulate(skin, idx, *pts[:, :2].T, da, p, order=whole_order)
                    area, load = (np.bincount(primary, weights=w, minlength=len(a)) for w in (da, da * p))
                    p95 = pressure_interval(area, load)
                    picked = int(np.searchsorted(ids, p95["face_id"] - 1))
                    if ids[picked] + 1 != p95["face_id"]:
                        raise ValueError("順位面の番号が不一致です")
                    row.update(
                        faces=len(ids),
                        area_max_err_mm2=max(abs(area - raw[:, 0])),
                        load_max_err_N=max(abs(load - raw[:, 1])),
                        p95_MPa=p95["p95_MPa"],
                        face=p95["face_id"],
                        tissue=names[ids[picked]],
                    )
                    for prefix, selector in (("all", slice(None)), ("rank", picked)):
                        row.update({prefix + "_" + k: v for k, v in reduce_fields(fields, selector).items()})
                    if not np.isclose(row["rank_pressure_MPa"], row["p95_MPa"], rtol=1e-11, atol=1e-12):
                        raise ValueError("法線圧力を積分した平均と面圧が不一致です")
                yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", nargs="+")
    p.add_argument("--orders", nargs="+", choices=(2, 4, 8), type=int, default=[4, 8])
    p.add_argument("--whole-order", choices=(4, 8, 16), type=int, default=8)
    args = p.parse_args()
    model = quad["Frozen"](args.job)
    result = list(rows(model, args.steps, args.orders, args.whole_order))
    with args.out.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in result for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    print(model.d.case.key, len(result), sum(bool(r["samples"]) for r in result))


if __name__ == "__main__":
    main()
