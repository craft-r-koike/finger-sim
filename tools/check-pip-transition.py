"""付着層で基質と引張線維の移行を独立に替え、材料・変形場・最大応力位置の寄与を測る。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import pressure_split, rim_field

peak = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-peak.py")))


def organize(inputs):
    """変えるのは基質・線維の分率のみ。幾何・格子・支持と接触の候補は同じにする。"""
    matrix = {}
    original = None
    d = set()
    for (model, x, tau), options, digest, row in inputs:
        config = dict(options)
        a, b = (config.pop(k) for k in ("matrix_depth", "fiber_depth"))
        index = int(a > 0) + 2 * int(b > 0)
        d.update(v for v in (a, b) if v)
        if index in matrix or original is not None and original != config:
            raise ValueError("材料以外の対照条件が異なるか重複があります")
        original = config
        matrix[index] = model, x, tau, digest, row
    if set(matrix) != set(range(4)) or len(d) != 1:
        raise ValueError("同じ遷移厚さで基質と線維を切り替えた4組が必要です")
    first = matrix[0][0]
    g = first.blocks[1]
    for model, x, *_ in matrix.values():
        h = model.blocks[1]
        if model.laws != first.laws or x.shape != first.X.shape or not np.isfinite(x).all():
            raise ValueError("材料定数・変位場の大きさが一致しません")
        for base, other, names in (
            (first, model, ("X", "grid", "mount")),
            (g, h, ("axis", "volume", "cells", "s", "depth")),
            (first.blocks[0], model.blocks[0], ("axis",)),
        ):
            if not all(np.array_equal(getattr(base, k), getattr(other, k)) for k in names):
                raise ValueError("参照位置・結合・積分点・材料軸が一致しません")
    return [matrix[i] for i in range(4)], d.pop()


def partition(table, *, separate_location=False):
    """旧・新の自己評価間の差を全順序で分ける。中間の二つの変形場は独立の対照。"""
    table = np.asarray(table, float)
    if table.shape[:2] != (4, 4) or table.ndim != 2 + int(separate_location) or not np.isfinite(table).all():
        raise ValueError("4組の変位と4材料の組合せが必要です")
    labels = ("matrix", "fiber", "deformation")
    # 格子は同じ。順序は基質、線維、変形場。各軸の 0/1 は旧/新。
    cube = table[[0, 3]].reshape((2, 2, 2, -1)).transpose(2, 1, 0, 3)
    if separate_location:
        i, j = (int(table[k, k].argmax()) for k in (0, 3))
        cube = cube[..., [i, j]]
        labels += ("station",)
    else:
        cube = cube[..., 0]
    result = pressure_split.path_terms(cube, labels, unit="")
    values = np.array([table[k, k] for k in range(4)])
    if separate_location:
        values = values.max(1)
    old, m, f, new = values
    if not np.isclose(sum(result[k] for k in labels), new - old, rtol=1e-11, atol=1e-11):
        raise ArithmeticError("全組合せの和が一致しません")
    return dict(
        base=old, matrix_only=m, fiber_only=f, both=new, change=new - old, interaction=new - m - f + old, **result
    )


def compare(cases):
    g = cases[0][0].blocks[1]
    weights = g.volume
    total = weights.sum()
    shear = np.empty((4, 4, weights.size))
    energy = np.empty((4, 4))
    rows = []
    errors = np.zeros(2)
    for i, (_, x, expected, source, saved) in enumerate(cases):
        previous = None
        check = np.zeros((2, *weights.shape))
        for k, (model, _, _, law, _) in enumerate(cases):
            b = model.blocks[1]
            J, axial, tau, W, _ = b.field(x, 6.0, 0.0, model.factors[1])
            if not (
                np.isfinite(J).all()
                and J.min() > 0
                and np.isfinite(axial).all()
                and np.isfinite(W).all()
                and np.isfinite(tau).all()
            ):
                raise ValueError("評価できない材料点があります")
            if previous is not None and not np.array_equal(previous, J):
                raise ValueError("同じ変位で体積比が一致しません")
            previous = J
            check += (1 if k in (0, 3) else -1) * np.stack((W, axial))
            shear[i, k] = tau.ravel()
            energy[i, k] = (weights * W).sum()
            maximum = b.extreme(tau)
            mean = (weights * tau).sum() / total
            if i == k:
                for computed, target in (
                    (tau.max(), expected),
                    (mean, float(saved["support_mean_shear_MPa"])),
                    (energy[i, k], float(saved["support_energy_N_mm"])),
                ):
                    if not np.isclose(computed, target, rtol=1e-10, atol=1e-11):
                        raise ValueError("元の材料・変位で保存した応力またはエネルギーを復元できません")
            # 各組の極大点は別の HEX8 写像で再計算する。
            e, j = np.unravel_index(int(tau.argmax()), tau.shape)
            q = rim_field.support_points(model, e, e + 1)[j : j + 1]
            a = rim_field.sample(model, x, q, np.zeros_like(q, bool))
            for name, values in (("J", J), ("axial_MPa", axial), ("energy_MPa", W), ("shear_MPa", tau)):
                if not np.isclose(a[name][0], values[e, j], rtol=1e-9, atol=1e-9):
                    raise ValueError(f"材料位置から最大点を復元できません {name}")
            rows.append(
                dict(
                    motion=i,
                    material=k,
                    motion_trial=source,
                    material_trial=law,
                    peak_MPa=maximum["value"],
                    mean_MPa=mean,
                    energy_N_mm=energy[i, k],
                    volume_mm3=total,
                    element=e + 1,
                    gp=j,
                    s=q[0, 0],
                    width=q[0, 1],
                    depth=q[0, 2],
                    J=J[e, j],
                    axial_MPa=axial[e, j],
                    energy_MPa=W[e, j],
                )
            )
        errors = np.maximum(errors, np.abs(check).max(axis=(1, 2)))
    # 基質と線維を独立に足すので、一定変形下のエネルギーと応力成分の交互作用はゼロ。
    # 応力の大きさと最大値の位置にはこの関係を課さない。
    if max(errors) > 1e-9:
        raise ArithmeticError("同じ変形場におけるエネルギー・軸応力の加法性が失われました")
    for row in rows:
        i, k = row["motion"], row["material"]
        for index, label in ((0, "base"), (3, "both")):
            row[label + "_station_MPa"] = shear[i, k, shear[index, index].argmax()]
    summary = [
        dict(measure="peak_stations_MPa", **partition(shear, separate_location=True)),
        dict(measure="peak_MPa", **partition(shear.max(axis=2))),
        dict(measure="mean_MPa", **partition(shear @ weights.ravel() / total)),
        dict(measure="energy_N_mm", **partition(energy)),
    ]
    return rows, summary, dict(points=weights.size, energy_error_MPa=errors[0], axial_error_MPa=errors[1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    for k in ("bases", "wall", "verified"):
        p.add_argument("--" + k, nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if len(a.wall) != 4 or a.out.exists():
        p.error("4種類の保存結果と新しい出力先を指定してください")
    field = peak["field"]
    parent = field["api"]["read"](a.parent)
    bases = {worker.digest(d / "source.json"): d for d in a.bases}
    verified = peak["gradient"]["wall_index"](a.verified)

    def load(d):
        (row,) = field["table"](d / "responses.csv")
        return (*peak["get"](parent, d, bases, verified), row)

    cases, depth = organize(load(d) for d in a.wall)
    rows, summary, report = compare(cases)
    a.out.mkdir(parents=True)
    files = {}
    for name, results in (("transition-fields.csv", rows), ("transition-split.csv", summary)):
        file = a.out / name
        with file.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
        files[name] = worker.digest(file)
    report.update(parent=parent[0].key, depth=depth, files=files, tip=cases[0][0].tip)
    (a.out / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
    for r in summary:
        print(r["measure"], r["change"], r["matrix"], r["fiber"], r["deformation"], r.get("station", 0))


if __name__ == "__main__":
    main()
