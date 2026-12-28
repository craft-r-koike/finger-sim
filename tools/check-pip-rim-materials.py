"""中央索付着部で積分区画を全材料に揃え、支持層の全域最大と同じ材料点の変化を検算する。"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, pressure_split, rim_envelope, rim_subcells

here = Path(__file__).parent
bounds = runpy.run_path(str(here / "check-pip-shear-envelope.py"))
solver = bounds["solver"]
basis, contact = solver["basis"], solver["contact"]
transition = runpy.run_path(str(here / "check-pip-transition.py"))
names = ("plain", "matrix", "fiber", "both")


def shared_rule(parent, triples, ratio):
    """照合済みの4組から共通の幾何と最も急な体積変化に適合する1個の積分則を選ぶ。"""
    seeds = []
    for base, wall, verify in triples:
        m, x, _, params, head = basis["load"](parent, wall, base, verify)
        settings = dict(params["settings"], contact=params["parameters"])
        seeds.append(((m, x, head["peak_MPa"]), settings, head["hash"], (base, wall, verify)))
    ordered, thickness = transition["organize"](seeds)
    m = ordered[0][0]
    if any(not np.array_equal(model.movable, m.movable) for model, *_ in ordered):
        raise ValueError("支持条件が違います")
    members = [q[3] for q in ordered]
    if len(set(members)) != len(names):
        raise ValueError("初期値が重複しています")
    x, *others = [q[1] for q in ordered]
    plan = rim_subcells.partition(m.blocks[1], x, ratio, others=others)
    return (plan, members), thickness, [q[4] for q in ordered]


def partition(tau, old, new):
    """2つの自己評価点の差を、材料の2成分・変形場・評価位置に分ける。"""
    if tau.shape != (4, 4, 4) or not np.isfinite(tau).all() or not 0 <= old < new < 4:
        raise ValueError("4組の同一位置での計測と有効な比較対が必要です")
    cube = np.empty((2, 2, 2, 2))
    for matrix, fiber, motion, station in np.ndindex(cube.shape):
        # 基質だけを変える場合など、両側に共通のビットはその値を維持する。
        material = ((new if matrix else old) & 1) | ((new if fiber else old) & 2)
        cube[matrix, fiber, motion, station] = tau[new if motion else old, material, new if station else old]
    keys = ("matrix", "fiber", "motion", "station")
    result = pressure_split.path_terms(cube, keys)
    a, b = tau[old, old, old], tau[new, new, new]
    if not np.isclose(sum(result[k + "_MPa"] for k in keys), b - a, atol=1e-10, rtol=1e-11):
        raise ArithmeticError("最大点での応力差の復元に失敗しました")
    return dict(first=names[old], second=names[new], first_MPa=a, second_MPa=b, change_MPa=b - a, **result)


def evaluate(model, motions, stations):
    """評価点が共有面や隅でも、最大を与えた要素の側から片側の極限を取る。"""
    height = model.X[model.mount[-1], 2] - model.X[model.mount[0], 2]
    if tuple(model.laws[1]) != (6, 0.3, 0):
        raise ValueError("支持層の基準材料が異なります")
    return [
        [
            rim_envelope.witness(model.blocks[1], y, 6, model.profile, height, s["element"] - 1, s["local"])
            for s in stations
        ]
        for y in motions
    ]


def contrasts(data, peaks):
    """data は材料、変形場、評価点の順。出力 CSV は各軸を区別する。"""
    rows = []
    tau, energy, axial = np.empty((3, 4, 4, 4))
    for k, i, j in np.ndindex(4, 4, 4):
        value = data[k][i][j]
        tau[i, k, j], energy[i, k, j], axial[i, k, j] = (value[q] for q in ("shear_MPa", "energy_MPa", "axial_MPa"))
        # 同一格子の同じ片側で評価したことを参照位置と現在位置でも検証する。
        point = peaks[j]
        ref = data[0][i][j]
        if (
            point["element"] != value["element"]
            or point["local"] != value["local"]
            or not np.array_equal(value["reference_mm"], point["reference_mm"])
            or not np.array_equal(value["current_mm"], ref["current_mm"])
            or value["J"] != ref["J"]
            or value["stretch"] != ref["stretch"]
        ):
            raise ValueError("同じ格子の材料点または運動が一致しません")
        if i == j == k and value != point:
            raise ValueError("保存した最大点を復元できません")
        rows.append(
            dict(
                motion=names[i],
                material=names[k],
                station=names[j],
                **{a: b for a, b in value.items() if not isinstance(b, list)},
            )
        )
    for v in (energy, axial):
        if not np.allclose(v[:, 0] + v[:, 3], v[:, 1] + v[:, 2], rtol=1e-11, atol=1e-9):
            raise ValueError("一定変形下での材料の加法性が失われています")
    effects = [partition(tau, a, b) for a, b in ((0, 1), (0, 2), (0, 3), (1, 3), (2, 3))]
    return rows, effects


def solve(a, common, src, name):
    base, wall, verified = src
    child = argparse.Namespace(
        parent=a.parent,
        base=base,
        wall=wall,
        verified=verified,
        central=a.central,
        support=a.support,
        ratio=a.ratio,
        verbose=a.verbose,
        replay=a.replay / name if a.replay else None,
        out=a.out / name,
    )
    if solver["resolve"](child, common=common):
        raise ValueError(f"{name} が求解後の検査を通過しませんでした")
    return child.out


def check(parent, src, folder, rules, common):
    """求解器とは別の写像で材料内力、接触条件、応力範囲を確認する。"""
    base, wall, verify = src
    m, x, mu, params, head = basis["load"](parent, wall, base, verify)
    plan, members = common
    signature = dict(plan.signature(), members=members)
    d, y, nu = solver["replay_data"](folder, head, params, rules, x, mu, signature)
    cfg = dict(params["parameters"])
    cfg.pop("audit")
    h = fold.RimEdges(m.X, m.grid, m.mount, **cfg)
    i = params["settings"]["step"]
    (record,) = contact["read"](folder / "responses.csv")
    if d["violations"] or d["steps"] != int(record["iterations"]):
        raise ValueError("独立検査の対象と反復数または判定が一致しません")
    row, point = bounds["audit"](m, h, y, nu, m.interpolate(parent[5][i]), i, record, rules, 1e-4, plan)
    row.update(
        source=worker.digest(folder / "diagnostic.json"),
        ratio=plan.ratio,
        regions=len(plan.element),
        fixed_max_shear_MPa=float(record["support_max_shear_MPa"]),
        steps=d["steps"],
    )
    return y, row, point, params


def run(a):
    parent = solver["api"]["read"](a.parent)
    common, depth, ordered = shared_rule(parent, a.case, a.ratio)
    plan, members = common
    rules = [f"gauss{n}" for n in (a.central, a.support)]
    points, motions, records, configs = [], [], [], []
    print("shared", depth, rules, plan.signature(), flush=True)
    for name, src in zip(names, ordered, strict=True):
        print("solve", name, flush=True)
        folder = solve(a, common, src, name)
        y, row, point, params = check(parent, src, folder, rules, common)
        print(
            "checked", name, row["force_residual_N"], row["envelope_lower_MPa"], row["envelope_upper_MPa"], flush=True
        )
        points.append(point)
        motions.append(y)
        configs.append(params)
        records.append(dict(material=name, **row))
    data = []
    for member, (base, wall, verify) in zip(members, ordered, strict=True):
        m, _, _, _, head = basis["load"](parent, wall, base, verify)
        if member != head["hash"]:
            raise ValueError("評価中に対照条件が変わりました")
        data.append(evaluate(m, motions, points))
        del m
    rows, effects = contrasts(data, points)
    for i, values in enumerate(data):
        if any(q["shear_MPa"] > records[i]["envelope_upper_MPa"] + 1e-8 for q in values[i]):
            raise ValueError("別の材料位置で元の応力上限を超えました")
    files = {}
    for name, table in (("bounds", records), ("witnesses", rows), ("effects", effects)):
        dst = a.out / (name + ".csv")
        contact["write"](dst, table)
        files[dst.name] = worker.digest(dst)
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            configuration=configs,
            rules=rules,
            depth=depth,
            members=members,
            partition=plan.signature(),
            witnesses=points,
            files=files,
        ),
    )
    print("verified", len(rows), len(effects), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--case", action="append", nargs=3, metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--central", type=int, choices=range(2, 9), default=2)
    p.add_argument("--support", type=int, choices=range(2, 9), default=4)
    p.add_argument("--ratio", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--replay", type=Path)
    a = p.parse_args()
    if a.out.exists() or len(a.case) != 4 or not 0 < a.ratio < 1:
        p.error("4組の材料、0から1の間の細分比と新しい出力先が必要です")
    run(a)


if __name__ == "__main__":
    main()
