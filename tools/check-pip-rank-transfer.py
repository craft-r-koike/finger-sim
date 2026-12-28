"""背側の順位面が替わる姿勢で、端面運動、接触域の層分割、法線剛性を独立に入れ替え再平衡する。"""

from __future__ import annotations

import argparse
import csv
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip.constitutive import material
from fingersim.fem.pip.geometry import bones
from fingersim.fem.pip.pressure import check_surface_axis

here = Path(__file__).parent
strip = runpy.run_path(str(here / "check-pip-strip.py"))
window = strip["window"]
rank = runpy.run_path(str(here / "check-pip-rank.py"))
split = runpy.run_path(str(here / "check-pip-thickness.py"))["attribution"]

FACTORS = ("ends", "mesh", "stiffness")
FIELDS = ("p95_MPa", "area_mm2", "high_mm2", "margin_mm2", "load_N")


def profile(values, cut):
    """P95 は面ごとの圧力と現在の接触面積で求める。cut は面積の内訳を診断するだけ。"""
    p, k = rank["state"](values)
    if k is None or not 0 <= cut < np.inf:
        raise ValueError("接触域と有限な圧力境界が必要です")
    area, load = values[:, :2].T
    total = area.sum()
    upper = p > cut
    high = area[upper].sum()
    margin = high - 0.05 * total
    if abs(margin) > 16 * len(area) * np.finfo(float).eps * total and (margin > 0) != (p[k] > cut):
        raise ValueError("面積の検算と順位が一致しません")
    return dict(
        p95_MPa=p[k],
        face_id=k + 1,
        area_mm2=total,
        load_N=load.sum(),
        high_mm2=high,
        high_fraction=high / total,
        margin_mm2=margin,
        high_faces=" ".join(map(str, np.flatnonzero(upper) + 1)),
    )


def effects(rows, original):
    """全6順序の平均・範囲。親の再現誤差を3因子のいずれにも加えない。"""
    if len(original) != 2 or len(rows) != 8 or [x["mask"] for x in rows] != list(range(8)):
        raise ValueError("親2個と3因子全8組が必要です")
    for key in FIELDS:
        x = np.asarray([r[key] for r in rows])
        a, b = (v[key] for v in original)
        parts = split(x, FACTORS)
        if not parts or not np.isfinite((a, b)).all():
            raise ValueError("圧力・荷重・面積が非有限です")
        out = dict(field=key, original=b - a, local=x[-1] - x[0], discrepancy=(b - x[-1]) - (a - x[0]))
        for name, (mean, lo, hi) in parts.items():
            out.update({name: mean, name + "_min": lo, name + "_max": hi})
        if not np.isclose(b - a, out["discrepancy"] + sum(out[k] for k in FACTORS), atol=1e-12, rtol=1e-10):
            raise ValueError("効果の和が親の差に戻りません")
        yield out


def seed(ref, source, i, left, right):
    """初期値は対象格子の全体解。両端だけ荷重を伝える側の材料座標へ移す。"""
    ids = [left, right]
    grid = ref.grid[:, :, left : right + 1]
    y = grid + ref.displacement[i, :, :, left : right + 1]
    move = window["interpolate"](
        source.displacement[i : i + 1][:, :, :, ids],
        source.case.thickness_coordinates,
        ref.case.thickness_coordinates,
    )[0]
    if not np.isfinite(move).all():
        raise ValueError("両端の運動が非有限です")
    y[:, :, [0, -1]] = grid[:, :, [0, -1]] + move
    return y


def build(ref, span, order):
    c = ref.case
    left, right = window["span_indices"](ref, span)
    d, _ = window["build"](ref, span, c.layers, c.layer_spacing)
    k = float(d.contact[0].findtext("penalty"))
    if (
        c.mu != 0
        or not c.tensor_penalty
        or c.contact_points != 4
        or material(d.mat.find("material[@name='central']")) != (0, 1, (6, 0.3, 144))
        or not np.isclose(k, 21 * c.thickness_coordinates[1], rtol=1e-13, atol=0)
    ):
        raise ValueError("中央索の材料または接触の法線係数が異なります")
    p1 = bones()[0]
    patch = strip["Patch"](
        ref.grid[:, :, left : right + 1],
        p1.vertices[p1.faces],
        radius=float(d.contact[0].findtext("search_radius")),
        order=order,
    )
    # Patch の基準倍率 21/n を入力に記録された倍率に戻す。第一層の実体積は既に反映済み。
    patch.stiffness *= k / (21 / c.layers)
    return patch


def pad(ref, left, right, pressure):
    """切断位置で面番号をずらさず、非接触の両側も親と同じ順で集計する。"""
    v = np.zeros((*ref.load.shape[1:], 2))
    v[:, left:right, :] = pressure[:, :2].reshape(len(v), right - left, 2)
    return v.reshape(-1, 2)


def direct(ref, i):
    return np.column_stack([a[i].ravel() for a in (ref.area, ref.load)])


def evaluate(patch, x, ref, i, left, right, initial, cut, *, exact):
    z = patch.evaluate(x, tangent=False)
    row, _ = strip["measure"](patch, z, ref, i, left, initial)
    if (
        z.error >= 1e-9
        or row["minimum_J"] <= 0
        or row["normal_status"] != "within"
        or row["normal_upper_mm"] > 0.031
        or row["solver_peak_mm"] > 0.031
    ):
        raise ValueError("独立再評価で局所の力・向き・貫入の基準を外れました")
    if exact and row["max_field_error_mm"] > 1e-6:
        raise ValueError("同じ条件の親と局所立体の変位が一致しません")
    a = pad(ref, left, right, z.pressure)
    r = profile(a, cut)
    if r["face_id"] != row["face_id"] or r["p95_MPa"] != row["p95_MPa"]:
        raise ValueError("順位面の再構成が不一致です")
    raw = strip["quad"]["sections"](z.x[patch.faces], patch.triangles, 8, patch.radius)
    raw[:, 1] *= patch.stiffness
    b = pad(ref, left, right, raw)
    s = profile(b, cut)
    keys = (
        "minimum_J",
        "normal_upper_mm",
        "p2_upper_mm",
        "solver_error_N",
        "moment_residual_N_mm",
        "force_residual_N",
        "max_field_error_mm",
        "mean_axial_MPa",
    )
    return {**r, **{"frozen_" + k: v for k, v in s.items()}, **{k: row[k] for k in keys}}


def save_table(path, records):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def solve(args):
    refs = [window["read_reference"](path) for path in (args.first, args.second)]
    a, b = refs
    check_surface_axis(a.case, b.case, args.axis)
    left, right = window["span_indices"](a, args.span)
    if (
        not np.array_equal(a.grid[[0, -1]], b.grid[[0, -1]])
        or not np.array_equal(a.case.angles, b.case.angles)
        or (left, right) != window["span_indices"](b, args.span)
        or not np.array_equal(a.case.times, b.case.times)
    ):
        raise ValueError("主面・切断位置または時刻が異なります")
    if len(set(args.poses)) != len(args.poses):
        raise ValueError("姿勢が重複しています")
    steps = strip["locate"](a.case, args.poses)
    dst = args.out
    dst.mkdir(parents=True, exist_ok=False)
    jobs.save(
        dst / "input.json",
        dict(
            diagnostic_only=True,
            parents=[r.source for r in refs],
            axis=args.axis,
            span=args.span,
            poses=args.poses,
            steps=steps,
            order=args.order,
            factors=FACTORS,
        ),
    )
    original, threshold = {}, {}
    parents = []
    for i in steps:
        endpoints = [direct(ref, i) for ref in refs]
        cut = np.mean([profile(v, 0)["p95_MPa"] for v in endpoints])
        threshold[i] = cut
        original[i] = [profile(v, cut) for v in endpoints]
        for j, r in enumerate(original[i]):
            parents.append(dict(step=i, parent=j, cut_MPa=cut, **r))
    save_table(dst / "parents.csv", parents)

    models = [build(ref, args.span, args.order) for ref in refs]
    stiffness = [m.stiffness.copy() for m in models]
    rows = []
    for mesh, model in enumerate(models):
        ref = refs[mesh]
        # 同じ格子では同じ全体解から開始する。直前の経路・接触集合は使わない。
        for ends in range(2):
            for k in range(2):
                mask = ends + 2 * mesh + 4 * k
                model.stiffness = stiffness[k]
                for i in steps:
                    q = seed(ref, refs[ends], i, left, right)
                    z, log = model.solve(q, 1)
                    pos = dst / f"state-{i:03}-{mask}.npy"
                    np.save(pos, z.x)
                    del z
                    identity = args.order == 4 and mask in (0, 7)
                    data = evaluate(
                        model, np.load(pos, allow_pickle=False), ref, i, left, right, q, threshold[i], exact=identity
                    )
                    rows.append(
                        dict(
                            step=i,
                            mask=mask,
                            angle_deg=a.case.angles[i],
                            phase="flexion" if i <= a.case.angles.argmax() else "extension",
                            cut_MPa=threshold[i],
                            ends=ends,
                            mesh=mesh,
                            stiffness=k,
                            iterations=len(log),
                            **data,
                        )
                    )
                    print(
                        i,
                        mask,
                        len(log),
                        data["face_id"],
                        data["p95_MPa"],
                        data["margin_mm2"],
                        data["max_field_error_mm"],
                        flush=True,
                    )
    rows.sort(key=lambda r: (r["step"], r["mask"]))
    save_table(dst / "states.csv", rows)
    parts = [dict(step=i, **v) for i in steps for v in effects([r for r in rows if r["step"] == i], original[i])]
    save_table(dst / "effects.csv", parts)
    jobs.save(
        dst / "diagnostic.json",
        dict(
            diagnostic_only=True,
            states=len(rows),
            violations=[],
            files={f.name: worker.digest(f) for f in dst.iterdir()},
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--axis", choices=("solid_layers", "layer_spacing"), default="solid_layers")
    p.add_argument("--span", choices=tuple(window["SPANS"]), default="middle")
    p.add_argument("--order", type=int, choices=(2, 4, 8), default=4)
    p.add_argument("--poses", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    solve(p.parse_args())


if __name__ == "__main__":
    main()
