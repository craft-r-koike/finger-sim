"""PIP の面内細分による面圧差。同じ材料区画に戻した場合と、幾何を入れ替えた場合。

P02 には保存した元の面と元の荷重を使い続ける。この表は差の原因を追うためだけに使う。
"""

from __future__ import annotations

import argparse
import csv
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip.comparison import numerical_axis
from fingersim.fem.pip.metrics import percentile95
from fingersim.fem.pip.pressure import primary_grids


def sheet_ratios(coarse, fine):
    if len(coarse) != 3 or len(fine) != 3 or coarse[0] != fine[0]:
        raise ValueError("立体の厚み分割が異なります")
    n, m = np.array(coarse[1:]) - 1
    a, b = np.array(fine[1:]) - 1
    if min(n, m, a, b) < 1 or a % n or b % m:
        raise ValueError("母面の各辺を等分する格子が必要です")
    return a // n, b // m


def corner_ids(a, b):
    """材料上の同じ格子番号の対応。新しい初期位置・法線は一致を仮定しない。"""
    if a.sheets.keys() != b.sheets.keys() or a.bone_ids.keys() != b.bone_ids.keys():
        raise ValueError("組織の構成が異なります")
    ids = np.full(a.n, -1)
    for name in a.sheets:
        x, y = (deck.sheets[name].nodes for deck in (a, b))
        sy, sx = sheet_ratios(x.shape, y.shape)
        reduced = y[:, ::sy, ::sx] - 1
        previous = ids[x - 1]
        if ((previous >= 0) & (previous != reduced)).any():
            raise ValueError("共有節点の対応が一意でありません")
        ids[x - 1] = reduced
    for name in a.bone_ids:
        ids[a.bone_ids[name] - 1] = b.bone_ids[name] - 1
    return ids


def parent_ids(a, b, key):
    """細かい側の面から粗い側の面番号へ。粗い側の接触対象外は -1。"""
    offset, parent = 0, []
    grids = primary_grids(a.d, key)
    if grids != primary_grids(b.d, key):
        raise ValueError("主面の対応が不一致です")
    for name, _, omit in grids:
        c, f = (m.d.sheets[name] for m in (a, b))
        sy, sx = sheet_ratios(c.nodes.shape, f.nodes.shape)
        n, m = np.array(c.nodes.shape[1:]) - 1
        index = offset + np.arange(n * (m - omit)).reshape(n, m - omit)
        offset += index.size
        padded = np.pad(index, ((0, 0), (0, omit)), constant_values=-1)
        expanded = padded.repeat(sy, axis=0).repeat(sx, axis=1)
        parent.append(expanded[:, : m * sx - omit].ravel())
    p = np.concatenate(parent)
    if not np.array_equal(np.unique(p[p >= 0]), np.arange(offset)):
        raise ValueError("共通領域に対応のない面があります")
    return p


def regroup(values, parents):
    """各材料区画の接触面積と法線荷重を足す。零の接触面積はそのままにする。"""
    if len(values) != len(parents) or (parents < -1).any() or not (parents >= 0).any():
        raise ValueError("面数または対応が不正です")
    active = parents >= 0
    group = np.stack([np.bincount(parents[active], x[active]) for x in values[:, :2].T], axis=1)
    if not np.allclose(group.sum(0), values[active, :2].sum(0), rtol=1e-11, atol=1e-12):
        raise ValueError("再集計で接触面積または法線荷重が変化しました")
    return group


def pressure(values):
    return percentile95(values[None, :, 1], values[None, :, 0])[0]


def integrate(section, x, y, stiffness, radius):
    raw = section(x, y, 8, radius)
    raw[:, 1] *= stiffness
    return pressure(raw)


def magnitude(x):
    return np.linalg.norm(x, axis=-1).max()


def contributions(p):
    """粗から細への指定経路での差。共通の隅点における X と u は入替順を平均。"""
    a = p["coarse_8"]
    b, c, d = p["swap_ref"], p["swap_u"], p["corners"]
    terms = dict(
        integration=(p["second"] - p["fine_8"]) - (p["first"] - a),
        common_reference=((b - a) + (d - c)) / 2,
        common_displacement=((c - a) + (d - b)) / 2,
        between_corners=p["parent_k"] - d,
        stiffness=p["grouped"] - p["parent_k"],
        averaging=p["restricted"] - p["grouped"],
        domain=p["fine_8"] - p["restricted"],
    )
    if np.isfinite(list(p.values())).all() and not np.isclose(
        sum(terms.values()), p["second"] - p["first"], atol=1e-11, rtol=1e-10
    ):
        raise ValueError("面圧差と各項の和が不一致です")
    return terms


def decomposition(section, a, b, ids, parent, key, i, j):
    _, primary, other, eps, radius = a.par[key]
    _, _, _, epsf, radiusf = b.par[key]
    if radius != radiusf or (ids[primary] < 0).any() or (ids[other] < 0).any():
        raise ValueError("探索距離または節点対応に相違があります")
    common = parent >= 0
    ca, cb = a.calc(key, i, 0), b.calc(key, j, 0)
    da, db = a.section(key, i, 8), b.section(key, j, 8)
    original_k = db.copy()
    original_k[common, 1] *= eps[parent[common]] / epsf[common]
    ua = a.f["displacement", 0][i]
    ub = b.f["displacement", 0][j]
    dx, du = b.x[ids] - a.x, ub[ids].astype(float) - ua
    xyz = a.x + ua

    def mixed(x):
        return integrate(section, x[primary], x[other], eps, radius)

    p = dict(
        first=pressure(ca),
        second=pressure(cb),
        coarse_8=pressure(da),
        swap_ref=mixed(xyz + dx),
        swap_u=mixed(xyz + du),
        corners=mixed(xyz + dx + du),
        parent_k=pressure(regroup(original_k, parent)),
        grouped=pressure(regroup(db, parent)),
        restricted=pressure(db[common]),
        fine_8=pressure(db),
    )
    return dict(
        **{name + "_MPa": value for name, value in (p | contributions(p)).items()},
        max_primary_ref_diff_mm=magnitude(dx[primary]),
        max_secondary_ref_diff_mm=magnitude(dx[other]),
        max_primary_u_diff_mm=magnitude(du[primary]),
        max_secondary_u_diff_mm=magnitude(du[other]),
        first_faces=len(da),
        second_faces=len(db),
        extra_faces=(~common).sum(),
        extra_area_mm2=db[~common, 0].sum(),
        extra_normal_N=db[~common, 1].sum(),
        second_area_mm2=db[:, 0].sum(),
        second_normal_N=db[:, 1].sum(),
        solver_extra_area_mm2=cb[~common, 0].sum(),
        solver_extra_normal_N=cb[~common, 1].sum(),
    )


def compare(a, b, section, steps=None):
    c, f = a.d.case, b.d.case
    axis = numerical_axis(c, f)
    if axis not in ("level", "a3_refinement", "fdp_width_factor", "fdp_length_factor") or getattr(c, axis) >= getattr(
        f, axis
    ):
        raise ValueError("面内、A3 面内、FDP 幅のいずれか一つだけを細分してください")
    if c.fds_edges != "base" or c.central_grid != "nested":
        raise ValueError("基準の FDS 縁と中央索の入れ子格子に限ります")
    ids = corner_ids(a.d, b.d)
    parents = {k: parent_ids(a, b, k) for k in a.par}
    for (label, i), (name, j) in zip(a.frames(steps), b.frames(steps), strict=True):
        if name != label:
            raise ValueError("姿勢が一致しません")
        for key, parent in parents.items():
            yield dict(
                first=c.key,
                second=f.key,
                axis=axis,
                contact=key,
                phase="flexion" if name[0] == "f" else "extension",
                angle_deg=float(name[1:]),
                **decomposition(section, a, b, ids, parent, key, i, j),
                first_xplt=a.info["files"]["solve.xplt"],
                second_xplt=b.info["files"]["solve.xplt"],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coarse", type=Path)
    parser.add_argument("fine", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", help="例 f85,e38")
    args = parser.parse_args()
    quad = runpy.run_path(str(Path(__file__).with_name("check-pip-quadrature.py")))
    a, b = (quad["Frozen"](path) for path in (args.coarse, args.fine))
    if args.out.exists():
        raise FileExistsError(args.out)
    # 入力の組・保存角・全姿勢での分解を確認してから、集計対象の CSV を作成する。
    rows = list(compare(a, b, quad["sections"], args.steps.split(",") if args.steps else None))
    if not rows:
        raise ValueError("照合する姿勢がありません")
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
