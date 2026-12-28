"""両面積分の厚み分割・接触係数に伴う面圧差。2 方向の力・面積と二つの面の変形を分ける。"""

from __future__ import annotations

import argparse
import csv
import runpy
from collections import defaultdict
from copy import copy
from pathlib import Path

import numpy as np

from fingersim.fem.pip.comparison import curve, numerical_axis
from fingersim.fem.pip.edge_spacing import registered_faces
from fingersim.fem.pip.metrics import overlap_limit
from fingersim.fem.pip.pressure import check_surface_axis, pressure_interval
from fingersim.fem.pip.pressure_split import path_statistics

here = Path(__file__).parent
paired = runpy.run_path(str(here / "check-pip-paired.py"))
rank = runpy.run_path(str(here / "check-pip-rank.py"))


class Surface:
    """比較に使うのは指定姿勢の両方の表面だけ。別の厚みの全自由度を同時に保持しない。"""

    def __init__(self, path):
        m = paired["quad"]["Frozen"](path, allow_paired=True)
        c = self.case = m.d.case
        if not (c.paired_contact and c.position_correction and c.volar and c.contact_tangent == "full"):
            raise ValueError("完全接線・変位補正ありの両面接触だけを対象とします")
        paired["check_hash"](m.info, True)
        low = paired["coordinates"](m)
        self.sha = m.info["files"]["solve.xplt"]
        self.poses, ids = zip(*m.frames(None), strict=True)
        if len(set(ids)) != len(ids):
            raise ValueError("指定姿勢の対応が重複しています")
        self.times = m.d.times[list(ids)]
        self.params = {}
        self.limits = {k: float(overlap_limit(m.d, k)) for k in m.par}
        self.raw = {}
        self.points = {}
        self.reference = {}
        for k, (j, u, v, kn, radius) in m.par.items():
            if np.ptp(kn) or not np.isfinite(kn[0]) or kn[0] <= 0:
                raise ValueError("一定の正の面剛性が必要です")
            self.params[k] = (float(kn[0]), radius)
            for side, nodes in enumerate((u, v)):
                data, index = np.unique(nodes.ravel(), return_inverse=True)
                ref = m.x[data]
                self.reference[k, side] = ref[index].reshape(*nodes.shape, 3)
                xyz = np.array([ref + m.f["displacement", 0][i, data] + low[i, data] for i in ids])
                self.points[k, side] = xyz, index.reshape(nodes.shape)
                if side and k == "fds_p2":
                    continue
                raw = np.stack(
                    [
                        m.f["fs " + q, 2 * j + 1 + side][list(ids), :, 0].astype(float)
                        for q in ("contact area", "normal load")
                    ],
                    axis=-1,
                )
                if raw.shape != (len(ids), len(nodes), 2):
                    raise ValueError("面番号を照合できません")
                self.raw[k, side] = raw

    def surface(self, k, side, i):
        x, nodes = self.points[k, side]
        return x[i, nodes]


def directed(left, right, kn, radius, order, *, two=True):
    """両向きの投影について、投影元と投影先の面番号を維持して別々に加算する。"""
    if left.shape[1:] != (4, 3) or right.shape[1:] not in (((4, 3),) if two else ((3, 3), (4, 3))):
        raise ValueError("投影用の面の種類が不正です")
    x = np.vstack((left.reshape(-1, 3), right.reshape(-1, 3)))
    a = np.arange(left.size // 3).reshape(left.shape[:2])
    b = np.arange(a.size, len(x)).reshape(right.shape[:2])
    out = []
    maximum = 0.0
    error = 0.0
    for source, target, reverse in ((a, b, False), (b, a, True))[: 2 if two else 1]:
        pts = paired["quad"]["sections"](x[source], x[target], order, radius, mapping=True)
        arrays = [np.zeros((len(ids), len(paired["KEYS"]))) for ids in (a, b)]
        if not two:
            arrays[1] = None
        # 静止の位置で法線成分だけを再検算。摩擦の履歴はこの診断には入らない。
        err = paired["project"](
            x,
            np.zeros_like(x),
            source,
            target,
            0.0,
            1.0,
            kn,
            pts,
            0.5 if two else 1.0,
            arrays[::-1] if reverse else arrays,
            np.zeros_like(x),
        )
        error = max(error, err)
        maximum = max(maximum, pts[:, 3].max(initial=0.0))
        if two and not np.allclose(arrays[0][:, :2].sum(0), arrays[1][:, :2].sum(0), rtol=1e-10, atol=1e-12):
            raise ValueError("投影元・先の面積と法線力が一致しません")
        out.append([f[:, :2] for f in arrays if f is not None])
    return [np.stack(fields) for fields in zip(*out, strict=True)], maximum, error


def split_direction(x, y):
    """第1条件の順位面を追った F/A の対称差分を、寄与した投影方向ごとに分ける。"""
    if x.shape != y.shape or x.ndim != 3 or len(x) not in (1, 2) or x.shape[2] != 2:
        raise ValueError("投影の対応が不正です")
    if not np.isfinite([x, y]).all() or np.any(x < 0) or np.any(y < 0):
        raise ValueError("負または非有限の荷重・面積です")
    a, b = x.sum(axis=0), y.sum(axis=0)
    row = rank["decomposition"](a, b)
    if "face_switch_MPa" not in row:
        return row
    i = row["first_face"] - 1
    A, F = a[i]
    B, G = b[i]
    total = row["face_switch_MPa"]
    for name, d in zip(("forward", "reverse")[: len(x)], y[:, i] - x[:, i], strict=True):
        area = (F + G) * (-d[0]) / (2 * A * B)
        load = (1 / A + 1 / B) * d[1] / 2
        row[name + "_load_MPa"] = load
        row[name + "_area_MPa"] = area
        total += area + load
    if not np.isclose(total, row["signed_change_MPa"], rtol=1e-10, atol=1e-12):
        raise ValueError("方向別の寄与が面圧差と一致しません")
    return row


def penalty_terms(cube, penetrations, limit, ratio):
    """U, V, K を独立に交換する。中間が非接触なら 3 者の内訳は報告しない。"""
    z = np.asarray(cube, float)
    gaps = np.asarray(penetrations, float)
    if (
        z.shape != (2, 2, 2)
        or gaps.shape != z.shape
        or not np.isfinite([ratio, limit]).all()
        or ratio <= 1
        or limit <= 0
        or not np.isfinite(gaps).all()
        or gaps.min() < 0
        or np.isinf(z).any()
        or (z < 0).any()
        or not np.allclose(gaps[..., 0], gaps[..., 1], atol=1e-13, rtol=1e-11)
        or not np.allclose(ratio * z[..., 0], z[..., 1], atol=1e-12, rtol=1e-10, equal_nan=True)
    ):
        raise ValueError("固定変位で圧力が法線係数に比例しないか、接触幾何が異なります")
    labels = ("primary_motion", "secondary_motion", "stiffness")
    paths = path_statistics(z, labels, allowed=gaps <= limit)
    result = dict(
        gap_limit_mm=limit,
        maximum_gap_mm=gaps.max(),
        ratio=ratio,
        total=paths["total"],
        defined=paths["available"],
        within=paths["admissible"],
    )
    result.update(paths["all_terms"])
    if np.isfinite(z[0, 0, 0]) and np.isfinite(z[1, 1, 1]):
        K = 0.5 * ((z[0, 0, 1] - z[0, 0, 0]) + (z[1, 1, 1] - z[1, 1, 0]))
        M = 0.5 * ((z[1, 1, 0] - z[0, 0, 0]) + (z[1, 1, 1] - z[0, 0, 1]))
        if not np.isclose(K + M, z[1, 1, 1] - z[0, 0, 0], atol=1e-12, rtol=1e-10):
            raise ArithmeticError("両端の再平衡と法線係数による変化が一致しません")
        result.update(joint_motion_MPa=M, direct_stiffness_MPa=K)
    return result


def check_projection(raw, saved, k, i, q):
    summed = raw.sum(axis=0)
    if not np.allclose(summed, saved, rtol=1.0e-6, atol=1.0e-9):
        raise ValueError(f"求解時の荷重・面積に一致しません {k} {i} {q}")
    p = pressure_interval(*summed.T)
    r = pressure_interval(*saved.T)
    if (p is None) != (r is None) or p and abs(p["p95_MPa"] - r["p95_MPa"]) > 0.001:
        raise ValueError("再積分で P95 を復元できません")


def probes(a, b, k, i, order, *, penalty):
    """一度の再積分で両面を同時に追う。両面の順位は別々に求める。"""
    shape = (2, 2, 2) if penalty else (2, 2)
    gaps = np.empty(shape)
    sides = range(1 if k == "fds_p2" else 2)
    cubes = [np.full(shape, np.nan) for side in sides]
    models = (a, b)
    pair = []
    rows = [{} for side in sides]
    for coord in np.ndindex(shape):
        u, v = coord[:2]
        kn, radius = models[coord[-1] if penalty else 0].params[k]
        pressure, gap, error = directed(
            models[u].surface(k, 0, i), models[v].surface(k, 1, i), kn, radius, order, two=k != "fds_p2"
        )
        name = "".join(str(q) for q in coord)
        gaps[coord] = gap
        endpoint = all(q == u for q in coord)
        if endpoint:
            pair.append(pressure)
        for side, (raw, cube, row) in enumerate(zip(pressure, cubes, rows, strict=True)):
            where = pressure_interval(*raw.sum(axis=0).T)
            row["gap_" + name + "_mm"] = gap
            row["projection_" + name + "_mm"] = error
            if where:
                cube[coord] = where["p95_MPa"]
                row["p" + name + "_MPa"] = cube[coord]
                row["face" + name] = where["face_id"]
            if endpoint and order == models[u].case.section_order:
                check_projection(raw, models[u].raw[k, side][i], k, i, side)
    for side, (cube, row) in enumerate(zip(cubes, rows, strict=True)):
        if penalty:
            row.update(penalty_terms(cube, gaps, a.limits[k], b.case.penalty / a.case.penalty))
        elif np.isfinite(cube).all():
            row.update(
                primary_motion_MPa=np.diff(cube, axis=0).mean(), secondary_motion_MPa=np.diff(cube, axis=1).mean()
            )
        row.update(split_direction(pair[0][side], pair[1][side]))
    return rows


def regroup(first, second, parent):
    """同じ細分解で面積と荷重の集計だけを親面に戻し、元の P95 の差を分解する。"""
    if (
        parent.shape != (len(second),)
        or parent.dtype.kind not in "iu"
        or not len(first)
        or not len(second)
        or not np.array_equal(np.unique(parent), np.arange(len(first)))
    ):
        raise ValueError("各子面に一つの親面、各親面に一つ以上の子面が必要です")
    p, j = rank["state"](second)
    q = np.stack([np.bincount(parent, weights=v, minlength=len(first)) for v in second[:, :2].T], axis=1)
    if not np.allclose(second[:, :2].sum(0), q.sum(0), atol=2e-12, rtol=2e-12):
        raise ValueError("再集計した接触面積・法線荷重の総和が一致しません")
    common = rank["decomposition"](first, q)
    fine_face = None if j is None else int(j + 1)
    parent_face = None if j is None else int(parent[j] + 1)
    fine_pressure = np.nan if j is None else p[j]
    a = common["first_p95_MPa"]
    h = common["second_p95_MPa"]
    if np.isfinite(h) != np.isfinite(fine_pressure):
        raise ValueError("集計する区画で接触の有無が変わりました")
    # 粗→細の判定は、元の区画で得た二つの端点をそのまま使う。
    row = dict(
        first_p95_MPa=a,
        second_p95_MPa=fine_pressure,
        regrouped_p95_MPa=h,
        first_face=common.get("first_face"),
        second_face=fine_face,
        parent_of_second_face=parent_face,
        regrouped_face=common.get("second_face"),
        switched=None if j is None or not np.isfinite(a) else common["first_face"] != parent_face,
        regrouped_switch=common.get("switched"),
        first_normal_N=common["first_normal_N"],
        second_normal_N=second[:, 1].sum(),
        first_area_mm2=common["first_area_mm2"],
        second_area_mm2=second[:, 0].sum(),
        partition_MPa=fine_pressure - h,
        fixed_parent_MPa=h - a,
        signed_change_MPa=fine_pressure - a,
    )
    for field in (
        "tracked_load_contribution_MPa",
        "tracked_area_contribution_MPa",
        "face_switch_MPa",
        "changed_set_MPa",
        "pressure_values_MPa",
        "area_weights_MPa",
    ):
        row[field] = common.get(field)
    if row["face_switch_MPa"] is not None and not np.isclose(
        common["tracked_load_contribution_MPa"]
        + common["tracked_area_contribution_MPa"]
        + common["face_switch_MPa"]
        + row["partition_MPa"],
        row["signed_change_MPa"],
        atol=1e-11,
        rtol=1e-9,
    ):
        raise ValueError("同じ親面での変化と細分集計の差が P95 の差に一致しません")
    return row


def matched_steps(a, b):
    """同じ骨と境界の時刻で細かい側から実際に解いた指定姿勢を抜き出す。"""
    if (
        numerical_axis(a.case, b.case) != "increment"
        or a.case.increment <= b.case.increment
        or not a.case.dynamic
        or a.case.reverse
    ):
        raise ValueError("同じ動的な立体を粗い刻みから指定してください")
    for m in (a, b):
        case = m.case
        angles = case.angles[case.preload :]
        turn = int(angles.argmax())
        keys = tuple(("f" if i <= turn else "e") + f"{v:g}" for i, v in enumerate(angles))
        if (
            m.poses != keys
            or m.times.shape != (len(keys),)
            or not np.allclose(m.times, case.times[case.preload :], atol=2e-12, rtol=0)
        ):
            raise ValueError("指定姿勢と物理時刻の履歴が一致しません")
    index = {tag: i for i, tag in enumerate(b.poses)}
    if len(index) != len(b.poses) or not set(a.poses) <= index.keys():
        raise ValueError("同じ向きの全指定姿勢を対応付けられません")
    pos = [index[k] for k in a.poses]
    if not np.allclose(a.times, b.times[pos], atol=2e-12, rtol=0) or not np.array_equal(
        a.case.forces[a.case.preload :], b.case.forces[b.case.preload :][pos]
    ):
        raise ValueError("共通姿勢で荷重または時刻が異なります")
    selected = copy(b)
    selected.poses = a.poses
    selected.times = b.times[pos]
    selected.points = {k: (x[pos], nodes) for k, (x, nodes) in b.points.items()}
    selected.raw = {k: v[pos] for k, v in b.raw.items()}
    return selected


def series(a, b, axis, orders, *, all_poses=False, extra=()):
    margin = axis == "fds_edge_factor"
    if all_poses and extra or len(set(extra)) != len(extra) or not set(extra) <= set(a.poses):
        raise ValueError("共通指定姿勢から追加の姿勢を重複なく指定してください")
    if axis == "increment":
        b = matched_steps(a, b)
    elif margin:
        if numerical_axis(a.case, b.case) != axis or orders or all_poses or extra or a.case.reverse:
            raise ValueError("通常向きの外縁細分の保存面圧を比較してください")
    else:
        check_surface_axis(a.case, b.case, axis)
    ratio = b.case.penalty / a.case.penalty
    if a.params.keys() != b.params.keys() or a.limits != b.limits:
        raise ValueError("比較する面か許容値が異なります")
    for k, (kn, radius) in a.params.items():
        kn2, r2 = b.params[k]
        if r2 != radius or (kn2 != kn if axis != "penalty" else not np.isclose(kn * ratio, kn2, atol=0, rtol=1e-12)):
            raise ValueError("接触係数が入力した倍率と一致しません")
    if (
        a.poses != b.poses
        or not np.allclose(a.times, b.times, atol=2e-12 if axis == "increment" else 0, rtol=0)
        or a.raw.keys() != b.raw.keys()
    ):
        raise ValueError("接触係数、面、指定時刻が不一致です")
    if margin:
        maps = {
            k: registered_faces(*k, ref, b.reference[k], a.case.fds_edge_factor, b.case.fds_edge_factor, a.case.level)
            for k, ref in a.reference.items()
        }
    elif any(not np.array_equal(ref, b.reference[k]) for k, ref in a.reference.items()):
        raise ValueError("同じ節点順と基準形状を持つ表面が必要です")
    if not margin and (a.case.section_order not in orders or len(set(orders)) != len(orders)):
        raise ValueError("求解次数を含めて重複なく指定してください")
    data = defaultdict(list)
    points = [(tag[0] == "e", float(tag[1:])) for tag in a.poses]
    pending = {}
    for (k, side), first in a.raw.items():
        raw = [
            regroup(z, w, maps[k, side]) if margin else rank["decomposition"](z, w)
            for z, w in zip(first, b.raw[k, side], strict=True)
        ]
        x, y = [np.array([r[s + "_p95_MPa"] for r in raw]) for s in ("first", "second")]
        change = curve(x, y, 0.05, 0.001, "pressure", points)
        valid = np.isfinite(x) & np.isfinite(y)
        peak = int(np.nanargmax(abs(y - x))) if valid.any() else None
        common = dict(
            first=a.case.key,
            second=b.case.key,
            first_xplt=a.sha,
            second_xplt=b.sha,
            axis=axis,
            contact=k,
            side="primary" if side == 0 else "secondary",
        )
        data["curves"].append(
            dict(
                **common,
                **{key: v for key, v in change.items() if key != "errors"},
                switched=sum(bool(z.get("switched")) for z in raw),
            )
        )
        for n, ((extension, angle), row) in enumerate(zip(points, raw, strict=True)):
            step = dict(**common, phase="extension" if extension else "flexion", angle_deg=angle)
            data["poses"].append(dict(**step, **row, peak=n == peak))
            if all_poses or n == peak or a.poses[n] in extra:
                for order in orders:
                    pending.setdefault((k, n, order), {})[side] = (step, n == peak)
    for j, ((k, n, order), selected) in enumerate(pending.items()):
        if all_poses and j % 100 == 0:
            print("projection", j, len(pending), k, n, order, flush=True)
        results = probes(a, b, k, n, order, penalty=axis == "penalty")
        for side, (step, is_peak) in selected.items():
            flags = dict(peak=is_peak) if all_poses or extra else {}
            data["projections"].append(
                dict(**step, order=order, solver_order=a.case.section_order, **flags, **results[side])
            )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("coarse", type=Path)
    p.add_argument("fine", type=Path)
    p.add_argument(
        "--axis",
        choices=("solid_layers", "layer_spacing", "penalty", "fds_edge_factor", "increment"),
        default="solid_layers",
        help="fds_edge_factor は全指定角の保存荷重と面積を親面に戻す検査",
    )
    p.add_argument("--orders", type=int, nargs="+", choices=(2, 4, 8))
    p.add_argument(
        "--poses", nargs="+", default=[], help="最大差の姿勢に加えて再積分する全接触対の姿勢（例 f86.5 e88）"
    )
    p.add_argument("--all-poses", action="store_true", help="非接触を含む全指定姿勢で面の組合せを積分する")
    p.add_argument("--view", action="store_true", help="公称と 2 倍の立体面、寄与の表、往復のグラフを作る")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("新しい出力先を指定してください")
    if a.poses and a.all_poses:
        p.error("--poses と --all-poses は併用できません")
    if a.axis == "fds_edge_factor" and (a.orders or a.all_poses or a.poses):
        p.error("外縁の再集計には --orders と --all-poses、--poses を指定できません")
    a.orders = a.orders or ([] if a.axis == "fds_edge_factor" else [4, 8])
    if a.view and (not a.all_poses or a.axis != "penalty" or sorted(a.orders) != [4, 8]):
        p.error("--view は --all-poses --axis penalty --orders 4 8 と併用してください")
    first, second = Surface(a.coarse), Surface(a.fine)
    records = series(first, second, a.axis, a.orders, all_poses=a.all_poses, extra=a.poses)
    a.out.mkdir(parents=True)
    if a.view:
        view = runpy.run_path(str(here / "pip-penalty-view.py"))
        records.update(view["render"](first, second, records, a.out))
    for name, rows in records.items():
        with (a.out / (name + ".csv")).open("x", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
