"""P95 の飛びが生じた姿勢で、二つの値の間にある面積順位の境界を追跡する。"""

from __future__ import annotations

import argparse
import csv
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip.comparison import curve
from fingersim.fem.pip.pressure import SURFACE_AXES, check_surface_axis

root = Path(__file__).parent
rank = runpy.run_path(str(root / "check-pip-rank.py"))


def margin(a, b, *, cut=None):
    """T=∑ A_i (1[p_i>cut]−0.05)。T>0 のとき、かつそのときだけ P95>cut。"""
    if len(a) != len(b):
        raise ValueError("比較する主面が不一致です")
    p, i = rank["state"](a)
    q, j = rank["state"](b)
    if i is None or j is None:
        return None
    if cut is None:
        if p[i] == q[j]:
            return None
        cut = 0.5 * (p[i] + q[j])
    if not 0 <= cut < np.inf:
        raise ValueError("圧力境界の指定が不正です")
    left, right = a[:, 0], b[:, 0]
    both = (left > 0) & (right > 0)
    high_a = p > cut
    high_b = q > cut
    ta = left * (high_a.astype(float) - 0.05)
    tb = right * (high_b.astype(float) - 0.05)
    T1, T2 = ta.sum(), tb.sum()
    err = 16 * len(a) * np.finfo(float).eps * max(left.sum(), right.sum())
    for T, val in ((T1, p[i]), (T2, q[j])):
        if abs(T) > err and (T > 0) != (val > cut):
            raise ValueError("累積面積による P95 と高圧側からの判定が異なります")
    active = (left > 0) | (right > 0)
    unchanged = high_a == high_b
    switched = both & ~unchanged
    changed = ~both & active
    # 片側で非接触の面に、もう片側から圧力を補わない。
    pressure = np.where(both, 0.5 * (left + right) * (high_b.astype(float) - high_a), 0.0)
    area = np.where(both, 0.5 * (high_b.astype(float) + high_a - 0.1) * (right - left), 0.0)
    status = np.where(changed, tb - ta, 0.0)
    if not np.allclose(area + pressure + status, tb - ta, atol=err, rtol=1e-13):
        raise ValueError("主面ごとの面積差の内訳が不一致です")
    order = np.argsort(-abs(tb - ta), kind="stable")
    largest = int(order[0])
    pool = np.r_[p[left > 0], q[right > 0]]
    lo = pool[pool <= cut]
    hi = pool[pool > cut]
    stable_membership = not switched.any() and not (high_a ^ high_b).any()
    zero = None
    if stable_membership and min(T1, T2) < -err and max(T1, T2) > err:
        zero = T1 / (T1 - T2)
        if not (0 < zero < 1) or abs(((left * (1 - zero) + right * zero) * (high_a.astype(float) - 0.05)).sum()) > err:
            raise ValueError("高圧側の面集合を固定した重みの交換点が不正です")
    ret = dict(
        threshold_MPa=cut,
        first_p95_MPa=p[i],
        second_p95_MPa=q[j],
        first_face=int(i + 1),
        second_face=int(j + 1),
        first_margin_mm2=T1,
        second_margin_mm2=T2,
        first_area_mm2=left.sum(),
        second_area_mm2=right.sum(),
        first_high_mm2=left[high_a].sum(),
        second_high_mm2=right[high_b].sum(),
        first_high_count=high_a.sum(),
        second_high_count=high_b.sum(),
        first_high_share=left[high_a].sum() / left.sum(),
        second_high_share=right[high_b].sum() / right.sum(),
        adjacent_low_MPa=lo.max() if len(lo) else None,
        adjacent_high_MPa=hi.min() if len(hi) else None,
        first_side_above=bool(p[i] > cut),
        second_side_above=bool(q[j] > cut),
        delta_mm2=T2 - T1,
        contact_set_mm2=status.sum(),
        pressure_mm2=pressure.sum(),
        area_mm2=area.sum(),
        always_high_mm2=(tb - ta)[both & high_a & high_b].sum(),
        always_low_mm2=(tb - ta)[both & ~high_a & ~high_b].sum(),
        changed_count=int(changed.sum()),
        crossing_count=int(switched.sum()),
        same_high_set=stable_membership,
        crossing_weight=zero,
        largest_face=largest + 1,
        largest_term_mm2=tb[largest] - ta[largest],
    )
    details = [
        dict(
            face_id=int(k + 1),
            first_area_mm2=left[k],
            second_area_mm2=right[k],
            first_MPa=p[k] if left[k] > 0 else None,
            second_MPa=q[k] if right[k] > 0 else None,
            first_high=bool(high_a[k]),
            second_high=bool(high_b[k]),
            delta_mm2=tb[k] - ta[k],
            area_mm2=area[k],
            pressure_mm2=pressure[k],
            contact_set_mm2=status[k],
        )
        for k in order
        if active[k]
    ]
    return ret, details


def motion(A, B, i, j, key, cut, ends):
    """両端で高圧の面番号が同じ場合、その面群の面積への寄与を求める。
    組み替え中にその面が圧力境界を跨いでも、集計する面番号は替えない。
    """
    high = [rank["state"](z)[0] > cut for z in ends]
    if not np.array_equal(*high) or not high[0].any():
        return []
    masks = high[0]
    thick = runpy.run_path(str(root / "check-pip-thickness.py"))
    section = runpy.run_path(str(root / "check-pip-quadrature.py"))["sections"]
    if A.par[key][4] != B.par[key][4]:
        raise ValueError("探索距離が異なります")
    base, parts = thick["for_pair"](A, B, thick["midsurface"](A.d), thick["midsurface"](B.d), key, i, j)
    samples = []
    changed = 0
    for geometry in thick["swapped"](base, parts, B, key, j):
        raw = section(*geometry, 8, A.par[key][4])
        area = raw[:, 0]
        if not np.isfinite(area).all() or area.min() < 0:
            raise ValueError("接触面積の再構築に失敗しました")
        samples.append((area[masks].sum(), area.sum(), (masks - 0.05) @ area))
        if any(not np.array_equal((area > 0) & (raw[:, 1] * job.par[key][3] > cut * area), masks) for job in (A, B)):
            changed += 1
    for values, expected in zip((samples[0], samples[-1]), ends, strict=True):
        if not np.allclose(values[:2], (expected[masks, 0].sum(), expected[:, 0].sum()), atol=1e-12, rtol=1e-11):
            raise ValueError("面積による寄与の両端が区間積分と異なります")
    estimates = [thick["attribution"](s, list(parts)) for s in np.asarray(samples).T]
    rows = []
    for component in parts:
        v, u, t = (r[component] for r in estimates)
        if abs(v[0] - 0.05 * u[0] - t[0]) > 1e-12:
            raise ValueError("高圧側と全面積から求めた寄与が一致しません")
        rows.append(
            dict(
                component=component,
                threshold_MPa=cut,
                combinations=len(samples),
                altered_high_sets=changed,
                high_mm2=v[0],
                total_mm2=u[0],
                margin_mm2=t[0],
                margin_min_mm2=t[1],
                margin_max_mm2=t[2],
            )
        )
    return rows


def study(A, B, axis, reproject):
    check_surface_axis(A.d.case, B.d.case, axis)
    samples = list(zip(A.frames(None), B.frames(None), strict=True))
    if any(a[0] != b[0] for a, b in samples):
        raise ValueError("共通の姿勢が必要です")
    poses = [a[0] for a, b in samples]
    rows, detail, motions = [], [], []
    for name in A.par:
        if not np.array_equal(A.x[A.par[name][1]], B.x[B.par[name][1]]):
            raise ValueError("主面の初期位置が異なります")
        states = [(A.calc(name, i, 0), B.calc(name, j, 0)) for (_, i), (_, j) in samples]

        def pressures(z):
            p, i = rank["state"](z)
            return np.nan if i is None else p[i]

        x, y = (np.array([pressures(pair[i]) for pair in states]) for i in (0, 1))
        d = curve(x, y, 0.05, 0.001, "pressure", [(k[0] == "e", float(k[1:])) for k in poses])
        if not d["defined"] or not np.isfinite(x - y).any():
            continue
        n = int(np.nanargmax(abs(x - y)))
        if x[n] == y[n]:
            continue
        cut = (x[n] + y[n]) / 2
        for k, ((_, i), (_, j)) in enumerate(samples):
            direct = states[k]
            options = [("solver", direct)]
            if reproject and abs(k - n) <= 1:
                options.append(("frozen8", (A.section(name, i, 8), B.section(name, j, 8))))
            for mode, (a, b) in options:
                result = margin(a, b, cut=cut)
                if result is None:
                    continue
                record, parts = result
                id_data = dict(
                    first=A.d.case.key,
                    second=B.d.case.key,
                    axis=axis,
                    first_xplt=A.info["files"]["solve.xplt"],
                    second_xplt=B.info["files"]["solve.xplt"],
                    contact=name,
                    peak_pose=poses[n],
                    pose=poses[k],
                    method=mode,
                )
                if k == n:
                    if mode == "solver" and (record["first_p95_MPa"] != x[n] or record["second_p95_MPa"] != y[n]):
                        raise ValueError("最大差の姿勢の再現に失敗しました")
                    detail.extend(id_data | r for r in parts)
                    if mode == "frozen8" and record["same_high_set"]:
                        motions.extend(id_data | r for r in motion(A, B, i, j, name, cut, (a, b)))
                rows.append(id_data | record)
    return rows, detail, motions


def continuation(B, C, axis, rows):
    """最初の対で選んだ姿勢と圧力境界を固定し、次の細分に当てる。

    P02 の最大差の姿勢を選び直す機能とは独立。中間の試行は一次出力から
    読み直し、同じ積分法の結果を再現する。離隔した場合は順位を捏造しない。
    """
    check_surface_axis(B.d.case, C.d.case, axis)
    labels = [q.frames(None) for q in (B, C)]
    if [p for p, i in labels[0]] != [p for p, i in labels[1]]:
        raise ValueError("3段階で共通の姿勢が必要です")
    frames = [dict(group) for group in labels]
    checked = set()
    for original in rows:
        key, focus, mode = (original[k] for k in ("contact", "peak_pose", "method"))
        if original["pose"] != focus:
            continue
        if (
            original["axis"] != axis
            or original["second"] != B.d.case.key
            or original["second_xplt"] != B.info["files"]["solve.xplt"]
            or (key, mode) in checked
            or mode not in ("solver", "frozen8")
            or focus not in frames[0]
            or not np.array_equal(B.x[B.par[key][1]], C.x[C.par[key][1]])
        ):
            raise ValueError("中間の試行、姿勢、主面、または再積分の指定が不一致です")
        checked.add((key, mode))
        x, y = (
            q.calc(key, f[focus], 0) if mode == "solver" else q.section(key, f[focus], 8)
            for q, f in zip((B, C), frames, strict=True)
        )
        record = margin(x, y, cut=original["threshold_MPa"])
        if record is None:
            raise ValueError("固定した姿勢で3段階の接触を確認できません")
        tail, _ = record
        for k in ("p95_MPa", "face", "margin_mm2", "area_mm2", "high_mm2", "high_count"):
            if tail["first_" + k] != original["second_" + k]:
                raise ValueError("中間の試行の面圧または面積を再現できません")
        yield dict(
            reference=original["first"],
            reference_xplt=original["first_xplt"],
            first=original["second"],
            first_xplt=original["second_xplt"],
            second=C.d.case.key,
            second_xplt=C.info["files"]["solve.xplt"],
            contact=key,
            axis=axis,
            pose=focus,
            method=mode,
            reference_p95_MPa=original["first_p95_MPa"],
            reference_face=original["first_face"],
            reference_margin_mm2=original["first_margin_mm2"],
            **tail,
        )
    if not checked:
        raise ValueError("追跡する最大差の姿勢がありません")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--axis", choices=SURFACE_AXES, default="solid_layers")
    p.add_argument("--reproject", action="store_true", help="最大差の姿勢と両隣を区間8点でも検算")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--next", dest="following", type=Path, help="先の2条件で選んだ姿勢と境界を保ち、次の細分でも同じ面積を追う"
    )
    a = p.parse_args()
    frozen = runpy.run_path(str(root / "check-pip-quadrature.py"))["Frozen"]
    middle = frozen(a.second)
    rows, faces, motions = study(frozen(a.first), middle, a.axis, a.reproject)
    extra = list(continuation(middle, frozen(a.following), a.axis, rows)) if a.following else []
    if not faces:
        raise ValueError("接触した同一姿勢での差がありません")
    a.out.mkdir(exist_ok=False, parents=True)
    for stem, data in (
        ("rank-margin", rows),
        ("rank-faces", faces),
        ("rank-motion", motions),
        ("rank-continuation", extra),
    ):
        if not data:
            continue
        with (a.out / (stem + ".csv")).open("x", newline="") as fp:
            writer = csv.DictWriter(fp, list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        print(stem, len(data))


if __name__ == "__main__":
    main()
