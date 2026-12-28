"""同じ直前姿勢から法線係数を動かしたときの面圧の連続部分と順位面の交代。"""

from __future__ import annotations

import numpy as np

from .pressure import pressure_interval


def percentile(table):
    """各主面の面積と法線荷重を使う。非接触の面圧は未定義。"""
    a = np.asarray(table)
    if a.ndim != 2 or a.shape[1] != 2 or not len(a):
        raise ValueError("主面ごとの面積と法線荷重の 2 列が必要です")
    return pressure_interval(*a.T)


def bracket(a, b):
    """両端の 2 面の圧力を使い、固定した面の変化と面の交代を両順序で分ける。"""
    if np.shape(a) != np.shape(b):
        raise ValueError("同じ主面の組で比較してください")
    left, right = percentile(a), percentile(b)
    before, after = (v["face_id"] if v else None for v in (left, right))
    item = dict(
        first_face=before,
        second_face=after,
        kind="unloaded",
        change_MPa=None,
        new_minus_old_left_MPa=None,
        new_minus_old_right_MPa=None,
        fixed_MPa=None,
        selection_MPa=None,
    )
    if not left or not right:
        item["kind"] = "onset" if right else "loss" if left else "unloaded"
        return item
    item["change_MPa"] = right["p95_MPa"] - left["p95_MPa"]
    old, new = before - 1, after - 1
    if not a[new, 0] or not b[old, 0]:
        item["kind"] = "missing"
        return item
    p, q = (v[[old, new], 1] / v[[old, new], 0] for v in (a, b))
    gap, other = p[1] - p[0], q[1] - q[0]
    item.update(
        kind="same" if old == new else "order" if gap * other <= 0 else "area",
        new_minus_old_left_MPa=gap,
        new_minus_old_right_MPa=other,
        fixed_MPa=float(np.mean(q - p)),
        selection_MPa=(gap + other) / 2,
    )
    if abs(item["change_MPa"] - item["fixed_MPa"] - item["selection_MPa"]) > 1e-11:
        raise ValueError("順位と同一面の変化が閉じません")
    return item


def steps(subdivisions, depth, sample):
    """均等な列を解き、両端の順位面が異なる区間だけを二分する。未検出の交代は保証しない。

    sample(j, seed) は j 番の平衡を解き、接触面ごとの二列を返す。
    隣接する解を初期推定にのみ使い、速度・加速度・摩擦履歴は変更しない。
    """
    if not 1 <= subdivisions <= 256 or subdivisions & (subdivisions - 1) or not 0 <= depth <= 12:
        raise ValueError("等分数には 256 以下の 2 のべき、二分回数には 0〜12 を指定してください")
    stride = 1 << depth
    n = stride * subdivisions
    faces = {}
    active = list(range(0, n + 1, stride))

    def save(j, source):
        row = percentile(sample(j, source))
        faces[j] = row["face_id"] if row else None

    for j in active:
        save(j, j - stride if j else None)
    yield active
    for _ in range(depth):
        nodes = []
        for i, j in zip(active[:-1], active[1:], strict=True):
            nodes.append(i)
            if faces[i] != faces[j]:
                mid = (i + j) // 2
                save(mid, i)
                nodes.append(mid)
        active = nodes + [n]
        yield active


def summarize(edges):
    """始点と終点が同じ分割列同士で寄与を比較。途中での欠測があれば合計しない。"""
    if not edges:
        raise ValueError("比較区間が空です")
    rows = [e for e in edges if e["kind"] != "same"]
    count = sum(e["fixed_MPa"] is None for e in edges)

    def total(field, keep):
        return None if count else sum((r[field] for r in keep), 0.0)

    return dict(
        intervals=len(edges),
        switches=len(rows),
        missing=count,
        area_events=sum(e["kind"] == "area" for e in rows),
        order_events=sum(e["kind"] == "order" for e in rows),
        change_MPa=total("change_MPa", edges),
        fixed_MPa=total("fixed_MPa", edges),
        selection_MPa=total("selection_MPa", edges),
        area_MPa=total("selection_MPa", [e for e in rows if e["kind"] == "area"]),
        order_MPa=total("selection_MPa", [e for e in rows if e["kind"] == "order"]),
        largest_change_MPa=max((abs(e["change_MPa"]) for e in rows if e["change_MPa"] is not None), default=None),
    )


def difference(a, b, h, face):
    """同じ主面での係数方向の両側差分。前後で順位が変わる場合にも固定した番号を使う。"""
    if not (0 < h < np.inf) or np.shape(a) != np.shape(b) or not 1 <= face <= len(a):
        raise ValueError("係数の摂動幅または主面が不正です")
    i = face - 1
    if a[i, 0] <= 0 or b[i, 0] <= 0:
        raise ValueError("係数摂動で観察面が接触を失いました")
    x, y = (percentile(v) for v in (a, b))
    da, df = (b - a).T / (2 * h)
    return dict(
        fixed_MPa=(b[i, 1] / b[i, 0] - a[i, 1] / a[i, 0]) / (2 * h),
        selected_MPa=(y["p95_MPa"] - x["p95_MPa"]) / (2 * h),
        same=bool(x["face_id"] == face == y["face_id"]),
        face_area_mm2=da[i],
        face_load_N=df[i],
        area_mm2=da.sum(),
        normal_N=df.sum(),
    )


def crossing(a, b):
    """P95 の変化を挟む固定圧で、累積面積が 95% を横切った内訳を調べる。

    各面の圧力の大小で指示関数 I を作る。全体の基準面積も動くので
    A(I-0.95) を足す。片側で荷重を失う面に仮の圧力は与えない。
    """
    q = bracket(a, b)
    if q["kind"] == "same" or not q["change_MPa"]:
        raise ValueError("両側の P95 が異なる順位交代区間が必要です")
    x, y = (percentile(v)["p95_MPa"] for v in (a, b))
    c = x + 0.5 * (y - x)
    if not min(x, y) < c < max(x, y):
        raise ValueError("両端の間に数値で区別できる圧力がありません")

    def contribution(table):
        area, f = table.T
        p = np.zeros_like(area, dtype=float)
        inside = area > 0
        np.divide(f, area, out=p, where=inside)
        sign = np.where(inside, (p <= c) - 0.95, 0.0)
        return area, sign, (area * sign).sum(), np.min(abs(p[inside] - c))

    al, sl, left, pl = contribution(a)
    ar, sr, right, pr = contribution(b)
    common = (al > 0) & (ar > 0)
    gained = (al == 0) & (ar > 0)
    lost = (al > 0) & (ar == 0)
    moved = common & (sl != sr)
    position = ((ar - al) * (sl + sr) * 0.5)[common].sum()
    passed = ((ar + al) * (sr - sl) * 0.5)[moved].sum()
    new = (ar * sr)[gained].sum()
    off = -(al * sl)[lost].sum()
    err = right - left - position - passed - new - off
    direction = 1 if x < y else -1
    if not (direction * left >= -1e-12 and direction * right <= 1e-12 and abs(err) <= 1e-12):
        raise ValueError("固定圧の累積面積と順位の交代が整合しません")
    return dict(
        threshold_MPa=c,
        margin_MPa=min(pl, pr),
        left_mm2=left,
        right_mm2=right,
        persistent_area_mm2=position,
        crossing_mm2=passed,
        new_mm2=new,
        lost_mm2=off,
        crossing_faces=int(moved.sum()),
        new_faces=int(gained.sum()),
        lost_faces=int(lost.sum()),
        closure_mm2=err,
    )
