"""支持層の体積比が指定値を下回る部分の初期体積・現在体積の上下界。

通常の倍精度で評価する。閾値は分布の診断用で、既存の J > 0 の検査とは独立。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import volume

_AXES = (1, 2, 3)
_GRID = volume._GRID / 2


@dataclass(frozen=True)
class Extent:
    limit: float
    reference: np.ndarray  # 要素ごとの初期体積の下・上界
    current: np.ndarray
    boxes: int
    level: int


def _ramp(t, b, c):
    """E[max(t-bY-cZ,0)]。Y,Z は独立な [0,1] 一様分布、b >= c >= 0。

    中点の反対側を使い、非常に小さい幅で三次式同士を引く操作を避ける。
    """
    center = 0.5 * (b + c)
    d = np.maximum(0.0, t - center)
    z = np.maximum(0.0, np.minimum(t, b + c - t))
    first = (z > 0) & (z < c)
    d[first] += z[first] / 6 * (z[first] / b[first]) * (z[first] / c[first])
    second = (z > 0) & ~first
    p, q = z[second], c[second]
    d[second] += (p * (p - q) + q * q / 3) / (2 * b[second])
    return d


def half_cube(slope, threshold):
    """[−1/2,1/2]³ 内で slope·x < threshold となる体積。"""
    u = np.asarray(slope, dtype=float)
    r = np.asarray(threshold, dtype=float)
    if u.shape != (len(r), 3) or r.ndim != 1 or not np.isfinite(u).all() or not np.isfinite(r).all():
        raise ValueError("切断面の係数が不正です")
    c, b, a = np.sort(np.abs(u), axis=1).T
    half = 0.5 * (a + b + c)
    keep = np.abs(r) < half
    out = ((r > 0) & ~keep).astype(float)
    # 最大成分を解析的に積分。残る2方向の切断面積をさらに積分する。
    t = half[keep] - np.abs(r[keep])
    p, q, s = a[keep], b[keep], c[keep]
    val = (_ramp(t, q, s) - _ramp(t - p, q, s)) / p
    out[keep] = np.where(r[keep] > 0, 1.0 - val, val)
    if np.any((out < -1.0e-12) | (out > 1.0 + 1.0e-12)):
        raise ValueError("切断体積の割合が範囲外です")
    return np.clip(out, 0, 1)


def _slabs(h):
    """d−J₀D を一次式と残差に分け、平行な二平面で低 J の部分を挟む。"""
    slope = np.column_stack([(np.take(h, 2, axis=k) - np.take(h, 0, axis=k)).mean(axis=(1, 2)) for k in _AXES])
    flat = h.reshape(len(h), 27)
    perturbation = flat - slope @ _GRID.T
    lo = half_cube(slope, -perturbation.max(axis=1))
    hi = half_cube(slope, -perturbation.min(axis=1))
    return lo, hi, perturbation.reshape(h.shape), slope


def _weighted(poly, lo, hi):
    """行列式を重みにする。補集合の評価も使う。積分全体は全制御係数の平均。"""
    mean = poly.mean(axis=_AXES)
    a = np.maximum(0.0, poly.min(axis=_AXES))
    b = poly.max(axis=_AXES)
    lower = np.maximum(lo * a, mean - (1 - lo) * b)
    upper = np.minimum(hi * b, mean - (1 - hi) * a)
    return np.column_stack((np.maximum(lower, 0.0), np.minimum(upper, mean)))


def _variation(a):
    return np.column_stack([np.abs(np.diff(a, axis=k)).max(_AXES) for k in _AXES])


def _mixed(ref, cur, h):
    lo, hi, e, slope = _slabs(h)
    initial, now = (_weighted(p, lo, hi) for p in (ref, cur))
    # 係数の曲がりと行列式の変化が大きい方向を優先。平坦な方向だけを延々と割らない。
    span = np.ptp(h, axis=_AXES)[:, None]
    relative = _variation(ref) / ref.mean(axis=_AXES)[:, None] + _variation(cur) / cur.mean(axis=_AXES)[:, None]
    direction = np.argmax(_variation(e) / span + relative + 0.01 * np.abs(slope) / span, axis=1)
    return np.column_stack((initial, now)), direction


def _estimate(reference, current, index, limit, scale, total):
    """一つの深さの残った箱を処理し、未確定なものを二分する情報を返す。"""
    # 反転した試行では符号の判定だけに current を使い、重みは初期体積のみ。
    h = current if limit is None else current - limit * reference
    if limit is None:
        current = reference
    inside = (h.max(axis=_AXES) <= 0) & (h.min(axis=_AXES) < 0)
    boundary = np.flatnonzero((h.min(axis=_AXES) < 0) & ~inside)
    # 自然座標の立方体 [-1,1]³ の体積は8。どの軸で二分しても体積は半分。
    complete = np.column_stack(
        [
            np.bincount(index[inside], weights=scale * a[inside].mean(axis=_AXES), minlength=total)
            for a in (reference, current)
        ]
    )
    values = np.empty((len(boundary), 4))
    axes = np.empty(len(boundary), int)
    for j in range(0, len(boundary), 4096):
        ids = slice(j, j + 4096)
        b = boundary[ids]
        values[ids], axes[ids] = _mixed(reference[b], current[b], h[b])
    # d < limit·D の領域上では現在体積に初期体積からの上界も使える。
    if limit is not None:
        values[:, 3] = np.minimum(values[:, 3], limit * values[:, 1])
    values *= scale
    return np.repeat(complete, 2, axis=1), boundary, values, axes


def _accumulate(total, index, values):
    for j in range(4):
        total[:, j] += np.bincount(index, weights=values[:, j], minlength=len(total))


def extent(reference, current, limit, *, rtol=0.01, max_level=60, max_active=131072):
    """J < limit を満たす実体積の区間を要素別に返す。

    停止条件は領域全体で、初期・現在のそれぞれの上界の rtol 倍。
    どちらかの精度が不足した場合には結果を採用しない。
    """
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("体積評価の条件が不正です")
    return _bounds(reference, current, limit, rtol, max_level, max_active)


@dataclass(frozen=True)
class Inversion:
    reference: np.ndarray
    boxes: int
    level: int


def inverted(reference, current, *, rtol=0.01, max_level=90, max_active=131072):
    """棄却した試行の J < 0 の部分を初期体積で測る。応力も現在体積も定義しない。"""
    return _bounds(reference, current, None, rtol, max_level, max_active)


def _bounds(reference, current, limit, rtol, max_level, max_active):
    ref, g0 = volume.determinants(reference)
    cur, g1 = volume.determinants(current)
    if not 0 < rtol < 1 or type(max_level) is not int or max_level < 0 or type(max_active) is not int or max_active < 2:
        raise ValueError("体積評価の条件が不正です")
    if cur.shape != ref.shape:
        raise ValueError("初期形状と変形後の要素数が異なります")
    if volume.bound(ref, ref if limit is None else cur).lower <= 0:
        raise ValueError("変形した支持層が正の体積を持ちません")
    n = len(ref)
    index = np.arange(n)
    full = np.column_stack((g0.sum(1), g1.sum(1)))
    if not np.allclose(full, 8 * np.column_stack((ref.mean(axis=_AXES), cur.mean(axis=_AXES))), rtol=2e-12, atol=0):
        raise ValueError("積分点から求めた体積と多項式の積分が不一致です")
    if limit is None:
        full[:, 1] = full[:, 0]
    lower = np.zeros_like(full)
    upper = full.copy()
    # 以後分割しない箱の上下界。各段階で予算の小さいものだけを残し、体積は捨てない。
    fixed = np.zeros((n, 4))
    frozen = np.zeros(2)
    boxes = 0
    scale = 8.0
    for level in range(max_level + 1):
        boxes += len(index)
        complete, b, values, axes = _estimate(ref, cur, index, limit, scale, n)
        fixed += complete
        estimates = fixed.copy()
        _accumulate(estimates, index[b], values)
        lower = np.maximum(lower, estimates[:, ::2])
        upper = np.minimum(upper, estimates[:, 1::2])
        if not np.isfinite(estimates).all() or np.any(lower > upper + 1.0e-11 * full):
            raise ValueError("体積の上下界に矛盾があります")
        lower = np.minimum(lower, upper)
        width = (upper - lower).sum(0)
        goal = rtol * upper.sum(0)
        if np.all(width <= goal):
            r, c = np.stack((lower, upper), axis=-1).transpose(1, 0, 2)
            if limit is None:
                return Inversion(r, boxes, level)
            return Extent(limit, r, c, boxes, level)
        if level == max_level or not len(b):
            break
        # 誤差の小さい箱はそれ以上分けない。丸めで幅が負なら 0 として扱う。
        w = np.maximum(0, values[:, 1::2] - values[:, ::2])
        # 上界がまだ緩い段階で誤差を使い切らないよう、凍結の予算に限り下界を使う。
        budget = 0.08 * rtol * lower.sum(0)
        inactive = np.all(w <= np.maximum(0, budget - frozen) / len(b), axis=1)
        if inactive.any():
            _accumulate(fixed, index[b[inactive]], values[inactive])
            frozen += w[inactive].sum(0)
            b, axes = b[~inactive], axes[~inactive]
        if not len(b) or len(b) * 2 > max_active:
            break
        ref, cur = (volume._split(a[b], axes) for a in (ref, cur))
        index = np.repeat(index[b], 2)
        scale *= 0.5
    raise RuntimeError(f"低 J の体積が指定精度に達しません level={level} active={len(b)} width={width} goal={goal}")


def samples(g, x, plan, limits):
    """実際に平衡計算に使った積分点での標本和。総和は8点積分と各要素で照合する。"""
    from . import rim_subcells

    ref = g.reference
    cur = x[g.cells]
    cell_volume = np.column_stack([volume.determinants(a)[1].sum(1) for a in (ref, cur)])
    if not np.allclose(cell_volume[:, 0], g.volume.sum(1), rtol=2.0e-11, atol=0):
        raise ValueError("初期体積の不一致があります")
    counts = np.zeros(len(limits), int)
    approx = np.zeros((len(limits), 2))
    total = np.zeros_like(cell_volume)
    smallest = np.inf
    for k in range(0, len(plan.element), 256):
        rows = slice(k, k + 256)
        grad, dv, _, _ = rim_subcells.integration(g, plan, g.rule, rows)
        ids = plan.element[rows]
        rel = cur[ids] - cur[ids, :1]
        J = np.linalg.det(rel.transpose(0, 2, 1)[:, None] @ grad)
        if not np.isfinite(J).all() or J.min() <= 0:
            raise ValueError("不正な積分点の体積比です")
        smallest = min(smallest, J.min())
        dw = dv * J
        np.add.at(total, ids, np.column_stack((dv.sum(1), dw.sum(1))))
        for i, limit in enumerate(limits):
            mask = J < limit
            counts[i] += mask.sum()
            approx[i] += (dv[mask].sum(), dw[mask].sum())
    if not np.allclose(cell_volume, total, rtol=2.0e-10, atol=0):
        raise ValueError("積分区画の総体積が一致しません")
    return cell_volume, smallest, counts, approx


def corner_ratio(base, deformed, vertex):
    """頂点での体積比。保存された倍精度座標をそのまま有理数で計算する。"""
    from fractions import Fraction

    from .constitutive import CORNERS

    natural = (CORNERS + 1) // 2
    if np.shape(vertex) != (3,) or not np.all(np.isin(vertex, (0, 1))):
        raise ValueError("頂点の指定が不正です")
    ids = [
        np.flatnonzero((natural == np.abs(np.asarray(vertex) - e)).all(axis=1)).item()
        for e in np.vstack((np.zeros(3, int), np.eye(3, dtype=int)))
    ]

    def det(points):
        p = np.asarray(points, float)
        if p.shape != (8, 3) or not np.isfinite(p).all():
            raise ValueError("有限な HEX8 の座標が必要です")
        items = [[Fraction.from_float(float(t)) for t in row] for row in p[ids]]
        a, b, c = [[x - y for x, y in zip(row, items[0], strict=True)] for row in items[1:]]
        return sum(a[k] * (b[(k + 1) % 3] * c[(k + 2) % 3] - b[(k + 2) % 3] * c[(k + 1) % 3]) for k in range(3))

    d = det(base)
    if d * (-1) ** int(np.sum(vertex)) <= 0:
        raise ValueError("頂点の初期形状が不正です")
    return det(deformed) / d


def corner_changes(base, before, after, vertex):
    """3 辺の変化を全順序で入れ替え、頂点 J の差と距離に分ける。

    節点順と局所軸の対応は呼出側による。棄却した配置を含めて行列式だけを扱う。
    """
    from .constitutive import CORNERS
    from .pressure_split import path_terms

    first, last = (float(corner_ratio(base, y, vertex)) for y in (before, after))
    ids = [
        np.flatnonzero(((CORNERS + 1) // 2 == np.abs(np.asarray(vertex) - e)).all(axis=1)).item()
        for e in np.vstack((np.zeros(3, int), np.eye(3, dtype=int)))
    ]

    def edges(y):
        p = np.asarray(y)[ids]
        return p[1:] - p[:1]

    def det(a, b, c):
        return np.dot(a, np.cross(b, c))

    ref = edges(base)
    pair = np.stack([edges(y) for y in (before, after)])
    z = np.empty((2, 2, 2))
    for i, j, k in np.ndindex(z.shape):
        z[i, j, k] = det(pair[i, 0], pair[j, 1], pair[k, 2]) / det(*ref)
    if not np.allclose([z[0, 0, 0], z[1, 1, 1]], [first, last], rtol=1e-10, atol=1e-12):
        raise ValueError("頂点の辺で求めた体積比と有理数の計算に不一致があります")
    axes = ("edge_r", "edge_s", "edge_t")
    lengths = {
        f"{axis}_{name}_mm": float(value)
        for name, y in (("initial", ref), ("before", pair[0]), ("after", pair[1]), ("change", pair[1] - pair[0]))
        for axis, value in zip(axes, np.linalg.norm(y, axis=1), strict=True)
    }
    return dict(before_J=first, after_J=last, **lengths, **path_terms(z, axes, unit="_J"))


def edge_ratio(base, deformed, point, axis=1):
    """指定した HEX8 の辺で J の最小値と符号を調べる。節点は丸め直さずに有理数化。

    辺に沿う方向は一定、他の 2 方向の微分は一次式。行列式の二次式を
    直接組み立て、d − λ D の最小値が非負なら J ≥ λ を利用する。
    """
    from fractions import Fraction

    from .constitutive import CORNERS

    s = np.asarray(point, dtype=float)
    if (
        s.shape != (3,)
        or type(axis) is not int
        or axis not in range(3)
        or not 0 <= s[axis] <= 1
        or not np.isin(np.delete(s, axis), (0, 1)).all()
    ):
        raise ValueError("辺上の点と、その方向を指定してください")
    vertex = ((CORNERS + 1) // 2).astype(int)

    def coefficients(coords):
        p = np.asarray(coords, float)
        if p.shape != (8, 3) or not np.isfinite(p).all():
            raise ValueError("有限な HEX8 の座標が必要です")
        y = np.array([[Fraction.from_float(float(t)) for t in row] for row in p], dtype=object)
        deriv = []
        for t in (0, 1):
            origin = s.astype(int)
            origin[axis] = t
            a = []
            for j in range(3):
                ends = []
                for bit in (0, 1):
                    loc = origin.copy()
                    loc[j] = bit
                    ends.append(y[np.flatnonzero((vertex == loc).all(1)).item()])
                a.append(ends[1] - ends[0])
            deriv.append(np.array(a))
        u, v, w = np.roll(np.asarray(deriv), -axis, axis=1).transpose(1, 0, 2)
        v0, v1 = v[0], v[1] - v[0]
        w0, w1 = w[0], w[1] - w[0]

        def det(a, b):
            return sum(u[0, k] * (a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3]) for k in range(3))

        return np.array([det(v0, w0), det(v1, w0) + det(v0, w1), det(v1, w1)], dtype=object)

    def value(poly, t):
        a, b, c = poly
        return a + t * (b + c * t)

    def knots(poly):
        _, b, c = poly
        if c and 0 < (t := -b / (2 * c)) < 1:
            return [Fraction(0), t, Fraction(1)]
        return [Fraction(0), Fraction(1)]

    def minimum(poly):
        return min(value(poly, t) for t in knots(poly))

    D = coefficients(base)
    d = coefficients(deformed)
    if minimum(D) <= 0:
        raise ValueError("初期の辺の内部に非正の行列式があります")
    lo = -max(abs(value(d, t)) for t in knots(d)) / minimum(D)
    location = Fraction.from_float(float(s[axis]))
    J = value(d, location) / value(D, location)
    hi = J
    for _ in range(80):
        mid = (lo + hi) / 2
        if minimum(d - mid * D) >= 0:
            lo = mid
        else:
            hi = mid
    # 各単調区間内で負になる部分の長さ。境界を二分し、零点自体は数えない。
    lower = upper = Fraction(0)
    times = knots(d)
    for a, b in zip(times[:-1], times[1:], strict=True):
        neg = value(d, a) < 0
        if neg == (value(d, b) < 0):
            if neg:
                lower += b - a
                upper += b - a
            continue
        left, right = a, b
        for _ in range(60):
            mid = (left + right) / 2
            if (value(d, mid) < 0) == neg:
                left = mid
            else:
                right = mid
        lower += left - a if neg else b - right
        upper += right - a if neg else b - left

    # 端数処理でも包含を維持する。
    def outward(q, low):
        f = float(q)
        if (low and f > q) or (not low and f < q):
            return float(np.nextafter(f, -np.inf if low else np.inf))
        return f

    return dict(
        sample_J=float(J),
        sample_exact=str(J),
        endpoints_J=[float(value(d, t) / value(D, t)) for t in (0, 1)],
        minimum_lower_J=outward(lo, True),
        minimum_upper_J=outward(hi, False),
        negative_lower=outward(lower, True),
        negative_upper=outward(upper, False),
    )
