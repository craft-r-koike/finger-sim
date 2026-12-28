"""中央索と支持層が局所的に同一平面になるときの予測用丸め。

支持層の向かい合う二辺とその間の三角面の稜が全て同じ中央索の辺に
接触する場合だけを扱う。3 本の法線錐を全て満たすには壁がほぼ平面に
なる必要がある。共通の接平面を用いて丸め、厳密な符号と通常の接触
検査が一致する候補に限る。接触の許容値・変位の拘束・荷重は変えない。
"""

from fractions import Fraction
from itertools import product

import numpy as np


def _axis(e, f, direction):
    a, b, c = e
    u, v, w = f
    n = np.array([b * w - c * v, c * u - a * w, a * v - b * u], dtype=object)
    return n if n @ direction > 0 else -n


def _member(d, n):
    # (d·n)/(|d| |n|) >= -128 eps。二乗後は平方根も実数の丸めも不要。
    h = d @ n
    return h >= 0 or h * h * (2**90) <= (n @ n) * (d @ d)


def inside_cones(y, corner, normal):
    """短い辺で退化する4条件を有理数で照合する。入力は [S,D,B,T,C,A]。

    横辺 T–S と B–D の内側への微分、および中心へ向かう稜の
    両隣への微分を評価する。外側の4条件などは呼出側で全候補を検査する。
    """
    if y.shape != (6, 3) or not 0 <= corner < 4 or not np.isfinite(y).all() or not np.any(normal):
        raise ValueError("壁の四隅、横辺の両端と接触法線が必要です")
    x = np.array([[Fraction(float(a)) for a in row] for row in y], dtype=object)
    e = x[4] - x[5]
    for i in [0, 1]:
        f = x[3 - i] - x[i]
        r = x[3 - i] - x[5]
        n = _axis(e, f, normal)
        det = n @ n
        if det == 0:
            return False
        # e u + f v = r の最小二乗。共通垂線の足は線分の内部。
        v = ((e @ e) * (f @ r) - (e @ f) * (e @ r)) / det
        u = ((f @ f) * (e @ r) - (e @ f) * (f @ r)) / det
        if not (0 < v < 1 and 0 < u < 1):
            return False
        d = (x[2 + i] - x[3 - i]) * (1 - v) + (x[1 - i] - x[i]) * v
        if not _member(d, n):
            return False
    a = x[corner]
    n = _axis(x[:4].sum(0) / 4 - a, e, normal)
    return n @ n > 0 and all(_member(x[(corner + j) % 4] - a, n) for j in (-1, 1))


def rounded_planes(y):
    """既に丸め幅内で共面の6点を、同一の基準面からの距離で丸め直す。

    各成分の移動は元の値での倍精度の間隔の6倍以内。最小二乗平面と
    各点を通る平行面を試す。機械精度を超える凹凸は平滑化しない。
    """
    if y.shape != (6, 3) or y.dtype != np.float64 or not np.isfinite(y).all():
        raise ValueError("6頂点の有限な倍精度座標が必要です")
    delta = y - y[0]
    _, v, vt = np.linalg.svd(delta - delta.mean(0), full_matrices=False)
    spacing = np.abs(np.spacing(y))
    if v[-1] > 8 * np.max(spacing) or v[1] <= 256 * np.finfo(float).eps * v[0]:
        return
    normal = vt[-1]
    height = delta @ normal
    seen = {y.tobytes()}
    for n in [1, 2, 3, 4, 6]:
        offsets = np.asarray(list(product(range(-n, n + 1), repeat=3)))
        # 同距離なら移動量の小さい組を先に試す。平面と平行な移動は不要。
        offsets = offsets[np.argsort((offsets * offsets).sum(axis=1), kind="stable")]
        changes = spacing[:, None, :] * offsets
        levels = height[:, None] + changes @ normal
        for target in np.r_[height.mean(), height]:
            chosen = np.argmin(abs(levels - target), axis=1)
            z = y + changes[np.arange(len(y)), chosen]
            key = z.tobytes()
            if key in seen or np.any(abs(z - y) > 6 * spacing):
                continue
            seen.add(key)
            yield z
