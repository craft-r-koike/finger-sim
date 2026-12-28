"""中央索の節点から支持層の壁への垂線を検査する。

幅のある双一次面に対し、遠い節点からの垂線は存在しない、または
複数になることがある。局所 Newton の結果だけで未検出としない。
"""

import math
from fractions import Fraction

import numpy as np


def _admissible(y, p, d):
    """垂線の足があり、節点側の法線錐にも入るための必要条件。"""
    P, A, C, Q = y.transpose(1, 0, 2)
    a, b, e, f = A - P, Q - P, C - Q, C - A
    t = np.stack([a, e, b, f], axis=1)
    r = p[:, None] - y
    # 面内の r は4頂点の凸結合、2接線は対辺ごとの凸結合。
    # いずれかの内積区間が0を含まなければ垂線の足はない。
    proj = np.einsum("nij,nkj->nik", r, t).reshape(len(y), 4, 2, 2)
    scale = np.maximum(1.0, np.maximum(abs(y).max((1, 2)), abs(p).max(1)))
    guard = 1024 * np.finfo(float).eps * scale**2
    clear = (proj.min((1, 3)) > guard[:, None]) | (proj.max((1, 3)) < -guard[:, None])
    # 未正規化法線は u, v の一次式。隣接節点へのある1方向で
    # 全四隅で厳しく負なら、領域内のどの法線もこの頂点を支えない。
    n = np.stack([np.cross(a, b), np.cross(a, f), np.cross(e, b), np.cross(e, f)], axis=1)
    dot = np.einsum("nij,nkj->nik", n, d)
    longest = np.linalg.norm(t, axis=2).max(1)
    extent = np.linalg.norm(d, axis=2)
    margin = guard[:, None] * longest[:, None] * (extent + longest[:, None])
    blocked = (dot.max(1) < -margin).any(1)
    return ~clear.any(1) & ~blocked


def _convex(y, p):
    """距離の二乗の Hessian が面全体で正定値となる十分条件。"""
    P, A, C, Q = y.transpose(1, 0, 2)
    u = np.stack([A - P, C - Q], axis=1)
    v = np.stack([Q - P, C - A], axis=1)
    a = np.einsum("nij,nkj->nik", u, u).min((1, 2))
    b = np.einsum("nij,nkj->nik", v, v).min((1, 2))
    twist = C - Q - A + P
    cross = np.einsum("nij,nkj->nik", u, v)
    term = np.einsum("nij,nj->ni", p[:, None] - y, twist)
    c = abs(cross[:, :, :, None] - term[:, None, None]).max((1, 2, 3))
    eps = 1024 * np.finfo(float).eps * np.maximum(1.0, np.maximum(abs(y).max((1, 2)), abs(p).max(1))) ** 2
    return (a > eps) & (b > eps) & ((a - eps) * (b - eps) > (c + eps) ** 2)


def _numerators(y, p):
    """v の一変数に消去する。入力の二進浮動小数点を丸め直さず整数にそろえる。"""
    points = np.vstack((y, p))
    if points.shape != (5, 3) or not np.isfinite(points).all():
        raise ValueError("双一次面の四隅と節点が必要です")
    ratios = [float(t).as_integer_ratio() for t in points.flat]
    den = max(d for _, d in ratios)
    P, A, C, Q, X = np.array([n * (den // d) for n, d in ratios], dtype=object).reshape(5, 3)
    a, b, d, r = A - P, Q - P, C - A - Q + P, X - P
    # S=P+u(a+vd)+vb, D=|a+vd|², N=(a+vd)·(r-vb)。第1式から u=N/D。
    D = (a @ a, 2 * (a @ d), d @ d)
    N = (a @ r, d @ r - a @ b, -(d @ b))
    # F=D² (X−S)·(b+ud)。F' < 0 の単根なら距離の二乗は厳しい極小。
    F = [0] * 6
    for i in range(3):
        for j in range(3):
            F[i + j] += (r @ b) * D[i] * D[j] + N[1] * N[i] * D[j] - (a @ d) * N[i] * N[j]
            F[i + j + 1] += -(b @ b) * D[i] * D[j] + 2 * N[2] * N[i] * D[j] - D[2] * N[i] * N[j]
    return D, N, F


def _bernstein(coefs):
    """[0,1] 上の Bernstein 係数に次数の階乗を掛けて整数のまま扱う。"""
    n = len(coefs) - 1
    return tuple(
        sum(math.comb(i, j) * math.factorial(j) * math.factorial(n - j) * coefs[j] for j in range(i + 1))
        for i in range(n + 1)
    )


def _halves(x):
    """二等分後の両側に同じ正の 2^n を掛けた係数。"""
    left, right = [], []
    while x:
        left.append(x[0] << (len(x) - 1))
        right.append(x[-1] << (len(x) - 1))
        x = tuple(a + b for a, b in zip(x[:-1], x[1:], strict=True))
    return tuple(left), tuple(reversed(right))


def certified(y, p, foot):
    """面内に垂線がないか、計算済みの足が唯一の極小であるかを厳密な符号で確認。

    各候補に対する Newton の解や力は変更しない。複数、退化、境界の不確定は
    そのまま未解決として扱い、端の辺への最近点で置き換えない。
    """
    D, N, F = _numerators(y, p)
    # 面内で a+vd がゼロになり得るとき、または消去した式が恒等的にゼロの場合。
    if not any(F) or D[0] == 0 or sum(D) == 0 or (-2 * D[2] < D[1] < 0 and 4 * D[0] * D[2] <= D[1] ** 2):
        return False
    if foot is not None:
        if not np.isfinite(foot).all():
            return False
        u, v = (float(t).as_integer_ratio() for t in foot)

    def close(pair, num, den):
        return abs(pair[0] * den - num * pair[1]) * 10**10 <= pair[1] * den

    isolated = set()
    work = [(0, 0, tuple(_bernstein(t) for t in (D, N, F)))]
    for _ in range(2048):
        if not work:
            return len(isolated) == int(foot is not None)
        depth, i, parts = work.pop()
        d, n, f = parts
        if min(f) > 0 or max(f) < 0:
            continue
        m = tuple(a - b for a, b in zip(d, n, strict=True))
        if max(n) < 0 or max(m) < 0:
            continue
        # 微分の Bernstein 係数は隣接差の正倍。両端を含む単根を数える。
        if (
            foot is not None
            and min(d) > 0
            and f[0] >= 0 >= f[-1]
            and all(a > b for a, b in zip(f[:-1], f[1:], strict=True))
        ):
            if f[0] == 0 or f[-1] == 0:
                j = 0 if f[0] == 0 else -1
                if n[j] < 0 or m[j] < 0:
                    continue
                loc = i + (j != 0)
                if not (close(u, n[j], d[j]) and close(v, loc, 1 << depth)):
                    return False
                # 分割点が左右の区間の端になっても1回だけ数える。
                isolated.add(Fraction(loc, 1 << depth))
                continue
            if (
                min(n) >= 0
                and min(m) >= 0
                and all(close(u, a, b) for a, b in zip(n, d, strict=True))
                and all(close(v, j, 1 << depth) for j in (i, i + 1))
            ):
                isolated.add((i, depth))
                continue
        if depth >= 64 or len(isolated) > 1:
            return False
        for j, half in enumerate(zip(*map(_halves, parts), strict=True)):
            work.append((depth + 1, 2 * i + j, half))
    return False


def verify(y, p, near, projected, *, coordinates=None):
    """有効な垂線がないことを示せない未解決の組は検査を中止する。"""
    d = near - p[:, None]
    ids = np.flatnonzero(_admissible(y, p, d))
    if not len(ids):
        return
    # 面内で垂線が収束し一意なら、法線錐との照合は呼出側に任せる。
    ok = projected[ids] & _convex(y[ids], p[ids])
    ids = ids[~ok]
    pieces = y[ids]
    for _ in range(16):
        if not len(ids):
            return
        if len(ids) > 16384:
            break
        P, A, C, Q = pieces.transpose(1, 0, 2)
        center = pieces.mean(1)
        u, v, w, t = (P + A) / 2, (A + C) / 2, (C + Q) / 2, (Q + P) / 2
        pieces = np.stack([P, u, center, t, u, A, v, center, center, v, C, w, t, center, w, Q], axis=1).reshape(
            -1, 4, 3
        )
        ids = ids.repeat(4)
        use = _admissible(pieces, p[ids], d[ids])
        ids, pieces = ids[use], pieces[use]
    for j in np.unique(ids):
        # 区間分割だけでは足の存在・一意性を確定できない候補を独立に判定。
        if projected[j] and coordinates is None:
            ok = False
        else:
            ok = certified(y[j], p[j], coordinates[j] if projected[j] else None)
        if not ok:
            raise FloatingPointError(f"壁の双一次面上で中央索節点の垂線を確定できません（候補 {int(j)}）")
