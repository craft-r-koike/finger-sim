"""付着縁の二つの保存姿勢の間を検査。線形補間した節点と時々刻々の面法線を使う。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from math import comb

import numpy as np

from . import fold_bounds as static
from . import volume


@dataclass(frozen=True)
class Sweep:
    status: str
    upper_mm: float
    lower_mm: float
    visited: int
    depth: int
    side: int = -1
    face: int = -1
    time: float | None = None
    r: float | None = None
    s: float | None = None


@cache
def coefficients(n):
    """0～1 の等間隔 n+1 標本を同じ次数の Bernstein 係数に変換。"""
    x = np.arange(n + 1) / n
    return np.linalg.inv(np.stack([comb(n, i) * x**i * (1 - x) ** (n - i) for i in range(n + 1)], axis=1))


@cache
def halves(n):
    h = np.zeros((n + 1, n + 1))
    for i in range(n + 1):
        h[i, : i + 1] = [comb(i, j) * 0.5**i for j in range(i + 1)]
    return h, h[::-1, ::-1]


def transform(a, axis, matrix):
    x = np.moveaxis(a, axis, -1)
    return np.moveaxis(x @ matrix.T, -1, axis)


def dot(a, b):
    return np.einsum("...k,...k->...", a, b)


def frame(target):
    if target.shape[-2] == 4:
        p, a, c, q = np.moveaxis(target, -2, 0)
        origin = (p + a + c + q) / 4
        e, f, d = (a + c - p - q) / 2, (c + q - p - a) / 2, p - a + c - q
    else:
        origin, a, q = np.moveaxis(target, -2, 0)
        e, f, d = a - origin, q - origin, np.zeros_like(origin)
    return origin, e, f, d, np.cross(e, f)


def interpolate(x, t):
    return x[:, :1] + (x[:, 1:] - x[:, :1]) * t[None, :, None, None]


def candidates(side, skin):
    """面中心の法線 N と内向き辺の半平面。P = N·(辺 × (壁−頂点)) は時間の四次。"""
    t = np.arange(5) / 4
    target = interpolate(skin, t)
    _, e, f, d, N = frame(target)
    tangent = np.cross(N[:, :, None], np.roll(target, -1, axis=2) - target)
    norm = dot(N[:, 2], N[:, 2])
    if not (norm > 1e-28).all():
        raise ValueError("途中で投影対象が退化しています")
    L = transform(dot(N, N), 1, coefficients(4))
    A = transform(dot(np.cross(f, d), N), 1, coefficients(4))
    B = transform(dot(np.cross(d, e), N), 1, coefficients(4))
    if not (L - 0.5 * (abs(A) + abs(B)) > norm[:, None] * 1e-9).all():
        raise ValueError("増分内の投影の一意性が確認できません")
    tangent /= norm[:, None, None, None]
    # P は壁の座標について双一次。全時刻の全隅で同じ辺の外側と分かる組だけを除く。
    i, j = np.indices((len(side), len(skin))).reshape(2, -1)
    for edge in range(target.shape[2]):
        h = tangent[:, :, edge]
        linear = np.einsum("ntk,njk->ntj", h[j], side[i, 0])
        velocity = np.einsum("ntk,njk->ntj", h[j], side[i, 1] - side[i, 0])
        u = linear + velocity * t[None, :, None] - dot(h, target[:, :, edge])[j, :, None]
        keep = transform(u, 1, coefficients(4)).max((1, 2)) >= -1e-9
        i, j = i[keep], j[keep]
    return i, j


def fields(side, skin):
    """四隅・四辺中央・中心と時間 7 点で 2×2×6 次の係数を作る。

    腱面は o+eu+fv+duv、壁点は o+w。N=e×f、法線距離 h、D=N·d。
    Z=N·w、U=(f×d)·w、V=(d×e)·w、A=−(f×d)·N、B=−(d×e)·N。
    ZD−UV = h [D (L+Av+Bu)/√L − AB h/L]、L=N·N。
    N の大きさは時間中央の値で規格化し、長さの単位は mm にそろえる。
    """
    t = np.arange(7) / 6
    y = interpolate(skin, t)
    o, e, f, d, N = frame(y)
    scale = np.linalg.norm(N[:, 3], axis=-1)[:, None, None]
    N, fd, de = N / scale, np.cross(f, d) / scale, np.cross(d, e) / scale
    L, A, B, D = dot(N, N), -dot(fd, N), -dot(de, N), dot(N, d)
    data = transform(np.stack((L, A, B, D), axis=-1), 1, coefficients(6))
    if not (data[..., 0] > 1e-9).all():
        raise ValueError("増分内の投影の一意性が確認できません")
    x = interpolate(side, t)
    pairs = np.stack((x[:, :, 0:2], x[:, :, 3:1:-1]), axis=2)
    weights = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    points = transform(transform(pairs, 2, weights), 3, weights)
    w = points - o[:, :, None, None]
    Z, U, V = [dot(a[:, :, None, None], w) for a in (N, fd, de)]
    F = Z * D[:, :, None, None] - U * V
    edges = np.cross(N[:, :, None], np.roll(y, -1, axis=2) - y) / scale[:, :, None]
    p = np.einsum("ntjk,ntabk->ntabj", edges, w) - dot(edges, y - o[:, :, None])[:, :, None, None]
    vals = np.concatenate((p, Z[..., None], F[..., None]), axis=-1)
    for axis, degree in ((1, 6), (2, 2), (3, 2)):
        vals = transform(vals, axis, coefficients(degree))
    return data, vals


def implied(data, vals):
    """双一次面に対して、h<=0 で sign(D)(ZD−UV) / den <= h の成立域を返す。"""
    a = vals.reshape(len(vals), -1, vals.shape[-1])
    L, A, B, D = data.transpose(2, 0, 1)
    lo = L.min(1) - 1e-11
    hi = L.max(1) + 1e-11
    floor = lo - 0.5 * (abs(A).max(1) + abs(B).max(1))
    # Z と D は同じ時刻。±D/4−Z を別々に囲うことで両端での相殺を保つ。
    H = np.maximum(0, (0.25 * abs(D) - vals[..., -2].min((2, 3))).max(1) + 1e-12) / np.sqrt(lo)
    sign = np.where(D[:, 3] > 0, 1.0, -1.0)
    d = (sign[:, None] * D).min(1) - 1e-12
    u, v = A.min(1) - 1e-11, A.max(1) + 1e-11
    m, n = B.min(1) - 1e-11, B.max(1) + 1e-11
    adverse = np.maximum(0, (-sign * np.stack((u * m, u * n, v * m, v * n))).max(0))
    den = d * floor / np.sqrt(hi) - adverse * H / lo
    valid = (den > 1e-12) & (d > 0) & (floor > 1e-9)
    R = a[:, :, -1] * sign[:, None]
    return R, den, valid, H, lo


def halfspaces(z, p, best, scale, margin):
    """半平面の各制約 p ≥ 0 に対して、安全な上界を λ の候補ごとに計算する。"""
    values = np.broadcast_to(z[:, :, None], p.shape)
    # 各辺で最も小さい負側の係数と、正側の係数の交点。
    # 最適値に達しないときも得られた候補は上界としてのみ用いる。
    for _ in range(3):
        idx = np.where(p < 0.0, values, np.inf).argmin(1, keepdims=True)
        edge = np.take_along_axis(p, idx, axis=1)
        depth = np.take_along_axis(z[:, :, None], idx, axis=1)
        slopes = np.where(p >= 0.0, (z[:, :, None] - depth) / np.maximum(1.0e-18, p - edge), np.inf)
        factor = np.maximum(0.0, slopes.min(1))
        factor = np.where(np.isfinite(factor) & (edge[:, 0] < 0.0), factor, 0.0)
        cost = factor[:, None, :] * p
        values = z[:, :, None] - cost
        pad = margin + 64 * np.finfo(float).eps * np.max(abs(cost), axis=1)
        estimate = (pad - values.min(1)) / scale[:, None]
        best = np.minimum(best, np.maximum(0.0, estimate.min(1)))
    return best


def upper(data, vals):
    """可能な貫入深さの上界。符号を確定できないときは粗い幾何の上界を保つ。"""
    a = vals.reshape(len(vals), -1, vals.shape[-1])
    p = a[:, :, :-2]
    keep = (p.max(1) >= -1e-10).all(1)
    R, den, valid, H, lo = implied(data, vals)
    z = a[:, :, -2]
    improved = np.maximum(0, 1e-14 - R.min(1)) / np.maximum(den, 1e-12)
    better = valid & (improved < H)
    value = np.where(better, improved, H)
    g = np.where(better[:, None], R / np.maximum(den, 1e-12)[:, None], z / np.sqrt(lo)[:, None])
    return np.where(keep, value, 0.0), g.reshape(vals.shape[:-1])


def witness(side, skin):
    """隅の投影を復元する。上界計算に用いた多項式とは別に距離を評価する。"""
    o, inv, d, poly = static.frames(skin)
    w = (side - o[:, None]) @ inv
    e = np.roll(poly, -1, axis=1) - poly
    inner = np.stack((-e[:, :, 1], e[:, :, 0]), axis=1)
    ok = (w[:, :, :2] @ inner - np.einsum("nki,nik->nk", poly, inner)[:, None] >= -1e-12).all(2)
    i, j = np.nonzero(ok)
    if not len(i):
        return 0.0, -1, -1
    depth = -static.corner_gaps(w[i, j], d[i])
    k = depth.argmax()
    return float(max(0, depth[k])), int(i[k]), int(j[k])


def split_axis(vals, g, box):
    """離隔と、投影域をまたぐ辺について、区画内で最も変わる座標を二分する。"""
    a = np.concatenate((vals[..., :-2], g[..., None]), axis=-1)
    p = a.reshape(len(a), -1, a.shape[-1])
    width = np.ptp(p, axis=1)
    use = (p.min(1) < -1e-10) & (width > 1e-12)
    use[:, -1] = True
    rates = np.stack([np.ptp(a, axis=j).max((1, 2)) for j in (1, 2, 3)], axis=1)
    strength = np.sum(rates * np.where(use, 1 / np.maximum(width, 1e-12), 0.0)[:, None], axis=2)
    return np.argmax(strength + 1e-5 * (box[:, 1] - box[:, 0]), axis=1)


def sample(side, skin, box):
    s0, r0 = box[:, 0, 1:].T
    s1, r1 = box[:, 1, 1:].T
    r = np.stack((r0, r1, r1, r0), axis=1)
    s = np.stack((s0, s0, s1, s1), axis=1)
    weights = np.stack(((1 - r) * (1 - s), r * (1 - s), r * s, (1 - r) * s), axis=2)
    best = (0.0, -1, None, None, None)
    for t in (box.mean(1)[:, 0], box[:, 0, 0], box[:, 1, 0]):

        def at(a, t=t):
            return a[:, 0] + (a[:, 1] - a[:, 0]) * t[:, None, None]

        depth, i, j = witness(weights @ at(side), at(skin))
        if depth > best[0]:
            best = depth, i, float(t[i]), float(r[i, j]), float(s[i, j])
    return best


def bound_projection(data, vals, high, tol, *, implicit=False):
    """面の内側という条件で法線離隔の下界を絞る。

    各半平面を p>=0 とする。定数 λ>=0 を選ぶと、p>=0 の部分では
    z>=z-λp。z は法線距離の分子で、三角面なら Z、双一次面なら
    Z-|D|/4 を下から囲う。各辺で、λ に対して増える係数と減る係数が
    交わるところを試す。判定には丸めの余裕を含め全係数を評価し直す。
    """
    ids = np.flatnonzero(high > tol)
    result = high.copy()
    for start in range(0, len(ids), 256):
        use = ids[start : start + 256]
        d = data[use]
        v = vals[use]
        scale = np.sqrt(d[..., 0].min(1) - 1.0e-11)
        z = (v[..., -2] - 0.25 * np.abs(d[..., 3, None, None])).reshape(len(use), -1)
        edges = v[..., :-2].reshape(len(use), z.shape[1], -1)
        # 端で除外し過ぎないよう、候補抽出と同じだけ投影域を広げる。
        p = edges + 1.0e-10
        best = high[use]
        best = halfspaces(z, p, best, scale, 1.0e-12)
        if implicit and p.shape[-1] == 4:
            # 双一次面のみ。D の符号と分母が保証できる区画では
            # h<0 ⇒ sign(D)(ZD−UV) <= den*h。三角面用と同じ半平面を使う。
            R, den, ok, _, _ = implied(d, v)
            valid = ok & (best > tol)
            if valid.any():
                best[valid] = halfspaces(R[valid], p[valid], best[valid], den[valid], 1.0e-14)
        result[use] = best
    return result


def penetration(side, skin, *, tol=1e-6, max_depth=64, max_count=30000, projected=False, implicit=False):
    """検査域は壁の面内全体と増分全体。許容内、超過を実証、上界未確定の三通り。"""
    if (
        not np.isfinite(tol)
        or tol <= 0
        or max_depth < 0
        or max_count < 1
        or any(
            x.ndim != 4
            or x.shape[1] != 2
            or x.shape[2] not in (3, 4)
            or x.shape[3] != 3
            or not np.isfinite(x).all()
            or not len(x)
            for x in (side, skin)
        )
    ):
        raise ValueError("移動する面の座標または検査条件が不正です")
    if side.shape[2] == 3:
        side = side[:, :, (0, 1, 2, 2)]
    origin = skin[0, 0, 0].copy()
    side, skin = side - origin, skin - origin
    i, k = candidates(side, skin)
    if not len(i):
        return Sweep("within", 0.0, 0.0, 0, 0)
    data, vals = fields(side[i], skin[k])
    box = np.broadcast_to(np.array([[0.0] * 3, [1.0] * 3]), (len(i), 2, 3))
    visited, depth = len(i), 0
    accepted = 0.0
    while True:
        high, g = upper(data, vals)
        if projected or implicit:
            high = bound_projection(data, vals, high, tol, implicit=implicit)
        needs = high > tol
        accepted = max(accepted, float(high[~needs].max(initial=0)))
        if not needs.any():
            return Sweep("within", accepted, 0.0, visited, depth)
        i, k, box, vals, data, g = (a[needs] for a in (i, k, box, vals, data, g))
        lower, index, t, r, s = sample(side[i], skin[k], box)
        if lower > tol:
            return Sweep(
                "exceeded",
                max(lower, accepted, float(high.max())),
                lower,
                visited,
                depth,
                int(i[index]),
                int(k[index]),
                t,
                r,
                s,
            )
        if depth == max_depth or visited + 2 * len(i) > max_count:
            j = int(np.argmax(high[needs]))
            return Sweep("unresolved", float(high.max()), 0.0, visited, depth, int(i[j]), int(k[j]))
        split = split_axis(vals, g, box)
        # 面が途中や端で平面に近づくと D の符号や大きさが定まらない。壁を分割しても
        # この変動は減らないので、まず時刻を絞り込む。
        warp = data[..., 3]
        split[(warp.min(1) <= tol) & (warp.max(1) >= -tol) & (np.ptp(warp, axis=1) > tol * 0.5)] = 0
        data, vals, box = (np.repeat(a, 2, axis=0) for a in (data, vals, box))
        for q in range(3):
            ids = np.flatnonzero(split == q) * 2
            if not ids.size:
                continue
            mid = box[ids, :, q].mean(1)
            box[ids, 1, q] = box[ids + 1, 0, q] = mid
            for offset, h in enumerate(halves(6 if q == 0 else 2)):
                rows = ids + offset
                vals[rows] = transform(vals[rows], q + 1, h)
                if q == 0:
                    data[rows] = transform(data[rows], 1, h)
        i, k = i.repeat(2), k.repeat(2)
        depth += 1
        visited += len(i)


def inspect(left, right, grid, mount, columns, *, projected=False, implicit=False):
    wall, face = zip(*(static.faces(x, grid, mount, columns) for x in (left, right)), strict=True)
    side, skin = np.stack(wall, axis=1), np.stack(face, axis=1)
    fan = np.stack([static.triangles(a) for a in face], axis=1)
    exterior = np.stack([static.triangles(a) for a in wall], axis=1)
    return {
        "hex": penetration(side, skin, projected=projected, implicit=implicit),
        "mixed": penetration(side, fan, projected=projected),
        "display": penetration(exterior, fan, projected=projected),
    }


def jacobian_lower(reference, left, right, *, max_depth=18):
    """線形補間で det(dx/dξ) は時間三次。四つの時間係数それぞれを空間上で囲う。

    この下界は J の極小値の推定には使わない。制御値の符号を確定できなければ
    時間を二分し、最後まで正を示せなかった場合は通過側へ分類しない。
    """
    x = np.asarray(reference, dtype=float)
    if (
        x.shape != (len(left), 3, 3, 3)
        or left.shape != right.shape
        or left.shape[1:] != (8, 3)
        or not np.isfinite(x).all()
        or not len(x)
        or max_depth < 0
    ):
        raise ValueError("体積比の増分検査の形状が不正です")
    y = np.stack([volume.determinants(left + t * (right - left))[0] for t in (0, 1 / 3, 2 / 3, 1)], axis=1)
    controls = transform(y, 1, coefficients(3))
    lower = np.inf
    for depth in range(max_depth + 1):
        simple = (x.min((1, 2, 3)) > 0) & (controls.min((1, 2, 3, 4)) > 0)
        if simple.any():
            lower = min(lower, float((controls[simple] / x[simple, None]).min()))
        if simple.all():
            break
        x, controls = x[~simple], controls[~simple]
        # 係数の符号だけでは確定できない場合、まず空間側を細かくする。
        # 時間の端点に違反があれば他の場所に拘わらず棄却できる。
        bounds = [volume.bound(x, controls[:, j]) for j in range(4)]
        if min(b.lower for b in bounds) > 0 or min(bounds[0].upper, bounds[3].upper) <= 0:
            lower = min(lower, *(b.lower for b in bounds))
            break
        if depth == max_depth or len(x) > 8192:
            raise RuntimeError("増分途中の体積比が正と確認できません")
        x = np.concatenate((x, x))
        controls = np.concatenate([transform(controls, 1, h) for h in halves(3)])
    return lower
