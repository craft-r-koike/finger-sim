"""付着縁から出る壁と腱下面の間。分割点以外も含めた、固定方向の離隔の上下界。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Bound:
    lower_mm: float
    upper_mm: float
    status: str
    visited: int
    depth: int
    side: int
    face: int
    r: float | None = None
    s: float | None = None


def faces(x, grid, mount, columns):
    """近位壁の全層と、向かい合う腱下面の自由側。面の向きは近位壁側を正にする。"""
    origin = grid.shape[2] - mount.shape[2]
    if not 1 <= columns <= origin or not np.array_equal(grid[0, :, origin:], mount[-1]):
        raise ValueError("中央索の下面と支持層の格子が一致しません")
    q = x[grid[0, :, origin - columns : origin + 1]][:, ::-1]
    v = x[mount[::-1, :, 0]]
    tendon = np.stack((q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]), axis=-2)
    side = np.stack((v[:-1, :-1], v[1:, :-1], v[1:, 1:], v[:-1, 1:]), axis=-2)
    return side.reshape(-1, 4, 3), tendon.reshape(-1, 4, 3)


def triangles(quads):
    centers = np.broadcast_to(quads.mean(1, keepdims=True), quads.shape)
    return np.stack((quads, np.roll(quads, -1, axis=1), centers), axis=-2).reshape(-1, 3, 3)


def frames(target):
    """面中心の接線と単位法線で測る。双一次では u,v は中心から ±1/2。"""
    if target.shape[1] == 4:
        p, a, c, q = target.transpose(1, 0, 2)
        origin = target.mean(1)
        basis1 = (a + c - p - q) / 2
        basis2 = (q + c - p - a) / 2
        d = p - a + c - q
    else:
        origin, a, q = target.transpose(1, 0, 2)
        basis1, basis2 = a - origin, q - origin
        d = np.zeros_like(origin)
    n = np.cross(basis1, basis2)
    area = np.linalg.norm(n, axis=1)
    if not np.isfinite(area).all() or not (area > 1e-14).all():
        raise ValueError("検査する腱下面が退化しています")
    inverse = np.linalg.inv(np.stack((basis1, basis2, n / area[:, None]), axis=1))
    shape = np.einsum("ni,nij->nj", d, inverse)
    if not np.all(abs(shape[:, :2]).sum(1) < 2 - 1e-9):
        raise ValueError("腱下面を中央の法線方向に一意に投影できません")
    polygon = ((target - origin[:, None]) @ inverse)[:, :, :2]
    return origin, inverse, shape, polygon


def project(wall, target):
    """投影域の各辺の内向き半平面と座標は壁上で双一次。幅の隣の面も検査する。"""
    origin, inverse, shape, polygon = frames(target)
    start = np.arange(len(wall))
    pair = []
    for j in range(0, len(start), 128):
        ii = start[j : j + 128]
        xyz = (wall[ii, None] - origin[None, :, None]) @ inverse[None]
        edges = np.roll(polygon, -1, axis=1) - polygon
        inward = np.stack((-edges[:, :, 1], edges[:, :, 0]), axis=1)
        rhs = np.einsum("jki,jik->jk", polygon, inward)
        test = xyz[..., :2] @ inward[None] - rhs[None, :, None, :]
        use = (test.max(axis=2) >= -1e-12).all(axis=2)
        a, b = np.nonzero(use)
        if a.size:
            fields = np.concatenate((xyz[a, b], test[a, b]), axis=2)
            pair.append((ii[a], b, fields))
    if not pair:
        return None
    i, k, values = (np.concatenate(q) for q in zip(*pair, strict=True))
    return i, k, values, shape[k]


def corner_gaps(xyz, d):
    """解 w=uv=(x-αw)(y-βw) を小さい根の有理化で評価する。"""
    x, y, z = xyz.T
    alpha, beta, warp = d.T
    b = 1 + alpha * y + beta * x
    radicand = b * b - 4 * alpha * beta * x * y
    den = b + np.sqrt(np.maximum(0, radicand))
    if np.any(radicand <= 0) or np.any(den <= 1e-14):
        raise ValueError("投影域上で双一次座標を復元できません")
    return z - warp * (2 * x * y / den)


def lower_gap(values, d):
    """各区画における離隔の下界。正の領域は 0 まで切り下げてよい。

    h=z-δuv の符号を調べる。x=u+αuv, y=v+βuv より
    R=z(1+αy+βx)−δxy−(αβ/δ)z²=h(1+αv+βu−(αβ/δ)h)。
    壁上で R は双二次。括弧の下界が正のときだけ Bernstein 係数から
    h<0 側の下界を強める。平面や著しく小さいねじれでは幾何学的下界を保つ。
    """
    basic = values[:, :, 2].min(1) - abs(d[:, 2]) / 4
    use = np.flatnonzero((basic < 0) & (abs(d[:, 2]) > 1e-10))
    if not use.size:
        return basic
    a, b, c = d[use].T
    q = a * b / c
    den = 1 - (abs(a) + abs(b)) / 2 - np.minimum(0, q) * basic[use]
    ok = den > 1e-5
    if not ok.any():
        return basic
    use = use[ok]
    a, b, c, q = (k[ok, None] for k in (a, b, c, q))
    v = values[use, :, :3]
    pts = np.concatenate((v, (v + np.roll(v, -1, axis=1)) / 2, v.mean(1, keepdims=True)), axis=1)
    x, y, z = pts.transpose(2, 0, 1)
    f = z * (1 + a * y + b * x) - c * x * y - q * z * z
    corners = f[:, :4]
    edges = 2 * f[:, 4:8] - (corners + np.roll(corners, -1, axis=1)) / 2
    center = 4 * f[:, 8] - 0.5 * edges.sum(1) - 0.25 * corners.sum(1)
    lo = np.minimum(np.minimum(corners.min(1), edges.min(1)), center)
    # 浮動小数の強い相殺がある場合に下界を引き上げない。
    guard = 1e-13 * (1 + (abs(z) * (1 + abs(a * y) + abs(b * x)) + abs(c * x * y) + abs(q * z * z)).max(1))
    basic[use] = np.maximum(basic[use], np.minimum(0, (lo - guard) / den[ok]))
    return basic


def subdivide(cells):
    half = (cells + np.roll(cells, -1, axis=1)) / 2
    mid = np.broadcast_to(cells.mean(1, keepdims=True), cells.shape)
    return np.stack((cells, half, mid, np.roll(half, 1, axis=1)), axis=2).reshape(-1, 4, cells.shape[2])


def penetration(wall, target, *, tol=1e-6, accuracy=1e-7, max_depth=24, max_count=200000):
    """全壁面にわたる最大の負の離隔を囲う。途中打切りは通過扱いにしない。

    双一次の腱下面は各面中心の法線、三角面はその法線への投影。投影が
    対象の面内にある場合のみ。三角形の壁は最後の 2 点を重ねた双一次面。
    """
    if (
        not 0 < accuracy <= tol
        or max_depth < 0
        or max_count < 1
        or any(
            x.ndim != 3 or x.shape[1] not in (3, 4) or x.shape[2] != 3 or not np.isfinite(x).all() or not len(x)
            for x in (wall, target)
        )
    ):
        raise ValueError("面の座標または検査条件が不正です")
    if wall.shape[1] == 3:
        wall = wall[:, (0, 1, 2, 2)]
    pairs = project(wall, target)
    if pairs is None:
        return Bound(0, 0, "within", 0, 0, -1, -1)
    i, k, B, d = pairs
    depth, visited = 0, len(i)
    side = face = -1
    r = s = None
    uv = np.broadcast_to(np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]), (len(i), 4, 2))
    lower = upper = 0.0
    while len(i):
        valid = (B[:, :, 3:] >= -1e-12).all(2)
        u, v = np.nonzero(valid)
        if len(u):
            samples = -corner_gaps(B[u, v, :3], d[u])
            j = samples.argmax()
            if samples[j] > lower:
                lower = float(samples[j])
                side, face = int(i[u[j]]), int(k[u[j]])
                r, s = map(float, uv[u[j], v[j]])
        possible = (B[:, :, 3:].max(1) >= -1e-12).all(1)
        hi = np.where(possible, -lower_gap(B, d) + 1e-12, 0)
        needs = hi > (lower + accuracy if lower > tol else tol)
        upper = max(upper, float(hi[~needs].max(initial=0)))
        if not needs.any():
            break
        if depth >= max_depth or visited + 4 * needs.sum() > max_count:
            upper = max(upper, float(hi.max()))
            break
        B = subdivide(B[needs])
        uv = subdivide(uv[needs])
        i, k, d = (q[needs].repeat(4, axis=0) for q in (i, k, d))
        depth += 1
        visited += len(i)
    upper = max(lower, upper)
    status = "exceeded" if lower > tol else "within" if upper <= tol else "unresolved"
    return Bound(lower, upper, status, visited, depth, side, face, r, s)


def inspect(x, grid, mount, columns):
    """両方が双一次、解の監査と同じ混合、両方を描画用の三角形にした場合を区別する。"""
    side, skin = faces(x, grid, mount, columns)
    fan = triangles(skin)
    return {
        "hex": penetration(side, skin),
        "mixed": penetration(side, fan),
        "display": penetration(triangles(side), fan),
    }
