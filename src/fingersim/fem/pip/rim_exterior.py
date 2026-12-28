"""探索に入れない中央索下面と支持層の壁が離れていることの検査。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import fold_bounds

# 4頂点の凸包には、反った面の対角線も辺として含まれる。
_PAIRS = np.triu_indices(4, 1)
_AXES = np.triu_indices(12, 1)


@dataclass(frozen=True)
class Separation:
    pairs: int
    visited: int
    depth: int
    lower_mm: float | None
    side: int
    face: int
    separated: bool


def outside(x, grid, mount, free, bonded):
    """調べる壁は全層。近位側の free 列と接着側の bonded 列だけを除く。"""
    rim = grid.shape[2] - mount.shape[2]
    if any(type(n) is not int for n in (free, bonded)) or not 1 <= free <= rim or not 0 <= bonded < mount.shape[2]:
        raise ValueError("中央索の探索列数を確認してください")
    wall, _ = fold_bounds.faces(x, grid, mount, free)
    q = x[grid[0]]
    quads = np.stack((q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]), axis=-2)
    keep = np.ones(quads.shape[1], dtype=bool)
    keep[rim - free : rim + bonded] = False
    return wall, quads[:, keep].reshape(-1, 4, 3)


def _cartesian(a, b):
    # 時刻ごとに同じ向きに沿う点対の差を評価する。一方の始点と他方の終点は比べない。
    la, ha = a.min(2), a.max(2)
    lb, hb = b.min(2), b.max(2)
    return np.maximum((la[:, None] - hb[None]).min(2), (lb[None] - ha[:, None]).min(2)).max(-1)


def _oblique(a, b):
    """中間姿勢の凸包の面法線と辺の外積を候補軸に使い、両端の全頂点で検算。"""
    # 軸選択の精度には依存しない。長さがほぼ0なら方向を縮め、距離を過大評価しない。
    i, j = _PAIRS
    edges = np.concatenate([p[:, i] - p[:, j] for p in (a.mean(1), b.mean(1))], axis=1)
    u, v = _AXES
    n = np.cross(edges[:, u], edges[:, v])
    n /= np.maximum(1.0e-24, np.linalg.norm(n, axis=-1, keepdims=True))
    axes = n[:, None].swapaxes(-1, -2)
    x, y = a @ axes, b @ axes
    return np.maximum((x.min(2) - y.max(2)).min(1), (y.min(2) - x.max(2)).min(1)).max(1)


def separation(a, b, *, max_depth=8):
    """2組の四角面の全組合せで分離距離の下限を求める。

    形状は (面, 姿勢, 頂点, 座標)。姿勢が2個なら節点間を線形に補間。
    同じ固定方向への射影差が全頂点の組で両端とも正なら、その区間のどの
    時刻でも正。双一次補間と中心からの四分割はいずれも頂点の凸結合。
    証明できない区間は二分し、上限までに分離が示せなければ棄却する。
    """
    if (
        a.ndim != 4
        or b.ndim != 4
        or a.shape[1:] != b.shape[1:]
        or a.shape[1] not in (1, 2)
        or a.shape[2:] != (4, 3)
        or not 0 <= max_depth <= 16
        or not len(a)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("姿勢または壁と面の頂点が不正です")
    if not len(b):
        return Separation(0, 0, 0, None, -1, -1, True)
    a, b = a.astype(float), b.astype(float)
    margin = 256 * np.finfo(float).eps * max(1.0, np.abs(a).max(), np.abs(b).max())
    count = len(a) * len(b)
    gap = _cartesian(a, b) - margin
    i, j = np.nonzero(gap <= 0)
    gap[i, j] = np.inf
    visited = count
    depth = 0
    # メモリは元の全組数とは独立。保存区間を分けるときも、同じ面番号を保持する。
    pending = [(i[h : h + 128], j[h : h + 128], 0.0, 1.0, 0) for h in range(0, len(i), 128)]
    while pending:
        i, j, t0, t1, d = pending.pop()
        depth = max(depth, d)
        visited += len(i)
        left, right = a[i], b[j]
        if d:
            t = np.array([t0, t1])[None, :, None, None]
            left, right = [(1.0 - t) * v[:, :1] + t * v[:, 1:] for v in (left, right)]
        dist = _oblique(left, right) - margin
        fail = dist <= 0
        if not np.isfinite(dist).all():
            raise ValueError("面の分離距離を評価できません")
        if a.shape[1] == 2 and d < max_depth and fail.any():
            middle = (t0 + t1) / 2
            pending.extend((i[fail], j[fail], u, v, d + 1) for u, v in ((t0, middle), (middle, t1)))
            dist[fail] = np.inf
        gap[i, j] = np.minimum(gap[i, j], dist)
        if (dist <= 0).any():
            k = int(np.argmin(dist))
            return Separation(count, visited, depth, 0.0, int(i[k]), int(j[k]), False)
    i, j = np.unravel_index(gap.argmin(), gap.shape)
    if not np.isfinite(gap[i, j]):
        raise ValueError("未検査の面があります")
    return Separation(count, visited, depth, float(gap[i, j]), int(i), int(j), True)


def inspect(x, grid, mount, free, bonded, *, previous=None):
    frames = [x] if previous is None else [previous, x]
    sides, others = zip(*(outside(y, grid, mount, free, bonded) for y in frames), strict=True)
    return separation(np.stack(sides, axis=1), np.stack(others, axis=1))
