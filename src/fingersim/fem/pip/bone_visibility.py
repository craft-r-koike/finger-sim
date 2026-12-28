"""シェルの接触点と骨の位置関係を、法線投影に依存せずに調べる。"""

from __future__ import annotations

import numpy as np

from .surfaces import ray_membership


def closed_mesh(triangles):
    """隣接面での辺の向き、符号付き体積、退化を検査して頂点を共有する。"""
    triangles = np.asarray(triangles, dtype=float)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or len(triangles) < 4 or not np.isfinite(triangles).all():
        raise ValueError("有限な骨の三角形面が必要です")
    vertices, inv = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inv.reshape(-1, 3)
    n = len(vertices)
    edges = faces.ravel() * n + np.roll(faces, -1, axis=1).ravel()
    if len(np.unique(edges)) != len(edges) or not np.array_equal(np.sort(edges), np.sort((edges % n) * n + edges // n)):
        raise ValueError("一つの有向辺に逆向きの辺が一つ必要です")
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    if np.any(np.linalg.norm(normal, axis=1) == 0) or not np.sum((a - a[0]) * normal) > 0:
        raise ValueError("骨は外向きで退化していない閉曲面にしてください")
    return vertices, faces


def membership(x, vertices, faces):
    """退化する方向を避けた三本の半直線の偶奇と立体角を照合する。"""
    import igl

    p = np.asarray(x, float)
    inside, counts = ray_membership(p, vertices, faces)
    turn = float(igl.winding_number(vertices, faces, p[None, :])[0])
    if not np.isclose(turn, float(inside), rtol=0, atol=1e-7):
        raise ValueError("巻き数と半直線の交差数が不一致です")
    return inside, counts


def quarter(q):
    """双一次写像をローカルな u, v の中点で 4 分割する。"""
    middle = (q + np.roll(q, -1, axis=1)) / 2
    center = np.broadcast_to(q.mean(1, keepdims=True), q.shape)
    return np.stack([q, middle, center, np.roll(middle, 1, axis=1)], axis=2).reshape(-1, 4, 3)


def clearance(q, vertices, faces, *, depth=14, cap=250000, accuracy=None):
    """連続した四角形パッチ全体が閉曲面の外にある場合だけ正の距離下限を返す。

    距離は 1-Lipschitz。双一次片上の点は 4 隅の凸結合なので中心からの
    半径の最大値は隅で得られる。骨との交差を排除できた連結な面に限り
    1 点の内外を面全体に延長する。XPLT に記録された座標についての数値検査。
    """
    import igl

    q = np.asarray(q, dtype=float)
    if (
        q.ndim != 4
        or q.shape[2:] != (4, 3)
        or not q.size
        or not np.isfinite(q).all()
        or not 0 <= depth <= 24
        or cap <= 0
        or (accuracy is not None and not 0 < accuracy < np.inf)
    ):
        raise ValueError("行・列を持つ連続な四角形パッチが必要です")
    # 一方の辺の両端を反対側の節点と比較。始点・表裏には依存しない。
    for axis in (0, 1):
        a, b = np.moveaxis(q, axis, 0)[:-1], np.moveaxis(q, axis, 0)[1:]
        common = (a[..., :, None, :] == b[..., None, :, :]).all(-1).any(-1)
        if np.any(common.sum(-1) < 2):
            raise ValueError("切り出し面が連結ではありません")
    cells = q.reshape(-1, 4, 3)
    lower = upper = np.inf
    processed = 0
    scale = max(1.0, abs(q).max(), abs(vertices).max())
    guard = 256 * np.finfo(float).eps * scale
    for level in range(depth + 1):
        processed += len(cells)
        centers = cells.mean(1)
        dist = np.sqrt(igl.point_mesh_squared_distance(centers, vertices, faces)[0])
        if not np.isfinite(dist).all():
            raise ValueError("骨面距離が非有限です")
        i = dist.argmin()
        if dist[i] < upper:
            upper = float(dist[i])
            witness = centers[i]
        bound = dist - np.linalg.norm(cells - centers[:, None, :], axis=2).max(1) - guard
        # 正の距離を証明できれば止めるか、さらに最短距離を挟み込む。
        keep = bound <= (max(0.0, upper + guard - accuracy) if accuracy else 0.0)
        lower = min(lower, float(bound[~keep].min(initial=np.inf)))
        last = level == depth or processed + 4 * keep.sum() > cap
        if not keep.any() or (last and bound.min() > 0):
            lower = min(lower, float(bound.min()))
            inside, _ = membership(witness, vertices, faces)
            return dict(
                location="inside" if inside else "outside",
                clearance_lower_mm=0.0 if inside else lower,
                distance_upper_mm=upper + guard,
                subdivision_depth=level,
                visited_cells=processed,
            )
        if last:
            break
        cells = quarter(cells[keep])
    return dict(
        location="unresolved",
        clearance_lower_mm=0.0,
        distance_upper_mm=upper + guard,
        subdivision_depth=level,
        visited_cells=processed,
    )
