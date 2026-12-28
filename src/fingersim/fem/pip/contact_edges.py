"""変形後の双一次面・三角面で、荷重を伝えた場所から要素の辺までの距離を測る。"""

from __future__ import annotations

import numpy as np

from .edge_contact import dot, norm


def unit(vec):
    size = norm(vec)
    if not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("面または辺の向きが定まりません")
    return vec / size[..., None]


class Surface:
    """向きのそろった面の各辺に対面を登録する。自由縁には対面も角度もない。"""

    def __init__(self, xyz, faces):
        x = np.asarray(xyz, dtype=float)
        f = np.asarray(faces)
        if (
            x.ndim != 2
            or x.shape[1:] != (3,)
            or not np.isfinite(x).all()
            or f.ndim != 2
            or f.shape[1] not in (3, 4)
            or f.dtype.kind not in "iu"
            or not len(f)
            or f.min() < 0
            or f.max() >= len(x)
        ):
            raise ValueError("三角形または四角形の面と節点が必要です")
        pairs = np.stack((f, np.roll(f, -1, axis=1)), axis=-1).reshape(-1, 2)
        _, ids, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True, return_counts=True)
        if counts.max() > 2 or np.any(pairs[:, 0] == pairs[:, 1]):
            raise ValueError("不正な面の継ぎ目があります")
        pair = np.argsort(ids.ravel())
        a, b = pair[np.cumsum(counts)[counts == 2, None] - [2, 1]].T
        if not np.array_equal(pairs[a], pairs[b, ::-1]) or np.any(a // f.shape[1] == b // f.shape[1]):
            raise ValueError("隣り合う辺の向きが合いません")
        other = np.full(len(pairs), -1, dtype=int)
        other[a] = b
        other[b] = a
        self.other = other.reshape(f.shape)
        self.faces = f
        self.x = x

    def normal(self, face, edge, fraction):
        # 辺を先頭に巡回置換する。四角形は辺に沿って横断方向の接線が変わる。
        r = self.faces.shape[1]
        p = self.x[self.faces[face[:, None], (edge[:, None] + np.arange(r)) % r]]
        u = p[:, 1] - p[:, 0]
        v = p[:, -1] - p[:, 0]
        if r == 4:
            v = v + fraction[:, None] * (p[:, 2] - p[:, 1] - v)
        return unit(np.cross(u, v))

    def near(self, face, points):
        if (
            face.ndim != 1
            or points.shape != (len(face), 3)
            or not len(face)
            or face.dtype.kind not in "iu"
            or face.min() < 0
            or face.max() >= len(self.faces)
            or not np.isfinite(points).all()
        ):
            raise ValueError("面番号・測定位置を確認してください")
        p = self.x[self.faces[face]]
        u = np.roll(p, -1, axis=1) - p
        r = points[:, None, :] - p
        if np.any(dot(u, u) <= 0):
            raise ValueError("辺の長さがゼロです")
        t = np.clip(dot(r, u) / dot(u, u), 0, 1)
        dist = norm(r - t[..., None] * u)
        i = dist.argmin(axis=1)
        j = np.arange(len(i))
        q = self.other[face, i]
        inside = q >= 0
        angle = np.full(len(i), np.nan)
        if inside.any():
            y = unit(u[j, i][inside])
            a = self.normal(face[inside], i[inside], t[j, i][inside])
            b = self.normal(*np.divmod(q[inside], self.faces.shape[1]), 1 - t[j, i][inside])
            angle[inside] = np.rad2deg(np.arctan2(dot(np.cross(a, b), y), dot(a, b)))
        return dist[j, i], norm(r).min(axis=1), angle


def statistics(w, edge, vertex, angle):
    """最も近い辺までの距離。角度はその投影点での符号付き二面角。"""
    if (
        any(q.shape != w.shape for q in (edge, vertex, angle))
        or w.ndim != 1
        or not len(w)
        or np.any(w <= 0)
        or not all(np.isfinite(q).all() for q in (w, edge, vertex))
        or np.isinf(angle).any()
        or np.any((edge < 0) | (vertex + 1e-10 < edge))
    ):
        raise ValueError("荷重、距離または二面角の範囲が不正です")
    fraction = w / w.sum()
    sort = np.argsort(edge)
    near = edge[sort[np.searchsorted(np.cumsum(fraction[sort]), [0.1, 0.5, 0.9])]]
    closed = ~np.isnan(angle)
    a = angle[closed]
    load = fraction[closed].sum()
    return dict(
        mean_edge_mm=fraction @ edge,
        mean_vertex_mm=fraction @ vertex,
        edge_q10_mm=near[0],
        edge_q50_mm=near[1],
        edge_q90_mm=near[2],
        boundary_share=fraction[~closed].sum(),
        signed_mean_deg=(fraction[closed] @ a) / load if load else None,
        unsigned_mean_deg=(fraction[closed] @ abs(a)) / load if load else None,
        convex_share=fraction[angle > 0].sum(),
        concave_share=fraction[angle < 0].sum(),
        flat_share=fraction[angle == 0].sum(),
        **{f"within_{k}_um": fraction[edge <= k / 1000].sum() for k in (10, 25, 50, 100)},
    )
