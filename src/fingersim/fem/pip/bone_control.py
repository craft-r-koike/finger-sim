"""P1 三角形の折れと分割を分ける対照。元の CT 頂点と骨の運動を固定する。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from .edge_contact import Ridges, dot, norm
from .geometry import Bone, bones


@dataclass(frozen=True)
class Control:
    bone: Bone
    owner: np.ndarray
    displacement: np.ndarray

    @property
    def bound(self):
        # 同じ細分の平面三角形との位置差は節点の位置差の凸結合。
        return float(norm(self.displacement).max())


def normals(vertices, faces):
    """面積でなく内角で重み付けする。平らな三角形を分割しても元の頂点の寄与を保つ。"""
    x = vertices[faces]
    a, b, c = x.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    area = norm(normal)
    if np.any(area <= 0):
        raise ValueError("骨に面積ゼロの三角形があります")
    normal /= area[:, None]
    t = np.zeros_like(vertices, dtype=float)
    for i in range(3):
        v = x[:, (i + 1) % 3] - x[:, i]
        w = x[:, (i + 2) % 3] - x[:, i]
        angle = np.arctan2(area, dot(v, w))
        np.add.at(t, faces[:, i], angle[:, None] * normal)
    if np.any(norm(t) <= 0):
        raise ValueError("骨の頂点法線を定められません")
    return t / norm(t)[:, None]


def pn_offset(x, normal, bary):
    """Vlachos et al., Curved PN Triangles (2001), §3 の三次位置補間から平面の位置を引く。

    頂点 i から j への接線係数の変化は -dot(n_i, x_j-x_i) n_i / 3。
    内点の係数の変化は、6 個の接線係数の変化の平均の 1.5 倍。
    """
    chord = x[:, None, :, :] - x[:, :, None, :]
    w = dot(chord, normal[:, :, None, :])
    tangent = -w[..., None] * normal[:, :, None, :]
    edges = np.einsum("ni,nj,nijk->nk", bary**2, bary, tangent)
    center = 0.5 * np.prod(bary, axis=1)[:, None] * tangent.sum((1, 2))
    return edges + center


@cache
def subdivision(parts):
    """関節背側の各辺を等分。移行部で 1 辺だけ分割される場合も共有節点を使う。"""
    if parts not in (2, 4, 8):
        raise ValueError("原三角形の辺を 2, 4, 8 等分します")
    bone = bones()[0]
    v, f = bone.vertices, bone.faces
    marked = (v[:, 0] >= -6) & (v[:, 2] >= -1) & (abs(v[:, 1]) <= 4)
    nodes, elements, owners, indices, coords = {}, [], [], [], []
    for row, tri in enumerate(f):
        selected = marked[tri]
        count = selected.sum()
        start = len(elements)
        if count < 2:
            elements.append(tuple(tri))
        else:
            if count == 2:
                tri = np.roll(tri, 2 - np.argmin(selected))
            grid = {}
            for r in range(parts + 1 if count == 3 else 1):
                for s in range(parts - r + 1):
                    weights = (parts - s - r, s, r)
                    key = tuple(sorted((i, w) for i, w in zip(tri, weights, strict=True) if w))
                    if len(key) == 1:
                        node = key[0][0]
                    else:
                        if key not in nodes:
                            nodes[key] = len(v) + len(nodes)
                            indices.append(tri)
                            coords.append(weights)
                        node = nodes[key]
                    grid[s, r] = node
            for r in range(parts if count == 3 else 1):
                for s in range(parts - r):
                    c = tri[2] if count == 2 else grid[s, r + 1]
                    elements.append((grid[s, r], grid[s + 1, r], c))
                    if count == 3 and s + r + 1 < parts:
                        elements.append((grid[s + 1, r], grid[s + 1, r + 1], c))
        owners.extend([row] * (len(elements) - start))
    tris = np.array(indices)
    w = np.asarray(coords, float) / parts
    flat = np.vstack([v, np.einsum("nj,njk->nk", w, v[tris])])
    change = np.vstack([np.zeros_like(v), pn_offset(v[tris], normals(v, f)[tris], w)])
    mesh, ids = np.array(elements, dtype=np.int32), np.array(owners)
    for a in (flat, mesh, ids, change):
        a.flags.writeable = False
    return flat, mesh, ids, change


@cache
def control(parts, amount):
    """仮説を調べるときだけ使用。補間した面を CT 実測値に読み替えない。"""
    if amount not in (0.0, 0.5, 1.0):
        raise ValueError("未知の曲面補間の倍率です")
    flat, mesh, ids, change = subdivision(parts)
    delta = amount * change
    v = flat + delta
    a, b, c = flat[mesh].transpose(1, 0, 2)
    u, w, z = v[mesh].transpose(1, 0, 2)
    if np.any(dot(np.cross(b - a, c - a), np.cross(w - u, z - u)) <= 0):
        raise ValueError("骨の三角形が反転します")
    Ridges.from_mesh(v, mesh)
    v.flags.writeable = delta.flags.writeable = False
    return Control(Bone("p1", v, mesh), ids, delta)


def check_intersections(bone):
    """共通節点のない三角形どうしの交差を調べる。"""
    import igl

    tri = bone.vertices[bone.faces]
    lo, hi = tri.min(1), tri.max(1)
    order = np.argsort(lo[:, 0])
    stop = np.searchsorted(lo[order, 0], hi[:, 0], side="right")
    tested = 0
    for row, i in enumerate(order):
        candidates = order[row + 1 : stop[i]]
        nonempty = ((lo[candidates] <= hi[i]) & (hi[candidates] >= lo[i])).all(1)
        candidates = candidates[nonempty]
        neighbors = (bone.faces[candidates, :, None] == bone.faces[i]).any((1, 2))
        for j in candidates[~neighbors]:
            tested += 1
            # 近い平行面の辺を延長すると交差する場合も、有限の三角形間の距離で判定。
            sq, u, v = igl.simplex_simplex_squared_distance(tri[i], tri[j])
            if not np.isfinite(sq) or sq <= 1e-18:
                raise ValueError(f"骨面の自己交差 {i + 1} と {j + 1}")
            if abs(norm(u @ tri[i] - v @ tri[j]) - np.sqrt(sq)) > 1e-8:
                raise ValueError("骨面間の最短距離と最近点の不一致")
    return tested


def original_edges(surface, target, r, s):
    """子三角形上の点を同じ重心座標で平面細分に戻し、元の CT の辺までの距離を測る。"""
    from .edge_contact import boundary

    original = bones()[0]
    flat = surface.bone.vertices - surface.displacement
    sub = flat[surface.bone.faces[target]]
    xyz = np.einsum("ni,nij->nj", np.column_stack((1 - r - s, r, s)), sub)
    owners = original.vertices[original.faces[surface.owner[target]]]
    distances, _, _ = boundary(owners, xyz)
    return distances
