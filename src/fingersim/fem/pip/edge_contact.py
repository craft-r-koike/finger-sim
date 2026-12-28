"""接触荷重の分布。面圧判定とは独立に、両面の位置と法線方向の荷重を検算する。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def norm(x):
    return np.linalg.norm(x, axis=-1)


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


@dataclass(frozen=True)
class Ridges:
    """三角形の有向辺に対応する共通辺番号と二面の法線の折れ角。凸を正とする。"""

    edges: np.ndarray
    ids: np.ndarray
    angles: np.ndarray

    @classmethod
    def from_mesh(cls, x, faces):
        x = np.asarray(x, float)
        faces = np.asarray(faces)
        if (
            faces.shape[1:] != (3,)
            or not len(faces)
            or faces.min() < 0
            or faces.max() >= len(x)
            or not np.isfinite(x).all()
        ):
            raise ValueError("骨の三角形メッシュが不正です")
        directed = np.stack([faces, np.roll(faces, -1, axis=1)], axis=-1).reshape(-1, 2)
        edges, ids, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
        if np.any(counts != 2):
            raise ValueError("閉じた三角形面が必要です")
        ids = ids.ravel()
        i, j = np.argsort(ids).reshape(-1, 2).T
        if not np.array_equal(directed[i], directed[j, ::-1]):
            raise ValueError("骨の隣接三角形の向きが不一致です")
        a, b, c = x[faces].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        if np.any(norm(n) == 0):
            raise ValueError("面積ゼロの三角形です")
        n /= norm(n)[:, None]
        u, v = n[i // 3], n[j // 3]
        axis = x[directed[i, 1]] - x[directed[i, 0]]
        angles = np.rad2deg(np.arctan2(dot(np.cross(u, v), axis) / norm(axis), dot(u, v)))
        return cls(edges, ids.reshape(-1, 3), angles)


def boundary(x, points):
    """各点から同じ要素の辺までの最短距離。双一次面でも辺は直線。"""
    d = np.roll(x, -1, axis=1) - x
    r = points[:, None] - x
    q = dot(d, d)
    if np.any(q <= 0):
        raise ValueError("長さゼロの辺です")
    u = np.clip(dot(r, d) / q, 0, 1)
    dist = norm(r - u[..., None] * d)
    idx = np.argmin(dist, axis=1)
    return dist[np.arange(len(points)), idx], idx, norm(r).min(1)


def quad_weights(u, v):
    return np.column_stack(((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v))


def material_margins(grid, bottom, lengthwise, face, u, v):
    """同じ材料線上の自由縁 2 本への距離。初期面上で両点を結ぶ弦の長さ。"""
    rows, cols = np.subtract(grid.shape[:2], 1)
    if face.min() < 0 or face.max() >= rows * cols:
        raise ValueError("格子と面番号が不一致です")
    row, col = np.divmod(face, cols)
    v = (1 - v if bottom else v)[:, None]
    u = u[:, None]
    a = (1 - u) * grid[row, col] + u * grid[row, col + 1]
    b = (1 - u) * grid[row + 1, col] + u * grid[row + 1, col + 1]
    x = (1 - v) * a + v * b
    distances = []
    for end in (0, -1):
        if lengthwise:
            edge = (1 - u) * grid[end, col] + u * grid[end, col + 1]
        else:
            edge = (1 - v) * grid[row, end] + v * grid[row + 1, end]
        distances.append(norm(edge - x))
    return x, np.column_stack(distances)


@dataclass(frozen=True)
class Contact:
    primary: np.ndarray
    target: np.ndarray
    area: np.ndarray
    gap: np.ndarray
    load: np.ndarray
    position: np.ndarray
    distance: np.ndarray
    vertex: np.ndarray
    edge: np.ndarray
    tissue_distance: np.ndarray
    force: np.ndarray
    error: float

    @classmethod
    def project(cls, x, quads, targets, ridges, stiffness, pts):
        """二面の材料座標を立体の位置へ戻す。節点力には摩擦の接線成分を含めない。"""
        if pts.shape[1:] != (8,) or not np.isfinite(pts).all() or not len(pts):
            raise ValueError("接触域の求積点が必要です")
        u, v, a, gap, i, j, r, s = pts.T
        ii, jj = i.astype(int), j.astype(int)
        weights = quad_weights(u, v)
        if targets.shape[1] == 3:
            bary = np.column_stack((1 - r - s, r, s))
        elif targets.shape[1] == 4 and ridges is None:
            bary = quad_weights(r, s)
        else:
            raise ValueError("相手面の種類または辺情報が不正です")
        if (
            not np.array_equal(i, ii)
            or not np.array_equal(j, jj)
            or i.min() < 0
            or i.max() >= len(quads)
            or j.min() < 0
            or j.max() >= len(targets)
            or np.any(weights < -1e-10)
            or np.any(bary < -1e-10)
            or min(a.min(), gap.min(), stiffness.min()) <= 0
            or not np.isfinite(stiffness).all()
        ):
            raise ValueError("面番号・重み・法線貫入・剛性が不正です")
        load = a * gap * stiffness[ii]
        surfaces = x[quads[ii]]
        left = np.einsum("ij,ijk->ik", weights, surfaces)
        p, q, t, h = surfaces.transpose(1, 0, 2)
        m = p - q + t - h
        n = np.cross(q - p + v[:, None] * m, h - p + u[:, None] * m)
        if np.any(norm(n) <= 0):
            raise ValueError("主面の向きが定まりません")
        n /= norm(n)[:, None]
        facets = x[targets[jj]]
        right = np.einsum("ij,ijk->ik", bary, facets)
        error = norm(left - gap[:, None] * n - right).max()
        if not np.isfinite(error) or error > 1e-8:
            raise ValueError("二面での接触位置と法線貫入が不一致です")
        dist, ids, vertex = boundary(facets, right)
        tissue, _, _ = boundary(surfaces, left)
        force = np.zeros_like(x, dtype=float)
        for faces, shape, sign in ((quads[ii], weights, -1), (targets[jj], bary, 1)):
            for k in range(shape.shape[1]):
                np.add.at(force, faces[:, k], (sign * load * shape[:, k])[:, None] * n)
        edges = ridges.ids[jj, ids] if ridges is not None else ids
        return cls(ii, jj, a, gap, load, right, dist, vertex, edges, tissue, force, float(error))

    def summary(self, ridges):
        total = self.load.sum()
        fraction = self.load / total
        center = fraction @ self.position
        return dict(
            load_N=total,
            area_mm2=self.area.sum(),
            effective_area_mm2=total**2 / (self.load @ (self.load / self.area)),
            center_x_mm=center[0],
            center_y_mm=center[1],
            center_z_mm=center[2],
            bone_edge_mm=fraction @ self.distance,
            bone_vertex_mm=fraction @ self.vertex,
            tissue_edge_mm=fraction @ self.tissue_distance,
            turn_deg=fraction @ ridges.angles[self.edge],
            convex_share=fraction @ (ridges.angles[self.edge] > 1e-8),
            max_position_error_mm=self.error,
        )

    def edges(self, ridges):
        """同じ骨の辺を追う。寄った距離と荷重の内訳が総和に戻るように保存。"""
        idx, ids = np.unique(self.edge, return_inverse=True)
        f = np.bincount(ids, self.load)
        a = np.bincount(ids, self.area)
        d = np.bincount(ids, self.load * self.distance) / f
        for k, edge in enumerate(idx):
            yield dict(edge=edge + 1, turn_deg=ridges.angles[edge], load_N=f[k], area_mm2=a[k], bone_edge_mm=d[k])
