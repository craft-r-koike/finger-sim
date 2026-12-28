"""縫合された横支靱帯と側索の接触。外表面を構成し、立体に仮想仕事を戻す。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .surfaces import boundary


def exterior(grids, n):
    """共有する内面のみ逆向きの二重面を除去する。頂点の近さで縫合しない。"""
    panels = []
    for ids in grids:
        if ids.ndim != 3 or min(ids.shape) < 2 or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= n:
            raise ValueError("厚さ、幅、長さ順の立体格子を指定してください")
        used, q, *_ = boundary(ids.shape)
        panels.append(ids.ravel()[used[q]])
    if not panels:
        raise ValueError("外表面が空です")
    faces = np.vstack(panels)
    key = np.sort(faces, axis=1)
    if np.any(np.diff(key, axis=1) == 0):
        raise ValueError("面上で節点が重複しています")
    _, first, ix, count = np.unique(key, axis=0, return_index=True, return_inverse=True, return_counts=True)
    if count.max() > 2:
        raise ValueError("共有面が三重以上になっています")
    ix = ix.ravel()
    doubles = faces[count[ix] == 2]
    if len(doubles):
        a = doubles[np.arange(len(doubles))[:, None], (np.argmin(doubles, axis=1)[:, None] + np.arange(4)) % 4]
        a = a[np.argsort(ix[count[ix] == 2], kind="stable")]
        if not np.array_equal(a[::2], a[1::2][:, [0, 3, 2, 1]]):
            raise ValueError("縫合面の表裏が一致しません")
    faces = faces[first[count == 1]]
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2)
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if not len(counts) or not np.all(counts == 2) or len(np.unique(edges, axis=0)) != 2 * len(counts):
        raise ValueError("外向きに閉じた表面が必要です")
    return faces


def surface_map(panels, n):
    """四辺形中心の座標は四隅の平均。力・接線は同じ写像の転置で戻す。"""
    from scipy.sparse import csr_matrix

    vertices, local = np.unique(panels, return_inverse=True)
    local = local.reshape(-1, 4)
    i = np.arange(len(vertices))
    mid = len(vertices) + np.arange(len(local))
    cols = np.r_[vertices, panels.ravel()]
    rows = np.r_[i, mid.repeat(4)]
    values = np.r_[np.ones(len(i)), np.full(panels.size, 0.25)]
    P = csr_matrix((values, (rows, cols)), shape=(len(vertices) + len(mid), n))
    triangles = np.vstack([np.c_[local[:, j], local[:, (j + 1) % 4], mid] for j in range(4)]).astype(np.int32)
    edge = np.stack((triangles, np.roll(triangles, -1, axis=1)), 2).reshape(-1, 2)
    edges = np.unique(np.sort(edge, axis=1), axis=0)
    return P, edges, triangles


@dataclass
class BarrierState:
    energy: float
    force: np.ndarray
    tangent: object
    count: int
    separation: float | None


class Barrier:
    """IPC Toolkit の面積重み付き反発。骨接触、縫合部、立体のひずみエネルギーは含まない。"""

    def __init__(self, X, grids, distance, stiffness, *, threads=1, obstacle=None, improved=False):
        import ipctk
        from scipy.sparse import csr_matrix, eye, kron, vstack

        if ipctk.__version__ != "1.6.2":
            raise ValueError("接触計算には ipctk==1.6.2 が必要です")
        if (
            X.ndim != 2
            or X.shape[1] != 3
            or not np.isfinite(X).all()
            or not (0 < distance < np.inf and 0 < stiffness < np.inf)
        ):
            raise ValueError("初期位置、接触距離または剛性が不正です")
        self.ip = ipctk
        self.distance = distance
        self.stiffness = stiffness
        self.faces = exterior(grids, len(X))
        ipctk.set_num_threads(threads)
        self.P, e, f = surface_map(self.faces, len(X))
        # 剛体接触を使うときは別の集合を作り、二重に組織間を数えない。
        self.improved = improved
        size = self.P.shape[0]
        if obstacle is not None:
            if (
                obstacle.ndim != 2
                or obstacle.shape[1] != 3
                or obstacle.dtype.kind not in "iu"
                or not len(obstacle)
                or obstacle.min() < 0
                or obstacle.max() >= len(X)
                or (np.diff(np.sort(obstacle, axis=1), axis=1) == 0).any()
                or np.intersect1d(obstacle, self.faces).size
            ):
                raise ValueError("剛体の独立な三角形が必要です")
            ids, index = np.unique(obstacle, return_inverse=True)
            pin = csr_matrix((np.ones(len(ids)), (np.arange(len(ids)), ids)), shape=(len(ids), len(X)))
            self.P = vstack((self.P, pin), format="csr")
            extra = (index.reshape(-1, 3) + size).astype(np.int32)
            f = np.vstack((f, extra))
            ed = np.stack((extra, np.roll(extra, -1, axis=1)), axis=2).reshape(-1, 2)
            e = np.vstack((e, np.unique(np.sort(ed, axis=1), axis=0)))
        self.Q = kron(self.P, eye(3), format="csr")
        v = self.vertices(X)
        self.mesh = ipctk.CollisionMesh(v, e, f)
        if obstacle is not None:
            self.mesh.can_collide = ipctk.make_vertex_patches_filter((np.arange(len(v)) >= size).astype(np.int32))
        self.mesh.init_adjacencies()
        self.potential = ipctk.BarrierPotential(distance, stiffness, True)
        if ipctk.has_intersections(self.mesh, v):
            raise ValueError("初期配置で外表面の交差を検出しました")

    def vertices(self, x):
        if x.shape != (self.P.shape[1], 3) or not np.isfinite(x).all():
            raise ValueError("有限な節点座標が必要です")
        return np.asfortranarray(self.P @ x, dtype=float)

    def intersects(self, x):
        return self.ip.has_intersections(self.mesh, self.vertices(x))

    def max_step(self, initial, target):
        value = self.ip.compute_collision_free_stepsize(self.mesh, self.vertices(initial), self.vertices(target))
        if not 0 <= value <= 1:
            raise FloatingPointError("連続衝突検出の刻みが不正です")
        return value

    def evaluate(self, x, *, tangent=True, project=False):
        v = self.vertices(x)
        c = self.ip.NormalCollisions()
        c.use_area_weighting = True
        if self.improved:
            c.collision_set_type = c.IMPROVED_MAX_APPROX
        c.build(self.mesh, v, self.distance)
        if not len(c):
            return BarrierState(0.0, np.zeros_like(x), None, 0, None)
        # 1.6.2 の最小距離 API は二乗距離を返す。
        separation = np.sqrt(c.compute_minimum_distance(self.mesh, v))
        b = self.potential
        W = b(c, self.mesh, v)
        force = self.P.T @ b.gradient(c, self.mesh, v).reshape(-1, 3)
        if not (0 < separation <= self.distance and 0 <= W < np.inf and np.isfinite(force).all()):
            raise FloatingPointError("非貫入条件の適用範囲外です")
        H = None
        if tangent:
            mode = self.ip.PSDProjectionMethod
            H = self.Q.T @ b.hessian(c, self.mesh, v, mode.CLAMP if project else mode.NONE) @ self.Q
            if not np.isfinite(H.data).all():
                raise FloatingPointError("接触接線に非有限値があります")
        return BarrierState(W, force, H, len(c), separation)
