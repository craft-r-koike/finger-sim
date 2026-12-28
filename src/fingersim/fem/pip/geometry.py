"""OpenHands の骨表面と、PIP の局所座標上の付着位置。単位は mm。"""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np


def rotate(points, degrees):
    """遠位 +x、橈側 +y、背側 +z。屈曲正で y 軸回りの回転。"""
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = np.moveaxis(np.asarray(points), -1, 0)
    return np.stack(np.broadcast_arrays(c * x + s * z, y, -s * x + c * z), -1)


@dataclass(frozen=True)
class Bone:
    name: str
    vertices: np.ndarray
    faces: np.ndarray

    def surface(self, x, y, *, dorsal: bool, allow_missing=False):
        """最背側・最掌側の z。骨の外まで表示する輪郭線のみ、欠けた範囲を NaN にできる。"""
        a, b, c = self.vertices[self.faces].transpose(1, 0, 2)
        u, v = b - a, c - a
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        det = np.where(abs(det) > 1e-12, det, np.nan)
        dx, dy = np.asarray(x)[..., None] - a[:, 0], np.asarray(y)[..., None] - a[:, 1]
        r = (dx * v[:, 1] - dy * v[:, 0]) / det
        t = (dy * u[:, 0] - dx * u[:, 1]) / det
        inside = (r >= -1e-10) & (t >= -1e-10) & (r + t <= 1 + 1e-10)
        mask = inside.any(axis=-1)
        if not allow_missing and not mask.all():
            raise ValueError(f"{self.name} の投影が骨の外にあります")
        z = a[:, 2] + r * u[:, 2] + t * v[:, 2]
        level = (np.max if dorsal else np.min)(z, axis=-1, where=inside, initial=-np.inf if dorsal else np.inf)
        return level if mask.all() else np.where(mask, level, np.nan)


@cache
def bones(*, distal=False):
    with np.load(Path(__file__).with_name("data") / "index.npz") as data:
        result = []
        for name in (("p1", "p2", "p3") if distal else ("p1", "p2")):
            v, f = data[name], data[name + "_tri"]
            v.flags.writeable = f.flags.writeable = False
            result.append(Bone(name, v, f))
        return tuple(result)


@cache
def dip_origin():
    """中節骨頭の両顆の矢状面投影に円を当て、PIP 座標での DIP 軸位置を推定する。"""
    v = bones()[1].vertices
    side = abs(v[:, 1])
    points = v[(side > 1.25) & (side < 3.2) & (v[:, 0] > 24.5)][:, [0, 2]]
    design = np.column_stack((2 * points, np.ones(len(points))))
    x, z, _ = np.linalg.lstsq(design, (points**2).sum(axis=1), rcond=None)[0]
    center = np.round([x, 0, z], 2)
    center.flags.writeable = False
    return center


@dataclass(frozen=True)
class Footprint:
    """停止部の長手・幅の範囲。x は近位縁、y は中心。"""

    x: float
    y: float
    length: float
    width: float
    dorsal: bool

    def grid(self):
        m = bones()[1]
        x, y = np.meshgrid(
            np.linspace(self.x, self.x + self.length, 17), self.y + self.width * np.linspace(-0.5, 0.5, 7)
        )
        return np.stack((x, y, m.surface(x, y, dorsal=self.dorsal)), axis=-1)


def footprints(shift=0.0):
    """示指の FDS は解剖研究の表 2・3 の左右別平均。骨への登録法は推定。

    https://pmc.ncbi.nlm.nih.gov/articles/PMC6535955/
    中節骨の掌側寄り (z=-2.6) を近位へ投影し、関節面からの計測距離を +x へ加える。
    中央索は背側骨底を仮定。既定では付着面の近位縁を支持する。
    """
    m = bones()[1]
    articular = Bone(m.name, m.vertices[:, [1, 2, 0]], m.faces)
    result = {"central": Footprint(4.65 + shift, 0.0, 1.5, 3.3, True)}
    for side, y, offset, length, width in (("radial", 2.15, 5.92, 5.49, 1.96), ("ulnar", -2.15, 5.97, 5.52, 2.02)):
        x = float(articular.surface(y, -2.6, dorsal=False))
        result["fds_" + side] = Footprint(x + offset + shift, y, length, width, False)
    return result


def central_seat(site, y, profile):
    """中節骨の横断形状に沿う中央索内面の設計高さ。骨の接触三角形は変更しない。"""
    m = bones()[1]
    if profile == "surface":
        return m.surface(site.x, y, dorsal=True) + 0.1
    # 厚みを変えても同じ断面を使う。固定した 193 点で CT 面に二次式を当て、
    # 骨表面の三角形の稜線をそのまま厚い腱の外面へ複製することを避ける。
    t = np.linspace(-site.width / 2, site.width / 2, 193) + site.y
    z = m.surface(site.x, t, dorsal=True)
    return np.polyval(np.polyfit(t, z, 2), y) + 0.12


def central_footprint(site, x, y, thickness):
    """中央索の停止縁で高さと長手勾配を連続にし、遠位の曲率を P2 の面に合わせる。

    形状のフィットに使う標本は要素分割に依存させない。骨の三角形や接触法線は変えない。
    """

    def tangent(dx, width):
        z = central_seat(site, width, "surface")
        return z + dx * (z - (6.12 - 0.055 * width**2)) / (21 + site.x)

    u = np.linspace(0, site.length, 41)
    v = np.linspace(-site.width / 2, site.width / 2, 41)[:, None]
    target = bones()[1].surface(site.x + u, v, dorsal=True) + 0.1
    # 法線方向の厚みを骨面の z 方向に換算する。勾配は骨の標本で評価する。
    gy, gx = np.gradient(target, v.ravel(), u)
    target += thickness * (np.sqrt(1 + gx**2 + gy**2) - 1)
    design = np.stack([u**i * v**j for i in (2, 3) for j in range(3)], axis=-1)
    coef, *_ = np.linalg.lstsq(design.reshape(-1, 6), (target - tangent(u, v)).ravel(), rcond=None)
    t = x - site.x
    return tangent(t, y) + t**2 * np.polynomial.polynomial.polyval2d(t, y, coef.reshape(2, 3))


@cache
def contact_bone(name, level):
    """PIP 付近の三角形を形状を保って細分。隣接面も共通の辺中点で分割する。"""
    b = next(x for x in bones() if x.name == name)
    v, f = b.vertices, b.faces
    for _ in range(level):
        # 辺の両端が関節近傍にある場合に二等分。関節面の形を滑らかに変更しない。
        edges = np.stack([f, np.roll(f, -1, axis=1)], axis=-1)
        unique, idx = np.unique(np.sort(edges.reshape(-1, 2), axis=1), axis=0, return_inverse=True)
        x = v[unique, 0]
        selected = ((x >= -6) & (x <= 10)).all(axis=1)
        ids = np.full(len(unique), -1, dtype=int)
        ids[selected] = np.arange(selected.sum()) + len(v)
        v = np.vstack([v, v[unique[selected]].mean(1)])
        faces = []
        for tri, mid in zip(f, ids[idx.reshape(-1, 3)], strict=True):
            cut = mid >= 0
            n = cut.sum()
            if n == 0:
                faces.append(tri)
                continue
            if n == 3:
                a, b, c = tri
                ab, bc, ca = mid
                faces.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
                continue
            offset = int(np.argmax(cut)) if n == 1 else (int(np.argmin(cut)) + 1) % 3
            a, b, c = np.roll(tri, -offset)
            ab, bc, _ = np.roll(mid, -offset)
            faces.extend(((a, ab, c), (ab, b, c)) if n == 1 else ((a, ab, c), (ab, b, bc), (c, ab, bc)))
        f = np.array(faces, dtype=np.int32)
    v.flags.writeable = f.flags.writeable = False
    return Bone(name, v, f)
