"""F09 の三つのシェルと同じ初期表裏面を持つ HEX8 検算用メッシュ。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def extrude(top, thickness, layers):
    """FEBio 4.13 FEModel::InitShells と同じ順序で隣接要素の隅の法線を平均する。

    曲面の裏側を単純な z 平行移動で作ると、接触する前の隙間が異なってしまう。
    平均後は長さを正規化しない。第 0 層が下面、最終層が入力した上面。
    """
    rows, cols = top.shape[:2]
    ids = np.arange(rows * cols).reshape(rows, cols)
    quads = np.stack([ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]], axis=-1)
    flat = top.reshape(-1, 3)
    corners = flat[quads]
    normal = np.cross(np.roll(corners, -1, axis=2) - corners, np.roll(corners, 1, axis=2) - corners)
    lengths = np.linalg.norm(normal, axis=-1, keepdims=True)
    if np.any(lengths <= 0) or not np.isfinite(lengths).all():
        raise ValueError("曲面の退化した要素からは立体を生成できません")
    director = np.zeros_like(flat, dtype=float)
    np.add.at(director, quads, (normal / lengths) * thickness)
    director /= np.bincount(quads.ravel())[:, None]
    return top[None] - np.linspace(1.0, 0.0, layers + 1)[:, None, None, None] * director.reshape(top.shape)


def end_weights(layers, width):
    """幅・厚さの両方向を台形則で積分する等価節点荷重の重み。"""
    w = np.ones((layers + 1, width + 1)) / (layers * width)
    w[[0, -1], :] *= 0.5
    w[:, [0, -1]] *= 0.5
    return w


@dataclass
class Layer:
    top: np.ndarray
    back: np.ndarray

    @property
    def mid(self):
        return 0.5 * (self.top + self.back)


@dataclass
class Solid:
    positions: np.ndarray
    reactions: np.ndarray

    @property
    def top(self):
        return self.positions[:, -1]

    @property
    def back(self):
        return self.positions[:, 0]

    @property
    def mid(self):
        # 内部節点の実変位を使う。
        return self.positions[:, self.positions.shape[1] // 2]

    @property
    def layers(self):
        return [Layer(self.positions[:, j + 1], self.positions[:, j]) for j in range(self.positions.shape[1] - 1)]


def solid_history(d, arrays):
    bodies = {}
    for name, (xyz, ids, _) in d.pieces.items():
        expected = d.case.solid_layers or (d.case.sheath_layers if name == "sheath" else 0)
        if ids.shape[0] != expected + 1:
            raise ValueError("ソリッドの層数が一致しません")
        if expected == 0:
            continue
        x = xyz[ids - ids.min()] + arrays["displacement", 0][:, ids - 1]
        reactions = arrays["reaction forces", 0][:, ids - 1].astype(float).sum(axis=1)
        bodies[name] = Solid(x, reactions)
    return bodies
