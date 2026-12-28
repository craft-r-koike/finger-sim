"""中央索と支持層の材料の切替を、基質と引張線維に分けて調べる局所対照。"""

from __future__ import annotations

import numpy as np

from .constitutive import response

# 支持層の厚さに対する、腱側からの遷移域の割合。0 は成分を移行させない。
DEPTHS = (0.0, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)


class Transition:
    """同じ F に対し二つのひずみエネルギーを足す。位置の重みは変形に依存しない。"""

    def __init__(self, g, profile, fibers, matrix_depth, fiber_depth):
        if g.origin or g.transition is not None:
            raise ValueError("遷移を設定できるのは未設定の支持層だけです")
        if any(type(x) not in (float, int) or x not in DEPTHS for x in (matrix_depth, fiber_depth)):
            raise ValueError("遷移域の深さが不正です")
        depth = matrix_depth or fiber_depth
        if not depth or (matrix_depth and fiber_depth and matrix_depth != fiber_depth):
            raise ValueError("基質と線維を両方とも移行する場合は同じ範囲を指定してください")
        knots = g.depth_position(np.arange(g.shape[0] + 1))
        layer = np.flatnonzero(knots == 1 - depth)
        if len(layer) != 1:
            raise ValueError("遷移域の開始を層境界に合わせてください")
        if fibers.shape != (np.prod(g.shape[1:]), 3) or not np.allclose(
            np.linalg.norm(fibers, axis=1), 1.0, rtol=0, atol=1e-12
        ):
            raise ValueError("共有面での中央索の材料軸を指定してください")
        self.matrix_depth = float(matrix_depth)
        self.fiber_depth = float(fiber_depth)
        self.depth = depth
        self.first = int(layer[0] * len(fibers))
        self.axis = np.ascontiguousarray(np.tile(fibers, (g.shape[0], 1)), dtype=float)
        self.profile = profile
        self.fraction = self.at(g.depth)
        # 混合後にも微小ひずみの基質弾性率の体積平均を 6 MPa に保つ。
        # 線維は引張で初めて働き、基準配置での二次変分はゼロ。
        self.normalization = 1.0
        if self.matrix_depth:
            v = (1.0 - self.fraction) * g.volume
            self.normalization = v.sum() / (v * g.profile(profile)).sum()
        self.matrix_modulus = 6.0 if self.matrix_depth else 0.0
        self.ksi = 144.0 if self.fiber_depth else 0.0

    def at(self, z):
        """基準の材料座標 z は骨 0、中央索 1。両端の一階微分が 0。"""
        if not np.all((z >= 0) & (z <= 1)):
            raise ValueError("遷移域を評価する厚さ座標が不正です")
        u = np.clip((z - (1 - self.depth)) / self.depth, 0, 1)
        return u**2 * (3 - 2 * u)

    def scale(self, base, z):
        if not self.matrix_depth:
            return base
        t = self.at(z)
        return (1 - t) * self.normalization * base + t

    def support_scale(self, factor, fraction):
        return factor - fraction if self.matrix_depth else factor

    def evaluate(self, F, g, factor, index, fraction):
        """任意の材料点で Cauchy 応力と基準体積あたりのエネルギーを計算。"""
        if F.shape[:-2] != factor.shape or factor.shape != fraction.shape:
            raise ValueError("材料座標と混合係数の対応が不正です")
        scale = self.support_scale(factor, fraction)
        if not (scale >= 0).all():
            raise ValueError("基質の混合係数が負です")
        stress, W = response(F, g.axis[index], 6.0, 0.30, 0.0, g.compression, g.distortion)
        stress *= scale[..., None, None]
        W *= scale
        # 分率がゼロの領域で引張線維を評価しない。大変形でも 0×∞ を作らない。
        i, j = np.nonzero(fraction)
        if i.size:
            s, w = response(F[i, j, None], self.axis[index][i], self.matrix_modulus, 0.30, self.ksi)
            stress[i, j] += s[:, 0] * fraction[i, j, None, None]
            W[i, j] += w[:, 0] * fraction[i, j]
        return stress, W
