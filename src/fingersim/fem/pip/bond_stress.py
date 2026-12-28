"""接着面に接する両側の HEX8 の片側応力。中央索の外向き法線で同じ向きに射影する。"""

from __future__ import annotations

import numpy as np

from .constitutive import CORNERS, response
from .junction import Geometry
from .traction import square_rule


def elements(grid):
    if grid.ndim != 3 or min(grid.shape) < 2 or np.unique(grid).size != grid.size:
        raise ValueError("付着層の格子が不正です")
    face = np.stack((grid[:, :-1, :-1], grid[:, :-1, 1:], grid[:, 1:, 1:], grid[:, 1:, :-1]), axis=-1)
    return np.concatenate((face[:-1], face[1:]), axis=-1)


class Trace:
    """体積積分点を外挿せず、表面の同じ (u,v) で F と σ を求める。"""

    def __init__(self, X, cells, top, u, v, E, ksi, scale, *, compression=0.0, distortion=0.0):
        self.cells = cells
        self.X = X[cells]
        r = np.column_stack((u, v, np.full_like(u, int(top))))
        a = 1 + (2 * r[:, None, :] - 1) * CORNERS
        self.derivative = CORNERS * a[:, :, [1, 2, 0]] * a[:, :, [2, 0, 1]] / 4
        A = self.mapping(self.X)
        if (np.linalg.det(A) <= 0).any():
            raise ValueError("参照の付着面が反転しています")
        self.grad = self.derivative @ np.linalg.inv(A)
        axis = self.X[:, 1] - self.X[:, 0]
        self.axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
        self.law = E, 0.30, ksi
        self.scale = scale
        self.transition_support = None
        self.distortion = distortion
        self.compression = compression

    def mapping(self, cells):
        return (cells - cells[:, :1]).transpose(0, 2, 1)[:, None] @ self.derivative

    def stress(self, x):
        u = x[self.cells] - self.X
        F = np.eye(3) + (u - u[:, :1]).transpose(0, 2, 1)[:, None] @ self.grad
        if self.transition_support is not None:
            g = self.transition_support
            return g.transition.evaluate(F, g, self.scale, slice(-len(self.cells), None), np.ones_like(self.scale))[0]
        sigma, _ = response(F, self.axis, *self.law, compression=self.compression, distortion=self.distortion)
        return sigma * self.scale[..., None, None]


class Interface:
    """両側で共有する面上の面力ベクトル。面積は現在配置、材料と端面は局所試験の登録値。"""

    def __init__(self, X, grid, mount, profile, modulus, order, *, fiber=None, support=None):
        if (
            not np.array_equal(mount[-1], grid[0, :, -mount.shape[2] :])
            or X.ndim != 2
            or X.shape[1] != 3
            or not np.isfinite(X).all()
            or not np.isfinite(modulus)
            or modulus <= 0
            or min(mount.min(), grid.min()) < 0
            or max(mount.max(), grid.max()) >= len(X)
            or np.intersect1d(grid, mount[:-1]).size
        ):
            raise ValueError("接着面の節点・材料が不正です")
        bone = elements(mount)
        tissue = elements(grid)
        if support is None:
            support = Geometry(X, bone.reshape(-1, 8), mount)
        elif not np.array_equal(support.cells, bone.reshape(-1, 8)) or not np.array_equal(
            support.reference, X[support.cells]
        ):
            raise ValueError("支持層の基準配置が面力評価と異なります")
        count = mount.shape[2] - 1
        bottom = tissue[0, :, -count:].reshape(-1, 8)
        top = bone[-1].reshape(-1, 8)
        if not np.array_equal(bottom[:, :4], top[:, 4:]):
            raise ValueError("共有面の節点順序が異なります")
        self.shape = bone.shape[1:3]
        u, v, self.weights, shape = square_rule(order)
        self.columns = np.arange(len(top)) % count
        s = support.position(self.columns[:, None] + u)
        h = (X[top[:, 4:], 2] - X[bone[0].reshape(-1, 8)[:, :4], 2]) @ shape.T
        if not np.allclose(X[mount[0], :2], X[mount[-1], :2], rtol=0, atol=1e-10):
            raise ValueError("支持層の基準座標にずれがあります")
        scale = support.profile_at(profile, s, h, depth=np.ones_like(s))
        self.tendon = Trace(X, bottom, False, u, v, 6.0, 144.0, np.ones_like(scale))
        self.support = Trace(
            X, top, True, u, v, modulus, 0.0, scale, compression=support.compression, distortion=support.distortion
        )
        if fiber is not None:
            if fiber.shape != self.tendon.axis.shape or not np.allclose(
                np.linalg.norm(fiber, axis=1), 1, atol=1e-11, rtol=0
            ):
                raise ValueError("細分前の線維軸が不正です")
            self.tendon.axis = fiber
        if support.transition is not None:
            if modulus != 6 or not np.array_equal(support.transition.axis[-len(top) :], self.tendon.axis):
                raise ValueError("遷移域の線維方向か基質弾性率が中央索と異なります")
            self.support.transition_support = support

    def vectors(self, x):
        A = self.tendon.mapping(x[self.tendon.cells])
        B = self.support.mapping(x[self.support.cells])
        if not np.allclose(A[..., :2], B[..., :2], atol=1e-12, rtol=1e-11):
            raise ValueError("接着面の接ベクトルが不一致です")
        # 長手×幅は骨→中央索。両側とも中央索の外向き（中央索→支持層）でそろえる。
        k = -np.cross(A[..., 0], A[..., 1])
        area = np.linalg.norm(k, axis=-1)
        if area.min() <= 0:
            raise ValueError("接着面に面積がありません")
        n = k / area[..., None]
        a = (self.tendon.stress(x) @ n[..., None])[..., 0]
        b = (self.support.stress(x) @ n[..., None])[..., 0]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("接着面の材料応力が不正です")
        return area * self.weights, n, a, b


def compare(da, n, a, b, force):
    """力の積分差と局所の面力の二乗差を別に返す。弱形式で求めた節点力は置き換えない。"""
    if a.shape != n.shape or b.shape != n.shape or da.shape != n.shape[:-1] or n.shape[-1] != 3 or force.shape != (3,):
        raise ValueError("接着面の積分点と面力が不整合です")
    if (
        not np.isfinite(force).all()
        or da.min() <= 0
        or not np.allclose(np.sum(n * n, axis=-1), 1, atol=1e-10, rtol=1e-10)
    ):
        raise ValueError("法線、重みまたは節点力が不正です")
    diff = a - b
    area = da.sum()

    def square(q):
        return np.einsum("ij,ijk,ijk->", da, q, q)

    def resultant(q):
        return np.einsum("ij,ijk->k", da, q)

    u, v = resultant(a), resultant(b)
    normal = np.sum(diff * n, axis=-1, keepdims=True) * n
    jump, perp, shear = map(square, (diff, normal, diff - normal))
    norms = (square(a) + square(b)) / 2
    if not np.isclose(jump, perp + shear, rtol=1e-10, atol=1e-13):
        raise ValueError("せん断成分と法線成分が不整合です")
    return dict(
        area_mm2=area,
        force_N=np.linalg.norm(force),
        tendon_N=np.linalg.norm(u),
        support_N=np.linalg.norm(v),
        resultant_jump_N=np.linalg.norm(u - v),
        tendon_error_N=np.linalg.norm(u - force),
        support_error_N=np.linalg.norm(v - force),
        tendon_sq=square(a),
        support_sq=square(b),
        jump_sq=jump,
        normal_sq=perp,
        shear_sq=shear,
        rms_MPa=np.sqrt(jump / area),
        normal_MPa=np.sqrt(perp / area),
        shear_MPa=np.sqrt(shear / area),
        relative=np.sqrt(jump / norms) if norms > 1e-18 else None,
        **{
            name + "_" + k + "_N": q[i]
            for name, q in (("force", force), ("tendon", u), ("support", v))
            for i, k in enumerate("xyz")
        },
    )


def deformation_components(reference, current, location):
    """同じ材料点の J を面積比、基準法線の像の長さ、変形後法線への方向余弦に分ける。

    基準の厚さ辺は一般に斜め。F の第 3 列やその辺そのものを面法線の像に使わない。
    J が正でない配置も診断のため符号を保つ。
    """
    X, x = np.asarray(reference, float), np.asarray(current, float)
    r = np.asarray(location, float)
    if (
        X.shape != x.shape
        or X.ndim < 2
        or X.shape[-2:] != (8, 3)
        or r.shape[-1:] != (3,)
        or not np.isfinite(r).all()
        or np.any((r < 0) | (r > 1))
        or not np.isfinite(X).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("HEX8 の座標と材料点を確認してください")
    a = 1 + (2 * r[..., None, :] - 1) * CORNERS
    basis = CORNERS * a[..., [1, 2, 0]] * a[..., [2, 0, 1]] / 4

    def vectors(points):
        mapping = np.swapaxes(points - points[..., :1, :], -2, -1) @ basis

        def unit(z):
            length = np.linalg.norm(z, axis=-1)
            if np.any(length <= 0):
                raise ValueError("長手または面の法線が定まりません")
            return z / length[..., None]

        tangent = unit(mapping[..., 0])
        n = unit(np.cross(mapping[..., 0], mapping[..., 1]))
        frame = np.stack((tangent, np.cross(n, tangent), n), -1)
        return mapping, frame

    A, R = vectors(X)
    B, S = vectors(x)
    if np.any(np.linalg.det(A) <= 0):
        raise ValueError("基準座標のヤコビアンが正ではありません")
    F = B @ np.linalg.inv(A)
    # 基準の接ベクトル二本を変形後の接平面に写すため、局所基底での F は上三角。
    local = np.swapaxes(S, -2, -1) @ F @ R
    if np.max(abs(np.tril(local, -1))) > 1e-8:
        raise ValueError("接平面が一致しません")
    area = local[..., 0, 0] * local[..., 1, 1]
    image = local[..., 2]
    height = local[..., 2, 2]
    stretch = np.linalg.norm(image, axis=-1)
    if np.any(stretch == 0):
        raise ValueError("基準法線の像が消失しています")
    alignment = height / stretch
    ratio = np.linalg.det(F)
    if not np.allclose(area * stretch * alignment, ratio, rtol=1e-10, atol=1e-11):
        raise ValueError("面積と法線の分解から体積比を再現できません")
    return dict(
        J=ratio,
        area=area,
        axial=local[..., 0, 0],
        transverse=local[..., 1, 1],
        thickness=height,
        normal_stretch=stretch,
        alignment=alignment,
        tilt_deg=np.degrees(np.arctan2(np.linalg.norm(image[..., :2], axis=-1), height)),
        axial_shear=image[..., 0],
        transverse_shear=image[..., 1],
        planar_shear=local[..., 0, 1],
        edge_stretch=np.linalg.norm(B[..., 2], axis=-1) / np.linalg.norm(A[..., 2], axis=-1),
    )
