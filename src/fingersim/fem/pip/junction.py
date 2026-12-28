"""中央索の付着面と支持層。基準の材料座標で位置、厚さと仕事の集中を区別する。"""

from __future__ import annotations

import numpy as np

from .constitutive import CORNERS, gauss_components, gradients, response
from .model import COMPRESSION as COMPRESSION
from .model import DISTORTION as DISTORTION
from .model import SUPPORT_GRADES as GRADES
from .model import SUPPORT_PROFILES as PROFILES

# 支持層の各積分点に対応する材料座標。x は近位→遠位、z は骨→腱。
XI = CORNERS / np.sqrt(3)
N = np.prod(1 + XI[:, None] * CORNERS, axis=-1) / 8
RULES = tuple(f"{name}{n}" for name, start in (("gauss", 2), ("lobatto", 3)) for n in range(start, 9))


def solid_rule(name):
    """隅を含む直積 Gauss–Lobatto と標準の Gauss。既存の 8 点は FEBio の順序を保つ。"""
    if name not in RULES:
        raise ValueError("未知の体積積分則です")
    if name == "gauss2":
        return XI.copy(), np.ones(8)
    n = int(name[-1])
    if name.startswith("gauss"):
        u, w = np.polynomial.legendre.leggauss(n)
    else:
        p = np.polynomial.legendre.Legendre.basis(n - 1)
        u = np.real_if_close(np.r_[-1.0, p.deriv().roots(), 1.0])
        if np.iscomplexobj(u) or not np.all(np.diff(u) > 0):
            raise ValueError("Lobatto 則の節点が不正です")
        w = 2 / (n * (n - 1) * p(u) ** 2)
    order = np.indices((n, n, n)).reshape(3, -1).T
    return u[order], w[order].prod(axis=1)


def integration(reference, rule):
    xi, weights = solid_rule(rule)
    if rule == "gauss2":
        return *gradients(reference), xi, N
    factors = 1 + xi[:, None] * CORNERS
    derivative = CORNERS * factors[:, :, [1, 2, 0]] * factors[:, :, [2, 0, 1]] / 8
    J = (reference - reference[:, :1]).transpose(0, 2, 1)[:, None] @ derivative
    dv = np.linalg.det(J) * weights
    if not np.isfinite(dv).all() or dv.min() <= 0:
        raise ValueError("体積積分点で基準のヤコビアンが正ではありません")
    return derivative @ np.linalg.inv(J), dv, xi, factors.prod(axis=-1) / 8


class Geometry:
    """基準配置における HEX8、変形後に追跡する材料位置と体積。"""

    def __init__(self, X, cells, grid, *, origin=0, rule="gauss2", grade="constant", compression=0.0, distortion=0.0):
        if grade not in GRADES or (origin and grade != "constant"):
            raise ValueError("支持層の厚さ方向の剛性勾配が不正です")
        if compression not in COMPRESSION or (origin and compression):
            raise ValueError("圧縮則の感度試験は支持層だけを対象にします")
        if distortion not in DISTORTION or (origin and distortion):
            raise ValueError("等容変形への追加抵抗の値と対象を確認してください")
        self.distortion = distortion
        self.compression = compression
        self.grade = grade
        self.transition = None
        self.cells = np.ascontiguousarray(cells, dtype=np.int32)
        self.shape = tuple(np.subtract(grid.shape, 1))
        a = np.stack((grid[:, :-1, :-1], grid[:, :-1, 1:], grid[:, 1:, 1:], grid[:, 1:, :-1]), axis=-1)
        if not np.array_equal(np.concatenate([a[:-1], a[1:]], axis=-1).reshape(-1, 8), self.cells):
            raise ValueError("格子と HEX8 要素の順序が一致しません")
        self.reference = X[self.cells]
        grad, weight, xi, basis = integration(self.reference, rule)
        self.grad, self.volume = map(np.ascontiguousarray, (grad, weight))
        self.rule = rule
        self.origin = origin
        axis = self.reference[:, 1] - self.reference[:, 0]
        self.axis = np.ascontiguousarray(axis / np.linalg.norm(axis, axis=-1, keepdims=True))
        self.indices = np.stack(np.unravel_index(np.arange(len(self.cells)), self.shape), axis=1)
        t = (1 + xi) / 2
        self.s = (self.indices[:, 2, None] + t[:, 0] - origin) / (self.shape[2] - origin)
        self.depth = (self.indices[:, 0, None] + t[:, 2]) / self.shape[0]
        # 支持層の上下の対応点は同じ x,y に置いてある。h は鉛直方向の初期厚さ。
        ij = self.indices[:, 1] * self.shape[2] + self.indices[:, 2]
        ids = a[[0, -1]].reshape(2, -1, 4)
        self.h = (X[ids[1], 2] - X[ids[0], 2])[ij] @ (basis[:, :4] + basis[:, 4:]).T

    def grade_depth(self, coordinates):
        """積分点と要素内の最小体積比の深さを、各材料側の親の厚さで規格化する。"""
        q = np.asarray(coordinates, float)
        if (
            q.shape != (self.shape[0] + 1,)
            or not np.isfinite(q).all()
            or not (np.diff(q) > 0).all()
            or q[0] != 0
            or q[-1] != 1
            or hasattr(self, "ordinates")
        ):
            raise ValueError("材料厚さ方向の座標が不正または重複しています")
        self.ordinates = q.copy()
        self.depth = self.depth_position(self.depth * self.shape[0])

    def depth_position(self, row):
        if not hasattr(self, "ordinates"):
            return row / self.shape[0]
        return np.interp(row, np.arange(self.shape[0] + 1), self.ordinates)

    def grade_length(self, coordinates):
        """接着縁近傍の分割を増やしても、材料座標に対する弾性率の分布を保持する。"""
        q = np.asarray(coordinates, float)
        if (
            q.shape != (self.shape[2] + 1,)
            or not np.isfinite(q).all()
            or not (np.diff(q) > 0).all()
            or q[self.origin] != 0
            or q[-1] != 1
            or hasattr(self, "abscissa")
        ):
            raise ValueError("材料長手方向の座標が不正または重複しています")
        self.abscissa = q.copy()
        self.s = self.position(self.s * (self.shape[2] - self.origin) + self.origin)

    def position(self, column):
        """連続な列番号を接着範囲の長さで規格化した材料座標に戻す。"""
        if not hasattr(self, "abscissa"):
            return (column - self.origin) / (self.shape[2] - self.origin)
        return np.interp(column, np.arange(self.shape[2] + 1), self.abscissa)

    def profile_at(self, name, s, h, *, depth=None, unblended=False):
        """支持層の体積積分時の規格化で、指定した材料座標での弾性率倍率を返す。"""
        if (
            name not in PROFILES
            or self.origin != 0
            or self.s.min() < 0
            or self.h.min() <= 0
            or s.shape != h.shape
            or not np.isfinite(s).all()
            or not np.isfinite(h).all()
            or h.min() <= 0
            or s.min() < 0
            or s.max() > 1
        ):
            raise ValueError("分布・厚み・付着範囲を確認してください")

        def mean(x):
            return (self.volume * x).sum() / self.volume.sum()

        center = mean(self.s)

        def longitudinal(x, height):
            if name == "uniform":
                return np.ones_like(x, dtype=float)
            if name == "proportional":
                return height / mean(self.h)
            if name in ("proximal", "distal"):

                def ramp(u):
                    r = np.clip((u if name == "proximal" else 1 - u) * 4, 0, 1)
                    return 0.2 + 0.8 * r**2 * (3 - 2 * r)

                return ramp(x) / mean(ramp(self.s))
            sign = 1 if name == "soft_rim" else -1
            return 1 + 0.5 * sign * (x - center) / max(center, 1 - center)

        relative = longitudinal(s, h)
        if self.grade != "constant":
            if depth is None or depth.shape != s.shape or not np.all((depth >= 0) & (depth <= 1)):
                raise ValueError("厚さの材料座標が不正です")

            # 骨→腱の 1.5→0.5 と鏡像。入出力の小数丸めによる層厚の差まで含め、
            # 積分点と境界で同じ全体積の規格化係数を使う。
            def change(z):
                return 1.5 - z if self.grade == "bone" else 0.5 + z

            relative *= change(depth) / mean(longitudinal(self.s, self.h) * change(self.depth))
        if self.transition is not None and not unblended:
            if self.transition.profile != name or depth is None or depth.shape != s.shape:
                raise ValueError("遷移域の設定、材料座標または弾性率分布が異なります")
            relative = self.transition.scale(relative, depth)
        return relative

    def profile(self, name):
        """平均弾性率を変えずに、支持の分布だけを反転。倍率は微小ひずみ・有限変形で共通。"""
        relative = self.profile_at(name, self.s, self.h, depth=self.depth)
        if relative.min() <= 0 or abs((self.volume * relative).sum() / self.volume.sum() - 1) > 1e-12:
            raise ValueError("支持層の弾性率の体積平均が異なります")
        return relative

    def field(self, x, E, ksi, factor):
        """C++ の内力に使う体積と弾性率を分離して Cauchy 応力と蓄積エネルギーを再計算。"""
        u = x[self.cells] - self.reference
        F = np.eye(3) + u.transpose(0, 2, 1)[:, None] @ self.grad
        if self.transition is None:
            stress, W = response(F, self.axis, E, 0.30, ksi, compression=self.compression, distortion=self.distortion)
            stress *= factor[..., None, None]
            W *= factor
        else:
            if (E, ksi) != (6.0, 0.0):
                raise ValueError("遷移域を設ける前の支持層の物性が不正です")
            stress, W = self.transition.evaluate(F, self, factor, slice(None), self.transition.fraction)
        J, length, axial, shear = gauss_components(F, self.axis, stress)
        return J, axial, shear, W, length

    def extreme(self, values, mask=None, *, lower=False):
        """外表面や骨側を含む全積分点から極値を取る。座標は分割数によらず 0～1。"""
        src = values if mask is None else np.where(mask[:, None], values, np.inf if lower else -np.inf)
        i, j = np.unravel_index(src.argmin() if lower else src.argmax(), src.shape)
        k, r, c = self.indices[i]
        return dict(
            value=values[i, j],
            layer=int(k),
            row=int(r),
            col=int(c),
            gp=int(j),
            s=self.s[i, j],
            depth=self.depth[i, j],
            h_mm=self.h[i, j],
        )

    def profile_rows(self, x, E, ksi, factor, mask):
        """遷移域の有無にかかわらず、診断用の面の法線には元の長手方向の材料軸を使う。"""
        J, axial, shear, W, length = self.field(x, E, ksi, factor)
        weight = self.volume[mask]
        vr = weight.sum()
        region = dict(
            volume_mm3=vr,
            mean_J=(J[mask] * weight).sum() / vr,
            mean_axial_MPa=(axial[mask] * weight).sum() / vr,
            mean_shear_MPa=(shear[mask] * weight).sum() / vr,
            energy_N_mm=(W[mask] * weight).sum(),
            mean_stretch=(length[mask] * weight).sum() / vr,
        )
        for key, v, low in [
            ("min_J", J, True),
            ("max_J", J, False),
            ("max_shear_MPa", shear, False),
            ("max_axial_MPa", axial, False),
            ("max_W_MPa", W, False),
        ]:
            detail = self.extreme(v, mask, lower=low)
            region[key] = detail.pop("value")
            if key in ("min_J", "max_W_MPa", "max_shear_MPa"):
                region.update({key + "_" + k: y for k, y in detail.items()})
        return region, (J, axial, shear, W)
