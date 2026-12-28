"""接触面の片側極限で HEX8 の変形から法線応力を照合する。判定用 P95 とは独立。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .edge_contact import dot, norm, quad_weights


def basis(cells, u, v):
    """[0,1]³ 上で、接触面が w=1 となるよう並べた HEX8 の三つの偏微分。"""
    a, b, c, d = cells[:, 4:].transpose(1, 0, 2)
    twist = a - b + c - d
    du = b - a + v[:, None] * twist
    dv = d - a + u[:, None] * twist
    dw = np.einsum("qi,qij->qj", quad_weights(u, v), cells[:, 4:] - cells[:, :4])
    return du, dv, dw


@dataclass(frozen=True)
class Skin:
    """外向き上面の隣接要素。下面なら厚みと v を同時に反転。線維軸は入力どおり。"""

    X: np.ndarray
    x: np.ndarray
    fibers: np.ndarray
    constants: np.ndarray

    def compressive(self, index, u, v):
        """法線圧縮応力と面積ヤコビアン。引張の点も符号付きで残す。"""
        U, V, W = basis(self.X[index], u, v)
        a, b, c = basis(self.x[index], u, v)
        h, k = np.cross(U, V), np.cross(a, b)
        det0, det = dot(h, W), dot(k, c)
        if not (np.all(det0 > 0) and np.all(det > 0)):
            raise ValueError("接触面で三重線形写像の向きが不正です")
        J = det / det0
        area = norm(k)
        # F = [a b c] [U V W]^-1。Fᵀ n は U,V に垂直、W との内積は n·c。
        ft_n = h * (J / area)[:, None]
        axis = self.fibers[index]
        vector = (
            a * dot(np.cross(V, W), axis)[:, None] + b * dot(np.cross(W, U), axis)[:, None] + c * dot(h, axis)[:, None]
        ) / det0[:, None]
        E, nu, ksi = self.constants[index].T
        mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        q = np.maximum(dot(vector, vector) - 1, 0)
        fiber = 2 * ksi * q**2 * np.exp(q**3) * dot(ft_n, axis) ** 2
        compression = -(mu * (dot(ft_n, ft_n) - 1) + lam * np.log(J) + fiber) / J
        if not np.isfinite(compression).all():
            raise ValueError("面の応力が非有限値です")
        return compression, area


@lru_cache(maxsize=4)
def square_rule(order):
    if order not in (2, 4, 8, 16):
        raise ValueError("面全体の積分次数が不正です")
    t, w = np.polynomial.legendre.leggauss(order)
    z = (t + 1) / 2
    u, v = np.tile(z, order), np.repeat(z, order)
    return u, v, np.outer(w, w).ravel() / 4, quad_weights(u, v)


def accumulate(skin, indices, u, v, area, pressure, order=8):
    """接触している各主面に対する積分。離隔部の接触圧は 0 として全域で比較する。"""
    n = len(skin.X)
    if (
        not n
        or len(indices) == 0
        or indices.min() < 0
        or indices.max() >= n
        or not all(np.isfinite(q).all() and q.shape == indices.shape for q in (u, v, area, pressure))
        or (area <= 0).any()
        or (pressure <= 0).any()
        or min(u.min(), v.min()) < 0
        or max(u.max(), v.max()) > 1
    ):
        raise ValueError("接触圧または面上の求積点が不正です")
    # 面ごとの質量行列。離隔部も含めた同じ現在面積で全ての項を計算する。
    a, b, w, shape = square_rule(order)
    s, jac = skin.compressive(np.repeat(np.arange(n), len(a)), np.tile(a, n), np.tile(b, n))
    s = s.reshape(n, -1)
    da = jac.reshape(n, -1) * w
    M = shape.T @ (da[:, :, None] * shape)
    current = da.sum(axis=1)
    norm_s2 = np.sum(da * s**2, axis=1)
    s_active = np.empty(len(indices))
    for start in range(0, len(indices), 32768):
        q = slice(start, start + 32768)
        s_active[q], _ = skin.compressive(indices[q], u[q], v[q])

    def integral(values):
        return np.bincount(indices, weights=values * area, minlength=n)

    selected = np.bincount(indices, weights=area, minlength=n)
    p2 = integral(pressure**2)
    rhs = np.column_stack([integral(pressure * f) for f in quad_weights(u, v).T])
    if not (p2 > 0).all():
        raise ValueError("接触していない面が含まれます")
    # ∫p² - bᵀ M⁻¹ b は、面ごとに自由な双一次関数を当てたときの最小二乗誤差。
    fit = np.linalg.solve(M, rhs[..., None])[..., 0]
    cross = integral(pressure * s_active)
    on = integral((pressure - s_active) ** 2)
    return dict(
        face_area_mm2=current,
        active_mm2=selected,
        load_N=integral(pressure),
        trace_N=integral(s_active),
        full_trace_N=np.sum(da * s, axis=1),
        pressure_sq=p2,
        q1_residual_sq=p2 - dot(fit, rhs),
        active_residual_sq=on,
        open_residual_sq=norm_s2 - integral(s_active**2),
        full_residual_sq=norm_s2 - 2 * cross + p2,
    )


def reduce_fields(values, selector=slice(None)):
    """先に面積分を合算してから正規化。異なる求積の差で二乗量が負になれば記録する。"""
    r = {key: float(v[selector].sum()) for key, v in values.items()}
    if not np.isfinite(list(r.values())).all() or not np.isclose(
        r["active_residual_sq"] + r["open_residual_sq"], r["full_residual_sq"], atol=1e-12, rtol=1e-10
    ):
        raise ValueError("応力の面積分が不整合です")
    r.update(
        coverage=r["active_mm2"] / r["face_area_mm2"],
        pressure_MPa=r["load_N"] / r["active_mm2"],
        compression_MPa=r["trace_N"] / r["active_mm2"],
    )
    for k in ("active", "open", "full", "q1"):
        q = r[k + "_residual_sq"] / r["pressure_sq"]
        r[k + "_relative"] = float(np.sqrt(q)) if q >= 0 else None
    return r
