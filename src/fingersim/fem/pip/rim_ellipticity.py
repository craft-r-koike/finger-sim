"""付着部の接線を単純な勾配変化で残る項と、体積比の二階変化に分ける。"""

from __future__ import annotations

import numpy as np

from .constitutive import CORNERS


def dot(a, b):
    return np.einsum("...ij,...ij->...", a, b)


def second_det(f, d):
    """det(F+tD) の t² 係数は cof(D):F。D は特異でも構わない。"""
    return 2 * sum(
        np.einsum("...i,...i->...", f[..., i], np.cross(d[..., (i + 1) % 3], d[..., (i + 2) % 3])) for i in range(3)
    )


def values(f, d, g, law, factor, fraction, fiber):
    """W(F,J) として J を独立に扱った Hessian と W_J δ²J。

    D=a⊗n なら δ²J=0。残りの項から、全方向に共通な係数の下限を求める。
    係数が負になっても、これだけで強楕円性の喪失とは結論できない。
    """
    E, nu, ksi = law
    if not (
        0 <= E < np.inf and 0 <= nu < 0.5 and 0 <= ksi < np.inf and 0 <= g.compression <= 8 and 0 <= g.distortion <= 8
    ):
        raise ValueError("圧縮・等容変形・線維の各係数を確認してください")
    t = g.transition
    if t is None:
        scale = factor
        other = np.zeros_like(factor)
    else:
        if tuple(law) != (6.0, 0.3, 0.0) or fraction is None or not np.all((0 <= fraction) & (fraction <= 1)):
            raise ValueError("混合する支持層の材料または分率が不正です")
        scale = t.support_scale(factor, fraction)
        other = fraction * t.matrix_modulus / (2 * (1 + nu))
    j = np.linalg.det(f)
    if not (np.all(j > 0) and np.all(scale >= 0) and np.all(other >= 0) and np.all(fiber >= 0)):
        raise ValueError("正の体積比と非負の重みが必要です")
    mu = scale * E / (2 * (1 + nu))
    m = mu + other
    lame_ratio = 2 * nu / (1 - 2 * nu)
    logj = np.log(j)
    p = m * lame_ratio * logj
    k = m * lame_ratio
    if g.compression:
        u = -g.compression * np.minimum(logj, 0)
        p = np.where(logj < 0, lame_ratio * (other * logj - mu * np.expm1(u) / g.compression), p)
        k = lame_ratio * (other + mu * np.exp(u))
    inv = np.linalg.inv(f)
    a = np.einsum("...ij,...ji->...", inv, d)
    d2 = dot(d, d)
    f2 = dot(f, f)
    c = j ** (-2 / 3)
    invariant = c * f2
    if not np.all(invariant >= 3 - 2e-12):
        raise ArithmeticError("等容の第一不変量が 3 を下回ります")
    # F が回転と等方伸縮の積のとき、厳密に 0 となる非負項。
    iso = invariant - 3
    b = mu * g.distortion
    dev = d - (2 / 3) * a[..., None, None] * f
    linear = c * (2 * dot(f, d) - (2 / 3) * f2 * a)
    quadratic = c * (2 * dot(dev, dev) + (2 / 9) * f2 * a * a)
    shape = 0.5 * b * (linear * linear + iso * quadratic)
    dj = second_det(f, d)
    q = (p - m - b * iso * invariant / 3) / j
    # 任意の D について quadratic ≥ 2 c ||D||²/5。
    # tr(F⁻¹ D)² は ||F⁻¹||²_F ||D||² 以下。
    bound = m + b * iso * c / 5 + np.minimum(m + k - p, 0) * dot(inv, inv)
    independent = m * d2 + (m + k - p) * a * a + shape + fiber
    if not np.all(independent >= bound * d2 - 2e-11 * (1 + abs(independent) + abs(bound * d2))):
        raise ArithmeticError("二次変分が勾配のノルムから得た下限を下回ります")
    return bound, np.stack([m * d2, (m + k - p) * a * a, shape, fiber, q * dj, j, q * j, dj], axis=-1)


def volume_flux(x, dx):
    """HEX8 の各面に ∫δx·δ(n da) を外向きに積分。面は ξ−,ξ+,η−,η+,ζ−,ζ+ の順。"""
    if x.shape != dx.shape or x.ndim != 3 or x.shape[1:] != (8, 3):
        raise ValueError("各要素に座標と変位の組が8点必要です")
    result = np.zeros((len(x), 6))
    uv = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    u, v = (uv / np.sqrt(3)).T
    for axis in range(3):
        for side, sign in enumerate((-1, 1)):
            mask = CORNERS[:, axis] == sign
            r, s = CORNERS[mask][:, [(axis + 1) % 3, (axis + 2) % 3]].T
            N = (1 + u[:, None] * r) * (1 + v[:, None] * s) / 4
            du = r * (1 + v[:, None] * s) / 4
            dv = s * (1 + u[:, None] * r) / 4
            X = x[:, mask]
            V = dx[:, mask]
            # 面の法線増分は並進に不変。大きな原点の影響を除く。
            X = X - X[:, :1]
            change = np.cross(du @ V, dv @ X) + np.cross(du @ X, dv @ V)
            result[:, 2 * axis + side] = sign * dot(N @ V, change)
    return result


def split_flux(shape, faces, pressure):
    """要素内一定の係数で重みを付け、境界と隣接要素間の差を分ける。"""
    p = pressure.reshape(shape)
    f = faces.reshape(*shape, 3, 2)
    parts = {}
    for i, label in enumerate(("longitudinal", "width", "depth")):
        axis = 2 - i
        a, b = (np.moveaxis(f[..., i, j], axis, 0) for j in range(2))
        w = np.moveaxis(p, axis, 0)
        if not np.allclose(a[1:], -b[:-1], rtol=1.0e-10, atol=1.0e-12):
            raise ArithmeticError("共有面を通る体積の二階変化が相殺しません")
        parts[label + "_low"] = (a[0] * w[0]).sum()
        parts[label + "_high"] = (b[-1] * w[-1]).sum()
        parts[label + "_jumps"] = ((w[:-1] - w[1:]) * b[:-1]).sum()
    return parts


class Audit:
    """独立な体積計算に同じ積分区画を使い、要素ごとに表面積分とも照合する。"""

    def __init__(self, model):
        self.model = model
        self.integrals = [np.zeros((len(g.cells), 8)) for g in model.blocks]
        self.minimum = [np.inf] * len(model.blocks)
        self.samples = [0] * len(model.blocks)

    def add(self, j, idx, dv, f, d, factor, fraction, terms):
        # 既に Cauchy 応力から検算した引張線維の非負の 2 項だけを引き継ぐ。
        bound, data = values(f, d, self.model.blocks[j], self.model.laws[j], factor, fraction, terms[..., -2:].sum(-1))
        total = terms[..., 1:].sum(-1)
        difference = data[..., :5].sum(-1) - total
        size = abs(data[..., :5]).sum(-1) + abs(terms[..., 1:]).sum(-1)
        if (
            not np.isfinite(data).all()
            or not np.isfinite(bound).all()
            or not np.all(abs(difference) <= 5e-10 + 2e-10 * size)
        ):
            raise ArithmeticError("体積比を分けた二次変分と現応力の検算が一致しません")
        np.add.at(self.integrals[j], idx, np.einsum("eq,eqk->ek", dv, data))
        self.minimum[j] = min(self.minimum[j], float(bound.min()))
        self.samples[j] += bound.size

    def summary(self, x, dx, bulk):
        rows = []
        for j, g in enumerate(self.model.blocks):
            if not self.samples[j]:
                if np.any(dx[g.cells]):
                    raise ValueError("移動した要素に検査漏れがあります")
                continue
            total = self.integrals[j]
            volume, mean, d2j = total[:, 5:].T
            used = np.any(dx[g.cells] != 0, axis=(1, 2))
            if not np.all((volume > 0) == used):
                raise ValueError("移動した要素の積分体積が不正です")
            q = np.divide(mean, volume, out=np.zeros_like(mean), where=used)
            terms = total[:, :5].sum(0)
            flux = volume_flux(x[g.cells], dx[g.cells])
            error = flux.sum(-1) - d2j
            if not np.all(abs(error) < 2e-11 * (1 + abs(flux).sum(-1) + abs(d2j))):
                raise ArithmeticError("体積の二階変化の体積積分と表面積分が一致しません")
            parts = split_flux(g.shape, flux, q)
            parts["within"] = float(np.sum(total[:, 4] - q * d2j))
            if not np.isclose(sum(parts.values()), terms[4], rtol=2.0e-10, atol=1.0e-10):
                raise ArithmeticError("係数の変化と境界の寄与が体積比の項と一致しません")
            rows.append(
                dict(
                    block="support" if j else "tendon",
                    cells=int(used.sum()),
                    points=self.samples[j],
                    lower_MPa=self.minimum[j],
                    positive_bound=self.minimum[j] > 0,
                    flux_error_mm=float(abs(error).max()),
                    shear_N_mm=terms[0],
                    dilation_N_mm=terms[1],
                    distortion_N_mm=terms[2],
                    fiber_N_mm=terms[3],
                    independent_N_mm=terms[:4].sum(),
                    determinant_N_mm=terms[4],
                    bulk_N_mm=terms.sum(),
                    **{k + "_N_mm": v for k, v in parts.items()},
                )
            )
        if not np.isclose(sum(r["bulk_N_mm"] for r in rows), bulk, atol=1e-9, rtol=1e-8):
            raise ArithmeticError("体積比の二階変化を分けた合計と接線の体積項が一致しません")
        return rows
