"""付着部の二次変分を材料項、現応力の幾何項と接触拘束の曲率に分ける。"""

from __future__ import annotations

import numpy as np

from . import junction, rim_integration, rim_subcells
from .constitutive import response

PARTS = ("matrix", "volume", "distortion", "fiber")
COLUMNS = ("initial", *(k + suffix for k in PARTS for suffix in ("_material", "_geometric")))


def inner(a, b):
    return np.einsum("...ij,...ij->...", a, b)


def trace(a):
    return np.trace(a, axis1=-2, axis2=-1)


def density(f, d, axis, E, nu, ksi, compression=0.0, distortion=0.0):
    """F(t) = f + t d での d²W/dt²。材料項は Green ひずみの一次変化に対する項。

    幾何項は第二 Piola 応力と d.T @ d の内積。応力の式からも同じ値を求める。
    reference での同じ変位方向に沿う二次変分は別に計算する。
    """
    f, d, axis = (np.asarray(v, float) for v in (f, d, axis))
    if f.shape != d.shape or f.ndim != 4 or f.shape[-2:] != (3, 3) or axis.shape != (len(f), 3):
        raise ValueError("積分点の変形勾配、増分、材料軸が対応していません")
    if (
        not np.isfinite(d).all()
        or not 0 <= E < np.inf
        or not -1 < nu < 0.5
        or not 0 <= ksi < np.inf
        or not np.allclose(np.linalg.norm(axis, axis=-1), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("材料、線維方向または増分が不正です")
    stress, _ = response(f, axis, E, nu, ksi, compression, distortion)
    j = np.linalg.det(f)
    h = d @ np.linalg.inv(f)
    mu = E / (2 * (1 + nu))
    lam = 2 * mu * nu / (1 - 2 * nu)
    a = trace(h)
    h2 = inner(h, h)
    r = inner(h, h.swapaxes(-1, -2))
    d2 = inner(d, d)
    logj = np.log(j)
    pressure = lam * logj
    tangent = np.full_like(j, lam)
    if compression:
        t = -compression * np.minimum(logj, 0.0)
        pressure = np.where(logj < 0, -lam * np.expm1(t) / compression, pressure)
        tangent *= np.exp(t)
    zero = np.zeros_like(j)
    out = dict(
        initial=mu * (d2 + inner(d, d.swapaxes(-1, -2))) + lam * trace(d) ** 2,
        matrix_material=mu * (h2 + r),
        matrix_geometric=mu * (d2 - h2),
        volume_material=tangent * a**2 - pressure * (h2 + r),
        volume_geometric=pressure * h2,
        distortion_material=zero,
        distortion_geometric=zero,
        fiber_material=zero,
        fiber_geometric=zero,
    )
    # I = tr(F.T F) / J^(2/3) の二階変化を、log J の二階変化 −tr(h²) から計算。
    if distortion:
        c = j ** (-2 / 3)
        u, v = inner(f, f), inner(f, d)
        extra = c * u - 3
        first = c * (2 * v - 2 * u * a / 3)
        second = c * (2 * d2 - 8 * v * a / 3 + u * (4 * a**2 / 9 + 2 * r / 3))
        total = 0.5 * mu * distortion * (first**2 + extra * second)
        geom = mu * distortion * extra * c * (d2 - u * h2 / 3)
        out.update(distortion_geometric=geom, distortion_material=total - geom)
    if ksi:
        n = axis[:, None, :, None]
        current, increment = f @ n, d @ n
        q = np.maximum(inner(current, current) - 1, 0)
        weight = ksi * np.exp(q**3)
        out.update(
            fiber_material=weight * (2 * q + 3 * q**4) * (2 * inner(current, increment)) ** 2,
            fiber_geometric=weight * q**2 * (2 * inner(increment, increment)),
        )
    terms = np.stack([out[k] for k in COLUMNS], axis=-1)
    stress_part = j * inner(stress, h.swapaxes(-1, -2) @ h)
    if not np.isfinite(terms).all() or not np.allclose(
        terms[..., 2::2].sum(-1), stress_part, rtol=1e-9, atol=1e-12 + 1e-11 * np.abs(terms[..., 2::2]).sum(-1)
    ):
        raise ArithmeticError("現応力から再構成した方向剛性と幾何項が一致しません")
    return terms


def mixed(f, d, g, idx, law, factor, fraction):
    """線維、支持層、中央索側の基質の混合比を参照配置に固定する。"""
    t = g.transition
    if t is not None and (tuple(law) != (6.0, 0.3, 0.0) or fraction is None):
        raise ValueError("支持層の移行を同じ構成則で検査してください")
    scale = factor if t is None else t.support_scale(factor, fraction)
    if scale.shape != f.shape[:-2] or not (scale >= 0).all():
        raise ValueError("支持層の材料分率が不正です")
    values = density(f, d, g.axis[idx], *law, g.compression, g.distortion) * scale[..., None]
    if t is not None:
        # 有効な積分点だけで計算し、係数ゼロの領域で引張応答を作らない。
        i, j = np.nonzero(fraction)
        if len(i):
            values[i, j] += (
                fraction[i, j, None]
                * density(f[i, j, None], d[i, j, None], t.axis[idx][i], t.matrix_modulus, 0.3, t.ksi)[:, 0]
            )
    return values


def gradient(v, cells, grad):
    r = v[cells]
    return (r - r[:, :1]).transpose(0, 2, 1)[:, None] @ grad


def integrated(model, plan, x, dx, *, audit=None):
    """指定した微小変形での体積項を親要素ごとに積分する。"""
    if x.shape != model.X.shape or dx.shape != x.shape or len(model.blocks) != 2:
        raise ValueError("中央索と支持層の位置および微小変形が必要です")
    height = model.X[model.mount[-1], 2] - model.X[model.mount[0], 2]
    for j, g in enumerate(model.blocks):
        result = np.zeros((len(g.cells), len(COLUMNS)))
        mask = np.any(dx[g.cells] != 0, axis=(1, 2))
        ids = np.flatnonzero(mask[plan.element] if j else mask)
        for offset in range(0, len(ids), 256):
            idx = ids[offset : offset + 256]
            if j:
                grad, dv, xi, basis = rim_subcells.interpolate(g, plan, g.rule, idx)
                idx = plan.element[idx]
            else:
                grad, dv, xi, basis = junction.integration(g.reference[idx], g.rule)
            factor, fraction = rim_integration.sample(g, height, model.profile, idx, xi, basis)
            f = gradient(x, g.cells[idx], grad)
            d = gradient(dx, g.cells[idx], grad)
            vals = mixed(f, d, g, idx, model.laws[j], factor, fraction)
            if audit is not None:
                audit.add(j, idx, dv, f, d, factor, fraction, vals)
            np.add.at(result, idx, np.einsum("eq,eqk->ek", dv, vals))
        yield result


def contact_curvature(hinge, x, dx, mu):
    """作用中の拘束だけで −λ δ²g を求め、作用中の全点で δg = 0 を確認。"""
    if mu.shape != (len(hinge.ids),) or not np.all(mu >= 0):
        raise ValueError("接触反力の長さか向きが異なります")
    active = np.flatnonzero(mu)
    if not len(active):
        return 0.0
    vel = dx[hinge.ids[active]].reshape(len(active), -1)
    gradient = (
        hinge.selected_gradients(x, active) if hasattr(hinge, "selected_gradients") else hinge.gradients(x)[active]
    ).reshape(vel.shape)
    if not np.max(np.abs(np.sum(vel * gradient, axis=1))) < 1.0e-9:
        raise ValueError("微小変位が有効接触の接空間にありません")
    return -sum(mu[i] * (v @ hinge.hessian(x, i) @ v) for i, v in zip(active, vel, strict=True))


def row(data):
    """材料ごとの項を残し、現在と基準の二次変分をまとめる。"""
    parts = dict(zip(COLUMNS, data, strict=True))
    parts["material"] = data[1::2].sum()
    parts["geometric"] = data[2::2].sum()
    parts["bulk"] = parts["material"] + parts["geometric"]
    return {k + "_N_mm": v for k, v in parts.items()}


def summarize(model, plan, hinge, x, dx, mu, expected, *, audit=None):
    """同じ固有ベクトルで接線の二次形式を別経路から検算する。"""
    tendon, support = integrated(model, plan, x, dx, audit=audit)
    contact = contact_curvature(hinge, x, dx, mu)
    end = model.blocks[1].indices[:, 2] == 0
    regions = {"tendon": tendon, "wall_column": support[end], "interior_columns": support[~end]}
    breakdown = {name: row(values.sum(0)) for name, values in regions.items()}
    terms = row(tendon.sum(0) + support.sum(0))
    base = terms["initial_N_mm"]
    current = terms["bulk_N_mm"] + contact
    if not (
        base > 0
        and np.allclose(
            [base, current, current / base],
            [float(expected[k]) for k in ("reference_N_mm", "curvature_N_mm", "min_ratio")],
            atol=1e-9,
            rtol=1e-8,
        )
    ):
        raise ArithmeticError("応力、材料と拘束の寄与が接線の二次形式と一致しません")
    terms.update(
        contact_N_mm=contact,
        current_N_mm=current,
        min_ratio=current / base,
        stiffness_error_N_mm=current - float(expected["curvature_N_mm"]),
        initial_error_N_mm=base - float(expected["reference_N_mm"]),
        contact_ratio=contact / base,
        material_ratio=terms["material_N_mm"] / base,
        geometric_ratio=terms["geometric_N_mm"] / base,
    )
    return terms, breakdown
