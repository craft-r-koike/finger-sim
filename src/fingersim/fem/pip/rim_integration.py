"""付着縁の体積積分。保存した配置と物性を固定し、節点力の変化を二つの材料で別々に測る。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.linalg import norm

from . import junction, rim_subcells
from .constitutive import response


@dataclass
class Integral:
    rule: str
    volume: np.ndarray
    energy: np.ndarray
    forces: np.ndarray
    nodal: np.ndarray
    min_J: float
    peak_MPa: float
    shear_integral_N_mm: float


def sample(g, height, profile, idx, xi, basis):
    """新たな求積点でも、元の積分時の物性の規格化と区分線形の材料座標を使う。"""
    if g.origin:
        return np.ones((len(g.indices[idx]), len(xi))), None
    layer, row, col = g.indices[idx].T
    s = g.position(col[:, None] + (xi[..., 0] + 1) / 2)
    z = g.depth_position(layer[:, None] + (xi[..., 2] + 1) / 2)
    h = np.column_stack([height[row, col], height[row, col + 1], height[row + 1, col + 1], height[row + 1, col]])
    N = basis[..., :4] + basis[..., 4:]
    h = h @ N.T if basis.ndim == 2 else np.einsum("ni,npi->np", h, N)
    factor = g.profile_at(profile, s, h, depth=z)
    return factor, None if g.transition is None else g.transition.at(z)


def integrate(g, x, law, rule, *, height=None, profile=None, budget=65536, plan=None):
    """第一 Piola 応力から要素内力と共有節点の内力を再構成する。接触力は含めない。"""
    if g.origin == 0 and (height is None or height.shape != tuple(np.add(g.shape[1:], 1))):
        raise ValueError("支持層の厚さの配列が不正です")
    if not np.isfinite(x).all() or x.ndim != 2 or x.shape[1] != 3 or not (0 <= g.cells.min() <= g.cells.max() < len(x)):
        raise ValueError("節点の位置または要素の番号が不正です")
    if rule not in junction.RULES:
        raise ValueError("未知の体積積分則です")
    if g.transition is not None and tuple(law) != (6.0, 0.3, 0.0):
        raise ValueError("材料移行の基準物性が異なります")
    count = len(g.cells)
    width = max(1, budget // int(rule[-1]) ** 3)
    if plan is not None and g.origin:
        raise ValueError("細分積分は支持層に限ります")
    regions = len(plan.element) if plan is not None else count
    forces = np.zeros((count, 8, 3))
    volume = np.zeros(count)
    energy = np.zeros(count)
    minimum = np.inf
    peak = integral = 0.0
    for i in range(0, regions, width):
        idx = slice(i, min(regions, i + width))
        if plan is None:
            grad, dv, xi, basis = junction.integration(g.reference[idx], rule)
        else:
            grad, dv, xi, basis = rim_subcells.interpolate(g, plan, rule, idx)
            idx = plan.element[idx]
        reference = g.reference[idx]
        u = x[g.cells[idx]] - reference
        F = np.eye(3) + (u - u[:, :1]).transpose(0, 2, 1)[:, None] @ grad
        J = np.linalg.det(F)
        if not np.isfinite(J).all() or J.min() <= 0:
            raise ValueError("再積分中に変形後の体積比が非正または非有限です")
        minimum = min(minimum, float(J.min()))
        factor, fraction = sample(g, height, profile, idx, xi, basis)
        if fraction is None:
            stress, W = response(F, g.axis[idx], *law, g.compression, g.distortion)
            stress *= factor[..., None, None]
            W *= factor
        else:
            stress, W = g.transition.evaluate(F, g, factor, idx, fraction)
        a = (F @ g.axis[idx, None, :, None])[..., 0]
        unit = a / norm(a, axis=-1, keepdims=True)
        traction = (stress @ unit[..., None])[..., 0]
        shear = norm(np.cross(unit, traction), axis=-1)
        peak = max(peak, float(shear.max()))
        integral += float((dv * shear).sum())
        # P=J σ F⁻ᵀ。節点内力は P grad_X N の基準体積積分。
        piola = (J * dv)[..., None, None] * (stress @ np.linalg.inv(F).swapaxes(-1, -2))
        for result, contribution in (
            (forces, (grad @ piola.swapaxes(-1, -2)).sum(axis=1)),
            (volume, dv.sum(axis=1)),
            (energy, (W * dv).sum(axis=1)),
        ):
            if plan is None:
                result[idx] = contribution
            else:
                np.add.at(result, idx, contribution)
    if plan is not None and not np.allclose(volume, g.volume.sum(1), rtol=1e-9, atol=1e-18):
        raise ValueError("細分した支持層の基準体積が一致しません")
    if not np.isfinite(forces).all() or not np.isfinite(energy).all():
        raise ValueError("再積分した内力またはエネルギーが非有限です")
    nodal = np.zeros_like(x, dtype=float)
    np.add.at(nodal, g.cells, forces)
    return Integral(rule, volume, energy, forces, nodal, minimum, peak, integral)


def difference(g, before, after, free):
    """同じ要素での求積差。要素ごとの力を先に相殺して原因位置を失わない。"""
    if not np.allclose(before.volume, after.volume, rtol=1e-9, atol=1e-18):
        raise ValueError("要素ごとの基準体積が異なります")
    errors = norm(after.forces - before.forces, axis=(1, 2))
    d = after.nodal - before.nodal
    i = int(np.argmax(errors))
    layer, row, col = map(int, g.indices[i])
    q = int(free[norm(d[free], axis=1).argmax()])
    return dict(
        original=before.rule,
        rule=after.rule,
        volume_mm3=float(after.volume.sum()),
        energy_N_mm=float(after.energy.sum()),
        delta_energy_N_mm=float((after.energy - before.energy).sum()),
        sum_abs_energy_N_mm=float(abs(after.energy - before.energy).sum()),
        min_gp_J=after.min_J,
        force_delta_N=float(norm(d[free])),
        nodal_max_N=float(norm(d[q])),
        node=q,
        force_all_N=float(norm(d)),
        element_force_delta_N=float(errors[i]),
        element=i + 1,
        layer=layer,
        row=row,
        column=col,
        column_start=float(g.position(col)),
        column_end=float(g.position(col + 1)),
        layer_start=float(g.depth_position(layer)),
        layer_end=float(g.depth_position(layer + 1)),
    )
