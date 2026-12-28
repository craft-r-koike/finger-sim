"""両側の面が平行でないときの法線荷重、摩擦、投影面積の寄与。診断専用。"""

from dataclasses import dataclass

import numpy as np

from .edge_contact import dot, norm, quad_weights


def tangents(faces, uv):
    p, a, c, b = faces.transpose(1, 0, 2)
    cross = p - a + c - b
    return a - p + uv[:, 1, None] * cross, b - p + uv[:, 0, None] * cross, cross


def projected_area(source, uv, gap, start, target):
    """da_target / da_source。双一次面からの法線が対面を横切る枝ごとに評価する。"""
    u, v, cross = tangents(source, uv)
    size = norm(np.cross(u, v))
    cosine = -dot(start, target)
    if not np.all(size > 0) or not np.all(cosine > 0):
        raise ValueError("投影先の法線または面積が不正です")
    # x_t = x_s - g n_s を u,v で微分。外積と n_s の内積を取ると
    # ∂g の項も ∂n_s のうち n_s に沿う項も消える。
    a = u - (gap / size)[:, None] * np.cross(u, cross)
    b = v - (gap / size)[:, None] * np.cross(cross, v)
    ratio = dot(np.cross(a, b), start) / (size * cosine)
    if not np.isfinite(ratio).all() or not np.all(ratio > 0):
        raise ValueError("投影先の局所的な面積変換が反転または退化しています")
    return ratio


@dataclass(frozen=True)
class Motion:
    delta: np.ndarray
    mu: float
    regularization: float

    def __post_init__(self):
        if (
            self.delta.ndim != 2
            or self.delta.shape[1] != 3
            or not np.isfinite(self.delta).all()
            or not 0 <= self.mu < np.inf
            or not 0 < self.regularization < np.inf
        ):
            raise ValueError("直前の増分からの変位または摩擦係数が不正です")

    def tangent(self, source, a, b, uv, rs, n, gap):
        """相手面に働く力のうち法線荷重で割った摩擦成分。法線の回転を差し引く。"""
        av, bv = self.delta[a], self.delta[b]
        du, dv, _ = tangents(av, uv)
        u, v, _ = tangents(source, uv)
        vel = np.einsum("ij,ijk->ik", quad_weights(*uv.T), av) - np.einsum("ij,ijk->ik", quad_weights(*rs.T), bv)
        rate = (np.cross(du, v) + np.cross(u, dv)) / norm(np.cross(u, v))[:, None]
        slip = vel - gap[:, None] * rate
        slip -= dot(n, slip)[:, None] * n
        return slip * (self.mu / np.hypot(norm(slip), self.regularization))[:, None]


COLUMNS = ("area_mm2", "load_N", "tissue_N", "tilt_N", "friction_N", "area_effect_N", "change_L1_N", "mismatch_L1_N")
SIDES = ("primary", "secondary")
SIZE = len(COLUMNS) * len(SIDES)


def transfer(motion, x, a, b, uv, rs, area, load, gap, first, second, *, rev=False):
    """正逆のどちらも元の主面の番号で数える。力の絶対差は各点で足す。"""
    if rev:
        a, b, uv, rs, first, second = b, a, rs, uv, second, first
    s, t = first.normal, second.normal
    origin = x[a]
    factor = projected_area(origin, uv, gap, s, t)
    slip = motion.tangent(origin, a, b, uv, rs, s, gap)
    cosine = -dot(s, t)
    zero = np.zeros_like(load)
    local = np.column_stack(
        (area, load, area * first.compression, zero, zero, zero, zero, abs(load - area * first.compression))
    )
    tilt = load * (cosine - 1)
    friction = -load * dot(t, slip)
    target_load = load + tilt + friction
    target_tissue = area * factor * second.compression
    area_effect = area * (1 - factor) * second.compression
    change = tilt + friction + area_effect
    remote = np.column_stack(
        (
            area * factor,
            target_load,
            target_tissue,
            tilt,
            friction,
            area_effect,
            abs(change),
            abs(target_load - target_tissue),
        )
    )
    if (
        not np.isfinite([local, remote]).all()
        or not np.all(gap > 0)
        or not np.all(load > 0)
        or not np.all(area > 0)
        or np.max(abs(dot(s, slip)), initial=0.0) > 1e-12
        or np.any(norm(slip) > motion.mu + 1e-12)
        or not np.allclose(
            target_load - target_tissue, load - area * second.compression + change, atol=1e-13, rtol=1e-12
        )
    ):
        raise ValueError("投影による面積、荷重、摩擦の分解が一致しません")
    return np.hstack((remote, local) if rev else (local, remote))


def summary(row, base):
    """符号付き合計の再現と、絶対誤差の変化の上限を検算する。"""
    result = {}
    for side, part in zip(SIDES, np.split(row, 2), strict=True):
        v = dict(zip(COLUMNS, part, strict=True))
        a = base["active_area_mm2"]
        before = base["normal_N"] - a * base[side + "_MPa"]
        before_l1 = a * base[side + "_abs_diff_MPa"]
        after = v["load_N"] - v["tissue_N"]
        if (
            not np.isfinite(part).all()
            or not v["area_mm2"] > 0
            or not np.isclose(
                before + v["tilt_N"] + v["friction_N"] + v["area_effect_N"], after, atol=1e-11, rtol=1e-10
            )
            or abs(v["mismatch_L1_N"] - before_l1) > v["change_L1_N"] + 1e-11
            or abs(after) > v["mismatch_L1_N"] + 1e-11
        ):
            raise ValueError("投影後の組織と接触力の差を再現できません")
        result.update({"mapped_" + side + "_" + k: value for k, value in v.items()})
    return result
