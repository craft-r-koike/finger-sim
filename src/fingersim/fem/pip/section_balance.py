"""同じ独立節点に断面上の力を戻し、断面の補間と運動による差を分離する。"""

from __future__ import annotations

from itertools import product

import numpy as np

from .pressure import pressure_interval
from .subspace import SectionTies

PARTS = ("elastic", "inertia", "fdp_a3", "fds_radial_fdp", "fds_ulnar_fdp", "fds_p2", "drive")


def reduce_forces(ties, free, state):
    """規定変位成分を除き、各項を独立変位の仮想仕事に共役な節点力へ移す。"""
    if (
        not isinstance(ties, SectionTies)
        or not np.array_equal(free, ties.movable)
        or state.pull is None
        or not 0 < len(state.pull) < len(free)
        or set(state.pairs) != set(PARTS[2:-1])
    ):
        raise ValueError("全断面を拘束した両面連成の状態が必要です")
    n = len(state.pull)
    components = {
        "elastic": state.internal - state.inertia,
        "inertia": state.inertia,
        **state.pairs,
        "drive": np.zeros_like(state.internal),
    }
    components["drive"][free[-n:], 0] = -state.pull
    out = []
    for k in PARTS:
        raw = components[k][free].copy()
        raw[-n:, 1:] = 0.0
        reduced = ties.P.T @ raw.ravel()
        q = raw - ties.force(raw)[free]
        # 従属点の力が荷重端まで伝わるとき、規定成分は支持反力に現れる。
        q[ties.driven, 1:] = 0.0
        if np.linalg.norm(q[ties.mid]) > 1e-11 or np.linalg.norm(q[ties.root].ravel() - reduced) > 1e-11:
            raise ValueError("節点力の制限と拘束力を戻した残差が合いません")
        out.append(reduced)
    result = np.array(out)
    if not np.isfinite(result).all() or np.linalg.norm(result.sum(0) - state.residual) > 1e-10:
        raise ValueError("独立変位での力の残差を復元できません")
    return result


def replace_motion(z, state, points):
    """ある条件の独立節点だけを移し、受け取る側の補間・規定端・初期形状を保つ。"""
    roots = z.movable[z.ties.root]
    target = np.asarray(points, dtype=float)
    if target.shape != (len(roots), 3) or not np.isfinite(target).all():
        raise ValueError("対応する独立節点が必要です")
    x = state.x
    offset = target - x[roots]
    u = x.copy()
    u[z.movable] += state.increment(offset.ravel())
    if (
        np.max(abs(u[roots] - target)) > 1e-11
        or not np.array_equal(u[z.fixed], x[z.fixed])
        or not np.array_equal(u[z.loaded, 1:], x[z.loaded, 1:])
        or np.linalg.norm(z.ties.C @ u, axis=1).max() >= 1e-11
    ):
        raise ValueError("独立節点、規定運動または移動後の断面が一致しません")
    return u


def terms(first, move, shape, last):
    """補間を先に換えた経路と運動を先に換えた経路の対称平均。"""
    direct = 0.5 * ((shape - first) + (last - move))
    motion = 0.5 * ((move - first) + (last - shape))
    return direct, motion


def balance(forces, du):
    """行は条件、列は運動。それぞれの対角は再検査済みの平衡。

    変位差との内積は仮想仕事。増分間の変位でも時間積分でもない。
    """
    h = np.asarray(du, dtype=float).ravel()
    f = np.asarray(forces, float)
    if not len(h) or f.shape != (2, 2, len(PARTS), len(h)) or not np.isfinite(h).all() or not np.isfinite(f).all():
        raise ValueError("同じ独立節点で4組を比較してください")
    residual = f.sum(2)
    before = np.linalg.norm(residual[0, 0])
    after = np.linalg.norm(residual[1, 1])
    if max(before, after) > 1e-9:
        raise ValueError("力の差の両端が平衡ではありません")
    direct, motion = terms(f[0, 0], f[0, 1], f[1, 0], f[1, 1])
    net = direct.sum(0)
    closing = motion.sum(0) + net
    if not np.allclose(closing, residual[1, 1] - residual[0, 0], atol=1e-11, rtol=1e-11):
        raise ArithmeticError("平衡間の力の差が復元されません")
    out = dict(
        first_residual_N=before,
        second_residual_N=after,
        other_position_residual_N=np.linalg.norm(residual[0, 1]),
        other_model_residual_N=np.linalg.norm(residual[1, 0]),
        shift_L2_mm=np.linalg.norm(h),
        closure_N=np.linalg.norm(closing),
    )
    for name, v in (("direct", direct), ("motion", motion)):
        total = v.sum(0)
        out[name + "_N"] = np.linalg.norm(total)
        out[name + "_virtual_N_mm"] = total @ h
        for side, b in zip(PARTS, v, strict=True):
            out[f"{name}_{side}_N"] = np.linalg.norm(b)
            out[f"{name}_{side}_virtual_N_mm"] = b @ h
    return out


def common_pressure(table, shape, width, *, length=False):
    """子面と共通の親面での二通りの順位。全領域の荷重・面積の保存を調べる。"""
    t = np.asarray(table, float)
    if (
        t.ndim != 2
        or t.shape[1] < 2
        or type(length) is not bool
        or type(width) is not int
        or width < 1
        or len(shape) != 2
        or min(shape) < 1
        or t.shape[0] != int(np.prod(shape)) * width
    ):
        raise ValueError("主面と断面の分割数を指定してください")
    a = t[:, :2]
    small = pressure_interval(*a.T)
    if length:
        parent = a.reshape(shape[0], shape[1], width, 2).sum(2).reshape(-1, 2)
    else:
        parent = a.reshape(shape[0], width, shape[1], 2).sum(1).reshape(-1, 2)
    big = pressure_interval(*parent.T)
    if not big or not small or not np.allclose(a.sum(0), parent.sum(0), rtol=1e-12, atol=1e-12):
        raise ValueError("共通の区画で面圧を検査できません")
    return {k: small[k] for k in ("normal_N", "area_mm2", "face_id", "p95_MPa")} | {
        "parent_" + k: big[k] for k in ("face_id", "p95_MPa")
    }


def edges(widths, scales, *, length=False):
    """各組織の断面、係数、断面内の分割を1つずつ換える。"""
    if not widths or not scales or any(n not in (2, 4, 8) for n in widths) or any(k not in (1, 2) for k in scales):
        raise ValueError("断面の分割または係数が不正です")
    vertices = set(product(widths, (0, 1), (0, 1), scales))
    for key in sorted(vertices):
        for i, axis in enumerate(("length" if length else "width", "fdp", "a3", "scale")):
            b = list(key)
            b[i] = 2 * key[i] if i == 0 else key[i] + 1
            if tuple(b) in vertices:
                yield axis, key, tuple(b)
