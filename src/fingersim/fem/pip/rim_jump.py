"""中央索を支える六面体の共有点で、両側から取った応力と面力を照合する。"""

from __future__ import annotations

from itertools import combinations, product

import numpy as np
from numpy.linalg import norm

from . import rim_field
from .constitutive import CORNERS


def knots(model):
    """節点の材料座標。配列は長手、幅、骨から腱への順に並べ直す。"""
    b = model.blocks[1]
    axes = (
        b.position(np.arange(b.shape[2] + 1)),
        np.asarray(model.row_coordinates),
        b.depth_position(np.arange(b.shape[0] + 1)),
    )
    if tuple(len(x) - 1 for x in axes) != tuple(b.shape[::-1]) or any(
        x[0] != 0 or x[-1] != 1 or not (np.diff(x) > 0).all() for x in axes
    ):
        raise ValueError("材料位置と支持層の格子が一致しません")
    return axes


def positions(axes, e, local):
    """指定要素側の極限を含め、その材料点を含む全要素を列挙する。"""
    shape = tuple(len(a) - 1 for a in reversed(axes))
    if len(shape) != 3 or type(e) is not int or not 0 <= e < np.prod(shape):
        raise ValueError("支持要素の番号が不正です")
    local = np.asarray(local, float)
    if local.shape != (3,) or not ((local >= 0) & (local <= 1)).all():
        raise ValueError("評価点が自然座標の範囲外です")
    origin = np.array(np.unravel_index(e, shape)[::-1])
    point = []
    choices = []
    for k, v, a in zip(origin, local, axes, strict=True):
        # 節点の直前と節点を区別し、境界へ丸めない。
        if v == 0 or v == 1:
            j = k + int(v)
            point.append(a[j])
            choices.append([p for p in (j - 1, j) if 0 <= p < len(a) - 1])
        else:
            val = a[k] + v * (a[k + 1] - a[k])
            if not a[k] < val < a[k + 1]:
                raise ValueError("要素の境界と内点を区別できません")
            point.append(val)
            choices.append([k])
    cells = np.array(list(product(*choices)))
    ids = np.ravel_multi_index(cells[:, ::-1].T, shape)
    left = np.array([[a[k + 1] == v for k, v, a in zip(cell, point, axes, strict=True)] for cell in cells])
    if (ids == e).sum() != 1:
        raise ValueError("元の評価要素がありません")
    return np.asarray(point), cells, ids, left


def surface(points, xi, axis):
    """自然座標の正方向を向く面積ベクトル。微分は 0..1 の要素座標による。"""
    a = 1 + (2 * xi[:, None, :] - 1) * CORNERS
    dn = CORNERS * a[:, :, [1, 2, 0]] * a[:, :, [2, 0, 1]] / 4
    J = (points - points[:, :1]).transpose(0, 2, 1) @ dn
    if not (np.linalg.det(J) > 0).all():
        raise ValueError("共有面で要素が反転しています")
    return np.cross(J[:, :, (axis + 1) % 3], J[:, :, (axis + 2) % 3])


def check_pair(X, x, F, sigma, n0, n):
    """変位の連続性、Hadamard の適合条件、Nanson の面積変換を別々に照合。"""
    if not all(np.isfinite(a).all() for a in (X, x, F, sigma, n0, n)):
        raise ValueError("位置・変形・応力に有限でない値があります")
    if not all(np.allclose(a[0], a[1], atol=2e-12, rtol=1e-12) for a in (X, x)):
        raise ValueError("共有面で変位が不連続です")
    if not all(np.allclose(a[0], a[1], atol=1e-14, rtol=1e-9) for a in (n0, n)):
        raise ValueError("共有面の面積または向きが違います")
    J = np.linalg.det(F)
    if not (J > 0).all() or not np.allclose(sigma, sigma.swapaxes(-2, -1), rtol=1e-10, atol=1e-10):
        raise ValueError("体積比または Cauchy 応力が不正です")
    ref = norm(n0, axis=-1)
    area = norm(n, axis=-1)
    if not (ref > 0).all() or not (area > 0).all():
        raise ValueError("共有面が退化しています")
    refunit = n0[0] / ref[0, :, None]
    unit = n[0] / area[0, :, None]
    mapped = J[..., None] * np.einsum("...ji,...j->...i", np.linalg.inv(F), n0)
    if np.max(norm(mapped - n, axis=-1) / area) > 2e-8:
        raise ValueError("変形勾配と面積の変化が一致しません")
    change = F[1] - F[0]
    normal = np.einsum("ijk,ik->ij", change, refunit)
    err = norm(change - normal[:, :, None] * refunit[:, None, :], axis=(1, 2))
    if np.max(err) > 2e-8:
        raise ValueError("共有面に沿う変形が不連続です")
    # 両側を同じ向きで引き、向かい合う外向き面力のつり合いを調べる。
    traction = np.einsum("nijk,ik->nij", sigma, unit)
    delta = traction[1] - traction[0]
    dnormal = np.einsum("ij,ij->i", delta, unit)
    tangential = delta - dnormal[:, None] * unit
    return dict(
        area=area[0],
        magnitude=norm(delta, axis=1),
        delta=delta,
        normal=dnormal,
        shear=norm(tangential, axis=1),
        tangent_error=err,
        gradient_change=norm(normal, axis=1),
        traction=traction,
    )


def on_face(model, x, axes, first, second, axis, q):
    """一枚の共有面に対応する二つの要素を同じ材料点で評価。"""
    g = model.blocks[1]
    points = np.tile(q, (2, 1))
    count = len(q)
    ids = np.repeat([first, second], count)
    cells = np.array(np.unravel_index(ids, g.shape))[::-1].T
    low = np.column_stack([a[c] for a, c in zip(axes, cells.T, strict=True)])
    high = np.column_stack([a[c + 1] for a, c in zip(axes, cells.T, strict=True)])
    local = (points - low) / (high - low)
    if (
        not ((local >= 0) & (local <= 1)).all()
        or not (local[:count, axis] == 1).all()
        or not (local[count:, axis] == 0).all()
    ):
        raise ValueError("要素の共通面上にない評価点です")
    f = rim_field.sample(model, x, points, points == high, tensor=True)
    if not np.array_equal(f["element"], ids + 1):
        raise ValueError("指定した側の応力を参照できません")
    n0 = surface(g.reference[ids], local, axis)
    n = surface(x[g.cells[ids]], local, axis)
    return check_pair(*(v.reshape(2, count, *v.shape[1:]) for v in (f["X"], f["x"], f["F"], f["stress_MPa"], n0, n)))


def face_points(axes, first, axis, order, *, clustered=False):
    """任意で自然座標に三次の写像を用い、両端付近を重点的に積分する。"""
    if order not in (2, 4, 8, 16, 32, 64, 128) or (clustered and order < 4):
        raise ValueError("共有面の積分次数を確認してください")
    s, w = np.polynomial.legendre.leggauss(order)
    if clustered:
        # [-1,1]→[-1,1]。積分している面、実面積と正規化を変えない。
        w = w * (1.5 * (1 - s * s))
        s = s * (1.5 - 0.5 * s * s)
    a = np.tile(np.ones(3), (order**2, 1))
    a[:, (axis + 1) % 3] = np.repeat((s + 1) * 0.5, order)
    a[:, (axis + 2) % 3] = np.tile((s + 1) * 0.5, order)
    q = np.column_stack([k[i] + u * (k[i + 1] - k[i]) for k, i, u in zip(axes, first, a.T, strict=True)])
    q[:, axis] = axes[axis][first[axis] + 1]
    return q, np.outer(w, w).ravel() / 4


def integrated(metrics, weights):
    dA = metrics["area"] * weights
    area = dA.sum()
    jump = metrics["magnitude"]
    force = dA @ metrics["delta"]
    return dict(
        area_mm2=float(area),
        net_N=float(norm(force)),
        unsigned_N=float(dA @ jump),
        mean_MPa=float(dA @ jump / area),
        rms_MPa=float(np.sqrt(dA @ jump**2 / area)),
        tangent_error=float(metrics["tangent_error"].max()),
    )


def measure(model, x, station, *, orders=(4, 8), clustered=()):
    """指定した最大点または固定点の要素別の値と、全ての隣り合う面を保つ。"""
    axes = knots(model)
    e = station["element"] - 1
    point, cells, ids, left = positions(axes, e, station["local"])
    fields = rim_field.sample(model, x, np.tile(point, (len(ids), 1)), left, tensor=True)
    own = int(np.flatnonzero(ids == e)[0])
    if not np.array_equal(fields["element"], ids + 1):
        raise ValueError("支持要素の番号が一致しません")
    for key, value in (("X", "reference_mm"), ("x", "current_mm")):
        if not np.allclose(fields[key], station[value], atol=1e-10, rtol=1e-10):
            raise ValueError("共有点の位置の復元に失敗しました")
    for key in ("J", "axial_MPa", "shear_MPa", "energy_MPa"):
        if not np.isclose(fields[key][own], station[key], atol=1e-8, rtol=1e-8):
            raise ValueError("指定された側の応力と変形の照合に失敗しました")
    if not (fields["J"] > 0).all():
        raise ValueError("共有点で体積比が正ではありません")
    values = []
    for j, k in enumerate(ids):
        a = fields["material_axis"][j]
        F = fields["F"][j]
        lam = np.linalg.svd(F, compute_uv=False)
        if not np.isclose(lam.prod(), fields["J"][j], rtol=1e-10, atol=1e-12):
            raise ValueError("主伸長比と体積比が不一致です")
        stress = fields["stress_MPa"][j]
        u = F @ a
        u = u / norm(u)
        if not np.isclose(norm(np.cross(u, stress @ u)), fields["shear_MPa"][j], atol=1e-10, rtol=1e-10):
            raise ValueError("Cauchy 応力からせん断成分を再現できません")
        values.append(
            dict(
                element=int(k + 1),
                cell=cells[j].tolist(),
                own=j == own,
                axis=a.tolist(),
                F=F.tolist(),
                stretches=lam.tolist(),
                stress_MPa=stress.tolist(),
                **{key: float(fields[key][j]) for key in ("J", "length", "axial_MPa", "shear_MPa", "energy_MPa")},
            )
        )
    pairs = []
    for i, j in combinations(range(len(ids)), 2):
        diff = cells[j] - cells[i]
        if norm(diff, ord=1) != 1:
            continue
        axis = int(np.argmax(diff))
        f = on_face(model, x, axes, ids[i], ids[j], axis, point[None, :])
        delta = values[j]["shear_MPa"] - values[i]["shear_MPa"]
        pair = dict(
            first=values[i]["element"],
            second=values[j]["element"],
            axis=axis,
            shear_change_MPa=delta,
            traction_jump_MPa=float(f["magnitude"][0]),
            normal_change_MPa=float(f["normal"][0]),
            tangential_jump_MPa=float(f["shear"][0]),
            gradient_change=float(f["gradient_change"][0]),
            tangent_error=float(f["tangent_error"][0]),
            quadrature=[],
        )
        for curved, series in enumerate((orders, clustered)):
            for order in series:
                q, w = face_points(axes, cells[i], axis, order, clustered=bool(curved))
                f = on_face(model, x, axes, ids[i], ids[j], axis, q)
                pair["quadrature"].append(
                    dict(mapping="cubic" if curved else "linear", order=order, **integrated(f, w))
                )
        pairs.append(pair)
    return dict(point=point.tolist(), sides=values, faces=pairs)
