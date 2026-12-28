"""中央索停止部の局所変形を節点座標から調べる。判定には補間前の幾何を用いる。"""

from __future__ import annotations

from itertools import product

import numpy as np

from ..contact_metrics import _volume_rule
from ..solid import Solid
from .constitutive import response

# grid の添字は厚さ・幅・長手。補間・局所座標の成分は長手 r、幅 s、厚さ t。
CORNERS = np.array(list(product((0, 1), repeat=3)))[:, ::-1]


def bases(cell, point):
    """単位立方体の三重線形写像の共変基底を列に並べる。"""
    values = np.where(CORNERS, point, 1 - np.asarray(point))
    derivatives = np.column_stack([(2 * CORNERS[:, i] - 1) * values[:, i - 1] * values[:, i - 2] for i in range(3)])
    return cell.reshape(*cell.shape[:-4], 8, 3).swapaxes(-2, -1) @ derivatives


def natural_strains(reference, current, point):
    """FEBio 4.13 の CollocationStrainsANS と EvaluateANS の共変成分を独立に計算。"""

    def strain(u, v, w=0.5):
        a = bases(reference, (u, v, w))
        b = bases(current, (u, v, w))
        return (b.swapaxes(-2, -1) @ b - a.swapaxes(-2, -1) @ a) / 2

    r, s, t = point
    e = strain(r, s, t)
    normal = e.copy()
    normal[..., 2, 2] = sum(
        (r if i else 1 - r) * (s if j else 1 - s) * strain(i, j)[..., 2, 2] for i, j in product((0, 1), repeat=2)
    )
    ans = normal.copy()
    ans[..., 2, 0] = ans[..., 0, 2] = (1 - s) * strain(0.5, 0)[..., 0, 2] + s * strain(0.5, 1)[..., 0, 2]
    ans[..., 2, 1] = ans[..., 1, 2] = (1 - r) * strain(0, 0.5)[..., 1, 2] + r * strain(1, 0.5)[..., 1, 2]
    return e, normal, ans


def assumed_strain(reference, current, point):
    """厚さ成分だけ、次いで横せん断成分も置換したときの C の行列式を比較。

    EAS の追加ひずみや非線形平衡を復元した値ではない。
    """
    G = bases(reference, point)
    inv = np.linalg.inv(G)
    lengths = np.linalg.norm(G, axis=0)
    e, normal, ans = natural_strains(reference, current, point)

    def equivalent_j(E):
        C = np.eye(3) + 2 * inv.T @ E @ inv
        if np.linalg.eigvalsh(C).min() <= 0:
            return None
        return float(np.sqrt(np.linalg.det(C)))

    return dict(
        J_raw=float(np.linalg.det(bases(current, point) @ inv)),
        J_normal=equivalent_j(normal),
        J_ans=equivalent_j(ans),
        E13_raw=float(e[0, 2] / (lengths[0] * lengths[2])),
        E13_ans=float(ans[0, 2] / (lengths[0] * lengths[2])),
        E23_raw=float(e[1, 2] / (lengths[1] * lengths[2])),
        E23_ans=float(ans[1, 2] / (lengths[1] * lengths[2])),
    )


def shell_energy(grid, constants, *, ans, normal_only=False):
    """節点変形、厚さ伸びだけ置換、ANS で同じ構成則の基準体積積分をやり直す。"""
    if grid.shape[1] != 2:
        raise ValueError("シェルの表裏が必要です")
    if normal_only and ans:
        raise ValueError("厚さ伸びだけの置換と ANS は同時に指定できません")
    nt = len(grid)
    nodes = np.stack([grid[:, k, j : j + grid.shape[2] - 1, i : i + grid.shape[3] - 1] for i, j, k in CORNERS], axis=3)
    x = nodes.reshape(nt, -1, 2, 2, 2, 3)
    # local 1,2 は上面節点を結ぶ参照方向。
    line = x[0, :, 1, 0, 1] - x[0, :, 1, 0, 0]
    axis = line / np.linalg.norm(line, axis=-1, keepdims=True)
    W = np.zeros(nt)
    for point in product((0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)), repeat=3):
        G = bases(x[0], point)
        inv = np.linalg.inv(G)
        if ans or normal_only:
            E = natural_strains(x[0], x, point)[2 if ans else 1]
            C = np.eye(3) + 2 * inv.swapaxes(-2, -1) @ E @ inv
            # F の回転は W に影響しない。F^T F = C を満たす上三角行列を使う。
            F = np.linalg.cholesky(C).swapaxes(-2, -1)
        else:
            F = bases(x, point) @ inv
        _, energy = response(F.swapaxes(0, 1), axis, *constants)
        W += (np.linalg.det(G) / 8) @ energy
    return W


def energy_path(initial, start, end, constants):
    """同じ両端変位で 2 平衡解を線形に結ぶ仮想変形。中間は平衡解として扱わない。"""
    if initial.shape != start.shape or start.shape != end.shape or initial.ndim != 4:
        raise ValueError("シェル格子の形状が異なります")
    if not np.array_equal(start[:, :, [0, -1]], end[:, :, [0, -1]]):
        raise ValueError("両端変位が異なります")
    alpha = np.unique(np.r_[np.linspace(0, 1, 21), -0.005, -0.0025, 0.0025, 0.005, 0.995, 0.9975, 1.0025, 1.005])
    grid = np.concatenate([initial[None], start + alpha[:, None, None, None, None] * (end - start)])
    states = list(minimum_states(grid))[1:]
    if any(s["J_raw"] <= 0 for s in states):
        raise ValueError("仮想変形で要素反転")
    direct = shell_energy(grid, constants, ans=False)[1:]
    normal = shell_energy(grid, constants, ans=False, normal_only=True)[1:]
    ans = shell_energy(grid, constants, ans=True)[1:]
    if not np.isfinite([direct, normal, ans]).all():
        raise ValueError("仮想変形のエネルギーが有限ではありません")
    for i, scale in enumerate(alpha):
        yield dict(
            alpha=scale,
            direct_N_mm=direct[i],
            normal_only_N_mm=normal[i],
            ans_N_mm=ans[i],
            **states[i],
        )


def minimum_states(grid):
    """保存状態ごとの全層・全要素・全積分点での最小体積比、位置と同じ点の補間差。"""
    nt = len(grid)
    values = np.full(nt, np.inf)
    locations = np.empty((nt, 4), dtype=int)
    points = np.empty((nt, 3))
    for k, layer in enumerate(Solid(grid, None).layers):
        for j, (t, r, s, vol) in enumerate(_volume_rule(layer)):
            ratio = vol / vol[0]
            row, col = np.unravel_index(ratio.reshape(nt, -1).argmin(1), ratio.shape[1:])
            y = ratio[np.arange(nt), row, col]
            take = y < values
            values[take] = y[take]
            locations[take, :2] = (k, j)
            locations[take, 2:] = np.column_stack((row[take], col[take]))
            points[take] = (r, s, t)
    if not np.isfinite(values).all():
        raise ValueError("中央索の体積比が有限ではありません")
    for i, ((k, j, row, col), point) in enumerate(zip(locations, points, strict=True)):
        cell = grid[:, k : k + 2, row : row + 2, col : col + 2]
        measures = assumed_strain(cell[0], cell[i], point)
        if not np.isclose(measures["J_raw"], values[i], rtol=1e-9, atol=1e-11):
            raise ValueError("中央索の体積比の再構成が一致しません")
        yield dict(
            layer=int(k),
            row=int(row),
            column=int(col),
            gp=int(j),
            from_distal=grid.shape[3] - 1 - int(col),
            **measures,
        )


def reactions(sheet, fields):
    """支持から試験片に作用する外力。FEBio の節点反力とは符号が逆。第 2 軸は下面から上面。"""
    ids = sheet.nodes - 1
    top = -fields["reaction forces", 0][:, ids].astype(float)
    if sheet.solid:
        return top
    bottom = -fields["fs shell reactions", 0][:, ids].astype(float)
    return np.concatenate([bottom, top], 1)
