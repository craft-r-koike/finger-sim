"""三重線形 HEX8 内の体積比。積分点・頂点と、要素全域の Bernstein 係数による評価。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .constitutive import CORNERS

_GRID = np.array(list(product((-1.0, 0.0, 1.0), repeat=3)))
_CORNERS = np.array(list(product((0, 1), repeat=3)))
_SAMPLES = np.vstack((_GRID, CORNERS / np.sqrt(3)))
_A = 1 + _SAMPLES[:, None] * CORNERS
_DERIVATIVE = (CORNERS * _A[:, :, [1, 2, 0]] * _A[:, :, [2, 0, 1]] / 8).transpose(1, 0, 2).reshape(8, -1)
# [0,1] の両半分への二次 Bernstein 基底での制限行列
_HALF = np.array([[[1, 0, 0], [0.5, 0.5, 0], [0.25, 0.5, 0.25]], [[0.25, 0.5, 0.25], [0, 0.5, 0.5], [0, 0, 1]]])
_MAP = np.stack((np.kron(_HALF, np.eye(9)), np.kron(np.kron(np.eye(3), _HALF), np.eye(3)), np.kron(np.eye(9), _HALF)))


def _axis(x, y, good, lo):
    # 最小係数を含み、中央の係数が両隣の平均より最も低い方向を二分。
    # 法線一方向にしか変化しない場合に、平らな二方向の区画を増やさない。
    z = x.copy()
    z[good] = y[good] - lo[good, None, None, None] * x[good]
    index = np.argmin(z.reshape(len(z), 27), axis=1)
    flat = z.reshape(len(z), 27)
    i = np.arange(len(z))
    curve = np.full((len(z), 3), -np.inf)
    for d, stride in enumerate((9, 3, 1)):
        mid = index // stride % 3 == 1
        j, k = i[mid], index[mid]
        curve[mid, d] = (flat[j, k - stride] + flat[j, k + stride]) / 2 - flat[j, k]
    if np.any(~np.isfinite(curve.max(axis=1))):
        raise ValueError("再分割する軸を決定できません")
    return curve.argmax(1)


def _split(poly, axis):
    result = np.empty((len(poly), 2, 27))
    for i in range(3):
        m = axis == i
        if m.any():
            result[m] = (poly[m].reshape(-1, 1, 1, 27) @ _MAP[i].transpose(0, 2, 1)).reshape(-1, 2, 27)
    return result.reshape(-1, 3, 3, 3)


def determinants(vertices):
    """要素ごとに自然座標での det(dx/dξ) の 27 係数と、体積積分用 8 点の値を返す。"""
    x = np.asarray(vertices, dtype=float)
    if x.ndim != 3 or x.shape[1:] != (8, 3) or not len(x) or not np.isfinite(x).all():
        raise ValueError("有限な HEX8 の座標が必要です")
    # 平行移動を除いてから微分し、遠い原点を引く丸めの影響を抑える。
    j = ((x - x[:, :1]).transpose(0, 2, 1) @ _DERIVATIVE).reshape(len(x), 3, -1, 3)
    u, v, w = j.transpose(1, 3, 0, 2)
    det = u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0])
    if not np.isfinite(det).all():
        raise ValueError("ヤコビアンの値が不正です")
    a = det[:, :27].reshape(-1, 3, 3, 3).copy()
    # 一方向ずつ 0,1/2,1 での値から二次の Bernstein 係数へ変換する。
    for axis in (1, 2, 3):
        b = np.moveaxis(a, axis, 0)
        b[1] = 2 * b[1] - 0.5 * (b[0] + b[2])
    return a, det[:, 27:]


@dataclass(frozen=True)
class Minimum:
    lower: float
    upper: float
    index: int
    location: np.ndarray
    iterations: int


def bound(reference, current, *, tolerance=1.0e-8, max_depth=60):
    """参照の全係数が正のとき、係数同士の比の最小値は J の下界。上界は実在する点で取る。"""
    x, y = map(lambda v: np.asarray(v, dtype=float), (reference, current))
    if (
        x.shape != y.shape
        or x.ndim != 4
        or x.shape[1:] != (3, 3, 3)
        or not len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not 0 < tolerance < 1
        or max_depth < 0
    ):
        raise ValueError("体積比の検査条件が不正です")
    ids = np.arange(len(x))
    offsets = np.zeros((len(x), 3))
    size = np.ones_like(offsets)
    upper = lower = np.inf
    for depth in range(max_depth + 1):
        X = x[:, ::2, ::2, ::2]
        if np.min(X) <= 0:
            raise ValueError("参照要素のヤコビアンが正ではありません")
        corners = y[:, ::2, ::2, ::2] / X
        elem, corner = divmod(int(np.argmin(corners)), 8)
        if corners.flat[elem * 8 + corner] < upper:
            upper = float(corners.flat[elem * 8 + corner])
            witness = offsets[elem] + _CORNERS[corner] * size[elem]
            element = int(ids[elem])
        good = np.min(x, axis=(1, 2, 3)) > 0
        lo = np.full(len(x), -np.inf)
        lo[good] = np.min(y[good] / x[good], axis=(1, 2, 3))
        refine = (lo < upper - tolerance) | ((lo <= 0) & (upper > 0))
        lower = min(lower, float(np.min(lo[~refine], initial=np.inf)))
        if not refine.any():
            if not np.isfinite([lower, upper]).all() or lower > upper + 1.0e-12:
                raise ValueError("体積比の評価区間が不正です")
            return Minimum(min(lower, upper), upper, element, witness, depth)
        if depth == max_depth or refine.sum() > 16384:
            raise RuntimeError("体積比の上下界が指定精度に達しません")
        x, y = x[refine], y[refine]
        axis = _axis(x, y, good[refine], lo[refine])
        ids = np.repeat(ids[refine], 2)
        offsets = np.repeat(offsets[refine], 2, axis=0)
        size = size[refine]
        i = np.arange(len(axis))
        size[i, axis] *= 0.5
        offsets[2 * i + 1, axis] += size[i, axis]
        size = np.repeat(size, 2, axis=0)
        x, y = _split(x, axis), _split(y, axis)
    raise RuntimeError("体積比の検査を完了できません")
