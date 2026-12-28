"""支持層の局所体積積分。HEX8 の節点、材料、境界条件を変えずに積分領域だけを二分する。"""

from __future__ import annotations

import hashlib
from copy import copy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from . import junction, volume
from .constitutive import CORNERS


@dataclass(frozen=True)
class Partition:
    element: np.ndarray
    center: np.ndarray
    radius: np.ndarray
    level: int
    ratio: float

    def signature(self):
        h = hashlib.sha256()
        for values, tp in [(self.element, "<i8"), (self.center, "<f8"), (self.radius, "<f8")]:
            h.update(values.astype(tp, copy=False).tobytes())
        count = np.bincount(self.element)
        return dict(
            ratio=self.ratio,
            level=self.level,
            regions=len(self.element),
            refined=int((count > 1).sum()),
            largest=int(count.max()),
            sha256=h.hexdigest(),
        )


def partition(g, seed, ratio, *, others=(), max_depth=36, budget=250000):
    """基準配置と全ての保存点で det(dx/dξ) を調べ、対照条件と反復に共通の区画を作る。"""
    if g.origin or not 0 < ratio < 1:
        raise ValueError("支持層と 0 から 1 の間の細分比が必要です")
    ref = volume.determinants(g.reference)[0]
    configurations = [ref]
    for x in (seed, *others):
        if x.shape != seed.shape or not np.isfinite(x).all():
            raise ValueError("全ての初期値に同一の節点と有限の位置が必要です")
        end = volume.determinants(x[g.cells])[0]
        if volume.bound(ref, end).lower <= 0:
            raise ValueError("初期値が正の体積比を持ちません")
        configurations.append(end)
    ids = np.arange(len(g.cells))
    center, radius = np.zeros((len(ids), 3)), np.ones((len(ids), 3))
    boxes = []
    count = 0
    for _ in range(max_depth + 1):
        if count + len(ids) > budget:
            raise ValueError("体積積分の区画数が上限を超えました")
        values = np.stack(configurations, axis=1)
        large = np.max(values, axis=(2, 3, 4), keepdims=True)
        if not (large > 0).all():
            raise ValueError("積分区画の体積が正ではありません")
        normalized = values / large
        keep = np.min(normalized, axis=(1, 2, 3, 4)) >= ratio
        boxes.append((ids[keep], center[keep], radius[keep]))
        count += int(keep.sum())
        if keep.all():
            break
        # 同一方向に隣り合った係数差を比較し、最も変動の大きい方向だけを二分。
        bad = ~keep
        diffs = [np.max(abs(np.diff(normalized[bad], axis=k)), axis=(1, 2, 3, 4)) for k in (2, 3, 4)]
        axis = np.argmax(diffs, axis=0)
        configurations = [volume._split(a[bad], axis) for a in configurations]
        r = radius[bad].copy()
        rows = np.arange(len(axis))
        r[rows, axis] *= 0.5
        change = np.zeros_like(r)
        change[rows, axis] = r[rows, axis]
        center = (center[bad, None] + np.array([-1, 1])[None, :, None] * change[:, None]).reshape(-1, 3)
        radius = np.repeat(r, 2, axis=0)
        ids = np.repeat(ids[bad], 2)
    else:
        raise ValueError("体積積分の区画の深さが上限を超えました")
    ids, center, radius = (np.concatenate(t) for t in zip(*boxes, strict=True))
    if not np.allclose(np.bincount(ids, weights=radius.prod(axis=1)), 1, rtol=0, atol=1e-13):
        raise ValueError("自然座標の元の積分範囲が保存されません")
    if g.transition is not None or len(configurations) > 2:
        # 共通区画は移行なしで定義しても、移行域のある条件と同じ要素順にする。
        # 移行域より下では線維成分を評価しない。先頭要素と全軸を区画番号へ写す。
        order = np.argsort(ids, kind="stable")
        ids, center, radius = ids[order], center[order], radius[order]
    return Partition(ids, center, radius, len(boxes) - 1, float(ratio))


def integration(g, plan, rule, index):
    """各小領域から親要素へ移す。微分は親の自然座標、積分重みだけに縮尺を含める。"""
    xi, weights = junction.solid_rule(rule)
    radius = plan.radius[index]
    local = plan.center[index, None] + radius[:, None] * xi
    weights = radius.prod(axis=1)[:, None] * weights
    ref = g.reference[plan.element[index]]
    factors = 1 + local[:, :, None] * CORNERS
    derivative = CORNERS * factors[..., [1, 2, 0]] * factors[..., [2, 0, 1]] / 8
    A = (ref - ref[:, :1]).transpose(0, 2, 1)[:, None] @ derivative
    dv = np.linalg.det(A) * weights
    if not np.isfinite(dv).all() or dv.min() <= 0:
        raise ValueError("積分区画の基準配置が不正です")
    return derivative @ np.linalg.inv(A), dv, local, factors.prod(axis=-1) / 8


def interpolate(g, plan, rule, index):
    """検査は小領域の8頂点へ補間してから、通常のHEX8積分と仮想仕事を親要素へ戻す。"""
    centers = plan.center[index]
    radius = plan.radius[index]
    corners = centers[:, None] + radius[:, None] * CORNERS
    R = np.prod(1 + corners[:, :, None] * CORNERS, axis=-1) / 8
    ref = g.reference[plan.element[index]]
    child = R @ (ref - ref[:, :1])
    grad, dv, xi, N = junction.integration(child, rule)
    return (R.swapaxes(1, 2)[:, None] @ grad, dv, centers[:, None] + radius[:, None] * xi, N @ R)


def expanded(model, plan, *, budget=32768):
    """局所の内力・接線の組立専用。区画ごとに同一節点・同一行列成分へ加算する。"""
    from .rim_integration import sample

    main, g = model.blocks
    if g.origin or model.laws[1][2] or len(plan.element) == 0:
        raise ValueError("支持層に限ります")
    ids = plan.element
    height = model.X[model.mount[-1], 2] - model.X[model.mount[0], 2]
    n = len(ids)
    p = g.volume.shape[1]
    step = max(1, budget // p)
    grad = np.empty((n, p, 8, 3))
    weights = np.empty((n, p))
    mix = copy(g.transition)
    extra = None
    if mix is not None:
        if np.any(np.diff(ids) < 0) or tuple(model.laws[1]) != (6.0, 0.3, 0.0):
            raise ValueError("材料移行の要素順か基準物性が不正です")
        mix.first = int(np.searchsorted(ids, mix.first))
        mix.axis = np.ascontiguousarray(mix.axis[ids])
        extra = np.empty_like(weights)
    volumes = np.zeros(len(g.cells))
    for first in range(0, n, step):
        part = slice(first, min(n, first + step))
        grad[part], dv, xi, basis = integration(g, plan, g.rule, part)
        factor, fraction = sample(g, height, model.profile, ids[part], xi, basis)
        if mix is not None:
            factor = mix.support_scale(factor, fraction)
            extra[part] = dv * fraction
        weights[part] = dv * factor
        np.add.at(volumes, ids[part], dv.sum(1))
    if (
        not np.allclose(volumes, g.volume.sum(1), rtol=1e-9, atol=1e-18)
        or not (weights >= 0 if mix and mix.matrix_depth else weights > 0).all()
    ):
        raise ValueError("細分した支持層の基準体積または材料重みが不正です")
    dst = copy(model)
    # 元の幾何に付けた荷重や接触面、自由節点、疎行列の非零パターンをそのまま使う。
    dst.blocks = [
        main,
        SimpleNamespace(
            cells=np.ascontiguousarray(g.cells[ids]),
            axis=np.ascontiguousarray(g.axis[ids]),
            grad=grad,
            transition=mix,
            compression=g.compression,
            distortion=g.distortion,
        ),
    ]
    dst.weights = [model.weights[0], weights]
    if mix is not None:
        if np.any(extra[: mix.first]) or not np.all(extra[mix.first :] >= 0):
            raise ValueError("移行域の体積が不正です")
        dst.mixture_weights = [None, extra[mix.first :]]
    nc = len(main.cells)
    dst.n = nc + n
    indices = model.indices.reshape(nc + len(g.cells), 64)
    dst.indices = np.concatenate((indices[:nc], indices[nc + ids])).ravel()
    return dst


def _octants(ids, center, radius, split):
    counts = np.where(split, 8, 1)
    start = np.repeat(split, counts)
    ids = np.repeat(ids, counts)
    center = np.repeat(center, counts, axis=0)
    radius = np.repeat(radius, counts, axis=0)
    radius[start] *= 0.5
    center[start] += radius[start] * np.tile(CORNERS, (int(split.sum()), 1))
    return ids, center, radius


def refine_rim_edge(g, plan, depth, levels):
    """付着開始面上の幅方向の辺だけを追う。辺の上下両側と全幅で同じ分割段数とする。"""
    depths = np.atleast_1d(np.asarray(depth, float))
    if (
        g.origin
        or type(levels) is not int
        or not 1 <= levels <= 6
        or depths.ndim != 1
        or not len(depths)
        or not np.all((depths > 0) & (depths < 1))
    ):
        raise ValueError("内部の支持層境界と辺の分割段数が必要です")
    rows = g.depth_position(np.arange(g.shape[0] + 1))
    match = np.isclose(depths[:, None], rows, rtol=0, atol=1.0e-13)
    row = np.flatnonzero(match.any(axis=0))
    if not np.all(match.sum(axis=1) == 1) or len(row) != len(depths) or row[0] == 0 or row[-1] == g.shape[0]:
        raise ValueError("支持層内部の異なる層境界を指定してください")
    ids = plan.element
    center = plan.center
    radius = plan.radius
    if (
        np.any(np.diff(ids) < 0)
        or not (radius > 0).all()
        or not (np.abs(center) + radius <= 1).all()
        or not np.array_equal(np.unique(ids), np.arange(len(g.cells)))
    ):
        raise ValueError("辺の分割前の積分区画が不正です")
    # 古い局所座標は −1 ～ 1。幅方向の半径の和が 1 ならこの辺全体を覆う。
    for _ in range(levels):
        k, j, c = g.indices[ids].T
        edge = (c == 0) & (center[:, 0] - radius[:, 0] == -1)
        split = np.zeros(len(ids), bool)
        for k0 in row:
            lower = (k == k0 - 1) & (center[:, 2] + radius[:, 2] == 1)
            upper = (k == k0) & (center[:, 2] - radius[:, 2] == -1)
            for side in (lower, upper):
                at = edge & side
                total = np.bincount(j[at], weights=radius[at, 1], minlength=g.shape[1])
                if not np.all(total == 1.0):
                    raise ValueError("幅方向の全ての辺が必要です")
                # 連続する境界が共有する区画を同じ段で二度分けない。
                split |= at
        if len(ids) + 7 * int(split.sum()) > 250000:
            raise ValueError("体積積分の区画数が上限を超えました")
        ids, center, radius = _octants(ids, center, radius, split)
    if not (np.abs(center) + radius <= 1).all() or not np.allclose(
        np.bincount(ids, weights=radius.prod(1)), 1.0, rtol=0, atol=1.0e-13
    ):
        raise ValueError("辺の細分後に積分区画が要素を満たしません")
    return Partition(ids, center, radius, plan.level + 3 * levels, plan.ratio)


def refine_vertices(plan, elements, corners, levels):
    """指定した親要素の隅に接する区画だけを繰り返し八分する。

    同じ区画に複数の隅が含まれていても一度しか分けない。元と同じ要素順を保つ。
    """
    e = np.asarray(elements)
    q = np.asarray(corners)
    if (
        type(levels) is not int
        or not 1 <= levels <= 10
        or e.ndim != 1
        or not len(e)
        or e.dtype.kind not in "iu"
        or q.shape != (len(e), 3)
        or not np.isin(q, (0, 1)).all()
        or not np.isin(e, plan.element).all()
        or len(np.unique(np.column_stack((e, q)), axis=0)) != len(e)
    ):
        raise ValueError("積分区画を細分する要素番号または頂点の指定が不正です")
    ids = plan.element
    center = plan.center
    radius = plan.radius
    if np.any(np.diff(ids) < 0) or not (radius > 0).all() or not (np.abs(center) + radius <= 1).all():
        raise ValueError("元の積分区画が不正です")
    for _ in range(levels):
        split = np.zeros(len(ids), bool)
        for cell, loc in zip(e, q.astype(float), strict=True):
            sign = 2 * loc - 1
            at = np.flatnonzero((ids == cell) & np.all(center + sign * radius == sign, axis=1))
            if len(at) != 1:
                raise ValueError("親の隅を含む区画が決まりません")
            split[at[0]] = True
        ids, center, radius = _octants(ids, center, radius, split)
    if not (np.abs(center) + radius <= 1).all() or not np.allclose(
        np.bincount(ids, weights=radius.prod(1)), 1, rtol=0, atol=1.0e-13
    ):
        raise ValueError("頂点付近の細分後に積分区画が要素を満たしません")
    return Partition(ids, center, radius, plan.level + 3 * levels, plan.ratio)
