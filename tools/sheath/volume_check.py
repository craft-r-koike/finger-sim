"""移動する HEX8 の体積写像を、保存点間も含めて評価する。"""

import numpy as np


def bernstein(elements):
    """HEX8 体積写像の行列式を次数2×2×2の Bernstein 基底で表す。"""
    n = len(elements)
    nodes = elements[:, [0, 1, 3, 2, 4, 5, 7, 6]].reshape(n, 2, 2, 2, 3)

    def interp(a):
        t = np.empty((3, 3, n, 3))
        t[::2, ::2] = a.reshape(n, 2, 2, 3).transpose(1, 2, 0, 3)
        t[1, ::2] = t[::2, ::2].mean(0)
        t[:, 1] = t[:, ::2].mean(1)
        return t

    dx, dy, dz = [interp(np.diff(nodes, axis=k)) for k in (3, 2, 1)]
    vals = np.einsum("...i,...i->...", np.cross(dx[:, :, None], dy[:, None, :]), dz[None, :, :])
    for axis in (0, 1, 2):
        v = vals.swapaxes(0, axis)
        v[1] = 2 * v[1] - 0.5 * (v[0] + v[2])
    return vals


def interval_bound(e0, e1, depth=0):
    """線形に移動する HEX8 の体積写像。時間方向は3次。"""
    s0, s3 = bernstein(e0), bernstein(e1)
    f, g = bernstein((2 * e0 + e1) / 3), bernstein((e0 + 2 * e1) / 3)
    a = 27 * f - 8 * s0 - s3
    b = 27 * g - s0 - 8 * s3
    vals = np.stack([s0, (2 * a - b) / 18, (2 * b - a) / 18, s3])
    bound = vals.min((0, 1, 2, 3))
    # 負の係数は不確定。該当する要素を分割して下界を更新。
    uncertain = bound <= 0
    if uncertain.any():
        bound[uncertain] = refine_bound(vals[..., uncertain], depth)
    return bound


def refine_bound(vals, depth=0):
    lower = vals.min((0, 1, 2, 3))
    possible = (lower <= 0) & (vals[::3, ::2, ::2, ::2].min((0, 1, 2, 3)) > 0)
    if depth >= 20 or not possible.any():
        return lower
    dim = depth % 4
    v = vals[..., possible].swapaxes(0, dim)
    left, right = [v[0]], [v[-1]]
    while len(v) > 1:
        v = 0.5 * (v[:-1] + v[1:])
        left.append(v[0])
        right.append(v[-1])
    children = np.concatenate((np.stack(left), np.stack(right[::-1])), axis=-1).swapaxes(0, dim)
    lower[possible] = refine_bound(children, depth + 1).reshape(2, -1).min(0)
    return lower
