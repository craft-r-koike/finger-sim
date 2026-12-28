"""FDS の両外縁だけに節点を集める。元の HEX8 写像と親のパラメータ一定の荷重を保つ。"""

from __future__ import annotations

import numpy as np

from ..solid import end_weights


def section_operator(knots, count):
    """隣接3点の二次式の勾配を共有する区分三次 Hermite 補間。節点を通し、端は片側勾配。"""
    w = np.asarray(knots, dtype=float)
    if (
        w.ndim != 1
        or len(w) < 3
        or not np.isfinite(w).all()
        or not np.all(np.diff(w) > 0)
        or type(count) is not int
        or count not in (2, 4, 8, 16, 32)
    ):
        raise ValueError("増加する断面座標と2〜32の二倍刻みの分割数が必要です")
    eye = np.eye(len(w))
    slopes = np.gradient(eye, w, axis=0, edge_order=2)
    i = np.arange((len(w) - 1) * count) // count
    t = (np.arange(len(i)) % count)[:, None] / count
    h = (w[i + 1] - w[i])[:, None]
    f = t * t * (3 - 2 * t)
    op = (1 - f) * eye[i] + f * eye[i + 1] + h * t * (1 - t) * ((1 - t) * slopes[i] - t * slopes[i + 1])
    op = np.vstack([op, eye[-1]])
    if not np.array_equal(op[::count], eye) or not np.allclose(op.sum(1), 1, rtol=0, atol=2e-14):
        raise ValueError("断面補間で元の節点または並進が保たれていません")
    return op


def curved_section(field, op):
    """全厚と全長で同じ幅補間を使う。端面の規定運動と予測値も同じ補間。"""
    x = np.asarray(field, float)
    if x.ndim != 4 or x.shape[-1] != 3 or x.shape[1] != op.shape[1] or not np.isfinite(x).all():
        raise ValueError("節点と断面の補間行列が一致しません")
    return np.ascontiguousarray(np.einsum("ij,hjlc->hilc", op, x))


def counts(width, n, outer):
    """外側の親区画だけを端から 1/128、1/64、…、1/2 で区切り、各区間を n 分割。"""
    if width < 2 or outer not in (0, -1) or n not in (2, 4, 8, 16):
        raise ValueError("外縁の向きと 2〜16 の細分倍率が必要です")
    rows = np.full(width, n, dtype=int)
    rows[outer] *= 8
    return rows


def knots(width, n, outer=None):
    """幅方向の親要素を単位にする。outer の指定がないときは両縁の三次分割。"""
    if outer is not None:
        sizes = counts(width, n, outer)
        cuts = np.r_[0.0, 2.0 ** np.arange(-7, 0), np.arange(1, width + 1)]
        left = np.arange(len(cuts) - 1)
        s = np.r_[(cuts[left, None] + np.diff(cuts)[:, None] * np.arange(n) / n).ravel(), float(width)]
        if outer == -1:
            s = width - s[::-1]
        if not np.array_equal(s[np.r_[0, sizes.cumsum()]], np.arange(width + 1)):
            raise ValueError("外縁細分で親の節点が失われました")
        return s
    if width < 2 or n not in (1, 2, 4, 8, 16):
        raise ValueError("両外縁と 2 のべき乗の分割数が必要です")
    s = np.arange(width * n + 1, dtype=float) / n
    s[: n + 1] **= 3
    s[-n - 1 :] = width - s[: n + 1][::-1]
    return s


def prolong(x, before, after):
    """両格子に同じ三次の配置を使い、挟む節点間では直線で内挿する。"""
    if before > after or x.ndim != 4 or x.shape[-1] != 3 or before < 1 or (x.shape[1] - 1) % before:
        raise ValueError("FDS 幅方向の細分倍率か格子が不正です")
    width = (x.shape[1] - 1) // before
    old, new = knots(width, before), knots(width, after)
    step = after // before
    if not np.array_equal(new[::step], old):
        raise ValueError("FDS の親格子の位置が変化しました")
    i = np.arange(len(new) - 1) // step
    t = ((new[:-1] - old[i]) / (old[i + 1] - old[i]))[None, :, None, None]
    result = np.empty((x.shape[0], len(new), *x.shape[2:]), dtype=float)
    result[:, :-1] = (1 - t) * x[:, i] + t * x[:, i + 1]
    result[:, ::step] = x
    return result


def refine_outer(x, n, outer):
    """親の三重線形写像を保存し、接触側の外縁から二倍ずつ間隔を広げる。"""
    if x.ndim != 4 or x.shape[-1] != 3:
        raise ValueError("節点格子が不正です")
    s = knots(x.shape[1] - 1, n, outer)
    i = np.minimum(s.astype(int), x.shape[1] - 2)
    t = (s - i)[None, :, None, None]
    return (1 - t) * x[:, i] + t * x[:, i + 1]


def uniform_nodes(width, n, outer):
    """材料標点と接線評価に、等間隔細分と同じ位置の節点だけを返す。"""
    s = knots(width, n, outer)
    pos = np.arange(width * n + 1) / n
    j = np.searchsorted(s, pos)
    if not np.array_equal(s[j], pos):
        raise ValueError("対応する等間隔の材料標点がありません")
    return j


def weights(layers, width, n, outer=None):
    """幅の区間長で端面の二次元形状関数を積分。親の線形変位に対する仮想仕事も保存。"""
    s = knots(width, n, outer)
    h = np.diff(s)
    wx = (np.r_[h, 0.0] + np.r_[0.0, h]) / (2 * width)
    wt = end_weights(layers, 1).sum(axis=1)
    load = np.outer(wt, wx)
    # 子から親へ整合節点力を戻す。合力の一致だけでは曲げを区別できない。
    parent = np.arange(width + 1)
    P = np.maximum(0, 1 - np.abs(s[:, None] - parent[None]))
    if not np.allclose(load @ P, end_weights(layers, width), atol=2e-15, rtol=2e-15):
        raise ValueError("親の形状関数への端面荷重の配分が一致しません")
    return load


def side(name):
    """各枝の幅パラメータのうち、FDP との接触側にある親区画。"""
    return {"fds_radial": -1, "fds_ulnar": 0}[name]


def registered(x, n, name):
    """接触側を細分。新しい停止点は CT へ登録し、元の材料節点は動かさない。"""
    from .geometry import bones

    outer = side(name)
    y = refine_outer(x, n, outer)
    parent = uniform_nodes(x.shape[1] - 1, n, outer)[::n]
    X, Y, Z = y[-1, :, -1].T
    dz = bones()[1].surface(X, Y, dorsal=False) - 0.065 - Z
    if np.max(abs(dz[parent])) > 1e-8:
        raise ValueError("FDS の元の停止点と中節骨の登録が一致しません")
    dz[parent] = 0
    y[:, :, -1, 2] += dz
    if not np.array_equal(y[:, parent], x):
        raise ArithmeticError("元の節点が変化しました")
    return y


def sample_rows(c, name):
    """分割数を増やしても、幅中央の材料線と断面の接線を測る位置は保つ。"""
    if getattr(c, "fds_edge_factor", 1) > 1 and name in ("fds_radial", "fds_ulnar"):
        return uniform_nodes(6 * 2**c.level, c.fds_edge_factor, side(name))
    return None


def registered_faces(key, side_id, before, after, first, second, level):
    """両面の面番号を照合して、新しい面から元の面への対応を返す。

    FDS の厚さ面のうち FDP に向く側は幅方向の逆順。中節骨に
    向く側は順方向で、橈側と尺側の順に最遠位の 1 列を除いて並ぶ。
    """
    if first not in (1, 2, 4, 8) or second != 2 * first or side_id not in (0, 1):
        raise ValueError("隣接する外縁細分と面の向きが必要です")
    if key == "fdp_a3" or side_id:
        if not np.array_equal(before, after):
            raise ValueError("細分しない相手面が変化しました")
        return np.arange(len(before))
    if key not in ("fds_p2", "fds_radial_fdp", "fds_ulnar_fdp"):
        raise ValueError("FDS の面が必要です")
    bone = key == "fds_p2"
    width = 6 * 2**level
    length = 54 * 2**level - int(bone)
    names = ("fds_radial", "fds_ulnar") if bone else (key.removesuffix("_fdp"),)
    rows = width if first == 1 else (width + 7) * first
    a = before.reshape(len(names), rows, length, 4, 3)
    b = after.reshape(len(names), (width + 7) * second, length, 4, 3)
    parents = np.arange(len(before)).reshape(a.shape[:3])
    index = []
    for i, name in enumerate(names):
        count = counts(width, second, side(name)) if first == 1 else np.full(rows, 2)
        ix = np.r_[0, count.cumsum()]
        # 新設した停止点は CT に登録し直す。親の両端に残した材料点は同じ。
        left, right = (ix[:-1], ix[1:] - 1) if bone else (ix[1:] - 1, ix[:-1])
        if not (
            np.array_equal(a[i, :, :, :2], b[i, left, :, :2]) and np.array_equal(a[i, :, :, 2:], b[i, right, :, 2:])
        ):
            raise ValueError("FDS の元の材料点、面の順序、または停止位置が一致しません")
        index.append(np.repeat(parents[i], count, axis=0))
    return np.concatenate(index).ravel()
