"""主面・相手面の運動、追加節点と集計範囲による P95 の変化を同じ面要素で調べる。"""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations

import numpy as np


@lru_cache(maxsize=5)
def _order_steps(n):
    # 最上位ビットが最初の軸。各列は指定した要因の交換直後の状態。
    order = np.array(list(permutations(range(n))), dtype=int)
    bits = 1 << np.arange(n - 1, -1, -1)
    after = np.take_along_axis(np.cumsum(bits[order], axis=1), np.argsort(order, axis=1), axis=1)
    return after - bits, after


def path_statistics(cube, labels, *, allowed=None, unit="_MPa"):
    """全順序と、区間中の全頂点が条件を満たす順序の統計。

    圧力が未定義の頂点が一つでもあればどちらの平均も返さない。
    制限付きの値は順序選択への感度で、全順序平均とは区別する。
    """
    values = np.asarray(cube, float)
    n = len(labels)
    if n not in (2, 3, 4, 5, 6) or values.shape != (2,) * n or len(set(labels)) != n or np.isinf(values).any():
        raise ValueError("比較の全組合せが必要です")
    mask = np.ones(values.shape, bool) if allowed is None else np.asarray(allowed)
    if mask.dtype != bool or mask.shape != values.shape:
        raise ValueError("順序を調べる組合せの範囲が不正です")
    i, j = _order_steps(n)
    v = values.ravel()
    ok = mask.ravel()
    present = np.isfinite(v)
    complete = present[0] & present[j].all(1)
    keep = complete & ok[0] & ok[j].all(1)
    out = dict(total=len(i), available=int(complete.sum()), admissible=int(keep.sum()), all_terms={}, limited_terms={})
    if not present.all():
        return out
    paths = v[j] - v[i]
    if not np.allclose(paths.sum(axis=1), v[-1] - v[0], atol=1e-11, rtol=1e-11):
        raise ArithmeticError("効果の内訳を復元できません")

    def terms(arr):
        return {
            s + suffix: fn(data)
            for s, data in zip(labels, arr.T, strict=True)
            for suffix, fn in ((unit, np.mean), ("_min" + unit, np.min), ("_max" + unit, np.max))
        }

    out["all_terms"] = terms(paths)
    if keep.any():
        out["limited_terms"] = terms(paths[keep])
    return out


def path_terms(cube, labels, *, unit="_MPa"):
    """全順序の差分。途中で非接触になる場合には寄与を定めない。"""
    return path_statistics(cube, labels, unit=unit)["all_terms"]


def split_motion(points, coarse, common, fine):
    """同じ細格子の面番号を使い、共有節点の変化と中間節点の残差を組み合わせる。"""
    ids = np.asarray(points)
    a, b, c = (np.asarray(p, float) for p in (coarse, common, fine))
    if (
        ids.ndim != 2
        or ids.shape[1] not in (3, 4)
        or not ids.size
        or ids.dtype.kind not in "iu"
        or a.ndim != 2
        or a.shape[1] != 3
        or not 0 <= ids.min()
        or not ids.max() < len(a)
        or a.shape != b.shape
        or a.shape != c.shape
        or not all(np.isfinite(q).all() for q in (a, b, c))
    ):
        raise ValueError("節点の順序または座標が不正です")
    base = a[ids]
    shared = b[ids]
    full = c[ids]
    delta = full - shared

    def cross(x):
        edges = np.roll(x, -1, axis=1) - x
        return np.cross(edges, -np.roll(edges, 1, axis=1))

    unit = cross(base).mean(1)
    options = {(0, 0): base, (1, 0): shared, (0, 1): base + delta, (1, 1): full}
    if any(np.any(np.einsum("ijk,ik->ij", cross(x), unit) <= 0) for x in options.values()):
        raise ValueError("入れ替えた面の角で向きが反転しました")
    return options


def parent_faces(base_shape, factors):
    """面積と力を同じ親面へ戻す。離れた二本の浅指屈筋腱も行順で区別する。"""
    if (
        len(base_shape) != 2
        or len(factors) != 2
        or any(type(x) not in (int, np.int64, np.int32) or x < 1 for x in (*base_shape, *factors))
    ):
        raise ValueError("面の区画数または細分倍率が不正です")
    return (
        np.arange(np.prod(base_shape)).reshape(base_shape).repeat(factors[0], axis=0).repeat(factors[1], axis=1).ravel()
    )


def summarize(p_values, p0, p1):
    """先に同じ形で再積分し、再集計と運動の順序依存性を併記する。"""
    if np.shape(p_values) != (2, 2, 2, 2):
        raise ValueError("接触面の全組合せが必要です")
    q = np.asarray(p_values, float)
    aligned = q[(0, 1), (0, 1)]
    terms = path_terms(aligned, ("common", "detail", "grouping"))
    out = {"aligned_defined": bool(terms), "crossed_defined": False}
    if not terms or p0 is None or p1 is None:
        return out
    if not np.isfinite([p0, p1]).all() or not np.isclose(p1, q.flat[-1], rtol=1e-8, atol=1e-9):
        raise ValueError("細分後の P95 と再積分値が一致しません")
    separate = path_terms(q, ("primary", "secondary", "separate_detail", "separate_grouping"))
    out.update(terms)
    out.update(separate)
    out.update(
        crossed_defined=bool(separate),
        partition_MPa=q.flat[0] - p0,
        extra_MPa=p1 - q.flat[-1],
        difference_MPa=p1 - p0,
        coupling_MPa=q[1, 1, 0, 0] - q[0, 1, 0, 0] - q[1, 0, 0, 0] + q[0, 0, 0, 0]
        if np.isfinite(q[:, :, 0, 0]).all()
        else None,
    )
    return out


# bit 0,1,2 は A3、FDP、FDS の両枝の順。解放する層の比較にも同じ 3 軸の演算を使う。
dimensions = {
    "width": ("a3_c", "fdp_w", "fds_w"),
    "thickness": ("a3_t", "fdp_t", "fds_t"),
    "length": ("a3_l", "fdp_l", "fds_l"),
}


def effects(values, *, names=("a3_side", "inside", "fds_side")):
    """2〜4条件を変更する全順序で平均した限界差と各差の範囲。圧力が未定義なら補わない。"""
    a = np.asarray(values, dtype=float)
    n = len(names)
    if n not in (2, 3, 4) or a.shape != (2**n,) or np.isinf(a).any():
        raise ValueError("全4条件、全8条件または全16条件を指定してください")
    size = len(a)
    if not np.isfinite(a).all():
        return {}
    # 各部分集合の効果から真部分集合の項を余さず差し引く。
    delta = a.copy()
    if (
        len(
            {label + suffix for label in names for suffix in ("", "_min", "_max")}
            | {f"term{k}" for k in range(1, size)}
        )
        != 3 * n + size - 1
    ):
        raise ValueError("異なる条件の名前を指定してください")
    # 最下位ビットを第一軸に対応させる。
    result = path_terms(a.reshape((2,) * n, order="F"), names, unit="")
    for k in range(n):
        active = np.arange(size) & (1 << k) != 0
        delta[active] -= delta[~active]
    for i, name in enumerate(names):
        b = 1 << i
        mean = result[name]
        shared = sum(delta[j] / j.bit_count() for j in range(1, size) if j & b)
        if abs(mean - shared) > 1e-11 * max(1.0, abs(a).max()):
            raise ValueError("順序平均と交互作用の等分配が一致しません")
    for j in range(1, size):
        result[f"term{j}"] = delta[j]
    if not np.isclose(sum(result[k] for k in names), a[-1] - a[0], atol=1e-11, rtol=1e-11):
        raise ValueError("各条件の寄与の和が全体の差と一致しません")
    return result


def joint_effects(y, name, *, names=("a3", "fdp", "fds")):
    """全体の差と、単独での差の和からのずれ。接触が未定義の姿勢はそのまま残す。"""
    y = np.asarray(y, float)
    n = len(names)
    if (
        n not in (2, 3, 4)
        or y.shape != (2**n,)
        or np.isinf(y).any()
        or np.isnan(y).any()
        and not name.endswith("_p95_MPa")
    ):
        raise ValueError("全組織の組合せで同じ観測量を照合してください")
    out = {f"case{i}": v if np.isfinite(v) else None for i, v in enumerate(y)}
    out["available"] = int(np.isfinite(y).sum())
    if np.isfinite(y[[0, -1]]).all():
        out["difference"] = y[-1] - y[0]
    if out["available"] == len(y):
        terms = effects(y, names=names)
        independent = sum(y[1 << i] - y[0] for i in range(n))
        interaction = sum(terms[f"term{i}"] for i in range(1, len(y)) if i.bit_count() > 1)
        if not np.isclose(independent + interaction, out["difference"], atol=1e-11, rtol=1e-11):
            raise ValueError("単独の効果と交互作用が一致しません")
        out.update(terms, independent=independent, interaction=interaction)
    return out
