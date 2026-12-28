"""付着層内の軸方向の面に働くせん断応力を、積分点に限定せず要素ごとに挟む。

各 HEX8 は隣接要素から独立な閉領域とする。節点応力への外挿・平滑化はしない。
上下界は通常の倍精度で評価する。区間演算による丸めの保証は含まない。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import comb

import numpy as np

from . import volume
from .constitutive import gauss_components, response
from .transition import Transition

_CORNERS = np.array(list(product((0, 1), repeat=3)))
_IDS = _CORNERS @ [18, 6, 2]


def _mapping(X):
    """自然座標での導関数、余因子行列、行列式。"""
    M = ((X - X[:, :1]).transpose(0, 2, 1) @ volume._DERIVATIVE).reshape(len(X), 3, -1, 3).transpose(0, 2, 1, 3)[:, :27]
    C = np.cross(M[..., [1, 2, 0], :], M[..., [2, 0, 1], :])
    return M, C, (M[..., 0, :] * C[..., 0, :]).sum(-1)


def controls(X, x):
    """D=det(X,ξ)、d=det(x,ξ)、D F、d F⁻¹ の各成分は各座標で二次以下。"""
    if X.shape != x.shape or X.shape[1:] != (8, 3) or not np.isfinite([X, x]).all() or not len(x):
        raise ValueError("対応する有限な HEX8 座標が必要です")
    A, U, D = _mapping(X)
    B, V, d = _mapping(x)
    N = B @ U.swapaxes(-1, -2)
    R = A @ V.swapaxes(-1, -2)
    coeff = np.concatenate([D[..., None], d[..., None], N.reshape(len(x), 27, 9), R.reshape(len(x), 27, 9)], axis=2)
    z = coeff.reshape(-1, 3, 3, 3, 20)
    for i in (1, 2, 3):
        q = np.moveaxis(z, i, 0)
        q[1] = 2 * q[1] - 0.5 * (q[0] + q[2])
    if not np.isfinite(coeff).all() or np.any(coeff[:, _IDS, :2] <= 0):
        raise ValueError("HEX8 の隅で参照または変形後の体積が非正です")
    return coeff


@lru_cache(maxsize=2)
def _product_map(n):
    """次数 2 と n の Bernstein 基底の積。各軸の二項係数の比を掛ける。"""
    if n not in (2, 4):
        raise ValueError("積の次数が不正です")
    a = np.indices((3, 3, 3)).reshape(3, -1)
    b = np.indices((n + 1,) * 3).reshape(3, -1)
    i, j = np.indices((27, (n + 1) ** 3)).reshape(2, -1)
    index = np.ravel_multi_index(a[:, i] + b[:, j], (n + 3,) * 3)
    w = np.array([[comb(2, r) * comb(n, s) / comb(n + 2, r + s) for s in range(n + 1)] for r in range(3)])
    return i, j, index, w[a[:, i], b[:, j]].prod(axis=0)


def _multiply(a, b, n):
    """Aᵀ b の 3 成分。a は 3×3 行列、b はベクトル。"""
    i, j, index, w = _product_map(n)
    value = (a[:, i].swapaxes(-1, -2) @ b[:, j, :, None])[..., 0] * w[None, :, None]
    return _accumulate(index, value, (n + 3) ** 3)


def _accumulate(index, values, size):
    ids = (np.arange(len(values))[:, None] * size + index).ravel()
    return np.stack([np.bincount(ids, v.ravel()) for v in values.transpose(2, 0, 1)], axis=1).reshape(
        len(values), size, -1
    )


def _geometric(poly, axis):
    """|(Fa)×(FFᵀFa)|/|Fa|² の上界。共通分母は D |Na|²、N=D F、R=d F⁻¹。"""
    D = poly[..., 0]
    N = poly[..., 2:11].reshape(*D.shape, 3, 3)
    R = poly[..., 11:].reshape(*D.shape, 3, 3)
    v = (N @ axis[:, None, :, None])[..., 0]
    u = _multiply(N, v, 2)
    q = _multiply(R, np.cross(axis[:, None, :], u), 4)
    u = (u * axis[:, None, :]).sum(-1)
    i, j, index, w = _product_map(4)
    den = _accumulate(index, (D[:, i] * u[:, j] * w)[..., None], 343)[..., 0]
    result = np.full(len(poly), np.inf)
    ok = (den > 0).all(axis=1)
    result[ok] = (np.linalg.norm(q[ok], axis=2) / den[ok]).max(axis=1)
    return result


@dataclass(frozen=True)
class Envelope:
    lower: float
    upper: float
    element: int
    local: np.ndarray
    level: int
    boxes: int


def _axis(poly, scale, transition=None):
    # 二次の有理係数と材料係数の変化の大きい方向を選ぶ。細長い要素でも
    # 一様な方向を分割し続けない。符号未確定の係数を含む区画も扱う。
    ratio = poly / np.maximum(abs(poly[..., 0:1]), np.max(abs(poly[..., 0:1]), axis=1, keepdims=True) * 1e-12)
    p = ratio.reshape(-1, 3, 3, 3, 20)
    z = scale.reshape(-1, 2, 2, 2) / scale.max(axis=1)[:, None, None, None]
    t = np.zeros_like(z) if transition is None else transition.reshape(z.shape)
    return np.stack(
        [
            np.max(abs(np.diff(p, axis=k)), axis=(1, 2, 3, 4))
            + np.max(abs(np.diff(z, axis=k)), axis=(1, 2, 3))
            + np.max(abs(np.diff(t, axis=k)), axis=(1, 2, 3))
            for k in (1, 2, 3)
        ],
        axis=1,
    ).argmax(axis=1)


def _subdivide(poly, directions):
    out = np.empty((len(poly), 2, 27, 20))
    for i in range(3):
        select = directions == i
        if select.any():
            out[select] = volume._MAP[i] @ poly[select, None]
    return out.reshape(-1, 27, 20)


def _corner(poly, axis, scale, distortion):
    D = poly[:, _IDS, 0]
    if (D <= 0).any() or (poly[:, _IDS, 1] <= 0).any():
        raise ValueError("細分した要素の頂点で体積比が非正です")
    F = poly[:, _IDS, 2:11].reshape(*D.shape, 3, 3) / D[..., None, None]
    # 静水圧は軸の法線成分だけ。実際の体積項を含めた応力も最終点で別に検算する。
    v = (F @ axis[:, None, :, None])[..., 0]
    B = F @ F.swapaxes(-1, -2)
    J = poly[:, _IDS, 1] / D
    shear = np.linalg.norm(np.cross(v, (B @ v[..., None])[..., 0]), axis=-1) / (v * v).sum(-1)
    iso = J ** (-2 / 3)
    return scale / J * (1 + distortion * iso * np.maximum(0, iso * np.trace(B, axis1=-2, axis2=-1) - 3)) * shear


def _coarse(poly, scale, distortion):
    D = poly[..., 0]
    good = (poly[..., :2] > 0).all(axis=(1, 2))
    factor = np.full(len(poly), np.inf)
    trace = factor.copy()
    if good.any():
        J = (poly[good, :, 1] / D[good]).min(axis=1)
        F = poly[good, :, 2:11] / D[good, :, None]
        first = (F * F).sum(-1).max(axis=1)
        iso = J ** (-2 / 3)
        factor[good] = scale[good].max(axis=1) / J * (1 + distortion * iso * np.maximum(0, iso * first - 3))
        trace[good] = first
    # 任意の面のせん断応力は主値の最大差の半分以下。候補の絞り込みにだけ使う。
    return factor, 0.5 * factor * trace


def _norm_limits(controls):
    """有理多項式の点は正の重みのとき係数比の凸包に入る。"""
    lo = np.maximum(0, np.maximum(controls.min(axis=1), -controls.max(axis=1)))
    return (lo * lo).sum(-1), (controls * controls).sum(-1).max(axis=1)


def _factors(mix, J, trace, fiber_square, coefficient, t, distortion):
    """軸 a を法線とする面上のせん断に寄与する B と (Fb)⊗(Fb) の係数。"""
    iso = J ** (-2 / 3)
    shape = 1 + distortion * iso * np.maximum(0, iso * trace - 3)
    first = np.broadcast_to(coefficient * shape, t.shape)
    if mix.matrix_depth:
        first = first * (1 - t) * mix.normalization + (mix.matrix_modulus / 2.6) * t
    second = np.zeros_like(first)
    if mix.fiber_depth:
        # 活性化しない領域で 0 × inf にしない。上限だけが発散した区画は細分する。
        active = t > 0
        q = np.maximum(0, fiber_square[active] - 1)
        with np.errstate(over="ignore"):
            second[active] = 2 * mix.ksi * t[active] * q * q * np.exp(q**3)
    return first / J, second / J


def _combined(poly, axis, other, limits):
    """二つのせん断ベクトルを同じ有理基底の上で合成する。相殺を残す。"""
    D = poly[..., 0]
    N = poly[..., 2:11].reshape(*D.shape, 3, 3)
    R = poly[..., 11:].reshape(*D.shape, 3, 3)
    u = _multiply(N, (N @ axis[:, None, :, None])[..., 0], 2)
    primary = _multiply(R, np.cross(axis[:, None], u), 4)
    term = np.cross(axis, other)[:, None, :] * (u * other[:, None]).sum(-1, keepdims=True)
    fiber = _multiply(R, term, 4)
    i, j, index, w = _product_map(4)
    norm = (u * axis[:, None]).sum(-1)
    den = _accumulate(index, (D[:, i] * norm[:, j] * w)[..., None], 343)[..., 0]
    out = np.full(len(poly), np.inf)
    ok = (den > 0).all(axis=1)
    # 凸なノルムを係数 A,C の矩形の四隅で抑える。
    good = np.zeros(int(ok.sum()))
    for a, c in product((0, 1), (2, 3)):
        v = limits[ok, a, None, None] * primary[ok] + limits[ok, c, None, None] * fiber[ok]
        good = np.maximum(good, (np.linalg.norm(v, axis=-1) / den[ok]).max(1))
    out[ok] = good
    return out


def _mixed(poly, axis, other, scale, distortion, mix, t):
    """端点での実現値と各小領域での係数上下限、せん断の粗い上限。"""
    D = poly[..., 0]
    if (poly[:, _IDS, :2] <= 0).any():
        raise ValueError("細分した要素の頂点で体積比が非正です")
    J = poly[:, _IDS, 1] / D[:, _IDS]
    F = poly[:, _IDS, 2:11].reshape(*J.shape, 3, 3) / D[:, _IDS, None, None]
    m = (F @ axis[:, None, :, None])[..., 0]
    v = (F @ other[:, None, :, None])[..., 0]
    a, c = _factors(mix, J, (F * F).sum((-1, -2)), (v * v).sum(-1), scale, t, distortion)
    traction = a[..., None] * (F @ (F.swapaxes(-1, -2) @ m[..., None]))[..., 0]
    traction += c[..., None] * v * (m * v).sum(-1, keepdims=True)
    sample = np.linalg.norm(np.cross(m, traction), axis=-1) / (m * m).sum(-1)
    if not np.isfinite(sample).all():
        raise ValueError("移行域の頂点でせん断応力が非有限です")
    ok = (poly[..., :2] > 0).all(axis=(1, 2))
    limits = np.full((len(poly), 4), np.inf)
    estimate = np.full(len(poly), np.inf)
    if ok.any():
        J = poly[ok, :, 1] / D[ok]
        P = poly[ok, :, 2:11] / D[ok, :, None]
        I0, I1 = _norm_limits(P)
        Y0, Y1 = _norm_limits((P.reshape(*P.shape[:2], 3, 3) @ other[ok, None, :, None])[..., 0])
        T = np.stack((t[ok].min(1), t[ok].max(1)), axis=1)
        tmp = np.ones_like(T)
        bounds = []
        for j, i, y, s in ((J.max(1), I0, Y0, scale[ok].min(1)), (J.min(1), I1, Y1, scale[ok].max(1))):
            # 各係数は s,I,Y について単調増加、J について単調減少、分率 T について一次。
            bounds.append(_factors(mix, j[:, None], i[:, None], y[:, None] * tmp, s[:, None], T, distortion))
        limits[ok] = np.column_stack(
            (bounds[0][0].min(1), bounds[1][0].max(1), bounds[0][1].min(1), bounds[1][1].max(1))
        )
        estimate[ok] = 0.5 * (limits[ok, 1] * I1 + limits[ok, 3] * Y1)
    return sample, estimate, limits


def _material(g, index, xi, profile, height, *, unblended=False):
    k, r, c = g.indices[index].T
    s = g.position(c[:, None] + xi[..., 0])
    z = g.depth_position(k[:, None] + xi[..., 2])
    u, v = xi[..., 0], xi[..., 1]
    h = ((1 - u) * height[r, c, None] + u * height[r, c + 1, None]) * (1 - v) + (
        (1 - u) * height[r + 1, c, None] + u * height[r + 1, c + 1, None]
    ) * v
    return g.profile_at(profile, s, h, depth=z, unblended=unblended)


def interpolation_caps(g, profile, poly, index, xi, scale, sample, *, directional=False):
    """従来の上界で幅を満たせない小区画に限り、三重一次補間の余りで再検算。"""
    from .rim_interpolation import upper

    k, _, c = g.indices[index].T
    width = None
    if profile in ("proximal", "distal"):
        width = 4 * np.ptp(g.position(c[:, None] + xi[..., 0]), axis=1)
    options = {}
    mix = g.transition
    if mix is not None:
        z = g.depth_position(k[:, None] + xi[..., 2])
        options.update(mix=mix, fibers=mix.axis[index], fraction=mix.at(z), mix_width=np.ptp(z, axis=1) / mix.depth)
    return upper(poly, g.axis[index], scale, g.distortion, sample, ramp_width=width, directional=directional, **options)


def envelope(g, x, E, profile, height, *, tolerance=1e-4, max_depth=72):
    """圧縮則と材料移行を含む支持層での最大値 [MPa]。

    長手方向の分布は単調、比例分布の高さは双一次、厚さ方向の分布は独立な一次関数。
    材料移行域は混合前の基質の倍率と移行分率を別々に評価する。
    """
    if (
        g.origin
        or (
            g.transition is not None
            and (not isinstance(g.transition, Transition) or E != 6.0 or profile != g.transition.profile)
        )
        or not 0 < E < np.inf
        or height.shape != tuple(np.add(g.shape[1:], 1))
        or not 0 < tolerance < 1
        or type(max_depth) is not int
        or max_depth < 0
    ):
        raise ValueError("支持層の形状、材料または精度を確認してください")
    if not np.isfinite(x).all() or x.ndim != 2 or x.shape[1] != 3 or not 0 <= g.cells.min() <= g.cells.max() < len(x):
        raise ValueError("支持層の節点配置が不正です")
    poly = controls(g.reference, x[g.cells])
    index = np.arange(len(poly))
    offset = np.zeros((len(poly), 3))
    size = np.ones_like(offset)
    lower = -np.inf
    upper = 0.0
    boxes = 0
    for level in range(max_depth + 1):
        boxes += len(poly)
        directions = g.axis[index]
        xi = offset[:, None, :] + size[:, None, :] * _CORNERS
        scale = (E / 2.6) * _material(g, index, xi, profile, height, unblended=True)
        mix = g.transition
        if mix is None:
            sample = _corner(poly, directions, scale, g.distortion)
            factor, estimate = _coarse(poly, scale, g.distortion)
        else:
            fraction = mix.at(g.depth_position(g.indices[index, 0, None] + xi[..., 2]))
            fibers = mix.axis[index]
            sample, estimate, limits = _mixed(poly, directions, fibers, scale, g.distortion, mix, fraction)
        i, j = np.unravel_index(sample.argmax(), sample.shape)
        if sample[i, j] > lower:
            lower = float(sample[i, j])
            element = int(index[i])
            location = xi[i, j].copy()
        refine = np.flatnonzero((estimate > lower) & np.isfinite(estimate))
        for start in range(0, len(refine), 64):
            ids = refine[start : start + 64]
            if mix is None:
                cap = factor[ids] * _geometric(poly[ids], directions[ids])
            else:
                cap = _combined(poly[ids], directions[ids], fibers[ids], limits[ids])
            estimate[ids] = np.minimum(estimate[ids], cap)
        if np.isnan(estimate).any() or np.any(estimate + 1e-9 * (1 + sample.max(axis=1)) < sample.max(axis=1)):
            raise ValueError("せん断応力の上界が標本値を下回りました")
        choose = estimate > lower + tolerance
        if level and choose.any() and (level == max_depth or choose.sum() > 16384):
            # 分割数と精度の上限は同じ。J や材料係数の上限を異なる点で取る
            # 過大評価を、八隅を同じ重みで結んだベクトルの評価で補う。
            difficult = np.flatnonzero(choose & np.isfinite(estimate))
            for start in range(0, len(difficult), 256):
                ids = difficult[start : start + 256]
                cap = interpolation_caps(g, profile, poly[ids], index[ids], xi[ids], scale[ids], sample[ids])
                estimate[ids] = np.minimum(estimate[ids], cap)
                small = ids[estimate[ids] > lower + tolerance]
                if len(small):
                    sharp = interpolation_caps(
                        g, profile, poly[small], index[small], xi[small], scale[small], sample[small], directional=True
                    )
                    estimate[small] = np.minimum(estimate[small], sharp)
            choose = estimate > lower + tolerance
        upper = max(upper, float(estimate[~choose].max(initial=0)))
        if not choose.any():
            if not np.isfinite([lower, upper]).all():
                raise ValueError("支持層の応力が有限値になりません")
            check = witness(g, x, E, profile, height, element, location)
            if not np.isclose(check["shear_MPa"], lower, rtol=1e-8, atol=1e-9):
                raise ValueError("要素中の標本と Cauchy 応力の再計算が不一致です")
            return Envelope(lower, max(lower, upper), element, location, level, boxes)
        if level == max_depth or choose.sum() > 16384:
            k = int(estimate.argmax())
            raise RuntimeError(
                "せん断応力の上下界が指定した幅に達しません "
                f"(深さ {level}, 未確定 {choose.sum()}, {lower:.12g}～{estimate[k]:.12g} MPa, "
                f"要素 {index[k]}, 始点 {offset[k].tolist()}, 幅 {size[k].tolist()})"
            )
        poly = poly[choose]
        axes = _axis(poly, scale[choose], None if mix is None else fraction[choose])
        index = np.repeat(index[choose], 2)
        offset = np.repeat(offset[choose], 2, axis=0)
        size = size[choose]
        row = np.arange(len(axes))
        size[row, axes] *= 0.5
        offset[2 * row + 1, axes] += size[row, axes]
        size = np.repeat(size, 2, axis=0)
        poly = _subdivide(poly, axes)
    raise RuntimeError("せん断応力を評価できません")


def witness(g, x, E, profile, height, element, local):
    """要素番号を明示して閉領域内の一点で Cauchy 応力からせん断応力を求める。"""
    from .rim_field import evaluate_cells

    if (
        not 0 <= element < len(g.cells)
        or g.origin
        or (g.transition is not None and (not isinstance(g.transition, Transition) or E != 6))
    ):
        raise ValueError("対象外の要素です")
    idx = np.array([element])
    coord = np.asarray(local, dtype=float).reshape(1, 3)
    X, y, F, _ = evaluate_cells(g.reference[idx], x[g.cells[idx]], coord)
    ratio = _material(g, idx, coord[:, None, :], profile, height)
    axis = g.axis[idx]
    if g.transition is None:
        stress, W = response(F[:, None], axis, E, 0.30, 0.0, g.compression, g.distortion)
        stress *= ratio[..., None, None]
        W *= ratio
    else:
        t = g.transition.at(g.depth_position(g.indices[idx, 0, None] + coord[:, 2, None]))
        stress, W = g.transition.evaluate(F[:, None], g, ratio, idx, t)
    J, length, axial, shear = gauss_components(F[:, None], axis, stress)
    return dict(
        shear_MPa=float(shear[0, 0]),
        axial_MPa=float(axial[0, 0]),
        J=float(J[0, 0]),
        stretch=float(length[0, 0]),
        energy_MPa=float(W[0, 0]),
        element=element + 1,
        local=coord[0].tolist(),
        reference_mm=X[0].tolist(),
        current_mm=y[0].tolist(),
    )
