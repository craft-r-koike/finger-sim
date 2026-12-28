"""付着部の小領域のせん断応力を、共通の三重一次補間と誤差で囲む。

各スカラーの八隅の値を同じ非負の重み（和 1）で平均する。実際の値と
その平均との差の上界を、変形勾配・材料則からせん断ベクトルまで伝える。
応力の場所ごとの相殺を保つための補助上界。丸めは通常の倍精度。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product

import numpy as np

_CORNERS = np.array(list(product((0, 1), repeat=3)))
_GRID = np.array(list(product((0, 0.5, 1), repeat=3)))
# 同じ自然座標の辺を各方向4組ずつ並べる。
_PAIRS = np.array([np.moveaxis(np.arange(8).reshape(2, 2, 2), k, 0).reshape(2, 4) for k in range(3)])
# 一次の Bernstein 多項式を二次へ次数上げ。各軸の中間係数は両端の平均。
_ELEVATE = np.where(_CORNERS[None], _GRID[:, None], 1 - _GRID[:, None]).prod(-1)


@dataclass(frozen=True)
class Field:
    """八隅のスカラー値と、その補間からの最大偏差。各行が一つの小領域。"""

    values: np.ndarray
    error: np.ndarray

    # 方向別では領域の座標 t_i ごとに error_i × t_i(1-t_i) を足す。
    # 一様上限（既存方式）のときだけ係数を先に 1/4 倍する。
    def column(self, a):
        return a[:, None] if self.error.ndim == 2 and np.ndim(a) else a

    @property
    def maximum(self):
        return self.error.sum(1) * 0.25 if self.error.ndim == 2 else self.error

    @property
    def norm(self):
        return self.column(np.abs(self.values).max(axis=1))

    @property
    def spread(self):
        if self.error.ndim == 1:
            return np.ptp(self.values, axis=1)
        pair = self.values[:, _PAIRS]
        return np.abs(pair[:, :, 0] - pair[:, :, 1]).max(2)

    def covariance(self, other):
        # 独立な三つの二値座標を一つずつ条件付ける。各共分散は
        # t_i(1-t_i) と、その方向に平行な辺での最大変化の積以下。
        return self.spread * other.spread * (0.25 if self.error.ndim == 1 else 1.0)

    def scale(self, c):
        return Field(self.values * np.asarray(c)[..., None], self.error * self.column(np.abs(c)))

    def shift(self, c):
        return Field(self.values + c, self.error)

    def __add__(self, other):
        return Field(self.values + other.values, self.error + other.error)

    def __sub__(self, other):
        return Field(self.values - other.values, self.error + other.error)

    def __mul__(self, other):
        # 重み付き平均の積と、積の平均の差は共分散。各標準偏差は値域の半分以下。
        r = self.error * (other.norm + other.column(other.maximum)) + self.norm * other.error + self.covariance(other)
        return Field(self.values * other.values, r)

    def divide(self, other, minimum=None):
        # q=f/g とすると g(x)(q(x)−平均q) = f(x)−平均f
        #   + 共分散(g,q) + (平均g−g(x))平均q。
        if minimum is None:
            minimum = other.values.min(1) - other.maximum
        values = self.values / other.values
        quotient = Field(values, self.error)
        r = self.error + other.error * quotient.norm + other.covariance(quotient)
        den = self.column(minimum)
        return Field(values, np.where(den > 0, r / den, np.inf))

    def positive(self):
        # 正部で折れる場合の補間誤差。両端を結ぶ線と正部の最大差はゼロで取る。
        a = np.maximum(-self.values.min(1), 0)
        b = np.maximum(self.values.max(1), 0)
        r = np.divide(a * b, a + b, out=np.zeros_like(a), where=a + b > 0)
        if self.error.ndim == 2:
            # 折れ点を跨ぐとき、正部の Jensen 差は独立な二標本の差の絶対値の
            # 期待値の半分以下。各軸が異なる確率は 2 t_i(1-t_i)。
            r = self.spread * ((a > 0) & (b > 0))[:, None]
        return Field(self.values.clip(min=0), self.error + r)

    def isotropic(self):
        # h(J)=J^(-2/3)。合成による増分は max|h'| r、補間による増分は
        # max|h''| × 分散 / 2。J の正の下限が得られない行には上界を与えない。
        lo = self.column(self.values.min(1) - self.maximum)
        r = 2 / 3 * lo ** (-5 / 3) * self.error + 10 / 9 * lo ** (-8 / 3) * self.covariance(self) / 2
        return Field(self.values ** (-2 / 3), np.where(lo > 0, r, np.inf))

    def exp(self):
        r = self.column(np.exp(self.values.max(1) + self.maximum)) * (self.error + self.covariance(self) / 2)
        return Field(np.exp(self.values), r)


def _dot(a, b):
    terms = [x * y for x, y in zip(a, b, strict=True)]
    return sum(terms[1:], terms[0])


def _apply(matrix, axis):
    return [row[0].scale(axis[:, 0]) + row[1].scale(axis[:, 1]) + row[2].scale(axis[:, 2]) for row in matrix]


def geometry(poly, *, directional=False):
    """D、d、DF の係数と、八隅を結んだ一次式の係数の差による包絡。"""
    values = poly[:, _CORNERS @ [18, 6, 2], :11]
    if directional:
        # 二次 Bernstein 式と端点の線形補間の差は −Δ²c t(1−t)。
        # 他の座標の基底は非負で総和1。各軸の差の最大値を個別に取る。
        blocks = poly[:, :, :11].reshape(-1, 3, 3, 3, 11)
        err = np.stack([np.abs(np.diff(blocks, n=2, axis=k)).max((1, 2, 3)) for k in (1, 2, 3)], axis=2)
    else:
        err = np.abs(poly[:, :, :11] - _ELEVATE @ values).max(1)
    cells = [Field(values[:, :, i], err[:, i]) for i in range(11)]
    lo = poly[:, :, 0].min(1)
    J, *F = [f.divide(cells[0], lo) for f in cells[1:]]
    return J, [F[0:3], F[3:6], F[6:9]]


def ramp(values, width, *, profile=False, directional=False):
    """両端で一定になる三次曲線の補間誤差。width は遷移幅を 1 とした区間長。"""
    # u²(3−2u) を [0,1] で切った関数の一階導関数は Lipschitz 定数 6。
    # 跨ぐ区間でも一次補間誤差は 6 w²/8 以内。材料では 0.2+0.8r を
    # 全体積で規格化し厚さに一次の係数を掛ける。厚さ両端で別々に抑える。
    scale = 4 * values.max(1) if profile else 1.0
    if directional:
        error = np.zeros((len(values), 3))
        error[:, 0 if profile else 2] = 3 * scale * width**2
        return Field(values, error)
    return Field(values, np.minimum(np.ptp(values, axis=1), scale * 0.75 * width**2))


def shear_components(poly, axis, scale, distortion, *, mix=None, fraction=None, fibers=None):
    """せん断ベクトル m×σm/|m|² の三成分。m=Fa、体積応力は外積で消える。"""
    J, F = geometry(poly, directional=scale.error.ndim == 2)
    m = _apply(F, axis)
    ftm = [_dot(col, m) for col in zip(*F, strict=True)]
    Bm = [_dot(row, ftm) for row in F]
    modulus = scale
    if distortion:
        flat = [t for row in F for t in row]
        iso = J.isotropic()
        # 正部は実装の材料則と同じ。等容不変量の丸めによる負値もここで処理する。
        excess = (iso * _dot(flat, flat)).shift(-3).positive()
        modulus = modulus * (iso * excess).scale(distortion).shift(1)
    if mix is not None and mix.matrix_depth:
        modulus = modulus.scale(mix.normalization) * fraction.scale(-1).shift(1) + fraction.scale(
            mix.matrix_modulus / 2.6
        )
    traction = [modulus * v for v in Bm]
    if mix is not None and mix.fiber_depth:
        v = _apply(F, fibers)
        q = _dot(v, v).shift(-1).positive()
        q2 = q * q
        factor = fraction.scale(2 * mix.ksi) * q2 * (q2 * q).exp() * _dot(m, v)
        traction = [a + factor * b for a, b in zip(traction, v, strict=True)]
    den = _dot(m, m) * J
    return [(m[i] * traction[j] - m[j] * traction[i]).divide(den) for i, j in ((1, 2), (2, 0), (0, 1))]


def axis_cap(values, error):
    """各軸に平行な辺で一次補間と誤差の二次式を同時に最大化する。

    他の二方向の重みは共通なので、辺ごとに別の t を選んでも上界。
    三方向を消去する六通りの順序のうち最小の上界を使う。
    """
    grid = values.reshape(-1, 2, 2, 2)
    best = np.full(len(grid), np.inf)
    for order in permutations(range(3)):
        z = grid.transpose(0, *(1 + k for k in order)).reshape(len(grid), 8)
        for k in order:
            a, b = np.split(z, 2, axis=1)
            c = error[:, k, None]
            # max_t ((1-t)a+tb+ct(1-t)) = max(a,b)+(c−|a−b|)_+²/(4c)
            r = np.maximum(0.0, c - np.abs(b - a))
            z = np.maximum(a, b) + 0.25 * r * np.divide(r, c, out=np.zeros_like(r), where=c > 0)
        best = np.minimum(best, z[:, 0])
    return best


def upper(
    poly,
    axis,
    scale,
    distortion,
    sample,
    *,
    mix=None,
    fraction=None,
    fibers=None,
    ramp_width=None,
    mix_width=None,
    directional=False,
):
    """全域のノルムは八隅の最大ノルムと偏差ベクトルの長さの和以下。"""
    if ramp_width is not None:
        factor = ramp(scale, ramp_width, profile=True, directional=directional)
    else:
        factor = Field(scale, np.zeros((len(poly), 3) if directional else len(poly)))
    t = None if mix is None else ramp(fraction, mix_width, directional=directional)
    # 中間値が非有限または正の分母を保証できないときは、元の上界だけを使う。
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        result = shear_components(poly, axis, factor, distortion, mix=mix, fraction=t, fibers=fibers)
        corner = np.linalg.norm(np.stack([c.values for c in result], axis=2), axis=2)
        error = np.linalg.norm(np.stack([c.error for c in result], axis=1), axis=1)
    if not np.allclose(corner, sample, atol=1e-9, rtol=1e-9):
        raise ValueError("せん断ベクトルと各隅での応力に不一致があります")
    if directional:
        # ある成分の係数が非有限のとき、0 × inf を 0 と見なさない。
        value = np.full(len(poly), np.inf)
        ok = np.isfinite(error).all(1)
        if ok.any():
            value[ok] = axis_cap(np.maximum(sample[ok], corner[ok]), error[ok])
    else:
        value = np.maximum(sample, corner).max(axis=1) + error
    return np.where(np.isfinite(value), value, np.inf)
