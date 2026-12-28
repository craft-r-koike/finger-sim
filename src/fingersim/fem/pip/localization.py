"""中央索の停止縁近位で、立体の解と応力を読む材料位置を別々に入れ替える。

層数を変えると、最も表面に近い Gauss 点までの距離も変わる。
Cauchy 応力や J を補間せず、各材料点で変位の形状関数微分から求め直す。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np

from . import constitutive
from .model import PipCase
from .pressure import check_surface_axis

CORNERS = constitutive.CORNERS
EXTREMA = {
    "minimum_J": np.argmin,
    "peak_tensile_MPa": np.argmax,
    "peak_compressive_MPa": np.argmin,
    "peak_shear_MPa": np.argmax,
    "peak_energy_MPa": np.argmax,
}


@dataclass
class Band:
    case: PipCase
    digest: str
    points: np.ndarray  # 層・幅・長手・頂点・座標
    motion: np.ndarray  # 時刻・層・幅・長手・頂点・座標
    material: tuple
    states: list


def sample_positions(source, target):
    """厚さ方向の材料座標を入力側要素の自然座標に変換する。"""
    source, target = (np.asarray(v, dtype=float) for v in (source, target))
    for v in (source, target):
        if v.ndim != 1 or v.size < 2 or v[0] != 0 or v[-1] != 1 or not np.all(np.diff(v) > 0):
            raise ValueError("厚さ座標は 0 から 1 へ厳密に増加する必要があります")
    gp = np.tile(CORNERS / np.sqrt(3), (len(target) - 1, 1))
    t = np.repeat(target[:-1], 8) + (gp[:, 2] + 1) * np.repeat(np.diff(target), 8) / 2
    j = np.searchsorted(source, t) - 1
    gp[:, 2] = 2 * (t - source[j]) / np.diff(source)[j] - 1
    if np.max(abs(gp)) >= 1 - 1e-13:
        raise ValueError("層境界上の変位勾配は一意に定まりません")
    return t, j, gp


class Probe:
    def __init__(self, source, target):
        points = source.points
        self.source = source
        self.t, self.layer, g = sample_positions(source.case.thickness_coordinates, target.case.thickness_coordinates)
        X = points[self.layer]
        a = 1 + g[:, None] * CORNERS
        N = np.prod(a, axis=-1) / 8
        dN = CORNERS * a[:, :, [1, 2, 0]] * a[:, :, [2, 0, 1]] / 8
        jac = X.swapaxes(-2, -1) @ dN[:, None, None]
        if not np.all(np.linalg.det(jac) > 0):
            raise ValueError("基準配置の体積が正になりません")
        self.grad = dN[:, None, None] @ np.linalg.inv(jac)
        self.position = np.einsum("pijkd,pk->pijd", X, N)
        i, j, self.params = source.material
        axis = X[..., j, :] - X[..., i, :]
        self.axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
        # 下面・上面に対応する同じ材料列の長さを使い、最近傍の骨面との距離とは区別する。
        surface = points[-1, ..., 4:, :] - points[0, ..., :4, :]
        self.height = np.linalg.norm(np.einsum("ijkd,pk->pijd", surface, N[:, :4] + N[:, 4:]), axis=-1)
        if source is target:
            grad, _ = constitutive.gradients(points.reshape(-1, 8, 3))
            ref = grad.reshape(*points.shape[:3], 8, 8, 3).transpose(0, 3, 1, 2, 4, 5)
            if not np.allclose(self.grad.reshape(ref.shape), ref, rtol=1e-10, atol=1e-10):
                raise ValueError("元の体積積分点との勾配の不一致")

    def fields(self, k):
        u = self.source.motion[k, self.layer]
        F = (np.eye(3) + u.swapaxes(-2, -1) @ self.grad).reshape(-1, 1, 3, 3)
        axis = self.axis.reshape(-1, 3)
        stress, W = constitutive.response(F, axis, *self.params)
        J, _, axial, shear = constitutive.gauss_components(F, axis, stress)
        return dict(
            minimum_J=J.ravel(),
            peak_tensile_MPa=axial.ravel(),
            peak_compressive_MPa=axial.ravel(),
            peak_shear_MPa=shear.ravel(),
            peak_energy_MPa=W.ravel(),
        )

    def location(self, index):
        p, y, x = np.unravel_index(index, self.position.shape[:3])
        return dict(
            layer=int(self.layer[p]),
            row=int(y),
            column_from_rim=int(self.position.shape[2] - 1 - x),
            fraction=self.t[p],
            from_bottom_mm=self.t[p] * self.height[p, y, x],
            from_top_mm=(1 - self.t[p]) * self.height[p, y, x],
            **dict(zip(("x_mm", "y_mm", "z_mm"), self.position[p, y, x], strict=True)),
        )


def resolution_change(aa, ab, ba, bb):
    # 1 番目の添字は力学場、2 番目は評価する材料点の集合。
    result = dict(
        difference=bb - aa,
        field_change=((ba - aa) + (bb - ab)) / 2,
        position_change=((ab - aa) + (bb - ba)) / 2,
        field_on_first=ba - aa,
        field_on_second=bb - ab,
        position_in_first=ab - aa,
        position_in_second=bb - ba,
    )
    if not np.isclose(result["difference"], result["field_change"] + result["position_change"], rtol=1e-10, atol=1e-12):
        raise ValueError("最大・最小値の差を再構成できません")
    return result


def compare(first, second, *, axis="solid_layers"):
    a, b = first.case, second.case
    check_surface_axis(a, b, axis)
    if axis not in ("solid_layers", "layer_spacing") or first.material != second.material:
        raise ValueError("層数または厚さ方向の配置だけを変更してください")
    probes = [Probe(i, j) for i in (first, second) for j in (first, second)]
    for p, q in ((0, 2), (1, 3)):
        if not np.allclose(probes[p].position, probes[q].position, atol=1e-9, rtol=0):
            raise ValueError("両立体で同じ材料位置を参照できません")
    for k, (left, right) in enumerate(zip(first.states, second.states, strict=True)):
        if left[:2] != right[:2]:
            raise ValueError("中央索の指定姿勢が不一致です")
        values = [p.fields(k) for p in probes]
        for name, peak in EXTREMA.items():
            fields = [s[name] for s in values]
            ids = [peak(v) for v in fields]
            aa, ab, ba, bb = [v[i] for v, i in zip(fields, ids, strict=True)]
            yield dict(
                first=a.key,
                second=b.key,
                axis=axis,
                quantity=name,
                phase=left[0],
                angle_deg=left[1],
                first_step=left[2],
                second_step=right[2],
                first_xplt=first.digest,
                second_xplt=second.digest,
                aa=aa,
                ab=ab,
                ba=ba,
                bb=bb,
                **resolution_change(aa, ab, ba, bb),
                second_at_first_peak=fields[2][ids[0]],
                first_at_second_peak=fields[1][ids[3]],
                **{"first_" + tag: v for tag, v in probes[0].location(ids[0]).items()},
                **{"second_" + tag: v for tag, v in probes[3].location(ids[3]).items()},
            )


def load_comparison(path):
    """一組の全姿勢・全量を読み、変形場と評価点による差の再構成を検算する。"""
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("停止縁の比較が空です")
    first = rows[0]
    keys = ("axis", "first", "second", "first_xplt", "second_xplt")
    if first["axis"] not in ("solid_layers", "layer_spacing") or first["first"] == first["second"]:
        raise ValueError("中央索の比較条件が不正です")
    series = {name: [] for name in EXTREMA}
    for r in rows:
        if any(r[k] != first[k] for k in keys) or r["quantity"] not in series:
            raise ValueError("異なる比較または未知の指標が混在しています")
        for k, v in r.items():
            if k not in (*keys, "quantity", "phase"):
                value = float(v)
                if not np.isfinite(value):
                    raise ValueError("停止縁の評価値が有限ではありません")
                r[k] = value
        expected = resolution_change(*(r[k] for k in ("aa", "ab", "ba", "bb")))
        if any(not np.isclose(v, r[k], rtol=1e-10, atol=1e-12) for k, v in expected.items()):
            raise ValueError("変形場と評価位置の効果が一致しません")
        for side in ("first_", "second_"):
            t, low, high = (r[side + k] for k in ("fraction", "from_bottom_mm", "from_top_mm"))
            if min(low, high) <= 0 or not np.isclose(low / (low + high), t, rtol=1e-10, atol=1e-12):
                raise ValueError("停止縁の厚さ座標と材料位置が不一致です")
        series[r["quantity"]].append(r)
    steps = {
        tuple((r["first_step"], r["second_step"], r["phase"], r["angle_deg"]) for r in seq) for seq in series.values()
    }
    if len(steps) != 1 or any(
        np.any(np.diff(part) <= 0) for part in np.array(next(iter(steps)))[:, :2].astype(float).T
    ):
        raise ValueError("姿勢の重複、欠落または順序違いがあります")
    return series
