"""掌側の立体で、接触位置と同じ材料座標の表面応力を再計算する。"""

from dataclasses import dataclass

import numpy as np

from .constitutive import CORNERS, response
from .edge_contact import quad_weights


@dataclass(frozen=True)
class Field:
    compression: np.ndarray
    fiber: np.ndarray
    normal: np.ndarray
    jacobian: np.ndarray
    ratio: np.ndarray


def _geometry(x, u, v):
    a, b, c, d = x.transpose(1, 0, 2)
    z = a - b + c - d
    n = np.cross(b - a + v[:, None] * z, d - a + u[:, None] * z)
    area = np.linalg.norm(n, axis=1)
    if not np.all(np.isfinite(area) & (area > 0)):
        raise ValueError("接触面の面積が正になりません")
    return n / area[:, None], area


class Trace:
    """面に隣接する一つの HEX8 を選ぶ。節点応力を平均・外挿しない。"""

    def __init__(self, reference, faces, cells, axis, material):
        self.faces = faces
        self.material = tuple(material)
        E, v, ksi = self.material
        if (
            faces.ndim != 2
            or faces.shape[1] != 4
            or not len(faces)
            or cells.ndim != 2
            or cells.shape[1] != 8
            or not len(cells)
            or not np.issubdtype(faces.dtype, np.integer)
            or not np.issubdtype(cells.dtype, np.integer)
            or reference.shape != (len(reference), 3)
            or min(faces.min(), cells.min()) < 0
            or max(faces.max(), cells.max()) >= len(reference)
            or not np.isfinite(reference).all()
            or not np.isfinite(material).all()
            or not (E > 0 and -1 < v < 0.5 and ksi >= 0)
            or axis.shape != (len(cells), 3)
            or not np.allclose(np.linalg.norm(axis, axis=1), 1.0, atol=1e-10, rtol=0)
        ):
            raise ValueError("表面、材料軸、構成式の対応が不正です")
        # 掌側の接触面は厚さの上下だけ。裏面も表面も外向きに読む。
        mapping = {tuple(sorted(q)): j for j, q in enumerate(faces.tolist())}
        if len(mapping) != len(faces) or np.any(np.diff(np.sort(faces), axis=1) == 0):
            raise ValueError("接触面の節点が重複しています")
        ids = np.full(len(faces), -1)
        local = np.empty_like(faces)
        for side in ((3, 2, 1, 0), (4, 5, 6, 7)):
            for i, q in enumerate(cells[:, side].tolist()):
                j = mapping.get(tuple(sorted(q)))
                if j is None:
                    continue
                start = q.index(faces[j, 0])
                k = side[start:] + side[:start]
                if ids[j] >= 0 or not np.array_equal(cells[i, list(k)], faces[j]):
                    raise ValueError("接触面が外向きでないか複数の立体に接しています")
                ids[j] = i
                local[j] = k
        if np.any(ids < 0):
            raise ValueError("接触面に隣接する立体がありません")
        self.size = reference.shape
        self.cells = cells[ids]
        self.axis = axis[ids]
        self.reference = reference[self.cells]
        self.local = CORNERS[local]

    def at(self, x, ids, uv):
        if (
            x.shape != self.size
            or ids.ndim != 1
            or not len(ids)
            or not np.issubdtype(ids.dtype, np.integer)
            or ids.min() < 0
            or ids.max() >= len(self.faces)
            or uv.shape != (len(ids), 2)
            or not np.isfinite(uv).all()
            or uv.min() < -1e-10
            or uv.max() > 1 + 1e-10
        ):
            raise ValueError("接触点の位置または面の番号が不正です")
        u, v = uv.T
        natural = np.einsum("ni,nij->nj", quad_weights(u, v), self.local[ids])
        f = 1 + natural[:, None, :] * CORNERS
        diff = CORNERS * f[:, :, [1, 2, 0]] * f[:, :, [2, 0, 1]] / 8
        ref = self.reference[ids]
        cur = x[self.cells[ids]]
        ref_j = ref.transpose(0, 2, 1) @ diff
        if not np.all(np.linalg.det(ref_j) > 0):
            raise ValueError("表面での基準体積が正になりません")
        F = (cur.transpose(0, 2, 1) @ diff) @ np.linalg.inv(ref_j)
        direction = self.axis[ids]
        E, nu, ksi = self.material
        stress, _ = response(F[:, None], direction, E, nu, ksi)
        n, a = _geometry(x[self.faces[ids]], u, v)
        j = np.linalg.det(F)
        normal = -np.einsum("ni,nij,nj->n", n, stress[:, 0], n)
        fa = np.einsum("nij,nj->ni", F, direction)
        q = np.maximum(0.0, np.sum(fa**2, axis=1) - 1)
        fiber = -2 * ksi * q**2 * np.exp(q**3) * np.sum(fa * n, axis=1) ** 2 / j
        if not np.isfinite([normal, fiber]).all():
            raise ValueError("表面の法線応力が有限ではありません")
        return Field(normal, fiber, n, a, j)

    def whole(self, x, face, order):
        """選択した面全体の面積と法線圧縮応力の積分。P95 の面積は変更しない。"""
        if type(order) is not int or not 1 <= order <= 32:
            raise ValueError("面全体の Gauss 積分次数が不正です")
        z, w = np.polynomial.legendre.leggauss(order)
        uv = (np.stack(np.meshgrid(z, z), axis=-1).reshape(-1, 2) + 1) / 2
        h = self.at(x, np.full(len(uv), face), uv)
        dw = h.jacobian * np.outer(w, w).ravel() / 4
        return dict(full_area_mm2=dw.sum(), full_trace_N=dw @ h.compression, full_fiber_N=dw @ h.fiber)


# 主面の各区画に、相手側も対になる材料点で集計する。面圧の集計面積は変えない。
NAMES = (
    "area_mm2",
    "normal_N",
    "sq_pressure",
    "primary_N",
    "primary_fiber_N",
    "primary_L1_N",
    "primary_tension_area_mm2",
    "secondary_N",
    "secondary_fiber_N",
    "secondary_L1_N",
    "secondary_tension_area_mm2",
    "jump_L1_N",
    "opposition_mm2",
)


def values(a, load, first, second):
    rows = [a, load, load**2 / a]
    for field in (first, second):
        if field is None:
            rows.extend([np.zeros_like(a)] * 4)
        else:
            stress = field.compression
            rows.extend([a * stress, a * field.fiber, np.abs(load - a * stress), a * (stress < 0)])
    if second is None:
        rows.extend([np.zeros_like(a)] * 2)
    else:
        rows.extend(
            [a * np.abs(first.compression - second.compression), -a * np.sum(first.normal * second.normal, axis=1)]
        )
    result = np.column_stack(rows)
    if not np.isfinite(result).all() or np.any(a <= 0) or np.any(load <= 0):
        raise ValueError("接触の重み、法線荷重または応力の異常です")
    return result


def summary(row, paired):
    d = dict(zip(NAMES, row, strict=True))
    a, f = d["area_mm2"], d["normal_N"]
    if not np.isfinite(row).all() or min(a, f) <= 0:
        raise ValueError("接触のない領域での応力比較は定義されません")
    out = dict(active_area_mm2=a, normal_N=f, pressure_MPa=f / a, rms_pressure_MPa=np.sqrt(d["sq_pressure"] / a))
    for s in ("primary", "secondary"):
        active = paired or s == "primary"
        for label, metric, den in (
            ("MPa", "N", a),
            ("fiber_MPa", "fiber_N", a),
            ("abs_diff_MPa", "L1_N", a),
            ("tension_area_fraction", "tension_area_mm2", a),
        ):
            out[s + "_" + label] = d[s + "_" + metric] / den if active else None
    out.update(
        jump_MPa=d["jump_L1_N"] / a if paired else None, normal_opposition=d["opposition_mm2"] / a if paired else None
    )
    return out
