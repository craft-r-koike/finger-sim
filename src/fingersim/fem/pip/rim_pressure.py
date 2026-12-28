"""付着部の中央索と中節骨の接触。親の主面を不等分割しても同じ材料域で追跡する。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pressure import pressure_interval
from .pressure_split import path_terms, split_motion


def grid_transition(source, target):
    """内挿の左端、右端側の重み、元の節点の添字。子区間は必ず一つの親区間に属する。"""
    a, b = (np.asarray(x, float) for x in (source, target))
    if any(x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or np.any(np.diff(x) <= 0) for x in (a, b)):
        raise ValueError("面の材料座標は有限で単調増加する必要があります")
    ids = np.searchsorted(b, a)
    if ids[0] != 0 or ids[-1] != len(b) - 1 or not np.array_equal(b[ids], a):
        raise ValueError("親面をまたぐ細分または端の不一致です")
    left = np.minimum(np.searchsorted(a, b, side="right") - 1, len(a) - 2)
    return left, (b - a[left]) / (a[left + 1] - a[left]), ids


def interpolate(values, transition, axis):
    left, t, _ = transition
    parts = np.moveaxis(values, axis, 0)
    out = parts[left] + t[:, None, None] * (parts[left + 1] - parts[left])
    out[t == 1] = parts[-1]
    return np.moveaxis(out, 0, axis)


def connectivity(shape):
    g = np.arange(np.prod(shape)).reshape(shape)
    q = np.stack([g[1:, :-1], g[1:, 1:], g[:-1, 1:], g[:-1, :-1]], axis=-1)
    return q.reshape(-1, 4)


@dataclass(frozen=True)
class Surface:
    rows: np.ndarray
    columns: np.ndarray
    reference: np.ndarray
    current: np.ndarray
    stiffness: np.ndarray
    triangles: np.ndarray
    radius: float

    def __post_init__(self):
        for axis in [self.rows, self.columns]:
            grid_transition(axis, axis)
        shape = (len(self.rows), len(self.columns), 3)
        if (
            self.reference.shape != shape
            or self.current.shape != shape
            or self.stiffness.shape != ((shape[0] - 1) * (shape[1] - 1),)
            or np.any(self.stiffness <= 0)
            or self.triangles.shape[1:] != (3, 3)
            or not self.triangles.size
            or not 0 < self.radius < np.inf
            or not all(np.isfinite(x).all() for x in (self.reference, self.current, self.stiffness, self.triangles))
        ):
            raise ValueError("面の格子、接触剛性、投影先が不正です")

    @property
    def faces(self):
        return connectivity((len(self.rows), len(self.columns)))

    def integrate(self, xy, order, sections):
        """面積と法線荷重を一度積分し、同じ積分点を二つの面分割で数える。"""
        parts = sections(xy, self.triangles, order, self.radius)
        data = np.column_stack([parts[:, 0], parts[:, 1] * self.stiffness])
        if not np.isfinite(data).all() or np.any(data < 0) or np.any((data[:, 0] == 0) & (data[:, 1] != 0)):
            raise ValueError("再積分した面積と荷重が不正です")
        return data

    def native(self, order, sections):
        values = self.integrate(self.current.reshape(-1, 3)[self.faces], order, sections)
        return pressure_interval(*values.T)


def align(first, second):
    """現在の節点座標を照合して元の自由度と追加自由度に分解する。"""
    a, b = grid_transition(first.rows, second.rows), grid_transition(first.columns, second.columns)

    def extend(p):
        return interpolate(interpolate(p, a, 0), b, 1).reshape(-1, 3)

    row, col = a[0][:-1], b[0][:-1]
    ids = (row[:, None] * (len(first.columns) - 1) + col).ravel()
    if (
        not np.allclose(extend(first.reference), second.reference.reshape(-1, 3), rtol=0, atol=1e-11)
        or not np.array_equal(first.stiffness[ids], second.stiffness)
        or not np.array_equal(first.triangles, second.triangles)
        or first.radius != second.radius
    ):
        raise ValueError("初期の接触形状、接触剛性または探索条件が変わっています")
    shared = second.current[np.ix_(a[2], b[2])]
    options = split_motion(second.faces, extend(first.current), extend(shared), second.current.reshape(-1, 3))
    return ids, options


def pressure_changes(first, second, order, sections):
    """力の再平衡済みの差と同じ変形場での再積分を分ける。中間状態は診断用。"""
    ids, options = align(first, second)
    original = first.native(order, sections)
    measured = []
    cube = np.full((2,) * 3, np.nan)
    for (common, detail), xy in options.items():
        child = second.integrate(xy, order, sections)
        parent = np.zeros((len(first.stiffness), 2))
        np.add.at(parent, ids, child)
        if not np.allclose(parent.sum(axis=0), child.sum(axis=0), atol=1e-13, rtol=1e-12):
            raise ValueError("主面を統合して面積または荷重が変わりました")
        for group, values in enumerate((parent, child)):
            stats = pressure_interval(*values.T)
            row = dict(common=common, detail=detail, group=group, active=stats is not None)
            if stats:
                cube[common, detail, group] = stats["p95_MPa"]
                row.update(stats)
            measured.append(row)
    summary = dict(
        order=order,
        first_MPa=original and original["p95_MPa"],
        second_MPa=measured[-1].get("p95_MPa"),
        active_changes=sum(r["active"] != (original is not None) for r in measured),
    )
    if original and measured[-1]["active"]:
        summary["difference_MPa"] = cube[1, 1, 1] - original["p95_MPa"]
    if original and np.isfinite(cube).all():
        summary["integration_MPa"] = cube[0, 0, 0] - original["p95_MPa"]
        terms = path_terms(cube, ("common", "detail", "group"))
        summary.update(terms)
        summary["fixed_shape_MPa"] = cube[0, 0, 1] - cube[0, 0, 0]
        summary["fixed_area_change_mm2"] = measured[0]["area_mm2"] - original["area_mm2"]
        summary["fixed_load_change_N"] = measured[0]["normal_N"] - original["normal_N"]
        if not np.isclose(
            sum(summary[k + "_MPa"] for k in ("integration", "common", "detail", "group")),
            summary["difference_MPa"],
            rtol=1e-10,
            atol=1e-12,
        ):
            raise ValueError("面圧差の内訳が一致しません")
    return summary, measured


def pressure_map(grid, order, sections):
    """主面の材料座標と中節骨の三角形上の位置を照合した積分点。P95 は面平均で計算。"""
    faces = grid.current.reshape(-1, 3)[grid.faces]
    points = sections(faces, grid.triangles, order, grid.radius, mapping=True)
    native = grid.integrate(faces, order, sections)
    if not len(points):
        if native.any():
            raise ValueError("中節骨の接触標本がありません")
        return {}
    u, v, area, gap, i, j, r, s = points.T
    f, t = i.astype(int), j.astype(int)
    if (
        not np.isfinite(points).all()
        or not np.array_equal(f, i)
        or not np.array_equal(t, j)
        or f.min() < 0
        or t.min() < 0
        or f.max() >= len(faces)
        or t.max() >= len(grid.triangles)
        or np.min([u, v, 1 - u, 1 - v, r, s, 1 - r - s]) < -1e-8
        or gap.min() < 0
        or area.min() <= 0
    ):
        raise ValueError("積分点の面番号、局所座標または面積が不正です")
    d = faces[f]
    a, b, c, e = d.transpose(1, 0, 2)
    p = (1 - v[:, None]) * (a + (b - a) * u[:, None]) + v[:, None] * (e + (c - e) * u[:, None])
    gu = (1 - v[:, None]) * (b - a) + v[:, None] * (c - e)
    gv = (1 - u[:, None]) * (e - a) + u[:, None] * (c - b)
    n = np.cross(gu, gv)
    lengths = np.linalg.norm(n, axis=1)
    if lengths.min() <= 0:
        raise ValueError("主面の法線が不正です")
    h = np.einsum("ij,ijk->ik", np.column_stack([1 - r - s, r, s]), grid.triangles[t])
    err = np.linalg.norm(p - h - (gap / lengths)[:, None] * n, axis=1)
    if not err.max() < 1e-8:
        raise ValueError("腱と中節骨の位置が法線貫入に一致しません")
    pressure = gap * grid.stiffness[f]
    combined = np.zeros_like(native)
    np.add.at(combined, f, np.column_stack([area, area * pressure]))
    if not np.allclose(native, combined, atol=1e-13, rtol=1e-11) or np.any(native[f, 0] <= 0):
        raise ValueError("接触点から再集計した荷重・面積が一致しません")
    jj, kk = np.divmod(f, len(grid.columns) - 1)
    # grid.faces の v=0 は幅座標が大きい側。u=0 は近位。
    return dict(
        face=f + 1,
        target=t + 1,
        row_from=grid.rows[jj],
        row_to=grid.rows[jj + 1],
        col_from=grid.columns[kk],
        col_to=grid.columns[kk + 1],
        across=grid.rows[jj + 1] - v * np.diff(grid.rows)[jj],
        column=grid.columns[kk] + u * np.diff(grid.columns)[kk],
        area_mm2=area,
        normal_N=area * pressure,
        gap_mm=gap,
        pressure_MPa=pressure,
        face_MPa=native[f, 1] / native[f, 0],
        error_mm=err,
        **{f"{key}_{axis}_mm": q[:, k] for key, q in (("bone", h), ("tendon", p)) for k, axis in enumerate("xyz")},
    )
