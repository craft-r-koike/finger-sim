"""FDP の基準面と厚さ方向を独立に変えた 4 つの平衡解を照合する。

初期形状を変える比較は P02 の分割試験に含めない。局所表面の再積分や
変位の補間もせず、それぞれの試行で観測した同じ方向・角度の値を用いる。
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .comparison import criteria, curve_set
from .model import fdp_section
from .pressure_split import joint_effects
from .refinement import section_components

SHAPES = ("facets", "analytic_profile", "analytic_offset", "analytic")
AXES = ("profile", "offset")


def _section(case):
    top, back = fdp_section(case)
    # この試験では延長なし。PIP に最も近い断面は x = −0.125 mm で、
    # x 方向の勾配がゼロの区間にある。傾斜部の投影面積とは区別する。
    i = int(np.argmin(abs(top[0, :, 0])))
    ring = np.concatenate((top[:, i], back[::-1, i]))
    if np.ptp(ring[:, 0]) > 1e-10:
        raise ValueError("FDP 基準断面が長手方向に傾いています")
    x, y, z = ring.T
    area = 0.5 * abs(y @ np.roll(z, -1) - z @ np.roll(y, -1))
    edge = back - top
    length = np.linalg.norm(edge, axis=-1)
    if not np.all(length > 0) or not area > 0:
        raise ValueError("FDP 基準断面の面積と厚さを確認してください")
    return (
        dict(
            x_mm=x[0],
            area_mm2=area,
            width_mm=np.ptp(y),
            thickness_min_mm=length.min(),
            thickness_max_mm=length.max(),
            edge_z_mm=back[0, i, 2],
        ),
        (top, edge, back, edge / length[:, :, None]),
    )


def reference(cases):
    """基準断面の面積と、FDP 全体の対応点での位置・厚さベクトルの最大差。"""

    def norm(a):
        return np.linalg.norm(a, axis=-1)

    shapes = [_section(c) for c in cases]
    a, b, c, d = (geometry for _, geometry in shapes)
    for k in (0, 1):
        for i, j in ((a, (c, b)[k]), (d, (b, c)[k])):
            if not np.allclose(i[k], j[k], rtol=0, atol=1e-12):
                raise ValueError("基準面と厚さベクトルを独立に変更してください")
    for case, (values, (top, edge, back, normal)) in zip(cases, shapes, strict=True):
        angle = np.arctan2(norm(np.cross(normal, a[3])), np.sum(normal * a[3], axis=-1))
        yield dict(
            case_id=case.key,
            shape=case.fdp_section,
            columns=top.shape[0] - 1,
            **values,
            profile_max_mm=norm(top - a[0]).max(),
            offset_max_mm=norm(edge - a[1]).max(),
            back_max_mm=norm(back - a[2]).max(),
            rotation_max_deg=np.rad2deg(angle.max()),
        )


def _history(group, tests, pairs):
    # 切断面ベクトルをノルムに置き換えて差を取らない。比較表では通常どおり
    # 成分ごとの変化を先に計算し、ここではスカラーの観測量を扱う。
    keys = [k for k in tests if "_section_" not in k]
    keys.extend(p + suffix for p in pairs for suffix in ("_normal_N", "_area_mm2"))
    series = {k: np.stack([o.series[k] for o in group]) for k in keys}
    if any(y.shape != (4, len(group[0].angles)) for y in series.values()):
        raise ValueError("4 形状で共通の指定姿勢の履歴を用いてください")
    for pair in pairs:
        present = series[pair + "_area_mm2"] > 0
        if not np.array_equal(present, np.isfinite(series[pair + "_p95_MPa"])):
            raise ValueError("接触面積と面圧の有無が一致しません")
    return series


def _contrasts(group, columns, tests, pairs):
    """4 形状の全組合せを現行の許容差で照合。P02 の判定とは別表にする。"""
    for i, j in combinations(range(4), 2):
        _, _, curves = curve_set(group[i], group[j], tests, pairs)
        for key, row in curves.items():
            yield dict(
                columns=columns,
                first_shape=SHAPES[i],
                second_shape=SHAPES[j],
                quantity=key,
                **{k: v for k, v in row.items() if k != "errors"},
            )


def tables(records):
    plan = section_components()
    if set(records) != set(plan) or any(records[k].case != c or records[k].row["id"] != c.key for k, c in plan.items()):
        raise ValueError("FDP 断面の試験計画と入力が異なります")
    geometry, history, peaks, contrasts = [], [], [], []
    for factor in sorted({c.fdp_width_factor for c in plan.values()}):
        by_shape = {c.fdp_section: records[k] for k, c in plan.items() if c.fdp_width_factor == factor}
        group = [by_shape[k] for k in SHAPES]
        geometry.extend(reference([o.case for o in group]))
        if any(o.row["status"] != "completed" for o in group):
            continue
        if any(
            not np.array_equal(o.angles, o.case.angles[o.case.preload :])
            or not np.array_equal(o.angles, o.series["angle_deg"])
            for o in group
        ):
            raise ValueError("指定した往復の角度列が異なります")
        tests, pairs = criteria(group[0].case, True)
        series = _history(group, tests, pairs)
        columns = geometry[-1]["columns"]
        rows = list(_contrasts(group, columns, tests, pairs))
        contrasts.extend(rows)
        # 両方を交換したときの最大差を示す姿勢を選び、その同じ位置で
        # 法線荷重、面積、滑走、各変更の符号付き寄与を照合する。
        picks = {
            (p["branch"], p["angle_deg"], p["quantity"].removesuffix("_p95_MPa")): p
            for p in rows
            if p["first_shape"] == SHAPES[0]
            and p["second_shape"] == SHAPES[-1]
            and p["group"] == "pressure"
            and p["defined"]
        }
        for (back, angle), i in group[0].samples.items():
            phase = "extension" if back else "flexion"
            for k, y in series.items():
                row = dict(
                    columns=columns, branch=phase, angle_deg=angle, quantity=k, **joint_effects(y[:, i], k, names=AXES)
                )
                history.append(row)
                for pair in pairs:
                    p = picks.get((phase, angle, pair))
                    if p is not None and k.startswith(pair + "_"):
                        peaks.append(
                            dict(contact=pair, p95_relative=p["relative"], p95_unmatched=p["unmatched"], **row)
                        )
    return {
        f"section-{name}.csv": rows
        for name, rows in (("geometry", geometry), ("history", history), ("peaks", peaks), ("contrasts", contrasts))
        if rows
    }
