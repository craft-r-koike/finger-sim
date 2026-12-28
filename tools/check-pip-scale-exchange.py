"""同じ材料点の初期形状、変位、新しい節点での両者、法線剛性と集計区画を個別に交換する。

全体の離散解を読み、同じ細格子に移してから各項の影響を 6! 順序で調べる。
混合した形状は診断専用。計算した面圧で P02 の値を置き換えない。
"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip.metrics import overlap_limit
from fingersim.fem.pip.pressure_split import path_terms

here = Path(__file__).resolve().parent
scale = runpy.run_path(str(here / "check-pip-scale.py"))
quad = runpy.run_path(str(here / "check-pip-quadrature.py"))
labels = ("corner_X", "corner_u", "extra_X", "extra_u", "stiffness", "grouping")


class Transfer:
    """層ごとに面内を双一次補間する。局所座標を変えず、骨節点はそのまま対応付ける。"""

    def __init__(self, a, b):
        self.source = a.n
        self.original = scale["corner_ids"](a, b)
        self.nodes = np.zeros((b.n, 4), int)
        self.weights = np.zeros((b.n, 4), float)
        for name, sheet in a.sheets.items():
            old = sheet.nodes - 1
            new = b.sheets[name].nodes - 1
            sy, sx = scale["sheet_ratios"](old.shape, new.shape)
            k, j, i = np.indices(new.shape)
            r = np.minimum(j // sy, old.shape[1] - 2)
            c = np.minimum(i // sx, old.shape[2] - 2)
            x, y = i / sx - c, j / sy - r
            self.nodes[new] = np.stack(
                [old[k, r, c], old[k, r, c + 1], old[k, r + 1, c + 1], old[k, r + 1, c]], axis=-1
            )
            self.weights[new] = np.stack([(1 - x) * (1 - y), x * (1 - y), x * y, (1 - x) * y], axis=-1)
        for name, ids in a.bone_ids.items():
            self.nodes[b.bone_ids[name] - 1, 0] = ids - 1
            self.weights[b.bone_ids[name] - 1, 0] = 1.0
        self.use = self.weights.sum(1) > 0
        if (
            not self.use.any()
            or not np.allclose(self.weights[self.use].sum(1), 1, atol=1e-14, rtol=0)
            or np.any(self.original[self.nodes[self.use]] < 0)
        ):
            raise ValueError("面内細分で親の節点または形状関数の対応が不明です")

    def split(self, coarse, fine):
        """粗い補間、共通節点の差を補間したもの、追加した節点で生じる差の残り。"""
        x, y = np.asarray(coarse, float), np.asarray(fine, float)
        if (
            x.shape != (self.source, 3)
            or y.shape != (len(self.use), 3)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("全体の節点に対応する3成分の値が必要です")

        def lift(data):
            return np.einsum("ni,nij->nj", self.weights, data[self.nodes])

        base = lift(x)
        common = lift(y[self.original])
        keep = np.flatnonzero(self.original >= 0)
        shared = self.original[keep]
        if not np.array_equal(base[shared], x[keep]) or not np.array_equal(common[shared], y[shared]):
            raise ValueError("親への制限で共通節点の値を復元できません")
        return base, common - base, y - common


def geometry(reference, motion, faces):
    """同じ細格子の両面に使う座標。切替前後で、変位は基準位置から独立に移す。"""
    A, a, c = reference
    B, b, d = motion
    return (A[faces] + B[faces], *[v[faces] for v in (a, b, c, d)])


def mix(parts, bits):
    out = parts[0].copy()
    for bit, shift in zip(bits, parts[1:], strict=True):
        if bit:
            out += shift
    return out


def measure(raw, common, parents, stiffness):
    """同じ数値積分で、共通の接触対象に限った主面荷重を二通りの区画で集計する。"""
    if not np.any(common) or not np.all(np.isfinite(stiffness[common]) & (stiffness[common] > 0)):
        raise ValueError("法線剛性と共通の接触対象を確認してください")
    q = raw[:, :2].copy()
    q[:, 1] *= stiffness
    grouped = scale["regroup"](q, parents)
    return scale["pressure"](grouped), scale["pressure"](q[common])


def summarize(cube, base):
    """対照の両端を既存の一方向の分解と照合し、対象域と積分の差も含めて和をとる。"""
    v = np.asarray(cube, float)
    effects = path_terms(v, labels)
    if not np.allclose(
        v[1, 1, 1, 1].ravel()[[0, 2, 3]],
        [base[k] for k in ("parent_k_MPa", "grouped_MPa", "restricted_MPa")],
        rtol=1e-8,
        atol=1e-9,
        equal_nan=True,
    ):
        raise ValueError("細格子と既存の面内細分の再積分結果が異なります")
    detail = {
        "solver_difference_MPa": base["second_MPa"] - base["first_MPa"],
        "solver_to_8_MPa": (base["second_MPa"] - base["fine_8_MPa"]) - (base["first_MPa"] - base["coarse_8_MPa"]),
        "retessellation_MPa": v.flat[0] - base["coarse_8_MPa"],
        "domain_MPa": base["fine_8_MPa"] - v.flat[-1],
    }
    eligible = bool(effects) and np.isfinite(list(detail.values())).all()
    if eligible:
        delta = sum(effects[name + "_MPa"] for name in labels)
        restored = delta + detail["solver_to_8_MPa"] + detail["retessellation_MPa"] + detail["domain_MPa"]
        if not np.isclose(restored, detail["solver_difference_MPa"], atol=1e-10, rtol=1e-10):
            raise ValueError("面圧の差と全寄与の和が一致しません")
    return dict(defined=bool(eligible), contacts=int(np.isfinite(v).sum()), **detail, **effects)


def at_pose(a, b, reference, motion, parent, key, i, j):
    _, _, _, kc, ra = a.par[key]
    _, first, other, kf, rb = b.par[key]
    common = parent >= 0
    if ra != rb or len(first) != len(parent) or len(kc) != np.sum(np.bincount(parent[common]) > 0):
        raise ValueError("相手面、探索半径または接触区画数が一致しません")
    primary = geometry(reference, motion, first)
    secondary = geometry(reference, motion, other)
    cube = np.full((2,) * 6, np.nan)
    limit = overlap_limit(a.d, key)
    if limit != overlap_limit(b.d, key):
        raise ValueError("接触面の厚みが変わっています")
    gaps = []
    corners = primary[0]
    bound = {}
    for name, a1, a2 in zip(labels[:4], primary[1:], secondary[1:], strict=True):
        for face, shift in (("primary", a1), ("secondary", a2)):
            bound[face + "_" + name + "_mm"] = scale["magnitude"](shift)
    if not np.isfinite(corners).all() or not np.isfinite(list(bound.values())).all():
        raise ValueError("移した面の節点情報が不正です")
    # 元の基準面、変位のどちらか一方だけを入れ替えたケースも含む。
    # 同一のメッシュを使う条件間で、各面の面積と積分の精度を共通にする。
    fine_full = None
    available = [any(np.any(field[i]) for field in (primary, secondary)) for i in range(1, 5)]
    calculated = {}
    for idx in np.ndindex((2,) * 4):
        mode = tuple(bit if available[k] else 0 for k, bit in enumerate(idx))
        if mode not in calculated:
            x, y = mix(primary, mode), mix(secondary, mode)
            raw = quad["sections"](x, y, 8, ra)
            values = np.array([measure(raw, common, parent, k) for k in (kc[parent], kf)])
            full = scale["pressure"](np.column_stack([raw[:, 0], raw[:, 1] * kf]))
            calculated[mode] = values, float(raw[common, 2].max()), full
        cube[idx], peak, fine_full = calculated[mode]
        gaps.append(peak)
    # 最後の組合せで、全節点の形・変位と全対象域の面圧を独立に照合。
    for nodes, parts in ((first, primary), (other, secondary)):
        if not np.allclose(mix(parts, (1,) * 4), b.x[nodes] + b.f["displacement", 0][j][nodes], rtol=0, atol=1e-12):
            raise ValueError("全項を加えた位置が細格子と一致しません")
    base = dict(
        first_MPa=scale["pressure"](a.calc(key, i, 0)),
        second_MPa=scale["pressure"](b.calc(key, j, 0)),
        coarse_8_MPa=scale["pressure"](a.section(key, i, 8)),
        fine_8_MPa=fine_full,
    )
    # 既存の一方向分解と同じ評価順序の両端を別途計算する。
    actual = b.section(key, j, 8)
    raw = actual.copy()
    raw[:, 1] /= kf
    old, _ = measure(raw, common, parent, kc[parent])
    group, restricted = measure(raw, common, parent, kf)
    if not np.isclose(scale["pressure"](actual), fine_full, atol=1e-9, rtol=1e-8, equal_nan=True):
        raise ValueError("接触対象域全体の面圧が一致しません")
    base.update(parent_k_MPa=old, grouped_MPa=group, restricted_MPa=restricted)
    return dict(
        **base,
        **bound,
        **summarize(cube, base),
        gap_limit_mm=limit,
        max_sample_gap_mm=max(gaps),
        over_limit=sum(v > limit for v in gaps),
        **{"gap" + format(k, "04b") + "_mm": v for k, v in enumerate(gaps)},
        **{"p" + format(k, "06b") + "_MPa": q for k, q in enumerate(cube.ravel())},
    )


def records(a, b, steps=None):
    c, f = a.d.case, b.d.case
    if (
        not c.volar
        or scale["numerical_axis"](c, f) != "level"
        or c.level >= f.level
        or c.fds_edges != "base"
        or c.central_grid != "nested"
    ):
        raise ValueError("掌側の立体で、面内分割のみが異なる順序付きの組が必要です")
    lift = Transfer(a.d, b.d)
    for _, p, q, *_ in b.par.values():
        if not lift.use[p].all() or not lift.use[q].all():
            raise ValueError("主面または相手面の補間に必要な節点がありません")
    reference = lift.split(a.x, b.x)
    parents = {k: scale["parent_ids"](a, b, k) for k in a.par}
    for (name, i), (target, j) in zip(a.frames(steps), b.frames(steps), strict=True):
        if name != target:
            raise ValueError("共通角度の対応が異なります")
        motion = lift.split(a.f["displacement", 0][i], b.f["displacement", 0][j])
        for key, parent in parents.items():
            yield dict(
                first=c.key,
                second=f.key,
                phase="flexion" if name[0] == "f" else "extension",
                angle_deg=float(name[1:]),
                contact=key,
                **at_pose(a, b, reference, motion, parent, key, i, j),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("coarse", type=Path)
    p.add_argument("fine", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", help="例 f41,f89,e24。省略した場合は全指定角度")
    a = p.parse_args()
    steps = a.steps.split(",") if a.steps else None
    if a.out.exists() or steps and len(set(steps)) != len(steps):
        p.error("新規の出力先と重複しない指定姿勢が必要です")
    models = [quad["Frozen"](k) for k in (a.coarse, a.fine)]
    rows = []
    for i, r in enumerate(records(*models, steps)):
        rows.append(r)
        if i % 40 == 0:
            print(i, r["phase"], r["angle_deg"], flush=True)
    if not rows or steps and len(rows) != len(models[0].par) * len(steps):
        raise ValueError("全ての接触対で指定姿勢を再現してください")
    a.out.mkdir(parents=True)
    path = a.out / "exchange.csv"
    with path.open("x", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows([{k: v if isinstance(v, str) or np.isfinite(v) else None for k, v in r.items()} for r in rows])
    inputs = [dict(key=m.d.case.key, xplt=m.info["files"]["solve.xplt"]) for m in models]
    info = dict(inputs=inputs, axes=labels, steps=steps, order=8, rows=len(rows), sha256=worker.digest(path))
    (a.out / "exchange.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(len(rows), "rows", sum(r["defined"] for r in rows), "complete")


if __name__ == "__main__":
    main()
