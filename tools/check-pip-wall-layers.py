"""厚さの分割と自由壁の形の対照。粗い側の解を細かい側に移して解放前の残差も測る。"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import runpy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fingersim.fem import worker

base = Path(__file__).parent
audit = runpy.run_path(str(base / "summarize-pip-bond-refinement.py"))
compression = runpy.run_path(str(base / "check-pip-compression.py"))
table = compression["table"]
METRICS = (
    "reference_volume_mm3",
    "bond_min_lower_J",
    "support_min_J",
    "support_mean_J",
    "support_max_shear_MPa",
    "trace_rms_MPa",
    "rim_max_shear_MPa",
    "central_min_lower_J",
    "site_force_x_N",
    "site_force_z_N",
    "p2_load_N",
    "p2_p95_MPa",
    "p2_area_mm2",
    "energy_N_mm",
    "support_energy_N_mm",
    "p2_penalty_N_mm",
)


def linear_map(old, new):
    """層番号に関する入れ子の Q1 補間。転置で節点力を制限する。"""
    if old < 1 or new <= old or new % old:
        raise ValueError("粗い格子の層を保つ整数倍の細分が必要です")
    z = np.arange(new + 1) / (new // old)
    return np.maximum(1 - np.abs(z[:, None] - np.arange(old + 1)), 0)


def apply(P, values):
    return np.einsum("ij,j...->i...", P, values)


def same(a, b, msg):
    if np.shape(a) != np.shape(b) or not np.allclose(a, b, rtol=0, atol=2e-10):
        raise ValueError(f"比較対象で異なる {msg}")


@dataclass
class Trial:
    meta: dict
    row: dict
    uid: str
    X: np.ndarray
    x: np.ndarray
    g: np.ndarray
    m: np.ndarray

    @property
    def S(self):
        return len(self.m) - 1

    @property
    def shape(self):
        return self.meta.get("wall_layers") or self.S

    def fixed(self, second):
        same(self.X[self.g], second.X[second.g], "中央索の基準形状")
        same(self.X[self.m[[0, -1]]], second.X[second.m[[0, -1]]], "両接着面の形状")
        for a, b in ((self.g[:, :, 0], second.g[:, :, 0]), (self.m[0], second.m[0])):
            if not np.array_equal(self.x[a], second.x[b]):
                raise ValueError("切断面または骨側の変位が異なります")

    def values(self):
        return {k: float(self.row[k]) for k in METRICS}


def read(folder, verified, parents):
    options, _, x, row, uid = compression["choose"](folder, verified, identify_rejected=True)
    meta = json.loads((folder / "source.json").read_text())
    if (
        meta["parent_fields"] not in parents
        or row["parent_xplt"] != meta["parent_xplt"]
        or not meta["recess"]
        or not meta["p2_order"]
    ):
        raise ValueError("親試験または支持条件が異なります")
    with np.load(folder / "fields.npz", allow_pickle=False) as data:
        t = Trial(meta, row, uid, data["reference"], x, data["grid"], data["mount"])
    parent = json.loads((parents[meta["parent_fields"]] / "source.json").read_text())
    if parent["parent"]["xplt_sha256"] != meta["parent_xplt"] or t.S != meta["support"]:
        raise ValueError("親変位または支持層数の不一致")
    key = {k: v for k, v in options.items() if k not in ("parent_fields", "support", "wall_layers")}
    key.update(parent=meta["parent_xplt"], resolution=meta["resolution"], modulus=parent["case"]["modulus"])
    return tuple(key.items()), t


def released(a, b, parent):
    """同じ材料域。粗い解の延長に残る力を、新旧の自由度と仮想仕事で確認。"""
    P = linear_map(a.S, b.S)
    same(apply(P, a.X[a.m]), b.X[b.m], "支持層の基準配置")
    same(float(a.row["reference_volume_mm3"]), float(b.row["reference_volume_mm3"]), "基準体積")
    model = audit["api"]["Refined"](audit["read"](parent), **audit["model_options"](b.meta))
    for left, right in ((model.X, b.X), (model.grid, b.g), (model.mount, b.m)):
        if not np.array_equal(left, right):
            raise ValueError("細かい側の格子を復元できません")
    trial = np.empty_like(b.X)
    trial[b.g] = a.x[a.g]
    trial[b.m[:-1]] = apply(P, a.x[a.m])[:-1]
    state = model.evaluate(trial, tangent=False)
    same(state.pressure[:, 3].sum(), float(a.row["p2_penalty_N_mm"]), "延長した解の接触エネルギー")
    force = state.internal + state.contact
    # 接着面の力は中央索側と支持層側の和。支持層の制限に含め、二重に足さない。
    keep = np.ones(len(force), dtype=bool)
    keep[model.cut] = False
    keep[b.m] = False
    projected = apply(P.T, force[b.m])[1:]
    old_norm = np.hypot(np.linalg.norm(projected), np.linalg.norm(force[keep]))
    new_rows = np.arange(1, b.S)[np.arange(1, b.S) % (b.S // a.S) != 0]
    new_force = force[b.m[new_rows]]
    # 任意の粗い仮想変位。骨側の変位はゼロ。接着面を含めて共役性を調べる。
    v = a.x[a.m] - a.X[a.m]
    same(np.sum(apply(P, v) * force[b.m]), np.sum(v[1:] * projected), "仕事の共役性")
    W = state.volume[:, 1].sum()
    return dict(
        fine_residual_N=state.error,
        restricted_residual_N=old_norm,
        added_residual_N=np.linalg.norm(new_force),
        added_near_fraction=np.sum(new_force[:, :, 0] ** 2) / np.sum(new_force**2) if np.any(new_force) else 0.0,
        quadrature_N_mm=W - float(a.row["energy_N_mm"]),
        relaxation_N_mm=float(b.row["energy_N_mm"]) - W,
        displacement_mm=np.linalg.norm(trial - b.x, axis=1).max(),
        shared_motion_mm=np.linalg.norm((trial - b.x)[b.m[-1]], axis=-1).max(),
        final_residual_N=float(b.row["residual_N"]),
    )


def partition(left, held, right):
    """新しい支持層数で形を固定した中間試験を経る、一方向の差分。"""
    for k in METRICS:
        a, b, c = (t[k] for t in (left, held, right))
        if not all(np.isfinite([a, b, c])):
            raise ValueError("欠落値があります")
        yield dict(metric=k, coarse=a, held=b, fine=c, total=c - a, layers=b - a, shape=c - b)


def compare(inputs, verified, parents):
    groups = {}
    excluded = []
    for folder in inputs:
        key, t = read(folder, verified, parents)
        group = groups.setdefault(key, {})
        if (t.S, t.shape) in group:
            raise ValueError(f"試験の重複 {folder}")
        group[t.S, t.shape] = t
    releases, changes = [], []
    for key, group in sorted(groups.items()):
        sizes = sorted({s for s, q in group})
        if len(sizes) < 2 or set(group) != {(s, q) for s in sizes for q in sizes if q <= s}:
            raise ValueError(f"同じ自由壁を保つ中間試験に不足があります {key}")
        for i, j in itertools.combinations(sizes, 2):
            a, b, c = group[i, i], group[j, i], group[j, j]
            for other in (b, c):
                a.fixed(other)
            labels = dict(key) | dict(first=i, second=j, source=a.uid, held_source=b.uid, target=c.uid)
            # 試験自体の欠落はエラー。実施済みで単独検査が不合格なら組全体を除外して理由を残す。
            why = [t.meta["violations"] for t in (a, b, c)]
            if any(why):
                excluded.append(
                    labels
                    | dict(coarse_reason=" ".join(why[0]), held_reason=" ".join(why[1]), fine_reason=" ".join(why[2]))
                )
                continue
            effect = released(a, b, parents[b.meta["parent_fields"]])
            releases.append(labels | effect)
            for row in partition(a.values(), b.values(), c.values()):
                changes.append(labels | row)
            print(
                i,
                j,
                a.meta["length"],
                a.meta.get("distortion", 0),
                effect["fine_residual_N"],
                effect["restricted_residual_N"],
                flush=True,
            )
    return releases, changes, excluded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--parents", nargs="+", type=Path, required=True)
    p.add_argument("--verified", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    verified = {r["responses_sha256"]: r for f in a.verified for r in table(f / "bond-trials.csv")}
    parents = {worker.digest(f / "fields.npz"): f for f in a.parents}
    released_rows, deltas, excluded = compare(a.inputs, verified, parents)
    a.out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("excluded", excluded), ("residual", released_rows), ("effects", deltas)):
        if not rows:
            continue
        with (a.out / f"wall-{name}.csv").open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows))
    if not released_rows:
        raise SystemExit("検査を通った対照がありません")


if __name__ == "__main__":
    main()
