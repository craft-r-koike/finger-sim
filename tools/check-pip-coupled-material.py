"""同じ親立体上で、変形の差と体積平均の測り方を分離する。"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip import constitutive, pressure_split

source = Path(__file__).parent
loop = runpy.run_path(str(source / "check-pip-loop.py"))
pressure = runpy.run_path(str(source / "check-pip-coupled-pressure.py"))
viewer = runpy.run_path(str(source / "render-pip-coupled-pressure.py"))
same = pressure["same"]
parts = (*loop["tendons"], "a3")


def mask(X, transverse):
    """従来の中心判定。腱では長手方向 ±3 mm に中心がある要素、A3 では全要素。"""
    dims = tuple(np.subtract(X.shape[:3], 1))
    if transverse:
        return np.ones(np.prod(dims), bool)
    mid = X[len(X) // 2, :, :, 0]
    x = (mid[1:, 1:] + mid[:-1, 1:] + mid[1:, :-1] + mid[:-1, :-1]) / 4
    return np.broadcast_to(abs(x) <= 3, dims).ravel()


def material_lines(points, transverse):
    """節点順は長手、幅、厚み。セルの向かい合う二面の中心を結ぶ。"""
    i, j = ([2, 3, 6, 7], [0, 1, 4, 5]) if transverse else ([1, 2, 5, 6], [0, 3, 4, 7])
    return np.mean(points[:, i] - points[:, j], axis=1)


def values(F, axis, mat, weights, direction, reference):
    """要素の中心線と平均 Cauchy 応力を用いる主測定と、材料軸で GP ごとに測る対照。"""
    sigma, _ = constitutive.response(F, axis, *mat)
    determinant, length, axial, _ = constitutive.gauss_components(F, axis, sigma)
    span = np.linalg.norm(direction, axis=-1)
    if np.any(span <= 0):
        raise ValueError("材料線がつぶれています")
    u = direction / span[:, None]
    s = np.einsum("ij,ijk,ik->i", u, sigma.mean(1), u)
    den = weights.sum(1)
    if np.any(den <= 0) or not np.isfinite(determinant).all():
        raise ValueError("積分点の体積が不正です")
    return dict(
        fiber_strain=span / reference - 1,
        axial_MPa=s,
        gp_fiber_strain=((length - 1) * weights).sum(1) / den,
        gp_axial_MPa=(axial * weights).sum(1) / den,
        tensile_fraction=((length > 1) * weights).sum(1) / den,
    )


class Region:
    def __init__(self, trial, name, old=None):
        model = trial.model
        self.cross = name == "a3"
        self.material = constitutive.domain_material(model.d, name)[-1]
        self.dims = tuple(np.subtract(model.grid[name].shape, 1))
        self.use = mask(model.X[model.grid[name]], self.cross)
        self.mask0 = self.use
        cells, grad, dv, axis, *_ = model.bodies[name]
        if old is not None:
            ids = np.arange(len(old.use)).reshape(old.dims)
            for i, (n, m) in enumerate(zip(self.dims, old.dims, strict=True)):
                if n % m:
                    raise ValueError("子要素が親要素を分割していません")
                ids = ids.repeat(n // m, i)
            self.mask0 = old.use[ids.ravel()]
            same(axis, old.all_axes[ids.ravel()], "初期材料軸")
            same(np.bincount(ids.ravel(), weights=dv.sum(1)), old.volume, "親要素体積")
            same(self.material, old.material, "材料")
        self.all_axes = axis
        self.volume = dv.sum(1)
        if not self.mask0.any() or not self.use.any():
            raise ValueError("評価領域が空です")
        where = self.mask0 | self.use
        self.ids, self.axis, self.grad, self.dv = cells[where], axis[where], grad[where], dv[where]
        self.p = model.X[self.ids]
        self.length = np.linalg.norm(material_lines(self.p, self.cross), axis=1)
        self.weights = np.stack([self.mask0[where], self.use[where]]) * self.volume[where]
        self.v0, self.v1 = self.weights.sum(axis=1)
        self.changed = np.abs(self.weights[0] - self.weights[1]).sum()

    def measure(self, x):
        points = x[self.ids]
        F = np.eye(3) + (points - self.p).transpose(0, 2, 1)[:, None] @ self.grad
        fields = values(F, self.axis, self.material, self.dv, material_lines(points, self.cross), self.length)
        return {k: (self.weights @ v) / self.weights.sum(1) for k, v in fields.items()}


def effects(initial, options):
    """元の集計から細格子へ移す差をまず引き、残り三つを全順序で交換する。"""
    if not np.isfinite(options).all() or not np.isfinite(initial):
        raise ValueError("比較する材料場の値が欠けています")
    if np.shape(options) != (2, 2, 2):
        raise ValueError("全組合せが必要です")
    terms = pressure_split.path_terms(options, ("common", "detail", "region"), unit="")
    out = dict(
        first_value=initial,
        second_value=options[1, 1, 1],
        difference=options[1, 1, 1] - initial,
        sampling=options[0, 0, 0] - initial,
        first_fixed=options[0, 0, 0],
        second_fixed=options[1, 1, 0],
        fixed_difference=options[1, 1, 0] - options[0, 0, 0],
        **terms,
    )
    same(out["difference"], out["sampling"] + sum(terms[k] for k in ("common", "detail", "region")), "測定と運動の寄与")
    return out


def analyze(parent, trials, first, second, selected):
    trial, eps, _, _ = parent
    lookup = {(name, row["source"]): "True" for name, (row, history) in trials.items()}
    a, b = [pressure["Trial"](path, trial, eps, lookup) for path in (first, second)]
    axis = pressure["variation"](a, b)
    if axis == "fdp_axis" or a.params["fdp_axis"] != "parent":
        raise ValueError("同じ初期材料軸を使った一軸の細分が必要です")
    one, two = [trials[part.name][1] for part in (a, b)]
    steps = pressure["poses"](a, selected)
    if steps != pressure["poses"](b, selected) or (not selected and (set(steps) != set(one) or set(one) != set(two))):
        raise ValueError("両方の立体で同じ指定姿勢が必要です")
    old = {k: Region(a, k) for k in parts}
    new = {k: Region(b, k, old[k]) for k in parts}
    for j, i in enumerate(steps):
        x0 = a.xyz[i]
        p = b.lift(a, x0)
        q = b.common(a, b.xyz[i])
        r = b.xyz[i]
        for name in parts:
            reg = new[name]
            base = old[name].measure(x0)
            # 細分していない組織の追加節点に相当する変形はゼロ。
            changed = old[name].dims != reg.dims
            zero = reg.measure(p) if changed else base
            full = reg.measure(r)
            samples = [
                [zero, reg.measure(p + (r - q)) if changed else zero],
                [reg.measure(q) if changed else full, full],
            ]
            for key in base:
                cube = np.array([[v[key] for v in row] for row in samples])
                fields = effects(base[key][0], cube)
                if key in ("fiber_strain", "axial_MPa"):
                    quantity = name + "_" + key
                    same(float(one[i][quantity]), fields["first_value"], quantity)
                    same(float(two[i][quantity]), fields["second_value"], quantity)
                yield dict(
                    first=a.name,
                    second=b.name,
                    first_sha256=a.proof,
                    second_sha256=b.proof,
                    axis=axis,
                    low=a.params[axis],
                    high=b.params[axis],
                    step=i,
                    phase=one[i]["phase"],
                    angle_deg=float(one[i]["angle_deg"]),
                    part=name,
                    quantity=key,
                    volume_first_mm3=reg.v0,
                    volume_second_mm3=reg.v1,
                    changed_mm3=reg.changed,
                    **fields,
                )
        if j % 20 == 0:
            print(a.name, b.name, j, i, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--pair", type=Path, nargs=2, action="append", required=True)
    p.add_argument("--checks", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--poses", nargs="+")
    args = p.parse_args()
    identity, trials = viewer["histories"](args.checks)
    reference = pressure["pulley"]["reference"](args.parent)
    if identity != (reference[0].deck.case.key, reference[0].row["xplt_sha256"]):
        p.error("親の記録が一致しません")
    if len({(left.name, right.name) for left, right in args.pair}) != len(args.pair):
        p.error("比較する組が重複しています")
    rows = []
    for left, right in args.pair:
        data = list(analyze(reference, trials, left, right, args.poses))
        for part, key in set((v["part"], v["quantity"]) for v in data):
            q = [v for v in data if v["part"] == part and v["quantity"] == key]
            peak = max(q, key=lambda v: abs(v["difference"]))
            for v in q:
                v["peak"] = v is peak
        rows.extend(data)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    pressure["audit"]["write"](args.out, rows)
    print(len(rows), "samples")


if __name__ == "__main__":
    main()
