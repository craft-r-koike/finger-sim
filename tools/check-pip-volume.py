"""中央索の付着部で、積分点のみでの最小体積比と HEX8 全域での上下界を比較する。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import volume
from fingersim.fem.pip.constitutive import CORNERS

TOLERANCE = 1e-8


def record(mesh, selected, gauss, before, after):
    cells = mesh[selected]
    minimum = volume.bound(before[selected], after[selected], tolerance=TOLERANCE)
    gauss_min = float(gauss[selected].min())
    if minimum.lower > gauss_min + 1e-10 or minimum.upper - minimum.lower > TOLERANCE + 1.0e-11:
        raise ValueError("体積比と積分点での評価の不一致")
    # 係数の制限とは別に、上界を与える点で座標から直接評価する。
    r = minimum.location
    num = cells[minimum.index]
    return dict(
        gauss_J=gauss_min,
        lower_J=minimum.lower,
        upper_J=minimum.upper,
        gauss_minus_upper_J=gauss_min - minimum.upper,
        iterations=minimum.iterations,
        minimum_element=int(np.flatnonzero(selected)[minimum.index]),
        u=r[0],
        v=r[1],
        w=r[2],
        on_vertex=bool(np.all((r == 0) | (r == 1))),
        nodes=num,
    )


def at_point(X, x, r):
    a = 1 + (2 * r - 1) * CORNERS
    dN = CORNERS * a[:, [1, 2, 0]] * a[:, [2, 0, 1]] / 8
    return np.linalg.det(x.T @ dN) / np.linalg.det(X.T @ dN)


def region(name, X, x, grid, rim, k, stored, rows):
    h, n, m = shape = tuple(np.subtract(grid.shape, 1))
    if min(shape) <= 0 or grid.min() < 0 or grid.max() >= len(X) or np.unique(grid).size != grid.size:
        raise ValueError("格子番号が不正です")
    a = np.stack((grid[:, :-1, :-1], grid[:, :-1, 1:], grid[:, 1:, 1:], grid[:, 1:, :-1]), -1)
    mesh = np.concatenate([a[:-1], a[1:]], -1).reshape(-1, 8)
    base, vol = volume.determinants(X[mesh])
    volume.bound(base, base)
    if vol.min() <= 0 or stored.shape != (len(x), n, m):
        raise ValueError("支持層または腱の初期形状が不正です")
    selections = {name: np.ones(len(mesh), bool)}
    if name == "central":
        col = np.arange(len(mesh)) % m
        selections["rim"] = (col >= rim - k) & (col < rim)
    for t, (frame, row) in enumerate(zip(x, rows, strict=True)):
        deformed, d = volume.determinants(frame[mesh])
        jac = d / vol
        field = jac.min(1).reshape(shape).min(0)
        if not np.allclose(stored[t], field, atol=1.0e-10, rtol=1.0e-10):
            raise ValueError("保存した積分点の体積比と不一致です")
        for part, mask in selections.items():
            data = record(mesh, mask, jac, base, deformed)
            nodes = data.pop("nodes")
            value = at_point(X[nodes], frame[nodes], np.array([data[key] for key in "uvw"]))
            gauss = row["tendon_min_J" if part == "central" else part + "_min_J"]
            if (
                abs(float(gauss) - data["gauss_J"]) > 1e-10
                or not np.isfinite(value)
                or abs(value - data["upper_J"]) > 1e-10
            ):
                raise ValueError("最小値の評価位置が不一致です")
            layer, y, z = np.unravel_index(data["minimum_element"], shape)
            yield dict(
                part=part,
                step=t,
                phase=row["phase"],
                angle_deg=row["angle_deg"],
                elements=mask.sum(),
                layer=layer,
                row=y,
                column=z,
                from_rim=z - (rim if part != "support" else 0) + data["u"],
                depth=(layer + data["w"]) / h,
                **data,
            )


def trial(path):
    meta = json.loads((path / "source.json").read_text())
    if meta["hashes"] != {n: worker.digest(path / n) for n in ("junction.csv", "fields.npz")}:
        raise ValueError("局所計算の出力が改変されています")
    with (path / "junction.csv").open() as f:
        rows = list(csv.DictReader(f))
    c = meta["case"]
    record = dict(
        parent=meta["parent"]["parent"],
        trial=path.name,
        support_resolution=meta.get("support_resolution", 8),
        **c,
        profile=meta["profile"],
        fields_sha256=meta["hashes"]["fields.npz"],
    )
    with np.load(path / "fields.npz", allow_pickle=False) as fields:
        X, x = fields["reference"], fields["positions"]
        grid, mount = fields["grid"], fields["mount"]
        rim = grid.shape[2] - mount.shape[2]
        if (
            X.ndim != 2
            or X.shape[1] != 3
            or x.shape != (len(rows), *X.shape)
            or not np.isfinite(x).all()
            or not rows
            or any(int(r["step"]) != i for i, r in enumerate(rows))
            or rim * c["stride"] != c["cells"]
            or grid.shape[0] != c["layers"] + 1
            or mount.shape[0] != c["support"] + 1
            or not np.array_equal(mount[-1], grid[0, :, rim:])
        ):
            raise ValueError("局所立体の配置・姿勢が不正です")
        for part, g in (("central", grid), ("support", mount)):
            if len(g) > 1:
                for r in region(part, X, x, g, rim, 4 // c["stride"], fields[part + "_min_J"], rows):
                    yield record | r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rejected = False
    entries = set()
    with args.out.open("x", newline="") as f:
        table = None
        for path in args.folders:
            rows = list(trial(path))
            if table is None:
                table = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
                table.writeheader()
            key = rows[0]["parent"], rows[0]["trial"], rows[0]["support_resolution"]
            if key in entries:
                raise ValueError("対照の重複")
            entries.add(key)
            worst = min(rows, key=lambda r: r["lower_J"])
            rejected |= worst["lower_J"] <= 0
            print(path.name, worst["part"], worst["angle_deg"], worst["lower_J"], flush=True)
            table.writerows(rows)
    if rejected:
        raise SystemExit("積分点以外で体積比の正値性を確認できない試行があります")


if __name__ == "__main__":
    main()
