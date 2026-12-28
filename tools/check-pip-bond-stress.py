"""中央索と支持層の接着面で材料から求めた面力の差を調べる。節点力の釣り合いとは別の診断。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip.bond_stress import Interface, compare
from fingersim.fem.pip.interphase import Bond
from fingersim.fem.pip.study import plan
from fingersim.fem.pip.support import support_base


def rows(path, orders, cases, peaks_only):
    meta = json.loads((path / "source.json").read_text())
    if meta["hashes"] != {n: worker.digest(path / n) for n in ("junction.csv", "fields.npz")}:
        raise ValueError("局所計算の一次データが異なります")
    c = Bond(**meta["case"])
    if not c.support:
        raise ValueError("接着面の両側に材料が必要です")
    n = meta.get("support_resolution", 8)
    src = meta["parent"]
    base = cases[src["parent"]]
    if (
        base.layers != 2
        or base.section_order != 4
        or base.central_mount != "footprint"
        or base.support_layers != src["parent_support"]
        or not src["matched"]
        or src["parent_status"] != "completed"
        or src["contact_load_N"] != 0
        or src.get("support_resolution", 8) != base.support_resolution
        or c.stride != src["stride"]
        or c.cells > src["columns"]
    ):
        raise ValueError("切断端を採用できない親の試験です")
    with (path / "junction.csv").open() as f:
        trial = list(csv.DictReader(f))
    with np.load(path / "fields.npz", allow_pickle=False) as archive:
        X, grid, mount, x, force = (archive[k] for k in ("reference", "grid", "mount", "positions", "site_force"))
    count = len(base.times)
    k = 4 // c.stride
    if (
        grid.shape != (c.layers + 1, 12 * k + 1, (c.cells // 4 + 8) * k + 1)
        or mount.shape != (c.support + 1, 12 * k + 1, 8 * k + 1)
        or x.shape != (count, *X.shape)
        or force.shape != (count, mount.shape[2], 3)
        or len(trial) != count
        or not np.isfinite(x).all()
        or not np.isfinite(force).all()
        or not np.allclose(x[0], X, atol=1.0e-10, rtol=0)
        or not np.allclose(x[:, mount[0]], X[mount[0]], rtol=0, atol=1.0e-10)
        or not np.allclose(support_base(X[mount[-1]], n), X[mount[0]], rtol=0, atol=1.0e-10)
    ):
        raise ValueError("立体の格子または支持の基準配置が異なります")
    info = dict(
        parent=base.key,
        parent_xplt=src["xplt_sha256"],
        parent_resolution=base.support_resolution,
        support_resolution=n,
        profile=meta["profile"],
        trial=path.name,
        **meta["case"],
        accepted=not meta["violations"],
        fields_sha256=meta["hashes"]["fields.npz"],
    )
    for order in orders:
        surface = Interface(X, grid, mount, meta["profile"], c.modulus, order)
        for i in range(base.preload, count):
            if peaks_only and i != base.angles.argmax():
                continue
            r = trial[i]
            total = force[i].sum(0)
            if (
                int(r["step"]) != i
                or float(r["angle_deg"]) != base.angles[i]
                or float(r["time"]) != base.times[i]
                or r["phase"] != ("flexion" if i <= base.angles.argmax() else "extension")
                or not np.allclose(total, [float(r["site_force_" + j + "_N"]) for j in "xyz"], atol=1e-11, rtol=1e-10)
                or not 0 <= float(r["residual_N"]) < 1e-9
            ):
                raise ValueError("局所試験の端面、力または姿勢が不一致です")
            da, normal, a, b = surface.vectors(x[i])
            result = compare(da, normal, a, b, total)
            # 基準長手 1/8 と残部の寄与。いずれも全幅で評価。
            delta = da * ((a - b) ** 2).sum(-1)
            rim = surface.columns < k
            q = delta[rim].sum()
            result.update(
                rim_jump_sq=q,
                rim_fraction=q / result["jump_sq"] if result["jump_sq"] > 1e-18 else None,
                rim_area_mm2=da[rim].sum(),
                rim_rms_MPa=np.sqrt(q / da[rim].sum()),
                rest_rms_MPa=np.sqrt(delta[~rim].sum() / da[~rim].sum()),
            )
            yield dict(
                **info,
                order=order,
                step=i,
                phase=r["phase"],
                angle_deg=base.angles[i],
                nodal_residual_N=r["residual_N"],
                nodal_resultant_jump_N=r["junction_force_error_N"],
                **result,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--orders", nargs="+", type=int, choices=(2, 4, 8, 16), default=[4, 8])
    p.add_argument("--peak-only", action="store_true", help="最大屈曲姿勢だけを照合する")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if len(set(a.orders)) != len(a.orders):
        p.error("次数が重複しています")
    cases = {c.key: c for c in (plan("support") | plan("fitting")).values()}
    seen = set()
    with a.out.open("x", newline="") as f:
        table = None
        for path in a.paths:
            data = list(rows(path, a.orders, cases, a.peak_only))
            if table is None:
                table = csv.DictWriter(f, list(data[0]), lineterminator="\n")
                table.writeheader()
            key = tuple(data[0][k] for k in ("parent", "support_resolution", "trial"))
            if key in seen:
                raise ValueError("重複した試験です")
            seen.add(key)
            table.writerows(data)
            f.flush()
            print(*key, len(data), max(r["rms_MPa"] for r in data), flush=True)


if __name__ == "__main__":
    main()
