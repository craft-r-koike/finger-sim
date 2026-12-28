"""保存した平衡解について J が診断値を下回る体積を材料・空間の両配置で挟む。"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import rim_depth, rim_extent, rim_jump, volume

layers = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-layers.py")))
jump, io = layers["jump"], layers["io"]


def measure(g, x, plan, peak, metrics, prefix, limits, rtol):
    block = g.blocks[1]
    ref = block.reference
    cur = x[block.cells]
    q, left = rim_depth.site(g, peak)
    site = rim_depth.field(g, x, q, left)
    if site["element"] != peak["element"] or not np.isclose(site["shear_MPa"], metrics["peak_MPa"], rtol=1.0e-9):
        raise ValueError("最大点と入力結果が一致しません")
    minimum = volume.bound(*(volume.determinants(coords)[0] for coords in (ref, cur)))
    cell_volume, gp_min, counts, approx = rim_extent.samples(block, x, plan, limits)
    if minimum.lower <= 0 or minimum.upper < metrics["min_lower_J"] - 1.0e-8 or gp_min < minimum.lower - 1.0e-10:
        raise ValueError("体積比の下界が記録または積分点と矛盾します")
    axes = rim_jump.knots(g)
    arrays = dict(
        reference=ref,
        current=cur,
        cell_volume=cell_volume,
        s=axes[0],
        width=axes[1],
        depth=axes[2],
        peak=q,
        left=left,
        limits=limits,
        minimum_cell=minimum.index,
        minimum_local=minimum.location,
    )
    rows = []
    for i, limit in enumerate(limits):
        a = rim_extent.extent(ref, cur, limit, rtol=rtol)
        arrays[f"initial_{i}"] = a.reference
        arrays[f"deformed_{i}"] = a.current
        if i:
            for key in ("initial", "deformed"):
                if (arrays[f"{key}_{i - 1}"][:, 0] > arrays[f"{key}_{i}"][:, 1] + 1.0e-15).any():
                    raise ValueError("診断値を上げると体積が減少しています")
        row = dict(
            **prefix,
            **metrics,
            peak_J=site["J"],
            peak_element=site["element"],
            peak_depth=q[2],
            minimum_element=minimum.index + 1,
            minimum_upper_J=minimum.upper,
            minimum_gp_J=gp_min,
            limit=limit,
            boxes=a.boxes,
            level=a.level,
            cells_lower=int((a.reference[:, 0] > 0).sum()),
            cells_upper=int((a.reference[:, 1] > 0).sum()),
            gp_count=int(counts[i]),
        )
        for j, (key, result) in enumerate((("initial", a.reference), ("deformed", a.current))):
            lo, hi = result.sum(0)
            V = cell_volume[:, j].sum()
            if not 0 <= lo <= hi <= V * (1 + 1.0e-11) or hi - lo > rtol * hi + 1.0e-15:
                raise ValueError("体積の評価幅または範囲に不一致があります")
            row[key + "_mm3"] = V
            row[key + "_gp_mm3"] = approx[i, j]
            for label, v in (("lower", lo), ("upper", hi)):
                row[key + "_" + label + "_mm3"] = v
                row[key + "_" + label + "_fraction"] = v / V
        rows.append(row)
        print(prefix["trial"], limit, a.boxes, a.level, *a.reference.sum(0), *a.current.sum(0), counts[i], flush=True)
    return rows, arrays


def run(a):
    limits = np.array(a.limits, float)
    if not np.isfinite(limits).all() or limits[0] <= 0 or np.any(np.diff(limits) <= 0) or not 0 < a.rtol < 1:
        raise ValueError("正で昇順の診断値と相対精度が必要です")
    if a.out.exists() or len({f.name for f in a.series}) != len(a.series):
        raise ValueError("新しい保存先と重複しない試行名が必要です")
    base, h, opts, _, _, _, cfg, frames, study = jump["history"](a, with_study=True)
    origins = {i: (row, x) for i, _, _, row, x, _ in frames}
    del h, frames
    src = worker.digest(a.history / "diagnostic.json")
    hashes = {}
    outputs = {}
    rows = []
    for root in a.series:
        head, fields = layers["match"](root, src, cfg, origins)
        _, fine, common, plan = layers["reconstruct"](root, study, base, head, origins[head["step"]][1])
        x, peak, metrics = layers["verify"](root / "fine", head["fine"], fields, study, fine, plan, opts, True)
        hashes[root.name] = worker.digest(root / "diagnostic.json")
        prefix = dict(
            trial=root.name,
            step=head["step"],
            angle_deg=head["origin"]["angle"],
            material=cfg["material"],
            boundary=head["boundary"],
            factor=head["factor"],
            side=head.get("split_side", "both"),
            plan_factor=rim_depth.plan_factor(head),
            plan=common.signature()["sha256"],
        )
        values, arrays = measure(fine, x, plan, peak, metrics, prefix, limits, a.rtol)
        rows.extend(values)
        outputs[root.name] = arrays
        del fine, x
    a.out.mkdir(parents=True)
    for trial, data in outputs.items():
        np.savez_compressed(a.out / (trial + ".npz"), **data)
    io["write"](a.out / "extent.csv", rows)
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            equilibrium=True,
            history=src,
            sources=hashes,
            limits=limits.tolist(),
            rtol=a.rtol,
            files={f.name: worker.digest(f) for f in a.out.iterdir()},
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", nargs=3, action="append", metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--series", nargs="+", type=Path, required=True)
    p.add_argument(
        "--limits", nargs="+", type=float, default=(0.05, 0.1, 0.2), help="分布を調べる体積比。合否には使わない"
    )
    p.add_argument("--rtol", type=float, default=0.01)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
