"""付着開始線に接する最初の一列だけを長手方向に分け、釣り合いと低 J の分布を照合する。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, rim_depth, rim_extent, rim_integration, rim_subcells

depth = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-depth.py")))
layers, jump, path, io = (depth[k] for k in ("layers", "jump", "path", "io"))


def options(opts, m):
    if not opts.get("bonded_columns"):
        raise ValueError("自由側と接着側を同時に扱う必要があります")
    return opts | dict(layers=len(m.mount) - 1, bonded_columns=opts["bonded_columns"] + m.bond_split - 1)


def geometry(old, new, x, opts):
    """支持層と中央索の共有面は一緒に細分する。探索の両端は同一の材料点。"""
    a, b = (options(opts, m) for m in (old, new))
    for k in ("columns", "bonded_columns"):

        def end(m, p, k=k):
            return m.columns[m.rim + (-p[k] if k == "columns" else p[k])]

        if end(old, a) != end(new, b):
            raise ValueError("壁面を探索する区間が変わっています")
    y = new.lift_bond(old, x)
    nodes = np.searchsorted(new.columns, old.columns)
    if (
        not np.array_equal(x[old.grid], y[new.grid[:, :, nodes]])
        or not np.array_equal(x[old.mount], y[new.mount[:, :, nodes[old.rim :] - new.rim]])
        or not np.allclose(y[new.bottom], new.X[new.bottom], atol=1.0e-12, rtol=0)
    ):
        raise ValueError("追加節点以外で初期値か骨側の指定位置が変わりました")
    y[new.bottom] = new.X[new.bottom]
    return y


def tendon(old, new, x, y):
    """同じ変形場で中央索の2点則の影響だけを粗い節点へ戻して集計する。"""
    q, r = (rim_integration.integrate(m.blocks[0], z, m.laws[0], m.blocks[0].rule) for m, z in ((old, x), (new, y)))
    k, h, _ = rim_depth.intervals(old.columns, new.columns)
    if not np.array_equal(
        old.blocks[0].axis.reshape(*old.blocks[0].shape, 3)[:, :, k],
        new.blocks[0].axis.reshape(*new.blocks[0].shape, 3),
    ) or not np.isclose(q.volume.sum(), r.volume.sum(), rtol=1.0e-12, atol=0):
        raise ValueError("中央索の体積または線維方向が変わりました")
    u = r.nodal[new.grid]
    force = np.zeros_like(q.nodal)
    np.add.at(force, old.grid[:, :, :-1][:, :, k], u[:, :, :-1] * (1 - h[:, None]))
    np.add.at(force, old.grid[:, :, 1:][:, :, k], u[:, :, :-1] * h[:, None])
    force[old.grid[:, :, -1]] += u[:, :, -1]
    return dict(
        change_N_mm=r.energy.sum() - q.energy.sum(),
        projected_force_N=np.linalg.norm(force - q.nodal),
        peak_force_N=np.linalg.norm(force - q.nodal, axis=1).max(),
    )


def sites(series):
    rows = []
    for i, (m, _, p, _) in enumerate(series):
        q, left = rim_depth.site(m, p)
        for j, (g, y, _, metrics) in enumerate(series):
            d = rim_depth.field(g, y, q, left, tensor=True)
            if (
                d["J"] <= 0
                or not np.allclose(d["reference_mm"], p["reference_mm"], rtol=0, atol=1e-11)
                or d["shear_MPa"] > metrics["upper_MPa"] + 1.0e-6
                or i == j
                and not np.isclose(d["shear_MPa"], p["shear_MPa"], rtol=1.0e-8, atol=1.0e-8)
            ):
                raise ValueError("せん断応力の最大点または体積比が不一致です")
            rows.append(
                dict(
                    site=i,
                    model=j,
                    element=d["element"],
                    s=q[0],
                    width=q[1],
                    depth=q[2],
                    limits="".join("-" if a else "+" for a in left),
                    J=d["J"],
                    min_stretch=d["stretches"][-1],
                    max_stretch=d["stretches"][0],
                    shear_MPa=d["shear_MPa"],
                    **rim_depth.shear_parts(g, q, d),
                )
            )
    return rows


def volumes(m, x):
    g = m.blocks[1]
    values = []
    for limit in (0.05, 0.1, 0.2):
        v = rim_extent.extent(g.reference, x[g.cells], limit)
        # 最初の一列は追加節点を入れる前の長さで比較する。
        sub = v.reference.reshape(*g.shape, 2)[:, :, : m.bond_split]
        values.append(
            dict(
                columns=m.bond_split,
                limit=limit,
                boxes=v.boxes,
                level=v.level,
                initial_lower_mm3=v.reference[:, 0].sum(),
                initial_upper_mm3=v.reference[:, 1].sum(),
                current_lower_mm3=v.current[:, 0].sum(),
                current_upper_mm3=v.current[:, 1].sum(),
                first_lower_mm3=sub[..., 0].sum(),
                first_upper_mm3=sub[..., 1].sum(),
            )
        )
    return values


def contacts(m, opt):
    kw = dict(opt)
    kw.pop("audit")
    return fold.wall_contacts(m.X, m.grid, m.mount, **kw)


def solve(study, m, opts, plan, x, mu, info, dest, verbose):
    config = options(opts, m)
    if info.get("finite_ridges"):
        config["finite_ridges"] = True
    if info.get("finite_edges"):
        config["finite_edges"] = True
    if info.get("shared_normals"):
        config["shared_normals"] = True
    contact = contacts(m, config)
    if mu is None:
        mu = np.zeros(len(contact.ids))
    sig = depth["details"](study, m, contact, config, plan, x, mu, info, dest, verbose)
    del contact
    data = layers["verify"](dest, sig, info, study, m, plan, config, True)
    return (m, *data), sig


def run(a):
    base, h, opts, _, _, _, cfg, frames, study = jump["history"](a, with_study=True)
    origins = {i: (row, x) for i, _, _, row, x, _ in frames}
    del h, frames
    src = worker.digest(a.history / "diagnostic.json")
    head, record = layers["match"](a.depth, src, cfg, origins)
    i = head["step"]
    origin = origins[i][1]
    settings, old, _, original = layers["reconstruct"](a.depth, study, base, head, origin)
    x, p, metrics = layers["verify"](a.depth / "fine", head["fine"], record, study, old, original, opts, True)
    folder = a.depth / "fine"
    state = f"state-{i:03}.npz"
    files = json.loads((folder / "diagnostic.json").read_text())["files"]
    (row,) = io["read"](folder / "responses.csv")
    saved, mu, _ = path["saved"](folder / state, files[state], old.X, int(row["contact_constraints"]))
    if not np.array_equal(saved, x) or old.bond_split != 1:
        raise ValueError("長手方向の分割前の変位または格子が不正です")
    new = io["Contact"](study.parent, **settings, bond_split=a.columns)
    y = geometry(old, new, x, opts)
    full = new if a.grid == a.columns else io["Contact"](study.parent, **settings, bond_split=a.grid)
    seed = x if a.partition == "state" else rim_depth.prolong(base, old, origin)
    z = geometry(old, full, seed, opts)
    plan = rim_subcells.partition(full.blocks[1], z, head["ratio"])
    coarse, perm = rim_depth.coarsen(old, full, plan, longitudinal=True)
    a0 = rim_depth.audit(old, full, coarse, plan, perm, x, geometry(old, full, x, opts))
    if new is full:
        fine = plan
    else:
        fine, order = rim_depth.coarsen(new, full, plan, longitudinal=True)
        rim_depth.audit(new, full, fine, plan, order, y, geometry(new, full, y, opts))
    t = tendon(old, new, x, y)
    info = dict(
        history=src,
        source=worker.digest(a.depth / "diagnostic.json"),
        configuration=cfg,
        step=i,
        origin=head["origin"],
        boundary=head["boundary"],
        factor=head["factor"],
        columns=a.columns,
        grid=a.grid,
        partition=a.partition,
        seed=a.seed,
        plan_before=coarse.signature(),
        plan_after=fine.signature(),
        agreement=a0,
        tendon=t,
        energy_predictor=a.energy_predictor,
        predict_separation=a.predict_separation,
        finite_ridges=a.finite_ridges or a.finite_edges or a.shared_normals,
        finite_edges=a.finite_edges or a.shared_normals,
        **(dict(shared_normals=True) if a.shared_normals else {}),
    )
    print("matched", i, len(perm), a0, t, flush=True)
    a.out.mkdir(parents=True)
    jobs.save(a.out / "input.json", info)
    one, first = solve(study, old, opts, coarse, x, mu, info, a.out / "control", a.verbose)
    if a.seed == "control":
        y = geometry(old, new, one[1], opts)
    two, second = solve(study, new, opts, fine, y, None, info, a.out / "split", a.verbose)
    series = [(old, x, p, metrics), one, two]
    track = sites(series)
    volumes_by_case = []
    for label, case in zip(("initial", "control", "split"), series, strict=True):
        v = volumes(*case[:2])
        volumes_by_case.extend(dict(case=label, **r) for r in v)
    summary = [
        dict(
            case=k,
            step=i,
            angle_deg=head["origin"]["angle"],
            boundary=head["boundary"],
            factor=head["factor"],
            columns=m.bond_split,
            grid=a.grid,
            **v,
        )
        for k, (m, _, _, v) in zip(("initial", "control", "split"), series, strict=True)
    ]
    for label, points in (("summary", summary), ("stations", track), ("volumes", volumes_by_case)):
        io["write"](a.out / (label + ".csv"), points)
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            **info,
            control=first,
            split=second,
            files={v.name: worker.digest(v) for v in a.out.iterdir() if v.is_file()},
        ),
    )
    print("checked", i, *[r["peak_MPa"] for r in summary], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", nargs=3, action="append", metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--depth", type=Path, required=True)
    p.add_argument("--columns", type=int, choices=(2, 4, 8), required=True)
    p.add_argument("--grid", type=int, choices=(2, 4, 8), help="積分点だけをさらに細かい格子で決める")
    p.add_argument("--partition", choices=("state", "origin"), default="state")
    p.add_argument("--seed", choices=("control", "original"), default="control")
    p.add_argument("--predict-separation", action="store_true")
    p.add_argument(
        "--shared-normals", action="store_true", help="横辺に続くもう一つの面でも壁の稜の法線と離隔を検査する"
    )
    p.add_argument("--finite-edges", action="store_true", help="有限な稜に加え、腱の横辺と壁の厚さ辺も検査する")
    p.add_argument("--finite-ridges", action="store_true", help="法線錐と四辺形全体の離隔を同時に確認する")
    p.add_argument("--energy-predictor", choices=("initial", "delayed"))
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.grid = a.grid or a.columns
    if a.out.exists() or len(a.case) != 4 or a.grid < a.columns:
        p.error("新しい出力先と4組の参照データ、分割数以上の積分区画が必要です")
    run(a)


if __name__ == "__main__":
    main()
