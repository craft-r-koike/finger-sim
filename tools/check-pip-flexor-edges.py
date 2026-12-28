"""掌側で、両面の求積点の位置、面積と荷重、自由縁までの初期距離を照合。"""

from __future__ import annotations

import argparse
import csv
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip.edge_contact import Contact, material_margins, quad_weights
from fingersim.fem.pip.pressure import pressure_interval

quad = runpy.run_path(str(Path(__file__).with_name("check-pip-quadrature.py")))
INTERFACES = {"fds_radial_fdp": "fds_radial", "fds_ulnar_fdp": "fds_ulnar", "fdp_a3": "a3"}


def side(model, name, bottom, nodes, u, v, face, load, cell):
    """同じ解の表裏と面順を確認してから、法線荷重の重心と自由縁への距離を集計する。"""
    sheet = model.d.sheets[name]
    if not np.array_equal(sheet.surface(bottom).reshape(-1, 4) - 1, nodes):
        raise ValueError("材料位置と接触面の向きが不一致です")
    grid = sheet.reference[0 if bottom else -1]
    xyz, distance = material_margins(grid, bottom, name != "a3", face, u, v)
    mapped = np.einsum("ij,ijk->ik", quad_weights(u, v), model.x[nodes[face]])
    if not np.allclose(mapped, xyz, rtol=0, atol=1e-9):
        raise ValueError("自由縁に対応する材料位置が不一致です")
    force = load.sum()
    fraction = load / force
    margin = distance.min(axis=1)
    return dict(
        tissue=name,
        boundary_mm=margin @ fraction,
        cell_edge_mm=cell @ fraction,
        first_side_fraction=fraction[distance[:, 0] < distance[:, 1]].sum(),
        **{f"within_{um}_um": fraction[margin <= um / 1000].sum() for um in (25, 50, 100, 200)},
        **{f"ref_{ax}_mm": fraction @ xyz[:, i] for i, ax in enumerate("xyz")},
    )


def measure(model, step, i, key, order):
    d = model.d
    _, a, b, k, radius = model.par[key]
    x = model.x + model.f["displacement", 0][i]
    raw = model.calc(key, i, 0)
    original = pressure_interval(raw[:, 0], raw[:, 1])
    pts = quad["sections"](x[a], x[b], order, radius, mapping=True)
    prefix = dict(
        id=d.case.key,
        xplt_sha256=model.info["files"]["solve.xplt"],
        order=order,
        contact=key,
        step=step,
        angle_deg=float(step[1:]),
        solver_face=original and original["face_id"],
        solver_p95_MPa=original and original["p95_MPa"],
        solver_area_mm2=raw[:, 0].sum(),
        solver_load_N=raw[:, 1].sum(),
        samples=len(pts),
    )
    if not len(pts):
        return dict(**prefix, area_mm2=0, load_N=0)
    trace = Contact.project(x, a, b, None, k, pts)
    area = np.bincount(trace.primary, trace.area, minlength=len(a))
    load = np.bincount(trace.primary, trace.load, minlength=len(a))
    p = pressure_interval(area, load)
    total = trace.load.sum()
    primary = INTERFACES[key]
    u, v, _, _, _, _, r, s = pts.T
    record = dict(
        **prefix,
        face=p["face_id"],
        p95_MPa=p["p95_MPa"],
        area_mm2=area.sum(),
        load_N=total,
        effective_area_mm2=total**2 / (trace.load @ (trace.load / trace.area)),
        max_position_error_mm=trace.error,
        max_face_load_error_N=abs(raw[:, 1] - load).max(),
        max_face_area_error_mm2=abs(raw[:, 0] - area).max(),
    )
    for label, name, bottom, nodes, c, d0, f, cell in (
        ("primary", primary, primary != "a3", a, u, v, trace.primary, trace.tissue_distance),
        ("other", "fdp", primary == "a3", b, r, s, trace.target, trace.distance),
    ):
        # 単精度への保存と再積分だけでもほぼ同圧の二面の順位が替わり得る。
        # 求解時の面を固定した値と、順位を取り直した値を区別して残す。
        for zone, rank in (("all", None), ("p95", p), ("fixed", original)):
            if zone == "fixed" and not rank:
                continue
            m = slice(None) if rank is None else trace.primary == rank["face_id"] - 1
            if rank and not np.any(m):
                continue
            data = side(model, name, bottom, nodes, c[m], d0[m], f[m], trace.load[m], cell[m])
            record.update({f"{zone}_{label}_{k}": v for k, v in data.items()})
    if not all(np.isfinite(v) for v in record.values() if not isinstance(v, str) and v is not None):
        raise ValueError("荷重分布の値が不正です")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--poses", nargs="+", help="f0 f66 e66 など。指定しなければ全往復。")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", choices=(2, 4, 8), default=[4, 8])
    args = parser.parse_args()
    model = quad["Frozen"](args.job)
    if not model.d.case.volar or not model.d.case.section_order or not model.d.case.layers or model.d.case.reverse:
        raise ValueError("掌側の区間積分・通常向きの立体が必要です")
    rows = []
    for step, i in model.frames(args.poses):
        for key in INTERFACES:
            for order in args.orders:
                rows.append(measure(model, step, i, key, order))
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(model.d.case.key, len(rows))


if __name__ == "__main__":
    main()
