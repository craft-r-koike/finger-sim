"""中央索を切り出した局所試験で、法線荷重の位置と基節骨上の投影点を照合する。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, xplt
from fingersim.fem.pip.bone_control import control, original_edges
from fingersim.fem.pip.edge_contact import Contact, Ridges, norm
from fingersim.fem.pip.mechanics import reference_volume
from fingersim.fem.pip.pressure import pressure_interval, verify_rules
from fingersim.fem.pip.submodel import verify_output
from fingersim.fem.solid import Solid

window = runpy.run_path(str(Path(__file__).with_name("check-pip-window.py")))
quad = runpy.run_path(str(Path(__file__).with_name("check-pip-quadrature.py")))


def geometry(d):
    if d.case.mu or d.case.bone_level or not d.case.tensor_penalty or d.case.section_order != 4:
        raise ValueError("基準の骨面、無摩擦、法線係数補正、区間 4 点が必要です")
    p, q = [side[0] - 1 for side in d.contacts["p1_dorsal"]]
    p, q = p.reshape(-1, 4), q.reshape(-1, 3)
    X = np.concatenate([v[0] for v in d.pieces.values()])
    volume = reference_volume(Solid(d.sheets["central"].reference[None], None))[0].ravel()
    scale = float(d.contact[0].findtext("penalty"))
    E = float(d.mat.find("material[@name='central']/solid/E").text)
    k = quad["stiffness"](X[p], 4, E * scale, volume, True)
    return X, p, q, Ridges.from_mesh(X, q), k


def compare(d, f, step, cols, start, data, order, surface=None):
    X, p, q, ridges, k = data
    x = X + f["displacement", 0][step]
    if not np.array_equal(x[q], X[q]):
        raise ValueError("基節骨の固定が失われました")
    pts = quad["sections"](x[p], x[q], order, mapping=True)
    raw_area = f["fs contact area", 1][step, :, 0].astype(float)
    raw_load = f["fs normal load", 1][step, :, 0].astype(float)
    raw_force = f["fs front contact", 0][step].astype(float)
    raw = pressure_interval(raw_area, raw_load)
    if not len(pts) and raw is None:
        return None, None, None
    if not len(pts) or raw is None:
        raise ValueError("再投影で接触の有無が変わりました")
    sample = Contact.project(x, p, q, ridges, k, pts)
    actual = sample.summary(ridges)
    reference = sample.distance if surface is None else original_edges(surface, sample.target, pts[:, 6], pts[:, 7])
    actual["original_edge_mm"] = (sample.load @ reference) / sample.load.sum()
    area = np.bincount(sample.primary, sample.area, minlength=len(p))
    force = np.bincount(sample.primary, sample.load, minlength=len(p))
    rec = pressure_interval(area, force)
    subcols = d.sheets["central"].nodes.shape[2] - 1

    def original(face):
        i, j = divmod(int(face) - 1, subcols)
        return i * cols + start + j + 1

    row = dict(
        order=order,
        samples=len(pts),
        solver_load_N=raw_load.sum(),
        solver_area_mm2=raw_area.sum(),
        solver_p95_MPa=raw["p95_MPa"],
        solver_face=original(raw["face_id"]),
        p95_MPa=rec["p95_MPa"],
        face=original(rec["face_id"]),
        max_face_load_error_N=abs(force - raw_load).max(),
        max_face_area_error_mm2=abs(area - raw_area).max(),
        max_node_error_N=norm(sample.force - raw_force).max(),
        tissue_faces=len(np.unique(sample.primary)),
        bone_faces=len(np.unique(sample.target)),
        **actual,
    )
    if not np.isfinite(list(row.values())).all():
        raise ValueError("再投影の荷重または面積が不正です")
    return row, sample, reference


def trial(ref, folder, reports, out, writer, by_edge, poses, plots):
    spec = json.loads((folder / "case.json").read_text())["case"]
    if spec["parent"] != ref.source["xplt_sha256"]:
        raise ValueError("端面の運動を与えた親が異なります")
    d, motion = window["deck"](ref, spec)
    meta, info, raw = verify_output(folder, d, spec)
    sha = info["files"]["solve.xplt"]
    rows = reports.pop(sha)
    if info["returncode"] or [int(row["step"]) for row in rows] != list(range(len(ref.case.angles))):
        raise ValueError("切り出し試験が未完了または局所検査の姿勢が不足しています")
    d.set_steps(*xplt.state_times(raw / "solve.xplt", d.times))
    log = (raw / "solve.log").read_text(errors="replace")
    verify_rules(d, log)
    if not jobs.equilibrium_residual(log, d.times)["ok"]:
        raise ValueError("反復の未収束")
    f = xplt.read(raw / "solve.xplt", d.times, deck=d)
    ids = d.sheets["central"].nodes[:, :, [0, -1]] - 1
    if np.max(abs(motion - f["displacement", 0][d.base_indices][:, ids])) > 6e-6 or np.any(f["fs normal load", 3]):
        raise ValueError("端面の運動または中節骨の非接触の不一致")
    surface = control(spec["bone_parts"], spec["pn"]) if "bone_parts" in spec else None
    data = geometry(d)
    X, _, q, ridges, _ = data
    start, _ = window["span_indices"](ref, spec["span"])
    recorded = set()
    for n, (idx, audit) in enumerate(zip(d.base_indices, rows, strict=True)):
        if (
            audit["input_sha256"] != meta["input_sha256"]
            or audit["parent_xplt_sha256"] != spec["parent"]
            or audit["parent"] != ref.case.key
            or audit["accepted"] != "True"
            or audit["violations"]
            or float(audit["angle_deg"]) != d.case.angles[n]
            or int(audit["layers"]) != d.case.layers
            or audit["spacing"] != d.case.layer_spacing
            or int(audit.get("bone_parts", 1)) != spec.get("bone_parts", 1)
            or float(audit.get("pn", 0)) != spec.get("pn", 0)
            or float(audit.get("penalty", 1)) != d.case.penalty
        ):
            raise ValueError("局所の単独検査を通過した同じ入力と指定姿勢が必要です")
        if n < d.case.preload:
            continue
        phase = "flexion" if n <= d.case.angles.argmax() else "extension"
        pose = f"{phase[0]}{d.case.angles[n]:g}"
        if phase != audit["phase"]:
            raise ValueError("屈伸の向きの不一致")
        if poses and pose not in poses:
            continue
        recorded.add(pose)
        key = dict(
            parent=ref.case.key,
            bone_parts=spec.get("bone_parts", 1),
            pn=spec.get("pn", 0),
            parent_xplt_sha256=spec["parent"],
            xplt_sha256=sha,
            span=spec["span"],
            level=d.case.level,
            layers=d.case.layers,
            spacing=d.case.layer_spacing,
            penalty=d.case.penalty,
            phase=phase,
            angle_deg=d.case.angles[n],
            step=n,
        )
        for order in (4, 8):
            result, sample, reference = compare(d, f, idx, ref.load.shape[2], start, data, order, surface)
            if sample is None:
                if audit["p95_MPa"] or float(audit["load_N"]):
                    raise ValueError("非接触時の出力不一致")
                writer.writerow({**key, "order": order, "samples": 0, "load_N": 0, "area_mm2": 0})
                continue
            if int(audit["face_id"]) != result["solver_face"] or any(
                not np.isclose(float(audit[name]), result["solver_" + name], rtol=1e-11, atol=1e-12)
                for name in ("load_N", "area_mm2", "p95_MPa")
            ):
                raise ValueError("試験表と主面ごとの一次出力が不一致です")
            writer.writerow({**key, **result})
            for line in sample.edges(ridges):
                by_edge.writerow(dict(**key, order=order, **line))
            if pose in plots and order == 4:
                np.savez_compressed(
                    out / f"{folder.name}-{pose}.npz",
                    xplt_sha256=sha,
                    pose=pose,
                    triangles=X[q],
                    tri_ids=sample.target,
                    positions=sample.position,
                    load=sample.load,
                    area=sample.area,
                    edge_mm=sample.distance,
                    original_edge_mm=reference,
                    angles=ridges.angles[sample.edge],
                    tissue_mm=sample.tissue_distance,
                )
    if not recorded or set(poses).difference(recorded) or set(plots).difference(recorded):
        raise ValueError("指定姿勢が存在しません")
    print(folder.name, len(recorded), flush=True)


def write(stream, fields):
    columns = "parent parent_xplt_sha256 xplt_sha256 span level layers spacing penalty phase angle_deg step order bone_parts pn"
    table = csv.DictWriter(stream, (columns + " " + fields).split(), lineterminator="\n")
    table.writeheader()
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("batch", type=Path)
    parser.add_argument("checks", type=Path, help="check-pip-window.py の --collect の出力")
    parser.add_argument("--poses", nargs="+", default=[], help="f66 e66 など。既定では往復全指定姿勢")
    parser.add_argument("--plots", nargs="+", default=[], help="基節骨上の点を NPZ に残す姿勢")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ref = window["read_reference"](args.parent, penalties=True)
    if json.loads((args.batch / "source.json").read_text()) != ref.source:
        raise ValueError("親の一次出力の不一致")
    lookup = {}
    with args.checks.open() as stream:
        for row in csv.DictReader(stream):
            lookup.setdefault(row["xplt_sha256"], []).append(row)
    args.out.mkdir(parents=True, exist_ok=False)
    with (
        (args.out / "sites.csv").open("x", newline="") as summary,
        (args.out / "edges.csv").open("x", newline="") as edges,
    ):
        writer = write(
            summary,
            "samples solver_load_N solver_area_mm2 solver_p95_MPa solver_face p95_MPa face max_face_load_error_N "
            "max_face_area_error_mm2 max_node_error_N tissue_faces bone_faces load_N area_mm2 effective_area_mm2 "
            "center_x_mm center_y_mm center_z_mm bone_edge_mm bone_vertex_mm tissue_edge_mm turn_deg convex_share "
            "max_position_error_mm original_edge_mm",
        )
        by_edge = write(edges, "edge turn_deg load_N area_mm2 bone_edge_mm")
        for name in json.loads((args.batch / "batch.json").read_text())["jobs"]:
            trial(ref, args.batch / name, lookup, args.out, writer, by_edge, args.poses, args.plots)
    if lookup:
        raise ValueError("局所の検査表に未照合の試行があります")


if __name__ == "__main__":
    main()
