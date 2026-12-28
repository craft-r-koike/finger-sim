"""中央索の順位比較を同じ骨面上に戻し、投影位置、積分荷重と節点力を突き合わせる。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip.edge_contact import Contact
from fingersim.fem.pip.geometry import bones, rotate

fibers = runpy.run_path(str(Path(__file__).with_name("check-pip-rank-fibers.py")))
rt, strip, window = fibers["rt"], fibers["strip"], fibers["window"]


def contact_sample(patch, x, bone, z, first, cols):
    """同一の現在位置で再投影。四辺形の面積全体に荷重を塗り広げない。"""
    triangle = bone.vertices[bone.faces]
    if not np.array_equal(triangle, patch.triangles):
        raise ValueError("親の CT 骨面が異なります")
    q = strip["quad"]["sections"](x[patch.faces], triangle, patch.order, patch.radius, mapping=True)
    target = bone.faces + len(x)
    v = np.vstack((x, bone.vertices))
    s = Contact.project(v, patch.faces, target, None, patch.stiffness, q)
    f = np.max(np.linalg.norm(z.contact + s.force[: len(x)], axis=1))
    hits = s.primary
    area, load = (np.bincount(hits, w, minlength=len(patch.faces)) for w in (s.area, s.load))
    delta = np.abs(z.pressure[:, :2] - np.column_stack((area, load))).max(axis=0)
    if not f < 1e-10 or delta.max() > 1e-10:
        raise ValueError("面積・荷重・接触節点力を再現できません")
    width = patch.grid.shape[2] - 1
    out = []
    # 正の荷重を受けた骨面上の点は表示用だけを丸める。
    for j in np.flatnonzero(area > 0):
        i, k = divmod(j, width)
        row = i * cols + first + k + 1
        mask = hits == j
        if load[j] <= 0 or s.load[mask].min() < 0:
            raise ValueError("接触面の荷重の符号が不正です")
        center = (s.load[mask] @ s.position[mask]) / load[j]
        out.append(
            dict(
                face=int(row),
                local=int(j),
                area=float(area[j]),
                load=float(load[j]),
                pressure=float(load[j] / area[j]),
                position=center.tolist(),
                peak=float(s.gap[mask].max()),
                samples=int(mask.sum()),
                triangles=np.unique(s.target[mask] + 1).tolist(),
            )
        )
    # 比較する圧力と順位は丸め前の局所立体の積分値で保持する。
    for item in out:
        j = item["local"]
        item["area"], item["load"] = map(float, z.pressure[j, :2])
        item["pressure"] = item["load"] / item["area"]
    return out, dict(max_area_mm2=delta[0], max_load_N=delta[1], max_nodal_N=f, projection_mm=s.error, samples=len(q))


def check(model, ref, source, i, path, row, left, right, factor):
    x = np.load(path, allow_pickle=False)
    q = strip["refine"](rt["seed"](ref, source, i, left, right), (factor, 1, 1))
    if (
        x.shape != model.X.shape
        or x.dtype != np.float64
        or not np.isfinite(x).all()
        or not np.array_equal(x[model.grid[:, :, [0, -1]]], q[:, :, [0, -1]])
    ):
        raise ValueError("変形後の格子・切断端の運動を再現できません")
    z = model.evaluate(x, tangent=False)
    cut = float(row["cut_MPa"])
    values = rt["profile"](rt["pad"](ref, left, right, z.pressure), cut)
    if (
        not z.error < 1e-9
        or not z.volume[:, 0].min() > 0
        or values["face_id"] != int(row["face_id"])
        or values["high_faces"] != row["high_faces"]
        or not np.allclose(
            [float(row[k]) for k in rt["FIELDS"]], [values[k] for k in rt["FIELDS"]], atol=1e-12, rtol=1e-11
        )
        or not np.isclose(z.error, float(row["solver_error_N"]), atol=1e-11, rtol=1e-6)
        or not 0 <= z.pressure[:, 2].max() <= float(row["normal_upper_mm"]) + 1e-10 <= 0.0310000001
    ):
        raise ValueError("保存した変形から順位面・面圧・力・貫入が再現できません")
    faces, proof = contact_sample(model, x, bones()[0], z, left, ref.load.shape[-1])
    info = dict(
        pressure=values["p95_MPa"],
        rank=int(values["face_id"]),
        area=values["area_mm2"],
        load=values["load_N"],
        cut=cut,
        high=values["high_mm2"],
        margin=values["margin_mm2"],
        upper=float(row["normal_upper_mm"]),
        force=z.error,
        minimum=float(z.volume[:, 0].min()),
    )
    return dict(
        values=info,
        faces=faces,
        points=np.round(x[model.grid[[0, -1]]], 8).reshape(-1, 3).tolist(),
        proof=proof,
        source=worker.digest(path),
    )


def fiber_states(path, src, cfg):
    header = json.loads((path / "diagnostic.json").read_text())
    data = json.loads((path / "input.json").read_text())
    b = cfg["parents"][1]["parent"]
    if (
        header["source"] != src
        or data["source"] != src
        or not header["diagnostic_only"]
        or data["configuration"] != cfg
        or data["ends"] != b
        or data["stiffness"] != b
        or data["modes"] != list(fibers["MODES"])
        or not {"input.json", "states.csv"} <= header["files"].keys()
        or any(worker.digest(path / f) != v for f, v in header["files"].items())
    ):
        raise ValueError("線維の試行と層数比較の出典が異なります")
    with (path / "states.csv").open() as f:
        rows = list(csv.DictReader(f))
    table = {(int(r["step"]), int(r["layers"]), r["mode"]): r for r in rows}
    if len(table) != header["states"] or len(rows) != len(table) or data["relative_refinement"] not in (1, 2):
        raise ValueError("線維試行の不足・重複があります")
    return data["relative_refinement"], table, header["files"]


def collect(args):
    refs = [window["read_reference"](p) for p in (args.first, args.second)]
    a, b = refs
    rt["check_surface_axis"](a.case, b.case, "solid_layers")
    cfg, table = fibers["verify"](args.transfer, refs)
    src = worker.digest(args.transfer / "diagnostic.json")
    (i,) = strip["locate"](a.case, [args.pose])
    if i not in cfg["steps"]:
        raise ValueError("比較に含まれていない姿勢です")
    left, right = window["span_indices"](b, cfg["span"])
    root = args.fibers
    refine, options, files = (1, {}, {}) if root is None else fiber_states(root, src, cfg)
    models = [rt["build"](ref, cfg["span"], 4) for ref in refs]
    springs = [m.stiffness.copy() for m in models]
    records = []
    endpoints = [rt["direct"](ref, i) for ref in refs]
    cut = float(np.mean([rt["profile"](v, 0)["p95_MPa"] for v in endpoints]))
    for mask in range(8):
        j = mask >> 1 & 1
        model, ref = models[j], refs[j]
        model.stiffness = springs[mask >> 2]
        row = table[i, mask]
        if not abs(float(row["cut_MPa"]) - cut) < 1e-12 or [int(row[k]) for k in rt["FACTORS"]] != [
            mask & 1,
            j,
            mask >> 2,
        ]:
            raise ValueError("比較条件の順番または圧力境界が誤っています")
        data = check(model, ref, refs[mask & 1], i, args.transfer / f"state-{i:03}-{mask}.npy", row, left, right, 1)
        records.append(dict(mode="edge", layers=ref.case.layers, mask=mask, **data))
        print(mask, data["values"]["rank"], data["proof"]["samples"], flush=True)
    del models, model
    if root is not None:
        used = set()
        for ref, patch, parent, factor, mask in fibers["variants"](refs, cfg["span"], refine):
            layers = patch.grid.shape[0] - 1
            for mode in fibers["MODES"]:
                if ref is a and mode == "parent":
                    continue
                key = i, layers, mode
                name = f"state-{i:03}-{layers}-{mode}.npy"
                if key not in options or name not in files or abs(float(options[key]["cut_MPa"]) - cut) > 1e-12:
                    raise ValueError("対応する線維試行の検証記録がありません")
                used.add(key)
                patch.axis = parent if mode == "parent" else fibers["directions"](patch.X[patch.cells], mode)
                data = check(patch, ref, b, i, root / name, options[key], left, right, factor)
                if mode == "edge" and mask is not None:
                    if (
                        not np.allclose(data["points"], records[mask]["points"], atol=2.0e-8, rtol=0)
                        or data["values"]["rank"] != records[mask]["values"]["rank"]
                    ):
                        raise ValueError("同一の線維方向を指定した対照に不一致があります")
                    continue
                records.append(dict(mode=mode, layers=layers, mask=None, **data))
                print(layers, mode, data["values"]["rank"], flush=True)
        if used != {k for k in options if k[0] == i}:
            raise ValueError("未照合の線維試行があります")
    p1, p2 = bones()
    angle = float(a.case.angles[i])
    common = dict(
        step=i,
        pose=args.pose,
        angle=angle,
        spacing=b.case.layer_spacing,
        axis=cfg["axis"],
        layers=[a.case.layers, b.case.layers],
        first=left,
        columns=a.load.shape[-1],
        rows=a.load.shape[1],
        width=right - left,
        p1=[p1.vertices.tolist(), p1.faces.tolist()],
        p2=[rotate(p2.vertices, angle).tolist(), p2.faces.tolist()],
    )
    for e in records:
        row = e["values"]
        print(e["mask"], row["rank"], row["pressure"], row["margin"], flush=True)
    dst = args.out
    dst.mkdir(parents=True)
    jobs.save(dst / "geometry.json", common)
    jobs.save(dst / "contacts.json", records)
    rt["save_table"](
        dst / "check.csv",
        [dict(mask=r["mask"], layers=r["layers"], mode=r["mode"], **r["values"], **r["proof"]) for r in records],
    )
    jobs.save(
        dst / "diagnostic.json",
        dict(
            diagnostic_only=True,
            source=src,
            fibers=worker.digest(root / "diagnostic.json") if root is not None else None,
            parent=[r.source for r in refs],
            states=len(records),
            files={f.name: worker.digest(f) for f in dst.iterdir()},
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--transfer", type=Path, required=True)
    p.add_argument("--fibers", type=Path)
    p.add_argument("--pose", required=True)
    p.add_argument("--out", type=Path, required=True)
    collect(p.parse_args())


if __name__ == "__main__":
    main()
