"""付着面の伝達力を支持反力・近傍の応力と照合し、往復を同じ姿勢で表示する。"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import transfer
from fingersim.fem.pip.geometry import footprints, rotate
from fingersim.fem.pip.model import PipCase

ASSETS = Path(__file__).with_name("pip-diagnostics")
LOCAL = ("minimum_J", "peak_tensile_MPa", "peak_shear_MPa", "mean_axial_MPa", "energy_N_mm")
ERRORS = (
    "force_error_N",
    "moment_error_N_mm",
    "junction_residual_N",
    "max_site_contact_N",
    "chord_error_mm",
    "rigid_error_mm",
    "prescribed_error_mm",
)


def checked(a, b, name):
    if np.shape(a) != np.shape(b) or not np.isfinite(a).all() or not np.allclose(a, b, rtol=1e-10, atol=1e-11):
        raise ValueError(f"付着面の検算に失敗 {name}")


def table(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def values(rows, name):
    return np.array([float(r[name]) for r in rows])


def read(job, directory, field):
    c = PipCase(**json.loads((job / "case.json").read_text())["case"])
    info = json.loads((job / "worker.json").read_text())
    sha = info["files"]["solve.xplt"]
    if info["returncode"] or sha != worker.digest(job / "raw/solve.xplt"):
        raise ValueError("一次出力の識別に失敗しました")
    rows = table(directory / "transfer.csv")
    regions = table(field)
    if (
        not rows
        or not regions
        or any(r["id"] != c.key or r["xplt_sha256"] != sha for r in rows + regions)
        or c.central_mount != "footprint"
        or not c.layers
        or c.variant != "intact"
        or c.mu
        or c.dynamic
    ):
        raise ValueError("付着面と応力の出典が一致しないか対象外です")
    with np.load(directory / "nodes.npz", allow_pickle=False) as archive:
        d = {k: archive[k] for k in archive.files}
    angles, times, ids = d["angle"], d["time"], d["mandatory"]
    if (
        str(d["xplt_sha256"]) != sha
        or len(rows) != len(times)
        or not np.array_equal(ids, [i for i, r in enumerate(rows) if r["mandatory"] == "True"])
        or not np.all(np.diff(times) > 0)
    ):
        raise ValueError("時刻または一次出力が一致しません")
    checked(times[ids], c.times, "指定時刻")
    checked(angles, np.interp(times, c.times, c.angles), "非指定点を含む回転角")
    checked(values(rows, "step"), np.arange(len(rows)), "保存順")
    checked(values(rows, "time"), times, "付着面時刻")
    checked(values(rows, "angle_deg"), angles, "付着面角度")
    checked(d["origin"], footprints(c.shift)["central"].grid()[3, 0], "回転の基準点")
    checked(d["tendon_force"], d["tendon_internal"] - d["site_contact"], "共有点の接触力")
    selected = ids[c.preload :]
    peak = np.argmax(angles)
    for i, r in enumerate(rows):
        phase = "preload" if i < selected[0] else "flexion" if i <= peak else "extension"
        if (
            r["phase"] != phase
            or int(r["tendon_layers"]) != c.layers
            or int(r["support_layers"]) != c.support_layers
            or int(r["modulus_MPa"]) != c.support_modulus
            or int(r.get("support_resolution", 8)) != c.support_resolution
            or int(r.get("mount_substeps", 1)) != c.mount_substeps
        ):
            raise ValueError("往復、層数、材料または補間条件が異なります")
    audit = {k: float(values(rows, k).max()) for k in ERRORS}
    if c.support_layers:
        for k in ("work_error_ratio", "tendon_work_error_ratio", "base_residual_N"):
            audit[k] = float(values(rows, k).max())
        audit["minimum_support_J"] = float(values(rows, "minimum_support_J").min())
        if max(audit["work_error_ratio"], audit["tendon_work_error_ratio"]) > 0.02 or audit["minimum_support_J"] <= 0:
            raise ValueError("支持層の仕事または体積比に問題があります")
    if (
        audit["force_error_N"] > 0.01
        or audit["moment_error_N_mm"] > 0.04
        or audit["junction_residual_N"] > 0.01
        or audit.get("base_residual_N", 0) > 0.01
    ):
        raise ValueError("付着部の局所の釣り合いを確認できません")
    samples = {k: values(rows, k)[selected] for k in ("max_mount_motion_mm", "max_site_contact_N")}
    if c.support_layers:
        for k in ("energy_N_mm", "work_N_mm", "work_from_tendon_N_mm", "minimum_support_J"):
            samples[k] = values(rows, k)[selected]
    sections = {}
    for end in ("tendon", "bone"):
        f, pos = d[end + "_force"], d[end + "_position"]
        force, moment, record = transfer.resultants(f, pos, d["origin"])
        if force.shape != (len(rows), c.footprint_cells + 1, 3):
            raise ValueError("付着部の長手方向の分割と列数が一致しません")
        checked(moment, d[end + "_moment"], "列のモーメント")
        for key, v in record.items():
            name = end + "_" + key
            checked(v, values(rows, name), name)
            samples[name] = v[selected]
        sections[end] = np.concatenate([force[selected], moment[selected]], axis=2)
    for name, unit in (("force", "_N"), ("moment", "_N_mm")):
        a, b = (np.stack([values(rows, f"{s}_{name}_{k}" + unit) for k in "xyz"], axis=1) for s in ("tendon", "bone"))
        checked(np.linalg.norm(a - b, axis=1), values(rows, name + "_error" + unit), name)
    for zone in ("near", "rim", "mounted"):
        group = [r for r in regions if r["region"] == zone]
        checked(values(group, "step"), ids, "領域の指定点")
        checked(values(group, "angle_deg"), c.angles, "領域の角度")
        if any(r["phase"] != rows[t]["phase"] for r, t in zip(group, ids, strict=True)):
            raise ValueError("領域の屈曲と伸展が一致しません")
        for key in LOCAL:
            samples[zone + "_" + key] = values(group, key)[c.preload :]
        # 別実装で実験室の座標系のまま集計した支持反力・モーメントに照合する。
        for name, prefix, unit in [("support", "force", "N"), ("moment", "moment", "N_mm")]:
            recorded = np.stack([values(group, f"{name}_{axis}_{unit}") for axis in "xyz"], axis=1)
            expected = np.stack([values(rows, f"bone_{prefix}_{axis}_{unit}")[ids] for axis in "xyz"], axis=1)
            checked(rotate(recorded, -angles[ids]), expected, name)
    for k, v in samples.items():
        if not np.isfinite(v).all():
            raise ValueError(f"不正な観測量 {k}")
    return dict(
        id=c.key,
        sha=sha,
        case=c.input_parameters(),
        level=c.level,
        layers=c.layers,
        support=c.support_layers,
        modulus=c.support_modulus,
        spacing=c.layer_spacing,
        angle=angles[selected].tolist(),
        resolution=c.support_resolution,
        substeps=c.mount_substeps,
        steps=len(times),
        mandatory=len(ids),
        audit=audit,
        penalty=c.penalty,
        order=c.section_order,
        points=c.contact_points,
        values={k: v.tolist() for k, v in samples.items()},
        sections={k: np.round(v, 10).tolist() for k, v in sections.items()},
    )


def exchange(path, parents):
    """全体解析の ID と一次出力が一致する局所解だけを結合する。"""
    if path is None:
        return None
    data = json.loads(path.read_text())
    valid = {r["id"]: r["sha"] for r in parents}
    checked(data["angles"], parents[0]["angle"], "付着部と切断時刻")
    for s in data["samples"]:
        if valid.get(s["parent"]) != s["parent_xplt"]:
            raise ValueError("局所立体と全体解析の出典が異なります")
        for key, values in (s["traces"] | s["values"]).items():
            if len(values) != len(data["angles"]) or not np.isfinite(values).all():
                raise ValueError(f"局所立体の記録に欠落があります {key}")
    for record in data["groups"]:
        group = [data["samples"][i] for i in record["ids"]]
        if (
            [(q["parent_support"], q["support"]) for q in group] != [(0, 0), (0, 2), (2, 0), (2, 2)]
            or any(q[k] != record[k] for q in group for k in ("level", "cells", "layers"))
            or any(q["profile"] != "uniform" for q in group)
            or len({q["initial"] for q in group}) != 1
            or group[0]["boundary"] != group[1]["boundary"]
            or group[2]["boundary"] != group[3]["boundary"]
            or record["passed"] != all(q["passed"] for q in group)
        ):
            raise ValueError("支持の組、切断端の運動、検査成績が一致しません")
    return data


def write(items, out, junction=None):
    if len({a["id"] for a in items}) != len(items) or any(a["angle"] != items[0]["angle"] for a in items):
        raise ValueError("異なる指定角度、または重複した試行を含みます")
    source = json.dumps(
        {"parents": items, "exchanges": exchange(junction, items)}, allow_nan=False, separators=(",", ":")
    )
    encoded = base64.b64encode(gzip.compress(source.encode(), mtime=0, compresslevel=6)).decode()
    doc = (ASSETS / "transfer.html").read_text().replace("/*STYLE*/", (ASSETS / "transfer.css").read_text())
    scripts = "\n".join((ASSETS / name).read_text() for name in ("junction.js", "transfer.js"))
    doc = doc.replace("/*SCRIPT*/", scripts).replace("__TRANSFER__", encoded)
    out.mkdir(parents=True, exist_ok=False)
    (out / "index.html").write_text(doc)
    with (out / "transfer-summary.csv").open("x", newline="") as fp:
        fields = [
            "id",
            "sha",
            "level",
            "layers",
            "support",
            "modulus",
            "spacing",
            "substeps",
            "steps",
            "mandatory",
            "penalty",
            "order",
            "points",
        ]
        audit = list(dict.fromkeys(k for r in items for k in r["audit"]))
        w = csv.DictWriter(fp, fields + audit, lineterminator="\n")
        w.writeheader()
        for r in items:
            w.writerow({k: r[k] for k in fields} | r["audit"])
    print(len(items), "trials", sum(q["steps"] for q in items), "states")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", nargs=3, metavar=("JOB", "TRANSFER", "FIELD"), type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--junction", type=Path, help="切断面と支持を交換した試験の junction.json")
    a = p.parse_args()
    write([read(*q) for q in a.run], a.out, a.junction)


if __name__ == "__main__":
    main()
