"""切り出し試験の両端運動を揃えたまま、中央索から基節骨へ伝わる荷重を位置で比較する。"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from fingersim.fem.pip.bone_control import control
from fingersim.fem.pip.geometry import bones
from fingersim.fem.pip.study import plan

CENTER = np.array([1.60, 0.0, 3.15])
RESOLUTION = 0.05
SIZE = (128, 80)
ANGLES = (0, 30, 60, 90)
NUMBERS = (
    "solver_load_N solver_area_mm2 solver_p95_MPa solver_face p95_MPa face load_N area_mm2 "
    "effective_area_mm2 original_edge_mm tissue_edge_mm center_x_mm center_y_mm center_z_mm"
).split()


def diagram(x, area, weight, angle):
    """投影枠ごとに面積・法線荷重を足す。投影枠の面積で圧力を求めない。"""
    if (
        not len(x)
        or x.shape != (len(x), 3)
        or weight.shape != area.shape
        or area.shape != (len(x),)
        or not all(np.isfinite(v).all() for v in (x, area, weight))
        or angle not in ANGLES
    ):
        raise ValueError("投影の位置・面積・荷重または視線が不正です")
    radians = np.deg2rad(angle)
    basis = np.array([[np.cos(radians), 0, -np.sin(radians)], [0, -1, 0]])
    u, v = np.floor((x - CENTER) @ basis.T / RESOLUTION + np.array(SIZE) / 2).astype(int).T
    if np.any((u < 0) | (u >= SIZE[0]) | (v < 0) | (v >= SIZE[1])) or np.any(area <= 0) or np.any(weight <= 0):
        raise ValueError("投影範囲・接触面積・荷重が不正です")
    cell = u + SIZE[0] * v
    f = np.bincount(cell, weight)
    a = np.bincount(cell, area)
    active = np.flatnonzero(a)
    # オフライン表示のために単精度に変換した後にも合計を照合する。
    arr = np.column_stack((active, f[active], a[active])).astype("<f4")
    check = np.array([weight.sum(), area.sum()])
    if not np.isfinite(arr).all() or not np.allclose(arr[:, 1:].sum(0, dtype=float), check, atol=1e-12, rtol=1e-7):
        raise ValueError("投影の前後で合計が不一致です")
    return base64.b64encode(arr.tobytes()).decode("ascii")


def field(path, index):
    with np.load(path) as raw:
        uid, pose = str(raw["xplt_sha256"]), str(raw["pose"])
        r, check = [index[uid, pose, n] for n in ("4", "8")]
        rows = {k: float(r[k]) for k in NUMBERS}
        n = int(r["bone_parts"])
        amount = float(r["pn"])
        surface = control(n, amount).bone if n > 1 else bones()[0]
        tri = surface.vertices[surface.faces]
        xyz, area, load = raw["positions"], raw["area"], raw["load"]
        if (
            not np.allclose(raw["triangles"], tri, rtol=0, atol=1e-10)
            or xyz.shape != (int(r["samples"]), 3)
            or not np.allclose(
                [
                    load.sum(),
                    area.sum(),
                    load @ raw["original_edge_mm"] / load.sum(),
                    load @ raw["tissue_mm"] / load.sum(),
                ],
                [rows[k] for k in ("load_N", "area_mm2", "original_edge_mm", "tissue_edge_mm")],
                rtol=1e-10,
                atol=1e-12,
            )
        ):
            raise ValueError("骨形状・接触域・法線荷重の記録が不一致です")
        data = dict(
            uid=uid,
            **rows,
            recheck={
                k: float(check[k])
                for k in ("p95_MPa", "original_edge_mm", "tissue_edge_mm", "effective_area_mm2", "load_N", "area_mm2")
            },
            bins=[diagram(xyz, area, load, t) for t in ANGLES],
        )
        return r, pose, data


def payload(directories):
    cases = {c.key: c for group in ("sections", "support") for c in plan(group).values()}
    groups, meshes = {}, {}
    for directory in directories:
        with (directory / "sites.csv").open() as stream:
            index = {}
            for r in csv.DictReader(stream):
                k = r["xplt_sha256"], r["phase"][0] + f"{float(r['angle_deg']):g}", r["order"]
                if k in index:
                    raise ValueError("姿勢が重複しています")
                index[k] = r
        for path in sorted(directory.glob("*.npz")):
            r, pose, data = field(path, index)
            c = cases[r["parent"]]
            if int(r["layers"]) != c.layers or r["spacing"] != c.layer_spacing:
                raise ValueError("同じ層数と端面運動での接触倍率または形状の比較に限ります")
            n, amount = int(r["bone_parts"]), float(r["pn"])
            key = f"{n}-{amount:g}"
            if key not in meshes:
                bone = control(n, amount).bone if n > 1 else bones()[0]
                tri = bone.vertices[bone.faces]
                limit = np.array([4.1, 2.2, 4.1])
                keep = np.all((tri.min(1) <= CENTER + limit) & (tri.max(1) >= CENTER - limit), axis=1)
                meshes[key] = tri[keep].round(6).tolist()
            k = r["parent"], r["parent_xplt_sha256"], r["span"]
            item = groups.setdefault(
                k,
                dict(
                    parent=c.key,
                    support=c.support_layers,
                    mount=c.central_mount,
                    modulus=c.support_modulus,
                    level=c.level,
                    layers=c.layers,
                    span=r["span"],
                    fields={},
                    hash=k[1],
                ),
            )
            model = item["fields"].setdefault(key, dict(parts=n, pn=amount, loads={}))
            poses = model["loads"].setdefault(f"{float(r['penalty']):g}", {})
            if pose in poses:
                raise ValueError("局所の条件と姿勢が重複しています")
            poses[pose] = data
    if not groups:
        raise ValueError("--plots で保存した接触位置が必要です")
    for item in groups.values():
        common = None
        for model in item["fields"].values():
            for poses in model["loads"].values():
                common = set(poses) if common is None else common.intersection(poses)
        if not common or sum(len(m["loads"]) for m in item["fields"].values()) < 2:
            raise ValueError("共通する指定姿勢のある 2 条件以上が必要です")
        item["poses"] = sorted(common, key=lambda s: float(s[1:]) if s[0] == "f" else 180 - float(s[1:]))
    return dict(
        cases=list(groups.values()), meshes=meshes, center=CENTER.tolist(), grid=SIZE, h=RESOLUTION, angles=ANGLES
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = payload(args.directories)
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    packed = base64.b64encode(gzip.compress(raw, mtime=0, compresslevel=4)).decode()
    folder = Path(__file__).with_name("pip-diagnostics")
    page = (folder / "sites.html").read_text()
    for k in ("css", "js"):
        page = page.replace(f"__{k.upper()}__", (folder / f"sites.{k}").read_text())
    with args.out.open("x") as stream:
        stream.write(page.replace("__DATA__", packed))
    print(args.out, len(data["cases"]), len(raw), len(packed))


if __name__ == "__main__":
    main()
