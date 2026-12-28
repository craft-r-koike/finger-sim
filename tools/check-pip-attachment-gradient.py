"""支持層の圧縮を接面の面積、基準法線の伸縮、その傾きに分ける。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import bond_stress, volume

api = runpy.run_path(str(Path(__file__).with_name("summarize-pip-enthesis.py")))


def check(a, b, key):
    if np.shape(a) != np.shape(b) or not np.allclose(a, b, atol=1e-9, rtol=1e-9):
        raise ValueError(f"付着面の検査が一致しません {key}")


def material_cells(shape):
    return bond_stress.elements(np.arange(np.prod(shape)).reshape(shape))


def analyze(X, Y, loaded, head, across, *, local, full, longitudinal=None, depths=None):
    """X は支持層、Y は中央索。軸の順序は各々厚さ、幅、長手。"""
    cells = material_cells(X.shape[:3])
    tendon = material_cells(Y.shape[:3])
    t, n, m = cells.shape[:3]
    if n != tendon.shape[1] or m > tendon.shape[2] or len(across) != n + 1:
        raise ValueError("接着される両側の形が合いません")
    if depths is None:
        depths = np.arange(t + 1) / t
    if len(depths) != t + 1 or depths[0] != 0 or depths[-1] != 1 or not (np.diff(depths) > 0).all():
        raise ValueError("支持層の厚さ方向の材料座標が不一致です")
    if longitudinal is None:
        longitudinal = np.arange(m + 1) / m
    if (
        len(longitudinal) != m + 1
        or longitudinal[0] != 0
        or longitudinal[-1] != 1
        or not (np.diff(longitudinal) > 0).all()
    ):
        raise ValueError("接着面の長手方向の材料座標が不一致です")
    check(X[-1], Y[0, :, -m - 1 :], "基準面")
    reference = X.reshape(-1, 3)[cells.reshape(-1, 8)]
    refdet = volume.determinants(reference)[0]

    def edge(x, y):
        # 自由壁と接着面が交わる稜線。横の隣接要素の左右極限を別々に記録する。
        return x.reshape(-1, 3)[cells[-1, :, 0]], y.reshape(-1, 3)[tendon[0, :, -m]]

    base = edge(X, Y)

    def responses(now):
        groups = []
        for side in (0, 1):
            pos = np.array([[0.0, 0.0, 1.0 - side], [0.0, 1.0, 1.0 - side]])
            groups.append(bond_stress.deformation_components(base[side][:, None], now[side][:, None], pos))
        for k in ("axial", "transverse", "area", "planar_shear"):
            check(groups[0][k], groups[1][k], k)
        return groups

    for row, x, y in loaded:
        check(x[-1], y[0, :, -m - 1 :], "現在面")
        label = head | dict(
            step=int(row["step"]),
            phase=row["phase"],
            mandatory=row.get("mandatory", "True") == "True",
            angle_deg=float(row["angle_deg"]),
        )
        now = x.reshape(-1, 3)[cells.reshape(-1, 8)]
        z = volume.bound(refdet, volume.determinants(now)[0])
        e = z.index
        total = bond_stress.deformation_components(reference[e], now[e], z.location)
        g, i, j = np.unravel_index(e, (t, n, m))
        a, b, h = z.location
        xy = np.interp(i + b, np.arange(n + 1), across)
        prefix = "bond_min_" if local else "support_full_"
        for key, val in [("lower_J", z.lower), ("upper_J", z.upper)]:
            check(val, float(row[prefix + key]), key)
        check(total["J"], z.upper, "体積比")
        summary = label | dict(
            element=int(e) + 1,
            depth=np.interp(g + h, np.arange(t + 1), depths),
            across=xy,
            from_rim=np.interp(j + a, np.arange(m + 1), longitudinal),
            lower_J=z.lower,
            **total,
        )
        layers = responses(edge(x, y))
        pos = np.unravel_index(np.argmin(layers[0]["J"]), (n, 2))
        for k, v in layers[0].items():
            summary["rim_" + k] = v[pos]
            summary["tendon_" + k] = layers[1][k][pos]
        summary["rim_across"] = across[sum(pos)]
        summary["rim_from_cell"] = pos[0] + 1
        if z.upper > summary["rim_J"] + 1e-8:
            raise ValueError("面より大きい最小値が記録されています")
        samples = []
        if full or (label["phase"] == "flexion" and label["angle_deg"] == 90):
            for i in range(n):
                for corner in range(2):
                    p = i, corner
                    details = {k: v[p] for k, v in layers[0].items()}
                    details.update({"tendon_" + k: v[p] for k, v in layers[1].items()})
                    samples.append(label | dict(cell=i + 1, corner=corner, across=across[i + corner]) | details)
        yield summary, samples


def global_case(folder, full):
    c, info, _ = api["verify_global"](folder)
    rows = table(folder / "enthesis.csv")
    head = dict(
        model="whole",
        job=folder.name,
        source=info["source_sha256"],
        width=1,
        length=1,
        layers=c.layers,
        support=c.support_layers,
        profile=c.support_profile,
        grade=c.support_grade,
        compression=c.support_compression,
        distortion=c.support_distortion,
        recess=c.support_recess,
        rule="gauss2",
        resolution=c.support_resolution,
        accepted=True,
    )
    with np.load(folder / "enthesis.npz", allow_pickle=False) as f:
        X, Y, x, y = (f[k] for k in ("support_X", "central_X", "support_x", "central_x"))
    points = np.linspace(0, 1, X.shape[1])
    yield from analyze(X, Y, zip(rows, x, y, strict=True), head, points, local=False, full=full)


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def wall_key(source, name, parameters):
    # 一つの自由解から異なる点密度・辺の候補を与えた試験を区別する。
    keys = (
        "mode",
        "layers",
        "columns",
        "density",
        "audit",
        "edge_density",
        "shared_edge",
        "width_density",
        "side_edges",
        "fan_ridges",
        "transverse",
        "continuous_rim",
        "closing_only",
        "tendon_edges",
        "track_active",
        "early_edges",
        "free_stations",
        "predictor",
    )
    return (source, name, *(str(parameters.get(k, "")) for k in keys))


def wall_index(paths):
    walls = {}
    for path in paths:
        for row in table(path / "fold-trials.csv"):
            params = {k.removeprefix("contact_"): v for k, v in row.items() if k.startswith("contact_")}
            key = wall_key(row["source"], row["trial"], params)
            if key in walls:
                raise ValueError("接触の照合表が重複しています")
            walls[key] = row
    return walls


def local_case(folder, verified, full, *, walls=None, bases=None):
    meta = json.loads((folder / "source.json").read_text())
    wall = walls is not None
    base = folder
    if wall:
        base = bases[meta["source"]]
        source = json.loads((base / "source.json").read_text())
        if (
            source["indices"] != meta["steps"]
            or source["parent_fields"] != meta["parent_fields"]
            or source["parent_xplt"] != meta["parent_xplt"]
            or source["parent"] != meta["parent"]
            or worker.digest(base / "fields.npz") != source["hashes"]["fields.npz"]
        ):
            raise ValueError("自由壁接触の元の立体または姿勢が一致しません")
        hashes = meta["hashes"]
        v = walls[wall_key(meta["source"], folder.name, meta["conditions"])]
        if (
            v["multipliers_sha256"] != hashes["multipliers.npy"]
            or v["accepted"] not in ("True", "False")
            or (meta["violations"] and v["accepted"] == "True")
            or any(not api["checks"]["check_value"](val, v["contact_" + k]) for k, val in meta["conditions"].items())
        ):
            raise ValueError("自由壁の条件または検査値が異なります")
        accepted = v["accepted"] == "True"
        keys = ("positions.npy", "multipliers.npy", "responses.csv", "contacts.csv", "witnesses.csv")
        meta["indices"] = meta["steps"]
    else:
        keys = ("positions.npy", "fields.npz", "responses.csv")
        accepted = not meta["violations"]
        v = verified[meta["hashes"]["responses.csv"]]
    for key in keys:
        if worker.digest(folder / key) != meta["hashes"][key]:
            raise ValueError(f"元の解析ファイルが変わっています {folder / key}")
    head = dict(
        model="local",
        job=folder.name,
        source=worker.digest(folder / "source.json"),
        accepted=accepted,
        wall_contact=int(wall),
        wall_shared=int(meta.get("conditions", {}).get("shared_edge", False)),
        side_edges=int(meta.get("conditions", {}).get("side_edges", False)),
        fan_ridges=int(meta.get("conditions", {}).get("fan_ridges", False)),
        wall_transverse=int(meta.get("conditions", {}).get("transverse", False)),
        tendon_edges=int(meta.get("conditions", {}).get("tendon_edges", False)),
        track_active=int(meta.get("conditions", {}).get("track_active", False)),
        early_edges=int(meta.get("conditions", {}).get("early_edges", False)),
        free_stations=int(meta.get("conditions", {}).get("free_stations", False)),
        predictor=int(meta.get("conditions", {}).get("predictor", False)),
        closing_only=int(meta.get("conditions", {}).get("closing_only", False)),
        continuous_rim=int(meta.get("conditions", {}).get("continuous_rim", False)),
        wall_density=meta.get("conditions", {}).get("density", 0),
        edge_density=meta.get("conditions", {}).get("edge_density", 0),
        width_density=meta.get("conditions", {}).get("width_density", 0),
    )
    for k in (
        "resolution",
        "layers",
        "support",
        "profile",
        "width",
        "length",
        "interior",
        "order",
        "grade",
        "recess",
        "penalty",
        "rule",
        "compression",
        "distortion",
        "wall_layers",
        "tip",
        "contact_split",
        "tip_depth",
        "tendon_depth",
        "wall_depth",
        "resample_wall",
        "shape_depth",
        "matrix_depth",
        "fiber_depth",
        "p2_order",
        "full_cycle",
    ):
        head[k] = meta.get(k, 0.0)
        if not api["checks"]["check_value"](head[k], v.get(k, "0.0")):
            raise ValueError(f"照合済みの試験から条件が変わりました {k}")
    if v["positions_sha256"] != meta["hashes"]["positions.npy"] or str(head["accepted"]) != v["accepted"]:
        raise ValueError("変形の記録と元の検査が一致しません")
    rows = table(folder / "responses.csv")
    u = np.load(folder / "positions.npy", allow_pickle=False, mmap_mode="r")
    if [int(r["step"]) for r in rows] != meta["indices"] or len(u) != len(rows):
        raise ValueError("変位と状態の不一致")
    with np.load(base / "fields.npz", allow_pickle=False) as f:
        p, grid, mount = (f[k] for k in ("reference", "grid", "mount"))
    w = meta["width"]
    inside = meta["interior"] or w
    unit = np.cumsum([0, w] + [inside] * 10 + [w])
    if unit[-1] != mount.shape[1] - 1:
        raise ValueError("幅の細分が不正です")
    across = np.interp(np.arange(mount.shape[1]), unit, np.linspace(0, 1, 13))
    loaded = ((r, step[mount], step[grid]) for r, step in zip(rows, u, strict=True))
    columns = api["checks"]["api"]["rim_columns"](meta["length"], meta.get("tip", 0), meta.get("contact_split", 0))
    s = (columns[columns >= 24] - 24) / 8
    z = api["checks"]["api"]["face_depths"](meta["support"], meta.get("tip_depth", 0), meta.get("wall_depth", 0))
    head["fine_layers"] = len(grid) - 1
    head["fine_support"] = len(mount) - 1
    yield from analyze(p[mount], p[grid], loaded, head, across, local=True, full=full, longitudinal=s, depths=z / z[-1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parents", nargs="+", type=Path, default=[])
    p.add_argument("--local", type=Path, nargs="+", default=[])
    p.add_argument("--wall", type=Path, nargs="+", default=[], help="近位壁の接触を反映した切り出し")
    p.add_argument("--bases", type=Path, nargs="+", default=[], help="自由壁の接触を解く前の格子")
    p.add_argument("--wall-verified", type=Path, nargs="+", default=[], help="summarize-pip-fold.py の検査記録")
    p.add_argument("--verified", type=Path, nargs="+", default=[])
    p.add_argument("--all-rim", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if (
        not (a.parents or a.local or a.wall)
        or a.local
        and not a.verified
        or a.wall
        and not (a.bases and a.wall_verified)
    ):
        p.error("全体の記録、または局所の記録と照合表が必要です")
    tests = {}
    for path in a.verified:
        for row in table(path / "bond-trials.csv"):
            tests[row["responses_sha256"]] = row
    walls = wall_index(a.wall_verified)
    bases = {worker.digest(p / "source.json"): p for p in a.bases}
    minima = []
    rim = []
    for path, fn in (
        [(path, global_case(path, a.all_rim)) for path in a.parents]
        + [(path, local_case(path, tests, a.all_rim)) for path in a.local]
        + [(path, local_case(path, tests, a.all_rim, walls=walls, bases=bases)) for path in a.wall]
    ):
        n = 0
        for r, side in fn:
            minima.append(r)
            rim.extend(side)
            n += 1
        print(path, n, flush=True)
    if len({(r["source"], r["step"]) for r in minima}) != len(minima):
        raise ValueError("重複した記録です")
    a.out.mkdir(parents=True)
    api["write"](a.out / "gradient-minima.csv", minima)
    api["write"](a.out / "gradient-rim.csv", rim)
    print(len(minima), "steps", len(rim), "corners")


if __name__ == "__main__":
    main()
