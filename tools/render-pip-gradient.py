"""接合面近傍の微小な材料立方体。体積比と、両側の変形勾配の差を同一姿勢で表示する。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from fingersim.fem import worker

assets = Path(__file__).with_name("pip-diagnostics")
components = ("axial", "transverse", "planar_shear", "axial_shear", "transverse_shear", "thickness")
geometry = ("J", "area", "normal_stretch", "tilt_deg", "alignment")
indices = ("across", "depth", "from_rim")
levels = (
    "width",
    "length",
    "layers",
    "support",
    "resolution",
    "recess",
    "compression",
    "distortion",
    "interior",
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
    "wall_contact",
    "wall_shared",
    "wall_density",
    "edge_density",
    "width_density",
    "side_edges",
    "fan_ridges",
    "wall_transverse",
    "continuous_rim",
    "closing_only",
    "tendon_edges",
    "track_active",
    "early_edges",
    "free_stations",
    "predictor",
    "order",
    "penalty",
    "p2_order",
    "fine_layers",
    "fine_support",
)
text = ("model", "rule", "profile", "grade", "job")


def near(x, y):
    if not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError(f"変形勾配の照合が一致しません {x} / {y}")


def identity(r):
    return {k: r[k] for k in text} | {k: float(r.get(k) or 0) for k in levels} | dict(accepted=r["accepted"] == "True")


def values(row, prefix=""):
    # 上三角の局所表現を保存。表示用の派生量をここで再計算して照合する。
    data = [float(row[prefix + k]) for k in components]
    if not all(map(math.isfinite, data)):
        raise ValueError("材料線の数値が不正です")
    a, b, _, s, t, h = data
    length = math.hypot(s, t, h)
    if a <= 0 or b <= 0 or length <= 0:
        raise ValueError("面の基底が不正です")
    qty = a * b * h, a * b, length, math.degrees(math.atan2(math.hypot(s, t), h)), h / length
    for k, v in zip(geometry, qty, strict=True):
        near(v, float(row[prefix + k]))
    return data


def table(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)


def load(folder):
    # 異なるディレクトリで同名の試験があり得る。元ファイルのハッシュと時刻だけで結合。
    minima = folder / "gradient-minima.csv"
    corners = folder / "gradient-rim.csv"
    groups = defaultdict(dict)
    for r in table(corners):
        key = r["source"], int(r["step"])
        point = int(r["cell"]), int(r["corner"])
        if point in groups[key] or point[1] not in (0, 1):
            raise ValueError("重複または不正な支持層の位置")
        lower, upper = values(r), values(r, "tendon_")
        for a, b in zip(lower[:3], upper[:3], strict=True):
            near(a, b)
        groups[key][point] = (r, lower, upper)
    files = [worker.digest(path) for path in [minima, corners]]
    items = {}
    required = ("phase", "angle_deg", "mandatory")
    for r in table(minima):
        uid = r["source"]
        if not re.fullmatch("[0-9a-f]{64}", uid) or r["accepted"] not in ("True", "False"):
            raise ValueError("試験の識別子または検査欄が不正です")
        tag = identity(r)
        item = items.setdefault(uid, dict(source=uid, files=files, settings=tag, frames=[]))
        step = int(r["step"])
        if tag != item["settings"] or (item["frames"] and step <= item["frames"][-1]["step"]):
            raise ValueError("同一試験の条件や順序が異なります")
        location = [float(r[k]) for k in indices]
        lower = float(r["lower_J"])
        center = values(r)
        if (
            not all(0 <= x <= 1 for x in location)
            or not -1e-10 <= float(r["J"]) - lower <= 1.01e-8
            or (tag["accepted"] and lower <= 0)
        ):
            raise ValueError("体積比の境界または検査点の位置が不正です")
        row = dict(
            step=step,
            phase=r["phase"],
            angle=float(r["angle_deg"]),
            mandatory=r["mandatory"] == "True",
            point=location,
            element=int(r["element"]),
            minimum=center,
            lower=lower,
        )
        if (
            row["phase"] not in ("flexion", "extension", "preload")
            or not 0 <= row["angle"] <= 90
            or r["mandatory"] not in ("True", "False")
        ):
            raise ValueError("姿勢の向きまたは角度の不一致")
        ring = groups.pop((uid, step), {})
        if ring:
            if len(ring) % 2 or sorted(ring) != [(j + 1, k) for j in range(len(ring) // 2) for k in (0, 1)]:
                raise ValueError("稜線を構成する端点の欠落")
            points = []
            for (_j, k), (meta, x, y) in sorted(ring.items()):
                if tag != identity(meta) or any(meta[a] != r[a] for a in required):
                    raise ValueError("稜線を評価した姿勢が異なります")
                width = float(meta["across"])
                if k == 0:
                    near(width, points[-1][0] if points else 0)
                elif not points[-1][0] < width <= 1:
                    raise ValueError("幅方向の座標の不正")
                points.append([width, *x, *y[3:]])
            near(points[-1][0], 1)
            row["edge"] = points
            i = min(range(len(points)), key=lambda j: points[j][1] * points[j][2] * points[j][6])
            e = points[i]
            # 同じ値を持つ複数の隅では、解析で記録した側と幅セルを使用する。
            near(e[1] * e[2] * e[6], float(r["rim_J"]))
            i = 2 * (int(r["rim_from_cell"]) - 1)
            if i < 0 or i + 1 >= len(points):
                raise ValueError("稜線の要素番号が不正です")
            if abs(points[i][0] - float(r["rim_across"])) > 1e-10:
                i += 1
            near(points[i][0], float(r["rim_across"]))
            for first, second in (
                (points[i][1:7], values(r, "rim_")),
                (points[i][1:4] + points[i][7:], values(r, "tendon_")),
            ):
                for a, b in zip(first, second, strict=True):
                    near(a, b)
            row["worst"] = i
        item["frames"].append(row)
    if groups or not items:
        raise ValueError("最小値の表と稜線の表が対応しません")
    for item in items.values():
        frames = item["frames"]
        poses = [(r["phase"], r["angle"]) for r in frames if r["mandatory"] and r["phase"] != "preload"]
        if (
            len(poses) != len(set(poses))
            or ("flexion", 90) not in poses
            or (len(frames) > 1 and ("extension", 0) not in poses)
        ):
            raise ValueError("姿勢の欠落または重複")
        if not all(r.get("edge") for r in frames):
            raise ValueError("全姿勢の端点が必要です。--all-rim で再計算してください")
    return list(items.values())


def render(folders, out):
    items = [item for folder in folders for item in load(folder)]
    if not items or len({item["source"] for item in items}) != len(items):
        raise ValueError("表示する試験が空または重複しています")
    data = json.dumps(items, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    doc = (assets / "gradient.html").read_text().replace("/*STYLE*/", (assets / "gradient.css").read_text())
    doc = doc.replace("/*APP*/", (assets / "gradient.js").read_text()).replace("/*DATA*/", data)
    out.mkdir(parents=True)
    (out / "index.html").write_text(doc)
    print(len(items), "models", sum(len(i["frames"]) for i in items), "states")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables", nargs="+", type=Path, help="check-pip-attachment-gradient.py --all-rim の出力")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    render(args.tables, args.out)
