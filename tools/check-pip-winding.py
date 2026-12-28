"""薄い立体で符号が異なった全標本を、立体角・半直線・最近点で再検査する。"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker, xplt
from fingersim.fem.pip import mechanics, surfaces
from fingersim.fem.pip.metrics import winding_targets
from fingersim.fem.pip.model import PipCase


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def angular_sum(p, triangles):
    """全三角形の符号付き立体角を直接合計する。"""
    a, b, c = (triangles - p).transpose(1, 0, 2)
    x, y, z = [np.linalg.norm(v, axis=1) for v in (a, b, c)]
    det = dot(a, np.cross(b, c))
    denom = x * y * z + z * dot(a, b) + x * dot(b, c) + y * dot(c, a)
    if not np.isfinite(denom).all() or np.any((det == 0) & (denom == 0)):
        raise ValueError("面の上で立体角を定められません")
    return float(np.arctan2(det, denom).sum() / (2 * np.pi))


def nearest(p, triangles):
    """各三角形の内部、三辺と端点すべてについてユークリッド距離を比較する。"""
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    area2 = dot(normal, normal)
    if not (area2 > 0).all():
        raise ValueError("退化した面があります")
    r = dot(np.cross(p - a, ac), normal) / area2
    s = dot(np.cross(ab, p - a), normal) / area2
    inside = (r >= 0) & (s >= 0) & (r + s <= 1)
    dist = np.where(inside, abs(dot(p - a, normal)) / np.sqrt(area2), np.inf)
    j = np.argmin(dist)
    point = a[j] + r[j] * ab[j] + s[j] * ac[j]
    result = (dist[j], j, point)
    for x, y in ((a, b), (b, c), (c, a)):
        edge = y - x
        t = np.clip(dot(p - x, edge) / dot(edge, edge), 0.0, 1.0)
        z = x + t[:, None] * edge
        distance = np.linalg.norm(z - p, axis=1)
        j = np.argmin(distance)
        if distance[j] < result[0]:
            result = (distance[j], j, z[j])
    distance, j, point = result
    u, v = ab[j], ac[j]
    w = np.array([dot(np.cross(point - a[j], v), normal[j]), dot(np.cross(u, point - a[j]), normal[j])]) / area2[j]
    weights = np.r_[1 - w.sum(), w]
    if weights.min() < -1e-7 or not np.allclose(weights @ triangles[j], point, atol=1e-10, rtol=1e-12):
        raise ValueError("最近点の三角形内座標を再現できません")
    side = ("face", "edge", "vertex")[int((weights <= 1e-7).sum())]
    length = np.linalg.norm(np.array([u, v, u - v]), axis=1).max()
    return float(distance), int(j), point, side, float(length**2 / np.sqrt(area2[j]))


def sample_frame(grids, target, medial):
    v, f, _ = surfaces.surface(grids[target])
    low, high = v.min(axis=0), v.max(axis=0)
    points = []
    sources = []
    for name, g in grids.items():
        if name == target:
            continue
        if medial:
            q = (g[len(g) // 2] if len(g) > 2 else g.mean(axis=0)).reshape(-1, 3)
        else:
            q = surfaces.surface(g)[2]
        part = q[((q >= low) & (q <= high)).all(axis=1)]
        points.extend(part)
        sources.extend([name] * len(part))
    return v, f, np.array(points), sources


def witness(record, target, triangles, point, raw):
    d, face, foot, normal = raw
    old = record["pseudonormal_mm"]
    inside = record["inside"]
    counts = record["crossings"]
    if (
        not np.isclose(d, old, atol=1.0e-11, rtol=1.0e-10)
        or (d < 0) == inside
        or len(counts) != 3
        or any(n < 0 or n % 2 != int(inside) for n in counts)
    ):
        raise ValueError("保存した符号と交差判定が不整合です")
    w = angular_sum(point, triangles)
    if abs(w - int(inside)) > 1.0e-7 or abs(record["winding"] - int(inside)) > 1.0e-7:
        raise ValueError("立体角と3方向の交差数で内外が一致しません")
    dist, j, q, side, aspect = nearest(point, triangles)
    if not np.isclose(dist, abs(old), atol=1.0e-9, rtol=1.0e-10):
        raise ValueError(f"疑似法線以外に距離の誤差があります {dist} {old}")
    return dict(
        step=record["step"],
        fraction=record["fraction"],
        angle_deg=record["angle_deg"],
        source=record["source"],
        target=target,
        sample=record["sample"],
        x_mm=point[0],
        y_mm=point[1],
        z_mm=point[2],
        pseudonormal_mm=old,
        projected_mm=dot(point - foot, normal),
        normal_size=np.linalg.norm(normal),
        pseudo_face=int(face),
        direct_face=j,
        location=side,
        aspect=aspect,
        near_x_mm=q[0],
        near_y_mm=q[1],
        near_z_mm=q[2],
        raw_winding=record["winding"],
        direct_winding=w,
        crossings=" ".join(map(str, counts)),
        inside=inside,
        signed_mm=-dist if inside else dist,
        distance_error_mm=abs(dist - abs(old)),
    )


def audit(root):
    import igl

    meta = json.loads((root / "case.json").read_text())
    case = PipCase(**meta["case"])
    keys = winding_targets(case)
    if not case.layers or keys is None:
        raise ValueError("巻き数の検査対象になった薄層または外縁細分のある立体を指定してください")
    jobs.verify_registration(root, meta)
    deck = jobs.make_deck(case)
    name = root / "input/model.feb"
    src = root / "raw/solve.xplt"
    record = json.loads((root / "worker.json").read_text())
    if (
        worker.digest(name) != meta["input_sha256"]
        or name.read_bytes() != deck.xml()
        or record["returncode"]
        or worker.digest(src) != record["files"][src.name]
    ):
        raise ValueError("対応する試行の入力または一次出力が変わっています")
    path = root / "results/checks.json"
    checks = json.loads(path.read_text())
    proof = checks["surface_overlap"]["winding"]
    if set(proof) != set(keys):
        raise ValueError("対象の閉曲面に不足があります")
    groups = defaultdict(dict)
    for target, events in proof.items():
        for event in events:
            ix = event["sample"]
            group = groups[event["step"], event["fraction"], target]
            if ix in group:
                raise ValueError("検査点が重複しています")
            group[ix] = event
    times, indices = xplt.state_times(src, case.times)
    deck.set_steps(times, indices)
    positions = mechanics.history(deck, xplt.read(src, times, deck=deck), with_support=True)
    if not set(keys).issubset(positions):
        raise ValueError("検査対象の配置が不足しています")
    rows = []
    for (step, u, target), group in groups.items():
        if not 0 <= step < len(times) or u is not None and (step < 1 or not 0 < u < 1):
            raise ValueError("検査位置が保存区間の外にあります")

        def frame(x, i=step, frac=u):
            return x[i] if frac is None else x[i - 1] * (1 - frac) + x[i] * frac

        grids = {k: frame(g) for k, g in positions.items()}
        v, f, points, sources = sample_frame(grids, target, u is not None)
        ids = np.array(sorted(group))
        if ids.min() < 0 or ids.max() >= len(points):
            raise ValueError("表面標本の欠落")
        tri = v[f]
        attrs = igl.signed_distance(points[ids], v, f, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)
        for i, raw in zip(ids, zip(*attrs, strict=True), strict=True):
            event = group[i]
            if (
                event["source"] != sources[i]
                or not np.array_equal(points[i], event["xyz_mm"])
                or frame(deck.angles) != event["angle_deg"]
            ):
                raise ValueError("巻き数を調べた標本が変わっています")
            rows.append(witness(event, target, tri, points[i], raw))
    return dict(
        case=case.key,
        steps=len(times),
        samples=checks["between_steps"]["intermediate_samples"],
        checked=len(rows),
        internal=sum(r["inside"] for r in rows),
        surface=sum(r["fraction"] is None for r in rows),
        intermediate=sum(r["fraction"] is not None for r in rows),
        max_distance_error_mm=max((r["distance_error_mm"] for r in rows), default=0.0),
        max_winding_error=max((abs(r["direct_winding"] - int(r["inside"])) for r in rows), default=0.0),
        xplt_sha256=record["files"][src.name],
        checks_sha256=worker.digest(path),
    ), rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result, rows = audit(a.folder)
    a.out.mkdir(parents=True)
    if rows:
        dest = a.out / "points.csv"
        with dest.open("w") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        result["points_sha256"] = worker.digest(dest)
    jobs.save(a.out / "diagnostic.json", dict(diagnostic_only=True, **result))
    print(result["case"], len(rows), result["max_distance_error_mm"], result["max_winding_error"])


if __name__ == "__main__":
    main()
