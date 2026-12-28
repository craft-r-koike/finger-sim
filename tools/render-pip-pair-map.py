"""両方向の接触積分を面の組に割り付ける。両辺で面積・力・P95 を復元し立体と対応させる。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip.pressure import pressure_interval

tools = Path(__file__).parent
paired = runpy.run_path(str(tools / "check-pip-paired.py"))
names = {"fds_radial_fdp": ("橈側 FDS", "FDP"), "fds_ulnar_fdp": ("尺側 FDS", "FDP"), "fdp_a3": ("A3", "FDP")}


def links(first, second, sizes, k):
    """同じ面対に属する点を一まとめにする。点の重みは求解時と同じ 1/2。"""
    if len(sizes) != 2 or min(sizes) < 1 or not 0 < k < np.inf:
        raise ValueError("面数または係数の不正")
    keys, values = [], []
    for side, q in enumerate((first, second)):
        if q.ndim != 2 or q.shape[1] != 8 or not np.isfinite(q).all():
            raise ValueError("積分点に欠落があります")
        if not len(q):
            continue
        pair = q[:, 4:6][:, :: -1 if side else 1]
        ids = pair.astype(int)
        if (
            not np.array_equal(pair, ids)
            or np.any(ids < 0)
            or np.any(ids >= sizes)
            or np.min(q[:, 2:4]) <= 0
            or np.min(q[:, [0, 1, 6, 7]]) < -1e-10
            or np.max(q[:, [0, 1, 6, 7]]) > 1 + 1e-10
        ):
            raise ValueError("積分点の面、面積、法線貫入、局所座標が不正です")
        keys.append(np.ravel_multi_index(ids.T, sizes))
        values.append(np.column_stack((q[:, 2] * 0.5, q[:, 2] * 0.5 * q[:, 3] * k)))
    if not keys:
        return np.empty((0, 4))
    ij, inv = np.unique(np.concatenate(keys), return_inverse=True)
    sums = [np.bincount(inv, weights=v) for v in np.vstack(values).T]
    return np.column_stack((*np.unravel_index(ij, sizes), *sums))


def margins(edges, sizes):
    """A を面積、F を荷重とし、Σ F²/A のうち区画内の差として消える分を記録する。"""
    result = []
    area, force = edges[:, 2:].T
    for i, size in enumerate(sizes):
        ix = edges[:, i].astype(int)
        A = np.bincount(ix, area, minlength=size)
        F = np.bincount(ix, force, minlength=size)
        rank = pressure_interval(A, F)
        mean = np.divide(F, A, out=np.zeros_like(F, dtype=float), where=A > 0)
        within = (area * (force / area - mean[ix]) ** 2).sum()
        if not np.isclose(np.sum(force * force / area), within + np.sum(F * mean), atol=1e-12, rtol=1e-11):
            raise ValueError("面内と面間の二次モーメントが不一致")
        spread = float(np.sqrt(within / area.sum())) if rank else None
        result.append((A, F, rank, spread))
    return result


def interval(rank):
    return (
        [
            rank[k]
            for k in (
                "face_id",
                "p95_MPa",
                "face_area_mm2",
                "face_load_N",
                "distance_to_low_mm2",
                "distance_to_high_mm2",
            )
        ]
        if rank
        else []
    )


def map_step(m, x, i, key):
    c = m.d.case
    j, a, b, eps, radius = m.par[key]
    surfaces = (a, b)
    sizes = tuple(map(len, surfaces))
    if np.ptp(eps) or b.shape[1] != 4:
        raise ValueError("同一公称係数の四角形面が必要です")
    points = []
    for side in (0, 1):
        A, B = x[surfaces[side]], x[surfaces[1 - side]]
        q = paired["quad"]["sections"](A, B, c.section_order, radius, mapping=True)
        if len(q):
            # 投影先が当該面にあるか、節点力とは別に三次元で検査。
            u, v, _, gap, h, index, r, s = q.T
            p, t = A[h.astype(int)], B[index.astype(int)]
            gu, gv = paired["tangents"](p, u, v)
            n = np.cross(gu, gv)
            n /= np.linalg.norm(n, axis=1)[:, None]
            source = np.einsum("ij,ijk->ik", paired["quad_weights"](u, v), p)
            target = np.einsum("ij,ijk->ik", paired["quad_weights"](r, s), t)
            if np.linalg.norm(source - target - gap[:, None] * n, axis=1).max() > 1e-8:
                raise ValueError("接触位置と対応面が一致しません")
        points.append(q)
    edges = links(*points, sizes, eps[0])
    result = dict(area=edges[:, 2].sum(), force=edges[:, 3].sum(), edges=edges.tolist(), sides=[])
    totals = {}
    for side, (area, force, computed, spread) in enumerate(margins(edges, sizes)):
        group = 2 * j + 1 + side
        raw = [m.f["fs " + k, group][i, :, 0].astype(float) for k in ("contact area", "normal load")]
        rank = pressure_interval(*raw)
        if bool(rank) != bool(computed):
            raise ValueError("保存面と接触有無が異なります")
        if rank and abs(rank["p95_MPa"] - computed["p95_MPa"]) > 0.001:
            raise ValueError(f"順位の照合ができません {i} {key} {side}")
        diff = [abs(x - y).max() for x, y in zip(raw, (area, force), strict=True)]
        if max(diff) > 0.001:
            raise ValueError(f"面ごとの荷重・面積の照合ができません {i} {key} {side}")
        result["sides"].append(dict(saved=interval(rank), replay=interval(computed), rms=spread))
        head = "left_" if not side else "right_"
        totals.update({head + "area_error_mm2": diff[0], head + "force_error_N": diff[1], head + "within_MPa": spread})
        for k in ("face_id", "p95_MPa", "face_area_mm2", "face_load_N", "distance_to_low_mm2", "distance_to_high_mm2"):
            totals[head + k] = rank[k] if rank else None
        totals[head + "replayed_face"] = computed["face_id"] if computed else None
        totals[head + "rank_match"] = not rank or computed["face_id"] == rank["face_id"]
        totals[head + "replayed_MPa"] = computed["p95_MPa"] if computed else None
    return result, totals


def surface_part(ids):
    nodes, cells = np.unique(ids.ravel(), return_inverse=True)
    return nodes, cells.reshape(ids.shape).tolist()


def build(m):
    c = m.d.case
    if not c.paired_contact or not c.volar or c.reverse or not c.layers:
        raise ValueError("標準向き、両面積分の掌側立体が必要です")
    paired["check_hash"](m.info, c.contact_tangent != "standard")
    low = paired["coordinates"](m)
    steps = m.d.base_indices[c.preload :]
    data = dict(
        job=c.key,
        source=m.info["files"]["solve.xplt"],
        order=c.section_order,
        layers=c.layers,
        precise=low is not None,
        contacts={},
    )
    summary = []
    for key, labels in names.items():
        j, a, b, _, _ = m.par[key]
        grids = [surface_part(ids) for ids in (a, b)]
        widths = [m.d.contacts[key][i][0].shape[:2] for i in (0, 1)]
        if any(len(w) != 2 or np.prod(w) != len(mesh) for w, (_, mesh) in zip(widths, grids, strict=True)):
            raise ValueError("表面の材料座標が一致しません")
        group = dict(labels=labels, meshes=[mesh for _, mesh in grids], widths=widths, frames=[])
        for i in steps:
            x = m.x + m.f["displacement", 0][i]
            if low is not None:
                x += low[i]
            frame, values = map_step(m, x, i, key)
            phase = "flexion" if i <= m.d.angles.argmax() else "extension"
            frame.update(angle=m.d.angles[i], phase=phase, xyz=[np.round(x[nodes], 6).tolist() for nodes, _ in grids])
            summary.append(
                dict(
                    job=c.key,
                    source=data["source"],
                    contact=key,
                    step=int(i),
                    phase=phase,
                    angle_deg=frame["angle"],
                    pairs=len(frame["edges"]),
                    area_mm2=frame["area"],
                    force_N=frame["force"],
                    **values,
                )
            )
            group["frames"].append(frame)
        data["contacts"][key] = group
        print(key, len(steps), sum(len(f["edges"]) for f in group["frames"]), flush=True)
    return data, summary


def render(data, out):
    assets = tools / "pip-diagnostics"
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    doc = (assets / "pairs.html").read_text().replace("/*STYLE*/", (assets / "pairs.css").read_text())
    doc = doc.replace("/*APP*/", (assets / "pairs.js").read_text()).replace("/*DATA*/", text)
    out.write_text(doc)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    m = paired["quad"]["Frozen"](args.job, allow_paired=True)
    data, rows = build(m)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "paired-map.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    render(data, args.out / "index.html")
    if any(not r[k + "_rank_match"] for r in rows for k in ("left", "right")):
        raise SystemExit("再積分で P95 の順位面が替わりました。診断専用。")


if __name__ == "__main__":
    main()
