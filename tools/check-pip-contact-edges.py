"""両向きの接触点を立体へ戻し、法線荷重が面の継ぎ目に集まるかを調べる。"""

from __future__ import annotations

import argparse
import itertools
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import contact_edges, edge_contact, pressure

offset = runpy.run_path(str(Path(__file__).with_name("check-pip-offset.py")))
base = offset["base"]
same = base["same"]


def distribution(x, primary, other, radius, k, order, *, collect=None):
    """面積と合力は一回だけ、距離は両側各一点について集計する。"""
    paired = other.shape[1] == 4
    if k.shape != (len(primary),) or (paired and np.ptp(k)):
        raise ValueError("面別の係数が必要です。両投影の場合は一定の係数を使用します")
    surfaces = [contact_edges.Surface(x, idx) for idx in (primary, other)]
    sums = np.zeros((len(primary), 3))
    error = 0.0
    rows = []
    for rev in range(2 if paired else 1):
        a, b = (other, primary) if rev else (primary, other)
        pts = offset["sections"](x[a], x[b], order, radius, mapping=True)
        stiffness = np.full(len(a), k[0]) if rev else k
        for j in range(0, len(pts), 16384):
            chunk = pts[j : j + 16384]
            t = edge_contact.Contact.project(x, a, b, None, stiffness, chunk)
            error = max(error, t.error)
            right = t.position
            left = np.einsum("ij,ijk->ik", edge_contact.quad_weights(chunk[:, 0], chunk[:, 1]), x[a[t.primary]])
            on_a = surfaces[rev].near(t.primary, left)
            on_b = surfaces[1 - rev].near(t.target, right)
            first, second = (on_b, on_a) if rev else (on_a, on_b)
            index = t.target if rev else t.primary
            area = t.area * (0.5 if paired else 1.0)
            load = t.load * (0.5 if paired else 1.0)
            np.add.at(sums, index, np.column_stack([area, load, load**2 / area]))
            if collect is not None:
                # 各向きとも同じ主面の (u, v) で位置を返す。
                collect(index, chunk[:, 6:8] if rev else chunk[:, :2], area, load, rev)
            rows.append(np.column_stack([index, area, load, *first, *second]))
    return sums, error, np.vstack(rows) if rows else np.empty((0, 9))


def describe(z):
    """全域と指定した主面で代表距離と距離分布を計算する。"""
    if not len(z):
        return dict(defined=False, normal_N=0.0, area_mm2=0.0)
    _, area, load, d0, v0, a0, d1, v1, a1 = z.T
    w = load / load.sum()
    d = np.minimum(d0, d1)
    stats = dict(
        defined=True,
        normal_N=load.sum(),
        area_mm2=area.sum(),
        points=len(w),
        effective_mm2=load.sum() ** 2 / (load @ (load / area)),
        nearest_edge_mm=w @ d,
        nearest_vertex_mm=w @ np.minimum(v0, v1),
        first_nearer=w[d0 < d1].sum(),
        tied_distance=w[d0 == d1].sum(),
        first_open_and_nearer=w[np.isnan(a0) & (d0 < d1)].sum(),
        second_open_and_nearer=w[np.isnan(a1) & (d1 < d0)].sum(),
    )
    for k in (10, 25, 50, 100):
        stats[f"either_{k}_um"] = w[d <= k / 1000].sum()
        stats[f"both_{k}_um"] = w[np.maximum(d0, d1) <= k / 1000].sum()
    for side, values in (("first", (d0, v0, a0)), ("second", (d1, v1, a1))):
        stats.update({side + "_" + k: v for k, v in contact_edges.statistics(load, *values).items()})
    return stats


def measurement(m, key, i, order):
    first, other, r, k = m.model.surfaces[key]
    ref = m.original(i, key)
    x = m.xyz[i]
    sums, error, pts = distribution(x, first, other, r, k * m.info["scale"], order)
    rank = pressure.pressure_interval(*sums[:, :2].T)
    if order == m.info["order"]:
        same(sums[:, :2], m.area[key][i], "立体の両側の投影")
        if bool(ref) != bool(rank) or ref and ref["face_id"] != rank["face_id"]:
            raise ValueError("元の接触有無または順位が異なります")
    record = dict(
        trial=m.name,
        scale=m.info["scale"],
        contact=key,
        index=i,
        phase=m.steps[i]["phase"],
        angle_deg=float(m.steps[i]["angle_deg"]),
        order=order,
        face=rank["face_id"] if rank else None,
        p95_MPa=rank["p95_MPa"] if rank else None,
        solver_face=ref["face_id"] if ref else None,
        position_error_mm=error,
    )
    zones = dict(all=pts)
    if ref:
        zones["fixed"] = pts[pts[:, 0] == ref["face_id"] - 1]
    if rank:
        zones["p95"] = pts[pts[:, 0] == rank["face_id"] - 1]
    for zone, subset in zones.items():
        result = describe(subset)
        if zone == "all" and len(pts):
            same(
                [result["area_mm2"], result["normal_N"], result["effective_mm2"]],
                [*sums[:, :2].sum(0), sums[:, 1].sum() ** 2 / sums[:, 2].sum()],
                "距離別の積分",
            )
        yield record | dict(zone=zone) | result


def samples(ts, include_peaks):
    if len(ts) < 2 or len({t.name for t in ts}) != len(ts):
        raise ValueError("同じ厚さの異なる試行を 2 件以上指定してください")
    chosen = [set() for t in ts]
    for j, (a, b) in enumerate(itertools.pairwise(ts)):
        for key, i, _ in offset["peak_indices"](a, b):
            if j == 0:
                for item in chosen:
                    item.add((key, i))
            elif include_peaks:
                chosen[j].add((key, i))
                chosen[j + 1].add((key, i))
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("trials", type=Path, nargs="+")
    p.add_argument("--verified", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--all-peaks", action="store_true", help="最初の比較での最大差の姿勢に、後の各対の最大差の姿勢を追加"
    )
    a = p.parse_args()
    if a.out.exists():
        p.error("未使用の出力先が必要です")
    src, eps, _, _ = base["pulley"]["reference"](a.parent, coupled=True)
    if not src.deck.case.paired_contact:
        p.error("両面積分が必要です")
    checked = offset["cases"](a.verified, src)
    ts = [base["Trial"](q, src, eps, checked) for q in a.trials]
    schedule = samples(ts, a.all_peaks)
    rows = []
    for t, selected in zip(ts, schedule, strict=True):
        for key, i in sorted(selected):
            for order in (4, 8):
                for row in measurement(t, key, i, order):
                    rows.append(row | dict(fixed_pose=(key, i) in schedule[0]))
            print(t.name, key, i, flush=True)
    a.out.mkdir(parents=True)
    path = a.out / "distance.csv"
    offset["audit"]["write"](path, rows)
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            parent=src.deck.case.key,
            verified=worker.digest(a.verified / "loop.json"),
            trials={t.name: t.proof for t in ts},
            files={path.name: worker.digest(path)},
            rows=len(rows),
        ),
    )


if __name__ == "__main__":
    main()
