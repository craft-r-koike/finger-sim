"""横支靱帯と側索が交差する場所を、保存された立体の両面で調べる。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker, xplt
from fingersim.fem.pip import surfaces
from fingersim.fem.pip.model import PipCase

# interfaces() に含まれない組織同士。接触面に許した貫入はここでは使わない。
LIMIT = 1e-6


def barycentric(triangle, point):
    edge = triangle[1:] - triangle[0]
    v, _, rank, _ = np.linalg.lstsq(edge.T, point - triangle[0], rcond=None)
    w = np.r_[1 - v.sum(), v]
    if rank != 2 or w.min() < -1e-8 or not np.allclose(w @ triangle, point, rtol=1e-11, atol=1e-11):
        raise ValueError("最近点の面内座標を復元できません")
    return w


def material_grid(shape):
    """要素の添字を連続座標にする。面の中心と辺の中点も実空間と同じ並び。"""
    return surfaces.surface(np.moveaxis(np.indices(shape, dtype=float), 0, -1))


def coordinates(a, b, source, side):
    """幅の材料座標をそれぞれ掌側板端と縫合辺から測る。"""
    if side not in ("radial", "ulnar") or source not in ("band", "retinaculum"):
        raise ValueError("側と組織を指定してください")
    ret, band = (a, b) if source == "retinaculum" else (b, a)
    t, y, x = ret
    k, j, i = band
    if side == "radial":
        y, j = 10 - y, 6 - j
    return dict(ret_layer=t, ret_from_palm=y, ret_col=x, band_layer=k, band_from_seam=j, band_col=i)


def witness(source, target, *, organ, side):
    """表面検査と同じ標本。最大の重なりで巻き数、半直線と最近点を照合。"""
    import igl

    q = surfaces.surface(source)[2]
    v, f, _ = surfaces.surface(target)
    ids = np.flatnonzero(((q >= v.min(0)) & (q <= v.max(0))).all(1))
    if not len(ids):
        return None
    corrections = []
    dist = surfaces.signed(q[ids], v, f, check_winding=True, corrections=corrections)
    j = int(np.argmin(dist))
    if dist[j] >= -LIMIT:
        return None
    idx = int(ids[j])
    query = q[idx : idx + 1]
    sq, face, point = igl.point_mesh_squared_distance(query, v, f)
    inside, rays = surfaces.ray_membership(q[idx], v, f)
    if not inside or not np.isclose(np.sqrt(sq[0]), -dist[j], rtol=1e-10, atol=1e-10):
        raise ValueError("巻き数、半直線と最近面で重なりを確認できません")
    a = material_grid(source.shape[:-1])[2][idx]
    corners = f[face[0]]
    w = barycentric(v[corners], point[0])
    b = w @ material_grid(target.shape[:-1])[0][corners]
    return dict(
        depth_mm=-dist[j],
        count=int(np.sum(dist < -LIMIT)),
        limit_mm=LIMIT,
        sample=idx,
        face=int(face[0]),
        changes=len(corrections),
        crossings=" ".join(map(str, rays)),
        x_mm=q[idx, 0],
        y_mm=q[idx, 1],
        z_mm=q[idx, 2],
        nearest_x_mm=point[0, 0],
        nearest_y_mm=point[0, 1],
        nearest_z_mm=point[0, 2],
        **coordinates(a, b, organ, side),
    )


def read(job):
    meta = json.loads((job / "case.json").read_text())
    c = PipCase(**meta["case"])
    if not c.layers or c.volar or c.level or c.extension or c.variant == "transverse-release":
        raise ValueError("両側の横支靱帯を縫合した延長なしの背側の基準格子が必要です")
    trial = jobs.read_trial(job, c, meta)
    row = trial.row
    if row["status"] == "failed" and "last_geometry" not in row:
        raise ValueError("最後に保存された形状が不明です")
    path = job / "raw" / "solve.xplt"
    t = xplt.saved_times(path)
    if not len(t) or not (np.diff(t) > 0).all() or t[0] != 0 or t[-1] > c.times[-1] + 1e-6:
        raise ValueError("保存時刻が不正です")
    deck = trial.deck
    u = xplt.read(path, t, deck=deck)["displacement", 0]
    if not np.isfinite(u).all():
        raise ValueError("非有限変位")
    exact = {float(np.float32(v)): v for v in c.times}
    angles = np.interp([exact.get(v, v) for v in t], c.times, c.angles)
    history = []
    for side in ("radial", "ulnar"):
        names = ["retinaculum_" + side, "band_" + side]
        a, b = [deck.sheets[k].nodes for k in names]
        edge = 0 if side == "radial" else -1
        if not np.array_equal(a[:, edge], b[:, -1 - edge, 19:23]) or b.shape[1] != 7 or a.shape[1] != 11:
            raise ValueError("縫合位置または幅の区画数が異なります")
        for first, second in [names, names[::-1]]:
            if (first, second) in surfaces.interfaces(deck) or (second, first) in surfaces.interfaces(deck):
                raise ValueError("未許可の交差を調べる条件と一致しません")
            grids = [deck.sheets[k].reference + u[:, deck.sheets[k].nodes - 1] for k in (first, second)]
            key = first + "_into_" + second
            events = []
            for i, (x, y) in enumerate(zip(*grids, strict=True)):
                info = witness(x, y, organ=first.split("_")[0], side=side)
                if info:
                    events.append(
                        dict(pair=key, step=i, angle_deg=angles[i], previous_deg=angles[max(i - 1, 0)], **info)
                    )
            if "last_geometry" in row:
                expected = row["last_geometry"]["first_excess"].get(key)
                if (expected is not None) != bool(events) or (
                    events
                    and (
                        expected["step"] != events[0]["step"]
                        or expected["limit_mm"] != LIMIT
                        or not np.isclose(expected["mm"], events[0]["depth_mm"], atol=1e-10, rtol=1e-10)
                    )
                ):
                    raise ValueError("元の最初の超過と一致しません")
            history.extend(events)
    return dict(
        trial=c.key,
        layers=c.layers,
        variant=c.variant,
        check_jacobians=c.ls_check_jacobians,
        input=meta["input_sha256"],
        xplt=worker.digest(path),
        states=len(t),
        last_angle_deg=float(angles[-1]),
        status=row["status"],
    ), history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    trials = {}
    rows = []
    for folder in a.jobs:
        case, events = read(folder)
        tag = case["trial"]
        if tag in trials:
            raise ValueError("同じ入力が重複しています")
        trials[tag] = case
        rows.extend(dict(trial=tag, **event) for event in events)
        print(tag, len(events), min((e["step"] for e in events), default=None), flush=True)
    a.out.mkdir(parents=True)
    index = dict(diagnostic_only=True, trials=trials, records=len(rows))
    if rows:
        out = a.out / "overlap.csv"
        with out.open("x", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        index["sha256"] = worker.digest(out)
    jobs.save(a.out / "seam.json", index)


if __name__ == "__main__":
    main()
