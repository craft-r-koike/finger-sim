"""HEX8 の双一次表面を別の分割で検査する。基準の中心分割と区別する。"""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from barrier import build

from fingersim.fem import worker
from fingersim.fem.pip.seam import surface_map
from fingersim.fem.pip.sheath import FLEXORS
from fingersim.fem.pip.surfaces import boundary
from fingersim.fem.pip.wide_study import intersections


def surface_grid(sh, n, level):
    ids, q, _, _ = boundary(sh.nodes.shape)
    subset = sh.nodes.ravel()[ids] - 1
    P = sp.csr_matrix((np.ones(len(ids)), (np.arange(len(ids)), subset)), shape=(len(ids), n))
    for _ in range(level):
        edge = np.stack([q, np.roll(q, -1, axis=1)], axis=-1).reshape(-1, 2)
        uniq, inv = np.unique(np.sort(edge, axis=1), axis=0, return_inverse=True)
        center = np.arange(len(q)) + P.shape[0] + len(uniq)
        ends = P.shape[0] + inv.reshape(-1, 4)
        P = sp.vstack(
            [P, (P[uniq[:, 0]] + P[uniq[:, 1]]) * 0.5, (P[q[:, 0]] + P[q[:, 1]] + P[q[:, 2]] + P[q[:, 3]]) * 0.25],
            format="csr",
        )
        q = np.stack([q, ends, np.broadcast_to(center[:, None], q.shape), np.roll(ends, 1, axis=1)], axis=-1).reshape(
            -1, 4
        )
    V, _, F = surface_map(q, P.shape[0])
    edges = np.unique(np.sort(F[:, :2], axis=1), axis=0)
    V = V @ P

    def get(x):
        pts = V @ x
        return pts, F, np.vstack([pts, pts[edges].mean(1)])

    return get


def probe(src, dest, levels, stride):
    report = json.loads((src / "summary.json").read_bytes())
    if worker.digest(src / "states.npz") != report["states_sha256"]:
        raise ValueError("検査用の状態が一致しません")
    s = build(SimpleNamespace(**report["settings"]))
    with np.load(src / "states.npz") as f:
        q = f["unknowns"]
        t = f["time_s"]
    if len(t) != report["states"] or stride < 1 or not all(0 <= j <= 3 for j in levels):
        raise ValueError("時刻数または検査格子が不正です")
    ids = np.union1d(np.arange(0, len(t), stride), len(t) - 1)
    rows = []
    for level in levels:
        grids = {k: surface_grid(s.deck.sheets[k], s.n, level) for k in ("sheath", *FLEXORS)}
        for i in ids:
            x = s.pose(q[i])
            sh = grids["sheath"](x)
            hits = {}
            for k in FLEXORS:
                meshes = dict(sheath=sh)
                meshes[k] = grids[k](x)
                hits[k + "_mm"] = max([depth for pair, depth in intersections(meshes)], default=0.0)
            rows.append(dict(factor=2**level, time_s=t[i], sample=i, peak_mm=max(hits.values()), **hits))
        print(level, max((v["peak_mm"], v["time_s"]) for v in rows if v["factor"] == 2**level), flush=True)
    with dest.open("w", encoding="utf8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return max(v["peak_mm"] for v in rows) <= 0.004


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--stride", type=int, default=1)
    raise SystemExit(0 if probe(**vars(parser.parse_args())) else 1)
