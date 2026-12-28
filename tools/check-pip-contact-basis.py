"""同一の付着縁を別経路で解いたとき、変位と、接触の乗数が作る節点力を分けて検査。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np
from numpy.linalg import norm

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold

peak = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-peak.py")))
gradient = peak["gradient"]


def scatter(ids, gradient, split):
    """同じ節点が一つの拘束に複数回現れる場合も足し、物体ごとにも分ける。"""
    if (
        ids.ndim != 2
        or ids.shape + (3,) != gradient.shape
        or not np.issubdtype(ids.dtype, np.integer)
        or not 0 < split < ids.shape[1]
        or not len(ids)
        or ids.min() < 0
        or not np.isfinite(gradient).all()
    ):
        raise ValueError("節点と接触力の配分が不正です")
    unique, inv = np.unique(ids, return_inverse=True)
    A = np.zeros((len(ids), 2, len(unique), 3))
    np.add.at(
        A,
        (np.arange(len(ids))[:, None], (np.arange(ids.shape[1]) >= split).astype(int), inv.reshape(ids.shape)),
        -gradient,
    )
    return unique, A


def decompose(A, delta):
    """乗数の差のうち実際に節点力を変える成分と数値的な零空間の成分。"""
    if (
        A.ndim != 2
        or delta.shape != (A.shape[0],)
        or not np.isfinite(A).all()
        or not np.isfinite(delta).all()
        or 0 in A.shape
    ):
        raise ValueError("接触の係数と乗数の大きさが一致しません")
    # 列が少ない場合でも左特異ベクトルを落とさない。
    u, s, _ = np.linalg.svd(A, full_matrices=A.shape[0] > A.shape[1])
    tol = max(A.shape) * np.finfo(float).eps * s[0]
    rank = int(np.sum(s > tol))
    w = u[:, :rank]
    effective = w @ (w.T @ delta)
    other = delta - effective
    if norm(A.T @ other) > 10 * max(tol, 1e-15) * max(norm(delta), 1e-20):
        raise ArithmeticError("節点力を変えない成分の検算に失敗しました")
    return dict(
        rank=rank,
        nullity=len(delta) - rank,
        threshold=tol,
        singular=s.tolist(),
        force_difference_N=norm(A.T @ delta),
        force_free_N=norm(other),
        effective_N=norm(effective),
    ), other


def test_multipliers(A, indices, mu, gaps, valid, residual):
    loads = np.tensordot(mu, A, axes=1)
    trial = residual.copy()
    trial[indices] += loads.sum(0)
    loaded = mu > 0
    error = norm(trial)
    worst = np.max(abs(gaps[loaded]), initial=0.0)
    bad = int(np.count_nonzero(~valid[loaded]))
    return loads, dict(
        norm_N=error,
        active=int(np.sum(loaded)),
        invalid=bad,
        worst_gap_mm=worst,
        accepted=bool(not bad and worst < 1e-10 and error < 1e-9 and mu.min() >= 0),
    )


def endpoint(m, hinge, x, mu, alt, ix):
    state = m.evaluate(x, tangent=False)
    # 上位の誤差判定と独立に非固定自由度だけを使う。
    force = np.zeros_like(x)
    force[state.free] = state.residual.reshape(-1, 3)
    valid, gaps = hinge.eligible(x), hinge.gaps(x)
    if not np.isfinite(gaps[valid]).all() or np.min(gaps[valid], initial=0.0) < -1e-10:
        raise ValueError("元の平衡点に隙間条件の違反があります")
    selected = hinge.selected_gradients(x, ix) if hasattr(hinge, "selected_gradients") else hinge.gradients(x)[ix]
    nodes, B = scatter(hinge.ids[ix], selected, hinge.split)
    free = np.isin(nodes, state.free)
    A = B.copy()
    A[:, :, ~free] = 0.0
    _, own = test_multipliers(A, nodes, mu[ix], gaps[ix], valid[ix], force)
    _, cross = test_multipliers(A, nodes, alt[ix], gaps[ix], valid[ix], force)
    q = np.tensordot(mu[ix], B, axes=1)
    actual = np.array(hinge.resultants(x, mu))
    if (
        not own["accepted"]
        or not np.allclose(actual[:, nodes], q, rtol=1e-12, atol=1e-14)
        or norm(actual.sum((0, 1))) > 1e-10
        or norm(np.cross(x, actual).sum((0, 1))) > 1e-10
    ):
        raise ValueError("片側条件の節点力を照合できません")
    d = alt[ix] - mu[ix]
    check, null = decompose(A.sum(1).reshape(len(ix), -1), d)
    all_nodes, _ = decompose(B.sum(1).reshape(len(ix), -1), d)
    separate, _ = decompose(B.reshape(len(ix), -1), d)
    details = [
        dict(
            index=int(k),
            own_N=mu[k],
            other_N=alt[k],
            other_minus_own_N=change,
            null_N=component,
            eligible=bool(valid[k]),
            gap_mm=gaps[k] if valid[k] else None,
            nodes=" ".join(str(n) for n in hinge.ids[k]),
        )
        for k, change, component in zip(ix, d, null, strict=True)
    ]
    return (
        actual,
        dict(
            original=own,
            cross=cross,
            movable=check,
            all_nodes=all_nodes,
            separated=separate,
            stations=hinge.station_loads(x, mu),
        ),
        details,
    )


def load(parent, path, base, verify):
    meta = json.loads((path / "source.json").read_text())
    bases = {worker.digest(base / "source.json"): base}
    verified = gradient["wall_index"]([verify])
    (m, x, stress), settings, digest = peak["get"](parent, path, bases, verified)
    mu = np.load(path / "multipliers.npy", allow_pickle=False)
    params = settings.pop("contact")
    if params.pop("mode") != "edges" or mu.ndim != 2 or len(mu) != 1 or not np.isfinite(mu).all() or mu.min() < 0:
        raise ValueError("圧縮反力がある辺の検査に限定します")
    for name in ("early_edges", "predictor", "track_active", "free_stations"):
        params.pop(name, None)
    params["columns"] = meta["conditions"]["columns"]
    params["layers"] = meta["conditions"]["layers"]
    return (
        m,
        x,
        mu[0],
        dict(settings=settings, parameters=params, base=meta["source"]),
        dict(
            hash=digest,
            source=worker.digest(path / "source.json"),
            conditions=meta["conditions"],
            peak_MPa=stress,
            audit=worker.digest(verify / "fold-trials.csv"),
            seed_tip=meta.get("seed_tip"),
        ),
    )


def states(model, h, x, a, y, b):
    if a.shape != b.shape or len(a) != len(h.ids):
        raise ValueError("接触候補数の不一致")
    ix = np.flatnonzero((a > 0) | (b > 0))
    if not len(ix):
        raise ValueError("少なくとも一方の状態で接触する姿勢が必要です")
    qt, left, rows = endpoint(model, h, x, a, b, ix)
    qs, right, more = endpoint(model, h, y, b, a, ix)
    diff = qt - qs
    summary = dict(
        union=len(ix),
        candidates=len(a),
        switched=int(np.count_nonzero((a > 0) != (b > 0))),
        nodes=len(x),
        coordinate_max_mm=abs(x - y).max(),
        multiplier_max_N=abs(a - b).max(),
        multiplier_delta_N=norm(b - a),
        nodal_delta_N=norm(diff.sum(0)),
        separate_delta_N=norm(diff),
        resultant_delta_N=norm(diff[1].sum(0)),
        moment_delta_N_mm=norm((np.cross(x, qt[1]) - np.cross(y, qs[1])).sum(0)),
        endpoints=[left, right],
    )
    return summary, rows, more


def compare(parent, base, paths, verified, out):
    p = peak["field"]["api"]["read"](parent)
    (m, x, a, params, head), (second, y, b, other, last) = [
        load(p, d, base, v) for d, v in zip(paths, verified, strict=True)
    ]
    if params != other or not np.array_equal(m.X, second.X) or not np.array_equal(m.movable, second.movable):
        raise ValueError("元の格子・材料・接触候補の設定が一致しません")
    del second
    kwargs = dict(params["parameters"])
    kwargs.pop("audit")
    h = fold.RimEdges(m.X, m.grid, m.mount, **kwargs)
    z, rows, more = states(m, h, x, a, y, b)
    z.update(diagnostic_only=True, inputs=[head, last], configuration=params)
    left, right = z["endpoints"]
    out.mkdir(parents=True)
    dst = out / "active.csv"
    with dst.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["endpoint", *rows[0]], lineterminator="\n")
        w.writeheader()
        for j, group in enumerate((rows, more)):
            w.writerows(dict(endpoint=j, **r) for r in group)
    z["table"] = worker.digest(dst)
    jobs.save(out / "diagnostic.json", z)
    print(
        z["nodes"],
        z["coordinate_max_mm"],
        z["nodal_delta_N"],
        z["switched"],
        left["movable"]["nullity"],
        right["movable"]["nullity"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--wall", type=Path, nargs=2, required=True)
    p.add_argument("--verified", type=Path, nargs=2, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    compare(a.parent, a.base, a.wall, a.verified, a.out)


if __name__ == "__main__":
    main()
