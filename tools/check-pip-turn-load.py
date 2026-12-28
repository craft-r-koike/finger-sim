"""同一角度の別解を検証し、選択した材料点への微小な外力に対する増分剛性を照合。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np
from numpy.linalg import norm
from scipy.sparse.linalg import splu

from fingersim.fem import jobs, worker
from fingersim.fem.pip import surfaces

turn = runpy.run_path(str(Path(__file__).with_name("check-pip-turn.py")))
audit = turn["audit"]


def vector(station, size):
    c = np.zeros(size)
    j = 3 * station.index
    c[j : j + 3] = station.axis
    if abs(c @ c - 1) > 1e-12:
        raise ValueError("微小変位の向きが不正です")
    return c


def response(K, c):
    """指定した軸方向の単位荷重による変形を求め、材料点の変位で割る。"""
    z = splu(K, permc_spec="MMD_AT_PLUS_A").solve(c)
    den = c @ z
    if not np.isfinite(z).all() or norm(K @ z - c) > 1e-7 or abs(den) < 1e-12:
        raise ValueError("材料点への単位荷重に対する線形応答の精度不足")
    return z / den, 1.0 / den


def reaction(m, root, station, increment):
    """角度を固定し、指定変位に必要な外力を未知数とする。正方向に押す力を正とする。"""
    c = vector(station, len(root.residual))
    z, _ = response(root.tangent, c)
    x = root.x.copy()
    x[m.movable] += (m.P @ (increment * z)).reshape(-1, 3)
    m.sync_carriage(x)
    target = station.distance(root.x) + increment
    if m.max_step(root.x, x) < 1:
        raise ValueError("応答の初期予測で交差")
    for it in range(33):
        s = m.evaluate(x)
        f = float(c @ s.residual)
        err = norm(s.residual - c * f)
        if abs(station.distance(x) - target) > 1e-10:
            raise ValueError("指定した材料点の微小変位と一致しません")
        if err < 1e-11:
            if m.max_step(root.x, x) < 1 or m.intersects(x):
                raise ValueError("微小変位の間に交差")
            return s, it, err, f
        if it == 32:
            break
        z = splu(s.tangent, permc_spec="MMD_AT_PLUS_A").solve(np.c_[-s.residual, c])
        a, b = c @ z
        if abs(b) < 1e-12:
            raise ValueError("微小変位の修正が不定です")
        delta = (m.P @ (z[:, 0] - z[:, 1] * (a / b))).reshape(-1, 3)
        for sub in range(16):
            y = x.copy()
            y[m.movable] += 2.0**-sub * delta
            m.sync_carriage(y)
            v = m.evaluate(y, tangent=False).residual
            if norm(v - c * (c @ v)) < err and m.max_step(x, y) == 1:
                x = y
                break
        else:
            break
    raise RuntimeError("微小変位に対する再平衡が未収束です")


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify(m, folder, station, items, *, curve):
    last = None
    for i, row in enumerate(items):
        name = f"step-{i:04d}.npy" if curve else f"equal-{i}.npy"
        path = folder / name
        if row["file"] != name or worker.digest(path) != row["sha256"] or not 0 <= int(row["newton"]) <= 32:
            raise ValueError("座標の照合情報が不正です")
        point = turn["Point"](float(row["time"]), np.load(path, allow_pickle=False), int(row["newton"]))
        if point.x.shape != m.X.shape or not np.isfinite(point.x).all():
            raise ValueError("座標が不正です")
        info = turn["observe"](m, point, station, path, last, verify=True)
        for key in ("file", "sha256"):
            info.pop(key)
        audit["check_row"](row, info)
        if curve:
            last = point
        yield point


def start(a):
    m, steps, *_ = turn["prepare"](a.parent, a.probe)
    src = json.loads((a.path / "source.json").read_text())
    done = json.loads((a.path / "diagnostic.json").read_text())
    if (
        src["source"] != worker.digest(a.probe / "source.json")
        or src["prefix"] != worker.digest(a.probe / "steps.csv")
        or src["case"] != m.d.case.key
        or done["complete_cycle"]
        or done["accepted"]
        or any(done["hashes"][k] != worker.digest(a.path / k) for k in ("curve.csv", "equal.csv", "source.json"))
    ):
        raise ValueError("経路の照合情報または初期条件と一致しません")
    x, y = (turn["seed"](m, a.probe, steps, j).x for j in (-2, -1))
    station = turn["Station"].select(m, x, y)
    site = {k: np.argwhere(g == station.node).tolist() for k, g in m.grid.items() if (g == station.node).any()}
    if (
        src["node"] != 1 + station.node
        or src["site"] != site
        or not np.array_equal(src["origin"], station.origin)
        or not np.allclose(src["axis"], station.axis, rtol=0, atol=1e-12)
    ):
        raise ValueError("観測する材料点が異なります")
    rows = table(a.path / "curve.csv")
    equal = table(a.path / "equal.csv")
    if len(rows) < 3 or len(rows) != done["points"] or len(equal) != done["roots"] or not equal:
        raise ValueError("保存数が不正です")
    s = np.array([float(r["s_mm"]) for r in rows])
    if (
        abs(s[1]) > 1e-9
        or np.any(np.diff(s) <= 0)
        or (np.diff(s[1:]) > src["step_mm"] + 1e-9).any()
        or abs(s[-1] - src["length_mm"]) > 1e-9
        or any(abs(float(r["angle_deg"]) - src["at_deg"]) > 1e-9 for r in equal)
    ):
        raise ValueError("材料点の変位か角度が異なります")
    ps = list(verify(m, a.path, station, rows, curve=True))
    if not np.array_equal(ps[0].x, x) or not np.array_equal(ps[1].x, y):
        raise ValueError("経路の始点が異なります")
    m.d.set_steps(np.array([p.t for p in ps]), np.arange(len(ps)))
    positions = {k: np.stack([p.x[g] for p in ps]) for k, g in m.grid.items()}
    overlap = surfaces.penetration(m.d, positions)[0]
    swept = surfaces.swept(m.d, positions)
    bounds = []
    for i, p in enumerate(ps):
        state = m.evaluate(p.x, tangent=False)
        bounds.extend(audit["gap_rows"](m, state, i))
    checks = dict(
        surfaces=overlap,
        between_steps=swept,
        max_upper_ratio=max(r["upper_mm"] / r["limit_mm"] for r in bounds),
        gap_violations=sum(r["state"] != "within" for r in bounds),
    )
    xs = list(verify(m, a.path, station, equal, curve=False))
    for i, p in enumerate(xs):
        if any(abs(p.x[m.tissue] - q.x[m.tissue]).max() < 1e-7 for q in xs[:i]):
            raise ValueError("保存された平衡点に重複があります")
    return m, src, station, xs, checks, bounds


def check_shape(m, state):
    g = list(audit["gap_rows"](m, state, 0))
    overlap = surfaces.penetration(m.d, {k: state.x[ids][None] for k, ids in m.grid.items()})[0]
    return dict(
        gap_upper_ratio=max(r["upper_mm"] / r["limit_mm"] for r in g),
        gaps_ok=all(r["state"] == "within" and r["peak_mm"] <= r["limit_mm"] for r in g),
        surfaces_ok=overlap["ok"],
        lower_J=audit["material"](m, state, {}),
    )


def run(a):
    m, src, station, roots, checks, bounds = start(a)
    history = []
    responses = []
    a.out.mkdir(parents=True)
    audit["write"](a.out / "normal.csv", bounds)
    for i, p in enumerate(roots):
        m.d.set_steps(np.array([p.t]), np.array([0]))
        m.prescribe(p.x, p.t)
        # 収束点を一段厳密に修正し、元の座標との差も残す。
        base = m.evaluate(p.x)
        if base.error > 1e-11:
            z = splu(base.tangent, permc_spec="MMD_AT_PLUS_A").solve(-base.residual)
            y = base.x.copy()
            y[m.movable] += (m.P @ z).reshape(-1, 3)
            m.sync_carriage(y)
            base = m.evaluate(y)
        if base.error > 1e-11 or m.intersects(base.x) or m.max_step(p.x, base.x) < 1:
            raise RuntimeError("同一角の再平衡が不十分です")
        c = vector(station, len(base.residual))
        v, k = response(base.tangent, c)
        shape = check_shape(m, base)
        for h in ((0.032, 0.016, 0.008, 0.004) if a.finite else ()) + (0.002, 0.001, 0.0005):
            force = []
            plusminus = []
            for sign in (-1, 1):
                state, count, error, f = reaction(m, base, station, h * sign)
                force.append(f)
                plusminus.append(state.x[m.movable])
                name = f"root-{i}-{len(history):02d}.npy"
                np.save(a.out / name, state.x, allow_pickle=False)
                history.append(
                    dict(
                        root=i,
                        angle_deg=src["at_deg"],
                        delta_mm=h * sign,
                        newton=count,
                        error_N=error,
                        force_N=f,
                        file=name,
                        sha256=worker.digest(a.out / name),
                        **check_shape(m, state),
                    )
                )
            slope = (force[1] - force[0]) / (2 * h)
            fd = (plusminus[1] - plusminus[0]) / (2 * h)
            pred = (m.P @ v).reshape(-1, 3)
            row = dict(
                root=i,
                angle_deg=src["at_deg"],
                delta_mm=h,
                stiffness_N_mm=k,
                central_N_mm=slope,
                difference_N_mm=slope - k,
                tangent_relative=abs(slope - k) / abs(k),
                motion_relative=norm(fd - pred) / norm(pred),
                force_min_N=force[0],
                force_plus_N=force[1],
                base_error_N=base.error,
                base_correction_mm=abs(base.x - p.x).max(),
                **shape,
            )
            responses.append(row)
            print(i, h, k, slope, row["motion_relative"], flush=True)
    audit["write"](a.out / "response.csv", responses)
    audit["write"](a.out / "probe.csv", history)
    jobs.save(
        a.out / "checks.json",
        dict(
            diagnostic=worker.digest(a.path / "diagnostic.json"),
            source=src,
            checks=checks,
            accepted=False,
            perturbations=len(history),
            shapes_ok=all(z["surfaces_ok"] and z["gaps_ok"] and z["lower_J"] > 0 for z in history + responses),
            hashes={k: worker.digest(a.out / k) for k in ("response.csv", "probe.csv", "normal.csv")},
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("probe", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--finite", action="store_true", help="有限変位を加えた非線形応答も保存する")
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
