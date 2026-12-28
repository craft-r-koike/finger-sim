"""指定角で止まった背側の平衡を、側索等の材料点一つの変位を座標にして追跡する。

角度は未知数とする。材料点には力や拘束反力を加えず、残差の全成分を満たす。
角度が折り返す経路は元の単調な屈伸試験の代用にはしない。
"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.linalg import norm
from scipy.sparse.linalg import splu

from fingersim.fem import jobs, worker
from fingersim.fem.pip import surfaces

audit = runpy.run_path(str(Path(__file__).with_name("summarize-pip-dorsal.py")))
api = audit["api"]
Cutback = api["Cutback"]


@dataclass
class Point:
    t: float
    x: np.ndarray
    steps: int = 0


@dataclass
class Station:
    index: int
    node: int
    origin: np.ndarray
    axis: np.ndarray

    def distance(self, x):
        return float(self.axis @ (x[self.node] - self.origin))

    @classmethod
    def select(cls, m, x, y):
        change = (y - x)[m.free]
        i = int(np.argmax(norm(change, axis=1)))
        length = norm(change[i])
        if not 1e-10 < length < np.inf:
            raise ValueError("変位差を使う材料点を指定できません")
        node = int(m.free[i])
        return cls(i, node, y[node].copy(), change[i] / length)


def direction(k, r, rt, station):
    """[K R_t; n^T 0] を同じ分解への二つの右辺で解く。n は一節点だけで非零。"""
    z = splu(k, permc_spec="MMD_AT_PLUS_A").solve(np.c_[-r, -rt])
    j = station.index * 3
    a, b = station.axis @ z[j : j + 3]
    if abs(b) < 1e-13:
        raise Cutback("選択した材料点で経路を追跡できません")
    dt = -a / b
    dx = z[:, 0] + z[:, 1] * dt
    if (
        not np.isfinite(dt)
        or not np.isfinite(dx).all()
        or norm(k @ dx + r + rt * dt) > 1e-6 * max(norm(r), norm(rt * dt))
        or abs(station.axis @ dx[j : j + 3]) > 1e-10
    ):
        raise Cutback("変位と時刻を同時に解く線形系の精度不足")
    return dx, dt


def solve(m, station, initial, previous, h):
    """最後の二点による割線予測。Newton 修正の間は選択した変位成分を保つ。"""
    delta = station.distance(previous.x) - station.distance(initial.x)
    if delta <= 0:
        raise ValueError("増分が正でなければなりません")
    alpha = h / delta
    t = previous.t + alpha * (previous.t - initial.t)
    x = previous.x + alpha * (previous.x - initial.x)
    c = m.d.case

    def state(x, t, tangent=False):
        if not c.times[c.preload] < t < c.times[np.argmax(c.angles)]:
            raise Cutback("屈曲区間を外れました")
        y = x.copy()
        m.prescribe(y, t)
        return m.evaluate(y, tangent=tangent)

    if m.max_step(previous.x, state(x, t).x) < 1:
        raise Cutback("変位予測での交差")
    for i in range(33):
        s = state(x, t, True)
        if s.error < 1e-9:
            if (
                abs(station.distance(s.x) - station.distance(previous.x) - h) > 1e-9
                or m.intersects(s.x)
                or m.max_step(previous.x, s.x) < 1
            ):
                raise Cutback("収束後の材料点位置または交差が不正です")
            return Point(t, s.x, i)
        if i == 32:
            raise Cutback("反復上限")
        # 角度と剛体運動の補間、把持荷重の全てを同時に微分する。
        eps = 1e-6
        rt = (state(x, t + eps).residual - state(x, t - eps).residual) / (2 * eps)
        inc, dt = direction(s.tangent, s.residual, rt, station)
        dx = (m.P @ inc).reshape(-1, 3)
        for k in range(16):
            beta = 2.0**-k
            y = x.copy()
            y[m.movable] += beta * dx
            q = t + beta * dt
            try:
                r = state(y, q)
            except (FloatingPointError, Cutback):
                continue
            if r.error < s.error * (1 - 1e-4 * beta) and m.max_step(s.x, r.x) == 1:
                x, t = r.x, q
                break
        else:
            raise Cutback("残差が減少しません")
    raise Cutback("反復上限")


def seed(m, folder, steps, index):
    i = index % len(steps)
    r = steps[i]
    s = audit["frame"](m, folder, r, i)
    audit["check_row"](
        r,
        dict(
            error_N=s.error,
            min_gp_J=s.solid[:, 0].min(),
            elastic_N_mm=s.solid[:, 1].sum(),
            barrier_terms=s.barrier.count,
        ),
    )
    if s.error >= 1e-9 or m.intersects(s.x):
        raise ValueError("始点で交差または不釣合いがあります")
    return Point(float(r["time"]), s.x, int(r["newton"]))


def prepare(parent, folder):
    d, required, times, fields = api["source"](parent)
    src = json.loads((folder / "source.json").read_text())
    if any(src[k] != v for k, v in required.items()) or not src["distance"] or src.get("bone_distance"):
        raise ValueError("骨接触を維持した組織間接触の試行を指定してください")
    with (folder / "steps.csv").open(newline="") as f:
        steps = list(csv.DictReader(f))
    t = np.array([float(r["time"]) for r in steps])
    c = d.case
    if (
        len(t) < 3
        or t[0] != c.times[src["start"]]
        or not (np.diff(t) > 0).all()
        or not c.times[c.preload] < t[-2] < t[-1] < c.times[np.argmax(c.angles)]
    ):
        raise ValueError("屈曲区間の連続する保存点が必要です")
    m = api["Dorsal"](d, distance=src["distance"], stiffness=src["stiffness"], improved=src.get("improved", False))
    if src["ipctk"] != m.barrier.ip.__version__:
        raise ValueError("接触ライブラリが異なります")
    audit["legacy"](m, src, times, fields["displacement", 0])
    d.set_steps(t, np.arange(len(t)))
    return m, steps, times, fields["displacement", 0]


def interpolate(a, b, t):
    if not min(a.t, b.t) <= t <= max(a.t, b.t) or a.t == b.t:
        raise ValueError("時刻を挟む二点が必要です")
    p = (t - a.t) / (b.t - a.t)
    return (1 - p) * a.x + p * b.x


def observe(m, point, station, path, previous, *, verify=False):
    u = point.x.copy()
    angle = m.prescribe(u, point.t)
    if abs(u - point.x).max() > 1e-9:
        raise ValueError("支持端の運動が一致しません")
    s = m.evaluate(point.x, tangent=False)
    if s.error >= 1e-9 or m.intersects(s.x) or previous is not None and m.max_step(previous.x, s.x) < 1:
        raise ValueError("変位指定で再計算した平衡点を確認できません")
    terms, _ = audit["forces"](m, s, angle)
    lower = audit["material"](m, s, {})
    if not lower > 0 or terms["force_residual_N"] > 0.01 * m.load or terms["moment_residual_N_mm"] > 0.04 * m.load:
        raise ValueError("体積または外力の検査を満たしません")
    if not verify:
        np.save(path, s.x, allow_pickle=False)
    return dict(
        file=path.name,
        sha256=worker.digest(path),
        s_mm=station.distance(s.x),
        time=point.t,
        angle_deg=angle,
        newton=point.steps,
        error_N=s.error,
        lower_J=lower,
        elastic_N_mm=s.solid[:, 1].sum(),
        grip_dx_mm=s.x[m.grip[0], 0] - m.X[m.grip[0], 0],
        p1_load_N=s.table["p1_dorsal"][:, 1].sum(),
        p2_load_N=s.table["p2_dorsal"][:, 1].sum(),
        tissue_terms=s.barrier.count,
        **terms,
    )


def equal_angle(m, t, seeds, station, out):
    rows = []
    solutions = []
    for name, y in seeds:
        state, it = m.equilibrium(y, t)
        if any(abs(state.x[m.tissue] - z[m.tissue]).max() < 1e-7 for z in solutions):
            continue
        info = observe(m, Point(t, state.x, it), station, out / f"equal-{len(rows)}.npy", None)
        solutions.append(state.x)
        m.d.set_steps(np.array([t]), np.array([0]))
        positions = {name: state.x[g][None] for name, g in m.grid.items()}
        overlap = surfaces.penetration(m.d, positions)[0]
        gaps = list(audit["gap_rows"](m, state, 0))
        rows.append(
            dict(
                seed=name,
                **info,
                surfaces_ok=overlap["ok"],
                gaps_ok=all(g["state"] == "within" and g["peak_mm"] <= g["limit_mm"] for g in gaps),
                gap_upper_ratio=max(g["upper_mm"] / g["limit_mm"] for g in gaps),
            )
        )
    return rows


def run(a):
    m, steps, ts, u = prepare(a.parent, a.probe)
    c = m.d.case
    older = seed(m, a.probe, steps, -2)
    prev = seed(m, a.probe, steps, -1)
    station = Station.select(m, older.x, prev.x)
    sl = slice(c.preload, np.argmax(c.angles) + 1)
    target = float(np.interp(a.at, c.angles[sl], c.times[sl]))
    if not (0 < a.at < c.angle and m.d.times[0] < target < prev.t and 0.0001 <= a.step <= 0.1 and a.length >= a.step):
        raise ValueError("比較する角度または変位区間が不正です")
    i = np.searchsorted(m.d.times, target)
    seeds = [("prior", interpolate(seed(m, a.probe, steps, i - 1), seed(m, a.probe, steps, i), target))]
    a.out.mkdir(parents=True)
    site = {k: np.argwhere(g == station.node).tolist() for k, g in m.grid.items() if (g == station.node).any()}
    source = dict(
        case=c.key,
        step_mm=a.step,
        length_mm=a.length,
        at_deg=a.at,
        site=site,
        source=worker.digest(a.probe / "source.json"),
        prefix=worker.digest(a.probe / "steps.csv"),
        axis=station.axis.tolist(),
        node=station.node + 1,
        origin=station.origin.tolist(),
    )
    jobs.save(a.out / "source.json", source)
    curve = []
    for p in (older, prev):
        curve.append(observe(m, p, station, a.out / f"step-{len(curve):04d}.npy", None if not curve else older))
    h = a.step
    while station.distance(prev.x) + 1e-9 < a.length:
        segment = min(h, a.length - station.distance(prev.x))
        try:
            new = solve(m, station, older, prev, segment)
        except (Cutback, FloatingPointError) as e:
            print("retry", station.distance(prev.x), segment, str(e), flush=True)
            if h <= a.step / 128:
                raise
            h /= 2
            continue
        if (new.t - target) * (prev.t - target) < 0 or new.t == target:
            seeds.append((f"turn-{len(curve)}", interpolate(prev, new, target)))
        info = observe(m, new, station, a.out / f"step-{len(curve):04d}.npy", prev)
        curve.append(info)
        print(len(curve), info["s_mm"], info["angle_deg"], info["lower_J"], flush=True)
        older, prev = prev, new
        h = min(a.step, 2 * h)
    j = np.searchsorted(ts, target)
    if 0 < j < len(ts):
        value = interpolate(Point(ts[j - 1], m.X + u[j - 1]), Point(ts[j], m.X + u[j]), target)
        seeds.append(("febio", value))
    audit["write"](a.out / "curve.csv", curve)
    rows = equal_angle(m, target, seeds, station, a.out)
    audit["write"](a.out / "equal.csv", rows)
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            complete_cycle=False,
            accepted=False,
            points=len(curve),
            roots=len(rows),
            hashes={k: worker.digest(a.out / k) for k in ("source.json", "curve.csv", "equal.csv")},
        ),
    )
    print(len(curve), len(rows), "diagnostic")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("probe", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--at", required=True, type=float)
    p.add_argument("--step", type=float, default=0.004)
    p.add_argument("--length", type=float, default=0.2)
    run(p.parse_args())


if __name__ == "__main__":
    main()
