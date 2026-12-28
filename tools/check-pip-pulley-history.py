"""A3 の一増分で、格子の変更、前時刻の摩擦の参照位置、慣性の予測位置を入れ替えて解く。"""

from __future__ import annotations

import argparse
import csv
import itertools
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip import volume

pressure = runpy.run_path(str(Path(__file__).with_name("check-pip-pulley-pressure.py")))
summary = pressure["summarize"]
api = pressure["api"]
check = summary["check"]
axes = ("depth", "width", "length")


def changes(a, mapped, grid):
    """両方とも細かい面で測る。前時刻からの二項は適用する二順序の平均。"""
    if np.shape(grid) != (2, 2) or not np.isfinite([a, mapped, *np.ravel(grid)]).all():
        raise ValueError("二つの参照位置を交換した全条件が必要です")
    (p, q), (r, s) = grid
    friction = ((r - p) + (s - q)) / 2
    inertia = ((q - p) + (s - r)) / 2
    out = dict(
        coarse=a,
        fine=s,
        delta=s - a,
        mapped=mapped,
        extension=mapped - a,
        balance=p - mapped,
        history=s - p,
        friction=friction,
        inertia=inertia,
        interaction=s - r - q + p,
        old_old=p,
        old_new=q,
        new_old=r,
        new_new=s,
    )
    check(out["extension"] + out["balance"] + friction + inertia, out["delta"], "一増分の差分")
    return out


def restrict(force, ratio):
    """三線形補間の転置。固定節点での反力は含めない。"""
    out = force
    for axis, n in enumerate(ratio):
        if type(n) is not int or n < 1 or (out.shape[axis] - 1) % n:
            raise ValueError("細分が整数倍ではありません")
        if n == 1:
            continue
        tmp = np.moveaxis(out, axis, 0)
        dst = tmp[::n].copy()
        for j in range(1, n):
            dst[:-1] += (1 - j / n) * tmp[j::n]
            dst[1:] += j / n * tmp[j::n]
        out = np.moveaxis(dst, 0, axis)
    return out


def mismatch(model, extended, state, ratio):
    """同じ位置と速度での細分。残差が新しい自由度だけに現れるか確かめる。"""
    free = model.movable
    fields = dict(
        elastic=state.internal - state.inertia,
        inertia=state.inertia,
        contact=state.contact,
        total=state.internal + state.contact,
    )
    out = {}
    for k, v in fields.items():
        f = v.reshape(model.shape)
        r = restrict(f, ratio)
        out[k + "_N"] = np.linalg.norm(v[free])
        out["restricted_" + k + "_N"] = np.linalg.norm(r[:, 1:-1])
        # 粗い側の任意の仮想変位で仕事を再確認する。両固定端で 0 にする。
        sub = tuple(slice(None, None, n) for n in ratio)
        u = (extended - model.X.reshape(model.shape))[sub].copy()
        u[:, [0, -1]] = 0
        check(np.sum(u * r), np.sum(api["refine"](u, ratio) * f), "補間と力の仕事")
    check(out["total_N"], state.error, "自由節点の残差")
    return out


def before(x, times, steps):
    v = a = np.zeros_like(x[0])
    for j in range(1, max(steps) + 1):
        dt = times[j] - times[j - 1]
        if j in steps:
            yield j, v
        v, a = api["update"](x[j], x[j - 1], v, a, dt)


def measure(patch, state):
    r = api["pressure"](*state.pressure[:, :2].T)
    if r["p95_MPa"] is None:
        raise ValueError("比較した姿勢で接触を失いました")
    r.update(
        elastic_N_mm=state.volume[:, 1].sum(), shear_N=state.pressure[:, 5].sum(), loss_N_mm=state.pressure[:, 6].sum()
    )
    return r


def safety(patch, state, trial, i, surface, seed, velocity):
    # 一増分だけの交換。連続した運動のエネルギー検査とは区別する。
    r, _ = api["summarize"](patch, trial, state, i, surface, seed, velocity, 0)
    scale = trial.deck.case.load
    if (
        state.error >= 1e-9
        or r["min_lower_J"] <= 0
        or r["normal_status"] != "within"
        or max(r["normal_upper_mm"], r["max_solver_gap_mm"]) > 0.0165
        or r["force_residual_N"] > 0.01 * scale
        or r["moment_residual_N_mm"] > 0.04 * scale
        or r["pair_residual_N"] > 1e-9
    ):
        raise ValueError("入れ替えた一増分で力・体積・めり込みの検査が通りません")
    return {
        k: r[k]
        for k in ("normal_upper_mm", "min_lower_J", "force_residual_N", "moment_residual_N_mm", "solver_residual_N")
    }


def peak(t, s):
    if len(t) != len(s):
        raise ValueError("時間履歴が不一致です")
    defined = [
        i
        for i, (u, v) in enumerate(zip(t, s, strict=True))
        if i > 0 and u["prescribed"] == "True" and u["phase"] != "preload" and u["p95_MPa"] and v["p95_MPa"]
    ]
    if not defined:
        raise ValueError("共通の接触がありません")
    return max(defined, key=lambda i: abs(float(t[i]["p95_MPa"]) - float(s[i]["p95_MPa"])))


def examine(source, first, second, info, poses):
    trial, eps, radius, surface = source
    d = trial.deck
    c = d.case
    a, ta, xa, fa = pressure["read"](first, info[first.name])
    b, tb, xb, fb = pressure["read"](second, info[second.name])
    diff = [k for k in summary["SETTING"] if a[k] != b[k]]
    factors = tuple(b[k] for k in axes)
    if (
        len(diff) != 1
        or diff[0] not in axes
        or factors[axes.index(diff[0])] <= a[diff[0]]
        or any(b[k] % a[k] for k in axes)
    ):
        raise ValueError("一方向だけを整数倍にした組が必要です")
    ratio = tuple(b[k] // a[k] for k in axes)
    if not (
        a["parent_xplt"] == b["parent_xplt"] == trial.row["xplt_sha256"]
        and a["parent_input"] == b["parent_input"] == trial.row["input_sha256"]
        and np.array_equal(fa, fb)
    ):
        raise ValueError("深指屈筋腱または親試験が異なります")
    for t in (ta, tb):
        check([float(r["time_s"]) for r in t], d.times, "全時刻")
    high = peak(ta, tb)
    steps = sorted(set(d.base_indices[api["strip"]["locate"](c, poses)])) if poses else [high]
    sheet = d.sheets["a3"]
    m = api["Pulley"](sheet.reference, eps, factors, order=b["order"], radius=radius, mu=c.mu, reg=c.regularization)
    m.coeffs = volume.determinants(m.X[m.cells])[0]

    def lift(x):
        return api["refine"](x, ratio)

    check(lift(xa[0]), xb[0], "入れ子格子の基準形状")
    check(m.X.reshape(m.shape), xb[0], "親の基準形状")
    pairs = zip(before(xa, d.times, steps), before(xb, d.times, steps), strict=True)
    for (i, va), (j, vb) in pairs:
        if i != j or not ta[i]["p95_MPa"] or not tb[i]["p95_MPa"]:
            raise ValueError("同じ接触姿勢を指定してください")
        label = dict(
            first=first.name,
            second=second.name,
            direction=diff[0],
            index=i,
            phase=ta[i]["phase"],
            angle_deg=ta[i]["angle_deg"],
            largest=i == high,
            first_sha256=info[first.name]["a3.npy_sha256"],
            second_sha256=info[second.name]["a3.npy_sha256"],
        )
        dt = d.times[i] - d.times[i - 1]
        extended = lift(xa[i])
        seed = api["refine"](sheet.reference + trial.fields["displacement", 0][i, sheet.nodes - 1], factors)
        check(extended[:, [0, -1]], seed[:, [0, -1]], "支持端")
        prev = [lift(xa[i - 1]), xb[i - 1]]
        vel = [lift(va), vb]
        support = [api["predictor"](u, v, dt) for u, v in zip(prev, vel, strict=True)]
        cells = {}
        residuals = {}
        for f, k in itertools.product((0, 1), repeat=2):
            # prev は摩擦の参照配置のみ、predict は整合質量の慣性項のみで使用。
            m.drive(prev[f], vel[f], fb[i, 0], fb[i - 1, 0], dt)
            m.predict = np.ascontiguousarray(support[k]).reshape(-1, 3)
            if f == k == 0:
                origin = m.evaluate(extended, b["scale"], tangent=False)
                mapped = measure(m, origin)
                residuals.update(mismatch(m, extended, origin, ratio))
                saved = np.load(first / "surface.npy", allow_pickle=False, mmap_mode="r")
                if diff[0] == "depth":
                    check(saved[i, :, :2], origin.pressure[:, :2], "厚さだけを変えた接触積分")
            if f == k == 1:
                state = m.evaluate(xb[i], b["scale"], tangent=False)
                n = 0
            else:
                state, history = m.solve(xb[i].copy(), b["scale"])
                n = len(history)
            metrics = measure(m, state)
            audit = safety(m, state, trial, i, surface, seed, vel[k])
            cells[f, k] = metrics
            residuals.update({f"{key}_{f}{k}": val for key, val in audit.items()})
            residuals[f"iterations_{f}{k}"] = n
            residuals[f"shift_{f}{k}_mm"] = np.linalg.norm(state.x - xb[i].reshape(-1, 3), axis=-1).max()
            if f == k == 1:
                for key in metrics:
                    check(metrics[key], float(tb[i][key]), key)
            del state
        entries = []
        for key in ("p95_MPa", "load_N", "area_mm2", "shear_N", "elastic_N_mm", "loss_N_mm"):
            z = [[cells[f, k][key] for k in (0, 1)] for f in (0, 1)]
            entries.append(label | dict(metric=key) | changes(float(ta[i][key]), mapped[key], z))
        print(first.name, second.name, i, entries[0]["delta"], entries[0]["history"], flush=True)
        yield label | residuals, entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--pair", nargs=2, action="append", required=True, type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--poses", nargs="+", help="省略時は往復で P95 の絶対差が最大の姿勢")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    with (a.data / "pulley-trials.csv").open() as f:
        info = {r["trial"]: r for r in csv.DictReader(f)}
    source = api["reference"](a.parent)
    diagnostics = []
    effects = []
    if len(set(map(tuple, a.pair))) != len(a.pair):
        raise ValueError("試験対が重複しています")
    for left, right in a.pair:
        for row, values in examine(source, left, right, info, a.poses):
            diagnostics.append(row)
            effects.extend(values)
    if not diagnostics:
        raise ValueError("比較対象がありません")
    a.out.mkdir(parents=True, exist_ok=False)
    summary["save"](a.out / "history-checks.csv", diagnostics)
    summary["save"](a.out / "history-effects.csv", effects)


if __name__ == "__main__":
    main()
