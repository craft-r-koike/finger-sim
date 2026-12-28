"""付着縁の線形補間中に重なった増分。境界だけを内挿し、自由節点を再平衡させる。"""

from __future__ import annotations

import argparse
import json
import runpy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, fold_sweep
from fingersim.fem.pip.mechanics import work_steps

here = Path(__file__).parent
motion = runpy.run_path(str(here / "check-pip-fold-motion.py"))
api = runpy.run_path(str(here / "check-pip-fold.py"))
read, save = motion["read"], motion["save"]
WORK = ("cut_work_N_mm", "p2_work_N_mm", "wall_work_N_mm")


def portion(x, j, t):
    return np.stack([x[j - 1] if u == 0 else x[j] if u == 1 else (1 - u) * x[j - 1] + u * x[j] for u in t])


def submodel(source, j, t):
    c, b, meta, data, X, x, g, m = source
    case = SimpleNamespace(times=portion(c.times, j, t), angles=portion(c.angles, j, t))
    return case, b, meta, [data[j - 1]] + [data[j]] * (len(t) - 1), X, portion(x, j, t), g, m


def balance(old, changed):
    """通過済みの元の増分はそのまま。置き換える増分の両端で仕事も復元できることを要求。"""
    work = np.array([[float(r[k]) for k in WORK] for r in old])
    steps = np.diff(work, axis=0)
    energy = np.array([float(r["energy_N_mm"]) for r in old])
    new = [(0, 0.0, np.zeros(3), energy[0])]
    for j, w in enumerate(steps, 1):
        if j not in changed:
            new.append((j, 1.0, w, energy[j]))
            continue
        times, values, path = changed[j]
        if not np.allclose(values[:: len(values) - 1], energy[j - 1 : j + 1], rtol=0, atol=1e-10):
            raise ValueError("元の両端のひずみエネルギーが一致しません")
        increments = []
        for q, (a, b) in enumerate(path):
            x, f = [y.reshape(len(times), -1, 3) for y in (a, b)]
            if abs(work_steps(f[[0, -1]], x[[0, -1]])[0] - w[q]) > 1e-10:
                raise ValueError("元の増分の仕事が一致しません")
            increments.append(work_steps(f, x))
        for i, step in enumerate(np.array(increments).T, 1):
            new.append((j, times[i], step, values[i]))
    dw = np.array([r[2] for r in new])
    W = dw.cumsum(0)
    error = W.cumsum(1) - np.array([r[3] for r in new])[:, None] + energy[0]
    total = abs(dw).sum(0)
    # 追加した片側条件の仕事を分母に入れない。
    frac = abs(error).max(0) / np.array([total[0], total[:2].sum(), total[:2].sum()])
    history = [
        dict(
            interval=j,
            fraction=t,
            energy_N_mm=e,
            **dict(zip(WORK, W[i], strict=True)),
            cut_error_N_mm=error[i, 0],
            p2_error_N_mm=error[i, 1],
            including_wall_error_N_mm=error[i, 2],
        )
        for i, (j, t, _, e) in enumerate(new)
    ]
    return history, frac


def solve(source, params, cond, positions, loads, j, t, stored):
    exact = submodel(source, j, t)
    model = api["Contact"](exact, **params)
    hinge = fold.RimEdges(
        model.X,
        model.grid,
        model.mount,
        edge_density=cond.get("edge_density", 0),
        width_density=cond.get("width_density", 0),
        shared_edge=cond.get("shared_edge", False),
        side_edges=cond.get("side_edges", False),
        fan_ridges=cond.get("fan_ridges", False),
        transverse=cond.get("transverse", False),
        tendon_edges=cond.get("tendon_edges", False),
        closing_only=cond.get("closing_only", False),
        continuous_rim=cond.get("continuous_rim", False),
        **{k: cond[k] for k in ("layers", "columns", "density")},
    )
    candidates = portion(positions, j, t)
    history, force, wall, p2, mu = [], [], [], [], []
    raw = []
    for i, u in enumerate(t):
        last = i in (0, len(t) - 1)
        guess = candidates[i]
        if stored is not None:
            x, pressure = stored["x"][i], stored["mu"][i]
            if last and (not np.array_equal(x, guess) or not np.array_equal(pressure, loads[j - 1 + int(u)])):
                raise ValueError("保存された両端の位置と乗数が変化しました")
            state = model.evaluate(x, tangent=False)
        elif last:
            state = model.evaluate(guess, tangent=False)
            pressure = loads[j - 1 + int(u)]
        else:
            state, pressure, _ = fold.solve(
                model,
                hinge,
                guess,
                predictor=cond.get("predictor", False),
                track_active=cond.get("track_active", False),
                early_edges=cond.get("early_edges", False),
                free_stations=cond.get("free_stations", False),
            )
        free_error = fold.errors(state, hinge, pressure)[0]
        r, f, react, q, active = model.finish(exact, i, state, hinge, pressure, 0, guess)
        api["api"]["check_geometry"](r, model, state.x, raw[-1] if i else None, exact[0], i)
        r.pop("iterations")
        r.update(
            interval=j,
            fraction=u,
            boundary_step=i,
            step=j,
            free_residual_N=free_error,
            active_constraints=len(active),
            shift_from_chord_mm=float(np.max(np.linalg.norm(state.x - guess, axis=1))),
        )
        history.append(r)
        wall.append(-q)
        force.append(react)
        mu.append(pressure)
        p2.append(f["p2_contact"])
        raw.append(state.x)
        print(j, u, r["angle_deg"], r["shift_from_chord_mm"], free_error, flush=True)
    x = np.array(raw)
    fields = [{"p2_contact": p} for p in p2]
    bad = api["api"]["check_history"](history, model, force, fields, x, False)
    path = [(x[:, model.cut], np.array(force)), (x[:, model.grid[0]], -np.array(p2)), (x, np.array(wall))]
    for i, r in enumerate(history[1:], 1):
        first, second = x[i - 1 : i + 1]
        for name, mat, det in zip(("tendon", "support"), model.blocks, model.det, strict=True):
            low = fold_sweep.jacobian_lower(det, first[mat.cells], second[mat.cells])
            r[name + "_swept_lower_J"] = low
            if not low > 0:
                bad.append("nonpositive_swept_J")
        for key, b in fold_sweep.inspect(first, second, model.grid, model.mount, cond["columns"]).items():
            r.update({key + "_" + k: v for k, v in asdict(b).items()})
            if b.status != "within":
                bad.append(key + "_" + b.status)
    report = api["review"]({"violations": bad, "conditions": cond}, history, x, model.grid, model.mount)
    return (
        history,
        (t, np.array([r["energy_N_mm"] for r in history]), path),
        dict(x=x, mu=np.array(mu)),
        report["violations"],
    )


def intervals(records, trial, n):
    rows = [r for r in records if r["trial"] == trial["trial"]]
    if (
        trial["accepted"] != "True"
        or trial["contact_mode"] != "edges"
        or [int(r["step"]) for r in rows] != list(range(1, n))
        or any(r["source"] != trial["source"] or r["positions_sha256"] != trial["positions_sha256"] for r in rows)
    ):
        raise ValueError("面と辺を合わせた全増分の検査と、保存姿勢での単独検査の通過が必要です")
    failed = []
    for row in rows:
        status = [row[name + "_status"] for name in ("hex", "mixed", "display")]
        valid = all(s == "within" for s in status) and all(
            float(row[name + "_lower_J"]) > 0 for name in ("tendon", "support")
        )
        if any(s not in ("within", "exceeded", "unresolved") for s in status) or row["within"] != str(valid):
            raise ValueError("元の増分の通過記録が不正です")
        if not valid:
            failed.append(int(row["step"]))
    if not failed:
        raise ValueError("細分が必要な増分がありません")
    return failed


def run(a):
    (trial,) = [r for r in read(a.verified / "fold-trials.csv") if r["trial"] == a.folder.name]
    path = a.motion / "motion-intervals.csv"
    c, X, x, grid, mount = motion["geometry"](a.base, a.folder, trial)
    steps = intervals(read(path), trial, len(x))
    report = json.loads((a.folder / "source.json").read_text())
    cond = report["conditions"]
    params = api["verify"]["model_options"](report)
    source = api["api"]["read"](a.parent)
    if source[2]["hashes"]["fields.npz"] != report["parent_fields"] or source[0] != c:
        raise ValueError("親の切断域が一致しません")
    ref = api["Contact"](source, **params)
    if not all(np.array_equal(p, q) for p, q in ((X, ref.X), (grid, ref.grid), (mount, ref.mount))):
        raise ValueError("切り出した立体が一致しません")
    del ref
    mu = np.load(a.folder / "multipliers.npy", mmap_mode="r", allow_pickle=False)
    saved = a.out / "source.json"
    info = dict(
        trial=a.folder.name,
        parts=a.parts,
        steps=steps,
        positions_sha256=trial["positions_sha256"],
        motion_sha256=worker.digest(path),
        coarse_report=worker.digest(a.folder / "source.json"),
    )
    if a.verify:
        old = json.loads(saved.read_text())
        if any(old[k] != v for k, v in info.items()) or any(
            worker.digest(a.out / k) != v for k, v in old["hashes"].items()
        ):
            raise ValueError("細分後の保存状態または出典の不一致です")
    else:
        a.out.mkdir(parents=True)
    history, changed, bad = [], {}, []
    files = ["responses.csv", "balance.csv"]
    for j in steps:
        key = f"interval-{j}.npz"
        files.append(key)
        data = None
        if a.verify:
            with np.load(a.out / key, allow_pickle=False) as f:
                data = {k: f[k] for k in ("x", "mu")}
        rows, changed[j], detail, errors = solve(source, params, cond, x, mu, j, np.arange(a.parts + 1) / a.parts, data)
        if not a.verify:
            np.savez_compressed(a.out / key, **detail)
        history.extend(rows)
        bad.extend(errors)
    work, fractions = balance(read(a.folder / "responses.csv"), changed)
    if not ((fractions >= 0) & (fractions <= 0.02)).all():
        bad.append("work")
    info.update(
        cut_work_fraction=fractions[0],
        net_work_fraction=fractions[1],
        including_wall_work_fraction=fractions[2],
        violations=sorted(set(bad)),
        accepted=not bad,
    )
    for k, values in (("responses.csv", history), ("balance.csv", work)):
        if a.verify:
            for r, q in zip(values, read(a.out / k), strict=True):
                if any(not api["verify"]["check_value"](v, q.get(n)) for n, v in r.items()):
                    raise ValueError("再構成した姿勢、仕事または力の不一致です")
        else:
            api["write"](a.out / k, values)
    info.update(hashes={k: worker.digest(a.out / k) for k in files})
    if a.verify:
        if old != info:
            raise ValueError("合否判定または再計算後の記録が一致しません")
    else:
        jobs.save(saved, info)
    print(steps, a.parts, fractions, info["violations"] or "ok")
    if bad:
        raise SystemExit("細分経路の検査を通過しませんでした")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "base", "folder", "verified", "motion", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--parts", choices=(2, 4, 8, 16), default=2, type=int)
    p.add_argument("--verify", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
