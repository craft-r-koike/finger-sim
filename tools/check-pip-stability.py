"""局所シェルの平衡点を再構成し、拘束を除いた Hessian と微小摂動で安定性を調べる。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigsh, spsolve

from fingersim.fem.pip.insertion import shell_energy
from fingersim.fem.pip.projection import Strip


def stationary(body, point, ends, *, tol=1.0e-10):
    """保存時の丸めを補正する局所 Newton 法。非正定値も許し、エネルギー最小化とは区別。"""
    initial = point.copy()
    initial[:, :, [0, -1]] = ends
    s = body.evaluate(initial)
    before = s.residual
    for _ in range(10):
        if s.residual <= tol:
            return s, before
        x = s.xyz.copy()
        x[body.free] -= spsolve(s.tangent, s.forces[body.free])
        s = body.evaluate(x)
    raise ValueError("保存状態の近くで平衡を再現できません")


def min_eigenpair(body, state):
    """K − λI の正定値性で最小固有値を囲み、下側から shift-invert で固有方向を得る。"""

    def positive(lam):
        try:
            body.factor(state, shift=-lam)
        except np.linalg.LinAlgError:
            return False
        return True

    a, b = -0.1, 0.1
    while not positive(a):
        a *= 2
    while positive(b):
        b *= 2
    while b - a > 1.0e-9:
        mid = (a + b) / 2
        if positive(mid):
            a = mid
        else:
            b = mid
    K = state.tangent
    v0 = np.random.default_rng(0).normal(size=K.shape[0])
    (lam,), col = eigsh(K, k=1, sigma=a - 1.0e-6, which="LM", v0=v0, tol=1.0e-11)
    v = col[:, 0]
    res = np.linalg.norm(K @ v - lam * v)
    if lam < a - 1.0e-10 or lam > b + 1.0e-10 or res > 1.0e-8:
        raise ValueError("最小固有値の検算に失敗しました")
    delta = np.zeros(state.xyz.shape)
    delta[body.free] = v * np.sign(v[abs(v).argmax()])
    return lam, delta, res


def perturb(body, state, constants, ans):
    """別実装で両側差分を取り、最小固有値と比較する。各モードの全節点二乗和を 1 に揃える。"""
    lam, delta, res = min_eigenpair(body, state)
    norm = np.linalg.norm(delta, axis=-1)
    offset = np.unravel_index(norm.argmax(), norm.shape)
    stats = dict(
        lambda_N_per_mm=lam,
        eigen_residual_N_per_mm=res,
        surface=int(offset[0]),
        row=int(offset[1]),
        column=int(offset[2]),
        distal_half_fraction=float((norm[:, :, norm.shape[2] // 2 :] ** 2).sum()),
    )
    eps = np.array([0.0, -1.0e-3, 1.0e-3, -5.0e-4, 5.0e-4, -2.5e-4, 2.5e-4])
    x = state.xyz + eps[:, None, None, None, None] * delta
    U = shell_energy(np.concatenate([body.reference[None], x]), constants, ans=ans)[1:]
    if abs(U[0] - state.energy) > 1e-11:
        raise ValueError("エネルギーの再計算が一致しません")
    for j in (1, 3, 5):
        step = eps[j + 1]
        curvature = (U[j + 1] + U[j] - 2 * U[0]) / step**2
        yield (
            dict(
                **stats,
                delta_mm=step,
                minus_change_N_mm=U[j] - U[0],
                plus_change_N_mm=U[j + 1] - U[0],
                curvature_N_per_mm=curvature,
                curvature_error_N_per_mm=curvature - lam,
            ),
            delta,
        )


def distance(x, y):
    return np.linalg.norm(x - y, axis=-1).max()


def summary(state, base):
    return dict(
        free_residual_N=state.residual,
        J_raw=state.geometric_j,
        J_used=state.effective_j,
        energy_N_mm=state.energy,
        max_delta_mm=distance(state.xyz, base.xyz),
        max_force_delta_N=distance(state.forces, base.forces),
    )


def experiment(ref, X, constants, ends, checks, source):
    states, profiles, approach = [], [], []
    modes = {}
    for parts, (x, forces, digest) in checks.items():
        solver = Strip(X, constants, parts)
        ref_states = []
        name = "ans" if parts else "standard"
        base = dict(name=name, source=source, parent_xplt_sha256=ref[-1]["xplt_sha256"], xplt_sha256=digest)
        for k, target in enumerate(ends):
            state, before = stationary(solver, x[k], target)
            ref_states.append(state)
            verified = distance(state.xyz, x[k]) <= 1e-6 and distance(state.forces, forces[k]) <= 1e-6
            try:
                solver.factor(state)
                stable = True
            except np.linalg.LinAlgError:
                stable = False
            row = dict(
                **base,
                step=k,
                angle_deg=ref[1][k],
                positive_definite=stable,
                raw_residual_N=before,
                verified=verified,
                **summary(state, state),
            )
            row.update(max_delta_mm=distance(state.xyz, x[k]), max_force_delta_N=distance(state.forces, forces[k]))
            states.append(row)
            if not verified:
                raise ValueError(f"{name} 保存点 {k} で節点・反力の再現誤差が大きすぎます")
        for k, state in enumerate(ref_states):
            head = dict(**base, step=k, angle_deg=ref[1][k])

            def spectrum(s, label, head=head, original=state, solver=solver, ans=bool(parts)):
                for info, _v in perturb(solver, s, constants, ans):
                    profiles.append(dict(**head, kind=label, **summary(s, original), **info))
                return _v

            if states[k - len(ref_states)]["positive_definite"]:
                if k == len(ref_states) - 1:
                    spectrum(state, "febio")
                continue
            vector = spectrum(state, "febio")
            resolved = []
            modes[f"{name}-{k}-delta"] = vector
            modes[f"{name}-{k}-x"] = state.xyz
            for label in ("negative", "positive", "forward", "backward"):
                for count in (1, 2, 4, 8, 16) if label in ("forward", "backward") else (1,):
                    if label in ("negative", "positive"):
                        sign = -1 if label == "negative" else 1
                        trial = solver.solve(state.xyz + sign * 1.0e-3 * vector)
                        extra = 0
                    else:
                        start = k + (-1 if label == "forward" else 1)
                        if not 0 <= start < len(ref_states):
                            continue
                        trial = ref_states[start]
                        extra = 0
                        for f in np.linspace(0, 1, count + 1)[1:]:
                            trial, cuts = solver.advance(trial.xyz, (1 - f) * ends[start] + f * ends[k])
                            extra += cuts
                    if not np.array_equal(trial.xyz[:, :, [0, -1]], ends[k]):
                        raise ValueError("比較する解の境界変位が異なります")
                    solver.factor(trial)
                    matches = [j for j, s in enumerate(resolved) if distance(s.xyz, trial.xyz) < 1.0e-6]
                    if matches:
                        index = matches[0]
                    else:
                        index = len(resolved)
                        resolved.append(trial)
                        modes[f"{name}-{k}-solution{index + 1}"] = trial.xyz
                        spectrum(trial, f"solution{index + 1}")
                    approach.append(
                        dict(
                            **head,
                            approach=label,
                            divisions=count,
                            extra_substeps=extra,
                            solution=index + 1,
                            delta_energy_N_mm=trial.energy - state.energy,
                            **summary(trial, state),
                        )
                    )
    return states, profiles, approach, modes


def write(path, rows):
    if not rows:
        return
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--source", choices=("observed", "rigid", "global", "short"), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("新規の出力先を指定してください")
    aux = runpy.run_path(str(Path(__file__).with_name("check-pip-projection.py")))
    inputs = aux["reference_cases"](args.parent, args.folder, args.source)
    states, profiles, paths, modes = experiment(*inputs, args.source)
    args.out.mkdir()
    write(args.out / "states.csv", states)
    write(args.out / "modes.csv", profiles)
    write(args.out / "approach.csv", paths)
    if modes:
        np.savez_compressed(args.out / "points.npz", reference=inputs[1], **modes)
    failures = sum(not r["positive_definite"] for r in states)
    print(json.dumps(dict(states=len(states), nonpositive=failures, approaches=len(paths))))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
