"""PIP の仕事収支の内訳。全節点での接触仕事を外力仕事に加えず、独立の診断量とする。"""

from __future__ import annotations

import numpy as np

from .mechanics import work_steps


def penalty_bounds(load, area, pressure, gap):
    """無履歴・一定係数の面ごとに、現在面積で積分した 1/2 p g の範囲を求める。

    同一要素内では p=k g なので F²/(2 k A) ≤ ∫p g/2 ≤ F g_max/2。
    k=p_max/g_max は面ごとに異なってよい。非接触の面は 0。
    """
    f, a, p, g = (np.asarray(x, dtype=float) for x in (load, area, pressure, gap))
    if any(x.ndim != 2 or x.shape != f.shape or np.any(x < 0) or not np.isfinite(x).all() for x in (f, a, p, g)):
        raise ValueError("面ごとの荷重、面積、面圧、貫入の不一致")
    active = f > 0
    if np.any(active & ((a * p == 0) | (g == 0))) or np.any(f > a * p * (1 + 2e-6) + 1e-12):
        raise ValueError("面圧の最大値と総荷重が一致しません")
    upper = 0.5 * f * g
    lower = upper * np.divide(f, a * p, out=np.zeros_like(f), where=active)
    return lower.sum(axis=1), upper.sum(axis=1)


def nodal_work(force, displacement):
    """上面・下面を別々に処理する。共有する節点は節点番号ごとに一度だけ数える。"""
    if force.ndim != 3 or force.shape != displacement.shape or force.shape[2] != 3:
        raise ValueError("接触力と変位の配列が一致しません")
    steps = np.zeros(len(force))
    for j in range(0, force.shape[1], 4096):
        subset = np.s_[:, j : j + 4096]
        steps[1:] += work_steps(force[subset].astype(float), displacement[subset].astype(float))
    return np.cumsum(steps)


def components(trial):
    d, f, s = trial.deck, trial.fields, trial.series
    contact = nodal_work(f["fs front contact", 0], f["displacement", 0])
    if not d.case.layers:
        contact += nodal_work(f["fs back contact", 0], f["shell displacement", 0])
    low, high = np.zeros((2, len(contact)))
    for j, _ in enumerate(d.contacts):
        if int(d.contact[j].findtext("laugon")):
            raise ValueError("拡大ラグランジュ接触はペナルティ仕事の範囲推定に非対応です")
        bounds = penalty_bounds(
            *(
                f["fs " + k, 2 * j + 1][:, :, 0]
                for k in ("normal load", "contact area", "peak pressure", "peak overlap")
            )
        )
        low += bounds[0]
        high += bounds[1]

    # R = Wext − ΔU − ΔK − D。C は軟部組織・骨の両側の接触の節点仕事。
    # R = (−C − D) + (Winertia − ΔK) + (Wext + C − ΔU − Winertia)。
    def change(name):
        return s[name] - s[name][0]

    residual = s["energy_residual_N_mm"]
    loss = s["friction_loss_N_mm"]
    inertia = s["inertial_work_defect_N_mm"]
    dynamic = inertia + change("kinetic_N_mm")
    local = -contact - loss
    other = s["external_work_N_mm"] + contact - change("elastic_energy_N_mm") - dynamic
    if not np.allclose(residual, local + inertia + other, rtol=1e-10, atol=1e-11):
        raise ValueError("仕事収支の分解が一致しません")
    measure = trial.checks["work_balance"]
    peak = int(np.argmax(abs(residual)))
    for i in range(len(contact)):
        yield dict(
            step=i,
            mandatory=bool(s["mandatory"][i]),
            phase=("preload", "flexion", "extension")[int(s["phase"][i])],
            angle_deg=d.angles[i],
            at_peak=i == peak,
            external_N_mm=s["external_work_N_mm"][i],
            elastic_change_N_mm=s["elastic_energy_N_mm"][i] - s["elastic_energy_N_mm"][0],
            kinetic_change_N_mm=dynamic[i] - inertia[i],
            loss_N_mm=loss[i],
            residual_N_mm=residual[i],
            contact_work_N_mm=contact[i],
            contact_term_N_mm=local[i],
            inertia_term_N_mm=inertia[i],
            other_term_N_mm=other[i],
            penalty_min_N_mm=low[i],
            penalty_max_N_mm=high[i],
            variation_N_mm=measure["variation_N_mm"],
            limit_N_mm=measure["limit_N_mm"],
            balance_ok=measure["ok"],
        )
