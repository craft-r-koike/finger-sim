"""元の IP-ROM 連続膜の別積分。解いた全状態を保存し、接触・残差を再計算する。"""

import argparse
import csv
from pathlib import Path

import numpy as np
from implicit import System

from fingersim.fem import jobs, worker
from fingersim.fem.pip.drive import measured_angles, measured_dip
from fingersim.fem.pip.sheath import registration
from fingersim.fem.pip.wide import WideCase, WideDeck
from fingersim.fem.pip.wide_study import corner_minimum


def input_at(d, times, delay):
    """元の3 ms刻みの近位荷重に一定荷重区間を挿入する。角度は参照しない。"""
    source = np.where(times <= 0.132, times, np.maximum(0.132, times - delay))
    return np.column_stack([np.interp(source, d.drive.times, v) for v in d.drive.loads.T])


def integrate(system, dt, loads, limit, predictor_after):
    q = system.q0.copy()
    prev = q.copy()
    states = [q]
    for i, force in enumerate(loads[1:], 1):
        predict = i > predictor_after
        cap = limit if predict else 4
        updated, count = system.step(q, prev, dt, force, cap, predict)
        states.append(updated)
        q, prev = updated, q
        print(i, count, flush=True)
    return np.array(states)


def diagnostics(s, qs, dt, force):
    d = s.deck
    times = dt * np.arange(len(qs))
    u = np.array([s.pose(q) - s.x0 for q in qs])
    p2, p3 = (d.bone_ids[key] - 1 for key in ("p2", "p3"))
    a = measured_angles(s.x0[p2], u[:, p2])
    b, _, axis_error = measured_dip(s.x0[p3], u[:, p3], a, axis=d.dip_axis)
    np.testing.assert_allclose(np.rad2deg(qs[:, -3:-1]), np.stack((a, b), 1), atol=1e-8, rtol=0)
    data = dict(
        time_s=times,
        pip_deg=a,
        dip_deg=b,
        fdp_N=force[:, 0],
        fds_total_N=force[:, 1] * 2,
        edc_N=force[:, 2],
        axis_error_mm=axis_error,
    )
    corners = {k: corner_minimum(s.x0[tissue.nodes - 1] + u[:, tissue.nodes - 1]) for k, tissue in d.sheets.items()}
    data["sheath_corner"] = corners["sheath"]
    data["minimum_corner"] = np.minimum.reduce(list(corners.values()))
    data["fdp_excursion_mm"] = -u[:, d.sheets["fdp"].nodes[:, :, 0] - 1, 0].mean((1, 2))
    for key in (
        "sheath_gap_mm",
        "sheath_normal_N",
        "min_gauss_J",
        "deformation_energy_Nmm",
        "max_residual_N",
        "pip_residual_Nmm",
        "dip_residual_Nmm",
        "edc_residual_N",
    ):
        data[key] = np.zeros_like(times)
    for i, q in enumerate(qs):
        x, P = s.pose(q, True)
        old = qs[max(0, i - 1)]
        inertial = (u[i] - 2 * u[max(0, i - 1)] + u[max(0, i - 2)]) * s.mass[:, None] / dt**2
        W, grad = s.material(x, False)
        if not np.isfinite(W):
            raise ValueError("非有限のひずみエネルギー")
        B, gap, w, idx = s.contact(x)
        contact = B.T @ (gap * w)
        r = P.T @ ((grad + inertial + s.loads(force[i])).ravel() + contact)
        r[-3:] += s.drag * (q[-3:] - old[-3:]) / dt
        r[-1] += force[i, 2]
        take = np.array([k.startswith("sheath_") for k in s.contactlist])[idx]
        data["sheath_gap_mm"][i] = np.max(-gap[take], initial=0)
        data["sheath_normal_N"][i] = np.sum(-w[take] * gap[take])
        data["min_gauss_J"][i] = np.min(s.state[:, 1])
        data["deformation_energy_Nmm"][i] = W
        data["max_residual_N"][i] = max(abs(r[:-3]))
        data["pip_residual_Nmm"][i], data["dip_residual_Nmm"][i], data["edc_residual_N"][i] = r[-3:]
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("診断値に非有限値があります")
    return data, u, corners


def record(s, out, qs, dt, force, settings):
    d = s.deck
    data, u, corners = diagnostics(s, qs, dt, force)
    t = data["time_s"]
    filename = out / "states.npz"
    np.savez_compressed(filename, time_s=t, displacement_mm=u, unknowns=qs)
    table = out / "motion.csv"
    with table.open("w", encoding="utf8", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(data)
        writer.writerows(zip(*data.values(), strict=True))
    record = out / "registration.json"
    jobs.save(record, registration(d))
    info = dict(
        method="supplemental backward Euler, finite corrections",
        status="diagnostic",
        states=len(t),
        solver_settings=settings,
        dt_s=dt,
        input_sha256=worker.digest(out / "reference.feb"),
        registration_sha256=worker.digest(record),
        motion_csv_sha256=worker.digest(table),
        states_sha256=worker.digest(filename),
    )
    for name in ("pip", "dip"):
        x = data[name + "_deg"]
        info[name] = dict(peak_deg=float(x.max()), peak_s=float(t[x.argmax()]))
        for threshold in (76, 80):
            hit = np.flatnonzero(x >= threshold)
            info[name][f"first_{threshold}_s"] = float(t[hit[0]]) if len(hit) else None
    for threshold in (76, 80):
        joint = np.flatnonzero((data["pip_deg"] >= threshold) & (data["dip_deg"] >= threshold))
        info[f"both_{threshold}_s"] = t[joint].tolist()
    for key in (
        "max_residual_N",
        "pip_residual_Nmm",
        "dip_residual_Nmm",
        "edc_residual_N",
        "sheath_gap_mm",
        "sheath_normal_N",
        "axis_error_mm",
    ):
        x = abs(data[key])
        info[key] = dict(peak=float(x.max()), peak_s=float(t[x.argmax()]), median=float(np.median(x)))
    info["min_gauss_J"] = float(min(data["min_gauss_J"]))
    info["corner_inversions"] = {
        k: dict(first_s=float(t[np.flatnonzero(v <= 0)[0]]), minimum=float(v.min()))
        for k, v in corners.items()
        if min(v) <= 0
    }
    jobs.save(out / "summary.json", info)
    print(info["pip"], info["dip"], info["sheath_gap_mm"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--penalty", type=float, default=0.22)
    p.add_argument("--hold-ms", type=float, default=12.0)
    p.add_argument("--dt-ms", type=float, default=1.0)
    p.add_argument("--predict-after", type=int, help="補正を増やす比較試験で予測を開始する直前の増分番号")
    p.add_argument("--corrections", type=int, default=10, help="予測を使う増分の補正回数の上限。通常は4回")
    p.add_argument("--volume-contact", action="store_true")
    ns = p.parse_args()
    out = ns.output
    dt = ns.dt_ms * 0.001
    if not 0 < dt <= 0.003 or not 0 <= ns.hold_ms <= 48 or ns.corrections <= 0:
        p.error("時間刻み、荷重保持時間、補正回数を確認してください")
    count = round(0.18 / dt)
    if not np.isclose(count * dt, 0.18):
        p.error("180 msを等分する刻みが必要です")
    if ns.predict_after is None:
        ns.predict_after = count
    if not 0 <= ns.predict_after <= count:
        p.error("予測開始の増分が計算時間の範囲外です")
    out.mkdir(parents=True, exist_ok=False)
    d = WideDeck(WideCase(sheath="full", duration=0.18, steps=60))
    (out / "reference.feb").write_bytes(d.xml())
    force = input_at(d, np.arange(count + 1) * dt, ns.hold_ms * 0.001)
    system = System(d, ns.penalty, not ns.volume_contact)
    qs = integrate(system, dt, force, ns.corrections, ns.predict_after)
    settings = dict(
        hold_ms=ns.hold_ms,
        dt_ms=ns.dt_ms,
        penalty=ns.penalty,
        corrections=ns.corrections if ns.predict_after < count else 4,
        predict_after=ns.predict_after,
        volume_contact=ns.volume_contact,
    )
    record(system, out, qs, dt, force, settings)


if __name__ == "__main__":
    main()
