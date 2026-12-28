"""背側 6 組織の平衡、支持反力、面内の貫入、材料の仕事、保存間の交差の再検査。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np
from numpy.linalg import norm

from fingersim.fem import jobs, worker
from fingersim.fem.pip import constitutive, mechanics, metrics, normal, surfaces, volume

api = runpy.run_path(str(Path(__file__).with_name("check-pip-dorsal.py")))


def validate_times(c, src, t, complete):
    start, end, sub = src["start"], src["end"], src["substeps"]
    if not 0 <= start < end < len(c.times) or sub not in (1, 2, 4, 8, 16):
        raise ValueError("時刻列の範囲を確認してください")
    expected = np.r_[
        c.times[start],
        np.concatenate([np.linspace(c.times[j], c.times[j + 1], sub + 1)[1:] for j in range(start, end)]),
    ]
    # 未完了時も、最後の採用点までに存在するはずの必須保存点は全て検査する。
    if (
        len(t) < 2
        or not np.isfinite(t).all()
        or not (np.diff(t) > 0).all()
        or t[0] != expected[0]
        or t[-1] > expected[-1]
        or not np.isin(expected[expected <= t[-1]], t).all()
    ):
        raise ValueError("指定保存点または途中の時刻が不正です")
    if complete is None:
        if t[-1] >= expected[-1]:
            raise ValueError("終点まである履歴には完了記録が必要です")
    elif len(t) != complete["steps"] or t[-1] != expected[-1]:
        raise ValueError("指定した計算の終点に達していません")
    return np.searchsorted(t, c.times[start : end + 1][c.times[start : end + 1] <= t[-1]])


def fingerprint(folder):
    return dict(source=worker.digest(folder / "source.json"), history=worker.digest(folder / "steps.csv"))


def read(parent, folder, *, prefix=False):
    if prefix and (folder / "complete.json").exists():
        raise ValueError("終了した試行は完了記録に照合してください")
    complete = None if prefix else json.loads((folder / "complete.json").read_text())
    if complete is not None and any(complete[k] != v for k, v in fingerprint(folder).items()):
        raise ValueError("保存した条件または履歴のハッシュが不一致です")
    src = json.loads((folder / "source.json").read_text())
    d, required, times, f = api["source"](parent)
    if any(src[k] != v for k, v in required.items()):
        raise ValueError("照合用の FEBio 入力と一致しません")
    with (folder / "steps.csv").open(newline="") as inp:
        steps = list(csv.DictReader(inp))
    t = np.array([float(r["time"]) for r in steps])
    indices = validate_times(d.case, src, t, complete)
    if src.get("reflect") and not (src.get("potential") and src.get("bone_distance", 0) > 0):
        raise ValueError("保存性を指定していない接触に負の曲率の補正があります")
    for step in steps:
        if "reflect" in src and "reflected" not in step:
            raise ValueError("補正回数が不明です")
        if not 0 <= int(step.get("reflected", 0)) <= (int(step["newton"]) if src.get("reflect") else 0):
            raise ValueError("降下方向の補正回数が不整合です")
    m = api["Dorsal"](
        d,
        distance=src["distance"],
        stiffness=src["stiffness"],
        bone_distance=src.get("bone_distance", 0.0),
        bone_stiffness=src.get("bone_stiffness", 1.0),
        improved=src.get("improved", False),
    )
    if src["ipctk"] != (m.barrier.ip.__version__ if m.barrier else None):
        raise ValueError("接触ライブラリが異なります")
    legacy(m, src, times, f["displacement", 0])
    d.set_steps(t, indices)
    return m, src, steps, {float(k): x for k, x in zip(times, f["displacement", 0], strict=True)}


def legacy(m, src, times, displacement):
    if src.get("carriage") == "translated":
        return
    if "carriage" in src:
        raise ValueError("把持剛体の記録が不正です")
    # 初期の診断試験に限り、荷重を受けない表示用の剛体三角形が初期値のまま。
    # 計算した組織、骨、把持端のいずれにも補正を加えない。
    i = np.flatnonzero(times == m.d.case.times[src["start"]])
    if len(i) != 1:
        raise ValueError("始点が一致しません")
    m.legacy_aux = (m.X + displacement[i[0]])[m.aux]


def frame(m, folder, step, i):
    path = folder / f"frame-{i:05d}.npy"
    if (
        int(step["index"]) != i
        or not 0 <= int(step["newton"]) <= 32
        or int(step["cutbacks"]) < 0
        or step["sha256"] != worker.digest(path)
    ):
        raise ValueError("保存点の検査情報が一致しません")
    x = np.load(path, allow_pickle=False)
    if x.shape != m.X.shape or not np.isfinite(x).all():
        raise ValueError("座標が不正です")
    if m.legacy_aux is not None:
        if not np.array_equal(x[m.aux], m.legacy_aux):
            raise ValueError("旧記録の把持剛体の座標が一致しません")
        m.sync_carriage(x)
    prescribed = x.copy()
    angle = m.prescribe(prescribed, m.d.times[i])
    if abs(float(step["angle_deg"]) - angle) > 1e-11 or abs(prescribed - x).max() > 1e-9:
        raise ValueError("端面の運動または関節角が一致しません")
    return m.evaluate(x, tangent=False)


def check_row(row, reported):
    for k, v in reported.items():
        if v is None:
            good = row[k] == ""
        else:
            good = bool(np.isfinite(v) and np.isclose(float(row[k]), v, rtol=1e-10, atol=1e-12))
        if not good:
            raise ValueError(f"節点から再現できない観測値です {k}")


def forces(m, s, angle):
    """外力は把持部、支持点、剛体骨の反力を各一度だけ数える。"""
    f = s.stress_force + s.bone_force + s.barrier.force
    groups = {}
    holding = 0.0
    for ids, _, _, fraction, _ in m.d.supports:
        j = ids - 1
        point = s.x[j]
        term = (
            np.cross(point, f[j])[:, 1]
            if fraction == 1
            else np.einsum(
                "ij,ij->i", f[j], mechanics.plate_derivative(point[None], np.array([angle]), m.d.case.plate_travel)[0]
            )
        )
        holding += term.sum()
        name = m.d.anchor_name(ids)
        groups.setdefault(name, []).append(j)
    for name, ids in m.d.bone_ids.items():
        groups[name] = [ids - 1]
        if name == "p2":
            holding += np.cross(s.x[ids - 1], f[ids - 1])[:, 1].sum()
    groups["grip"] = [m.grip]
    indices = {k: np.concatenate(part) for k, part in groups.items()}
    boundary = np.concatenate(list(indices.values()))
    if len(np.unique(boundary)) != len(boundary):
        raise ValueError("境界反力の重複")
    sums = norm(f[boundary].sum(0))
    moment = norm(np.cross(s.x[boundary], f[boundary]).sum(0))
    terms = dict(
        holding_N_mm=holding,
        force_residual_N=sums,
        moment_residual_N_mm=moment,
        grip_residual_N=abs(f[m.grip, 0].sum() + m.load),
        ipc_residual_N=norm(s.barrier.force.sum(0)),
        ipc_moment_N_mm=norm(np.cross(s.x, s.barrier.force).sum(0)),
        bone_residual_N=norm(s.bone_force.sum(0)),
        bone_moment_N_mm=norm(np.cross(s.x, s.bone_force).sum(0)),
    )
    return terms, {k: (s.x[idx], f[idx]) for k, idx in indices.items()}


def increment(previous, current):
    if previous is None:
        return 0.0
    return sum(
        float(0.5 * np.sum((current[k][1] + previous[k][1]) * (current[k][0] - previous[k][0]))) for k in current
    )


def material(m, state, fields):
    """由来する XML の材料と保存した x を用いて各 HEX8 の応力とエネルギーを別途計算する。"""
    u = state.x - m.X
    start = 0
    for j, (name, cells, grad, dv, axis, *_) in enumerate(m.groups, 1):
        law = constitutive.domain_material(m.d, name)[-1]
        stress, energy = constitutive.element_values(grad, dv, u[cells], axis, *law)
        stop = start + len(cells)
        if not np.isfinite(stress).all() or not np.allclose(energy, state.solid[start:stop, 1], atol=1e-11, rtol=1e-9):
            raise ValueError("HEX8 のひずみエネルギーが一致しません")
        fields.setdefault(("stress", j), []).append(stress)
        start = stop
    poly, gp = volume.determinants(state.x[m.cells])
    _, base = volume.determinants(m.X[m.cells])
    if not np.allclose((gp / base).min(1), state.solid[:, 0], rtol=1e-9, atol=1e-10):
        raise ValueError("要素ごとの最小体積比が再現されません")
    return volume.bound(m.base, poly).lower


def gap_rows(m, state, i):
    d = m.d
    for _, name, tissue, section, _, a, _, b, radius, limit in normal.contact_groups(d, None):
        hit = normal.bound_gap(state.x[a], state.x[b], limit, radius)
        peak = state.table[name][section, 2].max() if name in state.table else None
        if peak is not None and peak > hit["upper_mm"] + 1e-8:
            raise ValueError("接触積分点が貫入の上界を超えています")
        yield dict(index=i, angle_deg=d.angles[i], contact=name, tissue=tissue, peak_mm=peak, **hit)


def write(file, rows):
    with file.open("x", newline="") as out:
        w = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def internal_steps(previous, current):
    """全節点上で成分ごとの仕事を集計する。支持反力の仕事との恒等式も確認する。"""

    def pair(f, g):
        return float(np.sum((current.x - previous.x) * (f + g) * 0.5))

    if previous is None:
        return dict(solid_step_N_mm=0.0, bone_step_N_mm=0.0, ipc_step_N_mm=0.0)
    return dict(
        solid_step_N_mm=pair(previous.stress_force, current.stress_force),
        bone_step_N_mm=pair(previous.bone_force, current.bone_force),
        ipc_step_N_mm=pair(previous.barrier.force, current.barrier.force),
    )


def work(series):
    ext = series["support_step_N_mm"]
    series["external_work_N_mm"] = ext.cumsum()
    elastic = series["elastic_energy_N_mm"]
    ipc = series["barrier_N_mm"]
    bone = series["penalty_N_mm"]
    residual = series["external_work_N_mm"] - (elastic - elastic[0])
    series["energy_residual_N_mm"] = residual
    series["with_ipc_residual_N_mm"] = residual - (ipc - ipc[0])
    series["with_penalty_residual_N_mm"] = series["with_ipc_residual_N_mm"] - (bone - bone[0])
    for name, energy in (("solid", elastic), ("ipc", ipc), ("bone", bone)):
        total = series[name + "_step_N_mm"].cumsum()
        series[name + "_work_N_mm"] = total
        series[name + "_defect_N_mm"] = total - (energy - energy[0])
    identity = series["external_work_N_mm"] - sum(series[k + "_work_N_mm"] for k in ("solid", "ipc", "bone"))
    series["work_identity_N_mm"] = identity
    if abs(identity).max() > 1e-7:
        raise ValueError("支持反力の仕事と全節点の内力仕事の総和が一致しません")
    variation = float(abs(ext).sum())
    limit = max(1e-7, 0.02 * variation)
    peak = float(abs(residual).max())
    return dict(
        ok=peak <= limit,
        variation_N_mm=variation,
        limit_N_mm=limit,
        peak_N_mm=peak,
        identity_peak_N_mm=float(abs(identity).max()),
        defects_N_mm={
            k: dict(peak=float(abs(series[k + "_defect_N_mm"]).max()), end=float(series[k + "_defect_N_mm"][-1]))
            for k in ("solid", "ipc", "bone")
        },
        with_ipc_peak_N_mm=float(abs(series["with_ipc_residual_N_mm"]).max()),
        with_penalty_peak_N_mm=float(abs(series["with_penalty_residual_N_mm"]).max()),
    )


def summarize(parent, folder, out, *, prefix=False):
    hashes = fingerprint(folder)
    m, src, steps, reference = read(parent, folder, prefix=prefix)
    d = m.d
    c = d.case
    cycle = not prefix and src["start"] == 0 and src["end"] == len(c.times) - 1
    checks = {}
    if prefix:
        checks["complete"] = dict(ok=False, last_time=float(d.times[-1]), expected=float(c.times[src["end"]]))
    records = []
    gaps = []
    previous = None
    positions = {name: [] for name in d.sheets}
    fields = {}
    endpoints = None
    if src["start"]:
        # 部分履歴でも材料の原長は初期の無荷重形状から求める。
        # この行は変形の基準専用で、出力と角度・仕事の列には含めない。
        for j, (name, grid) in enumerate(m.grid.items(), 1):
            positions[name].append(m.X[grid])
            fields["stress", j] = [np.zeros((len(m.groups[j - 1][1]), 6))]
    for i, step in enumerate(steps):
        s = frame(m, folder, step, i)
        t = d.times[i]
        for name, grid in m.grid.items():
            positions[name].append(s.x[grid])
        verify = dict(
            error_N=s.error,
            barrier_terms=s.barrier.count,
            separation_mm=s.barrier.separation,
            barrier_N_mm=s.barrier.energy,
            barrier_half_l1_N=0.5 * norm(s.barrier.force, axis=1).sum(),
            min_gp_J=s.solid[:, 0].min(),
            elastic_N_mm=s.solid[:, 1].sum(),
            grip_dx_mm=s.x[m.grip[0], 0] - m.X[m.grip[0], 0],
            febio_max_mm=np.max(abs((s.x - m.X - reference[t])[m.tissue])) if t in reference else None,
        )
        more = {}
        for name, table in s.table.items():
            verify[name + "_normal_N"] = table[:, 1].sum()
            verify[name + "_max_gap_mm"] = table[:, 2].max()
            more[name + "_area_mm2"] = table[:, 0].sum()
            more[name + "_p95_MPa"] = metrics.percentile95(table[None, :, 1], table[None, :, 0])[0]
            more[name + "_resultant_N"] = norm(s.bone_force[d.bone_ids[name.split("_")[0]] - 1].sum(0))
        if m.obstacle:
            verify.update(
                bone_terms=s.obstacle.count,
                bone_separation_mm=s.obstacle.separation,
                bone_barrier_N_mm=s.obstacle.energy,
            )
            for key, ids in d.bone_ids.items():
                verify[key + "_resultant_N"] = norm(s.bone_force[ids - 1].sum(0))
        check_row(step, verify)
        force, boundary = forces(m, s, d.angles[i])
        power = increment(endpoints, boundary)
        endpoints = boundary
        clear = 1.0
        if m.barrier:
            if m.intersects(s.x):
                raise ValueError("保存状態に自己交差があります")
            if previous is not None:
                clear = m.max_step(previous.x, s.x)
        steps_work = internal_steps(previous, s)
        previous = s
        lower = material(m, s, fields)
        records.append(
            dict(
                index=i,
                time=t,
                angle_deg=d.angles[i],
                applied_N=d.forces[i],
                support_step_N_mm=power,
                elastic_energy_N_mm=verify["elastic_N_mm"],
                penalty_N_mm=sum(tab[:, 3].sum() for tab in s.table.values()) + s.obstacle.energy,
                ccd_fraction=clear,
                lower_J=lower,
                **verify,
                **more,
                **force,
                **steps_work,
            )
        )
        gaps.extend(gap_rows(m, s, i))
        if not i % 10:
            print(folder.name, i, len(steps), lower, flush=True)
    series = {k: np.asarray([v[k] if v[k] is not None else np.nan for v in records], dtype=float) for k in records[0]}
    for key, target in [
        ("force_residual_N", 0.01 * c.load),
        ("moment_residual_N_mm", 0.01 * c.load * 4),
        ("grip_residual_N", 1e-5),
        ("ipc_residual_N", 1e-8),
        ("ipc_moment_N_mm", 1e-8),
        ("bone_residual_N", 1e-8),
        ("bone_moment_N_mm", 1e-8),
    ]:
        peak = float(series[key].max())
        checks[key] = dict(ok=peak <= target, maximum=peak, limit=target)
    checks["equilibrium"] = dict(ok=bool(series["error_N"].max() < 1e-9), maximum=float(series["error_N"].max()))
    checks["volume"] = dict(ok=bool(series["lower_J"].min() > 0), minimum=float(series["lower_J"].min()))
    checks["ccd"] = dict(
        ok=bool(series["ccd_fraction"].min() == 1), active=m.barrier is not None, intervals=len(steps) - 1
    )
    checks["work"] = work(series)
    positions = {k: np.stack(v) for k, v in positions.items()}
    if src["start"]:
        d.angles = np.r_[0.0, d.angles]
        d.times = np.r_[0.0, d.times]
    tissue = {}
    mechanics.tissue(d, {k: np.stack(v) for k, v in fields.items()}, positions, tissue, checks, {})
    if src["start"]:
        positions = {k: v[1:] for k, v in positions.items()}
        d.angles = d.angles[1:]
        d.times = d.times[1:]
        for key, check in checks.items():
            if key.endswith("_section"):
                check["invalid_steps"] = [j - 1 for j in check["invalid_steps"] if j > 0]
                check["ok"] = not check["invalid_steps"]
        tissue = {k: v[1:] for k, v in tissue.items()}
    series.update(tissue)
    checks["surface_overlap"], series["surface_overlap_mm"], series["surface_overlap_fraction"] = surfaces.penetration(
        d, positions
    )
    checks["between_steps"] = surfaces.swept(d, positions)
    bad = [e for e in gaps if e["state"] != "within" or e["peak_mm"] is not None and e["peak_mm"] > e["limit_mm"]]
    checks["normal_gap"] = dict(
        ok=not bad,
        violations=len(bad),
        tested=len(gaps),
        peak_fraction=float(max(e["upper_mm"] / e["limit_mm"] for e in gaps)),
    )
    if m.obstacle:
        # バリアの節点合力は従来の接触面ごとの面圧を意味しない。
        checks["pressure_observable"] = dict(ok=False, reason="剛体バリアから従来面の面圧分布を直接出力できない")
    violations = [k for k, v in checks.items() if not v["ok"]]
    if any(len(v) != len(steps) or np.isinf(v).any() for v in series.values()):
        raise ValueError("観測量の時刻または値が不正です")
    out.mkdir(parents=True)
    write(out / "normal.csv", gaps)
    write(
        out / "history.csv",
        [{k: v[i] if np.isfinite(v[i]) else None for k, v in series.items()} for i in range(len(steps))],
    )
    report = dict(
        complete_cycle=cycle,
        accepted=cycle and not violations and bool(m.barrier),
        checks=checks,
        violations=violations,
        source=src,
        history=worker.digest(out / "history.csv"),
        normal=worker.digest(out / "normal.csv"),
        frames=len(steps),
        parent=None if prefix else worker.digest(folder / "complete.json"),
        saved=hashes,
        interrupted=prefix,
    )
    if fingerprint(folder) != hashes:
        raise ValueError("検査中に保存履歴が変わりました")
    jobs.save(out / "checks.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prefix", action="store_true", help="途中停止の履歴を棄却のまま検査する")
    a = p.parse_args()
    report = summarize(a.parent, a.run, a.out, prefix=a.prefix)
    print(report["source"]["case"], report["frames"], report["complete_cycle"], report["violations"])
    if report["violations"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
