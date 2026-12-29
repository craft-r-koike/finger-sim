"""全保存増分の体積・連続衝突・荷重・骨運動を一次出力から再検算する。"""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import ipctk as ip
import numpy as np
from barrier import build, corner_det
from volume_check import interval_bound

from fingersim.fem import worker
from fingersim.fem.pip.sheath import FLEXORS
from fingersim.fem.pip.sheath_metrics import material_state


class SheathContact:
    """鞘と4屈筋腱領域の全表面だけで、隙間と作用反作用を再集計する。"""

    def __init__(self, s):
        surf = s.ipc
        v = np.zeros((s.n, 2))
        v[s.deck.sheets["sheath"].nodes - 1, 0] = 1
        for name in FLEXORS:
            v[s.deck.sheets[name].nodes - 1, 1] = 1
        membership = (surf.P @ v) == 1
        sel = np.flatnonzero(membership.any(1))
        self.a = membership[sel, 0]
        self.P = surf.P[sel]
        local = np.full(surf.P.shape[0], -1, int)
        local[sel] = np.arange(len(sel))
        f = local[surf.faces]
        f = f[(f >= 0).all(1)].astype(np.int32)
        if not (self.a[f].all(1) | (~self.a[f]).all(1)).all():
            raise ValueError("別の面が混在しています")
        e = np.stack([f, np.roll(f, -1, axis=1)], axis=2).reshape(-1, 2)
        e = np.unique(np.sort(e, axis=1), axis=0)
        self.mesh = ip.CollisionMesh(self.pos(s.x0), e, f)
        self.mesh.can_collide = ip.make_vertex_patches_filter(self.a.astype(np.int32))
        self.mesh.init_adjacencies()
        self.dist = surf.dist
        self.b = surf.b
        self.ids = np.unique(s.deck.sheets["sheath"].nodes) - 1
        self.prev = None
        self.interval_gap_lower = self.dist
        self.previous_gap = self.dist
        self.surface_count = len(f)

    def pos(self, x):
        return np.asfortranarray(self.P @ x)

    def read(self, x, auxiliary=None):
        v = self.pos(x)
        if ip.has_intersections(self.mesh, v):
            raise ValueError("屈筋腱と鞘が交差しました")
        if self.prev is not None and ip.compute_collision_free_stepsize(self.mesh, self.prev, v) != 1:
            raise ValueError("保存状態間で腱と鞘が交差する可能性があります")
        c = ip.NormalCollisions()
        c.use_area_weighting = True
        c.build(self.mesh, v, self.dist)
        gap = float(np.sqrt(c.compute_minimum_distance(self.mesh, v))) if len(c) else self.dist
        if not 0 < gap <= self.dist:
            raise ValueError("腱と鞘の最小距離が不正です")
        # 交差なしの独立判定を通った区間に、正の隙間の下限も求める。
        # 両端の小さい値の半分から試す。得られる値は最小距離の推定値ではない。
        if self.prev is not None:
            floor = min(gap, self.previous_gap) * 0.5
            while ip.compute_collision_free_stepsize(self.mesh, self.prev, v, min_distance=floor) < 1:
                floor *= 0.5
                if floor < 1e-8:
                    raise ValueError("保存状態間で正の離隔を確認できません")
            self.interval_gap_lower = floor
        self.prev, self.previous_gap = v, gap
        force = self.P.T @ self.b.gradient(c, self.mesh, v).reshape(-1, 3) if len(c) else np.zeros_like(x)
        if auxiliary is not None:
            force += auxiliary
        return (
            gap,
            float(np.linalg.norm(force[self.ids].sum(0))),
            float(np.linalg.norm(force.sum(0))),
            float(np.linalg.norm(force[self.ids], axis=1).sum()),
        )


def stress_force(s, x):
    # 積分点での Cauchy 応力から節点残差を独立に組み立て直す。
    F = np.eye(3) + (x - s.x0)[s.conn].transpose(0, 2, 1)[:, None] @ s.G
    if not np.allclose(s.prop[:, 1], s.prop[:, 0] * 1.5, atol=1.0e-12, rtol=1.0e-10):
        raise ValueError("ポアソン比0.30の材料が必要です")
    axis = np.stack([s.prop[:, 3:6], s.prop[:, 7:10]], axis=1)
    sigma, density, _ = material_state(F, axis, s.prop[:, 0] * 2.6, s.prop[:, [2, 6]])
    P = (sigma @ np.linalg.inv(F).swapaxes(-1, -2)) * np.linalg.det(F)[..., None, None]
    local = np.einsum("epij,epkj,ep->eki", P, s.G, s.vol)
    energy = float(np.sum(density * s.vol))
    # 角の障壁の勾配を辺の外積から独立に計算する。
    X = x[s.conn]
    J = corner_det(X) / s.refdet
    e, a = np.nonzero(J < s.opts.corner)
    if len(e):
        v = J[e, a]
        d = v - s.opts.corner
        k = s.opts.bulk * s.vol[e].sum(1) / 8
        log = np.log(v / s.opts.corner)
        energy -= float(np.sum(k * d**2 * log))
        factor = -k * (2 * d * log + d * d / v) / s.refdet[e, a]
        dx, dy, dz = [X[e, a ^ i] - X[e, a] for i in (1, 3, 4)]
        for i, vec in [(1, np.cross(dy, dz)), (3, np.cross(dz, dx)), (4, np.cross(dx, dy))]:
            f = factor[:, None] * vec
            np.add.at(local, (e, a ^ i), f)
            np.add.at(local, (e, a), -f)
    force = np.zeros_like(x)
    np.add.at(force, s.conn, local)
    return energy, force


def verify(out, dest, limit=None):
    options = SimpleNamespace(**json.loads((out / "settings.json").read_bytes()))
    s = build(options)
    record = json.loads(
        (Path(__file__).resolve().parents[2] / "docs/fem/measurements/ip-glide/standard-summary.json").read_bytes()
    )
    if s.deck.xml() != (out / "model.feb").read_bytes() or worker.digest(out / "model.feb") != record["input_sha256"]:
        raise ValueError("標準形状・付着・材料・荷重が一致しません")
    rows = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()][:limit]
    if not rows:
        raise ValueError("保存状態がありません")
    if not (out / "00001.npy").is_file():
        raise ValueError(
            "保存済み全履歴が必要です。thin1・bulk5 は別ディレクトリに --history を指定して復元してください。"
        )
    resumes = []
    if (out / "resume.jsonl").is_file():
        for line in (out / "resume.jsonl").read_text().splitlines():
            entry = json.loads(line)
            step = entry["after_step"]
            if step >= len(rows):
                continue
            if step < 1 or rows[step - 1]["time_s"] != entry["after_s"]:
                raise ValueError("再開の時刻が不一致です")
            for key in ("corner", "bulk", "distance", "stiffness", "hold_ms", "tol", "dt_ms"):
                if entry["settings"][key] != vars(options)[key]:
                    raise ValueError(f"再開時に設定が変わっています {key}")
            if s.envelope and any(entry["settings"][k] != vars(options)[k] for k in ("envelope", "envelope_k")):
                raise ValueError("再開時の補助接触が不一致です")
            resumes.append(entry)
    dest.mkdir(parents=True, exist_ok=True)
    contact = SheathContact(s)
    prev = old = s.q0
    last = s.x0
    prev_t = 0.0
    h0 = rows[0]["dt_s"]
    ip_prev = s.ipc.points(last)
    aux_prev = s.envelope.points(last) if s.envelope else None
    q_list = []
    lines = []
    worst = None
    for i, r in enumerate([None, *rows]):
        q = s.q0 if i == 0 else np.load(out / f"{i:05d}.npy")
        t = 0.0 if not i else r["time_s"]
        h = h0 if not i else r["dt_s"]
        if (
            not np.isfinite(q).all()
            or not 0 < h <= options.dt_ms * 0.001 + 1.0e-12
            or (i and abs(t - prev_t - h) > 1.0e-12)
        ):
            raise ValueError("時刻または変位が不正です")
        s.step_data(prev, old, h, h0, t)
        x, proj = s.pose(q, True)
        pip, dip = s.measured(x)
        if max(abs(np.rad2deg(q[-3:-1]) - [pip, dip])) > 1e-8:
            raise ValueError("骨からの角度検算が不一致です")
        if i and max(abs(pip - r["pip_deg"]), abs(dip - r["dip_deg"])) > 1e-8:
            raise ValueError("時系列と骨の不一致")
        v = s.ipc.points(x)
        if ip.has_intersections(s.ipc.mesh, v) or (i and s.ipc.step(ip_prev, v) != 1):
            raise ValueError(f"保存状態 {i} に至る区間で表面交差の疑い")
        ip_prev = v
        guard_energy = 0.0
        guard_force = guard_gap = None
        if s.envelope:
            aux = s.envelope.points(x)
            if ip.has_intersections(s.envelope.mesh, aux) or (i and s.envelope.step(aux_prev, aux) != 1):
                raise ValueError(f"補助面の交差 {i}")
            guard_energy, guard_force, _, _, guard_gap = s.envelope.eval(aux, "force")
            aux_prev = aux
        gap, force, err, sum_load = contact.read(x, guard_force)
        lower = interval_bound(last[s.conn], x[s.conn])
        if not np.isfinite(lower).all() or lower.min() <= 0:
            raise ValueError(f"増分 {i} で正体積を証明できません {lower.min()}")
        W, elastic = stress_force(s, x)
        e, grad = s.elastic(x, "force")
        diff = np.max(np.abs(grad - elastic))
        if diff > 1.0e-7 or abs(e - W) > 1.0e-7:
            raise ValueError(f"材料積分の検算が不一致 {i} {diff}, {e - W}")
        cell = int(s.corner[:, 0].argmin())
        if worst is None or s.corner[cell, 0] < worst["ratio"]:
            region = next(key for key, span in s.ranges.items() if span.start <= cell < span.stop)
            worst = dict(
                ratio=s.corner[cell, 0],
                tissue=region,
                local_index=cell - s.ranges[region].start,
                initial_center_mm=s.x0[s.conn[cell]].mean(0).tolist(),
                time_s=t,
            )
        energy, fc, _, count, minimum = s.ipc.eval(v, "force")
        if fc is None:
            fc = np.zeros_like(x)
        if guard_force is not None:
            fc += guard_force
            energy += guard_energy
            if np.linalg.norm(guard_force.sum(0)) > 1.0e-6:
                raise ValueError("補助面の作用反作用が不一致です")
        if i and abs(energy - r["contact_Nmm"]) > 1.0e-7:
            raise ValueError("接触ポテンシャルの再計算が不一致です")
        g = elastic + s.inertia * (x - s.target) + fc + s.ext
        R = proj.T @ g.ravel()
        R[-3:] += s.c * (q[-3:] - prev[-3:])
        R[-1] += s.tendons[2]
        balances = {}
        for name in ("edc", "fds", "fdp"):
            ids = np.unique(s.deck.sheets[name].nodes) - 1
            if name == "fdp":
                ids = np.unique(s.deck.sheets["fdp"].nodes[:, :, :-1]) - 1
            balances[name + "_axial_error_N"] = abs(float(g[ids, 0].sum()) + (s.tendons[2] if name == "edc" else 0))
        max_pair = max(err, float(np.linalg.norm(fc.sum(0))))
        if (
            not np.isfinite(R).all()
            or max_pair > 1e-6
            or max(abs(R)) > min(options.tol, 1.0e-5)
            or max(balances.values()) >= 1.0e-4
        ):
            raise ValueError(f"力の収支不一致 {i} {max_pair} {max(abs(R))} {balances}")
        f = s.tendons
        if i and not np.allclose([r["fdp_N"], r["fds_N"], r["edc_N"]], [f[0], 2 * f[1], f[2]], atol=1.0e-12, rtol=0):
            raise ValueError("入力履歴が不一致")
        lines.append(
            dict(
                time_s=t,
                dt_s=h if i else 0,
                pip_deg=pip,
                dip_deg=dip,
                fdp_input_N=f[0],
                fds_total_input_N=2 * f[1],
                edc_input_N=f[2],
                sheath_gap_lower_mm=gap,
                interval_gap_lower_mm=contact.interval_gap_lower,
                sheath_resultant_N=force,
                sheath_nodal_norm_sum_N=sum_load,
                all_gap_lower_mm=s.ipc.dist if minimum is None else minimum,
                contact_balance_error_N=max_pair,
                max_node_error_N=max(abs(R[:-3])),
                pip_error_Nmm=R[-3],
                dip_error_Nmm=R[-2],
                edc_error_N=R[-1],
                **balances,
                elastic_Nmm=W,
                barrier_Nmm=energy,
                **(
                    dict(
                        envelope_Nmm=guard_energy,
                        envelope_gap_lower_mm=s.envelope.dist if guard_gap is None else guard_gap,
                        envelope_force_N=0.0
                        if guard_force is None
                        else np.linalg.norm(guard_force[contact.ids].sum(0)),
                    )
                    if s.envelope
                    else {}
                ),
                corner_Nmm=s.corner[:, 1].sum(),
                stress_force_error_N=diff,
                energy_error_Nmm=abs(e - W),
                min_corner_J=s.corner[:, 0].min(),
                min_gauss_J=s.state[:, 1].min(),
                min_interval_bound_mm3=lower.min(),
                iterations=0 if i == 0 else r["iterations"],
                fdp_excursion_mm=-float((x - s.x0)[s.deck.sheets["fdp"].nodes[:, :, 0] - 1, 0].mean()),
            )
        )
        q_list.append(q)
        old, prev, h0, prev_t, last = prev, q, h, t, x
        if i % 10 == 0 or i == len(rows):
            print(i, t, pip, dip, gap, lower.min(), max(abs(R)), max(balances.values()), flush=True)
    with (dest / "series.csv").open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=lines[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)
    data = {k: np.array([line[k] for line in lines]) for k in lines[0]}
    times = data["time_s"]
    np.savez_compressed(dest / "states.npz", time_s=times, unknowns=np.stack(q_list))

    def hit(mask):
        return float(times[np.flatnonzero(mask)[0]]) if mask.any() else None

    summary = dict(
        states=len(lines),
        last_s=times[-1],
        resumed=resumes,
        min_dt_ms=float(data["dt_s"][1:].min() * 1000),
        max_dt_ms=float(data["dt_s"][1:].max() * 1000),
        worst_corner=worst,
        states_sha256=worker.digest(dest / "states.npz"),
        input_sha256=record["input_sha256"],
        series_sha256=worker.digest(dest / "series.csv"),
        settings={k: v for k, v in vars(options).items() if k not in ("output", "verbose", "resume")},
        area_weighting=True,
        all_collision_faces=int(len(s.ipc.faces)),
        envelope_faces=len(s.envelope.faces) if s.envelope else 0,
        sheath_and_flexor_faces=int(contact.surface_count),
        intersection_free_intervals=len(rows),
        volume_interval_cells=int(len(s.conn) * len(rows)),
        ndof=int(s.nq),
        first_both_80_s=hit((data["pip_deg"] >= 80) & (data["dip_deg"] >= 80)),
    )
    for joint in ("pip", "dip"):
        val = data[joint + "_deg"]
        summary[joint] = dict(peak_deg=val.max(), peak_s=times[val.argmax()], first_80_s=hit(val >= 80))
    joint = (data["pip_deg"] >= 80) & (data["dip_deg"] >= 80)
    ranges = np.diff(np.r_[0, joint.astype(int), 0])
    summary["both_80_windows_s"] = [
        [times[i], times[j - 1]] for i, j in zip(np.flatnonzero(ranges == 1), np.flatnonzero(ranges == -1), strict=True)
    ]
    summary["minima"] = {k: float(data[k].min()) for k in data if k.startswith("min_") or "gap_lower" in k}
    summary["maxima"] = {k: float(abs(data[k]).max()) for k in data if k not in summary["minima"] and "_deg" not in k}
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(summary["pip"], summary["dip"], summary["minima"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--limit", type=int)
    verify(**vars(parser.parse_args()))
