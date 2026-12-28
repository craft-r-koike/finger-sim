"""同じ中央索・支持層の局所立体に片側条件を加え、共有辺近傍の折り重なりを調べる。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
import shutil
from copy import copy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, fold_bounds

here = Path(__file__).parent
verify = runpy.run_path(str(here / "summarize-pip-bond-refinement.py"))
api = verify["api"]
write = verify["write"]
outputs = ("responses.csv", "positions.npy", "multipliers.npy", "contacts.csv", "witnesses.csv")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def inspect(x, model, stage):
    measures = {}
    found = []
    for key, a, b in (("tendon", model.grid, model.mount), ("support", model.mount, model.grid)):
        distance, count, proof = fold.witnesses(x[a], x[b])
        prefix = f"{stage}_{key}_"
        measures.update({prefix + "min_mm": distance, prefix + "inside": count, prefix + "recovered": len(proof)})
        found.extend(dict(stage=stage, source=key, **asdict(w)) for w in proof)
    return measures, found


def check_mutual(row, stage):
    """距離を保存した時点の内外判定を、両方向の標本点の検算と照合。"""
    saved = row["before_mutual_mm" if stage == "before" else "mutual_mm"]
    actual = min(row[f"{stage}_{key}_min_mm"] for key in ("tendon", "support"))
    if not np.isfinite([saved, actual]).all() or not np.isclose(saved, actual, rtol=1e-9, atol=1e-10):
        raise ValueError(f"自由壁の内外判定が元の距離と異なります {stage} {saved} {actual}")


def resolution_check(tool, x):
    """調べた距離は有効な投影に限る。近位壁の全点の下界として扱わない。"""
    valid, h = tool.eligible(x), tool.gaps(x)
    d = {}
    for name, mask in (("bilinear", tool.coords[:, 4] < 0), ("fan", tool.coords[:, 4] >= 0)):
        keep = valid & mask
        d[name + "_candidates"] = int(keep.sum())
        d[name + "_overlap_mm"] = float(max(0, -np.min(h[keep], initial=0)))
        d[name + "_exceeded"] = int(np.sum(keep & (h < -1e-6)))
        if d[name + "_overlap_mm"] > 0:
            point = np.argmin(np.where(keep, h, np.inf))
            t, j, _, s, _ = tool.coords[point]
            d[name + "_depth"] = float(t)
            d[name + "_row"] = float(j + s)
    return d


def measured_state(state, tendon, side):
    """計測にだけ壁の力を足す。求解時の状態は反力を含めず、後から再検算できるようにする。"""
    result = copy(state)
    result.wall = side
    result.internal = state.internal + (tendon + side)
    result.tendon = state.tendon + tendon
    return result


class Contact(api["Refined"]):
    """原点と釣り合い基準は従来の切り出しと共通。接着面と近位壁の力を別に追う。"""

    def measure(self, state, i):
        row, maps = super().measure(state, i)
        # Q は近位壁接触の「内力側」の寄与。骨の反力=接合面の力＋壁側 Q。
        # 共有節点に入る接触抵抗も、対応する物体の内力にのみ配る。
        point = state.x - self.origin
        reaction = state.wall
        for kind, key, values in (("force", "N", reaction), ("moment", "N_mm", np.cross(point, reaction))):
            total = values.sum(0)
            site = np.array([row[f"site_{kind}_{axis}_{key}"] for axis in "xyz"])
            bottom = np.array([row[f"bone_{kind}_{axis}_{key}"] for axis in "xyz"])
            row[f"junction_{kind}_error_{key}"] = np.linalg.norm(site + total - bottom)
            for axis, q in zip("xyz", total, strict=True):
                row[f"wall_{kind}_{axis}_{key}"] = -q
        return row, maps

    def finish(self, source, i, state, hinge, mu, iterations, initial):
        force, complement = fold.errors(state, hinge, mu)
        valid = hinge.eligible(state.x)
        gap = hinge.gaps(state.x)
        loaded = np.flatnonzero(mu > 0)
        if (
            not np.isfinite(mu).all()
            or mu.min() < 0
            or not np.all(valid[loaded])
            or not force < 1e-9
            or np.min(gap[valid], initial=0) < -1e-10
            or not np.max(abs(gap[loaded]), initial=0) < 1e-10
        ):
            raise ValueError("片側条件、自由節点の残差または圧縮力を確認してください")
        tendon, side = hinge.resultants(state.x, mu)
        both = tendon + side
        unbalanced = np.linalg.norm(both.sum(0))
        moment = np.linalg.norm(np.cross(state.x - self.origin, both).sum(0))
        if max(unbalanced, moment) > 1e-10:
            raise ValueError("片側条件の力とモーメントが打ち消し合いません")
        state = measured_state(state, tendon, side)
        seed = self.interpolate(source[5][i])
        row, maps, x, reaction = self.measure_step(source, i, seed, state, iterations, 0.0)
        row.pop("solve_s")
        row.update(
            contact_constraints=len(mu),
            active_constraints=len(loaded),
            max_shift_mm=np.linalg.norm(x - initial, axis=1).max(),
            unilateral_residual=complement,
            wall_force_error_N=unbalanced,
            wall_moment_error_N_mm=moment,
            max_abs_active_gap_mm=np.max(abs(gap[loaded]), initial=0),
            negative_gap_mm=max(0.0, -np.min(gap[valid], initial=0)),
            wall_node_force_N=np.max(np.linalg.norm(side, axis=1)),
            wall_resultant_N=np.linalg.norm(side.sum(0)),
            generalized_work_N_mm=abs(gap @ mu),
        )
        contact = []
        gradient = (
            hinge.selected_gradients(x, loaded) if hasattr(hinge, "selected_gradients") else hinge.gradients(x)[loaded]
        )
        depths = getattr(hinge, "contact_depths", None)
        n = (len(depths) if depths is not None else len(self.mount)) - 1

        def on_wall(s):
            if depths is None:
                return self.blocks[1].depth_position(s)
            return np.interp(s, np.arange(n + 1), depths)

        system = hinge
        for index, global_id in enumerate(loaded):
            hinge, k = system.locate(global_id) if isinstance(system, fold.BothRims) else (system, global_id)
            depth, j, corner, end, *tag = hinge.coords[k]
            u, v = hinge.projection(x, k)
            if tag and tag[0] == -65:
                depth += hinge.lateral.uv[k - hinge.lateral_start, 1]
            elif tag and tag[0] <= -60:
                r, end = hinge.vertices.wall_coordinates(x, k - hinge.vertex_start)
                depth += r
            elif tag and tag[0] <= -50:
                r, end = hinge.ridge_wall.wall_coordinates(x, k - hinge.ridge_start)
                depth += r
            elif tag and tag[0] == -39:
                end = hinge.crossings.uv[k - hinge.width_start, 1]
            elif tag and tag[0] <= -34:
                r, end = hinge.tendon_edges.wall_coordinates(x, k - hinge.tendon_start)
                depth += r
            elif tag and tag[0] == -33:
                end = v
            elif tag and tag[0] == -32:
                end = hinge.across.t[k - hinge.cross_start]
            elif tag and tag[0] <= -12:
                side = hinge.edges.coeff[k - hinge.start, 4:]
                depth += side[1] + side[2]
                end = side[2] + side[3]
            elif tag and tag[0] <= -10:
                end = hinge.edges.uv[k - hinge.start, 1]
            elif tag and tag[0] <= -4:
                depth += hinge.edges.uv[k - hinge.start, 1]
            if isinstance(system, fold.BothRims) and hinge is system.bonded:
                corner = -1 - corner
                j = system.width - 1 - j
                end = 1 - end
                v = 1 - v
                u = 1 - u
            k = global_id
            normal_force = np.linalg.norm(gradient[index, hinge.split :].sum(0)) * mu[k]
            contact.append(
                dict(
                    constraint=int(k),
                    depth_from_tendon=1.0 - on_wall(n - depth),
                    row=j + end,
                    plane=corner,
                    facet=tag[0] if tag else None,
                    u=u,
                    v=v,
                    projection_inside=min(u, v) >= -1e-8 and max(u, v) <= 1 + 1e-8,
                    gap_mm=gap[k],
                    multiplier_N=mu[k],
                    force_N=normal_force,
                )
            )
        row["wall_total_N"] = sum(float(r["force_N"]) for r in contact)
        row["outside_projection"] = sum(not r["projection_inside"] for r in contact)
        return row, maps, reaction, both, contact


def initial_contact(source, phase, steps, specimen, initial, path):
    """粗い格子の座標のみを内挿。圧縮反力と接触点は細分後の形から求め直す。"""
    meta = json.loads((path / "source.json").read_text())
    xyz = path / "positions.npy"
    params = verify["model_options"](meta)
    expected = verify["model_options"](phase)
    depth = params.get("tip", 0)
    if (
        len(steps) != 1
        or phase["full_cycle"]
        or meta["full_cycle"]
        or meta["steps"] != steps
        or meta["violations"]
        or any(meta[k] != phase[k] for k in ("parent", "parent_fields", "parent_xplt", "resolution"))
        or type(depth) is not int
        or not 0 < depth < specimen.tip
        or params != expected | {"tip": depth}
        or meta["hashes"]["positions.npy"] != worker.digest(xyz)
    ):
        raise ValueError("片側条件の初期値には同じ材料・親・姿勢の粗い格子の解が必要です")
    before = np.load(xyz, allow_pickle=False)
    coarse = Contact(source, **params)
    if before.shape != (1, *coarse.X.shape):
        raise ValueError("初期値の格子点数が一致しません")
    guess = specimen.lift_tip(coarse, before[0])
    fixed = np.ones(len(guess), dtype=bool)
    fixed[specimen.movable] = False
    if not np.allclose(guess[fixed], initial[0, fixed], atol=1e-10, rtol=0):
        raise ValueError("片側条件の初期値の骨側または切断端が一致しません")
    guess[fixed] = initial[0, fixed]
    phase.update(
        seed_tip=depth,
        seed_trial_sha256=worker.digest(path / "source.json"),
        seed_positions_sha256=meta["hashes"]["positions.npy"],
    )
    return guess


def model(parent, base, out, *, saved=False, seed_from=None, verbose=False, **choices):
    source = api["read"](parent)
    case, c, meta = source[:3]
    original = json.loads((base / "source.json").read_text())
    keys = {k: worker.digest(base / k) for k in ("positions.npy", "fields.npz", "responses.csv")}
    if (
        keys != original["hashes"]
        or meta["hashes"]["fields.npz"] != original["parent_fields"]
        or original["parent"] != case.key
        or original["parent_xplt"] != meta["parent"]["xplt_sha256"]
        or not original["p2_order"]
        or original["resolution"] != meta.get("support_resolution", 8)
    ):
        raise ValueError("元の立体・接触条件・切断面が一致しません")
    opts = verify["model_options"](original)
    specimen = Contact(source, **opts)
    steps = original["indices"]
    full = original["full_cycle"]
    initial = np.load(base / "positions.npy", mmap_mode="r", allow_pickle=False)
    old = read(base / "responses.csv")
    if (
        not steps
        or len(old) != len(steps)
        or sorted(set(steps)) != steps
        or initial.shape != (len(steps), *specimen.X.shape)
        or any(int(r["step"]) != i for r, i in zip(old, steps, strict=True))
        or (full and steps != list(range(len(case.times))))
        or (not full and steps[0] < case.preload)
    ):
        raise ValueError("元の姿勢または節点配置が不正です")
    mode, layers, columns, density, audit = [choices[k] for k in ("mode", "layers", "columns", "density", "audit")]
    args = (specimen.X, specimen.grid, specimen.mount)
    edge_density = choices.get("edge_density", 0)
    width_density = choices.get("width_density", 0)
    shared_edge = choices.get("shared_edge", False)
    side_edges = choices.get("side_edges", False)
    fan_ridges = choices.get("fan_ridges", False)
    transverse = choices.get("transverse", False)
    free_stations = choices.get("free_stations", False)
    if type(free_stations) is not bool or (free_stations and mode != "edges"):
        raise ValueError("壁辺の接線力を検査する場合は辺の接触が必要です")
    early_edges = choices.get("early_edges", False)
    if type(early_edges) is not bool or (early_edges and mode != "edges"):
        raise ValueError("辺の予備計算の指定が不正です")
    track_active = choices.get("track_active", False)
    if type(track_active) is not bool:
        raise ValueError("活動接触点の継続指定を確認してください")
    predictor = choices.get("predictor", False)
    if type(predictor) is not bool or (predictor and mode not in ("limit", "edges")):
        raise ValueError("付着縁の予測方向の指定が不正です")
    tendon_edges = choices.get("tendon_edges", False)
    closing_only = choices.get("closing_only", False)
    continuous = choices.get("continuous_rim", False)
    if (
        edge_density
        or shared_edge
        or width_density
        or side_edges
        or fan_ridges
        or transverse
        or continuous
        or closing_only
        or tendon_edges
    ) and mode != "edges":
        raise ValueError("幅端の追加標本には辺同士の接触を併用してください")
    if mode in ("ends", "envelope"):
        if density != 1:
            raise ValueError("角部の条件は格子辺の端で評価します")
        hinge = fold.Hinge(*args, layers=layers, mode=mode)
    elif mode == "limit":
        hinge = fold.RimLimit(*args, layers=layers, columns=columns, density=density)
    elif mode == "edges":
        hinge = fold.RimEdges(
            *args,
            layers=layers,
            columns=columns,
            density=density,
            edge_density=edge_density,
            shared_edge=shared_edge,
            side_edges=side_edges,
            fan_ridges=fan_ridges,
            transverse=transverse,
            continuous_rim=continuous,
            closing_only=closing_only,
            tendon_edges=tendon_edges,
            width_density=width_density,
        )
    else:
        hinge = fold.Wall(*args, layers=layers, columns=columns, mode=mode, density=density)
    checker = fold.Wall(*args, layers=len(specimen.mount) - 1, columns=columns, density=audit, mode="both")
    phase = dict(
        source=worker.digest(base / "source.json"),
        parent=case.key,
        parent_fields=original["parent_fields"],
        parent_xplt=original["parent_xplt"],
        layers=c.layers,
        support=c.support,
        resolution=original["resolution"],
        **opts,
        conditions=choices,
        full_cycle=full,
    )
    if specimen.tendon_depth or specimen.wall_depth:
        phase.update(fine_layers=len(specimen.grid) - 1, fine_support=len(specimen.mount) - 1)
    shape = (len(steps), len(hinge.ids))
    if saved:
        report = json.loads((out / "source.json").read_text())
        if report["hashes"] != {k: worker.digest(out / k) for k in outputs}:
            raise ValueError("保存した力、変位または履歴が一致しません")
        pos = np.load(out / "positions.npy", mmap_mode="r", allow_pickle=False)
        multipliers = np.load(out / "multipliers.npy", mmap_mode="r", allow_pickle=False)
        before = read(out / "responses.csv")
        if pos.shape != initial.shape or multipliers.shape != shape or len(before) != len(steps):
            raise ValueError("検査する試験の大きさが不正です")
    else:
        out.mkdir(parents=True)
        pos = np.lib.format.open_memmap(out / "positions.npy", mode="w+", dtype="f8", shape=initial.shape)
        multipliers = np.lib.format.open_memmap(out / "multipliers.npy", mode="w+", dtype="f8", shape=shape)
    guess = None
    # 再検査時に元の一時ディレクトリを参照せず、採用した格子と変位を照合できるようにする。
    prior = out / "seed"
    if seed_from is not None:
        if saved:
            raise ValueError("再検査では保存済みの初期値を使います")
        prior.mkdir()
        for name in ("positions.npy", "source.json"):
            shutil.copyfile(seed_from / name, prior / name)
    if prior.exists():
        if early_edges or not isinstance(hinge, fold.RimEdges):
            raise ValueError("補間した初期値では最初から全ての辺を含めてください")
        guess = initial_contact(source, phase, steps, specimen, initial, prior)
    forces, fields, history = [], [], []
    contacts, proof, moments = [], [], []
    previous = None
    work = 0.0

    for j, i in enumerate(steps):
        free = specimen.evaluate(initial[j], tangent=False)
        if (
            not free.error < 1e-9
            or not np.allclose(
                free.x[specimen.cut], specimen.interpolate(source[5][i])[specimen.cut], atol=1e-10, rtol=0
            )
            or np.max(abs(free.x[specimen.bottom] - specimen.X[specimen.bottom])) > 1e-10
        ):
            raise ValueError("片側条件を加える前の姿勢の釣り合いが不正です")
        if saved:
            state = specimen.evaluate(pos[j], tangent=False)
            mu = multipliers[j]
            its = int(before[j]["iterations"])
            if not 0 <= its <= 32:
                raise ValueError("反復数が不正です")
        else:
            if np.min(hinge.gaps(free.x)[hinge.eligible(free.x)], initial=0) >= -1e-10:
                state, mu, its = free, np.zeros(shape[1]), 0
            else:
                state, mu, log = fold.solve(
                    specimen,
                    hinge,
                    initial[j] if guess is None else guess,
                    predictor=predictor,
                    track_active=track_active,
                    early_edges=early_edges,
                    direct=guess is not None,
                    free_stations=free_stations,
                    verbose=verbose,
                )
                its = len(log)
            pos[j], multipliers[j] = state.x, mu
        if free_stations and hinge.locked(state.x, mu):
            raise ValueError("壁辺の内部の接触点に接線力が残っています")
        r, field, reaction, q, contact = specimen.finish(source, i, state, hinge, mu, its, initial[j])
        api["check_geometry"](r, specimen, pos[j], pos[j - 1] if j and full else None, case, i)
        r.update(resolution_check(checker, pos[j]))
        r["before_mutual_mm"] = float(old[j]["mutual_mm"])
        for key in (
            "rim_max_shear_MPa",
            "bond_min_lower_J",
            "p2_load_N",
            "site_force_x_N",
            "support_energy_N_mm",
            "trace_rms_MPa",
        ):
            r["before_" + key] = float(old[j][key]) if old[j].get(key) else None
        if not full or contact or r["before_mutual_mm"] < -1e-6 or r["mutual_mm"] < -1e-6:
            for desc, frame in (("before", initial[j]), ("after", pos[j])):
                d, inside = inspect(frame, specimen, desc)
                r.update(d)
                check_mutual(r, desc)
                proof.extend(dict(step=i, **w) for w in inside)
        if contact:
            moments.extend(fold.rim_moments(hinge, pos[j], specimen.mount, mu))
        if full:
            if j:
                work -= 0.5 * np.sum((q + previous) * (pos[j] - pos[j - 1]))
            r["wall_work_N_mm"] = work
            previous = q
        contacts.extend(dict(step=i, **w) for w in contact)
        history.append(r)
        forces.append(reaction)
        fields.append({"p2_contact": field["p2_contact"]})
        if not saved:
            print(
                i,
                its,
                len(contact),
                r["before_mutual_mm"],
                r["mutual_mm"],
                r["bilinear_overlap_mm"],
                r["fan_overlap_mm"],
                flush=True,
            )
    bad = api["check_history"](history, specimen, forces, fields, pos, full)
    if full:
        work = np.array([r["wall_work_N_mm"] for r in history])
        residual = np.array([r["net_work_error_N_mm"] for r in history]) + work
        denominator = sum(np.abs(np.diff([r[k] for r in history])).sum() for k in ("cut_work_N_mm", "p2_work_N_mm"))
        ratio = abs(residual).max() / denominator
        if not 0 <= ratio <= 0.02:
            bad.append("wall_work")
        for r, e in zip(history, residual, strict=True):
            r.update(including_wall_work_error_N_mm=e, including_wall_work_fraction=ratio)
    for flag in ("bilinear_exceeded", "fan_exceeded", "after_tendon_inside", "after_support_inside"):
        if any(r.get(flag) for r in history):
            bad.append(flag)
    for r in history:
        r["violations"] = " ".join(bad)
        r["no_contact"] = r["no_contact"] and not r["active_constraints"]
    phase.update(steps=steps, violations=bad, original_violations=original["violations"])
    sequences = {"responses.csv": history, "contacts.csv": contacts, "witnesses.csv": proof}
    if saved:
        phase["hashes"] = report["hashes"]
        if json.loads(json.dumps(phase)) != report:
            raise ValueError("条件、出典または棄却理由が一致しません")
        for k, data in sequences.items():
            for a, b in zip(data, read(out / k), strict=True):
                for key, value in a.items():
                    if key not in b or not verify["check_value"](value, b[key]):
                        raise ValueError(f"保存した状態からの復元に失敗しました {k} {a['step']} {key}")
    else:
        pos.flush()
        multipliers.flush()
        for k, data in sequences.items():
            if data:
                write(out / k, data)
            else:
                (out / k).write_text("step\n")
        phase["hashes"] = {k: worker.digest(out / k) for k in outputs}
        jobs.save(out / "source.json", phase)
    # 生の接触点番号・乗数を照合してから、表示・集計用の辺まわりの量を加える。
    by_step = {r["step"]: r for r in history}
    for r in history:
        r.update(angular_constraints=0, rim_moment_N_mm=0.0, rim_abs_moment_N_mm=0.0)
    for q, moment in zip(contacts, moments, strict=True):
        q["rim_moment_N_mm"] = moment
        q["type"] = "angular" if q["facet"] in (-2, -3, -33) else "plane" if q["facet"] is None else "point"
        if q["facet"] is not None and -32 <= q["facet"] <= -4:
            q["type"] = "edge"
        r = by_step[q["step"]]
        r["angular_constraints"] += int(q["type"] == "angular")
        r["rim_moment_N_mm"] += moment
        r["rim_abs_moment_N_mm"] += abs(moment)
    return review(phase, history, pos, specimen.grid, specimen.mount), history, contacts


def review(phase, history, pos, grid, mount):
    """保存時の離散点の検査に、全区画での検査を追加。旧出力でも必ず位置から調べ直す。"""
    bad = list(phase["violations"])
    cols = phase["conditions"]["columns"]
    for row, x in zip(history, pos, strict=True):
        bounds = fold_bounds.inspect(x, grid, mount, cols)
        other = phase["conditions"].get("bonded_columns", 0)
        if other:
            nodes, reverse = fold.bonded_side(grid, mount, other)
            bounds.update({"bonded_" + k: v for k, v in fold_bounds.inspect(x, nodes, reverse, other).items()})
        for target, bound in bounds.items():
            prefix = target + "_bound_"
            for key, value in asdict(bound).items():
                row[prefix + key] = value
            flag = prefix + bound.status
            if bound.status != "within" and flag not in bad:
                bad.append(flag)
    for row in history:
        row["violations"] = " ".join(bad)
    return dict(phase, violations=bad, sampled_violations=" ".join(phase["violations"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path, help="切断域の親。check-pip-junction.py の出力")
    p.add_argument("base", type=Path, help="同じ格子、材料・荷重での check-pip-bond-refinement.py の出力")
    p.add_argument("out", type=Path)
    p.add_argument("--seed-from", type=Path, help="同一姿勢で片側接触を解いた粗い長手格子の座標から全拘束を解く")
    p.add_argument("--mode", choices=("ends", "envelope", "wall", "fan", "both", "limit", "edges"), default="both")
    p.add_argument("--layers", type=int, default=2, help="近位壁で共有辺側から検査する層数")
    p.add_argument("--columns", type=int, default=2, help="中央索の付着直前の候補列数")
    p.add_argument("--density", type=int, default=1)
    p.add_argument(
        "--shared-edge", action="store_true", help="接合の開始辺と、それに直結しない壁の厚さ辺を接触候補に追加する"
    )
    p.add_argument("--side-edges", action="store_true", help="中央索の長手方向の両側縁と、壁の横辺の共通垂線を加える")
    p.add_argument("--closing-only", action="store_true", help="共有辺が閉じる側だけを角度の片側条件に含める")
    p.add_argument("--continuous-rim", action="store_true", help="共有辺で両面の向きの三重積を幅方向に連続に調べる")
    p.add_argument("--transverse", action="store_true", help="壁の横辺と腱の双一次面の内部極小を直接解く")
    p.add_argument("--fan-ridges", action="store_true", help="三角面の稜に壁の横辺・稜が当たる候補を追加する")
    p.add_argument("--width-density", type=int, default=0, help="幅方向の両端の壁の1区画内で幅方向に標本点を追加")
    p.add_argument("--edge-density", type=int, default=0, help="幅の両端で厚さ方向の標本数だけを増やす")
    p.add_argument("--audit", type=int, default=8, help="全層で近位壁の各面を追加検査する分割数")
    p.add_argument("--verify", action="store_true", help="出力先の節点位置と乗数から復元して照合")
    p.add_argument("--tendon-edges", action="store_true", help="中央索の横辺が壁の面や三角面の稜に当たる候補を調べる")
    p.add_argument(
        "--predictor",
        action="store_true",
        help="接触点の候補が巡回するか切替時に要素が反転する場合に、予測方向を安定化する",
    )
    p.add_argument(
        "--track-active", action="store_true", help="接触面が替わるとき、直前の圧縮点を初期集合として解き直す"
    )
    p.add_argument(
        "--early-edges", action="store_true", help="面だけの予備計算で初期残差の0.1%に達した時点で辺を加える"
    )
    p.add_argument(
        "--free-stations",
        action="store_true",
        help="辺同士の接点に重なる固定標本の接線力を検査し、許容外なら予測をやり直す",
    )
    p.add_argument("--verbose", action="store_true", help="接触の予測、残差、活動点を各反復で出力")
    a = p.parse_args()
    choices = {k: getattr(a, k) for k in ("mode", "layers", "columns", "density", "audit")}
    if a.free_stations:
        choices["free_stations"] = True
    if a.early_edges:
        choices["early_edges"] = True
    if a.track_active:
        choices["track_active"] = True
    if a.predictor:
        choices["predictor"] = True
    if a.tendon_edges:
        choices["tendon_edges"] = True
    if a.closing_only:
        choices["closing_only"] = True
    if a.continuous_rim:
        choices["continuous_rim"] = True
    if a.transverse:
        choices["transverse"] = True
    if a.fan_ridges:
        choices["fan_ridges"] = True
    if a.side_edges:
        choices["side_edges"] = True
    if a.shared_edge:
        choices["shared_edge"] = True
    if a.width_density:
        choices["width_density"] = a.width_density
    if a.edge_density:
        choices["edge_density"] = a.edge_density
    report, history, _ = model(
        a.parent, a.base, a.out, saved=a.verify, seed_from=a.seed_from, verbose=a.verbose, **choices
    )
    print(len(history), sum(r["active_constraints"] > 0 for r in history), " ".join(report["violations"]) or "ok")
    if report["violations"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
