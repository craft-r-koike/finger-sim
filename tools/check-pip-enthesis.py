"""全体解から切断面の運動だけを規定して中央索と付着層を再平衡。材料または近位壁の形状を独立に交換できる。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import enthesis, interphase
from fingersim.fem.pip.model import COMPRESSION, DISTORTION, RECESSES, PipCase, make_pip
from fingersim.fem.pip.study import plan

api = runpy.run_path(str(Path(__file__).with_name("check-pip-bond-refinement.py")))
write = runpy.run_path(str(Path(__file__).with_name("check-pip-transfer.py")))["write_table"]


def read(path):
    raw = json.loads((path / "source.json").read_text())
    case = PipCase(**raw["case"])
    hashes = {
        k: worker.digest(path / k)
        for k in ("enthesis.npz", "enthesis.csv", "transfer.csv", "nodes.npz", "materials.csv")
    }
    if (
        case not in (plan("enthesis") | plan("recess") | plan("compression") | plan("distortion")).values()
        or raw["id"] != case.key
        or raw["violations"]
        or hashes != raw["hashes"]
    ):
        raise ValueError("全体解の条件、付着部の検査またはファイルのハッシュが不正です")
    with (path / "enthesis.csv").open() as file:
        data = list(csv.DictReader(file))
    with np.load(path / "nodes.npz", allow_pickle=False) as file:
        idx = file["mandatory"]
        times, angles = file["time"], file["angle"]
        if (
            not np.issubdtype(idx.dtype, np.integer)
            or idx.shape != case.times.shape
            or times.shape != angles.shape
            or times.shape != (len(data),)
            or not (idx[0] == 0 and idx[-1] == len(data) - 1 and np.all(np.diff(idx) > 0))
            or file["xplt_sha256"].item() != raw["xplt_sha256"]
            or not np.array_equal(times[idx], case.times)
            or not np.array_equal(angles[idx], case.angles)
            or not np.all(np.diff(times) > 0)
            or not np.isfinite(angles).all()
        ):
            raise ValueError("付着部の時刻または全体解の出所が不正です")
        fields = {k: file[k][idx] for k in ("tendon_force", "bone_force", "tendon_position", "bone_position")}
        fields["origin"] = file["origin"]
    required = set(idx)
    turn = int(angles.argmax())
    if any(
        int(r["step"]) != j
        or r["id"] != case.key
        or r["xplt_sha256"] != raw["xplt_sha256"]
        or r["mandatory"] != str(j in required)
        or r["phase"] != ("preload" if j < idx[case.preload] else "flexion" if j <= turn else "extension")
        or float(r["angle_deg"]) != angles[j]
        or float(r["time"]) != times[j]
        or r["positive"] != "True"
        or float(r["p1_tail_load_N"])
        or float(r["p2_tail_covered_N"])
        or int(r["trace_order"]) != 8
        or not all(
            0 < float(r[k + "_full_lower_J"]) <= float(r[k + "_full_upper_J"]) for k in ("rim", "central", "support")
        )
        for j, r in enumerate(data)
    ):
        raise ValueError("付着部の全体履歴が一致しません")
    rows = [data[i] for i in idx]
    d = enthesis.Attachment(make_pip(case))
    with np.load(path / "enthesis.npz", allow_pickle=False) as file:
        g, m = file["central_X"], file["support_X"]
        G, M = file["central_x"][idx], file["support_x"][idx]
        fields.update({k: file[k][idx] for k in ("p2_tail_area_mm2", "p2_tail_load_N")})
        if (
            not np.array_equal(g, d.X[d.grid])
            or not np.array_equal(m, d.X[d.mount])
            or not np.array_equal(file["support_E_MPa"], d.modulus * d.factors)
            or not np.array_equal(G[:, 0, :, -9:], M[:, -1])
            or not np.array_equal(M[:, 0], fields["bone_position"])
            or not np.array_equal(M[:, -1], fields["tendon_position"])
        ):
            raise ValueError("共有面・支持点の配置または材料が一致しません")
    grid = np.arange(g.size // 3).reshape(g.shape[:-1])
    mount = grid.size + np.arange(m.size // 3).reshape(m.shape[:-1])
    mount[-1] = grid[0, :, -9:]
    X = np.vstack((g.reshape(-1, 3), m[:-1].reshape(-1, 3)))
    x = np.concatenate((G.reshape(len(idx), -1, 3), M[:, :-1].reshape(len(idx), -1, 3)), axis=1)
    if (
        not all(np.isfinite(a).all() for a in (X, x, *fields.values()))
        or not np.allclose(x[0], X, atol=1e-10, rtol=0)
        or np.linalg.norm(x[:, mount[0]] - X[mount[0]], axis=-1).max() > 1e-6
    ):
        raise ValueError("全体解で支持底面が指定位置と異なります")
    # 追加した時刻では補間経路の弦と円弧が異なる。ここは規定時刻だけ。
    # 中節骨座標系では底面を厳密に固定し、単精度変位に起因する微動を取り除く。
    x[:, mount[0]] = X[mount[0]]
    c = interphase.Bond(case.layers, case.support_layers, case.support_modulus, 96, 4)
    return (case, c, {"parent": raw}, rows, X, x, grid, mount), fields


def reference_errors(model, state, row, record, ref, i):
    """XPLT に独立に照合。接触があるときだけ面圧を比較する。"""
    if not np.array_equal(model.origin, ref["origin"]):
        raise ValueError("比較するモーメントの原点が異なります")
    report = {}
    for label, key, ids, values in (
        ("site", "tendon", model.mount[-1], state.tendon),
        ("bone", "bone", model.bottom, state.internal),
    ):
        local, global_ = values[ids], ref[key + "_force"][i]
        residual = local - global_
        moments = np.cross(state.x[ids] - model.origin, local) - np.cross(
            ref[key + "_position"][i] - model.origin, global_
        )
        report.update(
            {
                f"{label}_node_error_N": np.linalg.norm(residual, axis=-1).max(),
                f"{label}_total_error_N": np.linalg.norm(residual.sum((0, 1))),
                f"{label}_total_error_N_mm": np.linalg.norm(moments.sum((0, 1))),
            }
        )
    for j, k in enumerate(("area_mm2", "load_N")):
        measured = ref["p2_tail_" + k][i].ravel()
        calculated = state.pressure[:, j]
        if not np.isclose(measured.sum(), float(record["p2_tail_" + k]), rtol=1e-10, atol=1e-14):
            raise ValueError("全体の接触量と各面の和が一致しません")
        report["p2_face_error_" + k] = np.abs(measured - calculated).max()
        report["p2_total_error_" + k] = abs(measured.sum() - calculated.sum())
        if k == "area_mm2":
            report["p2_active_changes"] = np.count_nonzero((measured > 0) != (calculated > 0))
    p, q = row["p2_p95_MPa"], record["p2_tail_p95_MPa"]
    report.update(
        p2_contact_change=(p is None) != (q == ""),
        p2_rank_change=None if p is None or not q else row["p2_face"] != int(record["p2_tail_face"]),
        p2_p95_error_MPa=abs(p - float(q)) if p is not None and q else None,
    )
    for key, other in (
        ("rim_min_J", "rim_min_J"),
        ("rim_max_shear_MPa", "rim_max_shear_MPa"),
        ("support_min_J", "support_min_J"),
        ("support_energy_N_mm", "energy_N_mm"),
        ("central_min_lower_J", "central_full_lower_J"),
        ("bond_min_lower_J", "support_full_lower_J"),
        ("trace_rms_MPa", "trace_rms_MPa"),
    ):
        report["ref_error_" + key] = abs(row[key] - float(record[other])) if key in row else None
    return report


def exchange_wall(source, recess):
    """端面運動を保ったまま、参照配置と求解の初期推定だけを移す。

    運動を交換する前後で両端面・骨側・中央索の全節点は不動でなければならない。
    近位の自由壁は内部の変位まで拘束せず、釣り合いから再び求める。
    """
    case, c, meta, rows, X, x, grid, mount = source
    target = replace(case, support_recess=recess)
    if target not in plan("recess").values():
        raise ValueError("壁の交換には形状の試験群に含まれる条件を使ってください")
    if target == case:
        return source
    attachment = enthesis.Attachment(make_pip(target))
    new = X.copy()
    new[mount] = attachment.X[attachment.mount]
    changed = np.flatnonzero(np.any(new != X, axis=1))
    if not (
        np.array_equal(X[grid], new[grid])
        and np.array_equal(X[grid], attachment.X[attachment.grid])
        and np.array_equal(np.sort(mount[1:-1, :, 0].ravel()), changed)
    ):
        raise ValueError("変更は支持底面と腱を除く近位壁に限定してください")
    return case, c, meta, rows, new, x + (new - X), grid, mount


def run(
    path,
    out,
    material=None,
    poses=None,
    *,
    saved=None,
    recess=None,
    compression=None,
    distortion=None,
    continue_cuts=False,
):
    source, fields = read(path)
    case, c, meta, data = source[:4]
    current = (case.support_profile, case.support_grade)
    selected = tuple(material or current)
    exponent = case.support_compression if compression is None else compression
    shape = case.support_distortion if distortion is None else distortion
    if distortion is not None:
        if (
            recess is not None
            or compression is not None
            or selected != current
            or replace(case, support_distortion=shape) not in plan("distortion").values()
            or case not in plan("distortion").values()
        ):
            raise ValueError("等容係数は同じ圧縮則、材料分布と壁形状で比較してください")
    if compression is not None:
        if (
            recess is not None
            or selected != current
            or replace(case, support_compression=exponent) not in plan("compression").values()
        ):
            raise ValueError("圧縮則は登録された同じ材料分布と壁形状で比較してください")
    if (case.support_compression or case.support_distortion) and (recess is not None or selected != current):
        raise ValueError("圧縮則を変えた条件では分布と壁は固定してください")
    if recess is not None:
        if selected != current:
            raise ValueError("壁の形状と材料は別々に交換してください")
        source = exchange_wall(source, recess)
    matched = (
        exponent == case.support_compression
        and shape == case.support_distortion
        and selected == current
        and (recess is None or recess == case.support_recess)
    )
    if selected not in {(p.support_profile, p.support_grade) for p in plan("enthesis").values()}:
        raise ValueError("交換に使う材料が付着部の比較計画にありません")
    if continue_cuts and (recess is None or poses):
        raise ValueError("前の平衡位置からの求解は壁を指定した全往復だけが対象です")
    indices = api["strip"]["locate"](case, poses)
    model = api["Refined"](
        source,
        1,
        1,
        selected[0],
        8,
        p2_order=case.section_order,
        penalty=case.penalty,
        grade=selected[1],
        compression=exponent,
        distortion=shape,
    )
    if not np.array_equal(model.X, source[4]):
        raise ValueError("切り出した参照形状の不一致です")
    previous = None
    rows, positions, forces, history = [], [], [], []
    previous_starts = []
    if saved is not None and saved.shape != (len(indices), *model.X.shape):
        raise ValueError("保存された局所解の節点数が一致しません")
    for k, i in enumerate(indices):
        initial = None
        if continue_cuts:
            initial = (previous if previous is not None else model.X).copy()
            initial[model.cut] = model.interpolate(source[5][i])[model.cut]
            initial[model.bottom] = model.X[model.bottom]
        elif recess is not None and recess != case.support_recess:
            # 異なる参照形状に同じ内部変位を足すと初期推定だけが反転する場合がある。
            # その場合だけ前の平衡位置に今回の切断面を与える。出力と検算にも履歴を残す。
            seed = model.interpolate(source[5][i])
            try:
                model.evaluate(seed, tangent=False)
            except FloatingPointError:
                initial = (previous if previous is not None else model.X).copy()
                initial[model.cut] = seed[model.cut]
                initial[model.bottom] = model.X[model.bottom]
                previous_starts.append(i)
        row, subset, x, reaction = model.step(source, i, saved=None if saved is None else saved[k], initial=initial)
        api["check_geometry"](row, model, x, previous, case, i)
        if not poses:
            previous = x
        row.update(global_step=int(data[i]["step"]), global_id=case.key, material=selected[0], grade=selected[1])
        if matched:
            state = model.evaluate(x, tangent=False)
            row.update(reference_errors(model, state, row, data[i], fields, i))
        rows.append(row)
        positions.append(x)
        forces.append(reaction)
        history.append(subset)
    positions = np.array(positions)
    bad = api["check_history"](rows, model, forces, history, positions, not poses)
    if matched:
        for key, tolerance in (
            ("coincident_motion_mm", 1e-6),
            ("p2_total_error_load_N", 0.001),
            ("site_total_error_N", 0.001),
            ("site_total_error_N_mm", 0.01),
            ("bone_total_error_N", 0.001),
            ("bone_total_error_N_mm", 0.01),
        ):
            if max(r[key] for r in rows) > tolerance:
                bad.append(key)
        for r in rows:
            if r["p2_contact_change"] or r["p2_rank_change"] or r["p2_active_changes"]:
                bad.append("p2_contact")
                break
        common = [r for r in rows if r["p2_p95_error_MPa"] is not None]
        if common and max(r["p2_p95_error_MPa"] for r in common) > 0.001:
            bad.append("p2_p95")
    for row in rows:
        row["violations"] = " ".join(bad)
    report = dict(
        parent=case.key,
        parent_xplt=meta["parent"]["xplt_sha256"],
        parent_sha256=worker.digest(path / "source.json"),
        original=current,
        **({"continue_cuts": True} if continue_cuts else {}),
        **({"previous_starts": previous_starts} if previous_starts else {}),
        selected=selected,
        matched=matched,
        **({"selected_recess": recess} if recess is not None else {}),
        **({"selected_compression": compression} if compression is not None else {}),
        **({"selected_distortion": distortion} if distortion is not None else {}),
        poses=poses,
        indices=indices,
        violations=bad,
    )
    if out is not None:
        out.mkdir(parents=True)
        write(out / "responses.csv", rows)
        np.save(out / "positions.npy", positions, allow_pickle=False)
        report["hashes"] = {k: worker.digest(out / k) for k in ("responses.csv", "positions.npy")}
        jobs.save(out / "source.json", report)
    return report, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path, help="check-pip-transfer.py --enthesis の出力")
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--material", nargs=2, metavar=("PROFILE", "GRADE"))
    mode.add_argument(
        "--compression", type=float, choices=COMPRESSION, help="同じ形状・分布で支持層の体積圧縮の指数を替える"
    )
    mode.add_argument("--distortion", type=float, choices=DISTORTION, help="同じ形状・分布・圧縮則で等容係数を交換する")
    mode.add_argument("--recess", type=float, choices=RECESSES, help="同材料で近位壁の後退比だけを交換する")
    p.add_argument("--continue-cuts", action="store_true", help="全往復で毎回、前の平衡位置を初期推定に使う")
    p.add_argument("--poses", nargs="+")
    a = p.parse_args()
    report, rows = run(
        a.parent,
        a.out,
        a.material,
        a.poses,
        recess=a.recess,
        compression=a.compression,
        distortion=a.distortion,
        continue_cuts=a.continue_cuts,
    )
    print(
        report["parent"],
        report["selected"],
        len(rows),
        max(r["coincident_motion_mm"] for r in rows),
        max(r["p2_load_N"] for r in rows),
    )
    if report["violations"]:
        raise SystemExit(f"付着部の局所照合で棄却 {report['violations']}")


if __name__ == "__main__":
    main()
