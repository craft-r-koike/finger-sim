"""基節骨との接触域を残したまま中央索を切り出し、両端の運動と立体の分割を独立に変える。

親では区間 4 点で全体を解き直す。局所の両端には親の 0→90→0° の全指定時刻の変位を与える。
同じ分割の親・局所を最初に照合し、異なる分割の結果を全体の P02 に代入しない。
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, xplt
from fingersim.fem.pip import constitutive, normal
from fingersim.fem.pip.bone_control import control
from fingersim.fem.pip.geometry import bones
from fingersim.fem.pip.mechanics import history, work_steps
from fingersim.fem.pip.model import PipCase, PipDeck, baselines
from fingersim.fem.pip.pressure import pressure_interval, verify_rules
from fingersim.fem.pip.submodel import cut_motion, verify_output, write_input
from fingersim.fem.pip.surfaces import penetration, swept

# 全幅を含める。端点は親の L0 の列番号（0 始まり）。骨接触の位置は求解後にも検査する。
SPANS = {"short": (24, 60), "middle": (20, 64), "long": (16, 68)}


@dataclass
class Reference:
    case: PipCase
    grid: np.ndarray
    displacement: np.ndarray
    area: np.ndarray
    load: np.ndarray
    source: dict


def read_reference(path, *, penalties=False):
    meta = json.loads((path / "case.json").read_text())
    c = PipCase(**meta["case"])
    expected = replace(
        baselines()[0],
        level=c.level,
        solid_layers=c.layers,
        central_mount=c.central_mount,
        support_layers=c.support_layers,
        support_modulus=c.support_modulus,
        support_resolution=c.support_resolution,
        section_order=4,
        layer_spacing=c.layer_spacing,
        tensor_penalty=True,
        penalty=c.penalty if penalties else 1.0,
    )
    if c != expected or not c.layers or c.central_mount not in ("clamp", "footprint"):
        raise ValueError("基準荷重を与えた区間 4 点・全付着の背側立体が必要です")
    jobs.verify_registration(path, meta)
    trial = jobs.read_trial(path, c, meta)
    if trial.fields and "normal_gap" not in trial.checks:
        normal.inspect_trial(trial)
    if trial.row["status"] != "completed":
        raise ValueError("親の全体モデルが単独検査を通過していません")
    d, f = trial.deck, trial.fields
    s = d.sheets["central"]
    rows, cols = np.subtract(s.nodes.shape[1:], 1)
    size = rows * cols
    if np.any(f["fs normal load", 1][:, size:]) or np.any(f["fs normal load", 3][:, :size]):
        raise ValueError("P1 に中央索以外が接触したか、中央索が P2 に接触しています")
    load = f["fs normal load", 1][:, :size, 0].astype(float).reshape(-1, rows, cols)
    area = f["fs contact area", 1][:, :size, 0].astype(float).reshape(-1, rows, cols)
    t, _, j = np.nonzero(load)
    if not len(t):
        raise ValueError("基節骨と中央索の接触がありません")
    ix = d.base_indices
    source = dict(
        parent=c.key,
        input_sha256=meta["input_sha256"],
        xplt_sha256=trial.row["xplt_sha256"],
        parent_status=trial.row["status"],
        states=len(d.times),
        mandatory=len(ix),
        first_column=int(j.min()),
        last_column=int(j.max()),
    )
    return Reference(
        c,
        s.reference,
        f["displacement", 0][ix][:, s.nodes - 1].astype(float),
        area[ix],
        load[ix],
        source,
    )


def interpolate(u, origin, target):
    """両端の材料座標に沿って節点変位を移す。共通節点を保持する。"""
    if (
        any(values[0] != 0 or values[-1] != 1 or not np.all(np.diff(values) > 0) for values in (origin, target))
        or len(origin) != u.shape[1]
    ):
        raise ValueError("厚み方向の材料座標が不正です")
    i = np.maximum(np.searchsorted(origin, target) - 1, 0)
    w = ((target - origin[i]) / (origin[i + 1] - origin[i]))[(...,) + (None,) * (u.ndim - 2)]
    return u[:, i] * (1 - w) + u[:, i + 1] * w


def span_indices(ref, span):
    left, right = (k * 2**ref.case.level for k in SPANS[span])
    if ref.source["first_column"] <= left or ref.source["last_column"] >= right - 1:
        raise ValueError("切断する端の要素または範囲外に骨接触があります")
    return left, right


def build(ref, span, layers, spacing, *, penalty=None, bone_meshes=None):
    a, b = span_indices(ref, span)
    c = replace(
        ref.case,
        solid_layers=layers,
        layer_spacing=spacing,
        central_mount="clamp",
        support_layers=0,
        support_modulus=0,
        support_resolution=8,
        penalty=ref.case.penalty if penalty is None else penalty,
    )
    d = PipDeck(c)
    g = ref.grid[:, :, a : b + 1]
    sheet = d.sheet("central", g[-1], 0.62, back=g[0])
    if c.layers == ref.case.layers and c.layer_spacing == ref.case.layer_spacing:
        if not np.allclose(sheet.reference, g, atol=2e-11, rtol=0):
            raise ValueError("切り出した領域の初期座標不一致")
    edges = ref.displacement[:, :, :, [a, b]]
    motion = interpolate(edges, ref.case.thickness_coordinates, c.thickness_coordinates)
    cut_motion(d, sheet.nodes[:, :, [0, -1]], motion)
    # P2 は接触が生じないことの検査も兼ねて残す。移動は全体の指定角と同じ。
    for bone in bones() if bone_meshes is None else bone_meshes:
        tri = d.bone(bone) if bone_meshes is None else d.bone_mesh(bone)
        d.pair(bone.name + "_dorsal", (sheet.surface(True).reshape(-1, 4), False), (tri, False))
    return d, motion


def cases(ref, spans, layers, spacing, *, penalties=()):
    output = {}
    if penalties and layers:
        raise ValueError("層数とペナルティ倍率を同時に変えないでください")
    for span in spans:
        if penalties:
            for multiplier in (ref.case.penalty, *penalties):
                key = f"{span}-penalty-{multiplier:g}".replace(".", "p")
                output[key] = dict(
                    test="window",
                    parent=ref.source["xplt_sha256"],
                    span=span,
                    layers=ref.case.layers,
                    spacing=ref.case.layer_spacing,
                    penalty=float(multiplier),
                )
            continue
        for n, placement in [(ref.case.layers, ref.case.layer_spacing), *((k, spacing) for k in layers)]:
            key = f"{span}-{placement}-{n}"
            output[key] = dict(test="window", parent=ref.source["xplt_sha256"], span=span, layers=n, spacing=placement)
    return output


def bone_pair(case):
    if "bone_parts" in case:
        return control(case["bone_parts"], case["pn"]).bone, bones()[1]
    return None


def deck(ref, case):
    return build(
        ref, case["span"], case["layers"], case["spacing"], penalty=case.get("penalty"), bone_meshes=bone_pair(case)
    )


def prepare(ref, directory, specs):
    directory.mkdir(parents=True, exist_ok=False)
    for key, case in specs.items():
        d, _ = deck(ref, case)
        write_input(directory / key, d, case)
    jobs.save(directory / "source.json", ref.source)
    jobs.save(directory / "batch.json", dict(format=1, jobs=list(specs)))


def internal(d, f):
    """体積積分点、線維方向と材料から独立に検算する。注目域は同じ材料列に保つ。"""
    block = d.mesh.find("Elements[@name='central']")
    nodes = np.array([e.text.split(",") for e in block], dtype=int) - 1
    X = d.pieces["central"][0][nodes]
    grad, dv = constitutive.gradients(X)
    i, j, params = constitutive.material(d.mat.find("material[@name='central']"))
    tangent = X[:, j] - X[:, i]
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    for step, u in enumerate(f["displacement", 0]):
        F = np.eye(3) + u[nodes].astype(float).transpose(0, 2, 1)[:, None] @ grad
        ss, W = constitutive.response(F, tangent, *params)
        J = np.linalg.det(F)
        mean = ss.mean(1)[:, [0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]]
        w = f["element strain energy", 1][step, :, 0].astype(float)
        col_count = d.sheets["central"].nodes.shape[2] - 1
        col = np.arange(len(nodes)) % col_count
        # 各区間は同じ列 42 を中心に取る。親の 27～55 列に対応する。
        k = 2**d.case.level
        region = (col >= col_count // 2 - 15 * k) & (col < col_count // 2 + 14 * k)
        point = next(constitutive.regional_fields(F, tangent, ss, W, dv, {"contact": region}))
        row = dict(
            minimum_J=J.min(),
            max_stress_error_MPa=abs(mean - f["stress", 1][step]).max(),
            max_energy_error_N_mm=abs(w - (W * dv).sum(1)).max(),
            elastic_N_mm=w.sum(),
            mean_axial_MPa=point["mean_axial_MPa"],
        )
        if not np.isfinite(list(row.values())).all():
            raise ValueError("応力の再計算が非有限値です")
        yield row


def cut_resultants(d, f, x):
    """切断両端の反力、PIP 軸原点まわりのモーメントと各端の仕事。"""
    n = len(d.times)
    total, moment = np.zeros((2, n, 3))
    work = np.zeros(n)
    variation = 0
    recorded = {}
    for name, index in [("left", 0), ("right", -1)]:
        ids = d.sheets["central"].nodes[:, :, index].ravel() - 1
        current = x[:, :, :, index].reshape(n, -1, 3)
        reaction = -f["reaction forces", 0][:, ids].astype(float)
        r, m = reaction.sum(1), np.cross(current, reaction).sum(1)
        total += r
        moment += m
        increments = work_steps(reaction, current)
        variation += abs(increments).sum()
        recorded[name + "_work_N_mm"] = np.r_[0.0, np.cumsum(increments)]
        work += recorded[name + "_work_N_mm"]
        for j, axis in enumerate("xyz"):
            recorded[f"{name}_force_{axis}_N"] = r[:, j]
            recorded[f"{name}_moment_{axis}_N_mm"] = m[:, j]
    p1 = d.bone_ids["p1"] - 1
    force = f["fs front contact", 0][:, p1].astype(float)
    for j, axis in enumerate("xyz"):
        recorded[f"p1_force_{axis}_N"] = force[:, :, j].sum(1)
    total -= force.sum(1)
    moment -= np.cross(d.pieces["p1"][0], force).sum(1)
    recorded.update(
        force_residual_N=np.linalg.norm(total, axis=1),
        moment_residual_N_mm=np.linalg.norm(moment, axis=1),
        work_N_mm=work,
        work_variation_N_mm=np.full(n, variation),
    )
    if np.max(recorded["force_residual_N"]) > 0.01 or np.max(recorded["moment_residual_N_mm"]) > 0.04:
        raise ValueError("局所立体の力またはモーメントの残差が基準を超えました")
    return recorded


def face_metrics(area, load, first, columns):
    """圧力順位は元の面ごとの集計で求め、面番号を親の列番号で記録する。"""
    if area.shape != load.shape or area.ndim != 2:
        raise ValueError("主面の荷重・面積が不正です")
    data = pressure_interval(area.ravel(), load.ravel())
    if data is None:
        return dict(area_mm2=0.0, load_N=0.0, p95_MPa=None, face_id=None, face_area_mm2=None, face_load_N=None)
    row, col = np.unravel_index(data["face_id"] - 1, area.shape)
    return dict(
        area_mm2=area.sum(),
        load_N=data["normal_N"],
        p95_MPa=data["p95_MPa"],
        face_id=row * columns + first + col + 1,
        face_area_mm2=data["face_area_mm2"],
        face_load_N=data["face_load_N"],
    )


def face_map(x, area, load, first, columns):
    """接触した面の全体面積も現在配置で記録。格子の塗りつぶし面積と実際の接触面積を区別する。"""
    i, j = np.nonzero(area > 0)
    p, q, r, s = x[i, j], x[i, j + 1], x[i + 1, j + 1], x[i + 1, j]
    full = np.zeros(len(i))
    # 双一次面の面積を接触する範囲にかかわらず積分する。表示上の面積比専用。
    z, w = np.polynomial.legendre.leggauss(4)
    for u, wu in zip((z + 1) / 2, w / 2, strict=True):
        for v, wv in zip((z + 1) / 2, w / 2, strict=True):
            ru = (1 - v) * (q - p) + v * (r - s)
            rv = (1 - u) * (s - p) + u * (r - q)
            full += wu * wv * np.linalg.norm(np.cross(ru, rv), axis=1)
    if np.any(full <= 0) or not np.isfinite(full).all():
        raise ValueError("接触主面の面積が正ではありません")
    return [
        [int(a * columns + first + b + 1), float(area[a, b]), float(load[a, b]), float(v)]
        for a, b, v in zip(i, j, full, strict=True)
    ]


def local_checks(gap, surface, crossings, work_ratio):
    """診断値は残す。貫入、増分間、仕事は全保存時刻で一つでも外れれば棄却する。"""
    if not gap or not np.isfinite(work_ratio):
        raise ValueError("接触または仕事の記録が不足しています")
    failures = []
    for key, check in (
        ("normal_gap", all(r["state"] == "within" and r["upper_mm"] <= r["limit_mm"] for r in gap)),
        ("overlap", all(r["solver_peak_mm"] <= r["limit_mm"] for r in gap)),
        ("surface", surface["ok"]),
        ("swept", crossings["ok"]),
        ("work", work_ratio <= 0.02),
    ):
        if not check:
            failures.append(key)
    worst = max(gap, key=lambda r: r["upper_mm"] / r["limit_mm"])
    return dict(
        accepted=not failures,
        violations=" ".join(failures),
        normal_exceeded=sum(r["state"] == "exceeded" for r in gap),
        normal_unresolved=sum(r["state"] == "unresolved" for r in gap),
        normal_limit_mm=worst["limit_mm"],
        normal_lower_mm=worst["lower_mm"],
        normal_upper_mm=worst["upper_mm"],
        normal_step=worst["step"],
        normal_angle_deg=worst["angle_deg"],
        normal_pair=worst["group"],
        solver_peak_mm=max(r["solver_peak_mm"] for r in gap),
    )


def measure(ref, folder, case, maps=None):
    d, motion = deck(ref, case)
    meta, info, raw = verify_output(folder, d, case)
    if info["returncode"]:
        raise ValueError(f"{folder.name} の計算が未完了です")
    times, ix = xplt.state_times(raw / "solve.xplt", d.times)
    d.set_steps(times, ix)
    log = (raw / "solve.log").read_text(errors="replace")
    verify_rules(d, log)
    if not jobs.equilibrium_residual(log, times)["ok"]:
        raise ValueError("平衡時刻または収束条件の不一致")
    f = xplt.read(raw / "solve.xplt", times, deck=d)
    positions = history(d, f)
    x = positions["central"]
    grid = d.sheets["central"].nodes - 1
    actual = f["displacement", 0][ix][:, grid].astype(float)
    if np.max(abs(motion - actual[:, :, :, [0, -1]])) > 6e-6:
        raise ValueError("切断面の指定変位との不一致")
    a, b = span_indices(ref, case["span"])
    same = (
        d.case.layers == ref.case.layers
        and d.case.layer_spacing == ref.case.layer_spacing
        and d.case.penalty == ref.case.penalty
    )
    diff = None
    if same:
        diff = np.linalg.norm(actual - ref.displacement[:, :, :, a : b + 1], axis=-1).max()
    if np.any(f["fs normal load", 3]) or np.any(f["fs front contact", 0][:, d.bone_ids["p2"] - 1]):
        raise ValueError("中央索が P2 に接触しました")
    load, area = [
        f["fs " + name, 1][:, :, 0].reshape(len(x), x.shape[2] - 1, x.shape[3] - 1).astype(float)
        for name in ("normal load", "contact area")
    ]
    if np.any(load[:, :, [0, -1]]):
        raise ValueError("骨接触域が切断面まで達しました")
    gap = list(normal.envelope(d, f, info["files"]["solve.xplt"]))
    surface, depth, _ = penetration(d, positions, bone_meshes=bone_pair(case))
    crossings = swept(d, positions, bone_meshes=bone_pair(case))
    series = cut_resultants(d, f, x)
    stress = list(internal(d, f))
    min_J = min(r["minimum_J"] for r in stress)
    max_gap = max(r["upper_mm"] for r in gap)
    W = np.array([r["elastic_N_mm"] for r in stress])
    residual = series["work_N_mm"] - W + W[0]
    series["work_residual_N_mm"] = residual
    work_ratio = np.max(abs(residual)) / series["work_variation_N_mm"][0]
    checks = local_checks(gap, surface, crossings, work_ratio)
    for step, i in enumerate(ix):
        parent = face_metrics(ref.area[step], ref.load[step], 0, ref.load.shape[2])
        pressure = face_metrics(area[i], load[i], a, ref.load.shape[2])
        if maps is not None:
            maps.append(face_map(x[i, 0], area[i], load[i], a, ref.load.shape[2]))
        yield dict(
            parent=ref.case.key,
            parent_xplt_sha256=ref.source["xplt_sha256"],
            parent_layers=ref.case.layers,
            parent_spacing=ref.case.layer_spacing,
            **(dict(parent_penalty=ref.case.penalty, penalty=d.case.penalty) if "penalty" in case else {}),
            **(
                dict(bone_parts=case["bone_parts"], pn=case["pn"], min_bone_gap_mm=surface["min_bone_gap_mm"])
                if "bone_parts" in case
                else {}
            ),
            input_sha256=meta["input_sha256"],
            xplt_sha256=info["files"]["solve.xplt"],
            span=case["span"],
            first_column=a,
            last_column=b - 1,
            layers=d.case.layers,
            spacing=d.case.layer_spacing,
            step=step,
            phase="preload"
            if step < ref.case.preload
            else "flexion"
            if step <= d.case.angles.argmax()
            else "extension",
            angle_deg=d.angles[i],
            time=d.times[i],
            max_field_error_mm=diff,
            peak_work_fraction=work_ratio,
            **checks,
            surface_depth_mm=depth[i],
            max_normal_mm=max_gap,
            all_steps_minimum_J=min_J,
            **pressure,
            **{"parent_" + k: v for k, v in parent.items()},
            **{k: v[i] for k, v in series.items()},
            **stress[i],
        )


def collect(ref, directory, specs, output, faces=None):
    if json.loads((directory / "source.json").read_text()) != ref.source or json.loads(
        (directory / "batch.json").read_text()
    ) != dict(format=1, jobs=list(specs)):
        raise ValueError("親の一次出力または指定した試験の不一致")
    rows, maps = [], {}
    for name, case in specs.items():
        frames = [] if faces is not None else None
        result = list(measure(ref, directory / name, case, frames))
        rows.extend(result)
        if frames is not None:
            maps[result[0]["xplt_sha256"]] = dict(columns=ref.load.shape[2], rows=ref.load.shape[1], frames=frames)
        print(
            name,
            result[0]["max_field_error_mm"],
            result[0]["peak_work_fraction"],
            result[0]["violations"] or "accepted",
            flush=True,
        )
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if faces is not None:
        with faces.open("x") as stream:
            json.dump(maps, stream, allow_nan=False, separators=(",", ":"))
    if not all(row["accepted"] for row in rows):
        raise SystemExit("単独検査の棄却を含みます。該当する比較は診断専用です")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("batch", type=Path)
    p.add_argument("--spans", choices=SPANS, nargs="+", default=["middle"])
    p.add_argument("--layers", type=int, choices=(2, 4, 8, 16), nargs="*", default=[])
    p.add_argument(
        "--penalties",
        type=float,
        choices=(0.5, 1, 2, 4, 8),
        nargs="+",
        default=[],
        help="層数を固定し、親の運動と局所のペナルティ倍率を独立に変更する",
    )
    p.add_argument("--spacing", choices=("uniform", "graded"), default="uniform")
    p.add_argument("--collect", type=Path)
    p.add_argument("--faces", type=Path, help="--collect とともに指定。主面ごとの荷重・面積を保存")
    args = p.parse_args()
    if args.faces and not args.collect:
        p.error("--faces には --collect が必要です")
    if args.penalties and (args.layers or args.spacing != "uniform"):
        p.error("ペナルティ倍率の試験では分割を親と共通にしてください")
    ref = read_reference(args.parent, penalties=bool(args.penalties))
    specs = cases(ref, args.spans, args.layers, args.spacing, penalties=args.penalties)
    if args.collect is None:
        prepare(ref, args.batch, specs)
    else:
        collect(ref, args.batch, specs, args.collect, args.faces)


if __name__ == "__main__":
    main()
