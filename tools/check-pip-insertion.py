"""PIP 2 層立体の変位で中央索停止部だけを駆動する、接触なしの局所試験。

全体の P01・P02 判定と区別する。切断面の変位を問題の境界条件とし、
内部節点の運動・支持反力は解く。全体に由来する荷重は重ねて加えない。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fingersim.fem import jobs, worker, xplt
from fingersim.fem.contact_metrics import axial_fields
from fingersim.fem.pip.constitutive import material
from fingersim.fem.pip.geometry import rotate
from fingersim.fem.pip.insertion import energy_path, minimum_states, reactions, shell_energy
from fingersim.fem.pip.mechanics import history, reference_volume, work_steps
from fingersim.fem.pip.model import PipCase, PipDeck
from fingersim.fem.pip.submodel import (
    CELLS,
    PARENT,
    LocalCase,
    cut_motion,
    plot_fields,
    reference,
    verify_output,
    write_input,
)
from fingersim.fem.solid import Solid

# 幅と長手の間引きを別々にする。1 層は標準シェルの運動学との照合にだけ用いる。
CASES = {name: (name, 1, 1) for name in ("eas", "ans", "standard", "hex1", "hex2", "hex4", "hex8")}
CASES.update({"eas-width": ("eas", 2, 1), "eas-length": ("eas", 1, 2), "eas-both": ("eas", 2, 2)})


def replay_input(folder, mode, *, closed_bone=False):
    """停止した EAS 計算の実在する平衡状態だけを静的な載荷列として使う。"""
    case = PipCase(level=2, closed_bone=closed_bone)
    meta = json.loads((folder / "case.json").read_text())
    if PipCase(**meta["case"]) != case or mode not in ("observed", "rigid", "global"):
        raise ValueError("再現試験には当初の全付着 EAS・面内細分割を指定してください")
    jobs.verify_registration(folder, meta)
    trial = jobs.read_trial(folder, case, meta)
    if trial.row["status"] != "failed":
        raise ValueError("停止した EAS の終端までの保存状態が必要です")
    path = folder / "raw/solve.xplt"
    saved = xplt.saved_times(path)
    log = (folder / "raw/solve.log").read_text(errors="replace")
    timeline = re.findall(r"^-+\s+converged at time\s*:\s*(\S+)", log, flags=re.MULTILINE)
    if not case.preload < len(saved) <= len(case.times) or saved[-1] >= case.times[case.angles.argmax()]:
        raise ValueError("平衡状態の範囲外です")
    if len(saved) != len(timeline) + 1 or not np.allclose(saved, [0, *map(float, timeline)], rtol=5e-6, atol=1e-10):
        raise ValueError("平衡時刻と XPLT の不一致")
    negative = bool(re.search(r"\*\s+(?:[1-9]\d* )?negative jacobians? detected\.", log, re.IGNORECASE))
    return SimpleNamespace(case=case, meta=meta, trial=trial, path=path, saved=np.asarray(saved), negative=negative)


def shared_prefix(first, second):
    """同じシェルの XML 読み込みライブラリだけが異なるときの共通載荷列。"""
    a, b = first.trial.row, second.trial.row
    checks = (
        "id",
        "input_sha256",
        "registration_sha256",
        "binary_sha256",
        "contact_patch_sha256",
        "solver",
        "threads",
        "system",
    )
    library = "libfebioxml.so"
    libs = [q.get("libraries") for q in (a, b)]
    if (
        not all(a.get(k) and a[k] == b.get(k) for k in checks)
        or not a.get("xplt_sha256")
        or not b.get("xplt_sha256")
        or a["xplt_sha256"] == b["xplt_sha256"]
        or any(not isinstance(v, dict) or not v.get(library) for v in libs)
        or {k for k in set(libs[0]) | set(libs[1]) if libs[0].get(k) != libs[1].get(k)} != {library}
        or any(not q.negative or q.trial.row["status"] != "failed" for q in (first, second))
    ):
        raise ValueError("同じ入力で XML ライブラリを替え、反転を検出して停止した二試行が必要です")
    x, y = first.saved, second.saved
    if any(
        t.ndim != 1 or not len(t) or t[0] != 0 or not np.isfinite(t).all() or not np.all(np.diff(t) > 0) for t in (x, y)
    ):
        raise ValueError("親の保存時刻が不正です")
    n = min(len(x), len(y))
    # 二つの途中で異なる時刻があれば、その後再び一致する時刻があってもつながない。
    end = int(np.flatnonzero(x[:n] != y[:n]).min(initial=n))
    if end <= first.case.preload + 1:
        raise ValueError("屈曲中の共通区間がありません")
    return end


def replay_fields(source, count, cells):
    """全記録を読み、切り出しで荷重がゼロになることを使う時刻ごとに確認。"""
    d = source.trial.deck
    saved = source.saved
    d.set_steps(saved, np.arange(len(saved)))
    f = xplt.read(source.path, saved, deck=d)
    rows, cols = np.array(d.sheets["central"].nodes.shape[1:]) - 1
    if not 1 <= cells <= cols or not 1 <= count <= len(saved):
        raise ValueError("切り出す領域または共通の姿勢数を確認してください")
    tail = {}
    for domain, part in ((1, "p1"), (3, "p2")):
        normal = f["fs normal load", domain][:, :, 0]
        if len(normal) != len(saved) or normal.shape[1] < rows * cols:
            raise ValueError("記録された要素荷重の形状が不正です")
        region = normal[:, : rows * cols].reshape(len(saved), rows, cols)[:, :, -cells:]
        if not np.isfinite(region).all() or np.any(region < 0):
            raise ValueError("切り出す範囲で接触荷重が不正です")
        if np.any(region[:count]):
            raise ValueError("切り出す範囲に骨からの荷重があります")
        tail[part] = float(region[count:].astype(float).sum((1, 2)).max(initial=0.0))
    full = history(d, f)["central"][:count, :, :, -cells - 1 :]
    detail = dict(stored=len(saved), last_deg=float(d.angles[-1]), excluded_peak_load_N=tail)
    return full, d.angles[:count], detail


def replay_reference(folder, mode, cells=CELLS, *, common_with=None):
    """元の全平衡、または積分を変更した対照との同じ載荷列だけを診断に用いる。"""
    source = replay_input(folder, mode)
    case, meta, path = source.case, source.meta, source.path
    count = len(source.saved)
    extra = {}
    if common_with is not None:
        if mode != "observed":
            raise ValueError("積分を替える対照では両端の保存運動が必要です")
        other = replay_input(common_with, mode)
        count = shared_prefix(source, other)
        _, _, second = replay_fields(other, count, cells)
    x, angles, first = replay_fields(source, count, cells)
    saved = source.saved[:count]
    rows = x.shape[2] - 1
    if common_with is not None:

        def details(q, row):
            return dict(
                **row, xplt_sha256=q.trial.row["xplt_sha256"], xml_sha256=q.trial.row["libraries"]["libfebioxml.so"]
            )

        extra["common_prefix"] = dict(
            used=count, first=details(source, first), second=details(other, second), diagnostic_only=True
        )
    # 記録はシェル上下面だけ。HEX8 の切断面では両面の間を一次補間する。
    local = rotate(x, -angles[:, None, None, None])
    deviation = float(np.linalg.norm(local[:, :, :, -1] - local[0, :, :, -1], axis=-1).max())
    if mode == "global":
        local = x
    elif mode == "rigid":
        local[:, :, :, -1] = local[0, :, :, -1]
    three = np.stack([local[:, 0], local.mean(1), local[:, 1]], axis=1)
    # 追加刻みも含め全状態を通す。インデックスは載荷順であり物理時間ではない。
    provenance = dict(
        parent=case.key,
        parent_status=source.trial.row["status"],
        replay=mode,
        source_times=saved.tolist(),
        input_sha256=meta["input_sha256"],
        xplt_sha256=worker.digest(path),
        rows=int(rows),
        columns=cells,
        last_flexion_deg=float(angles[-1]),
        **extra,
        contact_load_N=0.0,
        max_distal_motion_after_rotation_mm=deviation,
    )
    return three, angles, np.arange(len(saved), dtype=float), provenance


def names(ref):
    if ref[-1].get("replay"):
        return ["eas", "ans", "standard", "hex1", "hex2", "hex4", "hex8"]
    if ref[-1]["last_flexion_deg"] == 30:
        return list(CASES)
    # 長い領域での境界条件の影響は、厚さ 2,4,8 層のそれぞれで独立に調べる。
    kinds = ["hex2", "hex4", "hex8"]
    if ref[-1]["columns"] == CELLS:
        kinds += ["standard", "hex1", "eas", "ans"]
    return kinds


def build(ref, kind, sw, sl):
    parent, angles, times, _ = ref
    layers = int(kind[-1]) if kind.startswith("hex") else 0
    case = LocalCase(times, angles, layers, "standard" if kind == "standard" else "eas")
    d = PipDeck(case)
    if layers <= 2:
        x = parent[:, :: 1 if layers == 2 else 2, ::sw, ::sl]
    else:
        # 全体の HEX8 の形状関数に従い、同じ切断面を厚さ方向に補間。
        u = np.linspace(0, 2, layers + 1)
        j = np.minimum(1, u.astype(int))
        a = (u - j)[None, :, None, None, None]
        x = parent[:, j, ::sw, ::sl] * (1 - a) + parent[:, j + 1, ::sw, ::sl] * a
    sheet = d.sheet("central", x[0, -1], 0.62)
    if kind == "ans":
        d.mesh.find("Elements").set("type", "q4ans")
    u = x[:, :, :, 0] - x[0, :, :, 0]
    for bottom in sheet.dofs:
        distal = sheet.nodes[:, :, -1].ravel()
        if ref[-1].get("replay") in ("observed", "global"):
            end = x[:, :, :, -1] - x[0, :, :, -1]
            motion = end if layers else end[:, [0 if bottom else 1]]
            for node, path in zip(distal, motion.reshape(len(x), -1, 3).transpose(1, 2, 0), strict=True):
                for axis, values in zip("xyz", path, strict=True):
                    d.move([node], axis, 1, (bottom,), d.curve(times, values.round(11)))
        else:
            for axis in "xyz":
                d.move(distal, axis, 0, (bottom,))
        disp = u if layers else u[:, [0 if bottom else 1]]
        cut_motion(d, sheet.nodes[:, :, 0], disp, bottom)
    plot_fields(d, kind)
    return d, x


def prepare(ref, folder):
    folder.mkdir(parents=True, exist_ok=False)
    for name in names(ref):
        args = CASES[name]
        d, _ = build(ref, *args)
        write_input(folder / name, d, dict(test="submodel", kind=args[0], sw=args[1], sl=args[2]))
    jobs.save(folder / "batch.json", dict(format=1, jobs=names(ref)))
    jobs.save(folder / "source.json", ref[-1])


def checked_source(ref, folder, name):
    d, parent = build(ref, *CASES[name])
    case = dict(zip(("kind", "sw", "sl"), CASES[name], strict=True)) | {"test": "submodel"}
    meta, info, raw = verify_output(folder / name, d, case)
    return d, parent, meta, info, raw


def interrupted(ref, folder, name):
    """未完了試行は最後に平衡に達した変形だけを記録し、往復の比較には使わない。"""
    d, _, meta, info, raw = checked_source(ref, folder, name)
    log = (raw / "solve.log").read_text(errors="replace")
    timeline = re.findall(r"^-+\s+converged at time\s*:\s*(\S+)", log, flags=re.MULTILINE)
    path = raw / "solve.xplt"
    saved = xplt.saved_times(path)
    if len(saved) != len(timeline) + 1 or not np.allclose(saved, [0, *map(float, timeline)], rtol=5e-6, atol=1e-10):
        raise ValueError(f"{name} の平衡時刻と XPLT が一致しません")
    d.set_steps(saved, np.arange(len(saved)))
    fields = xplt.read(path, saved, deck=d)
    geometry = history(d, fields)["central"]
    states = list(minimum_states(geometry))
    i = int(np.argmin([s["J_raw"] for s in states]))
    return dict(
        name=name,
        returncode=info["returncode"],
        timeout=info.get("timeout"),
        input_sha256=meta["input_sha256"],
        files=info["files"],
        last_time=float(saved[-1]),
        last_angle_deg=float(d.angles[-1]),
        last=states[-1],
        worst=states[i],
        worst_angle_deg=float(d.angles[i]),
        last_phase="preload"
        if saved[-1] < PARENT.times[PARENT.preload]
        else "flexion"
        if saved[-1] <= PARENT.times[PARENT.angles.argmax()]
        else "extension",
    )


def completed_history(ref, folder, name):
    d, parent, meta, info, raw = checked_source(ref, folder, name)
    if info["returncode"]:
        raise ValueError(f"{name} の計算が未完了です")
    times, ix = xplt.state_times(raw / "solve.xplt", d.times)
    d.set_steps(times, ix)
    log = (raw / "solve.log").read_text(errors="replace")
    eq = jobs.equilibrium_residual(log, times)
    if not eq["ok"]:
        raise ValueError(f"{name} が最終平衡条件を満たしません")
    f = xplt.read(raw / "solve.xplt", times, deck=d)
    x = history(d, f)["central"]
    return d, parent, meta, info, times, ix, f, x


def measure(ref, folder, name):
    d, parent, meta, info, times, ix, f, x = completed_history(ref, folder, name)
    sheet = d.sheets["central"]
    F = reactions(sheet, f)
    net_force = np.linalg.norm(F.sum((1, 2, 3)), axis=-1)
    origin = x[0, :, :, -1].mean((0, 1))
    moments = np.cross(x - origin, F)
    net_moment = np.linalg.norm(moments.sum((1, 2, 3)), axis=-1)
    if net_force.max() > 0.01 or net_moment.max() > 0.04:
        raise ValueError(f"{name} の支持反力の釣り合いが不正です")
    tip = moments[:, :, :, -1].sum((1, 2))
    cut = F[:, :, :, 0].sum((1, 2))
    # すべて停止端の同じ点まわりのモーメントとする。断面位置を原点にしない。
    torque = moments[:, :, :, 0].sum((1, 2))
    step_work = work_steps(F[:, :, :, 0].reshape(len(x), -1, 3), x[:, :, :, 0].reshape(len(x), -1, 3))
    if ref[-1].get("replay"):
        # 支持側も動く場合は必ずその仕事を加算。
        step_work += work_steps(F[:, :, :, -1].reshape(len(x), -1, 3), x[:, :, :, -1].reshape(len(x), -1, 3))
    work = np.r_[0.0, np.cumsum(step_work)]
    field = "fs eas energy" if CASES[name][0] == "eas" else "element strain energy"
    output_energy = f[field, 1][:, :, 0].astype(float).sum(1)
    energy = output_energy
    if name in ("ans", "standard"):
        # q4ans の element strain energy は節点の F による。内部力の計算と同じ
        # 補間ひずみに対応する W を別に求め、標準シェルで同じ積分を検算する。
        start, end, constants = material(d.mat[0])
        if (start, end) != (0, 1):
            raise ValueError("局所シェルの線維方向が local 1,2 ではありません")
        energy = shell_energy(x, constants, ans=name == "ans")
        if name == "standard" and not np.allclose(output_energy, energy, rtol=2e-5, atol=1e-8):
            raise ValueError("標準シェルのエネルギーの独立計算が不一致")
    residual = work - energy + energy[0]
    variation = abs(step_work).sum()
    body = Solid(x, None)
    axial, _ = axial_fields(body, "central", f["stress", 1].astype(float))
    # 物質座標上の同一領域。長手方向は停止端に接する 16 細分要素分。
    weights = reference_volume(body)
    weights[:, :, : -(16 // CASES[name][2])] = 0
    average = np.einsum("ijkl,jkl->i", axial, weights) / weights.sum()
    # 幅の間引き時に変わる節点の初期ディレクターと切断面の運動を区別する。
    motion = x[ix] - x[0]
    gap = np.linalg.norm(motion - (parent - parent[0]), axis=-1)
    if gap[..., 0].max() > 1e-6 or gap[..., -1].max() > 1e-6:
        raise ValueError(f"{name} の切断面・支持変位の不一致")
    if name == "hex2" and not ref[-1].get("replay") and gap.max() > 1e-6:
        raise ValueError("同一の HEX8 で切り出し前の変位場を再現できません")
    states = list(minimum_states(x))
    if any(r["J_raw"] <= 0 for r in states):
        raise ValueError(f"{name} で要素反転")
    # エネルギー補間等を含まない節点幾何による指標。P02 判定には加えない。
    for i, step in enumerate(ix):
        yield dict(
            name=name,
            phase="preload"
            if times[step] < PARENT.times[PARENT.preload]
            else ("flexion" if step <= d.angles.argmax() else "extension"),
            angle_deg=d.angles[step],
            load_parameter=times[step],
            **(dict(replay=ref[-1]["replay"], source_time=ref[-1]["source_times"][i]) if ref[-1].get("replay") else {}),
            width_cells=x.shape[2] - 1,
            length_cells=x.shape[3] - 1,
            max_reference_error_mm=np.max(abs(x[0] - parent[0])),
            max_displacement_error_mm=gap[i].max(),
            force_residual_N=net_force[step],
            moment_residual_N_mm=net_moment[step],
            insertion_moment_y_N_mm=tip[step, 1],
            **{f"cut_force_{axis}_N": value for axis, value in zip("xyz", cut[step], strict=True)},
            **{f"cut_moment_{axis}_N_mm": value for axis, value in zip("xyz", torque[step], strict=True)},
            cut_work_N_mm=work[step],
            strain_energy_N_mm=energy[step],
            solver_energy_N_mm=output_energy[step],
            balance_residual_N_mm=residual[step],
            peak_balance_fraction=np.max(abs(residual)) / variation,
            distal_axial_MPa=average[step],
            **states[step],
            extra_steps=len(times) - len(ix),
            input_sha256=meta["input_sha256"],
            xplt_sha256=info["files"]["solve.xplt"],
        )


def verify_batch(ref, folder):
    if json.loads((folder / "source.json").read_text()) != ref[-1]:
        raise ValueError("全体モデルの計測記録の不一致")
    if json.loads((folder / "batch.json").read_text()) != {"format": 1, "jobs": names(ref)}:
        raise ValueError("局所試験の条件が不足しています")


def paths(ref, folder, output):
    """同じ強制変位と材料で得た解の間を調べる。EAS の追加ひずみは補間しない。"""
    verify_batch(ref, folder)
    end, hashes = {}, {}
    rows = []
    for name in ("standard", "ans", "eas"):
        d, parent, _, info, _, ix, f, x = completed_history(ref, folder, name)
        m = material(d.mat[0])
        if m[:2] != (0, 1):
            raise ValueError("線維の参照方向の不一致")
        if name == "standard":
            initial, constants = x[0], m[2]
        if not np.array_equal(x[0], initial) or m[2] != constants:
            raise ValueError("参照配置または材料の不一致")
        last = ix[-1]
        disp = (x[last] - initial) - (parent[-1] - parent[0])
        if np.linalg.norm(disp[:, :, [0, -1]], axis=-1).max() > 1e-6:
            raise ValueError("親モデルと両端変位が異なります")
        end[name] = x[last]
        hashes[name] = info["files"]["solve.xplt"]
        if name == "standard":
            continue
        path = list(energy_path(initial, end["standard"], end[name], constants))
        # q4ans の通常出力も節点からの W。q4eas は追加ひずみ込みなので比較しない。
        if name == "ans":
            direct = next(row["direct_N_mm"] for row in path if row["alpha"] == 1)
            if not np.isclose(direct, f["element strain energy", 1][last, :, 0].sum(), rtol=2e-5, atol=1e-8):
                raise ValueError("ANS の節点変形によるエネルギーが一致しません")
        rows.extend(
            dict(
                source=ref[-1].get("replay", "solid"),
                angle_deg=ref[-1]["last_flexion_deg"],
                target=name,
                **row,
                standard_xplt_sha256=hashes["standard"],
                target_xplt_sha256=hashes[name],
            )
            for row in path
        )
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect(ref, folder, output, failures=None):
    verify_batch(ref, folder)
    rows, failed = [], []
    for name in names(ref):
        info = json.loads((folder / name / "worker.json").read_text())
        if info["returncode"] and failures is not None:
            failed.append(interrupted(ref, folder, name))
            continue
        rows.extend(measure(ref, folder, name))
    if failures is not None:
        jobs.save(failures, failed)
    if not rows:
        raise ValueError("完了した局所試験がありません")
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if failed:
        raise SystemExit("未完了の局所試験を別記しました")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path, help="面内細分割・厚さ 2 層の背側の試行フォルダ")
    parser.add_argument("folder", type=Path, help="局所試験のバッチ")
    after = parser.add_mutually_exclusive_group()
    after.add_argument("--collect", type=Path, help="求解後に書き出す新しい CSV")
    after.add_argument("--energy-path", type=Path, help="両端を固定し標準シェル解から ANS・EAS 解へ補間する CSV")
    parser.add_argument("--failures", type=Path, help="未完了の試験を別の JSON に残し、完走分の集計後に異常終了")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cycle", action="store_true", help="30° までの切り分けに代えて全往復を解く")
    mode.add_argument(
        "--replay",
        choices=("observed", "rigid", "global"),
        help="停止した細分割 EAS の境界を再現。P2 座標の実測変位・剛体固定・全体座標を区別",
    )
    parser.add_argument(
        "--common-with", type=Path, help="積分を変更した二試行の、最初の時刻の不一致より前の全保存点で両端を駆動する"
    )
    parser.add_argument("--cells", type=int, choices=(32, 64, 96), default=32, help="切り出す長手方向の要素数")
    args = parser.parse_args()
    if args.common_with and args.replay != "observed":
        parser.error("--common-with には --replay observed が必要です")
    if args.energy_path and args.cycle:
        parser.error("エネルギー経路は 30° か停止直前の境界運動で調べます")
    if args.failures and not args.collect:
        parser.error("--failures には --collect が必要です")
    ref = (
        replay_reference(args.parent, args.replay, args.cells, common_with=args.common_with)
        if args.replay
        else reference(args.parent, cycle=args.cycle, cells=args.cells)
    )
    if args.energy_path:
        paths(ref, args.folder, args.energy_path)
    elif args.collect is None:
        prepare(ref, args.folder)
    else:
        collect(ref, args.folder, args.collect, args.failures)


if __name__ == "__main__":
    main()
