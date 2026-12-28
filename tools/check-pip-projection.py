"""中央索の局所 8 条件。厚さ伸び・長手せん断・幅せん断の補間を独立に変えて解く。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from itertools import product
from pathlib import Path

import numpy as np

from fingersim.fem.pip.constitutive import material
from fingersim.fem.pip.insertion import minimum_states, reactions
from fingersim.fem.pip.projection import Strip

PARTS = ("tt", "rt", "st")
MODES = [tuple(k for k, on in zip(PARTS, bits, strict=True) if on) for bits in product([False, True], repeat=3)]


def prescribed_ends(reference, parent, mode):
    """切断面は XPLT の運動。固定端では剛体座標へ戻したときの丸めに追従させない。"""
    motion = (parent - parent[0])[:, :, :, [0, -1]].round(11)
    if mode in ("short", "rigid"):
        motion[:, :, :, -1] = 0
    return reference[:, :, [0, -1]] + motion


def reference_cases(parent, folder, mode):
    """親の両端変位を復元。FEBio の局所解析からは基準配置・材料と検算用の場を取る。"""
    cut = runpy.run_path(str(Path(__file__).with_name("check-pip-insertion.py")))
    ref = cut["reference"](parent) if mode == "short" else cut["replay_reference"](parent, mode)
    if ref[-1] != json.loads((folder / "source.json").read_text()):
        raise ValueError("親の切り出し条件が異なります")
    cut["verify_batch"](ref, folder)
    checks = {}
    for name, parts in (("standard", ()), ("ans", PARTS)):
        d, p, _, info, _, ix, fields, x = cut["completed_history"](ref, folder, name)
        a, b, params = material(d.mat[0])
        if (a, b) != (0, 1):
            raise ValueError("局所シェルの線維方向が異なります")
        if name == "standard":
            reference, constants = x[0], params
            ends = prescribed_ends(reference, p, mode)
        elif params != constants or not np.array_equal(x[0], reference):
            raise ValueError("シェルの材料または基準配置が異なります")
        checks[parts] = (x[ix], reactions(d.sheets["central"], fields)[ix], info["files"]["solve.xplt"])
        if np.max(np.abs(x[ix][:, :, :, [0, -1]] - ends)) > 1.0e-6:
            raise ValueError("試験片の保存状態と処方した両端変位が異なります")
    return ref, reference, constants, ends, checks


def run_mode(mode, ref, reference, constants, ends, checks, parts):
    """内部節点の初期値は無負荷の基準配置だけ。保存された局所変位で初期化しない。"""
    solver = Strip(reference, constants, parts)
    previous = reference
    name = "-".join(parts) or "direct"
    for step, (target, angle) in enumerate(zip(ends, ref[1], strict=True)):
        data = dict(
            source=mode,
            step=step,
            angle_deg=angle,
            projection=name,
            tt="tt" in parts,
            rt="rt" in parts,
            st="st" in parts,
            parent_xplt_sha256=ref[-1]["xplt_sha256"],
        )
        try:
            state, extra = solver.advance(previous, target)
        except (ValueError, RuntimeError) as exc:
            yield dict(**data, solved=False, reason=str(exc))
            return
        previous = state.xyz
        if not np.array_equal(previous[:, :, [0, -1]], target):
            raise ValueError("入力の両端変位を保てません")
        geo = list(minimum_states(np.array([reference, previous])))[-1]
        if not np.isclose(geo["J_raw"], state.geometric_j, rtol=1.0e-9, atol=1.0e-11):
            raise ValueError("積分点の体積比の独立評価が一致しません")
        positive = True
        try:
            solver.factor(state)
        except np.linalg.LinAlgError:
            positive = False
        origin = previous[:, :, -1].mean((0, 1))
        F = state.forces
        total = np.linalg.norm(F.sum((0, 1, 2)))
        M = np.cross(previous - origin, F)
        moment = np.linalg.norm(M.sum((0, 1, 2)))
        data.update(
            solved=True,
            positive_definite=positive,
            iterations=state.iterations,
            extra_substeps=extra,
            free_residual_N=state.residual,
            net_force_N=total,
            net_moment_N_mm=moment,
            energy_N_mm=state.energy,
            min_J_used=state.effective_j,
            **geo,
        )
        for axis, force, torque in zip("xyz", F[:, :, 0].sum((0, 1)), M[:, :, 0].sum((0, 1)), strict=True):
            data["cut_force_" + axis + "_N"] = force
            data["cut_moment_" + axis + "_N_mm"] = torque
        if parts in checks:
            x, force, digest = checks[parts]
            delta = np.linalg.norm(previous - x[step], axis=-1).max()
            reaction = np.linalg.norm((F - force[step])[:, :, [0, -1]], axis=-1).max()
            data.update(
                febio_xplt_sha256=digest,
                max_delta_mm=delta,
                max_force_delta_N=reaction,
                reference_match=delta <= 1e-6 and reaction <= 1e-6,
            )
        yield data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("folder", type=Path, help="局所の再現試験の入力と求解結果")
    p.add_argument("--source", choices=("observed", "rigid", "global", "short"), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("新規の出力先を指定してください")
    ref = reference_cases(args.parent, args.folder, args.source)
    rows = []
    for parts in [(), PARTS, *(parts for parts in MODES if parts not in ((), PARTS))]:
        series = list(run_mode(args.source, *ref, parts))
        rows.extend(series)
        end = series[-1]
        print(end["projection"], len(series), end["solved"], end.get("J_raw"), end.get("reason", ""), flush=True)
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(not row["solved"] or not row["positive_definite"] or not row.get("reference_match", True) for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
