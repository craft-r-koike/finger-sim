"""ANS の 15° → 17° だけを細分。FEBio に同じ変位履歴を与えて解の分岐を検査する。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, xplt
from fingersim.fem.model import tag
from fingersim.fem.pip.insertion import minimum_states, reactions
from fingersim.fem.pip.mechanics import history
from fingersim.fem.pip.projection import Strip
from fingersim.fem.pip.submodel import verify_output, write_input

HERE = Path(__file__).parent
DIVISIONS = (2, 4, 8, 16)
NAMES = [f"step-{n}" for n in DIVISIONS]


def timeline(control, times, angles, n):
    """必須保存点だけを追加。境界の全変位曲線と、前後の指定点は保つ。"""
    k = int(np.flatnonzero(angles == 17)[0])
    if n not in DIVISIONS or angles[k - 1] != 15 or times[k] - times[k - 1] != 1:
        raise ValueError("15° から 17° の刻みが想定外です")
    expanded = np.insert(times.astype(float), k, np.linspace(times[k - 1], times[k], n + 1)[1:-1])
    marker = control.find("Control/time_stepper/dtmax").get("lc")
    if len(control.findall(f".//*[@lc='{marker}']")) != 1:
        raise ValueError("刻み制御の曲線が変位履歴に使われています")
    points = control.find(f"LoadData/load_controller[@id='{marker}']/points")
    if not np.array_equal(
        np.array([np.fromstring(p.text, sep=",") for p in points]), np.column_stack([times, np.ones(len(times))])
    ):
        raise ValueError("元の刻みが一定ではありません")
    points.clear()
    for t in expanded:
        tag(points, "pt", (t, 1.0))
    ET.indent(control)
    return expanded


def generate(cut, ref, n):
    d, _ = cut["build"](ref, "ans", 1, 1)
    expanded = timeline(d.root, d.times, d.angles, n)
    return d, expanded, dict(test="submodel", kind="ans", sw=1, sl=1, substeps=n)


def prepare(cut, ref, folder):
    folder.mkdir(parents=True, exist_ok=False)
    for n, name in zip(DIVISIONS, NAMES, strict=True):
        d, _, meta = generate(cut, ref, n)
        write_input(folder / name, d, meta)
    jobs.save(folder / "source.json", ref[-1])
    jobs.save(folder / "batch.json", dict(format=1, jobs=NAMES))


def collect(cut, ref, folder, original):
    if json.loads((folder / "source.json").read_text()) != ref[-1] or json.loads(
        (folder / "batch.json").read_text()
    ) != dict(format=1, jobs=NAMES):
        raise ValueError("局所の時間分割試験が不完全です")
    alt = runpy.run_path(str(HERE / "check-pip-stability.py"))
    check = runpy.run_path(str(HERE / "check-pip-projection.py"))
    d, p, _, info, _, ix, fields, x = cut["completed_history"](ref, original, "ans")
    initial = x[0]
    params = cut["material"](d.mat[0])[2]
    strip = Strip(initial, params, check["PARTS"])
    ends = check["prescribed_ends"](initial, p, "short")
    k = int(np.flatnonzero(ref[1] == 17)[0])
    target = ends[k]
    A = alt["stationary"](strip, x[ix[k]], target)[0]
    closest = alt["stationary"](strip, x[ix[k - 1]], ends[k - 1])[0]
    B, _ = strip.advance(closest.xyz, target)
    native = x[ix]
    for n, label in zip((1, *DIVISIONS), ("ans", *NAMES), strict=True):
        if n == 1:
            raw = original / label / "raw"
            d, _, _, info, _ = cut["checked_source"](ref, original, label)
            expected = d.times
        else:
            d, expected, case = generate(cut, ref, n)
            _, info, raw = verify_output(folder / label, d, case)
        if info["returncode"]:
            yield dict(division=n, completed=False, xplt_sha256=info["files"].get("solve.xplt"))
            continue
        saved, indices = xplt.state_times(raw / "solve.xplt", expected)
        d.set_steps(saved, indices)
        log = (raw / "solve.log").read_text(errors="replace")
        if not jobs.equilibrium_residual(log, saved)["ok"]:
            raise ValueError("FEBio 局所試験の最終残差が不正です")
        f = xplt.read(raw / "solve.xplt", saved, deck=d)
        xyz = history(d, f)["central"]
        if not np.array_equal(initial, xyz[0]):
            raise ValueError("17° の刻み変更で参照配置が変わりました")
        kk = np.searchsorted(saved, ref[2])
        if not np.array_equal(saved[kk], ref[2]):
            raise ValueError("指定点の不一致")
        pose = xyz[kk]
        delta = alt["distance"](pose[:, :, :, [0, -1]], ends)
        before = alt["distance"](pose[:k], native[:k])
        if delta > 1.0e-6 or before > 1.0e-6:
            raise ValueError("境界または細分前の姿勢が一致しません")
        force = reactions(d.sheets["central"], f)[kk[k]]
        state, raw_norm = alt["stationary"](strip, pose[k], target)
        lam, _, residual = alt["min_eigenpair"](strip, state)
        motion = alt["distance"](pose[k], state.xyz)
        load = alt["distance"](force, state.forces)
        if motion > 1e-6 or load > 1e-6:
            raise ValueError("17° の解の再現誤差が大きすぎます")
        geos = list(minimum_states(xyz))
        if any(row["J_raw"] <= 0 for row in geos):
            raise ValueError("中間姿勢で要素が反転しました")
        yield dict(
            division=n,
            completed=True,
            xplt_sha256=info["files"]["solve.xplt"],
            parent_xplt_sha256=ref[-1]["xplt_sha256"],
            frames=len(saved),
            angle_deg=17.0,
            steps_to_17=int(kk[k] - kk[k - 1]),
            boundary_error_mm=delta,
            earlier_delta_mm=before,
            after_delta_mm=alt["distance"](pose[k + 1 :], native[k + 1 :]),
            J_raw=state.geometric_j,
            J_used=state.effective_j,
            energy_N_mm=state.energy,
            initial_residual_N=raw_norm,
            residual_N=state.residual,
            refinement_mm=motion,
            reaction_error_N=load,
            lambda_N_per_mm=lam,
            eigen_residual_N_per_mm=residual,
            base_delta_mm=alt["distance"](state.xyz, A.xyz),
            descent_delta_mm=alt["distance"](state.xyz, B.xyz),
            energy_change_N_mm=state.energy - A.energy,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--original", type=Path)
    p.add_argument("--collect", type=Path)
    args = p.parse_args()
    if bool(args.collect) != bool(args.original):
        p.error("元の 30° 試験と出力 CSV の両方を指定してください")
    cut = runpy.run_path(str(HERE / "check-pip-insertion.py"))
    ref = cut["reference"](args.parent)
    if args.collect:
        cut["verify_batch"](ref, args.original)
        rows = list(collect(cut, ref, args.folder, args.original))
        with args.collect.open("x", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        if any(not r["completed"] or r["lambda_N_per_mm"] <= 0 for r in rows):
            raise SystemExit(1)
    else:
        prepare(cut, ref, args.folder)


if __name__ == "__main__":
    main()
