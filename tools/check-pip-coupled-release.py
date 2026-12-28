"""FDP の幅細分で増えた自由度を3面別に解放して全往復の再平衡を比較する。

一辺だけを変えた8条件と親の合計9本が必要。未接触では面圧を補間しない。
"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip.subspace import effects

loop = runpy.run_path(str(Path(__file__).with_name("check-pip-loop.py")))
audit = loop["audit"]
modes = ("parent", *range(8))
keys = (*audit["keys"], "fds_p2")
quantities = (
    "holding_N_mm",
    "external_work_N_mm",
    "a3_strain",
    "fdp_tension_N",
    "fdp_fiber_strain",
    "fdp_axial_MPa",
    *(k + "_" + q for k in keys for q in ("normal_N", "area_mm2", "resultant_N", "p95_MPa")),
    *(k + "_slip_mm" for k in audit["keys"]),
)


def identify(h, order):
    """標準幅、全拘束、部分解放、全解放を入力から識別する。"""
    if (
        h["anchor"] != "all"
        or h["cycle"] is not True
        or h["scale"] != 1.0
        or h["order"] != order
        or h.get("fdp_axis", "parent") != "parent"
        or tuple(h["sf"]) != tuple(h["af"])
        or tuple(h["af"]) != (1, 1, 1)
    ):
        raise ValueError("同じ親、元の分割と接触係数、全体の境界条件で全往復してください")
    if tuple(h["ff"]) == (1, 1, 1) and "release" not in h:
        return "parent"
    mask = h.get("release", 7)
    if tuple(h["ff"]) != (1, 2, 1) or type(mask) is not int or mask not in range(8):
        raise ValueError("2層で FDP の幅だけを2倍にします")
    return mask


class Observe(loop["Measure"]):
    def __call__(self, z, trial, i, state, row, pairs):
        super().__call__(z, trial, i, state, row, pairs)
        if z.ties is None:
            return
        # 断面内力の測定に使う重みは長手の座標だけで決まるため、各断面内の
        # 拘束力とモーメントが相殺されることを独立に確認する。
        reactions = np.zeros_like(state.x)
        reactions[z.movable] = z.ties.force(state.uncondensed)
        g = z.grid["fdp"]
        f = reactions[g]
        for v in (f, np.cross(state.x[g], f)):
            if not np.max(np.abs(np.sum(v, axis=1))) < 1e-11:
                raise ValueError("幅方向の拘束が断面の内力を変えています")


def validate(path, source):
    d = source[0].deck
    mask = identify(json.loads((path / "input.json").read_text()), d.case.section_order)
    measure = Observe()
    record = audit["inspect"](path, source, observer=measure, allow_release=True)
    if not record.trial["accepted"] or mask != identify(record.info, d.case.section_order):
        raise ValueError(f"{path} の往復を比較できません")
    series = measure.results(d, record)
    proof = dict(**record.trial, mode=mask)
    for k in ("tie_gap_mm", "tie_peak_N", "tie_force_N", "tie_moment_N_mm", "full_balance_N", "tie_work_N_mm"):
        vals = [q.get(k) for q in record.history]
        if vals[0] is not None:
            proof[k] = sum(vals) if k == "tie_work_N_mm" else max(vals)
    i = d.base_indices[d.case.preload :]
    faces = {}
    for k in keys:
        a = record.by_pair(k)
        if len(a) != len(i) or [u["index"] for u in a] != list(i):
            raise ValueError("面圧と標本の対応が不正です")
        faces[k + "_p95_MPa"] = [r["face_id"] for r in a]
    return mask, proof, {k: series[k][i] for k in quantities}, faces


def compare(s, q):
    if not np.isfinite(s).all() and (not q.endswith("_p95_MPa") or np.isinf(s).any()):
        raise ValueError("観測値が非有限です")
    peak = abs(s[-1] - s[0])
    at = int(np.nanargmax(peak)) if np.isfinite(peak).any() else None
    for j, y in enumerate(s.T):
        values = {"parent": y[0], **{f"release{i}": v for i, v in enumerate(y[1:])}}
        out = dict(
            quantity=q,
            peak=(j == at),
            available=int(np.isfinite(y).sum()),
            **{k: v if np.isfinite(v) else None for k, v in values.items()},
        )
        if np.isfinite(y[0]):
            if np.isfinite(y[1]):
                out["tied_minus_parent"] = y[1] - y[0]
            if np.isfinite(y[-1]):
                out["total"] = y[-1] - y[0]
        if np.isfinite(y).all():
            out.update(effects(y[1:]))
        yield out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("folders", type=Path, nargs=len(modes))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    source = audit["pulley"]["reference"](args.parent)
    d = source[0].deck
    if d.case.layers != 2:
        raise ValueError("親は厚さ2層とします")
    archive = {}
    for folder in args.folders:
        name, proof, y, faces = validate(folder, source)
        if name in archive:
            raise ValueError("同じ拘束条件が重複しています")
        archive[name] = proof, y, faces
        print(folder.name, name, proof.get("tie_peak_N"), flush=True)
    if set(modes) != set(archive):
        raise ValueError("幅方向の解放対照が不完全です")
    trials = [archive[k][0] for k in modes]
    items = []
    for q in quantities:
        s = np.stack([archive[k][1][q] for k in modes])
        for j, row in enumerate(compare(s, q)):
            i = d.base_indices[d.case.preload + j]
            phase = audit["pulley"]["classify"](d, i)
            extra = {}
            if q.endswith("_p95_MPa"):
                extra = {"face_" + str(k): archive[k][2][q][j] for k in modes}
            items.append(dict(index=i, phase=phase, angle_deg=d.angles[i], **row, **extra))
    args.out.mkdir(parents=True, exist_ok=False)
    for key, rows in (("trials", trials), ("effects", items)):
        audit["write"](args.out / f"release-{key}.csv", rows)
    jobs.save(args.out / "checks.json", {k.name: worker.digest(k) for k in sorted(args.out.glob("*.csv"))})
    print(len(trials), "verified", len(items), "samples", sum(r["available"] == 9 for r in items), "complete")


if __name__ == "__main__":
    main()
