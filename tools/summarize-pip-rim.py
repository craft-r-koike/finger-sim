"""中央索の幅の外縁だけを細分したときの局所挙動。試験片の抜き出し姿勢は診断に限る。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from fingersim.fem.pip.pressure import mean_pressure_effects

HERE = Path(__file__).parent
rim = runpy.run_path(str(HERE / "check-pip-rim.py"))
weighted = runpy.run_path(str(HERE / "summarize-pip-weighted.py"))
strip = rim["strip"]
window = rim["window"]


@dataclass(frozen=True, order=True)
class Key:
    method: str
    depth: int
    center: int
    length: int
    bone_parts: int
    order: int
    coefficient: float
    lift_mm: float
    uniform_lift: bool
    warm_start: bool
    coarse_start: bool
    rim: int
    analytic_lift: bool = False
    bone_blend: float = 0.0

    @property
    def constant_MPa_mm(self):
        if self.method != "weighted":
            raise ValueError("混合法の係数はペナルティ係数とは異なります")
        return self.coefficient


def check_values(r, values):
    for k, x in values.items():
        if (x is None and r[k] != "") or (x is not None and not np.isclose(float(r[k]), x, rtol=1e-10, atol=1e-12)):
            raise ValueError(f"保存状態での {k} の不一致 {r['step']}")


def audit_frame(r, state, spec, shape, grid, ref, nodes, first):
    n = grid[2] - 1
    if state["pressure"].shape != ((grid[1] - 1) * n, 5) or not np.isfinite(state["pressure"]).all():
        raise ValueError("主面数が一致しません")
    q = state["pressure"].reshape(grid[1] - 1, n, 5)
    area, load = q[:, :, 0], q[:, :, 1]
    if spec.method == "weighted":
        weighted["audit_step"](spec, r, state, grid)
        if not np.array_equal(state["pressure"][:, :3], state["measures"][:, :3]):
            raise ValueError("混合接触の主面が一致しません")
    elif (
        state["stiffness"].size != len(state["pressure"])
        or not np.isfinite(state["stiffness"]).all()
        or np.any(state["stiffness"] <= 0)
    ):
        raise ValueError("接触係数が正でなければなりません")
    else:
        check_values(r, dict(penalty_N_mm=q[:, :, 3].sum()))
    check_values(r, dict(solver_peak_mm=q[:, :, 2].max()))
    cols = ref.area.shape[2]
    check_values(r, window["face_metrics"](area, load, first * spec.length, cols * spec.length))
    check_values(r, rim["edge_summary"](nodes[0], area, load, state.get("traction")))
    offset = np.cumsum((0, *shape[1][:-1]))
    A, F = (np.add.reduceat(v, offset, axis=0).reshape(len(offset), -1, spec.length).sum(-1) for v in (area, load))
    check_values(r, {"grouped_" + k: v for k, v in window["face_metrics"](A, F, first, cols).items()})
    if load.sum():
        check_values(
            r,
            dict(
                parent_outer_fraction=F[[0, -1]].sum() / load.sum(),
                parent_outer_area_mm2=A[[0, -1]].sum(),
                effective_area_mm2=load.sum() ** 2 / q[:, :, 4].sum(),
            ),
        )
    i = int(r["step"])
    check_values(r, {"parent_" + k: v for k, v in window["face_metrics"](ref.area[i], ref.load[i], 0, cols).items()})
    if not (
        0 <= float(r["solver_error_N"]) < 1.0e-9
        and 0 < float(r["minimum_J"]) < np.inf
        and 0 <= float(r["force_residual_N"]) <= 0.01
        and 0 <= float(r["moment_residual_N_mm"]) <= 0.04
        and 0 <= float(r["normal_lower_mm"]) <= float(r["normal_upper_mm"]) < np.inf
    ):
        raise ValueError("体積または力の検査に失敗しました")


def check_record(r, key):
    r.setdefault("bone_blend", str(float(key.bone_parts > 1)))
    check_values(
        r,
        dict(
            rim=key.rim,
            center=key.center,
            depth=key.depth,
            length=key.length,
            bone_parts=key.bone_parts,
            bone_blend=key.bone_blend,
            order=key.order,
            constant_MPa_mm=key.coefficient if key.method == "weighted" else None,
            penalty=key.coefficient if key.method == "penalty" else None,
            lift_mm=key.lift_mm,
        ),
    )
    for k in ("method", "uniform_lift", "warm_start", "coarse_start", "analytic_lift"):
        if str(r.get(k, False) if k == "analytic_lift" else r[k]) != str(getattr(key, k)):
            raise ValueError(f"解析条件 {k} と CSV が一致しません")


def check_reactions(r, force, position):
    net = -np.array([float(r[f"p1_force_{k}_N"]) for k in "xyz"])
    for j, name in enumerate(("left", "right")):
        F = force[j].sum(0)
        x = position[:, :, -j].reshape(-1, 3)
        M = np.cross(x, force[j]).sum(0)
        net += F
        check_values(r, {f"{name}_force_{k}_N": v for k, v in zip("xyz", F, strict=True)})
        check_values(r, {f"{name}_moment_{k}_N_mm": v for k, v in zip("xyz", M, strict=True)})
    check_values(r, dict(force_residual_N=np.linalg.norm(net)))


def read(ref, folder):
    data = json.loads((folder / "source.json").read_text())
    audits = json.loads((folder / "audit.json").read_text())
    start, last = window["span_indices"](ref, "middle")
    if (
        data["parent"] != ref.source
        or data["first"] != start
        or data["stop"] != last
        or data["columns"] != ref.load.shape[2]
        or set(audits) != set(data["method"])
        or not data["steps"]
        or len(data["method"]) != len(audits)
        or not set(audits) <= {"weighted", "penalty"}
        or data.get("coarse_start")
        and data.get("warm_start")
        or data.get("warm_start")
        and data["method"] != ["penalty", "weighted"]
    ):
        raise ValueError("同じ端面運動と記録が必要です")
    coarse = ref.grid[:, :, start : last + 1]
    d, w, h = data["factors"]
    w = tuple(w)
    full = data["steps"] == list(range(len(ref.case.times)))
    if w != rim["subdivisions"](coarse.shape[1] - 1, w[0], w[1]) or data["steps"] != sorted(set(data["steps"])):
        raise ValueError("試験姿勢または外縁分割が不正です")
    factors = (d, w, h)
    lift = data.get("lift_mm", 0.0)
    unif = data.get("uniform_lift", False)
    analytic = data.get("analytic_lift", False)
    if not isinstance(analytic, bool):
        raise ValueError("肩の標本化の指定が不正です")
    changed = rim["lifted"](coarse, factors, lift, unif, analytic)
    nodes = np.load(folder / "reference.npy", allow_pickle=False)
    if not np.array_equal(nodes, changed) or data["grid"] != list(nodes.shape):
        raise ValueError("登録した初期形状が再現できません")
    for method in data["method"]:
        weak = method == "weighted"
        key = Key(
            method,
            d,
            w[1],
            h,
            data["bone_parts"],
            data["order"],
            data["constant_MPa_mm" if weak else "penalty"],
            lift,
            unif,
            weak and data.get("warm_start", False),
            weak and bool(data.get("coarse_start")),
            w[0],
            analytic,
            rim["bone_amount"](data["bone_parts"], data.get("bone_blend")),
        )
        with (folder / f"{method}.csv").open() as fp:
            seq = list(csv.DictReader(fp))
        pos = np.load(folder / f"positions-{method}.npy", mmap_mode="r", allow_pickle=False)
        reactions = np.load(folder / f"reactions-{method}.npy", allow_pickle=False)
        if (
            [int(r["step"]) for r in seq] != data["steps"]
            or pos.shape != (len(seq), *nodes.shape)
            or reactions.shape != (len(seq), 2, nodes.shape[0] * nodes.shape[1], 3)
            or not np.isfinite(reactions).all()
        ):
            raise ValueError("指定姿勢が一致しません")
        audit = audits[method]
        if full != bool(audit):
            raise ValueError("全履歴の検査と抜き出し姿勢の混同です")
        if full:
            if weighted["window"]["accepted"](seq) != audit["checks"]["accepted"]:
                raise ValueError("単独検査の集計が不一致です")
        elif any(r["accepted"] != "False" or r["violations"] != "snapshots_only" for r in seq):
            raise ValueError("抜き出し姿勢は判定に使えません")
        for idx, r in enumerate(seq):
            i = int(r["step"])
            if not 0 <= i < len(ref.case.times) or not np.isfinite(pos[idx]).all():
                raise ValueError("保存状態が不正です")
            for k, default in dict(lift_mm=0, uniform_lift=False, warm_start=False, coarse_start=False).items():
                r.setdefault(k, str(default))
            check_record(r, key)
            check_reactions(r, reactions[idx], pos[idx])
            check_values(r, dict(angle_deg=ref.case.angles[i], time=ref.case.times[i]))
            phase = "preload" if i < ref.case.preload else "flexion" if i <= ref.case.angles.argmax() else "extension"
            if (
                r["phase"] != phase
                or r["parent"] != ref.case.key
                or r["parent_xplt_sha256"] != ref.source["xplt_sha256"]
            ):
                raise ValueError("親と姿勢の記録が異なります")
            boundary = coarse[:, :, [0, -1]] + ref.displacement[i, :, :, start : last + 1][:, :, [0, -1]]
            if not np.array_equal(pos[idx, :, :, [0, -1]].transpose(1, 2, 0, 3), strip["refine"](boundary, (d, w, 1))):
                raise ValueError("両端の変位履歴が異なります")
            with np.load(folder / f"{method}-{i}.npz", allow_pickle=False) as state:
                audit_frame(r, state, key, factors, nodes.shape, ref, nodes, start)
            r.update(
                lift_mm=lift,
                uniform_lift=unif,
                analytic_lift=analytic,
                warm_start=key.warm_start,
                coarse_start=key.coarse_start,
                trial=folder.name,
                complete=full,
                rim_width_ref_mm=(np.linalg.norm(nodes[0, 1] - nodes[0, 0], axis=-1).mean()),
            )
        yield key, seq


def pair_rows(valid):
    """一つだけ変わった条件を選ぶ。係数の意味が異なる二方式の間では係数を比較しない。"""
    for a, b in combinations(sorted(valid), 2):
        changes = [k for k, v in asdict(a).items() if v != getattr(b, k)]
        if len(changes) != 1:
            continue
        axis = changes[0]
        first, second = valid[a], valid[b]
        later = {q["step"]: q for q in second}
        for r in first:
            if r["step"] not in later:
                continue
            s = later[r["step"]]
            data = dict(
                method=a.method,
                axis=axis,
                first=r["trial"],
                second=s["trial"],
                first_level=getattr(a, axis),
                second_level=getattr(b, axis),
                step=r["step"],
                phase=r["phase"],
                angle_deg=r["angle_deg"],
                complete=r["complete"] and s["complete"],
                accepted=r["accepted"] == s["accepted"] == "True",
            )
            for key, row in [("first", r), ("second", s)]:
                data[key + "_normal_N"] = row["load_N"]
                for k in (
                    "p95_MPa",
                    "grouped_p95_MPa",
                    "area_mm2",
                    "normal_upper_mm",
                    "outer_load_fraction",
                    "p95_ref_width_mm",
                    "mean_axial_MPa",
                    "elastic_N_mm",
                ):
                    data[key + "_" + k] = row.get(k)
            if r["p95_MPa"] and s["p95_MPa"]:
                parts = mean_pressure_effects(data)
                dp = float(s["p95_MPa"]) - float(r["p95_MPa"])
                if not np.isclose(
                    sum(parts[k] for k in ("normal_effect_MPa", "total_area_effect_MPa", "distribution_effect_MPa")), dp
                ):
                    raise ValueError("面圧差の内訳が一致しません")
                data.update(delta_MPa=dp, **parts)
            yield data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--repeat-controls", action="store_true", help="同じ対照を再実行した場合に全ての行の一致を検査して一度だけ集計"
    )
    args = p.parse_args()
    ref = window["read_reference"](args.parent)
    rows = {}
    for path in args.folders:
        for key, seq in read(ref, path):
            if key in rows:
                if args.repeat_controls and key.method == "penalty":

                    def control(values):
                        return [{k: v for k, v in r.items() if k != "trial"} for r in values]

                    if control(seq) == control(rows[key]):
                        print("一致したペナルティ対照", rows[key][0]["trial"], seq[0]["trial"])
                        continue
                raise ValueError("重複した条件です")
            rows[key] = seq
    args.out.mkdir(parents=True, exist_ok=False)
    write = weighted["strip"]["write"]
    write(args.out / "rim-trials.csv", [r for key in sorted(rows) for r in rows[key]])
    write(args.out / "rim-differences.csv", pair_rows(rows))


if __name__ == "__main__":
    main()
